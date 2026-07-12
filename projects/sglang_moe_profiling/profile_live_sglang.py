#!/usr/bin/env python3
"""
Profile the running SGLang server without starting a second model.

Pattern:
  1. Start sustained request load (background thread)
  2. POST /start_profile (may block until num_steps forwards complete)
  3. Stop load, POST /stop_profile if needed, collect *.trace.json.gz

Does NOT modify SGLang source.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _post(url: str, body: dict | None, timeout: float) -> str:
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode()


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode())


def _get_model_id(base: str) -> str:
    try:
        data = _get_json(f"{base}/v1/models")
        models = data.get("data") or []
        if models:
            return models[0]["id"]
    except Exception:
        pass
    return "default"


def _one_request(base_url: str, prompt: str, max_tokens: int, model_id: str) -> bool:
    body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.1,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp.read()
        return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class LoadGenerator:
    def __init__(self, base_url: str, workers: int, max_tokens: int, model_id: str):
        self.base_url = base_url
        self.workers = workers
        self.max_tokens = max_tokens
        self.model_id = model_id
        self._stop = threading.Event()
        self._ok = 0
        self._sent = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    @property
    def stats(self) -> tuple[int, int]:
        with self._lock:
            return self._ok, self._sent

    def _run(self) -> None:
        prompt = "Explain MoE routing briefly."
        i = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            pending = set()
            while not self._stop.is_set():
                while len(pending) < self.workers * 2 and not self._stop.is_set():
                    fut = pool.submit(
                        _one_request,
                        self.base_url,
                        f"{prompt} #{i}",
                        self.max_tokens,
                        self.model_id,
                    )
                    pending.add(fut)
                    with self._lock:
                        self._sent += 1
                    i += 1
                done = {f for f in pending if f.done()}
                for f in done:
                    pending.remove(f)
                    with self._lock:
                        self._ok += int(f.result())
                time.sleep(0.02)


def _wait_traces(out: Path, timeout_s: float) -> list[Path]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        traces = list(out.rglob("*.trace.json.gz"))
        if traces:
            return traces
        time.sleep(2)
    return list(out.rglob("*.trace.json.gz"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--profile-timeout", type=float, default=300.0)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.output_dir / stamp
    out.mkdir(parents=True, exist_ok=True)

    print("=== Live SGLang profile ===")
    print(f"Server: {base}")
    print(f"Output: {out}")

    try:
        info = _get_json(f"{base}/server_info")
        sa = info.get("server_args", info)
        print(
            f"Model: {sa.get('model_path')}\n"
            f"MoE:  moe_a2a_backend={sa.get('moe_a2a_backend')} "
            f"ep={sa.get('ep_size')} tp={sa.get('tp_size')}"
        )
        (out / "server_args.json").write_text(json.dumps(info, indent=2))
    except Exception as e:
        print(f"WARN server_info: {e}", file=sys.stderr)

    model_id = _get_model_id(base)
    print(f"Model id for requests: {model_id}")

    load = LoadGenerator(base, args.workers, args.max_tokens, model_id)
    print("Starting sustained load (background)...")
    load.start()
    time.sleep(1.0)

    body = {
        "output_dir": str(out),
        "num_steps": str(args.num_steps),
        "activities": ["CPU", "GPU"],
        "profile_by_stage": False,
        "profile_prefix": f"moe_live_{stamp}",
        "profile_id": str(time.time()),
    }

    print(f"POST /start_profile (may block up to {args.profile_timeout}s)...")
    try:
        msg = _post(f"{base}/start_profile", body, timeout=args.profile_timeout)
        print(f"  -> {msg.strip()}")
    except Exception as e:
        print(f"start_profile error: {e}", file=sys.stderr)

    load.stop()
    ok, sent = load.stats
    print(f"Load: {ok}/{sent} requests OK")

    traces = _wait_traces(out, 30.0)
    if not traces:
        print("POST /stop_profile ...")
        try:
            msg = _post(f"{base}/stop_profile", {}, timeout=120.0)
            print(f"  -> {msg.strip()}")
        except Exception as e:
            print(f"stop_profile: {e}", file=sys.stderr)
        traces = _wait_traces(out, 60.0)

    print(f"Trace files: {len(traces)}")
    for t in sorted(traces)[:8]:
        print(f"  {t}")

    if args.analyze and traces:
        analyzer = Path(__file__).with_name("analyze_trace.py")
        subprocess.run(
            [sys.executable, str(analyzer), str(out), "--top", "25"],
            check=False,
        )

    if not traces:
        print(
            "\nNo traces on disk. CUDA-graph decode may limit torch profiler export.\n"
            "Fallback: ./nsys_attach_scheduler.sh  (see GPU_OCCUPIED.md)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
