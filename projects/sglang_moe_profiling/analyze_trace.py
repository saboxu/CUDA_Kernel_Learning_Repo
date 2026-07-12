#!/usr/bin/env python3
"""Summarize MoE-related ops from SGLang chrome trace (*.trace.json.gz)."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Keywords for MoE pipeline stages (Qwen3.5 FusedMoE + generic)
MOE_KEYWORDS = [
    ("gate / router", re.compile(r"gate|router|moe_gate", re.I)),
    ("topk", re.compile(r"topk|top_k|moe_topk|fused_topk", re.I)),
    ("fused_moe / expert gemm", re.compile(r"fused_moe|moe_align|grouped_gemm|expert", re.I)),
    ("dispatch / a2a", re.compile(r"dispatch|all_to_all|deepep|mega_moe|pre_dispatch", re.I)),
    ("combine / reduce", re.compile(r"combine|weighted_sum|moe_sum", re.I)),
]


def _load_events(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".json.gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("traceEvents", [])


def _dur_us(ev: dict) -> float:
    return float(ev.get("dur", 0))


def analyze_dir(trace_dir: Path, top_n: int) -> None:
    files = sorted(trace_dir.rglob("*.trace.json.gz"))
    if not files:
        print(f"No *.trace.json.gz under {trace_dir}", file=sys.stderr)
        sys.exit(1)

    # Aggregate cuda kernel / python op durations by name
    by_name: dict[str, float] = defaultdict(float)
    moe_stage: dict[str, float] = defaultdict(float)
    total_cuda = 0.0

    for fp in files:
        for ev in _load_events(fp):
            if ev.get("ph") != "X":
                continue
            cat = ev.get("cat", "")
            name = ev.get("name", "")
            dur = _dur_us(ev)
            if dur <= 0:
                continue
            if cat in ("cuda_runtime", "kernel", "gpu_memcpy", "gpu_memset") or "cuda" in cat.lower():
                by_name[name] += dur
                total_cuda += dur
                for stage, pat in MOE_KEYWORDS:
                    if pat.search(name):
                        moe_stage[stage] += dur

    print(f"=== Trace summary: {trace_dir} ===")
    print(f"Files: {len(files)}  |  CUDA-ish events total: {total_cuda/1e3:.1f} ms\n")

    if moe_stage:
        print("MoE-related stages (keyword match, cumulative dur):")
        stage_total = sum(moe_stage.values())
        for stage, dur in sorted(moe_stage.items(), key=lambda x: -x[1]):
            pct = 100.0 * dur / stage_total if stage_total else 0
            print(f"  {stage:28s}  {dur/1e3:10.1f} ms  ({pct:5.1f}% of matched)")
        print()
    else:
        print("No MoE keyword matches in kernel names (try broader search in Perfetto).\n")

    print(f"Top {top_n} CUDA entries by total duration:")
    for name, dur in sorted(by_name.items(), key=lambda x: -x[1])[:top_n]:
        print(f"  {dur/1e3:10.1f} ms  {name[:100]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    analyze_dir(args.trace_dir, args.top)


if __name__ == "__main__":
    main()
