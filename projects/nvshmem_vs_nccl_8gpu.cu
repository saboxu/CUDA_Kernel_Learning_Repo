/**
 * NVSHMEM vs NCCL: 8-GPU AllReduce — Standalone vs Fused
 * =======================================================
 * 3 columns per hidden size:
 *   1) NCCL:     gemv_gelu → ncclAllReduce
 *   2) Standalone: gemv_gelu → put_on_stream ×7 → barrier → sum_all
 *   3) Fused:    gemv_gelu_put_all (compute+put×7 in one) → barrier → sum_all
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <nccl.h>

#define UID_FILE       "/tmp/nvshmem_vs_nccl_8g_uid.bin"
#define NCCL_UID_FILE  "/tmp/nvshmem_vs_nccl_8g_nccl_uid.bin"

#define CUDA_CHECK(call) do { cudaError_t _e=call; if(_e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e));exit(1);}}while(0)
#define NCCL_CHECK(call) do { ncclResult_t _r=call; if(_r!=ncclSuccess){fprintf(stderr,"NCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(_r));exit(1);}}while(0)

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 8
#define THREADS (WARP_SIZE * WARPS_PER_BLOCK)

static inline double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* ---- plain GEMV+GELU (for NCCL & standalone) ---- */
__global__ void gemv_gelu_kernel(const float *x, const float *W, const float *bias,
                                  float *out, int hidden, int out_dim) {
    int warp_id = threadIdx.x / WARP_SIZE, lane_id = threadIdx.x % WARP_SIZE;
    int out_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (out_idx >= out_dim) return;
    float acc = bias ? bias[out_idx] : 0.0f;
    for (int j = lane_id; j < hidden; j += WARP_SIZE) acc += W[out_idx * hidden + j] * x[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane_id == 0) out[out_idx] = acc * 0.5f * (1.0f + erff(acc * 0.707106781f));
}

/* ---- FUSED: GEMV+GELU+put to ALL peers ---- */
__global__ void gemv_gelu_put_all_kernel(
    const float *x, const float *W, const float *bias,
    float *local_out, float *sym_buf,
    int hidden, int out_dim, int n_ranks, int my_pe)
{
    int warp_id = threadIdx.x / WARP_SIZE, lane_id = threadIdx.x % WARP_SIZE;
    int out_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (out_idx >= out_dim) return;
    float acc = bias ? bias[out_idx] : 0.0f;
    for (int j = lane_id; j < hidden; j += WARP_SIZE) acc += W[out_idx * hidden + j] * x[j];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    if (lane_id == 0) {
        float gelu = acc * 0.5f * (1.0f + erff(acc * 0.707106781f));
        local_out[out_idx] = gelu;
        for (int p = 0; p < n_ranks; p++)
            if (p != my_pe)
                nvshmem_float_p(&sym_buf[my_pe * out_dim + out_idx], gelu, p);
    }
}

/* ---- sum all ranks' contributions ---- */
__global__ void allreduce_sum_kernel(const float *local, const float *sym_buf,
                                      float *output, int out_dim, int n_ranks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_dim) return;
    float sum = local[i];
    for (int p = 0; p < n_ranks; p++) sum += sym_buf[p * out_dim + i];
    output[i] = sum;
}

__global__ void fill_kernel(float *buf, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

static const int bench_hidden[] = {32,64,128,256,512,1024,2048,4096,8192,16384};
static const int num_hidden = sizeof(bench_hidden)/sizeof(bench_hidden[0]);

int main(int argc, char *argv[]) {
    int my_rank = 0, n_ranks = 8;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rank") && i+1<argc) my_rank = atoi(argv[++i]);
        if (!strcmp(argv[i], "--nranks") && i+1<argc) n_ranks = atoi(argv[++i]);
    }

    /* ---- NVSHMEM init ---- */
    nvshmemx_uniqueid_t uid; memset(&uid, 0, sizeof(uid));
    if (my_rank == 0) {
        nvshmemx_get_uniqueid(&uid);
        FILE *f = fopen(UID_FILE, "wb"); fwrite(&uid, sizeof(uid), 1, f); fclose(f);
    } else {
        for (int t = 0; t < 200; t++) {
            FILE *f = fopen(UID_FILE, "rb");
            if (f) { fread(&uid, sizeof(uid), 1, f); fclose(f); goto uid_ok; }
            usleep(50000);
        }
        fprintf(stderr, "[%d] Timeout NVSHMEM uid\n", my_rank); return 1;
    }
uid_ok:
    { int nd; CUDA_CHECK(cudaGetDeviceCount(&nd)); CUDA_CHECK(cudaSetDevice(my_rank % nd)); }
    nvshmemx_init_attr_t attr; memset(&attr, 0, sizeof(attr));
    nvshmemx_set_attr_uniqueid_args(my_rank, n_ranks, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
    int my_pe = nvshmem_my_pe();
    if (my_rank == 0) printf("\n=== 8-GPU NVSHMEM vs NCCL: Standalone vs Fused ===\n");

    /* ---- NCCL init ---- */
    ncclUniqueId nccl_id; ncclComm_t nccl_comm;
    if (my_rank == 0) {
        ncclGetUniqueId(&nccl_id);
        FILE *f = fopen(NCCL_UID_FILE, "wb"); fwrite(&nccl_id, sizeof(nccl_id), 1, f); fclose(f);
    } else {
        for (int t = 0; t < 200; t++) {
            FILE *f = fopen(NCCL_UID_FILE, "rb");
            if (f) { fread(&nccl_id, sizeof(nccl_id), 1, f); fclose(f); goto nccl_ok; }
            usleep(50000);
        }
        fprintf(stderr, "[%d] Timeout NCCL uid\n", my_rank); return 1;
    }
nccl_ok:
    NCCL_CHECK(ncclCommInitRank(&nccl_comm, n_ranks, nccl_id, my_rank));

    cudaStream_t strm; CUDA_CHECK(cudaStreamCreate(&strm));
    const int warmup = 100, iters = 500;

    if (my_rank == 0) {
        printf("%-6s %-8s %-10s %10s %10s %10s %8s %8s\n",
               "Model","H","FFN_h","NCCL(us)","StdNVS(us)","Fused(us)","Std/N","Fus/N");
        printf("----------------------------------------------------------------------\n");
    }

    for (int s = 0; s < num_hidden; s++) {
        int H = bench_hidden[s];
        int ffn_h = 4 * H;
        int h = H / n_ranks;

        size_t nbytes = (size_t)ffn_h * sizeof(float);
        int sblocks = (ffn_h + 255) / 256;
        int wblocks = (ffn_h + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        int sym_total = n_ranks * ffn_h;

        float *x, *W, *bias, *gemv_out, *nccl_out, *local_out, *sum_out;
        float *remote_buf; /* sym buf: n_ranks * ffn_h */
        CUDA_CHECK(cudaMalloc(&x, h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&W, (size_t)h * ffn_h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&bias, ffn_h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&gemv_out, ffn_h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nccl_out, ffn_h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&local_out, ffn_h * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&sum_out, ffn_h * sizeof(float)));
        remote_buf = (float*)nvshmem_malloc(sym_total * sizeof(float));

        /* init */
        int x_blk = (h + 255) / 256;
        fill_kernel<<<x_blk, 256, 0, strm>>>(x, 1.0f, h);
        int W_blk = (h * ffn_h + 255) / 256;
        fill_kernel<<<W_blk, 256, 0, strm>>>(W, 1.0f, h * ffn_h);
        fill_kernel<<<sblocks, 256, 0, strm>>>(bias, 0.5f, ffn_h);
        CUDA_CHECK(cudaMemset(remote_buf, 0, sym_total * sizeof(float)));
        CUDA_CHECK(cudaStreamSynchronize(strm));

        /* ---- warmup ---- */
        for (int w = 0; w < warmup; w++) {
            gemv_gelu_kernel<<<wblocks, THREADS, 0, strm>>>(x, W, bias, gemv_out, h, ffn_h);
            CUDA_CHECK(cudaGetLastError());
            NCCL_CHECK(ncclAllReduce(gemv_out, nccl_out, ffn_h, ncclFloat, ncclSum, nccl_comm, strm));

            gemv_gelu_kernel<<<wblocks, THREADS, 0, strm>>>(x, W, bias, local_out, h, ffn_h);
            CUDA_CHECK(cudaGetLastError());
            for (int p = 0; p < n_ranks; p++)
                if (p != my_pe)
                    nvshmemx_putmem_on_stream(&remote_buf[my_pe * ffn_h], local_out, nbytes, p, strm);
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblocks, 256, 0, strm>>>(local_out, remote_buf, sum_out, ffn_h, n_ranks);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemset(remote_buf, 0, sym_total * sizeof(float)));
            gemv_gelu_put_all_kernel<<<wblocks, THREADS, 0, strm>>>(
                x, W, bias, local_out, remote_buf, h, ffn_h, n_ranks, my_pe);
            CUDA_CHECK(cudaGetLastError());
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblocks, 256, 0, strm>>>(local_out, remote_buf, sum_out, ffn_h, n_ranks);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaStreamSynchronize(strm));
        }

        /* ---- benchmark NCCL ---- */
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            gemv_gelu_kernel<<<wblocks, THREADS, 0, strm>>>(x, W, bias, gemv_out, h, ffn_h);
            CUDA_CHECK(cudaGetLastError());
            NCCL_CHECK(ncclAllReduce(gemv_out, nccl_out, ffn_h, ncclFloat, ncclSum, nccl_comm, strm));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double nccl_avg = (now_us() - t0) / iters;

        /* ---- benchmark Standalone ---- */
        CUDA_CHECK(cudaDeviceSynchronize());
        t0 = now_us();
        for (int i = 0; i < iters; i++) {
            gemv_gelu_kernel<<<wblocks, THREADS, 0, strm>>>(x, W, bias, local_out, h, ffn_h);
            CUDA_CHECK(cudaGetLastError());
            for (int p = 0; p < n_ranks; p++)
                if (p != my_pe)
                    nvshmemx_putmem_on_stream(&remote_buf[my_pe * ffn_h], local_out, nbytes, p, strm);
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblocks, 256, 0, strm>>>(local_out, remote_buf, sum_out, ffn_h, n_ranks);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double std_avg = (now_us() - t0) / iters;

        /* ---- benchmark Fused ---- */
        CUDA_CHECK(cudaMemset(remote_buf, 0, sym_total * sizeof(float)));
        CUDA_CHECK(cudaDeviceSynchronize());
        t0 = now_us();
        for (int i = 0; i < iters; i++) {
            gemv_gelu_put_all_kernel<<<wblocks, THREADS, 0, strm>>>(
                x, W, bias, local_out, remote_buf, h, ffn_h, n_ranks, my_pe);
            CUDA_CHECK(cudaGetLastError());
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblocks, 256, 0, strm>>>(local_out, remote_buf, sum_out, ffn_h, n_ranks);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double fused_avg = (now_us() - t0) / iters;

        if (my_rank == 0) {
            const char *mod = "?";
            if (H <= 64) mod = "tiny";
            else if (H <= 256) mod = "nano";
            else if (H <= 1024) mod = "~0.5B";
            else if (H <= 4096) mod = "~7B";
            else if (H <= 16384) mod = "~70B";
            else mod = ">100B";

            printf("%-6s %-8d %-10d %8.2fus %8.2fus %8.2fus %7.2fx %7.2fx\n",
                   mod, H, ffn_h, nccl_avg, std_avg, fused_avg,
                   nccl_avg / std_avg, nccl_avg / fused_avg);
        }

        CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(W)); CUDA_CHECK(cudaFree(bias));
        CUDA_CHECK(cudaFree(gemv_out)); CUDA_CHECK(cudaFree(nccl_out));
        CUDA_CHECK(cudaFree(local_out)); CUDA_CHECK(cudaFree(sum_out));
        nvshmem_free(remote_buf);
    }

    ncclCommDestroy(nccl_comm);
    CUDA_CHECK(cudaStreamDestroy(strm));
    nvshmem_finalize();
    if (my_pe == 0) { remove(UID_FILE); remove(NCCL_UID_FILE); }
    if (my_rank == 0) printf("\n[Done]\n");
    return 0;
}
