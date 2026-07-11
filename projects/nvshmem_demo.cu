/**
 * NVSHMEM Demo Example (pure CUDA C, no DeepEP dependency)
 * ========================================================
 * Demonstrates NVSHMEM (NVIDIA SHMEM) library usage:
 *   - Symmetric memory allocation (nvshmem_malloc / nvshmem_free)
 *   - Put/get operations between PEs
 *   - Barrier synchronization
 *   - Performance benchmarking
 *
 * NOTE: nvshmem_malloc returns GPU device pointers. All data access
 * must use cudaMemcpy or GPU kernels, not direct CPU dereference.
 *
 * Compilation:
 *   NVSHMEM_ROOT=/path/to/nvidia/nvshmem
 *   nvcc --std=c++17 \
 *        -I$NVSHMEM_ROOT/include \
 *        -c nvshmem_demo.cu -o nvshmem_demo.o
 *   nvcc -dlink nvshmem_demo.o -o nvshmem_demo_dlink.o \
 *        -L$NVSHMEM_ROOT/lib -lnvshmem_device
 *   nvcc nvshmem_demo.o nvshmem_demo_dlink.o -o nvshmem_demo \
 *        -L$NVSHMEM_ROOT/lib \
 *        -l:libnvshmem_host.so.3 -l:libnvshmem_device.a \
 *        -Xlinker -rpath -Xlinker $NVSHMEM_ROOT/lib -lrt
 *
 * Run (2 PEs on same node, using uniqueid bootstrap):
 *   NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
 *     LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib ./nvshmem_demo --rank 0
 *   # ... then in another terminal:
 *   NVSHMEM_DISABLE_P2P=0 NVSHMEM_DISABLE_NVLS=1 \
 *     LD_LIBRARY_PATH=$NVSHMEM_ROOT/lib ./nvshmem_demo --rank 1
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define UID_FILE "/tmp/nvshmem_demo_uid.bin"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = call;                                               \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "[PE] CUDA error at %s:%d: %s\n",                  \
                    __FILE__, __LINE__, cudaGetErrorString(_err));              \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

int main(int argc, char *argv[]) {
    int my_rank = 0, n_ranks = 2;
    int num_elements = 1024 * 1024;
    int benchmark = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--rank") == 0 && i+1 < argc)
            my_rank = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nranks") == 0 && i+1 < argc)
            n_ranks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--num-elements") == 0 && i+1 < argc)
            num_elements = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-benchmark") == 0)
            benchmark = 0;
    }

    /* ----------------------------------------------------------------- */
    /* 1. NVSHMEM initialization via uniqueid bootstrap                  */
    /* ----------------------------------------------------------------- */

    nvshmemx_uniqueid_t uid;
    memset(&uid, 0, sizeof(uid));

    if (my_rank == 0) {
        printf("[PE 0] Generating uniqueid...\n");
        nvshmemx_get_uniqueid(&uid);
        FILE *f = fopen(UID_FILE, "wb");
        if (!f) { perror("fopen"); return 1; }
        fwrite(&uid, sizeof(uid), 1, f);
        fclose(f);
        printf("[PE 0] Uniqueid written to %s\n", UID_FILE);
    } else {
        printf("[PE %d] Waiting for uniqueid...\n", my_rank);
        for (int tries = 0; tries < 200; tries++) {
            FILE *f = fopen(UID_FILE, "rb");
            if (f) {
                size_t n = fread(&uid, sizeof(uid), 1, f);
                fclose(f);
                if (n == 1) goto uid_ok;
            }
            usleep(50000);
        }
        fprintf(stderr, "[PE %d] Timed out waiting for uniqueid\n", my_rank);
        return 1;
    }
uid_ok:
    printf("[PE %d] Uniqueid acquired (version=%d)\n", my_rank, uid.version);

    /* Set CUDA device before NVSHMEM init */
    int dev_id;
    {
        int n_devices;
        CUDA_CHECK(cudaGetDeviceCount(&n_devices));
        dev_id = my_rank % n_devices;
        CUDA_CHECK(cudaSetDevice(dev_id));
        printf("[PE %d] Using GPU %d\n", my_rank, dev_id);
    }

    /* Build init attributes and initialize */
    nvshmemx_init_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    nvshmemx_set_attr_uniqueid_args(my_rank, n_ranks, &uid, &attr);

    printf("[PE %d] Initializing NVSHMEM...\n", my_rank);
    int ret = nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
    if (ret != 0) {
        fprintf(stderr, "[PE %d] nvshmemx_init_attr failed: %d\n", my_rank, ret);
        return 1;
    }
    printf("[PE %d] NVSHMEM init OK\n", my_rank);

    int my_pe = nvshmem_my_pe();
    int n_pes = nvshmem_n_pes();
    printf("[PE %d/%d] NVSHMEM ready\n", my_pe, n_pes);

    size_t nbytes = (size_t)num_elements * sizeof(float);
    printf("[PE %d/%d] GPU %d, %zu elements (%.1f KB)\n",
           my_pe, n_pes, dev_id, (size_t)num_elements,
           (double)nbytes / 1024.0);

    /* ----------------------------------------------------------------- */
    /* 2. Allocate host and symmetric (device) memory                    */
    /* ----------------------------------------------------------------- */

    // Host buffers for initialization and verification
    float *h_data = (float *)malloc(nbytes);
    float *h_recv = (float *)malloc(nbytes);
    if (!h_data || !h_recv) {
        fprintf(stderr, "[PE %d] host malloc failed\n", my_pe);
        return 1;
    }

    // Symmetric (GPU) buffers accessible by all PEs via NVSHMEM
    // d_send: our own data; d_recv: where we receive data from other PEs
    float *d_send = (float *)nvshmem_malloc(nbytes);
    float *d_recv = (float *)nvshmem_malloc(nbytes);
    if (!d_send || !d_recv) {
        fprintf(stderr, "[PE %d] nvshmem_malloc failed\n", my_pe);
        return 1;
    }

    // Fill host buffer with our value, then copy to symmetric memory
    float my_val = (float)(my_pe + 1) * 10.0f;
    for (size_t i = 0; i < (size_t)num_elements; i++) h_data[i] = my_val;
    CUDA_CHECK(cudaMemcpy(d_send, h_data, nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_recv, 0, nbytes));

    printf("[PE %d] Data initialized on GPU\n", my_pe);

    /* ----------------------------------------------------------------- */
    /* 3. Barrier + Put: send our data to target PE's recv buffer        */
    /* ----------------------------------------------------------------- */
    nvshmem_barrier_all();
    int target = (my_pe + 1) % n_pes;

    printf("[PE %d] Put %.1f KB -> PE %d ...\n",
           my_pe, (double)nbytes / 1024.0, target);
    // Copy our send buffer into target PE's recv buffer
    nvshmem_putmem(d_recv, d_send, nbytes, target);
    nvshmem_barrier_all();
    printf("[PE %d] Put completed.\n", my_pe);

    /* ----------------------------------------------------------------- */
    /* 4. Verify: check what we received from the source PE              */
    /* ----------------------------------------------------------------- */
    int source = (my_pe - 1 + n_pes) % n_pes;

    // Copy received data back to host
    CUDA_CHECK(cudaMemcpy(h_recv, d_recv, nbytes, cudaMemcpyDeviceToHost));

    float expected = (float)(source + 1) * 10.0f;
    int ok = 1;
    for (size_t i = 0; i < (size_t)num_elements; i++)
        if (h_recv[i] != expected) { ok = 0; break; }
    if (ok)
        printf("[PE %d] Verify OK: received %.0f from PE %d\n",
               my_pe, expected, source);
    else
        printf("[PE %d] MISMATCH: expected %.0f, got first=%.0f\n",
               my_pe, expected, h_recv[0]);

    /* ----------------------------------------------------------------- */
    /* 5. Benchmark                                                      */
    /* ----------------------------------------------------------------- */
    if (benchmark) {
        int warmup = 20, iters = 100;

        // --- Put benchmark ---
        for (int i = 0; i < warmup; i++)
            nvshmem_putmem(d_recv, d_send, nbytes, target);
        nvshmem_barrier_all();

        double start = now_us();
        for (int i = 0; i < iters; i++)
            nvshmem_putmem(d_recv, d_send, nbytes, target);
        nvshmem_barrier_all();
        double end = now_us();

        double avg_us = (end - start) / (double)iters;
        double bw = (double)nbytes / (avg_us / 1e6) / 1e9;

        if (my_pe == 0) {
            printf("\n[Benchmark] Put %.1f KB -> PE %d:\n",
                   (double)nbytes / 1024.0, target);
            printf("  Avg latency: %.1f us\n", avg_us);
            printf("  Bandwidth:   %.2f GB/s\n", bw);
        }

        // --- Get benchmark ---
        for (int i = 0; i < warmup; i++)
            nvshmem_getmem(d_recv, d_send, nbytes, source);
        nvshmem_barrier_all();

        start = now_us();
        for (int i = 0; i < iters; i++)
            nvshmem_getmem(d_recv, d_send, nbytes, source);
        nvshmem_barrier_all();
        end = now_us();

        avg_us = (end - start) / (double)iters;
        bw = (double)nbytes / (avg_us / 1e6) / 1e9;

        if (my_pe == 0) {
            printf("[Benchmark] Get %.1f KB <- PE %d:\n",
                   (double)nbytes / 1024.0, source);
            printf("  Avg latency: %.1f us\n", avg_us);
            printf("  Bandwidth:   %.2f GB/s\n", bw);
        }
    }

    /* ----------------------------------------------------------------- */
    /* 6. Cleanup                                                        */
    /* ----------------------------------------------------------------- */
    nvshmem_free(d_send);
    nvshmem_free(d_recv);
    free(h_data);
    free(h_recv);
    nvshmem_finalize();

    if (my_pe == 0) remove(UID_FILE);

    printf("[PE %d] Done.\n", my_pe);
    return 0;
}
