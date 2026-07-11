#include <cuda_runtime.h>
#include <cfloat>

constexpr int kBlockSize = 256;
constexpr int kTileSize = 256;

__device__ __forceinline__ void update_best(float dist_sq, int j, float* best_dist, int* best_j) {
    if (dist_sq < *best_dist) {
        *best_dist = dist_sq;
        *best_j = j;
    }
}

__global__ void nearest_neighbor_kernel(const float* points, int* indices, int N) {
    const int i = blockIdx.x;
    if (i >= N) {
        return;
    }

    const float xi = points[i * 3 + 0];
    const float yi = points[i * 3 + 1];
    const float zi = points[i * 3 + 2];

    __shared__ float tile_x[kTileSize];
    __shared__ float tile_y[kTileSize];
    __shared__ float tile_z[kTileSize];
    __shared__ float s_dist[kBlockSize];
    __shared__ int s_idx[kBlockSize];

    float best_dist = FLT_MAX;
    int best_j = -1;

    for (int tile_start = 0; tile_start < N; tile_start += kTileSize) {
        const int tile_count = min(kTileSize, N - tile_start);

        for (int t = threadIdx.x; t < tile_count; t += blockDim.x) {
            const int j = tile_start + t;
            tile_x[t] = points[j * 3 + 0];
            tile_y[t] = points[j * 3 + 1];
            tile_z[t] = points[j * 3 + 2];
        }
        __syncthreads();

        for (int t = threadIdx.x; t < tile_count; t += blockDim.x) {
            const int j = tile_start + t;
            if (j == i) {
                continue;
            }
            const float dx = tile_x[t] - xi;
            const float dy = tile_y[t] - yi;
            const float dz = tile_z[t] - zi;
            update_best(dx * dx + dy * dy + dz * dz, j, &best_dist, &best_j);
        }
        __syncthreads();
    }

    s_dist[threadIdx.x] = best_dist;
    s_idx[threadIdx.x] = best_j;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_dist = s_dist[threadIdx.x + stride];
            const int other_j = s_idx[threadIdx.x + stride];
            if (other_dist < s_dist[threadIdx.x] ||
                (other_dist == s_dist[threadIdx.x] && other_j < s_idx[threadIdx.x])) {
                s_dist[threadIdx.x] = other_dist;
                s_idx[threadIdx.x] = other_j;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        indices[i] = s_idx[0];
    }
}

// points and indices are device pointers
extern "C" void solve(const float* points, int* indices, int N) {
    nearest_neighbor_kernel<<<N, kBlockSize>>>(points, indices, N);
}
