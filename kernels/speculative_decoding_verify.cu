#include <cuda_runtime.h>
#include <cstdint>

__device__ float fminf_safe(float a, float b) { return a < b ? a : b; }

// Inverse CDF on a normalized distribution; returns index in [0, V-1].
__device__ int inverse_cdf(const float* probs, int V, float u) {
    float cum = 0.0f;
    for (int v = 0; v < V; ++v) {
        cum += probs[v];
        if (cum >= u) {
            return v;
        }
    }
    return V - 1;
}

// Sample from adj(v) = max(0, q(v) - p(v)); uniform fallback if all zeros.
__device__ int sample_adjusted(const float* draft_row, const float* target_row, int V,
                               float u) {
    float sum = 0.0f;
    for (int v = 0; v < V; ++v) {
        float diff = target_row[v] - draft_row[v];
        if (diff > 0.0f) {
            sum += diff;
        }
    }

    if (sum <= 0.0f) {
        // Uniform over [0, V)
        float step = 1.0f / static_cast<float>(V);
        float cum = 0.0f;
        for (int v = 0; v < V; ++v) {
            cum += step;
            if (cum >= u) {
                return v;
            }
        }
        return V - 1;
    }

    float cum = 0.0f;
    float target = u * sum;
    for (int v = 0; v < V; ++v) {
        float diff = target_row[v] - draft_row[v];
        if (diff > 0.0f) {
            cum += diff;
            if (cum >= target) {
                return v;
            }
        }
    }
    return V - 1;
}

// Sample from an already-valid probability row (for bonus token).
__device__ int sample_from_probs(const float* probs, int V, float u) {
    return inverse_cdf(probs, V, u);
}

__global__ void speculative_verify_kernel(const int* draft_tokens, const float* draft_probs,
                                          const float* target_probs, const float* uniform_samples,
                                          int* output_tokens, int B, int T, int V) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) {
        return;
    }

    const int out_stride = T + 1;
    const int draft_base = b * T;
    const int prob_base = b * T * V;
    const int uniform_base = b * out_stride;
    int* out = output_tokens + b * out_stride;

    for (int i = 0; i < out_stride; ++i) {
        out[i] = 0;
    }

    for (int i = 0; i < T; ++i) {
        int t = draft_tokens[draft_base + i];

        const float* draft_row = draft_probs + prob_base + i * V;
        const float* target_row = target_probs + prob_base + i * V;

        float p = draft_row[t];
        float q = target_row[t];
        float alpha = fminf_safe(1.0f, q / p);
        float u = uniform_samples[uniform_base + i];

        if (u < alpha) {
            out[i] = t;
        } else {
            float sample_u = uniform_samples[uniform_base + T];
            out[i] = sample_adjusted(draft_row, target_row, V, sample_u);
            return;
        }
    }

    // All draft tokens accepted: sample bonus from target distribution at last position.
    const float* last_target_row = target_probs + prob_base + (T - 1) * V;
    float sample_u = uniform_samples[uniform_base + T];
    out[T] = sample_from_probs(last_target_row, V, sample_u);
}

// draft_tokens, draft_probs, target_probs, uniform_samples, output_tokens are device pointers
extern "C" void solve(const int* draft_tokens, const float* draft_probs, const float* target_probs,
                      const float* uniform_samples, int* output_tokens, int B, int T, int V) {
    int block = 256;
    int grid = (B + block - 1) / block;
    speculative_verify_kernel<<<grid, block>>>(draft_tokens, draft_probs, target_probs,
                                              uniform_samples, output_tokens, B, T, V);
}
