#include <cuda_runtime.h>
#include <torch/extension.h>

/**
 * Fused Kernel: Linear Map (Projection) + Dot Product.
 * Combines Z = X * W and then Dot(Z_q, Z_db).
 * Reduces Global Memory traffic for latent vectors.
 */

__global__ void fused_linear_dot(
    const float* __restrict__ X_q,  // Query (1, input_dim)
    const float* __restrict__ X_db, // DB (N, input_dim)
    const float* __restrict__ W,    // Weights (input_dim, output_dim)
    float* __restrict__ C,          // Output Similarity (N, )
    int input_dim,
    int output_dim,
    int N
) {
    // Each block processes 1 DB vector
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x; // Block size = output_dim (e.g., 128)
    
    // Shared memory for projection intermediate results
    extern __shared__ float shared_proj[];
    float* z_q = &shared_proj[0];
    float* z_db = &shared_proj[output_dim];

    // 1. Compute Projection (Simplified one-layer projection)
    // Z_q = Query * W
    float sum_q = 0.0f;
    for (int i = 0; i < input_dim; i++) {
        sum_q += X_q[i] * W[i * output_dim + tid];
    }
    z_q[tid] = sum_q;

    // Z_db = DB[row] * W
    float sum_db = 0.0f;
    for (int i = 0; i < input_dim; i++) {
        sum_db += X_db[row * input_dim + i] * W[i * output_dim + tid];
    }
    z_db[tid] = sum_db;

    __syncthreads();

    // 2. Compute Dot Product within block reduction
    // This is essentially kernel_warp logic on fused data
    float dot_sum = z_q[tid] * z_db[tid];
    
    // Warp-level reduction (unrolled for clarity)
    for (int offset = 16; offset > 0; offset /= 2)
        dot_sum += __shfl_down_sync(0xffffffff, dot_sum, offset);

    if (tid == 0) {
        C[row] = dot_sum;
    }
}

// Launch wrapper for fused kernel
void launch_fused_linear_dot(
    torch::Tensor X_q,
    torch::Tensor X_db,
    torch::Tensor W,
    torch::Tensor C,
    int input_dim,
    int output_dim,
    int N
) {
    const int threads = output_dim; // Match output embedding dimension
    const int blocks = N;
    const size_t shared_mem_size = 2 * output_dim * sizeof(float);

    fused_linear_dot<<<blocks, threads, shared_mem_size>>>(
        X_q.data_ptr<float>(),
        X_db.data_ptr<float>(),
        W.data_ptr<float>(),
        C.data_ptr<float>(),
        input_dim,
        output_dim,
        N
    );
}
