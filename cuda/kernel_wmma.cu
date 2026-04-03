#include <mma.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

using namespace nvcuda;

/**
 * Tensor Core (WMMA) implementation for Neural Kernel dot product.
 * Requires: FP16 (half) inputs, alignment (multiple of 16).
 * Target: NVIDIA Volta/Turing/Ampere architecture.
 */
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

__global__ void wmma_dot_product(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int N,
    int D
) {
    // Standard WMMA layout
    // For dot product K(x1, x2), we treat it as matrix multiplication:
    // [1 x D] * [D x 1] = [1 x 1] per vector pair.
    
    // Each block processes 16 vectors (to fit 16x16 tile)
    int row_start = blockIdx.x * WMMA_M;
    if (row_start >= N) return;

    // Load fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    // K-dimension loop
    for (int i = 0; i < D; i += WMMA_K) {
        // Load A (row per vector)
        wmma::load_matrix_sync(a_frag, A + row_start * D + i, D);
        // Load B (same vector for similarity, or other vectors for batch matmul)
        // Here we assume A and B are same for self-similarity, 
        // or B is a set of query vectors.
        wmma::load_matrix_sync(b_frag, B + row_start * D + i, D);

        // Perform matrix multiply-accumulate
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Store results
    // C is (N, ) array. WMMA stores (16, 16) tile.
    // For simple dot product, we extract the diagonal or specific elements.
    float tile_results[WMMA_M * WMMA_N];
    wmma::store_matrix_sync(tile_results, c_frag, WMMA_N, wmma::mem_row_major);

    // Filter diagonal for dot products
    int tid = threadIdx.x;
    if (tid < WMMA_M && (row_start + tid < N)) {
        C[row_start + tid] = tile_results[tid * WMMA_N + tid];
    }
}

// Launch wrapper for kernel_wmma.cu
void launch_dot_product_wmma(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
) {
    // WMMA blocks: 1 block per 16 vectors
    const int blocks = (N + WMMA_M - 1) / WMMA_M;
    const int threads = 32; // WMMA requires 32 threads (one warp) per fragment

    wmma_dot_product<<<blocks, threads>>>(
        (const half*)A.data_ptr<at::Half>(),
        (const half*)B.data_ptr<at::Half>(),
        C.data_ptr<float>(),
        N,
        D
    );
}
