#include <cuda_runtime.h>
#include <torch/extension.h>

#define TILE_SIZE 32

/**
 * Tiled dot product using Shared Memory.
 * Minimizes global memory bandwidth by loading shards into tiles.
 */
extern "C" __global__
void dot_product_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int N,
    int D
) {
    // Each block processes ONE row
    int row = blockIdx.x;
    if (row >= N) return;

    __shared__ float tileA[TILE_SIZE];
    __shared__ float tileB[TILE_SIZE];

    int tid = threadIdx.x;
    float total_sum = 0.0f;

    // Tile across vector dimension
    for (int t = 0; t < D; t += TILE_SIZE) {
        // Load into tiles
        if (t + tid < D) {
            tileA[tid] = A[row * D + t + tid];
            tileB[tid] = B[row * D + t + tid];
        } else {
            tileA[tid] = 0.0f;
            tileB[tid] = 0.0f;
        }

        __syncthreads(); // Wait for all threads to fill the tile

        // Compute dot product for this tile
        total_sum += tileA[tid] * tileB[tid];

        __syncthreads(); // Wait before moving to next tile
    }

    // Warp reduction for final result
    for (int offset = 16; offset > 0; offset /= 2)
        total_sum += __shfl_down_sync(0xffffffff, total_sum, offset);

    if (tid == 0)
        C[row] = total_sum;
}

// Launch wrapper for kernel_tiled.cu
void launch_dot_product_tiled(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
) {
    const int threads = TILE_SIZE; // One thread per tile element
    const int blocks = N;

    dot_product_tiled<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N,
        D
    );
}
