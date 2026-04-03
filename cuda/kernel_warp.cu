#include <cuda_runtime.h>
#include <torch/extension.h>

/**
 * Warp-level reduction sum using binary shuffle.
 * This is significantly faster for small reductions within a warp.
 */
__inline__ __device__
float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

extern "C" __global__
void dot_product_warp(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int N,
    int D
) {
    // Each block processes ONE row (vector)
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x;
    float sum = 0.0f;

    // Strided loop across the vector dimension using all threads in the block
    for (int i = tid; i < D; i += blockDim.x) {
        sum += A[row * D + i] * B[row * D + i];
    }

    // Reduce sum within the block
    // 1. Warp reduction
    sum = warpReduceSum(sum);

    // 2. Shared memory across warps in a block (if blockDim > 32)
    static __shared__ float shared[32]; // Max 32 warps (1024 threads)
    int lane = tid % 32;
    int wid = tid / 32;

    if (lane == 0) shared[wid] = sum;

    __syncthreads();

    // Final warp reduction for block-wide result
    sum = (tid < blockDim.x / 32.0) ? shared[lane] : 0;
    if (wid == 0) sum = warpReduceSum(sum);

    if (tid == 0)
        C[row] = sum;
}

// Launch wrapper for kernel_warp.cu
void launch_dot_product_warp(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
) {
    const int threads = 256; // Larger block for warp reduction
    const int blocks = N;

    dot_product_warp<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N,
        D
    );
}
