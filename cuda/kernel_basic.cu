#include <cuda_runtime.h>
#include <stdio.h>

extern "C" __global__
void dot_product_kernel(
    const float* A,
    const float* B,
    float* C,
    int N,
    int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float sum = 0.0f;

    // Direct loop (baseline - poor memory coalescing if D is small, 
    // but here we process whole vectors per thread)
    for (int i = 0; i < D; i++) {
        sum += A[idx * D + i] * B[idx * D + i];
    }

    C[idx] = sum;
}

// Launch wrapper for kernel_basic.cu
void launch_dot_product_kernel(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
) {
    const int threads = 128;
    const int blocks = (N + threads - 1) / threads;

    dot_product_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N,
        D
    );
}
