#include <torch/extension.h>
#include <vector>

/**
 * Interface with CUDA kernels from PyTorch.
 * Forward declarations of launch functions.
 */

void launch_dot_product_kernel(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
);

void launch_dot_product_warp(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
);

void launch_dot_product_tiled(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
);

void launch_dot_product_wmma(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int N,
    int D
);

void launch_fused_linear_dot(
    torch::Tensor X_q,
    torch::Tensor X_db,
    torch::Tensor W,
    torch::Tensor C,
    int input_dim,
    int output_dim,
    int N
);

// Python wrapper dispatcher
void forward(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    int mode
) {
    const int N = A.size(0);
    const int D = A.size(1);

    if (mode == 0) {
        launch_dot_product_kernel(A, B, C, N, D);
    } else if (mode == 1) {
        launch_dot_product_warp(A, B, C, N, D);
    } else if (mode == 2) {
        launch_dot_product_tiled(A, B, C, N, D);
    } else if (mode == 3) {
        launch_dot_product_wmma(A, B, C, N, D);
    }
}

// Special dispatcher for Fused mode
void fused_forward(
    torch::Tensor X_q,
    torch::Tensor X_db,
    torch::Tensor W,
    torch::Tensor C
) {
    const int N = X_db.size(0);
    const int input_dim = X_db.size(1);
    const int output_dim = W.size(1);

    launch_fused_linear_dot(X_q, X_db, W, C, input_dim, output_dim, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Neural Kernel Dot Product (CUDA)");
    m.def("fused_forward", &fused_forward, "Fused Linear + Similarity (CUDA)");
}
