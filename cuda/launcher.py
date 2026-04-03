import torch
import numpy as np

# Try-except for local environments without CUDA compilation support
try:
    import cuda_kernels
except ImportError:
    cuda_kernels = None

def dot_product_cuda(A, B, mode=0, async_copy=False):
    """
    Python wrapper for Neural Kernel CUDA implementations.
    Modes: 0 (Basic), 1 (Warp), 2 (Tiled), 3 (WMMA)
    """
    if cuda_kernels is None:
        # Fallback to PyTorch
        return torch.sum(A * B, dim=-1)

    # FP16 check for WMMA (Mode 3)
    if mode == 3:
        A = A.half()
        B = B.half()
        # Output stays float32 for precision as defined in kernel
    
    # 1. Pinned Memory & Async (Phase 3 Optimization)
    # Using non_blocking=True and pinned memory can improve memory bandwidth utilization.
    if async_copy and A.device.type == 'cpu':
        A = A.pin_memory().to('cuda', non_blocking=True)
        B = B.pin_memory().to('cuda', non_blocking=True)
    
    A = A.contiguous()
    B = B.contiguous()

    N, D = A.shape
    C = torch.empty(N, device=A.device, dtype=torch.float32)

    cuda_kernels.forward(A, B, C, mode)

    return C

def fused_nkre_op(X_q, X_db, W):
    """
    Fused Encoder Final Layer + Similarity (Neural Kernel fusion).
    Combines projection and similarity into one GPU pass.
    """
    if cuda_kernels is None:
        # Fallback: manually compute
        Z_q = torch.matmul(X_q, W)
        Z_db = torch.matmul(X_db, W)
        return torch.sum(Z_q * Z_db, dim=-1)

    X_q = X_q.contiguous()
    X_db = X_db.contiguous()
    W = W.contiguous()

    N = X_db.size(0)
    C = torch.empty(N, device=X_db.device, dtype=torch.float32)

    cuda_kernels.fused_forward(X_q, X_db, W, C)

    return C

def benchmark_all_kernels(A, B):
    """
    Validation comparison: Baseline vs Warp vs Tiled vs WMMA.
    Checks numerical correctness (atol=1e-4).
    """
    modes = {0: "Basic", 1: "Warp", 2: "Tiled", 3: "WMMA"}
    pytorch_out = torch.sum(A * B, dim=-1)

    results = {}
    for mode, name in modes.items():
        cuda_out = dot_product_cuda(A, B, mode=mode)
        correct = torch.allclose(pytorch_out, cuda_out, atol=1e-4)
        print(f"[{name}] Correctness Check: {correct}")
        results[name] = correct
    
    return results
