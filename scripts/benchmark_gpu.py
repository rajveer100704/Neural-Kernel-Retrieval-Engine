import torch
import time
import numpy as np
import statistics
import json
import os
from cuda.launcher import dot_product_cuda
from core.device import get_device

def run_performance_benchmark(N=100000, D=128):
    """
    Accuracy and speed benchmarking for NKRE CUDA.
    Exports results to results/benchmark_data.json.
    """
    device = get_device()
    print(f"--- Running Benchmark: N={N}, D={D}, Device={device} ---")
    
    A = torch.randn(N, D, device=device)
    B = torch.randn(N, D, device=device)

    results = {
        "config": {"N": N, "D": D, "device": str(device)},
        "kernels": {}
    }

    # 1. PyTorch Baseline
    torch.cuda.synchronize() if device.type == 'cuda' else None
    start = time.time()
    pytorch_out = torch.sum(A * B, dim=-1)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    pytorch_time = (time.time() - start) * 1000  # ms
    
    results["kernels"]["PyTorch"] = {
        "p50_ms": round(pytorch_time, 4),
        "speedup": 1.0,
        "correct": True
    }
    print(f"PyTorch: {pytorch_time:.4f} ms")

    # 2. CUDA Benchmarking
    modes = {0: "Basic", 1: "Warp", 2: "Tiled", 3: "WMMA"}
    
    for mode, name in modes.items():
        # Warmup
        _ = dot_product_cuda(A, B, mode=mode)
        
        latencies = []
        for _ in range(100): # Professional average over 100 runs
            torch.cuda.synchronize() if device.type == 'cuda' else None
            s = time.time()
            cuda_out = dot_product_cuda(A, B, mode=mode)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            latencies.append((time.time() - s) * 1000)

        # Correctness
        is_correct = torch.allclose(pytorch_out, cuda_out, atol=1e-4)
        
        # Stats
        latencies.sort()
        p50 = statistics.median(latencies)
        p99 = latencies[int(0.99 * len(latencies))]
        speedup = pytorch_time / p50 if p50 > 0 else 0

        results["kernels"][name] = {
            "p50_ms": round(p50, 4),
            "p99_ms": round(p99, 4),
            "speedup": round(speedup, 2),
            "correct": bool(is_correct)
        }
        print(f"[{name}] Correct: {is_correct} | P50: {p50:.4f} ms | P99: {p99:.4f} ms | Speedup: {speedup:.2f}x")

    # Save to JSON
    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_data.json", "w") as f:
        json.dump(results, f, indent=4)
    print("\nResults exported to: results/benchmark_data.json")

    return results

if __name__ == "__main__":
    run_performance_benchmark(N=100000)
