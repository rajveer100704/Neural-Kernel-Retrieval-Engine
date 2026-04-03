import time
import numpy as np
import torch
import statistics
from model.neural_kernel import NeuralKernel
from retrieval.faiss_index import FaissIndex
from core.config import CONFIG
from core.device import get_device

def run_benchmark(num_queries=1000, batch_size=32, db_size=100000):
    """
    Measures p50, p99 latency and total throughput (QPS).
    """
    device = get_device()
    print(f"Benchmarking on {device}...")

    # Setup
    model = NeuralKernel(CONFIG["input_dim"], CONFIG["embed_dim"], CONFIG["hidden_dim"]).to(device)
    model.eval()
    index = FaissIndex(dim=CONFIG["embed_dim"], use_gpu=CONFIG["use_gpu"])

    # Generate Synthetic Database
    print(f"Populating database with {db_size} vectors...")
    db_raw = torch.randn(db_size, CONFIG["input_dim"]).to(device)
    with torch.no_grad():
        db_embeddings = model.encoder(db_raw).cpu().numpy()
    index.add(db_embeddings)
    print("Database ready.")

    # Benchmark Loop
    latencies = []
    print(f"Running {num_queries} queries with batch_size={batch_size}...")
    start_time = time.time()

    for _ in range(num_queries // batch_size):
        q_raw = torch.randn(batch_size, CONFIG["input_dim"]).to(device)
        
        batch_start = time.time()
        with torch.no_grad():
            q_emb = model.encoder(q_raw).cpu().numpy()
        _, _ = index.search(q_emb, k=10)
        batch_end = time.time()
        
        # Batch latency per batch
        latencies.append((batch_end - batch_start) * 1000) # ms

    total_time = time.time() - start_time
    qps = num_queries / total_time

    # Compute Stats
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(0.95 * len(latencies))]
    p99 = latencies[int(0.99 * len(latencies))]

    print("-" * 30)
    print(f"Throughput (QPS): {qps:.2f}")
    print(f"Latency (Batch):")
    print(f"  P50: {p50:.2f} ms")
    print(f"  P95: {p95:.2f} ms")
    print(f"  P99: {p99:.2f} ms (NVIDIA Target: < 20ms)")
    print("-" * 30)

if __name__ == "__main__":
    run_benchmark()
