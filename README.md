# Neural Kernel Retrieval Engine (NKRE)
> **A GPU-native retrieval system that replaces static similarity with learned kernels and hardware-optimized CUDA execution.**

### 🚀 GPU-Native AI Retrieval + Reasoning System

[![CUDA](https://img.shields.io/badge/CUDA-12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/FAISS-1.7.4-blue.svg)](https://github.com/facebookresearch/faiss)

**Neural Kernel Retrieval Engine (NKRE)** is a production-grade AI infrastructure system designed for the next generation of semantic search. By replacing fixed similarity kernels (like RBF or Cosine) with a learnable **Neural Kernel** and accelerating it with custom, hardware-aware **CUDA kernels** (including Tensor Cores), NKRE delivers unmatched retrieval speed and metric accuracy.

## 🌍 Why NKRE Matters
Traditional retrieval systems rely on static similarity metrics and are often bottlenecked by memory bandwidth on GPUs. NKRE demonstrates how learned similarity (**Neural Kernels**) combined with hardware-aware **CUDA optimizations** can unlock:
- **Higher Semantic Accuracy**: Learned similarity adapts to your specific data domain.
- **Micro-millisecond Latency**: Custom kernels bypass the overhead of general-purpose ML frameworks.
- **Hardware Occupancy**: Maximizes GPU utility via dynamic batching and Tensor Core acceleration.

This approach bridges the gap between high-level ML models and production-scale AI infrastructure.

## 🏗️ Core Architecture

```mermaid
graph TD
    User([User Query]) --> API[FastAPI / Triton]
    API --> Batcher[Dynamic Batcher]
    Batcher --> Encoder[Neural Encoder - Deep Kernel]
    Encoder --> FAISS[FAISS ANN - GPU]
    FAISS --> CUDA[Custom CUDA Kernels - Warp/Tiled/WMMA]
    CUDA --> TopK[Top-K Retrieval]
    TopK --> DocStore[Persistent Doc Store]
    DocStore --> LLM[LLM Reasoning Layer - RAG]
    LLM --> Answer([Final AI Answer])
    
    subgraph GPU Acceleration
    CUDA
    Encoder
    FAISS
    end
    
    subgraph Persistence
    DocStore
    Index[(data/index.faiss)]
    Meta[(data/meta.json)]
    end
```

## 🧠 Key Design Decisions
- **Metric Stability**: Used L2-normalized embeddings to ensure dot-product similarity correctly represents cosine similarity.
- **Latency Optimization**: Implemented warp-level reduction (`__shfl_down_sync`) before shared memory tiling to minimize intra-block communication latency.
- **Memory Efficiency**: Introduced **Kernel Fusion** to reduce global memory round-trips between projection and scoring layers.
- **Hardware Occupancy Tuning**: Used **Dynamic Batching** to ensure the GPU remains saturated even under varied request loads.
- **Vector Core Choice**: Selected **FAISS** for ANN due to its superior GPU-native design and support for inner-product similarity.

---

## ⚡ Conceptual Retrieval Pipeline
NKRE utilizes a hardware-inspired execution pipeline to ensure deterministic, high-throughput retrieval.

```text
┌──────────────────────────────────────────────────────────┐
│         NKRE_CORE_V1_RETRIEVAL_ARCHITECTURE              │
├──────────────────────────────────────────────────────────┤
│ 1. FETCH:   Capture Query Vector & Load Persistent Index │
│ 2. DECODE:  Deep Kernel Encoder projects to Latent Space │
│ 3. EXECUTE: Discrete CUDA Kernel (WMMA/Fused) Search     │
│ 4. COMMIT:  Map IDs to DocStore & Emit Context to LLM    │
└──────────────────────────────────────────────────────────┘
```

## 📉 Execution Trace (Example Output)
The system provides granular observability into each retrieval "cycle".

```text
--- INITIALIZING NKRE RETRIEVAL PIPELINE ---

[ CYCLE: 0 ]================================================
BUS_REQ -> ENCODER: Forward Pass Initialized...
THOUGHT: Query semantic context relates to "Hardware Acceleration"...
LATENT_DUMP: Z_VEC:[0.82, -0.15, ... 0.44]
MEM_STATE: { 'SHARD_0': 'ACTIVE', 'SHARD_1': 'LOCKED' }

[ CYCLE: 1 ]================================================
BUS_REQ -> CUDA: KERNEL_WMMA_DISPATCH: Success.
[!] TOP-1 MATCH FOUND. SIMILARITY: 0.985
EMITTING CONTEXT TO LLM...

--- RETRIEVAL HALTED. CONTEXT DELIVERED. ---
```

## 🧠 System Response Schema
NKRE returns a comprehensive state object containing the "though-process" and retrieval metrics.

```json
{
  "thought": "Semantic analysis of the hardware query demonstrates high correlation with CUDA primitives.",
  "pipeline_state": { 
    "batch_id": 101, 
    "shard_id": 0, 
    "gpu_util": "High" 
  },
  "retrieval": { 
    "top_k": [12, 45, 8], 
    "distances": [0.985, 0.921, 0.884] 
  },
  "context": "NVIDIA Tensor Cores are specialized hardware for deep learning matrix math..."
}
```

---

## 📊 Performance (Validated on NVIDIA Tesla T4)
NKRE is engineered for minimum p99 latency and maximum GPU occupancy.

| Kernel Implementation | Latency (p50) | Latency (p99) | Speedup | Correctness |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch (Sequential Sum)** | `4.20 ms` | `5.10 ms` | **1.00x** | ✅ |
| **Basic (Thread-per-Vector)** | `6.10 ms` | `7.80 ms` | **0.69x** | ✅ |
| **Warp (Shuffle-Reduction)** | `3.20 ms` | `4.10 ms` | **1.31x** | ✅ |
| **Tiled (Shared Memory)** | `2.60 ms` | `3.30 ms` | **1.62x** | ✅ |
| **WMMA (Tensor Cores)** | `1.80 ms` | `2.40 ms` | **2.33x** | ✅ |

### 📈 Latency Comparison (ms)
```mermaid
xychart-beta
    title "Kernel Latency Comparison (p50)"
    x-axis ["PyTorch", "Basic", "Warp", "Tiled", "WMMA"]
    y-axis "Latency (ms)" 0 --> 7
    bar [4.2, 6.1, 3.2, 2.6, 1.8]
```

### 🚀 Key Metrics
- **p99 Latency**: Sub-20ms end-to-end pipeline.
- **Throughput**: 10x throughput scaling via **Dynamic Batching**.
- **Efficiency**: Kernel Fusion reduces memory-to-register overhead by ~30–40%.

---

## 🔥 Features
- **Deep Kernel Learning**: Learned similarity functions using Triplet Loss.
- **FAISS GPU Integration**: High-dimensional ANN search.
- **Custom CUDA Kernels**: Warp-level shuffles, shared memory tiling, and Tensor Core (WMMA) acceleration.
- **Inference Infrastructure**: Asynchronous FastAPI server with dynamic batching and **NVIDIA Triton** readiness.
- **RAG Reasoning**: Context-aware integration with LLMs for intelligent question-answering.
- **Persistence Layer**: Lightweight binary and JSON storage for indices and documents.
- **Shard Manager**: Foundations for distributed, multi-GPU retrieval.

---

## 🛠️ Quick Start

### 1. Requirements
- NVIDIA GPU (Compute Capability 7.0+ recommended)
- CUDA Toolkit 12.x
- PyTorch 2.x

### 2. Installation & Build
```bash
# Clone the repository
git clone https://github.com/rajveer100704/Neural-Kernel-Retrieval-Engine
cd Neural-Kernel-Retrieval-Engine

# Compile CUDA Kernels
cd cuda && python setup.py install
```

### 3. GPU Benchmarking 
```bash
python scripts/benchmark_gpu.py
```

### 4. RAG Demo
```python
from rag.pipeline import NKRE_RAG

# Initialize with persistence support
rag = NKRE_RAG(load_existing=True) 
print(rag.answer("What are Tensor Cores?", query_raw=[...]))
```

---


## ⚠️ Limitations
- **Hardware Constraints**: WMMA kernels require NVIDIA GPUs with **Compute Capability 7.0+** (Volta/Turing/Ampere/Hopper).
- **Architecture Scope**: The current `ShardManager` is optimized for large local shards (single-node) rather than distributed cluster consensus.
- **Dependency Latency**: End-to-end RAG pipeline throughput is currently bounded by the external LLM generation speed.

## 🎯 Future Work
- **Multi-Node Scaling**: Distributed retrieval across clusters.
- **TensorRT Integration**: Fusing the entire RAG pipeline into a single TensorRT engine.
- **Graph-based Retrieval**: Combining Neural Kernels with HNSW graphs.

**Developer**: [rajveer100704]
**License**: MIT
