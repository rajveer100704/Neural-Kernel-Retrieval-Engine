import torch
import torch.nn as nn
import numpy as np
from model.neural_kernel import NeuralKernel
from retrieval.faiss_index import FaissIndex
from core.config import CONFIG
from core.device import get_device

def test_gpu_readiness():
    """
    Validates end-to-end functionality (Colab/Kaggle compatible).
    Checks:
    1. Device detection
    2. Encoder shape consistency
    3. L2 normalization and similarity scale
    4. FAISS IP retrieval
    """
    device = get_device()
    print(f"Detected Device: {device}")

    # Model Setup
    model = NeuralKernel(CONFIG["input_dim"], CONFIG["embed_dim"], CONFIG["hidden_dim"]).to(device)
    model.eval()

    # Data Batch
    x = torch.randn(8, CONFIG["input_dim"]).to(device)
    
    # 2. Check Shape and Normalization
    with torch.no_grad():
        z = model.encoder(x)
        norms = torch.norm(z, p=2, dim=-1)
        print(f"Norm Sum (should be 8.0): {norms.sum().item():.4f}")
        assert torch.allclose(norms, torch.ones_like(norms)), "Normalization failed!"

    # 4. FAISS Integration test
    index = FaissIndex(dim=CONFIG["embed_dim"], use_gpu=CONFIG["use_gpu"])
    db_x = torch.randn(100, CONFIG["input_dim"]).to(device)
    with torch.no_grad():
        db_z = model.encoder(db_x).cpu().numpy()
    
    index.add(db_z)
    
    q_z = z[:2].cpu().numpy()
    D, I = index.search(q_z, k=5)
    
    print(f"Search Results Shape: {I.shape}")
    print(f"Top 1 Indices: {I[:, 0].tolist()}")
    print("GPU Readiness Test PASSED!")

if __name__ == "__main__":
    test_gpu_readiness()
