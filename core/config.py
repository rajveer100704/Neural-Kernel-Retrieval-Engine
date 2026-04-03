import torch
import os

# Configuration for Neural Kernel Retrieval Engine (NKRE)
CONFIG = {
    "input_dim": 128,          # Sample input dimension
    "embed_dim": 128,          # Dimension of learned embeddings
    "hidden_dim": 512,         # Hidden layers in encoder
    "batch_size": 32,          # Training batch size
    "lr": 1e-3,                # Learning rate
    "margin": 1.0,             # Triplet loss margin
    "use_gpu": True,           # Enable GPU where available
    "model_path": "data/model.pt",
    "index_path": "data/faiss.index"
}

def get_config():
    return CONFIG
