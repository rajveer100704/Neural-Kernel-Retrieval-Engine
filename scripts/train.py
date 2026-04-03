import torch
import torch.nn as nn
import torch.optim as optim
from model.neural_kernel import NeuralKernel
from core.config import CONFIG
from core.device import get_device

def triplet_loss(anchor, positive, negative, model, margin=1.0):
    """
    Standard triplet loss for metric learning.
    Ensures anchor-positive distance is smaller than anchor-negative.
    """
    pos_score = model(anchor, positive) # K(a, p) should be high
    neg_score = model(anchor, negative) # K(a, n) should be low
    
    # Since we use dot-product similarity (Inner Product):
    # Loss = max(0, margin + neg_score - pos_score)
    loss = torch.relu(margin + neg_score - pos_score)
    return loss.mean()

def train_nkre(epochs=10):
    device = get_device()
    print(f"Starting training on {device}...")

    # Initialize Model
    model = NeuralKernel(
        CONFIG["input_dim"], 
        CONFIG["embed_dim"], 
        CONFIG["hidden_dim"]
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
    model.train()

    # Training Loop (Synthetic Data)
    for epoch in range(epochs):
        # Generate random triplets
        # In real-world, these would be relevant/non-relevant document pairs.
        anchor = torch.randn(CONFIG["batch_size"], CONFIG["input_dim"]).to(device)
        pos = anchor + torch.randn_like(anchor) * 0.1 # Positive is anchor + noise
        neg = torch.randn_like(anchor)               # Negative is random noise

        optimizer.zero_grad()
        loss = triplet_loss(anchor, pos, neg, model, margin=CONFIG["margin"])
        loss.backward()
        optimizer.step()

        if epoch % 2 == 0:
            print(f"Epoch [{epoch}/{epochs}] | Loss: {loss.item():.4f}")

    # Save Checkpoint
    torch.save(model.state_dict(), CONFIG["model_path"])
    print(f"Training complete. Model saved to {CONFIG["model_path"]}")

if __name__ == "__main__":
    train_nkre()
