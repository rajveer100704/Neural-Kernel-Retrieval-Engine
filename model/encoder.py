import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    """
    Learns raw representation projection into stable metric space (L2 norm).
    """
    def __init__(self, input_dim=128, embed_dim=128, hidden_dim=512):
        super(Encoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        """
        Projects input and applies L2 normalization to ensure stable similarity
        computation via dot products (Inner Product).
        """
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)
