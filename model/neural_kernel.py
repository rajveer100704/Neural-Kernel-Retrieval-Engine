import torch
import torch.nn as nn
from .encoder import Encoder

class NeuralKernel(nn.Module):
    """
    Learns similarity function instead of predefined kernel (e.g., RBF).
    K(x1, x2) = <phi(x1), phi(x2)> where phi is the neural encoder.
    """
    def __init__(self, input_dim=128, embed_dim=128, hidden_dim=512):
        super(NeuralKernel, self).__init__()
        self.encoder = Encoder(input_dim, embed_dim, hidden_dim)

    def forward(self, x1, x2):
        """
        Computes neural kernel similarity via dot product (Inner Product)
        on normalized embeddings.
        Input: x1 (B, D), x2 (B, D)
        Output: similarity score (B, )
        """
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        return torch.sum(z1 * z2, dim=-1)

    def batch_similarity(self, queries, database):
        """
        Computes all-to-all similarity (B, D) x (N, D).
        Useful for reranking or manual verification.
        """
        z_q = self.encoder(queries)      # (B, d)
        z_db = self.encoder(database)    # (N, d)
        return torch.matmul(z_q, z_db.T) # (B, N)
