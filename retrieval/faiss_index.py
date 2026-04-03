import faiss
import numpy as np
import torch
import logging

class FaissIndex:
    """
    High-performance vector retrieval with seamless CPU+GPU fallback.
    Standardized for NVIDIA-grade systems.
    """
    def __init__(self, dim, use_gpu=True):
        self.dim = dim
        self.use_gpu = use_gpu
        self.logger = logging.getLogger("NKRE.retrieval")

        # Initial CPU Index (Inner Product for Cosine Similarity on normalized vectors)
        self.index = faiss.IndexFlatIP(self.dim)

        if self.use_gpu and torch.cuda.is_available():
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                self.logger.info("FAISS Index successfully moved to GPU.")
            except Exception as e:
                self.logger.warning(f"FAISS GPU migration failed: {str(e)}. Falling back to CPU.")
        else:
            self.logger.info("Using FAISS CPU implementation.")

    def add(self, embeddings):
        """
        Adds normalized embeddings to index.
        Input: embeddings (N, D) - numpy array
        """
        if not isinstance(embeddings, np.ndarray):
            embeddings = embeddings.astype('float32')
        self.index.add(embeddings)

    def search(self, queries, k=10):
        """
        Retrieves Top-K neighbors for batch queries.
        Input: queries (B, D) - numpy array
        Returns: D (B, K) distances, I (B, K) indices
        """
        if not isinstance(queries, np.ndarray):
            queries = queries.astype('float32')
        return self.index.search(queries, k)

    def save(self, path):
        # Convert to CPU index for persistence
        cpu_index = faiss.index_gpu_to_cpu(self.index) if self.use_gpu else self.index
        faiss.write_index(cpu_index, path)

    def load(self, path):
        self.index = faiss.read_index(path)
        if self.use_gpu and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
