import heapq
import numpy as np

class ShardManager:
    """
    Manages search across multiple FAISS indices (shards).
    Enables distributed retrieval and multi-GPU load balancing conceptually.
    """
    def __init__(self, indices):
        """
        :param indices: List of FaissIndex objects.
        """
        self.indices = indices

    def search(self, query_embedding, k=10):
        """
        Performs search on all shards and merges results to find global top-k.
        """
        all_results = []
        
        # 1. Gather results from each shard
        for shard_idx, index_obj in enumerate(self.indices):
            # Each index_obj.search returns (D, I) where D: distances, I: indices
            D, I = index_obj.search(query_embedding, k=k)
            
            for dist, idx in zip(D[0], I[0]):
                if idx != -1: # Ignore empty matches
                    all_results.append((dist, idx, shard_idx))

        # 2. Global Top-K Merge
        # FAISS inner-product: higher is better. L2: lower is better.
        # Assuming Inner Product/Cosine Similarity for NKRE.
        top_k = heapq.nlargest(k, all_results, key=lambda x: x[0])

        merged_distances = [x[0] for x in top_k]
        merged_indices = [x[1] for x in top_k]
        
        # To handle global index mapping, you'd typically add an offset 
        # or use a global ID store. For now, we return absolute top-k.
        return np.array([merged_distances]), np.array([merged_indices])

    def add_shard(self, index_obj):
        """Adds a new shard to the manager."""
        self.indices.append(index_obj)
