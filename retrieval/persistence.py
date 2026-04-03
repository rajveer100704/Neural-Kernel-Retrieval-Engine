import faiss
import os

class IndexPersistence:
    """
    Handles saving and loading of the FAISS index to disk.
    Ensures zero rebuild time for large-scale retrieval.
    """
    def __init__(self, path="data/index.faiss"):
        self.path = path

    def save(self, index):
        """Native binary serialization for performance."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        # Handle CPU vs GPU FAISS index migration
        if hasattr(index, 'is_trained'): # Basic check for index object
            # If it's a GPU index, move to CPU before saving
            if "Gpu" in str(type(index)):
                index = faiss.index_gpu_to_cpu(index)
            faiss.write_index(index, self.path)
            print(f"Index successfully saved to {self.path}")

    def load(self):
        """Loads and returns the index from disk."""
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Index not found at {self.path}")
        return faiss.read_index(self.path)
