import json
import os

class DocumentStore:
    """
    Persistent mapping of FAISS vector IDs to original text.
    Critical for context retrieval in RAG systems.
    """
    def __init__(self, path="data/docs.json"):
        self.path = path

    def save(self, docs):
        """Serializes document list to JSON."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(docs, f)

    def load(self):
        """Loads docs from disk."""
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r") as f:
            return json.load(f)
