import json
import os

class MetadataStore:
    """
    Persistent metadata store for NKRE.
    Supports timestamps, source tracking, and tags.
    """
    def __init__(self, path="data/meta.json"):
        self.path = path

    def save(self, metadata):
        """Serializes metadata dict to JSON."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(metadata, f)

    def load(self):
        """Loads metadata from disk."""
        if not os.path.exists(self.path):
            return {}
        with open(self.path, "r") as f:
            return json.load(f)
