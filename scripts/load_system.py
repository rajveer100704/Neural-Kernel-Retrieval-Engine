from retrieval.persistence import IndexPersistence
from storage.doc_store import DocumentStore
from storage.metadata_store import MetadataStore
import os

def load_nkre_system():
    """
    Atomicly loads the entire NKRE retrieval state from disk.
    Zero-rebuild retrieval.
    """
    print("--- Loading NKRE Retrieval System ---")
    
    try:
        index = IndexPersistence().load()
        docs = DocumentStore().load()
        meta = MetadataStore().load()
        
        print(f"✅ System Load: {index.ntotal} vectors | {len(docs)} documents.")
        return index, docs, meta
        
    except Exception as e:
        print(f"❌ Load Error: {e}. Falling back to empty system.")
        return None, [], {}

if __name__ == "__main__":
    load_nkre_system()
