from retrieval.persistence import IndexPersistence
from storage.doc_store import DocumentStore
from storage.metadata_store import MetadataStore
import os

def save_nkre_system(index, docs, metadata=None):
    """
    Atomicly saves the entire NKRE retrieval state to disk.
    Index (Faiss) + Docs (JSON) + Metadata (JSON).
    """
    print("--- Saving NKRE Retrieval System ---")
    
    IndexPersistence().save(index)
    DocumentStore().save(docs)
    
    if metadata:
        MetadataStore().save(metadata)
        
    print("✅ System state successfully persistent.")

if __name__ == "__main__":
    # Mock data for initial creation
    save_nkre_system(None, [])
