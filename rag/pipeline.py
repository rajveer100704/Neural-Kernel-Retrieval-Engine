import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.neural_kernel import NeuralKernel
from retrieval.faiss_index import FaissIndex
from retrieval.persistence import IndexPersistence
from storage.doc_store import DocumentStore
from core.config import CONFIG
from core.device import get_device

class NKRE_RAG:
    """
    Retrieval-Augmented Generation using Neural Kernel Retrieval Engine.
    Now with full Persistence and Document Store support.
    """
    def __init__(self, model_id="mistralai/Mistral-7B-v0.1", device=None, load_existing=False):
        self.device = device or get_device()
        
        # 1. Load Neural Kernel Retriever
        self.retriever = NeuralKernel(
            CONFIG["input_dim"], 
            CONFIG["embed_dim"], 
            CONFIG["hidden_dim"]
        ).to(self.device).eval()
        
        # Persistence Layer
        self.persistence = IndexPersistence()
        self.doc_store = DocumentStore()
        
        if load_existing:
            # Atomic Load
            self.index = FaissIndex(dim=CONFIG["embed_dim"], use_gpu=CONFIG["use_gpu"])
            self.index.index = self.persistence.load()
            self.documents = self.doc_store.load()
        else:
            self.index = FaissIndex(dim=CONFIG["embed_dim"], use_gpu=CONFIG["use_gpu"])
            self.documents = []

        # 2. Load LLM (Reasoning Layer)
        # Using 4-bit/8-bit quantization is recommended for local GPUs
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
            device_map="auto"
        )

    def save_state(self):
        """Serializes the current retrieval state to disk."""
        self.persistence.save(self.index.index)
        self.doc_store.save(self.documents)
        print("✅ RAG Retrieval state saved.")

    def add_to_index(self, texts, embeddings_raw):
        """Populates the retrieval database."""
        self.documents.extend(texts)
        q_tensor = torch.tensor(embeddings_raw).float().to(self.device)
        with torch.no_grad():
            z = self.retriever.encoder(q_tensor).cpu().numpy()
        self.index.add(z)

    def retrieve(self, query_raw, k=5):
        """Neural Kernel Search."""
        q_tensor = torch.tensor(query_raw).float().to(self.device).unsqueeze(0)
        with torch.no_grad():
            z = self.retriever.encoder(q_tensor).cpu().numpy()
        
        D, I = self.index.search(z, k=k)
        # Link Faiss ID -> Persistent Doc Store
        return [self.documents[i] for i in I[0] if i != -1]

    def answer(self, query_text, query_raw):
        """End-to-end RAG flow."""
        context_docs = self.retrieve(query_raw, k=3)
        context_str = "\n".join([f"- {d}" for d in context_docs])

        prompt = f"""<s>[INST] Use the following context to answer the question:
{context_str}

Question: {query_text} [/INST]
Answer:"""

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.llm.generate(**inputs, max_new_tokens=256)
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:")[1].strip()
