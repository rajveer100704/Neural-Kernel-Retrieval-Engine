import torch

class PromptManager:
    """
    Handles context-aware prompt construction for NKRE RAG.
    Supports different templates for various LLMs (Mistral, LLaMA, GPT).
    """
    def __init__(self, model_type="mistral"):
        self.model_type = model_type

    def create_prompt(self, query, context_docs):
        """
        Formats retrieved context into a structured prompt.
        """
        context_str = "\n".join([f"- {d}" for d in context_docs])

        if self.model_type == "mistral":
            return f"<s>[INST] {context_str}\n\nQuestion: {query} [/INST]"
        elif self.model_type == "llama":
            return f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an AI assistant using retrieved context to answer questions.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nContext:\n{context_str}\n\nQuestion: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        else:
            # Generic fallback
            return f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer:"

    def __call__(self, query, context_docs):
        return self.create_prompt(query, context_docs)
