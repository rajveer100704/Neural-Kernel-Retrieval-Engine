import triton_python_backend_utils as pb_utils
import numpy as np
import torch
from model.encoder import Encoder
from core.config import CONFIG

class TritonPythonModel:
    """
    Triton Python Backend for NKRE.
    Optimized for GPU (T4) with automatic batching.
    """
    def initialize(self, args):
        """Initializes the Neural Kernel Encoder."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Encoder(
            CONFIG["input_dim"], 
            CONFIG["embed_dim"], 
            CONFIG["hidden_dim"]
        ).to(self.device).eval()
        
        # Load weights if available
        # self.model.load_state_dict(torch.load(CONFIG["model_path"]))

    def execute(self, requests):
        """Processes Triton batch requests."""
        responses = []
        for request in requests:
            # 1. Get input tensor
            input_tensor = pb_utils.get_input_tensor_by_name(request, "QUERY")
            query_np = input_tensor.as_numpy()
            query_torch = torch.from_numpy(query_np).float().to(self.device)

            with torch.no_grad():
                # 2. Forward pass (Batch)
                embedding = self.model(query_torch)
                embedding_np = embedding.cpu().numpy()

            # 3. Create response
            out_tensor = pb_utils.Tensor("EMBEDDING", embedding_np)
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))

        return responses

    def finalize(self):
        """Clean up."""
        print('NKRE Triton-Model Finalized.')
