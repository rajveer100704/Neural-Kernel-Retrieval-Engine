from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional
import torch
import numpy as np
import time
import asyncio
import uuid
from model.neural_kernel import NeuralKernel
from retrieval.faiss_index import FaissIndex
from api.inference_batcher import InferenceBatcher
from core.config import CONFIG
from core.device import get_device

app = FastAPI(title="NKRE High-Performance Retrieval API")

# Initialize Model and Batcher
device = get_device()
model = NeuralKernel(
    CONFIG["input_dim"], 
    CONFIG["embed_dim"], 
    CONFIG["hidden_dim"]
).to(device).eval()

index = FaissIndex(dim=CONFIG["embed_dim"], use_gpu=CONFIG["use_gpu"])
batcher = InferenceBatcher(model)

# Startup/Shutdown
@app.on_event("startup")
async def startup_event():
    await batcher.start()
    print("Inference Batcher started.")

@app.on_event("shutdown")
async def shutdown_event():
    await batcher.stop()
    print("Inference Batcher stopped.")

# Data Models
class SearchRequest(BaseModel):
    query: List[float]
    top_k: Optional[int] = 5

class SearchResponse(BaseModel):
    query_id: str
    matches: List[int]
    distances: List[float]
    latency_ms: float

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    High-concurrency search endpoint.
    Uses dynamic batching and asynchronous inference.
    """
    start_time = time.time()
    query_id = str(uuid.uuid4())

    try:
        # Convert to tensor and offload to batcher
        query_tensor = torch.tensor(request.query).float().to(device)
        
        # 1. Batch Inference (Asynchronous Future)
        embedding = await batcher.schedule(query_tensor)
        
        # 2. Vector Search (Faiss)
        embedding_np = embedding.cpu().numpy()
        distances, indices = index.search(embedding_np, k=request.top_k)
        
        latency = (time.time() - start_time) * 1000
        
        return SearchResponse(
            query_id=query_id,
            matches=indices[0].tolist(),
            distances=distances[0].tolist(),
            latency_ms=round(latency, 2)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def status():
    """Returns the current queue and hardware status."""
    return {
        "status": "online",
        "device": str(device),
        "queue_size": batcher.queue.qsize() if hasattr(batcher, "queue") else 0,
        "active_index_size": index.index.ntotal
    }
