import torch
import asyncio
from collections import deque
import time
from core.config import CONFIG

class InferenceBatcher:
    """
    High-throughput dynamic batching engine for NKRE.
    Collects individual search requests and dispatches them in optimized chunks (e.g. 512).
    """
    def __init__(self, model, max_batch_size=512, wait_time_ms=5):
        self.model = model
        self.max_batch_size = max_batch_size
        self.wait_time_ms = wait_time_ms / 1000.0 # seconds
        self.queue = deque()
        self.loop = asyncio.get_event_loop()
        self._batch_task = None
        self._running = False

    async def start(self):
        """Starts the batching background worker."""
        if not self._running:
            self._running = True
            self._batch_task = asyncio.create_task(self._process_loop())

    async def _process_loop(self):
        """Background loop to process batches."""
        while self._running:
            if not self.queue:
                await asyncio.sleep(0.001)
                continue

            # Wait for more requests or max batch size
            start_time = time.time()
            batch = []
            while len(batch) < self.max_batch_size and (time.time() - start_time) < self.wait_time_ms:
                if self.queue:
                    batch.append(self.queue.popleft())
                else:
                    await asyncio.sleep(0.001)

            if batch:
                await self._dispatch_batch(batch)

    async def _dispatch_batch(self, batch):
        """Dispatches aggregated requests to the GPU."""
        queries, futures = zip(*batch)
        query_batch = torch.stack(queries)
        
        with torch.no_grad():
            # Inference through Encoder
            embeddings = self.model.encoder(query_batch)
            
        # Resolve all futures with the result
        for i, future in enumerate(futures):
            if not future.done():
                future.set_result(embeddings[i].unsqueeze(0))

    async def schedule(self, query_tensor):
        """Schedules a single query for batching and returns a future."""
        future = self.loop.create_future()
        self.queue.append((query_tensor, future))
        return await future

    async def stop(self):
        """Gracefully stops the batching engine."""
        self._running = False
        if self._batch_task:
            await self._batch_task
