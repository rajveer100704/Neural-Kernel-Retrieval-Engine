import asyncio
import uuid
import time
from core.config import CONFIG

class NKREStreamQueue:
    """
    Asynchronous Streaming Queue for NKRE.
    Handles burst traffic and provides request-response tracking for high-concurrency.
    """
    def __init__(self, max_concurrent=1000):
        self.queue = asyncio.Queue(maxsize=max_concurrent)
        self.results = {}
        self.lock = asyncio.Lock()

    async def enqueue(self, query_id, query_data):
        """Enqueues a new search request."""
        await self.queue.put((query_id, query_data, time.time()))
        
    async def dequeue(self):
        """Dequeues a request for processing."""
        return await self.queue.get()

    async def set_result(self, query_id, result):
        """Stores the result of a query."""
        async with self.lock:
            self.results[query_id] = {
                "data": result,
                "timestamp": time.time()
            }

    async def get_result(self, query_id, timeout=10.0):
        """Wait for a specific query result (Polling or Event-driven)."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            async with self.lock:
                if query_id in self.results:
                    return self.results.pop(query_id)
            await asyncio.sleep(0.01)
        return None

    def size(self):
        return self.queue.qsize()

# Global instance for the server
stream_queue = NKREStreamQueue()
