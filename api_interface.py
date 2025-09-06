
from __future__ import annotations
from typing import Dict, List, Any, Optional, Callable
import asyncio

class ChunkAPI:
    """Abstract interface returning an asyncio.Task for a submitted chunk."""
    async def submit(self, chunk: List[int]) -> asyncio.Task:
        raise NotImplementedError

class SleepBackend(ChunkAPI):
    """
    Sleep-based backend: chunk completes after max(duration[node]).
    durations: dict node->seconds
    """
    def __init__(self, durations: Dict[int, float]) -> None:
        self.durations = durations

    async def submit(self, chunk: List[int]) -> asyncio.Task:
        async def _runner():
            if not chunk: 
                return
            await asyncio.sleep(max(self.durations[u] for u in chunk))
        # create a task immediately so caller can track
        return asyncio.create_task(_runner())

class CallbackHandle:
    def __init__(self):
        self.future: asyncio.Future = asyncio.get_event_loop().create_future()

class CallbackBackend(ChunkAPI):
    """
    Callback backend: submit() returns a Task tied to an internal Future.
    External systems can complete the chunk by calling complete(handle).
    Optionally accept a hook on_submit to get the handle when created.
    """
    def __init__(self, on_submit: Optional[Callable[[CallbackHandle, List[int]], None]] = None) -> None:
        self.on_submit = on_submit

    async def submit(self, chunk: List[int]) -> asyncio.Task:
        handle = CallbackHandle()

        if self.on_submit:
            # user can store the handle and complete it later
            self.on_submit(handle, chunk)

        async def _runner():
            # wait until completed externally
            await handle.future

        return asyncio.create_task(_runner())

    def complete(self, handle: CallbackHandle) -> None:
        if not handle.future.done():
            handle.future.set_result(True)
