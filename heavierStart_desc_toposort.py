
from __future__ import annotations
from typing import List, Dict, Set
import asyncio
from collections import deque
from api_interface import ChunkAPI

def compute_indegrees(adj: List[List[int]]) -> List[int]:
    n = len(adj)
    indeg = [0]*n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    return indeg

def build_reverse_graph(adj: List[List[int]]) -> List[List[int]]:
    n = len(adj)
    rev = [[] for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            rev[v].append(u)
    return rev

def compute_needed_nodes(adj: List[List[int]], targets: Set[int]) -> Set[int]:
    rev = build_reverse_graph(adj)
    need = set(targets)
    dq = deque(targets)
    while dq:
        t = dq.popleft()
        for p in rev[t]:
            if p not in need:
                need.add(p)
                dq.append(p)
    return need

def toposort_any(adj: List[List[int]]) -> List[int]:
    n = len(adj)
    indeg = [0]*n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    from collections import deque
    q = deque([u for u in range(n) if indeg[u] == 0])
    order: List[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        raise ValueError("Graph is not a DAG (cycle detected).")
    return order

def descendant_counts(adj: List[List[int]]) -> List[int]:
    n = len(adj)
    topo = toposort_any(adj)
    S = [0]*n
    for v in reversed(topo):
        bits = 0
        for u in adj[v]:
            bits |= S[u]
            bits |= (1 << u)
        S[v] = bits
    return [bits.bit_count() for bits in S]

def build_chunk_desc(cands: List[int], weights: Dict[int, int], cap: int, desc: List[int]) -> List[int]:
    order = sorted(cands, key=lambda u: (-desc[u], weights[u], u))
    chunk: List[int] = []
    total = 0
    for u in order:
        w = weights[u]
        if total + w <= cap:
            chunk.append(u)
            total += w
    return chunk

async def schedule_heavier_start_desc(
    adj: List[List[int]],
    weights: Dict[int, int],
    targets: Set[int],
    cap_per_chunk: int,
    n_parallel: int,
    api: ChunkAPI,
) -> Dict[int, float]:
    """Event-driven scheduler with descendant priority."""
    n = len(adj)
    need = compute_needed_nodes(adj, targets)
    indeg = compute_indegrees(adj)
    desc = descendant_counts(adj)

    ready: Set[int] = {u for u in range(n) if indeg[u] == 0 and u in need}
    completed: Set[int] = set()
    completion_time: Dict[int, float] = {}

    inflight: Dict[asyncio.Task, List[int]] = {}
    start = asyncio.get_running_loop().time()

    async def try_launch():
        while len(inflight) < n_parallel:
            cands = [u for u in ready if u not in completed]
            if not cands:
                break
            chunk = build_chunk_desc(cands, weights, cap_per_chunk, desc)
            if not chunk:
                heavy = [u for u in cands if weights[u] > cap_per_chunk]
                if heavy:
                    raise ValueError(f"Node(s) exceed capacity: {heavy}")
                break
            for u in chunk:
                ready.remove(u)
            task = await api.submit(chunk)
            inflight[task] = chunk

    await try_launch()

    while not targets.issubset(completed):
        if not inflight:
            await try_launch()
            if not inflight:
                raise RuntimeError("Deadlock: nothing inflight and nothing to launch.")
        done, _ = await asyncio.wait(inflight.keys(), return_when=asyncio.FIRST_COMPLETED)
        now = asyncio.get_running_loop().time()
        for task in done:
            chunk = inflight.pop(task)
            for u in chunk:
                if u in completed:
                    continue
                completed.add(u)
                completion_time[u] = now - start
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0 and v in need and v not in completed:
                        ready.add(v)
        await try_launch()

    return completion_time
