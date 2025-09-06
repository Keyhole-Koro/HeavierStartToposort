
from __future__ import annotations
from typing import List, Dict

def toposort(adj: List[List[int]]) -> List[int]:
    """Standard Kahn topological sort (FIFO by node id)."""
    from collections import deque
    n = len(adj)
    indeg = [0] * n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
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

def sequential_completion_times(
    adj: List[List[int]],
    node_durations: Dict[int, float]
) -> Dict[int, float]:
    """Process nodes sequentially in topo order; completion_time[u] = cumulative time."""
    order = toposort(adj)
    t = 0.0
    comp: Dict[int, float] = {}
    for u in order:
        t += float(node_durations[u])
        comp[u] = t
    return comp
