
from __future__ import annotations
from typing import List, Optional
import random

def random_dag(n: int, c: float, seed: Optional[int] = None) -> List[List[int]]:
    """Generate a random DAG by orienting edges i->j (i<j). Edge prob ~ c/n."""
    if seed is not None:
        random.seed(seed)
    p = min(c / float(n) if n > 0 else 0.0, 0.9)
    adj = [[] for _ in range(n)]
    rr = random.random
    for i in range(n - 1):
        ai = adj[i]
        for j in range(i + 1, n):
            if rr() < p:
                ai.append(j)
    return adj
