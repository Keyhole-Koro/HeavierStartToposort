
from __future__ import annotations
from typing import Dict, Set, Tuple, Optional
import random
import asyncio
import matplotlib.pyplot as plt

from utils import random_dag
from original_toposort import sequential_completion_times
from heavierStart_toposort import schedule_heavier_start
from api_interface import SleepBackend

async def run_once(
    n: int = 120,
    c: float = 3.5,
    seed: int = 123,
    cap_per_chunk: int = 150,
    n_parallel: int = 8,
    out_png: str = "completion_scatter.png",
) -> Tuple[Dict[int, float], Dict[int, float]]:
    adj = random_dag(n, c, seed=seed)
    targets: Set[int] = {u for u in range(n) if not adj[u]}

    rng = random.Random(seed + 2000)
    node_durations: Dict[int, float] = {u: rng.uniform(1.0, 5.0) for u in range(n)}

    rngw = random.Random(seed + 1000)
    weights: Dict[int, int] = {u: rngw.randint(0, 100) for u in range(n)}

    comp_original = sequential_completion_times(adj, node_durations)

    api = SleepBackend(node_durations)
    comp_heavy = await schedule_heavier_start(
        adj, weights, targets, cap_per_chunk, n_parallel, api
    )

    xs = sorted(set(comp_original) | set(comp_heavy))
    yo = [comp_original[x] for x in xs]
    yh = [comp_heavy[x] for x in xs]

    plt.figure(figsize=(10,5))
    plt.scatter(xs, yo, label="Original (sequential topo)", s=22, alpha=0.8)
    plt.scatter(xs, yh, label=f"Heavier (par={n_parallel}, cap={cap_per_chunk})", s=22, alpha=0.8, marker="x")
    plt.xlabel("Node ID")
    plt.ylabel("Completion time (s)")
    plt.title("Per-node completion time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

    return comp_original, comp_heavy

if __name__ == "__main__":
    asyncio.run(run_once())
