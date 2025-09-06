
# bench_makespan_vs_size.py
from __future__ import annotations
from typing import List, Dict, Set, Tuple, Optional
import os
import random
import asyncio
import matplotlib.pyplot as plt

from utils import random_dag
from original_toposort import sequential_completion_times
from heavierStart_toposort import schedule_heavier_start
from heavierStart_desc_toposort import schedule_heavier_start_desc
from api_interface import SleepBackend

async def run_case(n: int, c: float, seed: int, cap: int, npar: int
                  ) -> Tuple[float, float, float]:
    """
    Returns makespan for (original, heavier_no_desc, heavier_with_desc).
    """
    adj = random_dag(n, c, seed=seed)
    targets: Set[int] = {u for u in range(n) if not adj[u]}

    rng = random.Random(seed + 2000)
    node_durations: Dict[int, float] = {u: rng.uniform(1.0, 5.0) for u in range(n)}

    rngw = random.Random(seed + 1000)
    weights: Dict[int, int] = {u: rngw.randint(0, 100) for u in range(n)}

    # Original (sequential topo)
    comp_orig = sequential_completion_times(adj, node_durations)
    ms_orig = max(comp_orig.values()) if comp_orig else 0.0

    # Parallel schedulers use the same durations via SleepBackend
    api = SleepBackend(node_durations)

    comp_no = await schedule_heavier_start(adj, weights, targets, cap, npar, api)
    ms_no = max(comp_no.values()) if comp_no else 0.0

    # New backend instance (not strictly necessary but clean)
    api2 = SleepBackend(node_durations)
    comp_ds = await schedule_heavier_start_desc(adj, weights, targets, cap, npar, api2)
    ms_ds = max(comp_ds.values()) if comp_ds else 0.0

    return ms_orig, ms_no, ms_ds

async def run_suite(
    sizes: List[int],
    density_c: float = 3.5,
    seeds_per_size: int = 8,
    cap_per_chunk: int = 150,
    n_parallel: int = 8,
    out_png: str = "makespan_vs_size.png",
) -> None:
    xs_o, ys_o = [], []
    xs_n, ys_n = [], []
    xs_d, ys_d = [], []

    for n in sizes:
        for k in range(seeds_per_size):
            seed = 1000 + n*17 + k  # deterministic variety
            ms_o, ms_n, ms_d = await run_case(
                n=n, c=density_c, seed=seed,
                cap=cap_per_chunk, npar=n_parallel
            )
            xs_o.append(n); ys_o.append(ms_o)
            xs_n.append(n); ys_n.append(ms_n)
            xs_d.append(n); ys_d.append(ms_d)

    plt.figure(figsize=(10,6))
    plt.scatter(xs_o, ys_o, s=26, alpha=0.8, label="Original (sequential)")
    plt.scatter(xs_n, ys_n, s=26, alpha=0.8, marker="x", label=f"Heavier no-desc (par={n_parallel}, cap={cap_per_chunk})")
    plt.scatter(xs_d, ys_d, s=26, alpha=0.8, marker="^", label=f"Heavier +desc (par={n_parallel}, cap={cap_per_chunk})")
    plt.xlabel("Graph size (n)")
    plt.ylabel("Makespan (s)")
    plt.title("Makespan vs Graph Size")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
    print(f"Saved: {out_png}")

if __name__ == "__main__":
    asyncio.run(run_suite(
        sizes=[40, 60, 80, 100, 120, 160],
        density_c=3.5,
        seeds_per_size=6,
        cap_per_chunk=150,
        n_parallel=8,
        out_png="makespan_vs_size.png",
    ))
