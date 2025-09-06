from __future__ import annotations
from typing import Dict, Set, Tuple, List, Callable, Awaitable
import os
import csv
import random
import asyncio
import matplotlib.pyplot as plt

from utils import random_dag
from original_toposort import sequential_completion_times
from heavierStart_toposort import schedule_heavier_start
from heavierStart_desc_toposort import schedule_heavier_start_desc
from api_interface import SleepBackend

CompletionMap = Dict[int, float]
AlgoRunner = Callable[
    [Dict[int, Set[int]], Dict[int, float], Dict[int, int], Set[int], int, int],
    Awaitable[CompletionMap],
]

def makespan(comp: CompletionMap) -> float:
    return max(comp.values()) if comp else 0.0

# -----------------------
# 0) アルゴリズム: 統一ラッパ
# -----------------------
async def run_original_sequential(
    adj: Dict[int, Set[int]],
    node_durations: Dict[int, float],
    weights: Dict[int, int],
    targets: Set[int],
    cap: int,
    npar: int,
) -> CompletionMap:
    # 同期実装をそのまま呼んで返す（await不要）
    return sequential_completion_times(adj, node_durations)

async def _run_with_backend(
    func,  # schedule_heavier_start / schedule_heavier_start_desc
    adj: Dict[int, Set[int]],
    node_durations: Dict[int, float],
    weights: Dict[int, int],
    targets: Set[int],
    cap: int,
    npar: int,
) -> CompletionMap:
    api = SleepBackend(node_durations)
    return await func(adj, weights, targets, cap, npar, api)

async def run_heavier_no_desc(
    adj, node_durations, weights, targets, cap, npar
) -> CompletionMap:
    return await _run_with_backend(schedule_heavier_start, adj, node_durations, weights, targets, cap, npar)

async def run_heavier_with_desc(
    adj, node_durations, weights, targets, cap, npar
) -> CompletionMap:
    return await _run_with_backend(schedule_heavier_start_desc, adj, node_durations, weights, targets, cap, npar)

# 計測対象アルゴリズムをここで登録するだけでOK
ALGORITHMS: Dict[str, AlgoRunner] = {
    #"Original (sequential)": run_original_sequential,
    "Heavier no-desc":      run_heavier_no_desc,
    "Heavier +desc":        run_heavier_with_desc,
}
# 例: 新アルゴリズムを追加する場合
# async def run_my_algo(adj, node_durations, weights, targets, cap, npar) -> CompletionMap:
#     ...
# ALGORITHMS["MyAlgo"] = run_my_algo

# -----------------------
# 1) per-case runner
# -----------------------
async def run_experiment(
    n: int, c: float, seed: int, cap: int, npar: int,
    algo_registry: Dict[str, AlgoRunner] = ALGORITHMS,
) -> Tuple[Tuple[int,int,int,int,int], Dict[str, CompletionMap]]:
    """
    Returns:
      key=(n,c*10,seed,npar,cap),
      comps_by_algo: {algo_name: completion_times}
    """
    adj = random_dag(n, c, seed=seed)
    targets: Set[int] = {u for u in range(n) if not adj[u]}

    rng = random.Random(seed + 2000)
    # ばらつきを付けたいなら (0.05, 0.15) などに
    node_durations: Dict[int, float] = {u: rng.uniform(0.1, 0.1) for u in range(n)}
    rngw = random.Random(seed + 1000)
    weights: Dict[int, int] = {u: rngw.randint(0, 100) for u in range(n)}

    comps: Dict[str, CompletionMap] = {}
    # 全アルゴリズムを同一条件で実行
    for name, runner in algo_registry.items():
        comps[name] = await runner(adj, node_durations, weights, targets, cap, npar)

    return (n, int(c*10), seed, npar, cap), comps

# -----------------------
# 2) 汎用プロット
# -----------------------
def plot_makespan_vs_size(
    n_values: List[int],
    ms_by_algo: Dict[str, List[float]],
    out_png: str,
    title: str = "Makespan vs Graph Size",
) -> None:
    import numpy as np
    plt.figure(figsize=(10,6))
    jitter = 0.6
    # アルゴごとに少しxずらす
    keys = list(ms_by_algo.keys())
    shifts = np.linspace(-jitter/3, jitter/3, num=max(1, len(keys)))
    for i, name in enumerate(keys):
        xs = np.array(n_values) + (shifts[i] if len(shifts) > 1 else 0.0)
        ys = ms_by_algo[name]
        marker = ["o","x","^","s","D","P","*","v","+"][i % 9]
        plt.scatter(xs, ys, s=26, alpha=0.85, marker=marker, label=name)
    plt.xlabel("Graph size (n)")
    plt.ylabel("Makespan (s)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()

# -----------------------
# 3) suite (PARALLEL)
# -----------------------
async def run_suite(
    n_list: List[int],
    c_list: List[float],
    seeds: List[int],
    parallel_list: List[int],
    cap_list: List[int],
    out_dir: str = "bench_desc",
    max_concurrency: int = 12,
    algo_registry: Dict[str, AlgoRunner] = ALGORITHMS,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "summary.csv")

    jobs = [(n, c, seed, npar, cap)
            for n in n_list
            for c in c_list
            for seed in seeds
            for npar in parallel_list
            for cap in cap_list]

    sem = asyncio.Semaphore(max_concurrency)
    results: List[Tuple[Tuple[int,int,int,int,int], Dict[str, CompletionMap]]] = []

    async def worker(job):
        n, c, seed, npar, cap = job
        async with sem:
            return await run_experiment(n, c, seed, cap, npar, algo_registry)

    for coro in asyncio.as_completed([worker(j) for j in jobs]):
        results.append(await coro)

    # --- CSV 書き出し（動的ヘッダ）---
    algo_names = list(algo_registry.keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["n","c","seed","n_parallel","cap"] + [f"makespan:{name}" for name in algo_names]
        w.writerow(header)

        # プロット用に n と各アルゴのメイクスパンを集計
        xs_all: List[int] = []
        ms_by_algo: Dict[str, List[float]] = {name: [] for name in algo_names}

        for key, comps in results:
            n, c10, seed, npar, cap = key
            row = [n, c10/10.0, seed, npar, cap]
            xs_all.append(n)
            for name in algo_names:
                ms = makespan(comps[name])
                ms_by_algo[name].append(ms)
                row.append(ms)
            w.writerow(row)

    # --- 散布図（n vs makespan）---
    out_png = os.path.join(out_dir, "makespan_vs_size.png")
    plot_makespan_vs_size(xs_all, ms_by_algo, out_png)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved scatter: {out_png}")

if __name__ == "__main__":
    asyncio.run(run_suite(
        # ← “30〜300まで” の例（30刻み）
        n_list=list(range(30, 301, 30)),
        c_list=[3.0, 4.0],
        seeds=[101, 202, 303],
        parallel_list=[2, 4, 8],
        cap_list=[100, 150, 200],
        out_dir="bench_desc",
        max_concurrency=16,
    ))
