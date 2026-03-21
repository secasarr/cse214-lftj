#!/usr/bin/env python3
"""Run all benchmark configurations and emit CSV results.

Outputs:
    results/bench_raw.csv  -- every individual run (one row per seed)
    results/bench_agg.csv  -- aggregated statistics grouped by config

Usage:
    python scripts/run_bench.py                       # default (3 seeds)
    python scripts/run_bench.py --quick               # small sizes, 1 seed
    python scripts/run_bench.py --seeds 5 --seed_base 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.baseline_binary_join import binary_join, greedy_join_order
from src.datasets import (
    adversary_chain_store,
    adversary_four_cycle_store,
    adversary_triangle_store,
    order_sensitive_chain_store,
    order_sensitive_four_cycle_store,
    order_sensitive_triangle_store,
    powerlaw_store_for_query,
    random_store_for_query,
    structured_chain_store,
    structured_four_cycle_store,
    structured_triangle_store,
)
from src.lftj import leapfrog_triejoin
from src.metrics import RunMetrics, aggregate_results, timer
from src.ordering import (
    HEURISTICS,
    choose_order_microbench,
    enumerate_candidate_orders,
)
from src.query import Query, chain_query, four_cycle_query, triangle_query
from src.storage import RelationStore

# ---------------------------------------------------------------------------
# Query registry
# ---------------------------------------------------------------------------
QUERIES = {
    "triangle": triangle_query,
    "four_cycle": four_cycle_query,
    "chain": chain_query,
}

# ---------------------------------------------------------------------------
# Dataset builders: (query_name, family) -> fn(n, seed=...) or fn(n)
# ---------------------------------------------------------------------------
DATASET_BUILDERS = {
    ("triangle", "structured"): structured_triangle_store,
    ("four_cycle", "structured"): structured_four_cycle_store,
    ("chain", "structured"): structured_chain_store,
    ("triangle", "adversary"): adversary_triangle_store,
    ("four_cycle", "adversary"): adversary_four_cycle_store,
    ("chain", "adversary"): adversary_chain_store,
    ("triangle", "order_sens"): order_sensitive_triangle_store,
    ("four_cycle", "order_sens"): order_sensitive_four_cycle_store,
    ("chain", "order_sens"): order_sensitive_chain_store,
}

# ---------------------------------------------------------------------------
# Size configurations
# ---------------------------------------------------------------------------
DEFAULT_RANDOM_SIZES = [(10, 20), (20, 60), (30, 120), (40, 200), (50, 300)]
QUICK_RANDOM_SIZES = [(5, 10), (10, 20), (15, 40)]

DEFAULT_STRUCT_SIZES = [4, 6, 8, 10, 12, 14, 18, 22]
QUICK_STRUCT_SIZES = [3, 4, 5, 6]

DEFAULT_PL_SIZES = [(30, 80), (50, 200), (80, 500), (120, 1000)]
QUICK_PL_SIZES = [(15, 30), (25, 60)]


def _est_tuples(n: int) -> int:
    """Estimate tuples_per_rel for a K_n family."""
    return n * (n - 1)


def _binary_orders_for(qname: str) -> list[list[int]]:
    """Two hand-picked join orders per query (best-ish and worst-ish)."""
    if qname == "triangle":
        return [[0, 1, 2], [2, 0, 1]]
    elif qname == "four_cycle":
        return [[0, 1, 2, 3], [3, 0, 1, 2]]
    else:
        return [[0, 1, 2], [2, 1, 0]]


def stable_hash(config_string: str) -> int:
    """Deterministic hash of a config string, stable across Python runs."""
    digest = hashlib.md5(config_string.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------


def _bench_lftj(
    qname: str,
    query: Query,
    store: RelationStore,
    dataset_tag: str,
    domain: int,
    tpr: int,
    seed: int,
    label: str = "lftj",
    galloping: bool = False,
) -> RunMetrics:
    ops: dict[str, int] = {}
    with timer() as elapsed:
        result = leapfrog_triejoin(query, store, op_counter=ops, galloping=galloping)
    return RunMetrics(
        query_name=qname,
        method=label,
        dataset=dataset_tag,
        domain=domain,
        num_tuples_per_rel=tpr,
        var_order="-".join(query.var_order),
        runtime_s=elapsed[0],
        result_size=len(result),
        peak_intermediate=0,
        total_intermediate=0,
        seed=seed,
        op_counts=ops,
    )


def _bench_binary(
    qname: str,
    query: Query,
    store: RelationStore,
    dataset_tag: str,
    domain: int,
    tpr: int,
    seed: int,
    order: list[int],
    label: str,
) -> RunMetrics:
    with timer() as elapsed:
        result, stats = binary_join(query, store, join_order=order)
    return RunMetrics(
        query_name=qname,
        method=label,
        dataset=dataset_tag,
        domain=domain,
        num_tuples_per_rel=tpr,
        var_order="",
        runtime_s=elapsed[0],
        result_size=len(result),
        peak_intermediate=stats["peak_intermediate"],
        total_intermediate=stats["total_intermediate"],
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------


def run_suite_on_store(
    qname: str,
    query_fn,
    store: RelationStore,
    dataset_tag: str,
    domain: int,
    tpr: int,
    seed: int,
    rows: list[RunMetrics],
) -> None:
    """Run LFTJ (default + optimised ordering), binary (two fixed + greedy)."""
    query = query_fn()

    m = _bench_lftj(qname, query, store, dataset_tag, domain, tpr, seed, "lftj")
    rows.append(m)
    print(f"lftj={m.runtime_s:.4f}s ", end="", flush=True)

    m = _bench_lftj(
        qname,
        query,
        store,
        dataset_tag,
        domain,
        tpr,
        seed,
        "lftj_galloping",
        galloping=True,
    )
    rows.append(m)
    print(f"gal={m.runtime_s:.4f}s ", end="", flush=True)

    for hname in ("min_width", "min_degree", "max_selectivity"):
        opt_order = HEURISTICS[hname](query, store)
        q_opt = Query(query.atoms, opt_order)
        m = _bench_lftj(
            qname, q_opt, store, dataset_tag, domain, tpr, seed, f"lftj_{hname}"
        )
        rows.append(m)

    if tpr >= 10:
        cands = enumerate_candidate_orders(query, store, max_candidates=12)
        opt_order = choose_order_microbench(query, store, cands)
        q_opt = Query(query.atoms, opt_order)
        m = _bench_lftj(
            qname, q_opt, store, dataset_tag, domain, tpr, seed, "lftj_micro"
        )
        rows.append(m)
        print(f"opt={m.runtime_s:.4f}s ", end="", flush=True)

    for oi, order in enumerate(_binary_orders_for(qname)):
        m = _bench_binary(
            qname,
            query,
            store,
            dataset_tag,
            domain,
            tpr,
            seed,
            order,
            f"binary_order_{oi}",
        )
        rows.append(m)
        print(f"bin{oi}={m.runtime_s:.4f}s ", end="", flush=True)

    gorder = greedy_join_order(query, store)
    m = _bench_binary(
        qname, query, store, dataset_tag, domain, tpr, seed, gorder, "binary_greedy"
    )
    rows.append(m)
    print(f"greedy={m.runtime_s:.4f}s", end="", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LFTJ benchmark suite")
    parser.add_argument("--quick", action="store_true", help="Small sizes, 1 seed")
    parser.add_argument(
        "--seeds", type=int, default=3, help="Number of seeds per config"
    )
    parser.add_argument("--seed_base", type=int, default=0, help="Base seed offset")
    args = parser.parse_args()

    quick = args.quick
    num_seeds = 1 if quick else args.seeds
    seed_base = args.seed_base

    random_sizes = QUICK_RANDOM_SIZES if quick else DEFAULT_RANDOM_SIZES
    struct_sizes = QUICK_STRUCT_SIZES if quick else DEFAULT_STRUCT_SIZES
    pl_sizes = QUICK_PL_SIZES if quick else DEFAULT_PL_SIZES

    os.makedirs("results", exist_ok=True)
    raw_path = "results/bench_raw.csv"
    agg_path = "results/bench_agg.csv"
    rows: list[RunMetrics] = []
    t_start = time.time()

    for qname, qfn in QUERIES.items():
        print(f"\n{'=' * 60}\nQuery: {qname}\n{'=' * 60}")

        # --- random ---
        for domain, tpr in random_sizes:
            for si in range(num_seeds):
                cfg = f"{qname}|random|{domain}|{tpr}"
                seed = seed_base + stable_hash(cfg) + si
                print(
                    f"  random  dom={domain:>3} tpr={tpr:>4} seed={seed} | ",
                    end="",
                    flush=True,
                )
                store = random_store_for_query(
                    qfn(), num_tuples=tpr, domain=domain, seed=seed
                )
                run_suite_on_store(qname, qfn, store, "random", domain, tpr, seed, rows)
                print()

        # --- structured (K_n) ---
        for n in struct_sizes:
            tpr = _est_tuples(n)
            for si in range(num_seeds):
                cfg = f"{qname}|structured|{n}|{tpr}"
                seed = seed_base + stable_hash(cfg) + si
                print(
                    f"  struct  n={n:>3}   tpr={tpr:>4} seed={seed} | ",
                    end="",
                    flush=True,
                )
                builder = DATASET_BUILDERS[(qname, "structured")]
                store = builder(n)
                run_suite_on_store(qname, qfn, store, "structured", n, tpr, seed, rows)
                print()

        # --- adversary ---
        for n in struct_sizes:
            tpr = _est_tuples(n)
            for si in range(num_seeds):
                cfg = f"{qname}|adversary|{n}|{tpr}"
                seed = seed_base + stable_hash(cfg) + si
                print(
                    f"  advers  n={n:>3}   tpr={tpr:>4} seed={seed} | ",
                    end="",
                    flush=True,
                )
                builder = DATASET_BUILDERS[(qname, "adversary")]
                store = builder(n)
                run_suite_on_store(qname, qfn, store, "adversary", n, tpr, seed, rows)
                print()

        # --- power-law ---
        for n, ne in pl_sizes:
            for si in range(num_seeds):
                cfg = f"{qname}|powerlaw|{n}|{ne}"
                seed = seed_base + stable_hash(cfg) + si
                print(
                    f"  plaw    n={n:>3}   e={ne:>4} seed={seed} | ", end="", flush=True
                )
                store = powerlaw_store_for_query(qfn(), n, ne, alpha=1.0, seed=seed)
                run_suite_on_store(qname, qfn, store, "powerlaw", n, ne, seed, rows)
                print()

        # --- order-sensitive ---
        for n in struct_sizes:
            tpr = _est_tuples(n)
            for si in range(num_seeds):
                cfg = f"{qname}|order_sens|{n}|{tpr}"
                seed = seed_base + stable_hash(cfg) + si
                print(
                    f"  osens   n={n:>3}   tpr={tpr:>4} seed={seed} | ",
                    end="",
                    flush=True,
                )
                builder = DATASET_BUILDERS[(qname, "order_sens")]
                store = builder(n, seed=seed)
                run_suite_on_store(qname, qfn, store, "order_sens", n, tpr, seed, rows)
                print()

    # --- write raw CSV ---
    header = rows[0].csv_header()
    with open(raw_path, "w", newline="") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(r.csv_row() + "\n")

    elapsed = time.time() - t_start
    print(f"\nRaw results written to {raw_path}  ({len(rows)} rows, {elapsed:.1f}s)")

    # --- write aggregated CSV ---
    aggregate_results(raw_path, agg_path)
    print(f"Aggregated results written to {agg_path}")

    # --- write metadata ---
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "quick": quick,
        "num_rows_raw": len(rows),
        "seeds": num_seeds,
        "seed_base": seed_base,
        "queries": list(QUERIES.keys()),
        "datasets": ["random", "structured", "adversary", "powerlaw", "order_sens"],
        "elapsed_s": round(elapsed, 2),
    }
    with open("results/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
