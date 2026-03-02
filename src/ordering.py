"""Variable ordering heuristics and optimizer for LFTJ.

The global variable ordering is the single most important knob for LFTJ
performance: it determines which iterators participate at each level and
how effectively the leapfrog intersection prunes the search space.

Heuristics implemented
----------------------
1. **min-width**  - place variables that appear in the most atoms first,
   maximising the number of intersecting iterators at early depths.
2. **min-degree** - estimate per-variable cardinality from relation sizes
   and place low-cardinality variables first (prune early).
3. **max-selectivity** - sample-based: take a small random sample of
   each relation and estimate the selectivity of binding each variable.
4. **micro-bench** - actually run LFTJ on a small subsample with each
   candidate ordering and pick the fastest.
"""

from __future__ import annotations

import itertools
import random
import time

from src.query import Query
from src.storage import Relation, RelationStore


def _all_vars(query: Query) -> list[str]:
    return list(query.var_order)


# ======================== heuristic scorers =================================


def _var_atom_count(query: Query) -> dict[str, int]:
    """Number of atoms each variable appears in."""
    counts: dict[str, int] = {}
    for atom in query.atoms:
        for v in atom.variables:
            counts[v] = counts.get(v, 0) + 1
    return counts


def order_min_width(query: Query, store: RelationStore) -> tuple[str, ...]:
    """Place variables with highest atom-participation first (greedy).

    At each step pick the unplaced variable that appears in the most atoms
    *whose other variables are already placed or are the candidate itself*.
    Tie-break by total atom count.
    """
    all_v = set(_all_vars(query))
    counts = _var_atom_count(query)
    placed: list[str] = []
    remaining = set(all_v)

    while remaining:
        best_var = None
        best_score = (-1, -1)
        placed_set = set(placed)
        for v in remaining:
            score = 0
            for atom in query.atoms:
                avars = set(atom.variables)
                if v in avars:
                    # how many of this atom's variables would be bound?
                    bound = len(avars & (placed_set | {v}))
                    score += bound
            total = counts[v]
            if (score, total) > best_score:
                best_score = (score, total)
                best_var = v
        placed.append(best_var)
        remaining.remove(best_var)
    return tuple(placed)


def order_min_degree(query: Query, store: RelationStore) -> tuple[str, ...]:
    """Estimate per-variable domain size from relation cardinalities.

    For each variable v, the estimated distinct-value count is the minimum
    |R| across atoms containing v (since |dom(v)| <= |R| for any R
    mentioning v).  Place lowest-domain variables first.
    """
    var_min_card: dict[str, int] = {}
    for atom in query.atoms:
        rel = store.get(atom.rel_name)
        card = len(rel)
        for v in atom.variables:
            if v not in var_min_card or card < var_min_card[v]:
                var_min_card[v] = card

    variables = list(query.var_order)
    variables.sort(key=lambda v: var_min_card.get(v, float("inf")))
    return tuple(variables)


def order_max_selectivity(
    query: Query, store: RelationStore, sample_size: int = 200, seed: int = 0
) -> tuple[str, ...]:
    """Sample-based selectivity estimation.

    For each variable v, estimate the number of distinct values that survive
    the intersection of all atoms mentioning v, by sampling from the smallest
    relation.  Place highest-selectivity (fewest survivors) first.
    """
    rng = random.Random(seed)
    var_distinct: dict[str, int] = {}

    for atom in query.atoms:
        rel = store.get(atom.rel_name)
        tups = list(rel.tuples)
        if len(tups) > sample_size:
            tups = rng.sample(tups, sample_size)
        for col_idx, v in enumerate(atom.variables):
            vals = {t[col_idx] for t in tups}
            cur = var_distinct.get(v)
            if cur is None or len(vals) < cur:
                var_distinct[v] = len(vals)

    variables = list(query.var_order)
    variables.sort(key=lambda v: var_distinct.get(v, float("inf")))
    return tuple(variables)


# ======================== candidate enumeration =============================


def enumerate_candidate_orders(
    query: Query,
    store: RelationStore,
    max_candidates: int = 30,
) -> list[tuple[str, ...]]:
    """Generate a set of candidate variable orderings.

    For small queries (<=4 vars) we enumerate all permutations.
    Otherwise we use the three heuristics plus a few random shuffles.
    """
    variables = list(query.var_order)
    n = len(variables)

    if n <= 4:
        return list(set(itertools.permutations(variables)))

    candidates: set[tuple[str, ...]] = set()
    candidates.add(tuple(variables))
    candidates.add(tuple(reversed(variables)))
    candidates.add(order_min_width(query, store))
    candidates.add(order_min_degree(query, store))
    candidates.add(order_max_selectivity(query, store))

    rng = random.Random(0)
    while len(candidates) < max_candidates:
        perm = list(variables)
        rng.shuffle(perm)
        candidates.add(tuple(perm))

    return list(candidates)[:max_candidates]


# ======================== micro-bench selector ==============================


def choose_order_microbench(
    query: Query,
    store: RelationStore,
    candidates: list[tuple[str, ...]] | None = None,
    sample_domain: int = 8,
    seed: int = 0,
) -> tuple[str, ...]:
    """Pick the best variable ordering by running LFTJ on a small subsample.

    Builds a tiny store (domain capped at sample_domain) from the real data
    and times each candidate ordering.  Returns the fastest.
    """
    from src.lftj import leapfrog_triejoin

    if candidates is None:
        candidates = enumerate_candidate_orders(query, store)

    # Build a subsample store: keep only tuples whose values are < sample_domain
    sub_store = RelationStore()
    for atom in query.atoms:
        rel = store.get(atom.rel_name)
        filtered = [t for t in rel.tuples if all(v < sample_domain for v in t)]
        sub_rel = Relation(atom.rel_name, rel.arity)
        if filtered:
            sub_rel.bulk_add(filtered)
        sub_store.add_relation(sub_rel)

    best_time = float("inf")
    best_order = candidates[0]

    for order in candidates:
        q = Query(query.atoms, order)
        t0 = time.perf_counter()
        leapfrog_triejoin(q, sub_store)
        elapsed = time.perf_counter() - t0
        if elapsed < best_time:
            best_time = elapsed
            best_order = order

    return best_order


# ======================== convenience top-level =============================

HEURISTICS = {
    "min_width": order_min_width,
    "min_degree": order_min_degree,
    "max_selectivity": order_max_selectivity,
}


def choose_best_order(
    query: Query,
    store: RelationStore,
    method: str = "micro",
) -> tuple[str, ...]:
    """Pick the best variable ordering.

    method: one of 'min_width', 'min_degree', 'max_selectivity', 'micro'.
    """
    if method in HEURISTICS:
        return HEURISTICS[method](query, store)
    candidates = enumerate_candidate_orders(query, store)
    return choose_order_microbench(query, store, candidates)
