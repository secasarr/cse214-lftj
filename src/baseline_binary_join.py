"""Materialized binary hash-join baseline.

Provides a configurable left-deep binary join plan for any conjunctive query.
At each step two relations (or intermediate results) are joined on shared
variables, producing a new intermediate relation.  We track:

- Runtime
- Peak intermediate size (max #tuples in any intermediate result)
- Total intermediate size (sum across all steps)

Multiple join orders can be compared for the same query.
"""

from __future__ import annotations

from collections import defaultdict

from src.query import Atom, Query
from src.storage import RelationStore


def _hash_join(
    left: list[dict[str, int]],
    right: list[dict[str, int]],
    join_vars: set[str],
) -> list[dict[str, int]]:
    """Hash-join two sets of bindings on *join_vars*."""
    if not join_vars:
        # Cross product
        return [{**lrow, **r} for lrow in left for r in right]

    jv_list = sorted(join_vars)

    ht: dict[tuple[int, ...], list[dict[str, int]]] = defaultdict(list)
    for row in left:
        key = tuple(row[v] for v in jv_list)
        ht[key].append(row)

    result: list[dict[str, int]] = []
    for row in right:
        key = tuple(row[v] for v in jv_list)
        for lrow in ht.get(key, []):
            merged = {**lrow, **row}
            result.append(merged)
    return result


def _relation_to_bindings(
    store: RelationStore,
    atom: Atom,
) -> list[dict[str, int]]:
    """Convert a stored relation into a list of variable-binding dicts."""
    rel = store.get(atom.rel_name)
    return [
        {atom.variables[i]: t[i] for i in range(len(atom.variables))}
        for t in rel.tuples
    ]


def binary_join(
    query: Query,
    store: RelationStore,
    join_order: list[int] | None = None,
) -> tuple[list[tuple[int, ...]], dict[str, int]]:
    """Execute a left-deep binary join plan.

    Parameters
    ----------
    query      : the conjunctive query.
    store      : relation store.
    join_order : permutation of range(len(query.atoms)) giving the order in
                 which atoms are joined. If None, use the natural atom order.

    Returns
    -------
    (result_tuples, stats) where stats contains:
        peak_intermediate : max intermediate relation size
        total_intermediate: sum of all intermediate sizes
    """
    atoms = query.atoms
    n = len(atoms)
    if join_order is None:
        join_order = list(range(n))

    # Start with the first atom
    current = _relation_to_bindings(store, atoms[join_order[0]])
    current_vars: set[str] = set(atoms[join_order[0]].variables)

    peak = len(current)
    total = len(current)

    for step in range(1, n):
        atom = atoms[join_order[step]]
        right = _relation_to_bindings(store, atom)
        right_vars = set(atom.variables)
        shared = current_vars & right_vars

        current = _hash_join(current, right, shared)
        current_vars = current_vars | right_vars

        size = len(current)
        peak = max(peak, size)
        total += size

    var_order = query.var_order
    result = [tuple(row[v] for v in var_order) for row in current]

    stats = {
        "peak_intermediate": peak,
        "total_intermediate": total,
    }
    return result, stats


# ---------- convenience: generate multiple join orders ----------------------


def all_join_orders(query: Query) -> list[list[int]]:
    """Return a small set of distinct join orders for benchmarking.

    For queries with <= 4 atoms we return all permutations; otherwise we return
    the natural order plus the reversed order.
    """
    from itertools import permutations

    n = len(query.atoms)
    if n <= 4:
        return [list(p) for p in permutations(range(n))]
    return [list(range(n)), list(range(n - 1, -1, -1))]


# ---------- greedy join-order heuristic -------------------------------------


def greedy_join_order(query: Query, store: RelationStore) -> list[int]:
    """Greedy heuristic: at each step, pick the atom whose join with the
    current intermediate is estimated to produce the smallest result.

    Estimation: |left ⋈ right| ≈ |left| * |right| / max(domain_shared_vars)
    where domain is estimated from the smaller relation's cardinality.
    """
    atoms = query.atoms
    n = len(atoms)
    used = [False] * n

    # Pick the smallest relation to start
    sizes = [len(store.get(atoms[i].rel_name)) for i in range(n)]
    first = min(range(n), key=lambda i: sizes[i])
    used[first] = True
    order = [first]
    current_vars: set[str] = set(atoms[first].variables)
    current_est = sizes[first]

    for _ in range(1, n):
        best_idx = -1
        best_est = float("inf")
        for i in range(n):
            if used[i]:
                continue
            right_vars = set(atoms[i].variables)
            shared = current_vars & right_vars
            right_size = sizes[i]
            if shared:
                # rough: each shared var has domain ≈ sqrt(min relation size)
                denom = max(
                    1,
                    min(current_est, right_size)
                    ** (len(shared) / max(len(current_vars), len(right_vars))),
                )
                est = current_est * right_size / max(1, denom)
            else:
                est = current_est * right_size  # cross product
            if est < best_est:
                best_est = est
                best_idx = i
        used[best_idx] = True
        order.append(best_idx)
        current_vars = current_vars | set(atoms[best_idx].variables)
        current_est = best_est

    return order
