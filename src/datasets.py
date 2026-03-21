"""Synthetic dataset generators for benchmarking.

Dataset families
----------------
1. **Random**        - uniform random tuples from [0, domain).
2. **Structured**    - complete graph K_n (existing worst-case baseline).
3. **Adversary**     - huge binary-join intermediate, modest final output.
4. **Power-law**     - Zipf-distributed node degrees (mimics social graphs).
5. **Order-sensitive** - data that heavily favours one binary join order.
"""

from __future__ import annotations

import random

from src.query import Query
from src.storage import Relation, RelationStore

# ========================== helpers =========================================


def random_relation(
    name: str,
    arity: int,
    num_tuples: int,
    domain: int,
    seed: int = 42,
) -> Relation:
    """Generate a relation with *num_tuples* random tuples over [0, domain)."""
    rng = random.Random(seed)
    rel = Relation(name, arity)
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    max_possible = domain**arity
    num_tuples = min(num_tuples, max_possible)
    while len(seen) < num_tuples and attempts < num_tuples * 20:
        t = tuple(rng.randint(0, domain - 1) for _ in range(arity))
        seen.add(t)
        attempts += 1
    rel.bulk_add(list(seen))
    return rel


def random_store_for_query(
    query: Query,
    num_tuples: int,
    domain: int,
    seed: int = 42,
) -> RelationStore:
    """Build a RelationStore with random relations matching *query*'s atoms."""
    store = RelationStore()
    for i, atom in enumerate(query.atoms):
        rel = random_relation(
            atom.rel_name,
            len(atom.variables),
            num_tuples,
            domain,
            seed=seed + i * 1000,
        )
        store.add_relation(rel)
    return store


# ========================== 2. structured (K_n) =============================


def _clique_edges(n: int) -> list[tuple[int, int]]:
    """Complete directed graph K_n edge list (no self-loops)."""
    return [(i, j) for i in range(n) for j in range(n) if i != j]


def structured_triangle_store(n: int) -> RelationStore:
    """R=S=T=K_n.  Binary join intermediate ≈ n(n-1)^2, output = n(n-1)(n-2)."""
    edges = _clique_edges(n)
    store = RelationStore()
    for name in ("R", "S", "T"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


def structured_four_cycle_store(n: int) -> RelationStore:
    """R=S=T=U=K_n for 4-cycle query."""
    edges = _clique_edges(n)
    store = RelationStore()
    for name in ("R", "S", "T", "U"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


def structured_chain_store(n: int) -> RelationStore:
    """R=S=T=K_n for chain query."""
    edges = _clique_edges(n)
    store = RelationStore()
    for name in ("R", "S", "T"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


# ========================== 3. adversary ====================================
# Goal: binary join of *any* first pair produces O(n^3) intermediate,
# but final output is only O(n^2) or O(n).  LFTJ avoids materialization.


def adversary_triangle_store(n: int) -> RelationStore:
    """R(a,b), S(b,c), T(a,c).
    R=S=K_n (full), T=diagonal {(i,i)}.
    Binary: R⋈S = n^3 triples → filter by T → n^2 output.
    LFTJ intersects T early and never builds the cubic intermediate.
    """
    full = _clique_edges(n)
    diag = [(i, i) for i in range(n)]
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(full)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(full)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(diag)
    store.add_relation(T)
    return store


def adversary_four_cycle_store(n: int) -> RelationStore:
    """R(a,b), S(b,c), T(c,d), U(a,d).
    R=S=T=K_n (full), U=diagonal.
    Binary chain R⋈S⋈T produces O(n^4) intermediate; final ≈ n^3.
    """
    full = _clique_edges(n)
    diag = [(i, i) for i in range(n)]
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(full)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(full)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(full)
    store.add_relation(T)
    U = Relation("U", 2)
    U.bulk_add(diag)
    store.add_relation(U)
    return store


def adversary_chain_store(n: int) -> RelationStore:
    """R(a,b), S(b,c), T(c,d).
    R=K_n, S=diagonal, T=K_n.
    Binary R⋈S: for each (a,b)∈K_n, only b=c from S → n(n-1) rows.
    Then ⋈T: expands back to n(n-1)^2.  Intermediate at step 1 is small
    but step 2 blows up.  Reversed order: T⋈S is also n(n-1), then ⋈R → n(n-1)^2.
    The selectivity of S pinches the middle.
    """
    full = _clique_edges(n)
    diag = [(i, i) for i in range(n)]
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(full)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(diag)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(full)
    store.add_relation(T)
    return store


# ========================== 4. power-law (Zipf) =============================


def _zipf_edges(
    n: int, num_edges: int, alpha: float = 1.0, seed: int = 42
) -> list[tuple[int, int]]:
    """Generate edges with Zipf-distributed endpoint degrees.

    Node i has weight proportional to (i+1)^{-alpha}.  Each edge picks
    endpoints independently from this distribution.
    """
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    cdf = []
    cumul = 0.0
    for w in weights:
        cumul += w / total
        cdf.append(cumul)

    def _sample() -> int:
        r = rng.random()
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < r:
                lo = mid + 1
            else:
                hi = mid
        return lo

    edges: set[tuple[int, int]] = set()
    attempts = 0
    while len(edges) < num_edges and attempts < num_edges * 20:
        a, b = _sample(), _sample()
        if a != b:
            edges.add((a, b))
        attempts += 1
    return list(edges)


def powerlaw_store_for_query(
    query: Query,
    n: int,
    num_edges: int,
    alpha: float = 1.0,
    seed: int = 42,
) -> RelationStore:
    """Build a RelationStore with power-law degree distributions."""
    store = RelationStore()
    for i, atom in enumerate(query.atoms):
        arity = len(atom.variables)
        if arity == 2:
            edges = _zipf_edges(n, num_edges, alpha, seed=seed + i * 1000)
            rel = Relation(atom.rel_name, 2)
            rel.bulk_add(edges)
        else:
            rel = random_relation(
                atom.rel_name, arity, num_edges, n, seed=seed + i * 1000
            )
        store.add_relation(rel)
    return store


# ======================== 5. order-sensitive ================================
# Data that strongly favours one binary join order over another.


def order_sensitive_four_cycle_store(n: int, seed: int = 42) -> RelationStore:
    """R(a,b), S(b,c), T(c,d), U(a,d).

    R: sparse (n random edges), low |R|.
    S, T, U: K_n (dense).

    Order [R,S,T,U]: R join S starts small, good.
    Order [S,T,U,R]: S join T = O(n^3), bad.
    """
    rng = random.Random(seed)
    sparse = list(
        {(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(n * 3)}
    )
    sparse = [(a, b) for a, b in sparse if a != b][:n]
    full = _clique_edges(n)
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(sparse)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(full)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(full)
    store.add_relation(T)
    U = Relation("U", 2)
    U.bulk_add(full)
    store.add_relation(U)
    return store


def order_sensitive_triangle_store(n: int, seed: int = 42) -> RelationStore:
    """R(a,b), S(b,c), T(a,c).
    R: sparse (about n edges), S: K_n, T: K_n.
    Order [R,S,T] starts with small R, fast.
    Order [S,T,R] starts with dense S join T, slow.
    """
    rng = random.Random(seed)
    sparse = list(
        {(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(n * 3)}
    )
    sparse = [(a, b) for a, b in sparse if a != b][:n]
    full = _clique_edges(n)
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(sparse)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(full)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(full)
    store.add_relation(T)
    return store


def order_sensitive_chain_store(n: int, seed: int = 42) -> RelationStore:
    """R(a,b), S(b,c), T(c,d).
    R: K_n, S: sparse (about n edges), T: K_n.
    Order [R,S,T]: R join S small because S is small, good.
    Order [R,T,S] or others: cross-product blow-up.
    """
    rng = random.Random(seed)
    sparse = list(
        {(rng.randint(0, n - 1), rng.randint(0, n - 1)) for _ in range(n * 3)}
    )
    sparse = [(a, b) for a, b in sparse if a != b][:n]
    full = _clique_edges(n)
    store = RelationStore()
    R = Relation("R", 2)
    R.bulk_add(full)
    store.add_relation(R)
    S = Relation("S", 2)
    S.bulk_add(sparse)
    store.add_relation(S)
    T = Relation("T", 2)
    T.bulk_add(full)
    store.add_relation(T)
    return store
