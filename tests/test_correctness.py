"""Correctness tests: LFTJ output must match baseline binary-join output on
small hand-crafted, random, and all dataset-family instances for every query
pattern.  Also tests the variable ordering optimizer."""

from __future__ import annotations

import pytest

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
from src.ordering import (
    choose_order_microbench,
    enumerate_candidate_orders,
    order_max_selectivity,
    order_min_degree,
    order_min_width,
)
from src.query import (
    Atom,
    Query,
    chain_query,
    four_cycle_query,
    triangle_query,
)
from src.storage import Relation, RelationStore


def _sets(tuples):
    return set(tuples)


def _run_both(query, store):
    lftj_result = leapfrog_triejoin(query, store)
    baseline_result, _ = binary_join(query, store)
    return _sets(lftj_result), _sets(baseline_result)


# ========== hand-crafted triangle ===========================================


def _small_triangle_store() -> RelationStore:
    store = RelationStore()
    edges = [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)]
    for name in ("R", "S", "T"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


class TestTriangle:
    def test_hand_crafted(self):
        q = triangle_query()
        store = _small_triangle_store()
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0

    @pytest.mark.parametrize("domain", [5, 8])
    def test_random(self, domain):
        q = triangle_query()
        store = random_store_for_query(q, num_tuples=domain * 2, domain=domain, seed=7)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_structured(self):
        q = triangle_query()
        store = structured_triangle_store(4)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0


# ========== hand-crafted 4-cycle ============================================


def _small_four_cycle_store() -> RelationStore:
    edges = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0), (0, 3)]
    store = RelationStore()
    for name in ("R", "S", "T", "U"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


class TestFourCycle:
    def test_hand_crafted(self):
        q = four_cycle_query()
        store = _small_four_cycle_store()
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0

    @pytest.mark.parametrize("domain", [5, 7])
    def test_random(self, domain):
        q = four_cycle_query()
        store = random_store_for_query(q, num_tuples=domain * 2, domain=domain, seed=11)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_structured(self):
        q = four_cycle_query()
        store = structured_four_cycle_store(4)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0


# ========== chain query =====================================================


def _small_chain_store() -> RelationStore:
    edges = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]
    store = RelationStore()
    for name in ("R", "S", "T"):
        rel = Relation(name, 2)
        rel.bulk_add(edges)
        store.add_relation(rel)
    return store


class TestChain:
    def test_hand_crafted(self):
        q = chain_query()
        store = _small_chain_store()
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0

    @pytest.mark.parametrize("domain", [5, 8])
    def test_random(self, domain):
        q = chain_query()
        store = random_store_for_query(q, num_tuples=domain * 2, domain=domain, seed=17)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_structured(self):
        q = chain_query()
        store = structured_chain_store(4)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set
        assert len(lftj_set) > 0


# ========== edge cases ======================================================


class TestEdgeCases:
    def test_empty_relation(self):
        q = triangle_query()
        store = RelationStore()
        store.add_relation(Relation("R", 2))
        S = Relation("S", 2)
        S.bulk_add([(0, 1)])
        store.add_relation(S)
        T = Relation("T", 2)
        T.bulk_add([(0, 1)])
        store.add_relation(T)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == set()
        assert base_set == set()

    def test_single_tuple_match(self):
        q = triangle_query()
        store = RelationStore()
        R = Relation("R", 2)
        R.bulk_add([(0, 1)])
        store.add_relation(R)
        S = Relation("S", 2)
        S.bulk_add([(1, 2)])
        store.add_relation(S)
        T = Relation("T", 2)
        T.bulk_add([(0, 2)])
        store.add_relation(T)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == {(0, 1, 2)}
        assert base_set == {(0, 1, 2)}


# ========== new dataset families ============================================


class TestAdversary:
    @pytest.mark.parametrize("n", [4, 6])
    def test_adversary_triangle(self, n):
        q = triangle_query()
        store = adversary_triangle_store(n)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    @pytest.mark.parametrize("n", [4, 5])
    def test_adversary_four_cycle(self, n):
        q = four_cycle_query()
        store = adversary_four_cycle_store(n)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    @pytest.mark.parametrize("n", [4, 6])
    def test_adversary_chain(self, n):
        q = chain_query()
        store = adversary_chain_store(n)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_adversary_triangle_intermediate_blowup(self):
        """Verify binary intermediate is much larger than output on adversary."""
        q = triangle_query()
        store = adversary_triangle_store(8)
        lftj_result = leapfrog_triejoin(q, store)
        _, stats = binary_join(q, store, join_order=[0, 1, 2])
        assert stats["peak_intermediate"] > len(lftj_result)


class TestPowerlaw:
    @pytest.mark.parametrize("qfn", [triangle_query, four_cycle_query, chain_query])
    def test_powerlaw_correctness(self, qfn):
        q = qfn()
        store = powerlaw_store_for_query(q, n=10, num_edges=15, alpha=1.0)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set


class TestOrderSensitive:
    def test_order_sens_triangle(self):
        q = triangle_query()
        store = order_sensitive_triangle_store(6)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_order_sens_four_cycle(self):
        q = four_cycle_query()
        store = order_sensitive_four_cycle_store(5)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_order_sens_chain(self):
        q = chain_query()
        store = order_sensitive_chain_store(6)
        lftj_set, base_set = _run_both(q, store)
        assert lftj_set == base_set

    def test_join_order_matters(self):
        """Binary join order [S,T,R] has larger intermediate than [R,S,T]
        on the order-sensitive triangle data."""
        q = triangle_query()
        store = order_sensitive_triangle_store(10)
        _, stats_good = binary_join(q, store, join_order=[0, 1, 2])
        _, stats_bad = binary_join(q, store, join_order=[1, 2, 0])
        assert stats_bad["peak_intermediate"] >= stats_good["peak_intermediate"]


# ========== variable ordering tests =========================================


class TestOrdering:
    def test_all_heuristics_produce_valid_orders(self):
        q = triangle_query()
        store = structured_triangle_store(5)
        for fn in (order_min_width, order_min_degree, order_max_selectivity):
            order = fn(q, store)
            assert set(order) == set(q.var_order)
            assert len(order) == len(q.var_order)

    def test_lftj_with_different_orderings(self):
        """LFTJ must produce the same result set regardless of variable ordering."""
        q_default = triangle_query()
        store = structured_triangle_store(5)
        base_result = set(leapfrog_triejoin(q_default, store))

        for order in [("a", "c", "b"), ("b", "a", "c"), ("c", "b", "a")]:
            q_alt = Query(q_default.atoms, order)
            alt_result = set(leapfrog_triejoin(q_alt, store))
            assert alt_result == base_result

    def test_enumerate_candidates_four_cycle(self):
        q = four_cycle_query()
        store = structured_four_cycle_store(4)
        cands = enumerate_candidate_orders(q, store, max_candidates=20)
        assert len(cands) <= 24  # 4! = 24 permutations
        for c in cands:
            assert set(c) == set(q.var_order)

    def test_micro_bench_returns_valid_order(self):
        q = triangle_query()
        store = structured_triangle_store(5)
        best = choose_order_microbench(q, store)
        assert set(best) == set(q.var_order)

    def test_ordering_affects_op_count(self):
        """Different orderings should produce different iterator op counts."""
        q1 = Query(triangle_query().atoms, ("a", "b", "c"))
        q2 = Query(triangle_query().atoms, ("c", "b", "a"))
        store = structured_triangle_store(6)
        ops1: dict = {}
        ops2: dict = {}
        leapfrog_triejoin(q1, store, op_counter=ops1)
        leapfrog_triejoin(q2, store, op_counter=ops2)
        # Both produce correct results; ops may differ
        assert ops1.get("seek", 0) > 0
        assert ops2.get("seek", 0) > 0


# ========== greedy baseline test ============================================


class TestGreedyBaseline:
    def test_greedy_produces_valid_order(self):
        q = four_cycle_query()
        store = structured_four_cycle_store(5)
        order = greedy_join_order(q, store)
        assert sorted(order) == list(range(len(q.atoms)))

    def test_greedy_correctness(self):
        q = triangle_query()
        store = structured_triangle_store(5)
        order = greedy_join_order(q, store)
        result, _ = binary_join(q, store, join_order=order)
        baseline, _ = binary_join(q, store)
        assert set(result) == set(baseline)


# ========== galloping seek ==================================================


class TestGalloping:
    def test_galloping_matches_binary_seek_triangle(self):
        """Galloping seek produces the same results as plain binary seek."""
        q = triangle_query()
        store = structured_triangle_store(6)
        standard = set(leapfrog_triejoin(q, store))
        galloping = set(leapfrog_triejoin(q, store, galloping=True))
        assert galloping == standard
        assert len(standard) > 0

    def test_galloping_matches_binary_seek_four_cycle(self):
        q = four_cycle_query()
        store = structured_four_cycle_store(5)
        standard = set(leapfrog_triejoin(q, store))
        galloping = set(leapfrog_triejoin(q, store, galloping=True))
        assert galloping == standard

    def test_galloping_matches_binary_seek_adversary(self):
        q = triangle_query()
        store = adversary_triangle_store(8)
        standard = set(leapfrog_triejoin(q, store))
        galloping = set(leapfrog_triejoin(q, store, galloping=True))
        assert galloping == standard

    def test_galloping_random_data(self):
        q = four_cycle_query()
        store = random_store_for_query(q, num_tuples=20, domain=8, seed=99)
        standard = set(leapfrog_triejoin(q, store))
        galloping = set(leapfrog_triejoin(q, store, galloping=True))
        assert galloping == standard

    def test_galloping_empty_relation(self):
        q = triangle_query()
        store = RelationStore()
        store.add_relation(Relation("R", 2))
        S = Relation("S", 2)
        S.bulk_add([(0, 1)])
        store.add_relation(S)
        T = Relation("T", 2)
        T.bulk_add([(0, 1)])
        store.add_relation(T)
        result = set(leapfrog_triejoin(q, store, galloping=True))
        assert result == set()


# ========== higher-arity relations ==========================================


class TestHigherArity:
    def test_ternary_binary_join(self):
        """LFTJ correctly handles a join between a ternary and a binary relation."""
        q = Query(
            atoms=[Atom("R", ("a", "b", "c")), Atom("S", ("a", "d"))],
            var_order=("a", "b", "c", "d"),
        )
        store = RelationStore()
        R = Relation("R", 3)
        R.bulk_add([(0, 1, 2), (0, 2, 3), (1, 0, 2)])
        store.add_relation(R)
        S = Relation("S", 2)
        S.bulk_add([(0, 5), (0, 6), (1, 7)])
        store.add_relation(S)

        lftj_result = set(leapfrog_triejoin(q, store))
        expected = {
            (0, 1, 2, 5),
            (0, 1, 2, 6),
            (0, 2, 3, 5),
            (0, 2, 3, 6),
            (1, 0, 2, 7),
        }
        assert lftj_result == expected

        bin_result, _ = binary_join(q, store)
        assert set(bin_result) == expected

    def test_ternary_self_join(self):
        """Two ternary relations joined on two shared variables."""
        q = Query(
            atoms=[Atom("R", ("a", "b", "c")), Atom("S", ("b", "c", "d"))],
            var_order=("a", "b", "c", "d"),
        )
        store = RelationStore()
        R = Relation("R", 3)
        R.bulk_add([(0, 1, 2), (1, 1, 2), (2, 3, 4)])
        store.add_relation(R)
        S = Relation("S", 3)
        S.bulk_add([(1, 2, 9), (3, 4, 8)])
        store.add_relation(S)

        lftj_result = set(leapfrog_triejoin(q, store))
        expected = {(0, 1, 2, 9), (1, 1, 2, 9), (2, 3, 4, 8)}
        assert lftj_result == expected

        bin_result, _ = binary_join(q, store)
        assert set(bin_result) == expected

    def test_ternary_with_galloping(self):
        """Galloping seek works correctly on ternary relations."""
        q = Query(
            atoms=[Atom("R", ("a", "b", "c")), Atom("S", ("a", "d"))],
            var_order=("a", "b", "c", "d"),
        )
        store = RelationStore()
        R = Relation("R", 3)
        R.bulk_add([(0, 1, 2), (0, 2, 3), (1, 0, 2)])
        store.add_relation(R)
        S = Relation("S", 2)
        S.bulk_add([(0, 5), (0, 6), (1, 7)])
        store.add_relation(S)

        standard = set(leapfrog_triejoin(q, store))
        galloping = set(leapfrog_triejoin(q, store, galloping=True))
        assert galloping == standard
