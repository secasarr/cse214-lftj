"""Generic Leapfrog Triejoin engine (Veldhuizen 2014).

Given a Query (atoms + variable ordering) and a RelationStore, this module
enumerates *all* result tuples of the full conjunctive join using the leapfrog
intersection strategy at each variable level.

Algorithm sketch
----------------
For each depth d (variable v = var_order[d]):
  1. Collect every trie iterator whose atom mentions v.
  2. Open each one level deeper (so it exposes candidate keys for v).
  3. LeapfrogJoin intersects these key streams using seek().
  4. For each match, bind v and recurse to depth d+1.
  5. On backtrack, up() each participating iterator.
"""

from __future__ import annotations

from src.query import Atom, Query
from src.storage import RelationStore
from src.trie_iterator import TrieIterator, build_trie_iterator


def leapfrog_triejoin(
    query: Query,
    store: RelationStore,
    op_counter: dict[str, int] | None = None,
    galloping: bool = False,
) -> list[tuple[int, ...]]:
    """Execute *query* over *store* and return all result tuples."""
    if op_counter is None:
        op_counter = {}

    num_vars = query.num_vars

    iter_map: dict[str, TrieIterator] = {}
    for atom in query.atoms:
        rel = store.get(atom.rel_name)
        it = build_trie_iterator(
            rel, atom.variables, query.var_order, op_counter, galloping=galloping
        )
        iter_map[atom.rel_name] = it

    # At depth d for variable v, every atom mentioning v participates.
    var_atoms: list[list[Atom]] = []
    for d in range(num_vars):
        v = query.var_order[d]
        var_atoms.append([atom for atom in query.atoms if v in atom.variables])

    results: list[tuple[int, ...]] = []
    binding: list[int] = [0] * num_vars

    def _leapfrog_search(iters: list[TrieIterator]) -> int | None:
        """Find the next common key across all iterators (leapfrog)."""
        k = len(iters)
        if k == 0:
            return None
        for it in iters:
            if it.at_end():
                return None
        if k == 1:
            return iters[0].key()

        iters.sort(key=lambda it: it.key())
        max_key = iters[-1].key()

        i = 0
        while True:
            it = iters[i]
            cur = it.key()
            if cur == max_key:
                return max_key
            it.seek(max_key)
            if it.at_end():
                return None
            new_key = it.key()
            if new_key > max_key:
                max_key = new_key
            i = (i + 1) % k

    def _leapfrog_next(iters: list[TrieIterator]) -> int | None:
        """Advance past the current match and search for the next one."""
        iters[0].next()
        if iters[0].at_end():
            return None
        return _leapfrog_search(iters)

    def _enumerate(d: int) -> None:
        """Recursively enumerate join results at global depth d."""
        atoms_at_d = var_atoms[d]

        # Open each participating iterator one level deeper
        iters: list[TrieIterator] = []
        for atom in atoms_at_d:
            it = iter_map[atom.rel_name]
            it.open()
            iters.append(it)

        if not iters:
            # Unconstrained variable (shouldn't happen for well-formed queries)
            if d + 1 < num_vars:
                _enumerate(d + 1)
            else:
                results.append(tuple(binding))
        else:
            empty = any(it.at_end() for it in iters)
            if not empty:
                working = list(iters)  # shallow copy for sorting
                match = _leapfrog_search(working)
                while match is not None:
                    binding[d] = match
                    if d + 1 < num_vars:
                        _enumerate(d + 1)
                    else:
                        results.append(tuple(binding))
                    match = _leapfrog_next(working)

        # Backtrack: up each participating iterator
        for atom in atoms_at_d:
            iter_map[atom.rel_name].up()

    _enumerate(0)
    return results
