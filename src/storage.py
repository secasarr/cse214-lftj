"""Relation storage with trie-compatible sorted indexing.

Each Relation stores a set of tuples and can produce a *TrieIterator* for any
column permutation.  Internally, tuples are sorted lexicographically according
to the requested column order so that a single sorted array can be used as a
flat trie (the approach described by Veldhuizen 2014, §3).
"""

from __future__ import annotations


class Relation:
    """A named relation holding a set of integer tuples.

    Attributes:
        name: relation name (matches Atom.rel_name).
        arity: number of columns.
        tuples: raw set of tuples as inserted.
    """

    def __init__(self, name: str, arity: int) -> None:
        self.name = name
        self.arity = arity
        self.tuples: set[tuple[int, ...]] = set()
        self._sorted_cache: dict[tuple[int, ...], list[tuple[int, ...]]] = {}

    def add(self, tup: tuple[int, ...]) -> None:
        if len(tup) != self.arity:
            raise ValueError(f"Expected arity {self.arity}, got {len(tup)}")
        self.tuples.add(tup)
        self._sorted_cache.clear()

    def bulk_add(self, rows: list[tuple[int, ...]]) -> None:
        for t in rows:
            if len(t) != self.arity:
                raise ValueError(f"Expected arity {self.arity}, got {len(t)}")
        self.tuples.update(rows)
        self._sorted_cache.clear()

    def sorted_by(self, col_order: tuple[int, ...]) -> list[tuple[int, ...]]:
        """Return tuples re-ordered & sorted according to *col_order*.

        col_order is a permutation of range(arity). E.g. for a binary relation
        with columns (0,1), col_order=(1,0) sorts by column 1 first.
        """
        if col_order in self._sorted_cache:
            return self._sorted_cache[col_order]
        permuted = [tuple(t[c] for c in col_order) for t in self.tuples]
        permuted.sort()
        self._sorted_cache[col_order] = permuted
        return permuted

    def __len__(self) -> int:
        return len(self.tuples)


class RelationStore:
    """Container mapping relation names to Relation objects."""

    def __init__(self) -> None:
        self._rels: dict[str, Relation] = {}

    def add_relation(self, rel: Relation) -> None:
        self._rels[rel.name] = rel

    def get(self, name: str) -> Relation:
        return self._rels[name]

    def __contains__(self, name: str) -> bool:
        return name in self._rels

    def __getitem__(self, name: str) -> Relation:
        return self._rels[name]
