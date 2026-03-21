"""Trie iterator API for sorted relations (Veldhuizen 2014, S3).

A TrieIterator provides a hierarchical cursor over a relation whose tuples are
sorted in the global variable order.  At each *depth* the iterator exposes
distinct key values consistent with the prefix bound by ancestor levels.

Public interface
----------------
- open()   -- descend one level (must be on a valid key, or depth == -1)
- up()     -- ascend one level
- key()    -- current key value at this level
- next()   -- advance to the next distinct key at this level
- seek(k)  -- advance to the first key >= k at this level
- at_end() -- True when no more keys at this level
"""

from __future__ import annotations


class TrieIterator:
    """Flat-array trie iterator over a lexicographically sorted tuple list.

    Parameters
    ----------
    sorted_tuples : list of tuples already sorted in the desired column order.
    depth_count   : total number of trie levels (== arity after permutation).
    op_counter    : mutable dict for counting iterator operations (optional).
    """

    def __init__(
        self,
        sorted_tuples: list[tuple[int, ...]],
        depth_count: int,
        op_counter: dict | None = None,
        galloping: bool = False,
    ) -> None:
        self._data = sorted_tuples
        self._max_depth = depth_count
        self._n = len(sorted_tuples)
        self._ops = op_counter if op_counter is not None else {}
        self._galloping = galloping

        self._lo: list[int] = [0] * depth_count
        self._hi: list[int] = [self._n] * depth_count
        self._pos: list[int] = [0] * depth_count

        self._depth = -1

    def _inc(self, op: str) -> None:
        self._ops[op] = self._ops.get(op, 0) + 1

    def _key_at(self, idx: int) -> int:
        return self._data[idx][self._depth]

    @property
    def depth(self) -> int:
        return self._depth

    def open(self) -> None:
        """Descend into the next level."""
        self._inc("open")
        if self._depth >= 0:
            p = self._pos[self._depth]
            prefix = self._data[p][: self._depth + 1]
            new_lo = p
            # binary search for upper bound of this prefix
            left, right = p + 1, self._hi[self._depth]
            while left < right:
                mid = (left + right) // 2
                if self._data[mid][: self._depth + 1] <= prefix:
                    left = mid + 1
                else:
                    right = mid
            new_hi = left
        else:
            new_lo = 0
            new_hi = self._n

        self._depth += 1
        self._lo[self._depth] = new_lo
        self._hi[self._depth] = new_hi
        self._pos[self._depth] = new_lo

    def up(self) -> None:
        """Ascend one level."""
        self._inc("up")
        self._depth -= 1

    def key(self) -> int:
        """Current key value at this depth."""
        self._inc("key")
        p = self._pos[self._depth]
        if p >= self._hi[self._depth]:
            raise StopIteration("at_end")
        return self._key_at(p)

    def next(self) -> None:
        """Advance to the next distinct key at this depth."""
        self._inc("next")
        d = self._depth
        cur = self._key_at(self._pos[d])
        p = self._pos[d] + 1
        hi = self._hi[d]
        while p < hi and self._key_at(p) == cur:
            p += 1
        self._pos[d] = p

    def seek(self, target: int) -> None:
        """Advance to the first key >= *target* at this depth.

        When galloping mode is enabled, uses exponential search to locate
        a narrow candidate range before binary searching within it.
        This is O(log d) where d is the distance to the target, versus
        O(log n) for plain binary search.
        """
        self._inc("seek")
        d = self._depth
        lo = self._pos[d]
        hi = self._hi[d]
        if lo >= hi:
            return

        if self._galloping:
            if self._key_at(lo) >= target:
                return
            bound = 1
            while lo + bound < hi and self._key_at(lo + bound) < target:
                bound *= 2
            left = lo + (bound >> 1)
            right = min(lo + bound + 1, hi)
        else:
            left, right = lo, hi

        while left < right:
            mid = (left + right) // 2
            if self._key_at(mid) < target:
                left = mid + 1
            else:
                right = mid
        self._pos[d] = left

    def at_end(self) -> bool:
        """True if there are no more keys at this depth."""
        self._inc("at_end")
        return self._pos[self._depth] >= self._hi[self._depth]


def build_trie_iterator(
    relation,
    atom_vars: tuple[str, ...],
    global_order: tuple[str, ...],
    op_counter: dict | None = None,
    galloping: bool = False,
) -> TrieIterator:
    """Build a TrieIterator for *relation* with columns reordered to match the
    global variable ordering.

    atom_vars    : the variable names in the atom, in their original column order.
    global_order : the full query variable ordering.

    Columns are permuted so the atom's variables appear in the same relative
    order as they do in global_order.
    """
    var_to_col = {v: i for i, v in enumerate(atom_vars)}
    relevant = sorted(atom_vars, key=lambda v: global_order.index(v))
    col_order = tuple(var_to_col[v] for v in relevant)
    depth_count = len(atom_vars)
    sorted_tuples = relation.sorted_by(col_order)
    return TrieIterator(sorted_tuples, depth_count, op_counter, galloping=galloping)
