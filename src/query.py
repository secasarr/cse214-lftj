"""Query model: atoms, relations, variables, and variable orderings.

A full conjunctive query is represented as a list of Atom objects plus a
global variable ordering that determines the nesting depth of each variable
in the trie/leapfrog join.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Atom:
    """One relational atom, e.g. R(a, b).

    Attributes:
        rel_name: name of the relation (used as a key into the relation store).
        variables: ordered tuple of variable names bound to this atom's columns.
    """

    rel_name: str
    variables: tuple[str, ...]

    def __repr__(self) -> str:
        return f"{self.rel_name}({','.join(self.variables)})"


@dataclass
class Query:
    """A full conjunctive query: a set of atoms + a global variable ordering.

    The variable ordering determines the nesting order of the leapfrog join.
    Every variable that appears in any atom must be present in *var_order*.
    """

    atoms: list[Atom]
    var_order: tuple[str, ...]

    def __post_init__(self) -> None:
        all_vars: set[str] = set()
        for atom in self.atoms:
            all_vars.update(atom.variables)
        order_set = set(self.var_order)
        if all_vars != order_set:
            missing = all_vars - order_set
            extra = order_set - all_vars
            raise ValueError(
                f"Variable ordering mismatch. missing={missing}, extra={extra}"
            )

    @property
    def num_vars(self) -> int:
        return len(self.var_order)

    def atoms_for_var(self, var: str) -> list[Atom]:
        """Return atoms that mention *var*."""
        return [a for a in self.atoms if var in a.variables]

    def var_depth(self, var: str) -> int:
        """Return the 0-based depth of *var* in the global ordering."""
        return self.var_order.index(var)

    def atoms_bound_at(self, depth: int) -> list[Atom]:
        """Atoms whose *last* variable (in global ordering) is bound at *depth*.

        An atom becomes "active" (ready for iteration) once all of its variables
        have been bound, i.e. when its deepest variable is reached.
        """
        result = []
        for atom in self.atoms:
            deepest = max(self.var_order.index(v) for v in atom.variables)
            if deepest == depth:
                result.append(atom)
        return result

    def atoms_involving_up_to(self, depth: int) -> list[Atom]:
        """Atoms that reference the variable at *depth* AND all of whose
        variables are within [0..depth]."""
        bound_vars = set(self.var_order[: depth + 1])
        var_at_depth = self.var_order[depth]
        result = []
        for atom in self.atoms:
            avars = set(atom.variables)
            if var_at_depth in avars and avars <= bound_vars:
                result.append(atom)
        return result


# --------------- convenience constructors for standard queries ---------------


def triangle_query() -> Query:
    """R(a,b), S(b,c), T(a,c)  with ordering (a, b, c)."""
    return Query(
        atoms=[
            Atom("R", ("a", "b")),
            Atom("S", ("b", "c")),
            Atom("T", ("a", "c")),
        ],
        var_order=("a", "b", "c"),
    )


def four_cycle_query() -> Query:
    """R(a,b), S(b,c), T(c,d), U(a,d)  with ordering (a, b, c, d)."""
    return Query(
        atoms=[
            Atom("R", ("a", "b")),
            Atom("S", ("b", "c")),
            Atom("T", ("c", "d")),
            Atom("U", ("a", "d")),
        ],
        var_order=("a", "b", "c", "d"),
    )


def chain_query() -> Query:
    """R(a,b), S(b,c), T(c,d)  with ordering (a, b, c, d)."""
    return Query(
        atoms=[
            Atom("R", ("a", "b")),
            Atom("S", ("b", "c")),
            Atom("T", ("c", "d")),
        ],
        var_order=("a", "b", "c", "d"),
    )
