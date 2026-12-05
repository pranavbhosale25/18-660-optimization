"""Static expression trees with callable leaves and arbitrary reduction nodes.

The topology is Python configuration, captured once when JAX traces a solve.
Numeric parameters and data remain dynamic JAX inputs. There is no host
evaluation of numerical values in the compiled optimization loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Term:
    fn: Callable[[Any, Any], Any]
    name: str = "term"

    def __post_init__(self):
        if not callable(self.fn):
            raise TypeError("Term.fn must be callable(params, data).")

    def __call__(self, params, data):
        return self.fn(params, data)


@dataclass(frozen=True)
class Reduce:
    """Reduce the tuple of child outputs using a JAX-compatible callable.

    Leaves may return vectors or other PyTrees. The root passed to the solver
    must ultimately return a real scalar. Reducers need not be sums.
    """

    reducer: Callable[[tuple[Any, ...]], Any]
    children: tuple[Any, ...]
    name: str = "reduce"

    def __post_init__(self):
        object.__setattr__(self, "children", tuple(self.children))
        if not callable(self.reducer):
            raise TypeError("Reduce.reducer must be callable(values_tuple).")
        if not self.children:
            raise ValueError("A Reduce node must have at least one child.")
        if not all(callable(child) for child in self.children):
            raise TypeError("Every child must be a callable, Term, or Reduce.")

    def __call__(self, params, data):
        return self.reducer(tuple(child(params, data) for child in self.children))


def Sum(*children, name="sum"):
    """Convenience reduction for scalar or shape-compatible array children."""
    return Reduce(sum, tuple(children), name=name)
