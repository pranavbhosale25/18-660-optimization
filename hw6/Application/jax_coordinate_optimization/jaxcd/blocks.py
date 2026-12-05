"""Static block lenses: read/write a parameter leaf, slice, or joint PyTree."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .types import Algorithm, Operator, Schedule


@dataclass(frozen=True)
class Block:
    getter: Callable[[Any], Any]
    setter: Callable[[Any, Any], Any]
    algorithm: Algorithm
    learning_rate: float | Schedule
    prox: Operator | None = None
    projection: Operator | None = None
    name: str = "block"

    def __post_init__(self):
        if not callable(self.getter) or not callable(self.setter):
            raise TypeError("Block getter and setter must be callable.")
        if not hasattr(self.algorithm, "init") or not hasattr(self.algorithm, "update"):
            raise TypeError("An algorithm must provide init and update methods.")
        if not callable(self.learning_rate) and self.learning_rate < 0:
            raise ValueError("A constant learning rate must be nonnegative.")


def _as_path(path):
    if isinstance(path, str):
        return (path,)
    return tuple(path)


def _get(tree, path):
    for key in path:
        tree = tree[key]
    return tree


def _set(tree, path, value):
    if not path:
        return value
    key, rest = path[0], path[1:]
    replacement = _set(tree[key], rest, value)
    if isinstance(tree, dict):
        result = tree.copy()
        result[key] = replacement
        return result
    if isinstance(tree, list):
        result = list(tree)
        result[key] = replacement
        return result
    if isinstance(tree, tuple):
        result = list(tree)
        result[key] = replacement
        if hasattr(tree, "_fields"):
            return type(tree)(*result)
        return tuple(result)
    raise TypeError(
        "path_block supports dict/list/tuple containers; use a custom Block "
        "getter/setter for other registered PyTree containers."
    )


def path_block(path, algorithm, learning_rate, prox=None, projection=None, name=None):
    """Select a leaf or a complete subtree. Empty path selects the full tree."""
    path = _as_path(path)
    return Block(
        getter=lambda params: _get(params, path),
        setter=lambda params, value: _set(params, path, value),
        algorithm=algorithm,
        learning_rate=learning_rate,
        prox=prox,
        projection=projection,
        name=name or "/".join(map(str, path)) or "all",
    )


def index_block(path, index, algorithm, learning_rate, prox=None, projection=None, name=None):
    """Select a static index/slice of an array leaf, preserving its shape."""
    path = _as_path(path)
    return Block(
        getter=lambda params: _get(params, path)[index],
        setter=lambda params, value: _set(
            params, path, _get(params, path).at[index].set(value)
        ),
        algorithm=algorithm,
        learning_rate=learning_rate,
        prox=prox,
        projection=projection,
        name=name or f"{'/'.join(map(str, path)) or 'array'}[{index}]",
    )
