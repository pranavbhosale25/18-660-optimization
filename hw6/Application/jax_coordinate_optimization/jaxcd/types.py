"""Pure-data interfaces shared by the solver, algorithms, and user hooks."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol


PyTree = Any


class StepContext(NamedTuple):
    """Dynamic context of one selected-block update.

    ``step`` counts block updates, not sweeps. ``data`` is the current batch.
    ``params`` and ``value`` describe the point *before* the update. The optimizer
    state passed to a learning-rate schedule is also the pre-update state.
    All callables remain static in solver closures; this object contains data.
    """

    step: Any
    sweep: Any
    block_index: Any
    inner_step: Any
    params: PyTree
    data: PyTree
    hyper: PyTree
    value: Any
    gradient: PyTree
    key: Any


class Update(NamedTuple):
    """An additive update and, when available, its diagonal proximal metric.

    ``delta`` already includes the learning rate. ``metric`` is the positive
    diagonal step used by separable proximal hooks, not a Hessian. It is None
    for update rules that cannot expose a suitable diagonal metric.
    """

    delta: PyTree
    metric: PyTree | None


class Algorithm(Protocol):
    def init(self, params: PyTree) -> PyTree: ...

    def update(
        self,
        grads: PyTree,
        state: PyTree,
        params: PyTree,
        *,
        learning_rate: Any,
        context: StepContext,
        value_fn: Callable[[PyTree], Any],
    ) -> tuple[Update, PyTree]: ...


class SolverState(NamedTuple):
    params: PyTree
    optimizer_states: tuple[PyTree, ...]
    step: Any
    key: Any


class History(NamedTuple):
    objective: Any
    learning_rates: Any
    update_norm: Any


class Result(NamedTuple):
    params: PyTree
    state: SolverState
    history: History


Schedule = Callable[[StepContext, PyTree], Any]
Operator = Callable[[PyTree, Update, StepContext], PyTree]
