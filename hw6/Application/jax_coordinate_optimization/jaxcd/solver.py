"""Differentiable sequential block optimization expressed as fixed-length scans."""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp

from .blocks import Block
from .types import History, Result, SolverState, StepContext


def _validate_params(params):
    leaves = jax.tree.leaves(params)
    if not leaves:
        raise ValueError("Parameters must contain at least one floating-point array.")
    for leaf in leaves:
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            raise TypeError("Optimized parameters must be real floating-point arrays.")
        if leaf.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
            raise TypeError("This implementation supports float32 and float64 parameters.")


def _scalar(fn, params, data):
    value = jnp.asarray(fn(params, data))
    if value.shape != () or not jnp.issubdtype(value.dtype, jnp.floating):
        raise ValueError("The objective root must return a real floating-point scalar.")
    return value


def _cast_like(value, reference):
    if jax.tree.structure(value) != jax.tree.structure(reference):
        raise ValueError("An update/projection must preserve the selected block PyTree.")

    def cast(new, old):
        new = jnp.asarray(new, dtype=old.dtype)
        if new.shape != old.shape:
            raise ValueError("An update/projection must preserve each block leaf shape.")
        return new

    return jax.tree.map(cast, value, reference)


def _distance(a, b, dtype):
    squares = [
        jnp.sum(jnp.square(x - y)).astype(dtype)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    ]
    square = sum(squares, jnp.zeros((), dtype=dtype))
    # Avoid the infinite derivative of sqrt(0) in an unselected jnp.where arm.
    safe = jnp.where(square > 0, square, jnp.ones_like(square))
    return jnp.where(square > 0, jnp.sqrt(safe), jnp.zeros_like(square))


def build_solver(
    objective: Callable,
    blocks: Sequence[Block],
    *,
    sweeps: int = 100,
    inner_steps: int = 1,
    regularizer: Callable | None = None,
    data_fn: Callable | None = None,
    remat: bool = False,
):
    """Build a pure JAX solver; wrap the returned function in ``jax.jit``.

    ``objective(params, data)`` is the smooth part used for differentiation.
    A separate ``regularizer`` contributes ONLY to the reported history. Put
    nonsmooth terms there when they are handled by block proximal operators;
    adding them to both places would double count them.

    A sweep visits the static block tuple in order, using the latest parameters
    (Gauss-Seidel). ``inner_steps`` updates one block before moving to the next.
    Each block has independent optimizer state and an independent local count.

    ``data_fn(data, step, key)`` may provide stochastic batches. Schedules see
    the current batch, current block gradient, global update index, dynamic
    hyperparameters, and the selected block's pre-update optimizer state.

    ``solve(initial_params, data, hyper=None, key=None, state=None)`` returns a
    Result containing params, resumable state, and fixed-shape history. When
    state is supplied, its params/key/counters are authoritative and the
    initial_params/key arguments are ignored. Resume requires the same block
    layout/algorithms/inner_steps and compatible data shapes.

    Static loop lengths enable reverse-mode AD. ``remat=True`` checkpoints a
    sweep, trading recomputation for memory. Exact projections and thresholding
    are piecewise differentiable, not smooth at active-set boundaries.

    The block list is unrolled once at trace time (heterogeneous shapes/states
    require static structure). Use a few meaningful blocks, or use the dedicated
    scan-based ``lasso_coordinate_descent`` for very many scalar coordinates.
    """
    blocks = tuple(blocks)
    if not callable(objective):
        raise TypeError("objective must be callable(params, data).")
    if not blocks:
        raise ValueError("At least one block must be provided.")
    if not isinstance(sweeps, int) or sweeps < 0:
        raise ValueError("sweeps must be a nonnegative static integer.")
    if not isinstance(inner_steps, int) or inner_steps < 1:
        raise ValueError("inner_steps must be a positive static integer.")
    updates_per_sweep = len(blocks) * inner_steps

    def solve(initial_params, data, hyper=None, key=None, state=None):
        hyper = {} if hyper is None else hyper
        if state is None:
            params = jax.tree.map(jnp.asarray, initial_params)
            _validate_params(params)
            states = tuple(block.algorithm.init(block.getter(params)) for block in blocks)
            state = SolverState(
                params=params,
                optimizer_states=states,
                step=jnp.asarray(0, dtype=jnp.int32),
                key=jax.random.key(0) if key is None else key,
            )
        else:
            _validate_params(state.params)
            if len(state.optimizer_states) != len(blocks):
                raise ValueError("Resumed optimizer state has the wrong number of blocks.")

        history_dtype = jnp.result_type(*jax.tree.leaves(state.params))

        def full_value(params):
            value = _scalar(objective, params, data)
            if regularizer is not None:
                value = value + _scalar(regularizer, params, data)
            return value.astype(history_dtype)

        initial_value = full_value(state.params)

        def sweep_body(current, unused):
            start_params = current.params
            params, step, random_key = current.params, current.step, current.key
            states = list(current.optimizer_states)
            sweep_rates = []
            for block_index, block in enumerate(blocks):
                def inner_body(carry, inner_index):
                    params, opt_state, step, random_key = carry
                    random_key, subkey = jax.random.split(random_key)
                    batch = data if data_fn is None else data_fn(data, step, subkey)
                    selected = block.getter(params)
                    selected_dtype = jnp.result_type(*jax.tree.leaves(selected))

                    def value_fn(candidate):
                        return _scalar(objective, block.setter(params, candidate), batch)

                    value, gradient = jax.value_and_grad(value_fn)(selected)
                    context = StepContext(
                        step=step,
                        sweep=step // updates_per_sweep,
                        block_index=jnp.asarray(block_index, jnp.int32),
                        inner_step=inner_index,
                        params=params,
                        data=batch,
                        hyper=hyper,
                        value=value,
                        gradient=gradient,
                        key=subkey,
                    )
                    rate = (
                        block.learning_rate(context, opt_state)
                        if callable(block.learning_rate)
                        else block.learning_rate
                    )
                    rate = jnp.asarray(rate, dtype=selected_dtype)
                    if rate.shape != ():
                        raise ValueError("A learning-rate schedule must return one scalar.")
                    update, opt_state = block.algorithm.update(
                        gradient, opt_state, selected,
                        learning_rate=rate, context=context, value_fn=value_fn,
                    )
                    if jax.tree.structure(update.delta) != jax.tree.structure(selected):
                        raise ValueError("Algorithm delta must match the block PyTree structure.")
                    candidate = jax.tree.map(lambda x, d: x + d, selected, update.delta)
                    if block.prox is not None:
                        candidate = block.prox(candidate, update, context)
                    if block.projection is not None:
                        candidate = block.projection(candidate, update, context)
                    candidate = _cast_like(candidate, selected)
                    params = block.setter(params, candidate)
                    return (params, opt_state, step + 1, random_key), rate.astype(history_dtype)

                (params, states[block_index], step, random_key), rates = jax.lax.scan(
                    inner_body,
                    (params, states[block_index], step, random_key),
                    jnp.arange(inner_steps, dtype=jnp.int32),
                )
                sweep_rates.append(rates)
            new_state = SolverState(params, tuple(states), step, random_key)
            metrics = (
                full_value(params),
                jnp.stack(sweep_rates),
                _distance(params, start_params, history_dtype),
            )
            return new_state, metrics

        body = jax.checkpoint(sweep_body) if remat else sweep_body
        final_state, (values, rates, update_norms) = jax.lax.scan(
            body, state, xs=None, length=sweeps,
        )
        history = History(
            objective=jnp.concatenate((initial_value[None], values)),
            learning_rates=rates,
            update_norm=update_norms,
        )
        return Result(final_state.params, final_state, history)

    return solve
