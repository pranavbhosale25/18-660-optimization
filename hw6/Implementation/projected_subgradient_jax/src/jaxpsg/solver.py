"""Composable, finite-horizon projected subgradient optimization in JAX.

Every numerical operation in the iteration is a JAX operation. Fixed scan
lengths support reverse-mode differentiation; no derivative through a discrete
active-set choice or an actual mathematical kink is implied.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import aggregation, projections, stepsizes
from ._numerics import euclidean_norm


class History(NamedTuple):
    """Post-update points/values; statistics describe the update leading to them."""

    x: jax.Array
    value: jax.Array
    best_value: jax.Array
    step_size: jax.Array
    grad_norm: jax.Array
    sample_variance: jax.Array


class Result(NamedTuple):
    """A PyTree, so results can be returned by jit, vmap, and differentiated."""

    x: jax.Array
    value: jax.Array
    best_x: jax.Array
    best_value: jax.Array
    average_x: jax.Array
    average_value: jax.Array
    key: jax.Array
    step_state: Any
    history: History | None


class _State(NamedTuple):
    x: jax.Array
    value: jax.Array
    best_x: jax.Array
    best_value: jax.Array
    average_x: jax.Array
    total_weight: jax.Array
    key: jax.Array
    step_state: Any


def _safe_norm(vector):
    """Scaled norm with an analytic JVP, including a finite zero convention."""
    return euclidean_norm(vector)


def make_solver(
    objective: Callable,
    oracle: Callable | None = None,
    *,
    projection: Callable = projections.identity,
    step_size: stepsizes.StepRule | None = None,
    aggregator: Callable | None = None,
    num_steps: int = 1000,
    num_samples: int = 1,
    record_history: bool = False,
    checkpoint: bool = False,
    jit: bool = True,
) -> Callable:
    """Build a solver from independently swappable JAX callables.

    Parameters
    ----------
    objective
        ``objective(x, args) -> scalar``. ``args`` may be any JAX PyTree.
    oracle
        ``oracle(key, x, args) -> g`` with g the same shape as x. Each returned
        g must be a valid subgradient at *that same x*. Defaults to
        ``jax.grad(objective)``; for nonsmooth objectives, provide an explicit
        oracle whose subgradient convention you control.
    projection
        ``projection(x, params) -> feasible_x``; applied to x0 and every update.
    step_size
        A StepRule from stepsizes, or a custom compatible rule.
    aggregator
        ``aggregator(key, samples, params) -> Aggregation(direction, weights)``.
        A convex combination of valid subgradients is still valid. The default
        is arithmetic mean. A custom rule must preserve this property for the
        standard convex convergence guarantees to apply.
    num_steps, num_samples
        Static positive sample count and nonnegative iteration count. Changing
        these constructs a different compiled program.
    record_history
        Store O(num_steps * x.size) iterates, or omit them (default).
    checkpoint
        Rematerialize scan-body intermediates during reverse-mode autodiff.
        This reduces saved intermediates, not every source of O(T) AD memory.
    jit
        Compile the returned function. False is useful for debugging and for
        composing your own outer JAX transformations.

    Returns
    -------
    solve
        ``solve(x0, key, args=None, step_params=None, projection_params=None,
        aggregation_params=None) -> Result``. Floating iterates use x0.dtype.
        Differentiable hyperparameters belong in these explicit argument
        PyTrees. The key is explicit, split without reuse, and returned advanced.

    Notes
    -----
    ``average_x`` is the step-size-weighted average of the *pre-update* points
    x_0,...,x_(T-1), exactly matching the usual bound. ``best_x`` includes x_T.
    If T=0 or every step is zero, average_x is the initial projected point.
    No stopping criterion hides data-dependent loop lengths. Differentiate
    Result.x or Result.average_x for a finite-iteration solution map; best_x
    additionally has discrete best-iterate selection boundaries.
    """
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 0:
        raise ValueError("num_steps must be a nonnegative Python integer")
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError("num_samples must be a positive Python integer")
    step_rule = stepsizes.constant(0.1) if step_size is None else step_size
    combine = aggregation.mean() if aggregator is None else aggregator
    if oracle is None:
        gradient = jax.grad(objective, argnums=0)

        def sample_one(key, x, args):
            del key
            return gradient(x, args)
    else:
        sample_one = oracle
    sample_many = jax.vmap(sample_one, in_axes=(0, None, None))

    def solve(x0, key, args=None, step_params=None, projection_params=None,
              aggregation_params=None):
        x0 = jnp.asarray(x0)
        if x0.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
            raise TypeError("x0 must have float32 or float64 dtype; use runtime.configure")
        if x0.size == 0:
            raise ValueError("x0 must contain at least one coordinate")
        dtype = x0.dtype

        def evaluate(x):
            value = jnp.asarray(objective(x, args), dtype=dtype)
            if value.shape != ():
                raise ValueError("objective must return a scalar")
            return value

        def project(x):
            y = jnp.asarray(projection(x, projection_params), dtype=dtype)
            if y.shape != x0.shape:
                raise ValueError("projection must preserve the shape of x")
            return y

        initial_x = project(x0)
        initial_value = evaluate(initial_x)
        initial = _State(
            initial_x, initial_value, initial_x, initial_value, initial_x,
            jnp.zeros((), dtype), key, step_rule.init(initial_x),
        )

        def body(state, iteration):
            next_key, sample_key, aggregate_key = jax.random.split(state.key, 3)
            sample_keys = jax.random.split(sample_key, num_samples)
            samples = jnp.asarray(sample_many(sample_keys, state.x, args), dtype=dtype)
            if samples.shape != (num_samples,) + x0.shape:
                raise ValueError("oracle must return a subgradient with x's shape")
            combined = combine(aggregate_key, samples, aggregation_params)
            g = jnp.asarray(combined.direction, dtype=dtype)
            if g.shape != x0.shape:
                raise ValueError("aggregator must preserve the shape of x")
            squared_norm = jnp.sum(jnp.square(g))
            norm = _safe_norm(g)
            context = stepsizes.StepContext(
                iteration, state.value, state.best_value, norm, squared_norm,
                jnp.asarray(num_steps, dtype=jnp.int32),
            )
            alpha, step_state = step_rule.update(context, state.step_state, step_params)
            alpha = jnp.asarray(alpha, dtype=dtype)
            if alpha.shape != ():
                raise ValueError("a StepRule must return a scalar step size")
            x = project(state.x - alpha * g)
            value = evaluate(x)
            improves = value < state.best_value
            best_x = jnp.where(improves, x, state.best_x)
            best_value = jnp.where(improves, value, state.best_value)
            total_weight = state.total_weight + alpha
            safe_weight = jnp.where(total_weight > 0, total_weight, jnp.ones((), dtype))
            # Online averaging avoids growing weighted sums of all coordinates.
            average_x = state.average_x + (alpha / safe_weight) * (state.x - state.average_x)
            new_state = _State(x, value, best_x, best_value, average_x,
                               total_weight, next_key, step_state)
            if record_history:
                centered = samples - jnp.mean(samples, axis=0)
                variance = jnp.mean(jnp.sum(centered.reshape((num_samples, -1)) ** 2, axis=1))
                history = History(x, value, best_value, alpha, norm, variance)
            else:
                history = None
            return new_state, history

        scan_body = jax.checkpoint(body) if checkpoint else body
        final, history = jax.lax.scan(scan_body, initial,
                                      jnp.arange(num_steps, dtype=jnp.int32))
        return Result(final.x, final.value, final.best_x, final.best_value,
                      final.average_x, evaluate(final.average_x), final.key,
                      final.step_state, history)

    return jax.jit(solve) if jit else solve


def make_batched_solver(solver: Callable, *, batched_args: bool = False,
                        jit: bool = True) -> Callable:
    """Vectorize independent runs; x0 and key always have leading batch axes.

    With batched_args=False all runs share problem data. With True, every
    array leaf of args has a leading batch axis. Step/projection/aggregation
    parameters are shared; use jax.vmap directly for more general axes.
    """
    axes = (0, 0, 0 if batched_args else None, None, None, None)
    mapped = jax.vmap(solver, in_axes=axes)

    def batch(x0, key, args=None, step_params=None, projection_params=None,
              aggregation_params=None):
        return mapped(x0, key, args, step_params, projection_params, aggregation_params)

    return jax.jit(batch) if jit else batch
