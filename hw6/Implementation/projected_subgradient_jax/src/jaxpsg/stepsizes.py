"""Composable scalar step sizes for the projected subgradient method.

A rule is pure: ``step, state = rule.update(context, state, params)``.
``params`` is an optional dictionary of JAX scalar overrides, so learning a
step-size hyperparameter does not require capturing it as a static argument.
Factory arguments are checked when they are ordinary Python real numbers;
dynamic overrides must obey the same documented domains.

Every update returns a scalar with the objective's floating dtype. Zero
subgradient norms are handled without division by zero. No rule normalizes
coordinates separately: even AdaGrad uses one scalar accumulator, preserving
the ordinary Euclidean projected subgradient update.

At a zero-norm guard, autodiff follows the selected finite branch. It does not
infer removable limits of a singular normalized/Polyak formula; even when a
particular objective's full update has a differentiable extension there, this
branch derivative need not equal that extension's derivative. Smooth autodiff
guarantees apply away from those singular branches.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp


class StepContext(NamedTuple):
    iteration: jax.Array
    value: jax.Array
    best_value: jax.Array
    grad_norm: jax.Array
    grad_sq_norm: jax.Array
    num_steps: jax.Array


class StepRule(NamedTuple):
    init: Callable[[jax.Array], Any]
    update: Callable[[StepContext, Any, Any], tuple[jax.Array, Any]]
    name: str


def _check(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if positive and value <= 0:
            raise ValueError(f"{name} must be positive")
        if nonnegative and value < 0:
            raise ValueError(f"{name} must be nonnegative")


def _get(params, name, default, context):
    value = default if params is None else params.get(name, default)
    return jnp.asarray(value, dtype=context.value.dtype)


def _divide_or_zero(numerator, denominator):
    """Both the selected and unselected branches have finite derivatives."""
    positive = denominator > 0
    safe = jnp.where(positive, denominator, jnp.ones_like(denominator))
    return jnp.where(positive, numerator / safe, jnp.zeros_like(numerator))


def _stateless(name, update):
    return StepRule(lambda x: (), update, name)


def constant(value=0.1):
    """Fixed ``alpha_t = value >= 0`` (override key: ``value``).

    Indefinitely fixing a positive step generally guarantees only an objective
    neighborhood for nonsmooth convex functions. Zero explicitly disables
    movement; the usual asymptotic guarantees require positive steps.
    """
    _check(value, "value", nonnegative=True)

    def update(context, state, params=None):
        return _get(params, "value", value, context), state

    return _stateless("constant", update)


def horizon(radius_bound, subgradient_bound):
    """Horizon-tuned ``alpha = R / (G sqrt(T))``.

    Override keys: ``radius_bound >= 0``, ``subgradient_bound > 0``.
    T is the solver's fixed number of updates. With valid R and G this yields
    the usual RG/sqrt(T) bound for the best iterate or the weighted average.
    """
    _check(radius_bound, "radius_bound", nonnegative=True)
    _check(subgradient_bound, "subgradient_bound", positive=True)

    def update(context, state, params=None):
        radius = _get(params, "radius_bound", radius_bound, context)
        bound = _get(params, "subgradient_bound", subgradient_bound, context)
        count = jnp.asarray(context.num_steps, dtype=context.value.dtype)
        denominator = bound * jnp.sqrt(jnp.maximum(count, 1))
        return _divide_or_zero(radius, denominator), state

    return _stateless("horizon", update)


def polynomial(scale=1.0, power=0.5, offset=1.0):
    """``alpha_t = scale / (t + offset)**power``.

    Override keys: ``scale >= 0``, ``power >= 0``, ``offset > 0``.
    For positive scale and 0 < power <= 1, steps diminish and are nonsummable.
    For 1/2 < power <= 1 they additionally have a finite sum of squares.
    power=1/2 inserted into the elementary weighted-average bound gives
    O(log(T)/sqrt(T)); do not confuse it with the horizon-tuned constant rule.
    power > 1 is allowed for experimentation but has a summable step sequence.
    """
    _check(scale, "scale", nonnegative=True)
    _check(power, "power", nonnegative=True)
    _check(offset, "offset", positive=True)

    def update(context, state, params=None):
        a = _get(params, "scale", scale, context)
        p = _get(params, "power", power, context)
        b = _get(params, "offset", offset, context)
        t = jnp.asarray(context.iteration, dtype=context.value.dtype)
        return a / jnp.power(t + b, p), state

    return _stateless("polynomial", update)


def inverse_sqrt(scale=1.0, offset=1.0):
    """Convenience form of polynomial(..., power=1/2)."""
    return polynomial(scale, 0.5, offset)._replace(name="inverse_sqrt")


def harmonic(scale=1.0, offset=1.0):
    """Convenience form of polynomial(..., power=1)."""
    return polynomial(scale, 1.0, offset)._replace(name="harmonic")


def square_summable(scale=1.0, power=0.75, offset=1.0):
    """Square-summable, nonsummable polynomial schedule: 1/2 < power <= 1.

    Dynamic overrides must preserve the same interval for this guarantee.
    """
    if isinstance(power, Real) and not 0.5 < power <= 1.0:
        raise ValueError("square_summable requires 0.5 < power <= 1")
    return polynomial(scale, power, offset)._replace(name="square_summable")


def constant_length(length=0.1):
    """``alpha_t = length / ||g_t||``; zero if the direction is zero.

    Override key: ``length >= 0``. The *unprojected* displacement has this
    length; projection can shorten it. A fixed positive length generally
    guarantees only a neighborhood of the optimum.
    """
    _check(length, "length", nonnegative=True)

    def update(context, state, params=None):
        amount = _get(params, "length", length, context)
        return _divide_or_zero(amount, context.grad_norm), state

    return _stateless("constant_length", update)


def diminishing_length(scale=1.0, power=0.5, offset=1.0):
    """``alpha_t = scale / ((t + offset)**power * ||g_t||)``.

    Override keys match polynomial(). Zero directions produce zero steps.
    The prescribed displacement is before projection, which may shorten it.
    Positive scale and 0 < power <= 1 give diminishing nonsummable lengths.
    """
    base = polynomial(scale, power, offset)

    def update(context, state, params=None):
        amount, _ = base.update(context, (), params)
        return _divide_or_zero(amount, context.grad_norm), state

    return _stateless("diminishing_length", update)


def _polyak_step(context, target, beta, max_step):
    gap = jnp.maximum(context.value - target, jnp.zeros_like(context.value))
    # Divide in stages: the squared norm can underflow/overflow although the
    # norm and the final scalar step are representable in the working dtype.
    # Apply beta last to avoid overflowing beta*gap before division.
    scaled_gap = _divide_or_zero(gap, context.grad_norm)
    step = beta * _divide_or_zero(scaled_gap, context.grad_norm)
    if max_step is not None:
        step = jnp.minimum(step, max_step)
    return step


def polyak(target, beta=1.0, max_step=None):
    """``alpha_t = beta * max(f(x_t)-target, 0) / ||g_t||**2``.

    Supply the exact optimal objective value as target for the classical
    Polyak guarantee (0 < beta < 2). If target is only a guessed value or lower
    bound, that guarantee must not be assumed. An optional positive max_step
    caps the step. Override keys: target, beta, max_step. A dynamic cap is
    accepted only when a finite default cap was specified in the factory.
    """
    _check(target, "target")
    _check(beta, "beta", positive=True)
    if isinstance(beta, Real) and beta >= 2:
        raise ValueError("classical Polyak requires 0 < beta < 2")
    if max_step is not None:
        _check(max_step, "max_step", positive=True)

    def update(context, state, params=None):
        goal = _get(params, "target", target, context)
        relaxation = _get(params, "beta", beta, context)
        cap = None if max_step is None else _get(params, "max_step", max_step, context)
        return _polyak_step(context, goal, relaxation, cap), state

    return _stateless("polyak", update)


def estimated_polyak(delta=1.0, delta_power=0.5, beta=1.0, max_step=None):
    """Polyak-style rule with ``target_t = best_value - delta/(t+1)**p``.

    Override keys: delta (>0), delta_power (>=0), beta (0,2), max_step.
    This target is an estimate, not a certified lower bound. Its convergence
    is not implied by the exact-f* Polyak theorem; use it experimentally.
    A cap is recommended if very small directions occur far from the target.
    """
    _check(delta, "delta", positive=True)
    _check(delta_power, "delta_power", nonnegative=True)
    # Reuse the exact rule's scalar parameter validation.
    polyak(0.0, beta, max_step)

    def update(context, state, params=None):
        amount = _get(params, "delta", delta, context)
        power = _get(params, "delta_power", delta_power, context)
        relaxation = _get(params, "beta", beta, context)
        t = jnp.asarray(context.iteration, dtype=context.value.dtype)
        goal = context.best_value - amount / jnp.power(t + 1, power)
        cap = None if max_step is None else _get(params, "max_step", max_step, context)
        return _polyak_step(context, goal, relaxation, cap), state

    return _stateless("estimated_polyak", update)


def strongly_convex(mu, scale=1.0, offset=1.0):
    """``alpha_t = scale / (mu * (t + offset))`` for known mu > 0.

    Override keys: mu (>0), scale (>=0), offset (>0). Strong convexity allows
    faster rates with suitable steps and averaging, but simply choosing 1/t
    does not make this solver's stepsize-weighted average O(1/T). Ordinary
    and suffix/weighted averaging have different guarantees.
    """
    _check(mu, "mu", positive=True)
    base = harmonic(scale, offset)

    def update(context, state, params=None):
        amount, _ = base.update(context, (), params)
        curvature = _get(params, "mu", mu, context)
        return _divide_or_zero(amount, curvature), state

    return _stateless("strongly_convex", update)


def adagrad(scale=1.0, epsilon=1e-8):
    """Scalar AdaGrad: ``scale / sqrt(sum_{s<=t} ||g_s||**2 + epsilon**2)``.

    Override keys: scale (>=0), epsilon (>0). The scalar accumulated squared
    norm is the rule's state. This is an optional adaptive extension, not a
    diagonal preconditioner; it retains the original Euclidean projection.
    """
    _check(scale, "scale", nonnegative=True)
    _check(epsilon, "epsilon", positive=True)

    def init(x):
        return jnp.zeros((), dtype=x.dtype)

    def update(context, state, params=None):
        accumulator = state + context.grad_sq_norm
        amount = _get(params, "scale", scale, context)
        eps = _get(params, "epsilon", epsilon, context)
        squared = accumulator + eps * eps
        positive = squared > 0
        # The inactive square root is evaluated at one, avoiding 0*infinity
        # in reverse mode even if a user supplies an underflowing epsilon.
        denominator = jnp.sqrt(jnp.where(positive, squared, jnp.ones_like(squared)))
        step = jnp.where(positive, amount / denominator, jnp.zeros_like(amount))
        return step, accumulator

    return StepRule(init, update, "adagrad")


__all__ = [
    "StepContext", "StepRule", "constant", "horizon", "polynomial",
    "inverse_sqrt", "harmonic", "square_summable", "constant_length",
    "diminishing_length", "polyak", "estimated_polyak", "strongly_convex",
    "adagrad",
]
