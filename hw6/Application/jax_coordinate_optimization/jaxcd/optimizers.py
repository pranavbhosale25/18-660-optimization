"""Pure JAX update rules for one selected coordinate block.

An update contains an additive displacement and, when known, a diagonal
proximal step.  This second quantity makes adaptive L1 updates unambiguous:
Adam's threshold is its coordinate-dependent step times the L1 weight.
Dense Newton and arbitrary Optax transforms do not invent a diagonal metric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.special import logsumexp

from .types import Update


def _zeros(tree):
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def _dtype(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        raise ValueError("An optimizer block must contain at least one array.")
    return jnp.result_type(*leaves)


class SGDState(NamedTuple):
    momentum: Any
    count: Any


@dataclass(frozen=True)
class SGD:
    """Gradient descent, or SGD when the solver supplies minibatches.

    Momentum follows the trace convention ``m <- momentum * m + gradient``.
    With Nesterov enabled the direction is ``gradient + momentum * m``.
    ``momentum=0`` is vanilla gradient descent.  The state is local to a block.
    """

    momentum: float = 0.0
    nesterov: bool = False

    def __post_init__(self):
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1).")

    def init(self, params):
        return SGDState(_zeros(params), jnp.asarray(0, dtype=jnp.int32))

    def update(self, grads, state, params, *, learning_rate, context, value_fn):
        del context, value_fn
        momentum = jax.tree_util.tree_map(
            lambda m, g: jnp.asarray(self.momentum, g.dtype) * m + g,
            state.momentum,
            grads,
        )
        if self.nesterov:
            direction = jax.tree_util.tree_map(
                lambda g, m: g + jnp.asarray(self.momentum, g.dtype) * m,
                grads,
                momentum,
            )
        else:
            direction = momentum
        delta = jax.tree_util.tree_map(
            lambda d, p: -jnp.asarray(learning_rate, dtype=p.dtype) * d,
            direction,
            params,
        )
        # A scalar explicitly denotes an isotropic metric, including for
        # matrix or PyTree blocks.  Proximal operators may broadcast it.
        metric = jnp.asarray(learning_rate, dtype=_dtype(params))
        return Update(delta, metric), SGDState(momentum, state.count + 1)


# A descriptive alias without a separate implementation or state convention.
GradientDescent = SGD
GD = SGD


class AdamState(NamedTuple):
    momentum: Any
    variance: Any
    count: Any


@dataclass(frozen=True)
class Adam:
    """Adam with a differentiable-at-zero denominator.

    ``eps_root`` is inside the square root.  Its positive default is deliberate:
    differentiating a solve through ``sqrt(v)`` at ``v=0`` can otherwise produce
    NaNs even if an epsilon is added *outside* the root.  This is a slightly
    regularized Adam denominator, not bitwise identical to every Adam library.

    The emitted diagonal metric is ``lr / (sqrt(v_hat + eps_root) + eps)``.
    L1 proximal operators use that metric; momentum is the bias-corrected
    first moment.  This does not assert convergence for arbitrary schedules.
    """

    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    eps_root: float = 1e-8

    def __post_init__(self):
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ValueError("Adam beta1 and beta2 must be in [0, 1).")
        if self.eps < 0.0 or self.eps_root <= 0.0:
            raise ValueError("eps must be nonnegative and eps_root strictly positive.")

    def init(self, params):
        return AdamState(_zeros(params), _zeros(params), jnp.asarray(0, jnp.int32))

    def update(self, grads, state, params, *, learning_rate, context, value_fn):
        del context, value_fn
        count = state.count + 1
        momentum = jax.tree_util.tree_map(
            lambda m, g: jnp.asarray(self.beta1, g.dtype) * m
            + jnp.asarray(1.0 - self.beta1, g.dtype) * g,
            state.momentum,
            grads,
        )
        variance = jax.tree_util.tree_map(
            lambda v, g: jnp.asarray(self.beta2, g.dtype) * v
            + jnp.asarray(1.0 - self.beta2, g.dtype) * jnp.square(g),
            state.variance,
            grads,
        )

        def first_moment(m):
            b1 = jnp.asarray(self.beta1, m.dtype)
            return m / (1 - b1 ** count.astype(m.dtype))

        def inverse_metric(v, p):
            b2 = jnp.asarray(self.beta2, v.dtype)
            vhat = v / (1 - b2 ** count.astype(v.dtype))
            denom = jnp.sqrt(vhat + jnp.asarray(self.eps_root, v.dtype))
            denom = denom + jnp.asarray(self.eps, v.dtype)
            return (jnp.asarray(learning_rate, p.dtype) / denom).astype(p.dtype)

        mhat = jax.tree_util.tree_map(first_moment, momentum)
        metric = jax.tree_util.tree_map(inverse_metric, variance, params)
        delta = jax.tree_util.tree_map(lambda d, m: -d * m, metric, mhat)
        return Update(delta, metric), AdamState(momentum, variance, count)


class NewtonState(NamedTuple):
    count: Any
    damping_shift: Any


@dataclass(frozen=True)
class DampedNewton:
    """Dense second-order update on a small selected block.

    The Hessian is computed on the current block-restricted objective, so
    supplying stochastic data also gives a stochastic Newton update.  A smooth
    Gershgorin lower bound supplies a sufficient positive-definite shift; this
    is conservative for some dense Hessians.  Complexity is cubic in the block
    dimension and quadratic in memory.  It is not a scalable Shampoo method.

    For an SPD Hessian well above zero, the shift is approximately ``damping``.
    This rule exposes no diagonal proximal metric.  Use it with no prox, a
    custom metric-aware operator, or an explicitly chosen projection heuristic.
    """

    damping: float = 1e-3
    smoothness: float = 1e-6

    def __post_init__(self):
        if self.damping <= 0.0 or self.smoothness <= 0.0:
            raise ValueError("Newton damping and smoothness must be positive.")

    def init(self, params):
        return NewtonState(
            jnp.asarray(0, jnp.int32), jnp.asarray(self.damping, _dtype(params))
        )

    def update(self, grads, state, params, *, learning_rate, context, value_fn):
        del context
        flat, unravel = ravel_pytree(params)
        gradient, _ = ravel_pytree(grads)
        hessian = jax.hessian(lambda z: value_fn(unravel(z)))(flat)
        hessian = (hessian + hessian.T) * jnp.asarray(0.5, flat.dtype)
        tau = jnp.asarray(self.smoothness, flat.dtype)

        # sqrt(h^2 + tau^2) >= |h|, and softmin <= minimum.  Consequently
        # lower <= lambda_min(H).  No eigenvector derivative is required.
        smooth_abs = jnp.sqrt(jnp.square(hessian) + jnp.square(tau))
        offdiag_bound = jnp.sum(smooth_abs, axis=1) - jnp.diag(smooth_abs)
        row_bounds = jnp.diag(hessian) - offdiag_bound
        lower = -tau * logsumexp(-row_bounds / tau)
        shift = jnp.asarray(self.damping, flat.dtype) + tau * jax.nn.softplus(-lower / tau)
        regularized = hessian + shift * jnp.eye(flat.size, dtype=flat.dtype)
        direction = jnp.linalg.solve(regularized, gradient)
        delta = unravel(-jnp.asarray(learning_rate, flat.dtype) * direction)
        return Update(delta, None), NewtonState(state.count + 1, shift)


@dataclass(frozen=True)
class OptaxAdapter:
    """Adapt an Optax gradient transformation without flattening its blocks.

    Construct the Optax transform with nominal learning rate 1.0.  This adapter
    scales its additive updates by the solver's state-aware learning rate.
    For algorithms with multiple internal learning rates, set all rates whose
    external scaling you intend to control consistently.

    ``extra_args(context, value_fn)`` optionally returns extra update keywords,
    e.g. a block-restricted objective for an Optax line-search transformation.
    Parameters, momenta, and matrix shapes remain native PyTrees.  This supports
    ``optax.contrib.muon`` and future compatible transformations.  A generic
    transform cannot promise differentiability: choose its operations and
    extra arguments accordingly.  For example, Optax 0.2.9 Muon's default
    Frobenius norm normalization has a nonfinite derivative at a zero matrix.
    Its ``preconditioning="aol", adam_eps_root=1e-8`` configuration was checked
    here to have finite derivatives at zero as well as at nonzero matrices.
    Optax is imported only on construction.
    """

    tx: Any
    extra_args: Callable[[Any, Callable], Mapping[str, Any]] | None = None
    _wrapped: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        try:
            import optax
        except ImportError as exc:
            raise ImportError("OptaxAdapter requires the optional 'optax' dependency.") from exc
        object.__setattr__(self, "_wrapped", optax.with_extra_args_support(self.tx))

    def init(self, params):
        return self._wrapped.init(params)

    def update(self, grads, state, params, *, learning_rate, context, value_fn):
        extra = {} if self.extra_args is None else self.extra_args(context, value_fn)
        raw_delta, new_state = self._wrapped.update(grads, state, params, **extra)
        delta = jax.tree_util.tree_map(
            lambda d, p: jnp.asarray(learning_rate, p.dtype) * jnp.asarray(d, p.dtype),
            raw_delta,
            params,
        )
        return Update(delta, None), new_state


__all__ = [
    "SGD", "GradientDescent", "GD", "SGDState", "Adam", "AdamState",
    "DampedNewton", "NewtonState", "OptaxAdapter",
]
