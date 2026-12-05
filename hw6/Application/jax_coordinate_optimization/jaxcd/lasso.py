"""Residual-cached exact scalar coordinate descent for box-constrained LASSO.

Unlike the generic block engine this has no Python loop over features: two
``lax.scan`` loops handle coordinates and sweeps. Each scalar update costs O(n)
for a dense matrix. This path is useful when thousands of scalar blocks would
otherwise enlarge the generic solver's traced graph.
"""

from __future__ import annotations

from typing import NamedTuple, Any

import jax
import jax.numpy as jnp


class LassoResult(NamedTuple):
    params: Any
    residual: Any
    objective: Any
    stationarity: Any


def lasso_coordinate_descent(
    X, y, lam, *, sweeps=100, initial=None, ridge=0.0,
    lower=-jnp.inf, upper=jnp.inf, remat=False,
):
    """Solve 0.5/n ||X b-y||² + lam ||b||₁ + 0.5 ridge ||b||² in a box.

    Inputs X,y must already be centered if an unpenalized intercept is wanted.
    X,y,lam,ridge,bounds,initial are differentiable numerical inputs. sweeps and
    remat are static configuration (capture them in a closure before jit/vmap).
    Scalar or vector bounds are supported. The initial point is projected into
    the box. This is a fixed-budget differentiable solve, not implicit AD at
    convergence. Valid input requires lam >= 0, ridge >= 0, lower <= upper.

    stationarity is the infinity norm of a unit-step proximal-gradient mapping;
    it is zero at an optimum, including when box bounds are active. It is not
    an objective-gap bound. The LASSO result can have nonunique coefficients.
    """
    if not isinstance(sweeps, int) or sweeps < 0:
        raise ValueError("sweeps must be a nonnegative static integer.")
    X, y = jnp.asarray(X), jnp.asarray(y)
    if X.ndim != 2 or y.shape != (X.shape[0],) or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Expected nonempty X with shape (n,p) and y with shape (n,).")
    if X.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
        raise TypeError("X must have dtype float32 or float64.")
    dtype = X.dtype
    y = y.astype(dtype)
    lam, ridge = jnp.asarray(lam, dtype), jnp.asarray(ridge, dtype)
    if lam.shape != () or ridge.shape != ():
        raise ValueError("lam and ridge must be scalars.")
    lo = jnp.broadcast_to(jnp.asarray(lower, dtype), (X.shape[1],))
    hi = jnp.broadcast_to(jnp.asarray(upper, dtype), (X.shape[1],))
    beta = jnp.zeros(X.shape[1], dtype) if initial is None else jnp.asarray(initial, dtype)
    if beta.shape != (X.shape[1],):
        raise ValueError("initial must have shape (p,).")
    beta = jnp.clip(beta, lo, hi)
    n = jnp.asarray(X.shape[0], dtype)
    curvature = jnp.sum(jnp.square(X), axis=0) / n

    def soft(v):
        # This equivalent form also has the correct identity derivative at
        # v == 0 when lam == 0; sign(v)*relu(abs(v)-lam) does not.
        return jnp.maximum(v - lam, 0) - jnp.maximum(-v - lam, 0)

    def value(beta, residual):
        return (jnp.vdot(residual, residual) / (2*n)
                + lam*jnp.sum(jnp.abs(beta)) + ridge*jnp.vdot(beta, beta)/2)

    def one_sweep(carry, unused):
        def coordinate(carry, j):
            beta, residual = carry
            column = X[:, j]
            old = beta[j]
            correlation = jnp.vdot(column, residual)/n + curvature[j]*old
            denominator = curvature[j] + ridge
            safe_denominator = jnp.where(denominator > 0, denominator, 1)
            candidate = jnp.where(denominator > 0, soft(correlation)/safe_denominator, 0)
            new = jnp.clip(candidate, lo[j], hi[j])
            residual = residual + column*(old-new)
            beta = beta.at[j].set(new)
            return (beta, residual), None

        (beta, residual), _ = jax.lax.scan(
            coordinate, carry, jnp.arange(X.shape[1], dtype=jnp.int32),
        )
        return (beta, residual), value(beta, residual)

    residual = y - X @ beta
    initial_value = value(beta, residual)
    body = jax.checkpoint(one_sweep) if remat else one_sweep
    (beta, residual), history = jax.lax.scan(
        body, (beta, residual), xs=None, length=sweeps,
    )
    gradient = -(X.T @ residual)/n + ridge*beta
    mapping = beta - jnp.clip(soft(beta-gradient), lo, hi)
    return LassoResult(
        beta, residual, jnp.concatenate((initial_value[None], history)),
        jnp.max(jnp.abs(mapping)),
    )
