"""Aggregate valid subgradients sampled at the same point.

The convex subdifferential is convex. Consequently every nonnegative convex
combination below is itself a valid subgradient, assuming each input sample
is valid. These functions never sample at perturbed points or take an
unconstrained linear combination. Parameters are optional dynamic PyTrees.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .projections import project_simplex


class Aggregation(NamedTuple):
    direction: jax.Array
    weights: jax.Array


def _uniform(samples):
    if samples.ndim < 1 or samples.shape[0] < 1:
        raise ValueError("samples must have a nonempty leading sample axis")
    return jnp.full((samples.shape[0],), 1.0 / samples.shape[0], dtype=samples.dtype)


def _combine(samples, weights):
    """Combine sampled directions using one weight per sample.

    Parameters
    ----------
    samples
        A real floating-point ``jax.Array`` with shape
        ``(num_samples, *point_shape)``. Axis zero identifies the sample; all
        remaining axes belong to a single sampled direction. ``num_samples``
        is at least one. ``point_shape`` may be empty for a scalar decision
        variable. The package normally uses ``float32`` or ``float64``.
    weights
        A one-dimensional real floating-point ``jax.Array`` with shape
        ``(num_samples,)``. Calling policies normally supply the same dtype as
        ``samples``.

    Returns
    -------
    Aggregation
        ``direction`` is the combination over the leading sample axis and has
        shape ``point_shape``. With the package's normal same-dtype inputs,
        ``direction.dtype`` equals ``samples.dtype``. ``weights`` is the exact
        supplied weight array, retained for diagnostics and differentiation.

    Notes
    -----
    Support one sample, scalar samples, vectors, matrices, and higher-rank
    arrays. The operation must work with ``jax.jit``, ``jax.vmap``, and
    automatic differentiation. This helper does not decide whether weights
    are nonnegative or normalized; that is the calling policy's responsibility.
    """
    # STUDENT TODO: combine the leading sample axis and return Aggregation.
    direction = jnp.tensordot(weights, samples, axes=(0, 0))
    return Aggregation(direction, weights)


def mean():
    """Arithmetic mean; params is unused. This is the default aggregation."""
    def aggregate(key, samples, params=None):
        return _combine(samples, _uniform(samples))
    return aggregate


def first():
    """Use the first sampled subgradient (baseline); params is unused."""
    def aggregate(key, samples, params=None):
        weights = jnp.zeros_like(_uniform(samples)).at[0].set(1)
        return Aggregation(samples[0], weights)
    return aggregate


def random_convex():
    """Random convex combination, uniformly distributed on the weight simplex.

    Independent exponential variables normalized by their sum give a
    Dirichlet(1,...,1) distribution. This is uniform over *weights*, not over
    their image in the subgradient hull. params is unused.
    """
    def aggregate(key, samples, params=None):
        fallback = _uniform(samples)
        raw = jax.random.exponential(key, fallback.shape, dtype=samples.dtype)
        total = jnp.sum(raw)
        safe = jnp.where(total > 0, total, jnp.ones_like(total))
        weights = jnp.where(total > 0, raw / safe, fallback)
        return _combine(samples, weights)
    return aggregate


def minimum_norm(num_steps=32):
    """Approximate the smallest-norm direction represented by the samples.

    The returned direction must be represented by feasible convex weights on
    the sampled directions. ``num_steps`` is a static, nonnegative Python
    ``int`` giving the fixed number of inner updates. An optional scalar
    ``params['step_scale']`` controls the supplied inner step size and defaults
    to ``1.0``. It must be finite and satisfy ``0 < step_scale <= 1``.
    """
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 0:
        raise ValueError("num_steps must be a nonnegative Python integer")

    def aggregate(key, samples, params=None):
        """Aggregate a leading sample axis into one direction.

        ``key`` is a typed JAX PRNG key accepted for the common policy
        interface; this policy is deterministic and need not consume it.
        ``samples`` is a real ``float32`` or ``float64`` JAX array with shape
        ``(num_samples, *point_shape)``, where ``num_samples`` is at least one
        and each sampled direction contains at least one coordinate. ``params``
        is ``None`` or a mapping, normally a ``dict`` (which is also a JAX
        PyTree), whose optional ``step_scale`` entry is a finite real scalar
        compatible with ``samples.dtype`` and satisfying
        ``0 < step_scale <= 1``. It may be a traced JAX scalar, so the update
        must preserve automatic differentiation with respect to it wherever
        the underlying JAX operations are differentiable. The supplied outer
        code ultimately returns an ``Aggregation`` containing a direction of
        shape ``point_shape`` and a weight array of shape ``(num_samples,)``.
        """
        weights = _uniform(samples)
        flat = jnp.reshape(samples, (samples.shape[0], -1))
        magnitude = jnp.max(jnp.abs(flat))
        normalizer = jnp.where(magnitude > 0, magnitude, jnp.ones_like(magnitude))
        scaled = flat / normalizer
        bound = jnp.sum(jnp.square(scaled))
        safe = jnp.where(bound > 0, bound, jnp.ones_like(bound))
        scale = 1.0 if params is None else params.get("step_scale", 1.0)
        step = jnp.asarray(scale, dtype=samples.dtype) / safe

        def iteration(w, unused):
            """Perform one fixed-shape inner update of the weight vector.

            ``w`` has shape ``(num_samples,)`` and the same floating dtype as
            ``samples``. ``scaled`` has shape
            ``(num_samples, flattened_point_size)`` and the same dtype.
            ``step`` is a scalar JAX array of that dtype. ``unused`` is the
            unused scan input and is ``None`` for this scan.

            Return ``(next_weights, None)``. ``next_weights`` must have exactly
            ``w.shape`` and ``w.dtype`` and must remain a finite point on the
            probability simplex. The update should move toward a weight vector
            whose represented sampled direction has small Euclidean norm.

            The function must compile inside ``jax.lax.scan``: keep all
            loop-carried shapes fixed and do not make Python decisions using
            traced values. It must handle one sample, repeated samples,
            opposing samples, samples containing zero vectors, and the
            flattened representation of higher-rank directions. A scan with
            ``num_steps == 0`` still traces this body but executes no numerical
            updates, so the initial uniform weights remain in use. The final
            supplied code combines the resulting weights with the original,
            unscaled samples.
            """
            # STUDENT TODO: implement one feasible minimum-norm weight update.
            # Gradient of 0.5 * ||scaled.T @ w||^2, followed by projection.
            direction = w @ scaled
            gradient = scaled @ direction
            return project_simplex(w - step * gradient), None

        weights, _ = jax.lax.scan(iteration, weights, xs=None, length=num_steps)
        return _combine(samples, weights)

    return aggregate


__all__ = ["Aggregation", "mean", "first", "random_convex", "minimum_norm"]
