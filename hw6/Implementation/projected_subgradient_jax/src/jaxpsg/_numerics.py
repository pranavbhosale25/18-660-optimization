"""Stable Euclidean primitives shared by samplers and projections.

Scaling keeps representable tiny/large norms out of squared-norm underflow and
overflow. Analytic JVPs also avoid unstable derivative intermediates through
that scaling. They preserve derivatives wherever the norm/direction is smooth;
at zero they use explicitly documented finite conventions.
"""

import jax
import jax.numpy as jnp


@jax.custom_jvp
def euclidean_norm(x):
    """Euclidean/Frobenius norm, choosing the zero subgradient at zero."""
    scale = jnp.max(jnp.abs(x))
    positive = scale > 0
    scaled = x / jnp.where(positive, scale, jnp.ones_like(scale))
    square = jnp.sum(jnp.square(scaled))
    root = jnp.sqrt(jnp.where(positive, square, jnp.ones_like(square)))
    return jnp.where(positive, scale * root, jnp.zeros_like(root))


@jax.custom_jvp
def unit_direction(x):
    """x/||x|| with a finite zero value and zero derivative convention at zero."""
    scale = jnp.max(jnp.abs(x))
    positive = scale > 0
    scaled = x / jnp.where(positive, scale, jnp.ones_like(scale))
    square = jnp.sum(jnp.square(scaled))
    root = jnp.sqrt(jnp.where(positive, square, jnp.ones_like(square)))
    return jnp.where(positive, scaled / root, jnp.zeros_like(x))


@euclidean_norm.defjvp
def _euclidean_norm_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return euclidean_norm(x), jnp.sum(unit_direction(x) * dx)


@unit_direction.defjvp
def _unit_direction_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    unit = unit_direction(x)
    norm = euclidean_norm(x)
    positive = jnp.any(x != 0)
    denominator = jnp.where(positive, norm, jnp.ones_like(norm))
    tangent = (dx - unit * jnp.sum(unit * dx)) / denominator
    return unit, jnp.where(positive, tangent, jnp.zeros_like(tangent))
