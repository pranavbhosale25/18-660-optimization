"""Reproducible convex problems with analytic optima and rich subdifferentials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp

from . import oracles, projections


@dataclass(frozen=True)
class Problem:
    """Host-side problem bundle; pass its functions/data separately to a solver."""

    name: str
    objective: Callable
    oracle: Callable
    projection: Callable
    x0: Any
    args: Any
    x_star: Any
    f_star: Any
    description: str


def quadratic_box(dimension=16, *, dtype=jnp.float32):
    """Smooth reference with an exact clipped quadratic minimizer."""
    center = jnp.linspace(-2, 2, dimension, dtype=dtype)
    args = {"center": center}

    def objective(x, args):
        return jnp.asarray(0.5, x.dtype) * jnp.sum(jnp.square(x - args["center"]))

    def oracle(key, x, args):
        del key
        return x - args["center"]

    projection = projections.box(-1.0, 1.0)
    optimum = projection(center)
    return Problem(
        "quadratic_box", objective, oracle, projection,
        jnp.zeros_like(center), args, optimum, objective(optimum, args),
        "Smooth quadratic on [-1,1]^d; all subgradient samples coincide.",
    )


def l1_quadratic(dimension=64, *, weight=0.5, mu=1.0, bound=2.0, dtype=jnp.float32):
    """l1-regularized quadratic on a box; soft-thresholding gives the optimum."""
    if mu <= 0 or weight < 0 or bound < 0:
        raise ValueError("require mu > 0, weight >= 0, bound >= 0")
    center = jnp.linspace(-2, 2, dimension, dtype=dtype)
    args = {"center": center, "weight": jnp.asarray(weight, dtype), "mu": jnp.asarray(mu, dtype)}

    def objective(x, args):
        return (
            args["mu"] * jnp.asarray(0.5, x.dtype) * jnp.sum(jnp.square(x - args["center"]))
            + args["weight"] * jnp.sum(jnp.abs(x))
        )

    def oracle(key, x, args):
        return args["mu"] * (x - args["center"]) + args["weight"] * oracles.l1(key, x)

    projection = projections.box(-bound, bound)
    optimum = projection(jnp.sign(center) * jnp.maximum(jnp.abs(center) - weight / mu, 0))
    return Problem(
        "l1_quadratic", objective, oracle, projection,
        jnp.zeros_like(center), args, optimum, objective(optimum, args),
        f"At zero the l1 term has the full [-1,1]^{dimension} subdifferential: "
        f"infinitely many choices and 2**{dimension} extreme points.",
    )


def l2_quadratic(dimension=32, *, weight=1.0, mu=1.0, radius=2.0, dtype=jnp.float32):
    """Euclidean-norm regularization plus a quadratic, on a centered l2 ball."""
    if mu <= 0 or weight < 0 or radius < 0:
        raise ValueError("require mu > 0, weight >= 0, radius >= 0")
    center = jnp.linspace(-1.5, 1.5, dimension, dtype=dtype)
    args = {"center": center, "weight": jnp.asarray(weight, dtype), "mu": jnp.asarray(mu, dtype)}

    def objective(x, args):
        return (
            args["mu"] * jnp.asarray(0.5, x.dtype) * jnp.sum(jnp.square(x - args["center"]))
            + args["weight"] * oracles.l2_value(x)
        )

    def oracle(key, x, args):
        return args["mu"] * (x - args["center"]) + args["weight"] * oracles.l2(key, x)

    projection = projections.l2_ball(radius)
    norm = oracles.l2_value(center)
    denominator = jnp.where(norm > 0, norm, jnp.ones_like(norm))
    optimum = projection(jnp.maximum(1 - weight / (mu * denominator), 0) * center)
    return Problem(
        "l2_quadratic", objective, oracle, projection,
        jnp.zeros_like(center), args, optimum, objective(optimum, args),
        f"At zero the norm term has the entire {dimension}-dimensional Euclidean unit ball "
        "as its subdifferential; away from zero its subgradient is unique.",
    )


def many_active_max(dimension=32, *, num_pieces=2048, mu=0.1, seed=7, mode="convex", dtype=jnp.float32):
    """A maximum with thousands of exactly tied affine branches at x0=ones.

    Positive rows are coordinate vectors or sparse probability vectors with
    power-of-two weights; the negative rows are their opposites. This makes
    all positive branches exactly 1 at x0, even in float32. Coordinate rows
    ensure the maximum equals ||x||_infinity, so the optimum is analytically 0.
    Extra rows provide many distinct active affine representations; the active
    subdifferential is a continuum, regardless of the finite branch count.
    """
    if dimension < 2 or num_pieces < 2 * dimension or num_pieces % 2:
        raise ValueError("require dimension >= 2 and even num_pieces >= 2*dimension")
    if mu < 0:
        raise ValueError("mu must be nonnegative")
    half = num_pieces // 2
    extra_count = half - dimension
    support_size = 1 << (min(dimension, 8).bit_length() - 1)
    random_scores = jax.random.uniform(jax.random.key(seed), (extra_count, dimension), dtype=dtype)
    indices = jnp.argsort(random_scores, axis=1)[:, :support_size]
    extras = jnp.zeros((extra_count, dimension), dtype=dtype)
    extras = extras.at[jnp.arange(extra_count)[:, None], indices].set(
        jnp.asarray(1.0 / support_size, dtype)
    )
    positive = jnp.concatenate([jnp.eye(dimension, dtype=dtype), extras], axis=0)
    matrix = jnp.concatenate([positive, -positive], axis=0)
    offsets = jnp.zeros((num_pieces,), dtype=dtype)
    args = {"A": matrix, "b": offsets, "mu": jnp.asarray(mu, dtype)}
    sample_max = oracles.max_affine(matrix, offsets, mode=mode)

    def objective(x, args):
        return jnp.max(args["A"] @ x + args["b"]) + args["mu"] * jnp.asarray(0.5, x.dtype) * jnp.sum(x * x)

    def oracle(key, x, args):
        return sample_max(key, x, args) + args["mu"] * x

    optimum = jnp.zeros((dimension,), dtype=dtype)
    return Problem(
        "many_active_max", objective, oracle, projections.box(-2, 2),
        jnp.ones((dimension,), dtype=dtype), args, optimum, objective(optimum, args),
        f"{half} exactly tied affine branches at the initial point; their convex hull "
        "contains infinitely many valid subgradients. Equivalent to linf plus a quadratic.",
    )


def spectral_density(dimension=8, *, mode="rank_one", dtype=jnp.float32):
    """Minimize lambda_max(X) over PSD trace-one matrices; optimum I/d.

    The initial matrix has a repeated top eigenvalue, exposing a continuum of
    rank-one projectors and their PSD mixtures as valid subgradients.
    """
    if dimension < 2:
        raise ValueError("dimension must be >= 2")
    rank = max(2, dimension // 2)
    diagonal = jnp.concatenate([
        jnp.full((rank,), 1.0 / rank, dtype=dtype),
        jnp.zeros((dimension - rank,), dtype=dtype),
    ])
    initial = jnp.diag(diagonal)
    optimum = jnp.eye(dimension, dtype=dtype) / jnp.asarray(dimension, dtype)

    def objective(x, args):
        del args
        return oracles.largest_eigenvalue_value(x)

    return Problem(
        "spectral_density", objective, oracles.largest_eigenvalue(mode=mode),
        projections.density_matrix(), initial, None, optimum,
        jnp.asarray(1.0 / dimension, dtype),
        f"A top eigenspace of multiplicity {rank}: infinitely many PSD trace-one "
        "subgradients. Top-eigenvalue collisions are genuinely nonsmooth.",
    )


def benchmark_problems(*, dtype=jnp.float32):
    """A compact benchmark suite with known optimal values."""
    return (
        quadratic_box(dtype=dtype),
        l1_quadratic(dtype=dtype),
        l2_quadratic(dtype=dtype),
        many_active_max(dtype=dtype),
        spectral_density(dtype=dtype),
    )
