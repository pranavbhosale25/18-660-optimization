"""Differentiable, array-shaped Euclidean projections in native JAX.

Factories return ``projection(x, params=None)``. A params dictionary optionally
overrides construction-time parameters, making those parameters differentiable.
Radii/masses must remain nonnegative and box bounds must be ordered. The affine
projection assumes a full-row-rank constraint matrix.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ._numerics import euclidean_norm, unit_direction


def _parameter(params, name, default, dtype):
    return jnp.asarray(default if params is None else params.get(name, default), dtype=dtype)


def _validate_nonnegative(value, name):
    if isinstance(value, (int, float)) and value < 0:
        raise ValueError(f"{name} must be nonnegative")


def identity(x, params=None):
    del params
    return x


def nonnegative(x, params=None):
    del params
    return jnp.maximum(x, jnp.zeros_like(x))


def box(lower, upper):
    """Project coordinatewise onto [lower, upper], with broadcastable bounds."""
    if isinstance(lower, (int, float)) and isinstance(upper, (int, float)) and lower > upper:
        raise ValueError("lower must not exceed upper")

    def projection(x, params=None):
        low = _parameter(params, "lower", lower, x.dtype)
        high = _parameter(params, "upper", upper, x.dtype)
        return jnp.clip(x, low, high)

    return projection


def l2_ball(radius, center=0.0):
    """Construct projection onto one closed Euclidean ball over all entries.

    ``radius`` is a finite, nonnegative real scalar or scalar JAX value.
    ``center`` is a real scalar or an array that broadcasts to each projected
    point's exact shape without adding axes. The factory returns a callable
    with signature ``projection(x, params=None)``.
    """
    _validate_nonnegative(radius, "radius")

    def projection(x, params=None):
        """Project ``x`` onto the configured ball.

        Parameters
        ----------
        x
            A real floating-point ``jax.Array`` to project. It may be scalar
            or have any number of dimensions. The package normally uses
            ``float32`` or ``float64``.
        params
            ``None`` or a mapping, normally a ``dict`` (which is also a JAX
            PyTree). Optional entries named ``radius`` and ``center`` override
            the factory defaults. The radius is a finite, nonnegative real
            scalar. The center is a real scalar or an array that broadcasts to
            exactly ``x.shape`` without adding axes. The supplied helper
            converts both parameters to ``x.dtype``.

        Returns
        -------
        jax.Array
            The Euclidean closest feasible point, with exactly ``x.shape`` and
            ``x.dtype``.

        Notes
        -----
        A feasible point must remain unchanged apart from ordinary floating
        point effects; an infeasible point must become feasible. Handle a
        translated center, zero radius, ``x`` equal to the center, scalar
        inputs, and higher-rank inputs. Avoid invalid normalization and NaNs.
        Compute the distance norm in a scale-safe way: a direct sum of squared
        entries can overflow for otherwise representable ``float32`` inputs.
        The supplied ``euclidean_norm`` utility is intended for this purpose.
        The implementation must work with ``jax.jit`` and automatic
        differentiation and must not branch in Python on a traced value.
        """
        r = _parameter(params, "radius", radius, x.dtype)
        c = _parameter(params, "center", center, x.dtype)
        # STUDENT TODO: project x using the resolved radius and center above.
        displacement = x - c
        distance = euclidean_norm(displacement)
        # The supplied stable direction also handles the center without 0/0.
        boundary = c + r * unit_direction(displacement)
        return jnp.where(distance <= r, x, boundary)

    return projection


def project_simplex(x, mass=1.0):
    """Euclidean projection onto {z >= 0, sum(z) = mass}; preserves x.shape.

    Uses the sorting/threshold algorithm. This is piecewise affine and supports
    JVP/VJP away from changes of the active face. A mass of zero returns zero.
    """
    flat = x.reshape(-1)
    if flat.size == 0:
        raise ValueError("simplex projection needs at least one coordinate")
    total = jnp.asarray(mass, dtype=x.dtype)
    sorted_values = jnp.sort(flat)[::-1]
    ranks = jnp.arange(1, flat.size + 1, dtype=x.dtype)
    cumulative = jnp.cumsum(sorted_values) - total
    active = sorted_values - cumulative / ranks > 0
    count = jnp.sum(active)
    safe_count = jnp.maximum(count, 1)
    threshold = cumulative[safe_count - 1] / safe_count.astype(x.dtype)
    projected = jnp.maximum(flat - threshold, jnp.zeros_like(flat))
    return jnp.where(total > 0, projected, jnp.zeros_like(projected)).reshape(x.shape)


def simplex(mass=1.0):
    _validate_nonnegative(mass, "mass")

    def projection(x, params=None):
        return project_simplex(x, _parameter(params, "mass", mass, x.dtype))

    return projection


def l1_ball(radius):
    """Project onto {x : sum(abs(x)) <= radius}."""
    _validate_nonnegative(radius, "radius")

    def projection(x, params=None):
        r = _parameter(params, "radius", radius, x.dtype)
        magnitude = jnp.abs(x)
        candidate = jnp.sign(x) * project_simplex(magnitude, r)
        projected = jnp.where(jnp.sum(magnitude) <= r, x, candidate)
        return jnp.where(r > 0, projected, jnp.zeros_like(projected))

    return projection


def affine(A, b):
    """Project onto A @ x.ravel() = b; A must have full row rank.

    Uses a linear solve, not an explicit inverse. Singular/redundant constraints
    should be reduced to an independent row basis before constructing this
    projection. params keys A and b support differentiation through constraints.
    """

    def projection(x, params=None):
        matrix = _parameter(params, "A", A, x.dtype)
        target = _parameter(params, "b", b, x.dtype)
        if matrix.shape[0] == 0:
            return x
        flat = x.reshape(-1)
        multiplier = jnp.linalg.solve(matrix @ matrix.T, matrix @ flat - target)
        return (flat - matrix.T @ multiplier).reshape(x.shape)

    return projection


@jax.custom_jvp
def project_density_matrix(x, mass=1.0):
    """Project a real matrix onto symmetric PSD matrices of given trace.

    The spectral divided-difference JVP is stable at repeated eigenvalues when
    the projection is differentiable, including positive-definite interiors.
    At active-face transitions it supplies a finite branch convention. Higher
    derivatives are also stable in the positive-definite interior. Higher
    derivatives at repeated eigenvalues on partially active faces can still
    inherit eigendecomposition limitations; first derivatives are supported.
    """
    symmetric = (x + x.T) * jnp.asarray(0.5, x.dtype)
    eigenvalues, eigenvectors = jnp.linalg.eigh(symmetric)
    projected = project_simplex(eigenvalues, mass)
    return (eigenvectors * projected) @ eigenvectors.T


@project_density_matrix.defjvp
def _project_density_matrix_jvp(primals, tangents):
    x, mass = primals
    dx, dmass = tangents
    half = jnp.asarray(0.5, x.dtype)
    symmetric = (x + x.T) * half
    dimension = x.shape[0]
    identity = jnp.eye(dimension, dtype=x.dtype)
    interior_threshold = (jnp.trace(symmetric) - mass) / dimension
    all_active = jnp.linalg.eigvalsh(symmetric)[0] > interior_threshold
    # On a positive-definite active face the projection is affine, so use its
    # basis-free derivative. Give the inactive spectral branch a simple dummy
    # spectrum to keep reverse mode safe even when vmap evaluates both branches.
    use_dummy = all_active | (mass <= 0)
    dummy = jnp.diag(jnp.arange(1, dimension + 1, dtype=x.dtype))
    framed = jnp.where(use_dummy, dummy, symmetric)
    eigenvalues, eigenvectors = jnp.linalg.eigh(framed)
    projected = project_simplex(eigenvalues, mass)
    active = projected > 0
    count = jnp.maximum(jnp.sum(active), 1).astype(x.dtype)
    rotated = eigenvectors.T @ ((dx + dx.T) * half) @ eigenvectors
    diagonal = jnp.diag(rotated)
    mean_active = jnp.sum(jnp.where(active, diagonal, 0)) / count
    diagonal_tangent = jnp.where(active, diagonal - mean_active + dmass / count, 0)
    gap = eigenvalues[:, None] - eigenvalues[None, :]
    numerator = projected[:, None] - projected[None, :]
    unequal = gap != 0
    divided_difference = jnp.where(
        unequal,
        numerator / jnp.where(unequal, gap, jnp.ones_like(gap)),
        (active[:, None] & active[None, :]).astype(x.dtype),
    )
    tangent_in_basis = divided_difference * rotated
    # An additive diagonal correction has a simple transpose rule (unlike a
    # generic scatter-set inside a custom JVP on some JAX versions).
    tangent_in_basis = tangent_in_basis + jnp.diag(
        diagonal_tangent - jnp.diag(tangent_in_basis)
    )
    output_tangent = eigenvectors @ tangent_in_basis @ eigenvectors.T
    symmetric_tangent = (dx + dx.T) * half
    interior_tangent = symmetric_tangent + (dmass - jnp.trace(symmetric_tangent)) * identity / dimension
    output_tangent = jnp.where(all_active, interior_tangent, output_tangent)
    return project_density_matrix(x, mass), output_tangent


def density_matrix(mass=1.0):
    """Project onto symmetric PSD matrices with trace ``mass``."""
    _validate_nonnegative(mass, "mass")

    def projection(x, params=None):
        if x.ndim != 2 or x.shape[0] != x.shape[1]:
            raise ValueError("density_matrix projection expects a square matrix")
        return project_density_matrix(x, _parameter(params, "mass", mass, x.dtype))

    return projection
