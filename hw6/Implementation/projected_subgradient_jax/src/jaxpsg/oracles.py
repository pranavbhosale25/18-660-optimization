"""Exact, same-point subgradient samplers implemented with JAX primitives.

Every function returns one valid subgradient. The solver vmaps the function over
independent keys. Sampling never perturbs the evaluation point, and exact
equality (not ``isclose``) determines nonsmooth active sets. There is no claim
of a uniform distribution over arbitrary subdifferentials.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ._numerics import euclidean_norm as _norm, unit_direction as _unit_direction


def l2_value(x):
    """Euclidean/Frobenius norm; choose the zero subgradient at the origin."""
    return _norm(x)


def _unit_l2_ball(key, shape, dtype):
    direction_key, radius_key = jax.random.split(key)
    direction = jax.random.normal(direction_key, shape, dtype=dtype)
    norm = _norm(direction)
    unit = direction / jnp.where(norm > 0, norm, jnp.ones_like(norm))
    dimension = direction.size
    radius = jax.random.uniform(radius_key, (), dtype=dtype) ** (
        jnp.asarray(1.0 / dimension, dtype=dtype)
    )
    return radius * unit


def _unit_l1_ball(key, shape, dtype):
    sign_key, magnitude_key = jax.random.split(key)
    size = 1
    for extent in shape:
        size *= extent
    # Dirichlet(1,...,1), including a slack coordinate, gives a uniform
    # simplex point; independent signs produce a uniform point in the l1 ball.
    exponentials = jax.random.exponential(magnitude_key, (size + 1,), dtype=dtype)
    denominator = jnp.sum(exponentials)
    weights = exponentials[:-1] / jnp.where(
        denominator > 0, denominator, jnp.ones_like(denominator)
    )
    signs = jnp.where(jax.random.bernoulli(sign_key, shape=(size,)), 1, -1)
    return (weights * signs.astype(dtype)).reshape(shape)


def l1(key, x, args=None):
    """Sample one valid subgradient of the L1 norm at ``x``.

    Parameters
    ----------
    key
        A typed JAX pseudorandom key, such as the scalar key produced by
        ``jax.random.key`` or ``jax.random.split``. Treat it as an opaque JAX
        value: do not convert it to a Python integer or a NumPy array. Reusing
        the same key with the same inputs must reproduce the same result.
    x
        A real-valued ``jax.Array`` containing the point where the
        subgradient is requested. It may be scalar or have any number of
        dimensions. The solver normally supplies ``float32`` or ``float64``
        data.
    args
        Extra problem data accepted for compatibility with the common oracle
        interface. This oracle does not require problem-specific data, so the
        argument may be ``None`` or any other unused PyTree.

    Returns
    -------
    jax.Array
        One valid sampled subgradient at exactly ``x``. The result must have
        exactly ``x.shape`` and ``x.dtype``. Where the norm is differentiable,
        its subgradient is uniquely determined. At nondifferentiable
        coordinates, use ``key`` to make a nondegenerate random choice. No
        particular valid distribution or amount of spread is required.

    Notes
    -----
    The implementation must work with ``jax.jit`` and ``jax.vmap``. Do not
    use Python control flow that depends on values stored in ``x``. Scalar,
    multidimensional, all-zero, all-nonzero, and mixed inputs must work.
    Each ambiguous coordinate must receive its own independent, key-dependent
    draw rather than reusing one scalar draw across several coordinates.
    """
    # STUDENT TODO: implement the L1 subgradient sampler described above.
    # At zero any value in [-1, 1] is valid; elsewhere the sign is fixed.
    draws = jax.random.uniform(
        key, x.shape, dtype=x.dtype, minval=-1.0, maxval=1.0
    )
    return jnp.where(x == 0, draws, jnp.sign(x))


def l2(key, x, args=None):
    """Sample from ``partial ||x||_2`` (Frobenius norm for matrix inputs).

    At zero sample uniformly from the Euclidean unit ball. Else the
    subdifferential is a singleton, so all sample keys return the same vector.
    """
    del args
    positive = jnp.any(x != 0)
    normalized = _unit_direction(x)
    return jnp.where(positive, normalized, _unit_l2_ball(key, x.shape, x.dtype))


def linf(key, x, args=None):
    """Sample from ``partial max_i |x_i|``.

    For nonzero x, sample Dirichlet weights over exactly tied maximum-magnitude
    entries. At zero the subdifferential is the l1 unit ball, sampled directly.
    """
    del args
    face_key, origin_key = jax.random.split(key)
    magnitude = jnp.max(jnp.abs(x))
    active = jnp.abs(x) == magnitude
    raw = jax.random.exponential(face_key, x.shape, dtype=x.dtype)
    raw = jnp.where(active, raw, jnp.zeros_like(raw))
    total = jnp.sum(raw)
    count = jnp.sum(active).astype(x.dtype)
    fallback = active.astype(x.dtype) / jnp.maximum(count, 1)
    weights = jnp.where(total > 0, raw / jnp.where(total > 0, total, 1), fallback)
    face_gradient = weights * jnp.sign(x)
    return jnp.where(
        magnitude > 0, face_gradient, _unit_l1_ball(origin_key, x.shape, x.dtype)
    )


def max_affine(A, b=None, *, mode="convex"):
    """Construct a subgradient sampler for a maximum of affine pieces.

    ``A`` has shape ``(num_pieces, decision_size)`` and ``b``, when supplied,
    has shape ``(num_pieces,)``. If ``b`` is ``None``, every affine piece has
    zero offset; the zero vector must be sized from the active matrix, including
    an ``A`` value supplied through ``args``. In ``"vertex"`` mode, the returned
    value is associated with one active affine piece; when several pieces are
    active, use ``key`` so every tied piece is reachable across repeated
    sampling. In ``"convex"`` mode, the result is a randomized convex
    combination of active pieces. The construction of those samples is part of
    the exercise. Per-call values supplied through ``args`` may override ``A``
    and ``b``.
    """
    if mode not in ("vertex", "convex"):
        raise ValueError("mode must be 'vertex' or 'convex'")

    def oracle(key, x, args=None):
        """Sample one valid subgradient at ``x``.

        Parameters
        ----------
        key
            A typed JAX pseudorandom key, such as the scalar key produced by
            ``jax.random.key`` or ``jax.random.split``. The same key and
            numerical inputs must reproduce the same sample. Keep it as a JAX
            value so the oracle remains compatible with ``jax.jit`` and
            ``jax.vmap``.
        x
            A real floating-point ``jax.Array`` containing the evaluation
            point. It may have any shape. Its total number of entries must
            equal the number of columns in the active ``A`` value. The solver
            normally supplies ``float32`` or ``float64`` data.
        args
            ``None`` or a mapping, normally a ``dict`` (which is also a JAX
            PyTree). Optional entries named ``A`` and ``b`` override the values
            captured by the factory. The active matrix is a real array with
            shape ``(num_pieces, x.size)``; the offsets are a real array with
            shape ``(num_pieces,)``; and ``num_pieces`` must be positive.
            Resolve compatible numeric inputs as JAX arrays in ``x.dtype``
            before using them. If no captured or per-call ``b`` exists, use
            zero offsets with length equal to the active matrix's row count.

        Returns
        -------
        jax.Array
            A valid sampled subgradient at exactly ``x`` under the mode chosen
            when ``max_affine`` was constructed. The result must have exactly
            ``x.shape`` and ``x.dtype``.

        Notes
        -----
        Only pieces that attain the maximum at ``x`` may influence the
        result; a merely close piece is not active. A single active piece
        gives a deterministic result. With a tie, the requested mode must use
        ``key`` to sample among valid results rather than always returning the
        same choice. Both supported modes must work under JAX transformations.
        Do not build a data-dependent Python list or move an active set to
        host-side NumPy.
        """
        # STUDENT TODO: implement the returned max-affine oracle.
        data = {} if args is None else args
        matrix = jnp.asarray(data.get("A", A), dtype=x.dtype)
        offsets = data.get("b", b)
        offsets = (jnp.zeros(matrix.shape[0], dtype=x.dtype) if offsets is None
                   else jnp.asarray(offsets, dtype=x.dtype))
        values = matrix @ x.reshape(-1) + offsets
        active = values == jnp.max(values)
        if mode == "vertex":
            # Equal logits give each exactly active piece equal probability.
            logits = jnp.where(active, jnp.asarray(0, x.dtype), -jnp.inf)
            index = jax.random.categorical(key, logits)
            return matrix[index].reshape(x.shape)

        # Normalized exponential draws give random convex weights on the face.
        raw = jax.random.exponential(key, values.shape, dtype=x.dtype)
        raw = jnp.where(active, raw, jnp.zeros_like(raw))
        total = jnp.sum(raw)
        fallback = active.astype(x.dtype) / jnp.sum(active).astype(x.dtype)
        weights = jnp.where(total > 0, raw / jnp.where(total > 0, total, 1), fallback)
        return (weights @ matrix).reshape(x.shape)

    return oracle


@jax.custom_jvp
def top_eigenspace_projector(x):
    """Orthogonal projector onto the exact top eigenspace of sym(x).

    The custom derivative uses a reduced resolvent. This avoids NaNs from
    repeated *lower* eigenvalues, where the top projector remains smooth,
    including in higher derivatives of this primitive.
    At a repeated top eigenvalue there is no derivative for perturbations that
    split that eigenvalue; the supplied derivative transports the whole tied
    subspace, a finite convention on that nonsmooth boundary.
    """
    symmetric = (x + x.T) * jnp.asarray(0.5, dtype=x.dtype)
    eigenvalues, eigenvectors = jnp.linalg.eigh(symmetric)
    active = (eigenvalues == eigenvalues[-1]).astype(x.dtype)
    return (eigenvectors * active) @ eigenvectors.T


@top_eigenspace_projector.defjvp
def _top_eigenspace_projector_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    half = jnp.asarray(0.5, dtype=x.dtype)
    symmetric = (x + x.T) * half
    output = top_eigenspace_projector(x)
    eigenvalue = largest_eigenvalue_value(x)
    identity = jnp.eye(x.shape[0], dtype=x.dtype)
    # On the top eigenspace this matrix has eigenvalue 1; on its complement
    # its eigenvalues are the positive spectral gaps. No individual lower
    # eigenvectors occur in the derivative rule, so repeated lower eigenvalues
    # remain safe under repeated autodiff as well as a single JVP/VJP.
    resolvent = jnp.linalg.solve(
        eigenvalue * identity - symmetric + output, identity - output
    )
    resolvent = (resolvent + resolvent.T) * half
    symmetric_tangent = (dx + dx.T) * half
    tangent = resolvent @ symmetric_tangent @ output + output @ symmetric_tangent @ resolvent
    return output, tangent


@jax.custom_jvp
def largest_eigenvalue_value(x):
    """Largest eigenvalue of sym(x), with a valid tied-eigenspace convention."""
    return jnp.linalg.eigvalsh((x + x.T) * jnp.asarray(0.5, x.dtype))[-1]


@largest_eigenvalue_value.defjvp
def _largest_eigenvalue_value_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    projector = top_eigenspace_projector(x)
    multiplicity = jnp.trace(projector)
    gradient = projector / multiplicity
    return largest_eigenvalue_value(x), jnp.sum(gradient * dx)


def largest_eigenvalue(*, mode="rank_one"):
    """Sampler for the largest eigenvalue of a real symmetric matrix.

    For multiplicity r, the subdifferential consists of PSD trace-one matrices
    supported in the top eigenspace. ``rank_one`` samples its rank-one extreme
    points; ``density`` samples normalized projected Gaussian Wishart matrices.
    The ambient-Gaussian construction is invariant to rotations of a tied
    eigenbasis. Derivatives at top eigenvalue collisions are conventions, not
    unique mathematical derivatives; see ``top_eigenspace_projector``.
    """
    if mode not in ("rank_one", "density"):
        raise ValueError("mode must be 'rank_one' or 'density'")

    def oracle(key, x, args=None):
        del args
        if x.ndim != 2 or x.shape[0] != x.shape[1]:
            raise ValueError("largest_eigenvalue expects a square matrix")
        projector = top_eigenspace_projector(x)
        if mode == "rank_one":
            gaussian = jax.random.normal(key, (x.shape[0],), dtype=x.dtype)
            projected = projector @ gaussian
            square_norm = jnp.sum(jnp.square(projected))
            safe = jnp.where(square_norm > 0, square_norm, jnp.ones_like(square_norm))
            candidate = jnp.outer(projected, projected) / safe
        else:
            gaussian = jax.random.normal(key, x.shape, dtype=x.dtype)
            projected = projector @ gaussian
            square_norm = jnp.sum(jnp.square(projected))
            safe = jnp.where(square_norm > 0, square_norm, jnp.ones_like(square_norm))
            candidate = (projected @ projected.T) / safe
        fallback = projector / jnp.trace(projector)
        return jnp.where(square_norm > 0, candidate, fallback)

    return oracle


def autodiff(objective):
    """Wrap ``jax.grad(objective)`` as a deterministic oracle.

    Appropriate for differentiable convex objectives and nonsmooth programs
    whose primitive derivative conventions are known to produce subgradients.
    Arbitrary nonsmooth computational graphs are not automatically guaranteed
    to return valid convex subgradients.
    """
    gradient = jax.grad(objective, argnums=0)

    def oracle(key, x, args=None):
        del key
        return gradient(x, args)

    return oracle
