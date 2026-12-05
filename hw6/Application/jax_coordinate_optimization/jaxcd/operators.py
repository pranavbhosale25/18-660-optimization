"""JAX projections and proximal maps for selected blocks.

All callables have signature ``op(candidate, update, context)``.  Scalar or
matching-PyTree specifications may also be callables of ``context``.  This
keeps penalties, bounds, and learning rates differentiable dynamic inputs.

Exact projections and sparse proximal maps are piecewise differentiable.
At active-set boundaries JAX returns its primitive derivative convention;
there is no claim of a unique classical derivative at a nonsmooth point.
"""

from __future__ import annotations

from numbers import Real

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


def _resolve(value, context):
    return value(context) if callable(value) else value


def _align(value, tree, name):
    """Broadcast one scalar/array, or align a full parameter-shaped PyTree."""
    value_def = jax.tree_util.tree_structure(value)
    tree_def = jax.tree_util.tree_structure(tree)
    if value_def == tree_def:
        return jax.tree_util.tree_map(lambda v, x: jnp.asarray(v, x.dtype), value, tree)
    if value_def.num_nodes == 1:
        return jax.tree_util.tree_map(lambda x: jnp.asarray(value, x.dtype), tree)
    if tree_def.num_nodes == 1:
        # A Python sequence may be an array-valued bound for an array block.
        return jnp.asarray(value, dtype=tree.dtype)
    raise ValueError(f"{name} must be a scalar/array or match the selected block PyTree.")


def _require_metric(update):
    if update.metric is None:
        raise ValueError(
            "This proximal operator needs a diagonal metric. The selected optimizer "
            "does not provide one; use SGD/Adam, no proximal penalty, or a custom "
            "operator that handles the optimizer's actual metric."
        )
    return update.metric


def _check_nonnegative_scalar(value, name):
    if isinstance(value, Real) and value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _soft_threshold(x, threshold):
    # Unlike sign(x) * max(abs(x) - t, 0), this retains the identity
    # derivative at x=0 when t=0 (JAX splits a maximum tie equally).
    zero = jnp.asarray(0, x.dtype)
    return jnp.maximum(x - threshold, zero) - jnp.maximum(-x - threshold, zero)


def identity(candidate, update, context):
    """No postprocessing."""
    del update, context
    return candidate


def l1_prox(weight):
    """Weighted L1 prox in the optimizer's positive diagonal metric.

    For coordinate step ``d_i`` this thresholds by ``weight_i * d_i``.
    Dynamic weights and metrics are required to be nonnegative.
    """
    _check_nonnegative_scalar(weight, "L1 weight")

    def operator(candidate, update, context):
        metric = _align(_require_metric(update), candidate, "metric")
        weights = _align(_resolve(weight, context), candidate, "weight")
        return jax.tree_util.tree_map(
            lambda x, w, d: _soft_threshold(x, w * d), candidate, weights, metric
        )
    return operator


def box(lower, upper):
    """Euclidean projection onto an elementwise box.

    Bounds may be context-dependent.  The caller must ensure lower <= upper.
    For a positive diagonal metric this is also the metric box projection.
    """
    if isinstance(lower, Real) and isinstance(upper, Real) and lower > upper:
        raise ValueError("Box lower bound must not exceed upper bound.")

    def operator(candidate, update, context):
        del update
        lo = _align(_resolve(lower, context), candidate, "lower bound")
        hi = _align(_resolve(upper, context), candidate, "upper bound")
        return jax.tree_util.tree_map(jnp.clip, candidate, lo, hi)
    return operator


def nonnegative(candidate, update, context):
    """Euclidean projection onto the nonnegative orthant."""
    del update, context
    return jax.tree_util.tree_map(lambda x: jnp.maximum(x, jnp.asarray(0, x.dtype)), candidate)


def l1_box_prox(weight, lower, upper):
    """Exact joint prox of weighted L1 plus a box indicator, diagonally scaled.

    This particular combination separates by scalar coordinate, so clipping
    soft-thresholded values is exact.  It does NOT generalize to an arbitrary
    coupled constraint such as an affine conservation equality.
    """
    shrink = l1_prox(weight)
    project = box(lower, upper)

    def operator(candidate, update, context):
        return project(shrink(candidate, update, context), update, context)
    return operator


def group_l2_prox(weight):
    """Shrink the entire selected array/PyTree block with an isotropic metric.

    A whole matrix is one Frobenius-norm group.  A whole PyTree is one group
    after summing squares over its leaves.  ``weight`` and ``update.metric``
    must be scalar.  Non-scalar Adam metrics are deliberately rejected: the
    familiar radial shrinkage formula is not the anisotropic group prox.
    """
    _check_nonnegative_scalar(weight, "Group L2 weight")

    def operator(candidate, update, context):
        metric = _require_metric(update)
        leaves = jax.tree_util.tree_leaves(candidate)
        dtype = jnp.result_type(*leaves)
        if jax.tree_util.tree_structure(metric).num_nodes != 1 or jnp.shape(metric) != ():
            raise ValueError("group_l2_prox requires a scalar isotropic metric; use SGD.")
        w = jnp.asarray(_resolve(weight, context), dtype)
        if w.shape != ():
            raise ValueError("group_l2_prox requires a scalar group weight.")
        threshold = w * jnp.asarray(metric, dtype)
        squared = sum((jnp.sum(jnp.square(x)) for x in leaves), jnp.asarray(0, dtype))
        # Avoid evaluating the singular sqrt derivative at the zero block.
        safe_norm = jnp.sqrt(jnp.where(squared > 0, squared, jnp.asarray(1, dtype)))
        active = (squared > jnp.square(threshold)) | (threshold == 0)
        factor = jnp.where(active, 1 - threshold / safe_norm, jnp.asarray(0, dtype))
        return jax.tree_util.tree_map(lambda x: x * factor.astype(x.dtype), candidate)
    return operator


def simplex(mass=1.0):
    """Euclidean projection of the whole block onto {x >= 0, sum(x) = mass}.

    All entries in an array, or all leaves of a PyTree, form ONE simplex.
    For row-wise simplexes, select rows as blocks or vmap a projection over
    rows.  This is a Euclidean projection, not an anisotropic Adam-metric prox.
    The dynamic scalar mass must be nonnegative.  Sorting and active-set
    selection are piecewise differentiable away from ties and boundaries.
    """
    _check_nonnegative_scalar(mass, "Simplex mass")

    def operator(candidate, update, context):
        del update
        vector, unravel = ravel_pytree(candidate)
        if vector.size == 0:
            raise ValueError("Cannot project an empty block onto a simplex.")
        total = jnp.asarray(_resolve(mass, context), vector.dtype)
        if total.shape != ():
            raise ValueError("Simplex mass must be scalar.")
        ordered = jnp.sort(vector)[::-1]
        indices = jnp.arange(1, vector.size + 1, dtype=vector.dtype)
        excess = jnp.cumsum(ordered) - total
        valid = ordered - excess / indices > 0
        rho = jnp.maximum(jnp.sum(valid, dtype=jnp.int32) - 1, 0)
        threshold = excess[rho] / (rho.astype(vector.dtype) + 1)
        projected = jnp.maximum(vector - threshold, jnp.asarray(0, vector.dtype))
        projected = jnp.where(total == 0, jnp.zeros_like(projected), projected)
        return unravel(projected)
    return operator


def compose(*operators):
    """Apply explicit postprocessors in order, without an intersection-prox claim."""
    def operator(candidate, update, context):
        for op in operators:
            candidate = op(candidate, update, context)
        return candidate
    return operator


__all__ = [
    "identity", "l1_prox", "box", "nonnegative", "l1_box_prox",
    "group_l2_prox", "simplex", "compose",
]
