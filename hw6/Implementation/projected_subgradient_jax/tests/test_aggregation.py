"""Convex-hull validity, stability, and autodiff of aggregation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg import aggregation as ag

jax.config.update("jax_enable_x64", True)


AGGREGATORS = [ag.mean(), ag.first(), ag.random_convex(), ag.minimum_norm(48)]


def test_combine_honors_nonuniform_weights_and_preserves_them():
    samples = jnp.asarray(
        [
            [[2.0, -1.0], [0.0, 4.0]],
            [[-3.0, 5.0], [2.0, 1.0]],
            [[1.0, 2.0], [-4.0, 3.0]],
        ]
    )
    weights = jnp.asarray([0.2, 0.3, 0.5])
    result = jax.jit(ag._combine)(samples, weights)

    assert result.direction.shape == samples.shape[1:]
    np.testing.assert_array_equal(result.weights, weights)
    np.testing.assert_allclose(
        result.direction,
        [[0.0, 2.3], [-1.4, 2.6]],
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("aggregate", AGGREGATORS, ids=["mean", "first", "random_convex", "minimum_norm"])
def test_convex_weights_and_subgradient_inequality(aggregate, dtype):
    # Every row is a subgradient of max_i a_i^T x at x=0.
    samples = jnp.asarray([[1, 0], [0, 2], [-1, 1], [-2, -1]], dtype=dtype)
    result = jax.jit(aggregate)(jax.random.key(1), samples)
    weights = np.asarray(result.weights)
    assert np.min(weights) >= -1e-7
    np.testing.assert_allclose(np.sum(weights), 1, atol=2e-6)
    assert result.direction.shape == samples.shape[1:]
    assert result.direction.dtype == dtype
    probes = jax.random.normal(jax.random.key(2), (128, 2), dtype=dtype)
    objective = jnp.max(probes @ samples.T, axis=1)
    lower_plane = probes @ result.direction
    assert float(jnp.min(objective - lower_plane)) >= -2e-6


@pytest.mark.parametrize("scale", [1e-23, 1e23])
def test_minimum_norm_is_stable_under_extreme_common_float32_scaling(scale):
    base = jnp.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=jnp.float32)
    aggregate = jax.jit(ag.minimum_norm(64))
    baseline = aggregate(jax.random.key(0), base)
    result = aggregate(jax.random.key(0), base * scale)
    assert np.all(np.isfinite(result.weights))
    assert np.all(np.isfinite(result.direction))
    np.testing.assert_allclose(result.weights, baseline.weights, atol=2e-6)
    np.testing.assert_allclose(
        result.direction,
        baseline.direction * scale,
        rtol=3e-6,
        atol=0,
    )


def test_minimum_norm_can_cancel_opposing_subgradients():
    samples = jnp.array([[-1.0, 0.0], [1.0, 0.0]])
    result = ag.minimum_norm()(jax.random.key(0), samples)
    np.testing.assert_array_equal(result.direction, [0.0, 0.0])


def test_minimum_norm_reduces_norm_and_preserves_matrix_shapes():
    samples = jax.random.normal(jax.random.key(8), (16, 3, 4)) + 0.3
    initial = ag.mean()(jax.random.key(0), samples)
    result = jax.jit(ag.minimum_norm(64))(jax.random.key(0), samples)
    assert result.direction.shape == (3, 4)
    assert float(jnp.sum(result.direction**2)) <= float(jnp.sum(initial.direction**2)) + 1e-10


def test_minimum_norm_strictly_improves_a_nontrivial_uniform_average():
    samples = jnp.asarray([[4.0, 0.0], [0.0, 1.0]])
    initial = ag.mean()(jax.random.key(0), samples)
    result = jax.jit(ag.minimum_norm(64))(jax.random.key(0), samples)

    initial_squared_norm = float(jnp.sum(initial.direction**2))
    result_squared_norm = float(jnp.sum(result.direction**2))
    assert result_squared_norm < 0.5 * initial_squared_norm


@pytest.mark.parametrize("aggregate", AGGREGATORS, ids=["mean", "first", "random_convex", "minimum_norm"])
def test_zero_samples_have_finite_jacobians_and_vmap(aggregate):
    samples = jnp.zeros((8, 3))
    key = jax.random.key(13)
    fn = lambda values: aggregate(key, values).direction
    jacobian = jax.jit(jax.jacrev(fn))(samples)
    assert np.all(np.isfinite(jacobian))
    keys = jax.random.split(key, 4)
    results = jax.jit(jax.vmap(aggregate, in_axes=(0, None)))(keys, samples)
    assert results.direction.shape == (4, 3)
    np.testing.assert_array_equal(results.direction, 0)


def test_minimum_norm_derivative_matches_finite_difference_away_from_kinks():
    aggregate = ag.minimum_norm(32)
    samples = jnp.array([[1.2, 0.1], [0.2, 1.7]])
    perturbation = jnp.array([[0.3, -0.1], [0.1, 0.2]])
    fn = lambda scale: jnp.sum(aggregate(
        jax.random.key(0), samples + scale * perturbation
    ).direction**2)
    automatic = jax.jit(jax.grad(fn))(0.0)
    epsilon = 1e-5
    numerical = (fn(epsilon) - fn(-epsilon)) / (2 * epsilon)
    np.testing.assert_allclose(automatic, numerical, rtol=2e-6, atol=1e-8)


def test_single_sample_and_zero_inner_steps():
    samples = jnp.array([[2.0, 3.0]])
    for aggregate in AGGREGATORS:
        np.testing.assert_allclose(aggregate(jax.random.key(0), samples).direction, samples[0])
    many = jnp.array([[1.0, 3.0], [2.0, 1.0]])
    np.testing.assert_allclose(
        ag.minimum_norm(0)(jax.random.key(0), many).direction, jnp.mean(many, axis=0)
    )
