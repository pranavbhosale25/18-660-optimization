"""Feasibility, projection geometry, and derivatives at regular points."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg import projections

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_elementwise_projections_and_dtype(dtype):
    x = jnp.asarray([[-2, 0.5], [2.5, -0.3]], dtype=dtype)
    np.testing.assert_array_equal(projections.identity(x), x)
    np.testing.assert_allclose(projections.nonnegative(x), [[0, 0.5], [2.5, 0]], atol=1e-7)
    projected = jax.jit(projections.box(-1, 1))(x)
    np.testing.assert_allclose(projected, [[-1, 0.5], [1, -0.3]], atol=1e-7)
    assert projected.dtype == dtype


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_l2_ball_projection_center_and_zero_radius(dtype):
    x = jnp.asarray([3.0, 4.0], dtype=dtype)
    fn = projections.l2_ball(2.0)
    projected = jax.jit(fn)(x)
    assert projected.dtype == dtype
    assert float(jnp.linalg.norm(projected)) <= 2.0 + 2e-7
    np.testing.assert_allclose(fn(projected), projected, atol=2e-7)
    inside = jnp.asarray([0.25, -0.5], dtype=dtype)
    np.testing.assert_allclose(fn(inside), inside, atol=2e-7)
    center = jnp.asarray([0.1, -0.2], dtype=dtype)
    zero_radius = projections.l2_ball(0.0, center)
    np.testing.assert_allclose(zero_radius(x), center, atol=1e-7)
    np.testing.assert_allclose(fn(x, {"radius": jnp.asarray(5.0, dtype)}), x, atol=1e-7)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_l2_ball_translated_projection_has_nearest_point_geometry(dtype):
    center = jnp.asarray([1.5, -0.75], dtype=dtype)
    x = center + jnp.asarray([3.0, 4.0], dtype=dtype)
    project = projections.l2_ball(2.0, center)
    actual = jax.jit(project)(x)
    feasible_points = center + jnp.asarray(
        [[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
        dtype=dtype,
    )
    tolerance = 2e-6 if dtype == jnp.float32 else 2e-12

    assert float(jnp.linalg.norm(actual - center)) <= 2.0 + tolerance
    np.testing.assert_allclose(project(actual), actual, atol=tolerance)
    residuals = (feasible_points - actual) @ (x - actual)
    assert float(jnp.max(residuals)) <= tolerance


@pytest.mark.parametrize("magnitude", [1e-23, 1e23])
def test_l2_projection_avoids_squared_norm_underflow_and_overflow(magnitude):
    x = jnp.asarray([magnitude, 0], dtype=jnp.float32)
    radius = jnp.asarray(magnitude / 4, dtype=x.dtype)
    actual = jax.jit(projections.l2_ball(radius))(x)
    assert np.all(np.isfinite(actual))
    stable_norm = np.linalg.norm(np.asarray(actual, dtype=np.float64))
    assert stable_norm <= float(radius) * (1 + 3e-7)
    jacobian = jax.jacrev(projections.l2_ball(radius))(x)
    assert np.all(np.isfinite(jacobian))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("mass", [0.0, 1.0, 2.5])
def test_simplex_feasibility_idempotence_and_variational_inequality(dtype, mass):
    x = jnp.asarray([0.2, -2.0, 1.7, 0.5], dtype=dtype)
    project = projections.simplex(mass)
    actual = jax.jit(project)(x)
    tolerance = 2e-6 if dtype == jnp.float32 else 1e-12
    assert np.min(actual) >= 0
    np.testing.assert_allclose(jnp.sum(actual), mass, atol=tolerance)
    np.testing.assert_allclose(project(actual), actual, atol=tolerance)
    probes = jax.random.normal(jax.random.key(99), (32, 4), dtype=dtype)
    feasible = jax.vmap(project)(probes)
    # Projection optimality: <x-Px, y-Px> <= 0 for every feasible y.
    assert float(jnp.max((feasible - actual) @ (x - actual))) <= tolerance


def test_simplex_jacobian_on_a_fixed_active_face():
    x = jnp.asarray([1.3, 1.1, -1.0])
    actual = jax.jit(jax.jacrev(projections.simplex()))(x)
    expected = jnp.asarray([[0.5, -0.5, 0], [-0.5, 0.5, 0], [0, 0, 0]])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    mass_derivative = jax.jacrev(lambda mass: projections.project_simplex(x, mass))(jnp.asarray(1.0))
    np.testing.assert_allclose(mass_derivative, [0.5, 0.5, 0], atol=1e-12)


def test_l1_ball_known_projection_and_zero_jacobian():
    x = jnp.asarray([3.0, -2.0, 1.0])
    np.testing.assert_allclose(projections.l1_ball(3.0)(x), [2.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(projections.l1_ball(10.0)(x), x, atol=1e-12)
    zero = projections.l1_ball(0.0)
    np.testing.assert_array_equal(zero(x), 0)
    np.testing.assert_array_equal(jax.jacrev(zero)(jnp.zeros(3)), jnp.zeros((3, 3)))


def test_affine_projection_satisfies_constraints_and_correct_jacobian():
    matrix = jnp.asarray([[1.0, 1, 0], [0, 1, 1]])
    target = jnp.asarray([1.0, -1])
    project = projections.affine(matrix, target)
    x = jnp.asarray([2.0, -0.4, 0.7])
    result = jax.jit(project)(x)
    np.testing.assert_allclose(matrix @ result, target, atol=2e-12)
    np.testing.assert_allclose(project(result), result, atol=2e-12)
    expected = jnp.eye(3) - matrix.T @ jnp.linalg.solve(matrix @ matrix.T, matrix)
    np.testing.assert_allclose(jax.jacrev(project)(x), expected, atol=2e-12)
    target_jacobian = jax.jacrev(lambda rhs: project(x, {"b": rhs}))(target)
    np.testing.assert_allclose(target_jacobian, matrix.T @ jnp.linalg.inv(matrix @ matrix.T), atol=2e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_density_matrix_projection_feasibility_and_geometry(dtype):
    x = jnp.asarray([[1.1, 0.4, -0.2], [-0.1, 0.7, 0.1], [-0.2, 0.3, -0.5]], dtype=dtype)
    project = projections.density_matrix()
    result = jax.jit(project)(x)
    tol = 3e-6 if dtype == jnp.float32 else 2e-12
    np.testing.assert_allclose(result, result.T, atol=tol)
    np.testing.assert_allclose(jnp.trace(result), 1, atol=tol)
    assert float(jnp.min(jnp.linalg.eigvalsh(result))) >= -tol
    np.testing.assert_allclose(project(result), result, atol=tol)
    probes = jax.random.normal(jax.random.key(8), (16, 3, 3), dtype=dtype)
    feasible = jax.vmap(project)(probes)
    residuals = jnp.sum((x - result)[None] * (feasible - result), axis=(1, 2))
    assert float(jnp.max(residuals)) <= tol


def test_density_derivative_at_repeated_positive_eigenvalues():
    x = jnp.eye(3) / 3
    direction = jnp.asarray([[0.2, 0.4, 0.3], [-0.1, -0.3, 0.5], [0.3, 0.2, 0.6]])
    project = projections.density_matrix()
    _, derivative = jax.jvp(project, (x,), (direction,))
    symmetric = (direction + direction.T) / 2
    expected = symmetric - jnp.trace(symmetric) * jnp.eye(3) / 3
    np.testing.assert_allclose(derivative, expected, atol=2e-12)
    assert np.all(np.isfinite(jax.jacrev(project)(x)))
    scalar = lambda point: jnp.sum(project(point) * direction)
    np.testing.assert_allclose(jax.hessian(scalar)(x), jnp.zeros((3, 3, 3, 3)), atol=2e-12)
    # Also exercise vmap's select conversion of conditional derivatives.
    two_inputs = jnp.stack([x, jnp.diag(jnp.asarray([0.2, 0.2, 0.6]))])
    batched_hessians = jax.jit(jax.vmap(jax.hessian(scalar)))(two_inputs)
    np.testing.assert_allclose(batched_hessians, 0, atol=2e-12)


def test_density_derivative_matches_finite_difference_away_from_thresholds():
    x = jnp.diag(jnp.asarray([1.7, 0.2, -0.8]))
    direction = jnp.asarray([[0.2, 0.4, 0.1], [0.4, -0.3, 0.2], [0.1, 0.2, 0.6]])
    project = projections.density_matrix()
    _, derivative = jax.jvp(project, (x,), (direction,))
    epsilon = 1e-5
    reference = (project(x + epsilon * direction) - project(x - epsilon * direction)) / (2 * epsilon)
    np.testing.assert_allclose(derivative, reference, atol=2e-9, rtol=2e-7)


@pytest.mark.parametrize("factory", [projections.l1_ball, projections.l2_ball, projections.simplex, projections.density_matrix])
def test_negative_static_radius_or_mass_rejected(factory):
    with pytest.raises(ValueError):
        factory(-1)
