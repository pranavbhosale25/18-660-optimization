"""Exact subgradient memberships, nonsmooth sampling, and smooth derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg import oracles, problems

jax.config.update("jax_enable_x64", True)


def sample(oracle, x, count=48, args=None):
    keys = jax.random.split(jax.random.key(113), count)
    return jax.jit(jax.vmap(oracle, in_axes=(0, None, None)))(keys, x, args)


def tolerance(dtype):
    return 3e-5 if dtype == jnp.float32 else 2e-11


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_l1_membership_and_sampling_cube(dtype):
    x = jnp.asarray([0, 2, -3, 0, 0], dtype=dtype)
    gradients = sample(oracles.l1, x)
    assert gradients.dtype == dtype
    np.testing.assert_array_equal(gradients[:, 1], 1)
    np.testing.assert_array_equal(gradients[:, 2], -1)
    assert np.max(np.abs(gradients)) <= 1
    np.testing.assert_allclose(gradients @ x, jnp.sum(jnp.abs(x)), atol=tolerance(dtype))
    gradients_np = np.asarray(gradients)
    assert np.unique(gradients_np[:, 0]).size > 1
    assert np.unique(gradients_np[:, 3]).size > 1
    # Ambiguous coordinates must be sampled independently rather than all
    # receiving one reused random value.
    assert not np.array_equal(gradients_np[:, 0], gradients_np[:, 3])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_l1_same_key_reproducibility_and_matrix_shape(dtype):
    x = jnp.asarray([[0.0, 2.0, 0.0], [-1.0, 0.0, 4.0]], dtype=dtype)
    key = jax.random.key(91)
    first = jax.jit(oracles.l1)(key, x)
    second = jax.jit(oracles.l1)(key, x)

    assert first.shape == x.shape
    assert first.dtype == dtype
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_l2_ball_at_zero_and_unique_away(dtype):
    zero = jnp.zeros((3, 4), dtype=dtype)
    gradients = sample(oracles.l2, zero)
    assert np.all(np.linalg.norm(np.asarray(gradients).reshape(48, -1), axis=1) <= 1 + tolerance(dtype))
    assert float(jnp.mean(jnp.var(gradients, axis=0))) > 0.01
    x = jnp.arange(1, 13, dtype=dtype).reshape(3, 4)
    actual = sample(oracles.l2, x)
    expected = x / jnp.linalg.norm(x)
    np.testing.assert_allclose(actual, jnp.broadcast_to(expected, actual.shape), atol=tolerance(dtype))
    jacobian = jax.jacrev(lambda value: oracles.l2(jax.random.key(1), value))(zero)
    assert np.all(np.isfinite(jacobian))
    assert np.all(np.isfinite(jax.grad(oracles.l2_value)(zero)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("point", [[0, 0, 0], [2, -2, 0.5], [0.1, -3, 0.2]])
def test_linf_dual_ball_membership(dtype, point):
    x = jnp.asarray(point, dtype=dtype)
    gradients = sample(oracles.linf, x)
    assert np.all(np.sum(np.abs(gradients), axis=1) <= 1 + tolerance(dtype))
    np.testing.assert_allclose(gradients @ x, jnp.max(jnp.abs(x)), atol=tolerance(dtype))
    if point == [0, 0, 0]:
        assert float(jnp.mean(jnp.var(gradients, axis=0))) > 0.01


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("mode", ["vertex", "convex"])
def test_max_affine_exact_ties_and_near_ties(dtype, mode):
    matrix = jnp.eye(3, dtype=dtype)
    oracle = oracles.max_affine(matrix, mode=mode)
    tied = sample(oracle, jnp.asarray([1, 1, -2], dtype=dtype))
    np.testing.assert_array_equal(tied[:, 2], 0)
    assert np.min(tied) >= 0
    np.testing.assert_allclose(jnp.sum(tied, axis=1), 1, atol=tolerance(dtype))
    # A nearby inactive branch must not be admitted by a tolerance heuristic.
    gap = jnp.asarray(2.0**-20, dtype=dtype)
    unique = sample(oracle, jnp.asarray([1, 1 + gap, -2], dtype=dtype))
    np.testing.assert_allclose(unique, jnp.broadcast_to(jnp.asarray([0, 1, 0], dtype=dtype), unique.shape), atol=tolerance(dtype))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_max_affine_vertex_mode_returns_and_samples_tied_vertices(dtype):
    matrix = jnp.asarray(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [3.0, 3.0]],
        dtype=dtype,
    )
    offsets = jnp.asarray([0.0, 0.0, 0.0, 0.0, -1.0], dtype=dtype)
    oracle = oracles.max_affine(matrix, offsets, mode="vertex")
    x = jnp.zeros(2, dtype=dtype)
    gradients = sample(oracle, x, count=128)
    repeated = sample(oracle, x, count=128)

    np.testing.assert_array_equal(gradients, repeated)
    active_rows = np.asarray(matrix[:4])
    matches = np.all(
        np.asarray(gradients)[:, None, :] == active_rows[None, :, :],
        axis=-1,
    )
    assert np.all(np.sum(matches, axis=1) == 1)
    assert np.count_nonzero(np.any(matches, axis=0)) >= 2


@pytest.mark.parametrize("mode", ["vertex", "convex"])
def test_max_affine_subgradient_inequality_with_data_overrides(mode):
    matrix = jnp.asarray([[1.0, 0], [0, 2], [-1, 1], [-2, -1]])
    offsets = jnp.zeros(4)
    oracle = oracles.max_affine(jnp.zeros_like(matrix), mode=mode)
    gradients = sample(oracle, jnp.zeros(2), args={"A": matrix, "b": offsets})
    probes = jax.random.normal(jax.random.key(24), (128, 2))
    values = jnp.max(probes @ matrix.T, axis=1)
    lower_planes = gradients @ probes.T
    assert float(jnp.min(values[None, :] - lower_planes)) >= -2e-12


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("mode", ["rank_one", "density"])
def test_spectral_subgradient_membership_and_inequality(dtype, mode):
    x = jnp.diag(jnp.asarray([3, 3, 0, -1], dtype=dtype))
    gradients = sample(oracles.largest_eigenvalue(mode=mode), x, count=24)
    tol = tolerance(dtype)
    np.testing.assert_allclose(gradients, jnp.swapaxes(gradients, -1, -2), atol=tol)
    np.testing.assert_allclose(jnp.trace(gradients, axis1=-2, axis2=-1), 1, atol=tol)
    assert float(jnp.min(jnp.linalg.eigvalsh(gradients))) >= -tol
    np.testing.assert_allclose(gradients[:, 2:, :], 0, atol=tol)
    assert float(jnp.mean(jnp.var(gradients, axis=0))) > 0.001
    probes = jax.random.normal(jax.random.key(7), (20, 4, 4), dtype=dtype)
    probes = (probes + jnp.swapaxes(probes, -1, -2)) / 2
    values = jax.vmap(oracles.largest_eigenvalue_value)(probes)
    lower_planes = jnp.einsum("kij,pij->kp", gradients, probes)
    assert float(jnp.min(values[None, :] - lower_planes)) >= -tol


def test_spectral_smooth_derivative_with_repeated_lower_eigenvalues():
    # The top eigenvalue/projector is smooth here even though eigh's lower
    # eigenvectors are not unique. The custom JVP must not introduce NaNs.
    x = jnp.diag(jnp.asarray([3.0, 1.0, 1.0, 0.0]))
    direction = jnp.asarray([[0.1, 0.2, -0.3, 0.1], [0.2, -0.1, 0.4, 0.2], [-0.3, 0.4, 0.2, -0.2], [0.1, 0.2, -0.2, 0.0]])
    oracle = oracles.largest_eigenvalue()
    fn = lambda point: oracle(jax.random.key(41), point)
    _, tangent = jax.jvp(fn, (x,), (direction,))
    epsilon = 1e-5
    finite_difference = (fn(x + epsilon * direction) - fn(x - epsilon * direction)) / (2 * epsilon)
    assert np.all(np.isfinite(tangent))
    np.testing.assert_allclose(tangent, finite_difference, atol=2e-9, rtol=2e-7)
    hessian = jax.hessian(oracles.largest_eigenvalue_value)(x)
    assert np.all(np.isfinite(hessian))
    scalar_projector = lambda point: jnp.sum(oracles.top_eigenspace_projector(point) * direction)
    projector_hessian = jax.hessian(scalar_projector)(x)
    assert np.all(np.isfinite(projector_hessian))
    _, second_directional = jax.jvp(jax.grad(scalar_projector), (x,), (direction,))
    reference_second = (
        jax.grad(scalar_projector)(x + epsilon * direction)
        - jax.grad(scalar_projector)(x - epsilon * direction)
    ) / (2 * epsilon)
    np.testing.assert_allclose(second_directional, reference_second, atol=2e-9, rtol=2e-6)


def test_norm_oracle_derivative_matches_smooth_analytic_jacobian():
    x = jnp.asarray([1.2, -0.7, 0.3])
    norm = np.linalg.norm(x)
    expected = np.eye(3) / norm - np.outer(x, x) / norm**3
    actual = jax.jit(jax.jacrev(lambda point: oracles.l2(jax.random.key(3), point)))(x)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("magnitude", [1e-23, 1e23])
def test_nonzero_l2_subgradient_not_misclassified_by_squared_norm_range(magnitude):
    x = jnp.asarray([magnitude, 0], dtype=jnp.float32)
    actual = sample(oracles.l2, x, count=8)
    np.testing.assert_array_equal(actual, jnp.broadcast_to(jnp.asarray([1, 0], dtype=x.dtype), actual.shape))
    np.testing.assert_allclose(oracles.l2_value(x), magnitude, rtol=2e-7, atol=0)
    np.testing.assert_allclose(jax.grad(oracles.l2_value)(x), [1, 0], rtol=2e-7, atol=0)
    jacobian = jax.jacrev(lambda point: oracles.l2(jax.random.key(0), point))(x)
    np.testing.assert_allclose(jacobian, [[0, 0], [0, 1.0 / magnitude]], rtol=2e-6, atol=0)
    hessian = jax.hessian(oracles.l2_value)(x)
    np.testing.assert_allclose(hessian, [[0, 0], [0, 1.0 / magnitude]], rtol=2e-6, atol=0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_many_active_problem_has_exactly_representable_ties(dtype):
    problem = problems.many_active_max(dimension=16, num_pieces=2048, dtype=dtype)
    branch_values = problem.args["A"] @ problem.x0 + problem.args["b"]
    assert int(jnp.sum(branch_values == jnp.max(branch_values))) == 1024
    np.testing.assert_array_equal(branch_values[:1024], 1)
    probes = jax.random.normal(jax.random.key(1), (20, 16), dtype=dtype)
    expected = jnp.max(jnp.abs(probes), axis=1) + problem.args["mu"] * 0.5 * jnp.sum(probes * probes, axis=1)
    actual = jax.vmap(problem.objective, in_axes=(0, None))(probes, problem.args)
    np.testing.assert_allclose(actual, expected, atol=tolerance(dtype))


def test_problem_optima_are_feasible_and_match_reported_values():
    suite = (
        problems.quadratic_box(8, dtype=jnp.float64),
        problems.l1_quadratic(8, dtype=jnp.float64),
        problems.l2_quadratic(8, dtype=jnp.float64),
        problems.many_active_max(8, num_pieces=64, dtype=jnp.float64),
        problems.spectral_density(4, dtype=jnp.float64),
    )
    for problem in suite:
        np.testing.assert_allclose(problem.projection(problem.x_star), problem.x_star, atol=2e-12)
        np.testing.assert_allclose(problem.objective(problem.x_star, problem.args), problem.f_star, atol=2e-12)
        probes = jax.random.normal(jax.random.key(5), (40,) + problem.x0.shape, dtype=problem.x0.dtype)
        feasible = jax.vmap(problem.projection)(probes)
        values = jax.vmap(problem.objective, in_axes=(0, None))(feasible, problem.args)
        assert float(jnp.min(values - problem.f_star)) >= -2e-11
