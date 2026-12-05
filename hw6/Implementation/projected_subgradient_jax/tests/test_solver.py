"""Independent checks of the solver's mathematics and JAX transformations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg import aggregation, projections, stepsizes
from jaxpsg.solver import make_batched_solver, make_solver


# Tests deliberately exercise both types. The package itself must not change
# global precision on import; applications configure it explicitly.
jax.config.update("jax_enable_x64", True)


def quadratic(x, args):
    if args is None:
        return 0.5 * jnp.sum(x * x)
    return 0.5 * args["curvature"] * jnp.sum((x - args["center"]) ** 2)


def stochastic_quadratic(x, args):
    return 0.5 * jnp.sum((x - args["center"]) ** 2)


def noisy_quadratic_oracle(key, x, args):
    noise = jax.random.normal(key, x.shape, dtype=x.dtype)
    return x - args["center"] + jnp.asarray(0.05, dtype=x.dtype) * noise


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fixed_quadratic_recurrence_and_average(dtype):
    steps, alpha = 9, 0.2
    initial = jnp.asarray([[1.25, -0.75], [0.0, 2.0]], dtype=dtype)
    solve = make_solver(
        quadratic, num_steps=steps, num_samples=4,
        step_size=stepsizes.constant(alpha), record_history=True,
    )
    result = solve(initial, jax.random.key(0))
    decay = 1.0 - alpha
    expected = np.asarray(initial) * decay**steps
    expected_average = np.asarray(initial) * (1 - decay**steps) / (steps * alpha)
    tolerance = 3e-6 if dtype == jnp.float32 else 2e-12
    np.testing.assert_allclose(result.x, expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(result.average_x, expected_average, rtol=tolerance)
    np.testing.assert_allclose(result.best_x, expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(result.value, 0.5 * np.sum(expected**2), rtol=tolerance)
    assert result.x.dtype == dtype
    assert result.average_x.dtype == dtype
    assert result.history.x.shape == (steps,) + initial.shape
    assert result.history.step_size.dtype == dtype
    np.testing.assert_allclose(result.history.sample_variance, 0.0, atol=tolerance)
    np.testing.assert_allclose(
        result.history.value,
        jax.vmap(lambda x: quadratic(x, None))(result.history.x),
        rtol=tolerance,
    )
    assert np.all(np.diff(np.asarray(result.history.best_value)) <= tolerance)


def test_jit_eager_agree_and_fixed_seed_is_reproducible():
    kwargs = dict(
        projection=projections.box(-1.5, 1.5),
        step_size=stepsizes.inverse_sqrt(0.15),
        aggregator=aggregation.mean(), num_steps=15, num_samples=7,
        record_history=True,
    )
    compiled = make_solver(stochastic_quadratic, noisy_quadratic_oracle, **kwargs)
    eager = make_solver(
        stochastic_quadratic, noisy_quadratic_oracle, jit=False, **kwargs
    )
    x0 = jnp.zeros(5, dtype=jnp.float64)
    args = {"center": jnp.asarray([2.0, -0.5, 0.0, 1.25, -3.0])}
    key = jax.random.key(420)
    actual, reference = compiled(x0, key, args), eager(x0, key, args)
    repeated = compiled(x0, key, args)
    for field in ("x", "value", "best_x", "best_value", "average_x", "average_value"):
        np.testing.assert_allclose(getattr(actual, field), getattr(reference, field), atol=1e-12)
        np.testing.assert_array_equal(getattr(actual, field), getattr(repeated, field))
    np.testing.assert_array_equal(jax.random.key_data(actual.key), jax.random.key_data(reference.key))
    np.testing.assert_allclose(actual.history.x, reference.history.x, atol=1e-12)


def test_vmap_independent_problems_matches_separate_solves():
    solve = make_solver(
        quadratic, projection=projections.box(-2.0, 2.0),
        step_size=stepsizes.constant(0.15), num_steps=11, num_samples=3,
    )
    starts = jnp.asarray([[0.1, 0.2], [1.5, -0.7], [-0.3, -1.8]])
    args = {
        "center": jnp.asarray([[0.7, 0.3], [-0.2, 0.4], [0.9, -0.7]]),
        "curvature": jnp.asarray([0.7, 1.1, 1.4]),
    }
    keys = jax.random.split(jax.random.key(9), starts.shape[0])
    batched = make_batched_solver(solve, batched_args=True)(starts, keys, args)
    separate = [
        solve(starts[i], keys[i], jax.tree.map(lambda item: item[i], args))
        for i in range(starts.shape[0])
    ]
    np.testing.assert_allclose(batched.x, jnp.stack([result.x for result in separate]), atol=1e-12)
    np.testing.assert_allclose(batched.average_value, jnp.stack([result.average_value for result in separate]), atol=1e-12)
    assert batched.history is None


def test_vmap_uses_independent_random_streams_with_shared_problem_data():
    solve = make_solver(
        stochastic_quadratic, noisy_quadratic_oracle,
        step_size=stepsizes.constant(0.1), num_steps=2, num_samples=5,
    )
    starts = jnp.zeros((3, 4), dtype=jnp.float64)
    data = {"center": jnp.full(4, 2.0, dtype=jnp.float64)}
    keys = jax.random.split(jax.random.key(28), 3)
    batched = make_batched_solver(solve)(starts, keys, data)
    separate = jnp.stack([solve(starts[i], keys[i], data).x for i in range(3)])
    np.testing.assert_allclose(batched.x, separate, atol=1e-12)
    # All starts/data are identical: distinct output here comes solely from
    # the independently supplied key at the initial nonsmooth point.
    assert not np.array_equal(np.asarray(batched.x[0]), np.asarray(batched.x[1]))


@pytest.mark.parametrize("checkpoint", [False, True])
def test_reverse_mode_through_initial_point_problem_and_step_parameters(checkpoint):
    count = 6
    solve = make_solver(
        quadratic, step_size=stepsizes.constant(0.1),
        num_steps=count, num_samples=3, checkpoint=checkpoint,
    )
    x0 = jnp.asarray([0.7, -0.4], dtype=jnp.float64)
    center = jnp.asarray([2.0, 1.0], dtype=jnp.float64)
    alpha, curvature = jnp.asarray(0.12), jnp.asarray(1.3)
    weights = jnp.asarray([0.5, -1.2])

    def loss(initial, location, rate, strength):
        result = solve(
            initial, jax.random.key(3),
            {"center": location, "curvature": strength},
            {"value": rate},
        )
        return jnp.vdot(weights, result.x)

    actual = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(x0, center, alpha, curvature)
    decay = 1.0 - alpha * curvature
    inner = jnp.vdot(weights, x0 - center)
    expected = (
        decay**count * weights,
        (1 - decay**count) * weights,
        -count * curvature * decay ** (count - 1) * inner,
        -count * alpha * decay ** (count - 1) * inner,
    )
    for derivative, reference in zip(actual, expected):
        np.testing.assert_allclose(derivative, reference, rtol=1e-11, atol=1e-12)


def test_projected_derivatives_match_finite_differences_on_a_fixed_active_set():
    alpha, count = 0.4, 4
    solve = make_solver(
        quadratic, projection=projections.box(-0.5, 0.5),
        step_size=stepsizes.constant(alpha), num_steps=count,
    )
    x0 = jnp.asarray([0.0, 0.1], dtype=jnp.float64)
    center = jnp.asarray([3.0, 0.25], dtype=jnp.float64)

    def solution(location):
        return solve(x0, jax.random.key(3), {"center": location, "curvature": 1.0}).x

    actual = jax.jacrev(solution)(center)
    expected = np.diag([0.0, 1.0 - (1 - alpha) ** count])
    epsilon = 1e-6
    directions = jnp.eye(2, dtype=jnp.float64)
    finite_difference = jnp.stack([
        (solution(center + epsilon * direction) - solution(center - epsilon * direction)) / (2 * epsilon)
        for direction in directions
    ], axis=1)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual, finite_difference, rtol=2e-8, atol=1e-9)


def test_projection_parameters_remain_differentiable():
    solve = make_solver(
        lambda x, _: -jnp.sum(x), projection=projections.box(-1.0, 1.0),
        step_size=stepsizes.constant(0.9), num_steps=2,
    )

    def solution(upper):
        return solve(
            jnp.zeros(1, dtype=jnp.float64), jax.random.key(4),
            projection_params={"lower": -1.0, "upper": upper},
        ).x.sum()

    np.testing.assert_allclose(solution(0.3), 0.3, atol=1e-12)
    np.testing.assert_allclose(jax.grad(solution)(0.3), 1.0, atol=1e-12)


def test_zero_gradient_is_finite_in_forward_and_reverse_mode():
    solve = make_solver(
        quadratic, step_size=stepsizes.constant(0.2),
        num_steps=5, num_samples=4, record_history=True,
    )
    x0 = jnp.zeros(3, dtype=jnp.float64)
    result = solve(x0, jax.random.key(2))
    np.testing.assert_array_equal(result.x, np.zeros(3))
    np.testing.assert_array_equal(result.history.grad_norm, np.zeros(5))
    actual = jax.jacrev(lambda x: solve(x, jax.random.key(2)).x)(x0)
    np.testing.assert_allclose(actual, np.eye(3) * 0.8**5, atol=1e-12)


@pytest.mark.parametrize("rule", [stepsizes.constant_length(0.1), stepsizes.polyak(0.0)])
def test_zero_direction_normalized_and_polyak_rules_do_not_nan(rule):
    solve = make_solver(quadratic, step_size=rule, num_steps=3, record_history=True)
    result = solve(jnp.zeros(2), jax.random.key(0))
    np.testing.assert_array_equal(result.x, np.zeros(2))
    np.testing.assert_array_equal(result.average_x, np.zeros(2))
    assert np.all(np.isfinite(np.asarray(result.history.step_size)))


@pytest.mark.parametrize("record_history", [False, True])
def test_zero_steps_returns_the_projected_initial_point(record_history):
    solve = make_solver(
        quadratic, projection=projections.box(-1.0, 1.0),
        num_steps=0, record_history=record_history,
    )
    result = solve(jnp.asarray([-2.0, 0.5, 3.0]), jax.random.key(11))
    expected = [-1.0, 0.5, 1.0]
    np.testing.assert_array_equal(result.x, expected)
    np.testing.assert_array_equal(result.best_x, expected)
    np.testing.assert_array_equal(result.average_x, expected)
    if record_history:
        assert result.history.x.shape == (0, 3)
    else:
        assert result.history is None


def test_weighted_average_uses_preupdate_iterates():
    count, scale = 5, 0.3
    solve = make_solver(quadratic, step_size=stepsizes.harmonic(scale), num_steps=count)
    result = solve(jnp.asarray([1.7]), jax.random.key(0))
    current, numerator, denominator = 1.7, 0.0, 0.0
    for iteration in range(count):
        alpha = scale / (iteration + 1)
        numerator += alpha * current
        denominator += alpha
        current -= alpha * current
    np.testing.assert_allclose(result.x, [current], atol=1e-12)
    np.testing.assert_allclose(result.average_x, [numerator / denominator], atol=1e-12)


def test_best_iterate_includes_initial_point_when_a_step_overshoots():
    solve = make_solver(
        quadratic,
        step_size=stepsizes.constant(4.0),
        num_steps=1,
    )
    result = solve(jnp.asarray([0.05]), jax.random.key(0))
    np.testing.assert_allclose(result.x, [-0.15], atol=1e-12)
    np.testing.assert_allclose(result.best_x, [0.05], atol=1e-12)
    np.testing.assert_allclose(result.best_value, 0.00125, atol=1e-12)
    assert result.value > result.best_value


def test_horizon_bound_on_a_nonsmooth_constrained_problem():
    x0 = jnp.asarray([0.9, 0.8, -0.65], dtype=jnp.float64)
    radius = float(np.linalg.norm(np.asarray(x0)))
    count, bound = 128, 1.0

    def objective(x, _):
        return jnp.max(jnp.abs(x))

    def oracle(key, x, args):
        index = jnp.argmax(jnp.abs(x))
        return jax.nn.one_hot(index, x.size, dtype=x.dtype) * jnp.sign(x[index])

    solve = make_solver(
        objective, oracle, projection=projections.box(-1.0, 1.0),
        step_size=stepsizes.horizon(radius, bound), num_steps=count,
    )
    result = solve(x0, jax.random.key(0))
    theoretical_bound = radius * bound / np.sqrt(count)
    assert float(result.best_value) <= theoretical_bound + 1e-12
    assert float(result.average_value) <= theoretical_bound + 1e-12
    assert np.all(np.abs(np.asarray(result.x)) <= 1.0)


def test_gpu_execution_when_a_gpu_backend_is_available():
    try:
        devices = jax.devices("gpu")
    except RuntimeError:
        pytest.skip("This machine has no usable JAX GPU backend")
    if not devices:
        pytest.skip("This machine has no usable JAX GPU backend")
    device = devices[0]
    solve = make_solver(quadratic, step_size=stepsizes.constant(0.2), num_steps=5)
    initial = jax.device_put(jnp.asarray([1.0, -2.0], dtype=jnp.float32), device)
    key = jax.device_put(jax.random.key(0), device)
    result = jax.block_until_ready(solve(initial, key))
    assert all(placed.platform == "gpu" for placed in result.x.devices())
    np.testing.assert_allclose(result.x, np.asarray(initial) * 0.8**5, rtol=2e-6)
