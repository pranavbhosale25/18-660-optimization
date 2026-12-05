"""Numerical and transformation checks for swappable step policies."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg import stepsizes as ss

jax.config.update("jax_enable_x64", True)


def context(dtype=jnp.float64, iteration=8):
    scalar = lambda x: jnp.asarray(x, dtype=dtype)
    return ss.StepContext(
        jnp.asarray(iteration, dtype=jnp.int32), scalar(13), scalar(10),
        scalar(5), scalar(25), jnp.asarray(100, dtype=jnp.int32),
    )


POLICIES = [
    (ss.constant(0.4), 0.4),
    (ss.horizon(2, 4), 0.05),
    (ss.polynomial(6, 0.5), 2),
    (ss.inverse_sqrt(6), 2),
    (ss.harmonic(6), 2 / 3),
    (ss.square_summable(6, 0.75), 6 / 9**0.75),
    (ss.constant_length(10), 2),
    (ss.diminishing_length(6), 0.4),
    (ss.polyak(3, beta=0.5), 0.2),
    (ss.estimated_polyak(9, delta_power=1), 0.16),
    (ss.strongly_convex(2, scale=6), 1 / 3),
    (ss.adagrad(2, epsilon=1), 2 / np.sqrt(26)),
]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("rule,expected", POLICIES, ids=[p[0].name for p in POLICIES])
def test_rule_values_dtype_jit_and_vmap(rule, expected, dtype):
    ctx = context(dtype)
    state = rule.init(jnp.zeros((3,), dtype=dtype))
    eager, _ = rule.update(ctx, state)
    compiled, _ = jax.jit(rule.update)(ctx, state)
    np.testing.assert_allclose(eager, expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(compiled, eager, rtol=2e-6, atol=1e-7)
    assert compiled.dtype == dtype
    batched = jax.jit(jax.vmap(
        lambda t: rule.update(ctx._replace(iteration=t), state)[0]
    ))(jnp.arange(5, dtype=jnp.int32))
    assert batched.shape == (5,)
    assert batched.dtype == dtype
    assert np.all(np.isfinite(batched))


def test_horizon_rule_optimizes_the_standard_upper_bound():
    radius, bound, count = 3.0, 2.0, 400
    ctx = context()._replace(num_steps=jnp.asarray(count))
    step, _ = ss.horizon(radius, bound).update(ctx, ())
    error_bound = radius**2 / (2 * step * count) + step * bound**2 / 2
    np.testing.assert_allclose(error_bound, radius * bound / np.sqrt(count))


def test_normalized_step_controls_unprojected_length():
    gradient = jnp.array([3.0, 4.0])
    step, _ = ss.constant_length(0.7).update(context(), ())
    np.testing.assert_allclose(jnp.linalg.norm(step * gradient), 0.7)


def test_adagrad_tracks_accumulated_norm_across_scan():
    rule = ss.adagrad(scale=2.0, epsilon=0.5)
    squares = jnp.array([1.0, 4.0, 9.0, 0.0])

    def body(state, square):
        ctx = context()._replace(grad_sq_norm=square)
        step, new_state = rule.update(ctx, state)
        return new_state, step

    state, values = jax.jit(lambda: jax.lax.scan(
        body, rule.init(jnp.zeros(1)), squares
    ))()
    np.testing.assert_allclose(state, 14.0)
    np.testing.assert_allclose(values, 2 / np.sqrt(np.cumsum(squares) + 0.25))


@pytest.mark.parametrize("rule", [
    ss.constant_length(1), ss.diminishing_length(), ss.polyak(0),
    ss.estimated_polyak(), ss.adagrad(),
])
def test_zero_norm_never_produces_nan_primal_or_derivative(rule):
    ctx = context()
    state = rule.init(jnp.zeros(2))

    def evaluate(norm):
        return rule.update(ctx._replace(
            grad_norm=norm, grad_sq_norm=norm * norm,
        ), state)[0]

    value, derivative = jax.jit(jax.value_and_grad(evaluate))(jnp.asarray(0.0))
    assert np.isfinite(value)
    assert np.isfinite(derivative)
    if rule.name != "adagrad":
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(derivative, 0)


def test_dynamic_hyperparameters_keep_derivatives():
    ctx = context()
    rule = ss.polynomial()
    fn = lambda scale, power: rule.update(ctx, (), {"scale": scale, "power": power})[0]
    d_scale, d_power = jax.jit(jax.grad(fn, argnums=(0, 1)))(2.0, 0.75)
    np.testing.assert_allclose(d_scale, 9**(-0.75))
    np.testing.assert_allclose(d_power, -2 * np.log(9) * 9**(-0.75))
    target_derivative = jax.jit(jax.grad(
        lambda target: ss.polyak(0).update(ctx, (), {"target": target})[0]
    ))(2.0)
    np.testing.assert_allclose(target_derivative, -1 / 25)


def test_polyak_gap_clipping_and_optional_cap():
    ctx = context()
    np.testing.assert_array_equal(ss.polyak(20).update(ctx, ())[0], 0)
    capped = ss.polyak(0, max_step=0.1)
    np.testing.assert_allclose(capped.update(ctx, ())[0], 0.1)
    np.testing.assert_allclose(capped.update(ctx, (), {"max_step": 0.2})[0], 0.2)


@pytest.mark.parametrize("norm,square,gap,expected", [
    (1e-23, 0.0, 1e-23, 1e23),
    (1e23, np.inf, 1e23, 1e-23),
])
def test_polyak_representable_steps_despite_squared_norm_under_or_overflow(norm, square, gap, expected):
    ctx = context(jnp.float32)._replace(
        grad_norm=jnp.asarray(norm, dtype=jnp.float32),
        grad_sq_norm=jnp.asarray(square, dtype=jnp.float32),
        value=jnp.asarray(gap, dtype=jnp.float32),
    )
    rule = ss.polyak(target=0.0)
    step, _ = jax.jit(rule.update)(ctx, ())
    assert np.isfinite(step)
    np.testing.assert_allclose(step, expected, rtol=3e-6, atol=0)


@pytest.mark.parametrize("factory", [
    lambda: ss.constant(-1), lambda: ss.horizon(1, 0),
    lambda: ss.polynomial(offset=0), lambda: ss.square_summable(power=0.5),
    lambda: ss.square_summable(power=1.1), lambda: ss.strongly_convex(0),
    lambda: ss.polyak(0, beta=2), lambda: ss.adagrad(epsilon=0),
])
def test_invalid_static_hyperparameters_raise(factory):
    with pytest.raises(ValueError):
        factory()
