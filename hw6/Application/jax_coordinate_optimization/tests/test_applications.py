"""Public interface and smoke checks for the two student applications.

These tests intentionally do not encode the complete reference formulations.
Instructor validation may perform additional semantic and numerical checks.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from examples import inverter_dispatch, sparse_routing


def _assert_scalar_objective_and_gradient(objective, params, data, key):
    value = objective(params, data)
    assert value.shape == ()
    assert value.dtype == params[key].dtype
    assert bool(jnp.isfinite(value))

    gradient = jax.grad(lambda x: objective({key: x}, data))(params[key])
    assert gradient.shape == params[key].shape
    assert gradient.dtype == params[key].dtype
    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_inverter_objective_contract():
    data = inverter_dispatch.make_problem(jnp.float64)
    params = {"q": jnp.zeros(data["H"].shape[1], dtype=jnp.float64)}
    objective = inverter_dispatch.objective_tree()
    _assert_scalar_objective_and_gradient(objective, params, data, "q")
    assert bool(jnp.isfinite(jax.jit(objective)(params, data)))


def test_inverter_solver_contract_and_bounds():
    data = inverter_dispatch.make_problem(jnp.float64)
    initial = {"q": jnp.zeros(data["H"].shape[1], dtype=jnp.float64)}
    result = jax.jit(inverter_dispatch.make_solver(data, sweeps=3))(
        initial, data
    )
    jax.block_until_ready(result)

    assert result.params["q"].shape == initial["q"].shape
    assert result.params["q"].dtype == initial["q"].dtype
    assert result.history.objective.shape == (4,)
    assert bool(jnp.all(jnp.isfinite(result.history.objective)))
    assert bool(jnp.all(jnp.abs(result.params["q"]) <= data["qmax"] + 1e-12))


def test_routing_objective_contract():
    data = sparse_routing.make_problem(jnp.float64)
    params = {"shift": jnp.zeros_like(data["demand"])}
    objective = sparse_routing.objective_tree()
    _assert_scalar_objective_and_gradient(objective, params, data, "shift")
    assert bool(jnp.isfinite(jax.jit(objective)(params, data)))


def test_routing_solver_contract_and_feasibility():
    data = sparse_routing.make_problem(jnp.float64)
    initial = {"shift": jnp.zeros_like(data["demand"])}
    result = jax.jit(sparse_routing.make_solver(data, sweeps=3))(
        initial, data
    )
    jax.block_until_ready(result)

    shift = result.params["shift"]
    final_a = data["base_a"] + shift
    final_b = data["base_b"] - shift
    assert shift.shape == initial["shift"].shape
    assert shift.dtype == initial["shift"].dtype
    assert result.history.objective.shape == (4,)
    assert bool(jnp.all(jnp.isfinite(result.history.objective)))
    assert bool(jnp.all(final_a >= -1e-12))
    assert bool(jnp.all(final_b >= -1e-12))
    assert bool(jnp.allclose(final_a + final_b, data["demand"], atol=1e-12))
