"""Independent checks of the theory and the two application formulations."""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

import cvxpy as cp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Application/jax_coordinate_optimization"))
from examples import inverter_dispatch, sparse_routing


def check_theory():
    concentrated, spread = [], []
    for entries in product((0, 1), repeat=4):
        F = np.array(entries).reshape(2, 2)
        post = [Fraction(int(F[0].min())), Fraction(1, 4)]
        chosen = 0 if post[0] >= post[1] else 1
        concentrated.append(int(F[chosen].min()))
        post = [Fraction(int(F[0, 0]), 2), Fraction(int(F[1, 0]), 2)]
        chosen = 0 if post[0] >= post[1] else 1
        spread.append(int(F[chosen].min()))
    assert Fraction(sum(concentrated), 16) == Fraction(7, 16)
    assert Fraction(sum(spread), 16) == Fraction(3, 8)
    return {"concentrated": "7/16", "spread_out": "3/8", "tables_checked": 16}


def check_application(module, name, key, output):
    data = module.make_problem(jnp.float64)
    d = {k: np.asarray(v) for k, v in data.items()}
    if key == "q":
        M, offset = d["H"], d["v0"] - d["target"]
        lower, upper, weights = -d["qmax"], d["qmax"], np.ones(d["H"].shape[1])
    else:
        M = d["B"] / d["capacity"][:, None]
        offset = d["base_load"] / d["capacity"]
        lower, upper, weights = -d["base_a"], d["base_b"], d["weights"]
    initial = {key: jnp.zeros(M.shape[1], dtype=jnp.float64)}
    solver = jax.jit(module.make_solver(data, sweeps=300))
    probe = jnp.linspace(-.1, .1, M.shape[1])
    gradient = jax.grad(lambda x: module.objective_tree()({key: x}, data))(probe)
    np.testing.assert_allclose(gradient, M.T @ (M @ probe + offset) + d["ridge"] * probe,
                               atol=1e-12)
    # Reuse the same solver while changing the penalty and curvature data.
    reports = []
    for factor in (0.1, 1.0, 10.0):
        runtime = {**data, "lambda": data["lambda"] * factor,
                   "ridge": data["ridge"] * 1.3}
        result = jax.block_until_ready(solver(initial, runtime))
        x = np.asarray(result.params[key])
        lam, ridge = float(runtime["lambda"]), float(runtime["ridge"])
        reference = cp.Variable(M.shape[1])
        objective = (0.5 * cp.sum_squares(M @ reference + offset)
                     + 0.5 * ridge * cp.sum_squares(reference)
                     + lam * cp.sum(cp.multiply(weights, cp.abs(reference))))
        problem = cp.Problem(cp.Minimize(objective), [reference >= lower, reference <= upper])
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_feas=1e-10,
                      tol_gap_rel=1e-10)
        actual = (0.5 * np.sum((M @ x + offset)**2)
                  + 0.5 * ridge * np.sum(x*x) + lam * np.sum(weights * np.abs(x)))
        gap = abs(actual - problem.value)
        feasibility = max(float(np.max(lower-x)), float(np.max(x-upper)), 0)
        np.testing.assert_allclose(result.history.objective[-1], actual, atol=1e-12)
        assert gap < 1e-8 and feasibility < 1e-12
        assert np.max(np.diff(np.asarray(result.history.objective))) < 1e-12
        reports.append({"lambda_factor": factor, "objective_error_vs_cvxpy": gap,
                        "bound_violation": feasibility})
    # Verify that the saved regularization paths agree with independent QPs.
    saved = np.load(output)
    max_gap = 0.0
    for lam, x in zip(saved["lambdas"], saved["regularization_path"]):
        reference = cp.Variable(M.shape[1])
        objective = (0.5 * cp.sum_squares(M @ reference + offset)
                     + 0.5 * float(d["ridge"]) * cp.sum_squares(reference)
                     + float(lam) * cp.sum(cp.multiply(weights, cp.abs(reference))))
        problem = cp.Problem(cp.Minimize(objective), [reference >= lower, reference <= upper])
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_feas=1e-10,
                      tol_gap_rel=1e-10)
        actual = (0.5 * np.sum((M @ x + offset)**2)
                  + 0.5 * d["ridge"] * np.sum(x*x) + lam * np.sum(weights * np.abs(x)))
        max_gap = max(max_gap, abs(actual - problem.value))
    assert max_gap < 1e-8
    return {"dynamic_data_checks": reports, "regularization_path_max_objective_error": max_gap}


if __name__ == "__main__":
    report = {"theory": check_theory()}
    for module, name, key, filename in (
        (inverter_dispatch, "inverter", "q", "inverter_results.npz"),
        (sparse_routing, "routing", "shift", "routing_results.npz"),
    ):
        report[name] = check_application(module, name, key, ROOT / "results" / name / filename)
    path = ROOT / "results/validation.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
