"""Differentiate through finite solver iterations, with analytic verification.

Run after installing the package, for example:
    python examples/differentiate.py --backend cpu --dtype float64

This example deliberately stays in a smooth region. At a kink, an active-set
change, or a discrete random tie choice, a derivative need not exist.
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from jaxpsg import make_solver, projections, stepsizes
from jaxpsg.runtime import configure


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    """Preserve examples in the module description and display defaults."""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=_HelpFormatter,
    )
    parser.add_argument(
        "--backend", choices=("auto", "cpu", "gpu"), default="cpu",
        help="JAX backend to request; 'auto' uses JAX's selected default",
    )
    parser.add_argument(
        "--dtype", choices=("float32", "float64"), default="float64",
        help="floating-point precision for problem data and computation",
    )
    parser.add_argument(
        "--steps", type=int, default=8,
        help="finite solver iterations to differentiate through",
    )
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    runtime = configure(dtype=options.dtype, backend=options.backend)

    def objective(x, data):
        return 0.5 * data["curvature"] * jnp.sum((x - data["center"]) ** 2)

    solve = make_solver(
        objective, projection=projections.box(-10.0, 10.0),
        step_size=stepsizes.constant(0.1), num_steps=options.steps,
        num_samples=4, checkpoint=True,
    )
    x0 = runtime.put(jnp.asarray([0.7, -0.4]))
    center = runtime.put(jnp.asarray([2.0, 1.0]))
    alpha = runtime.put(jnp.asarray(0.12))
    curvature = runtime.put(jnp.asarray(1.3))
    weights = runtime.put(jnp.asarray([0.5, -1.2]))
    key = runtime.put(jax.random.key(7))

    def outer_loss(initial, location, rate, strength):
        result = solve(
            initial, key,
            {"center": location, "curvature": strength},
            step_params={"value": rate},
        )
        return jnp.vdot(weights, result.x)

    derivatives = jax.jit(jax.grad(outer_loss, argnums=(0, 1, 2, 3)))(
        x0, center, alpha, curvature,
    )
    q = 1 - alpha * curvature
    inner = jnp.vdot(weights, x0 - center)
    expected = (
        q**options.steps * weights,
        (1 - q**options.steps) * weights,
        -options.steps * curvature * q ** (options.steps - 1) * inner,
        -options.steps * alpha * q ** (options.steps - 1) * inner,
    )
    tolerance = 2e-5 if options.dtype == "float32" else 2e-11
    print(f"Device: {runtime.device}; dtype: {options.dtype}; steps: {options.steps}")
    print("Derivatives are of the executed finite-iteration algorithm.")
    for label, computed, analytic in zip(
        ("initial point", "objective center", "step size", "objective curvature"),
        derivatives, expected,
    ):
        np.testing.assert_allclose(computed, analytic, rtol=tolerance, atol=tolerance)
        print(f"d loss / d {label:19s}: {np.asarray(computed)}")
    print("All derivatives agree with the closed-form finite-step solution.")


if __name__ == "__main__":
    main()
