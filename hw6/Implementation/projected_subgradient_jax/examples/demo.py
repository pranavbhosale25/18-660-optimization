"""Compare policies, subgradient aggregation, and batched solves.

Examples:
    python examples/demo.py --problem l1 --dtype float64 --backend cpu
    python examples/demo.py --problem many --pieces 4096 --samples 64 --backend gpu
    python examples/demo.py --problem l2 --all-policies --output results/demo.json

Timings separate first-call compilation from a synchronized warm execution.
These small examples illustrate behavior; they are not a CPU/GPU speed claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxpsg import aggregation, make_solver, problems, stepsizes
from jaxpsg.runtime import configure


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    """Preserve examples in the module description and display defaults."""


def _sync(result):
    # Synchronize all output leaves, including reductions and diagnostics.
    return jax.block_until_ready(result)


def _build_problem(name, options, dtype):
    if name == "l1":
        return problems.l1_quadratic(dimension=options.dimension, dtype=dtype)
    if name == "l2":
        return problems.l2_quadratic(dimension=options.dimension, dtype=dtype)
    if name == "many":
        return problems.many_active_max(
            dimension=options.dimension, num_pieces=options.pieces, dtype=dtype,
        )
    if name == "quadratic":
        return problems.quadratic_box(dimension=options.dimension, dtype=dtype)
    if name == "spectral":
        return problems.spectral_density(dimension=min(options.dimension, 12), dtype=dtype)
    raise ValueError(name)


def _policies(problem, options):
    # R below is an exact initial-distance bound for these problems with known
    # optima. G=10*sqrt(n) is a conservative demonstration parameter on their
    # bounded feasible sets, not a general method for estimating a Lipschitz bound.
    size = problem.x0.size
    radius = max(float(jnp.linalg.norm(problem.x0 - problem.x_star)), 1e-6)
    gradient_bound = 10.0 * np.sqrt(size)
    choices = {
        "constant": stepsizes.constant(0.05),
        "horizon": stepsizes.horizon(radius, gradient_bound),
        "inverse_sqrt": stepsizes.inverse_sqrt(0.25),
        "polyak_exact": stepsizes.polyak(problem.f_star, max_step=1.0),
    }
    if options.all_policies:
        choices.update({
            "polynomial_p025": stepsizes.polynomial(0.25, power=0.25),
            "harmonic": stepsizes.harmonic(0.5),
            "square_summable": stepsizes.square_summable(0.5),
            "constant_length": stepsizes.constant_length(0.1),
            "diminishing_length": stepsizes.diminishing_length(0.5),
            "polyak_estimated": stepsizes.estimated_polyak(0.2, max_step=1.0),
            "adagrad_scalar": stepsizes.adagrad(0.5),
        })
        # These named factories have known strong-convexity parameters.
        if options.problem in ("l1", "l2", "quadratic"):
            choices["strongly_convex"] = stepsizes.strongly_convex(1.0)
        elif options.problem == "many":
            choices["strongly_convex"] = stepsizes.strongly_convex(0.1)
    return choices


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=_HelpFormatter,
    )
    parser.add_argument(
        "--backend", choices=("auto", "cpu", "gpu"), default="auto",
        help="JAX backend to request; 'auto' uses JAX's selected default",
    )
    parser.add_argument(
        "--dtype", choices=("float32", "float64"), default="float32",
        help="floating-point precision for problem data and computation",
    )
    parser.add_argument(
        "--problem",
        choices=("l1", "l2", "many", "quadratic", "spectral"),
        default="l1", help="demonstration problem to solve",
    )
    parser.add_argument(
        "--steps", type=int, default=256,
        help="projected-subgradient iterations per solve",
    )
    parser.add_argument(
        "--samples", type=int, default=32,
        help="same-point subgradient samples per iteration",
    )
    parser.add_argument(
        "--dimension", type=int, default=64,
        help=(
            "requested problem dimension; the spectral example is capped at "
            "12 to keep its eigendecompositions practical"
        ),
    )
    parser.add_argument(
        "--pieces", type=int, default=4096,
        help="number of affine pieces for the 'many' problem",
    )
    parser.add_argument(
        "--batch", type=int, default=8,
        help="independent solves in the batched demonstration",
    )
    parser.add_argument(
        "--all-policies", action="store_true",
        help="run the extended collection of step-size policies",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="root JAX PRNG seed",
    )
    parser.add_argument(
        "--output", type=Path,
        help="optional path for the JSON result record",
    )
    options = parser.parse_args()
    for field in ("steps", "samples", "dimension", "pieces", "batch"):
        if getattr(options, field) < 1:
            parser.error(f"--{field} must be positive")
    if options.problem == "many":
        if options.dimension < 2:
            parser.error("--dimension must be at least 2 for --problem many")
        if options.pieces % 2 != 0:
            parser.error("--pieces must be even for --problem many")
        if options.pieces < 2 * options.dimension:
            parser.error(
                "--pieces must be at least twice --dimension for --problem many"
            )
    if options.problem == "spectral" and options.dimension < 2:
        parser.error("--dimension must be at least 2 for --problem spectral")
    runtime = configure(dtype=options.dtype, backend=options.backend)
    with jax.default_device(runtime.device):
        problem = _build_problem(options.problem, options, runtime.dtype)
    x0, data = runtime.put(problem.x0), runtime.put(problem.args)
    effective_dimension = x0.shape[0] if options.problem == "spectral" else x0.size
    sample_key, solve_key, starts_key, batch_key = jax.random.split(
        runtime.put(jax.random.key(options.seed)), 4,
    )

    sampler = jax.jit(jax.vmap(problem.oracle, in_axes=(0, None, None)))
    samples = sampler(jax.random.split(sample_key, options.samples), x0, data)
    flat_samples = samples.reshape((options.samples, -1))
    spread = jnp.mean(jnp.sum((flat_samples - jnp.mean(flat_samples, axis=0)) ** 2, axis=1))
    print(f"Problem: {problem.name}")
    print(problem.description)
    if effective_dimension != options.dimension:
        print(
            f"Dimension: {effective_dimension} effective "
            f"({options.dimension} requested; spectral examples are capped at 12)"
        )
    else:
        print(f"Dimension: {effective_dimension}")
    print(f"Device: {runtime.device}; dtype: {options.dtype}; JAX: {jax.__version__}")
    print(f"Samples per iterate: {options.samples}; initial sample variance: {float(spread):.6g}")
    print("Each sampled vector is a subgradient at the same point; convex combinations remain valid.")
    print("Gaps use the analytic optimum evaluated in the chosen dtype; tiny negative gaps are rounding error.")
    print("\nPolicy                 best gap     average gap    final gap      compile+s     warm ms")
    report = {
        "problem": problem.name, "backend": str(runtime.device),
        "dtype": options.dtype, "jax_version": jax.__version__,
        "seed": options.seed, "problem_shape": list(x0.shape),
        "f_star": float(problem.f_star),
        "steps": options.steps, "samples": options.samples,
        "dimension": effective_dimension,
        "requested_dimension": options.dimension,
        "initial_sample_variance": float(spread),
        "policy_rows": [],
        "aggregation_rows": [],
    }
    if options.problem == "many":
        report["pieces"] = options.pieces
    policies = _policies(problem, options)
    for name, policy in policies.items():
        solve = make_solver(
            problem.objective, problem.oracle, projection=problem.projection,
            step_size=policy, aggregator=aggregation.mean(),
            num_steps=options.steps, num_samples=options.samples,
        )
        start = time.perf_counter()
        _sync(solve(x0, solve_key, data))
        first_seconds = time.perf_counter() - start
        start = time.perf_counter()
        result = _sync(solve(x0, solve_key, data))
        warm_seconds = time.perf_counter() - start
        row = {
            "policy": name, "aggregation": "mean",
            "best_gap": float(result.best_value - problem.f_star),
            "average_gap": float(result.average_value - problem.f_star),
            "final_gap": float(result.value - problem.f_star),
            "first_call_seconds": first_seconds,
            "warm_seconds": warm_seconds,
        }
        report["policy_rows"].append(row)
        print(
            f"{name:22s} {row['best_gap']:11.4g} {row['average_gap']:13.4g} "
            f"{row['final_gap']:12.4g} {first_seconds:12.4f} {warm_seconds * 1e3:11.4f}"
        )

    # Compare same-point averaging with a convex combination whose norm is
    # approximately minimized. Its extra inner work may or may not pay off.
    print("\nAggregation comparison using the same exact-Polyak policy and key:")
    for name, aggregate in (
        ("mean", aggregation.mean()),
        ("minimum_norm", aggregation.minimum_norm(num_steps=32)),
    ):
        solve = make_solver(
            problem.objective, problem.oracle, projection=problem.projection,
            step_size=policies["polyak_exact"], aggregator=aggregate,
            num_steps=options.steps, num_samples=options.samples,
        )
        result = _sync(solve(x0, solve_key, data))
        gap = float(result.value - problem.f_star)
        print(f"  {name:15s} final gap = {gap:.6g}")
        report["aggregation_rows"].append(
            {
                "policy": "polyak_exact",
                "aggregation": name,
                "final_gap": gap,
            }
        )

    # A second independent vmap dimension batches complete optimization runs.
    batch_solve = make_solver(
        problem.objective, problem.oracle, projection=problem.projection,
        step_size=policies["polyak_exact"], num_steps=options.steps,
        num_samples=options.samples,
    )
    starts = x0 + 0.25 * jax.random.normal(
        starts_key, (options.batch,) + x0.shape, dtype=x0.dtype,
    )
    keys = jax.random.split(batch_key, options.batch)
    batched = jax.jit(jax.vmap(batch_solve, in_axes=(0, 0, None)))
    _sync(batched(starts, keys, data))
    start = time.perf_counter()
    result = _sync(batched(starts, keys, data))
    elapsed = time.perf_counter() - start
    gaps = np.asarray(result.best_value - problem.f_star)
    print(f"\nBatched {options.batch} independent runs: {elapsed * 1e3:.4f} ms warm; best gaps {gaps}")
    report["batch"] = {"size": options.batch, "warm_seconds": elapsed, "best_gaps": gaps.tolist()}
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {options.output}")


if __name__ == "__main__":
    main()
