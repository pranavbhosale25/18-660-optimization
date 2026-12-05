"""Exercise 2.1: compare aggregation quality and synchronized CPU runtime."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jaxpsg import aggregation, make_solver, problems, stepsizes


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    factories = {
        "l1": lambda: problems.l1_quadratic(64, dtype=jnp.float64),
        "many": lambda: problems.many_active_max(64, num_pieces=4096, dtype=jnp.float64),
        "l2": lambda: problems.l2_quadratic(64, dtype=jnp.float64),
    }
    records, histories = [], {}
    counts, seeds, steps = [1, 8, 32, 64], [0, 1, 2], 256
    for problem_name, factory in factories.items():
        problem = factory()
        for count in counts:
            for method in ("mean", "minimum_norm"):
                aggregate = (aggregation.mean() if method == "mean"
                             else aggregation.minimum_norm(32))
                solve = make_solver(
                    problem.objective, problem.oracle, projection=problem.projection,
                    step_size=stepsizes.polyak(problem.f_star, max_step=1.0),
                    aggregator=aggregate, num_steps=steps, num_samples=count,
                    record_history=True,
                )
                start = perf_counter()
                jax.block_until_ready(solve(problem.x0, jax.random.key(0), problem.args))
                first_seconds = perf_counter() - start
                for seed in seeds:
                    key = jax.random.key(seed)
                    # Same root key for both methods; warm timings exclude compilation.
                    times = []
                    for _ in range(3):
                        start = perf_counter()
                        result = jax.block_until_ready(solve(problem.x0, key, problem.args))
                        times.append(perf_counter() - start)
                    history = np.asarray(result.history.value - problem.f_star)
                    histories[f"{problem_name}_{count}_{method}_{seed}"] = history
                    records.append({
                        "problem": problem_name, "samples": count, "method": method,
                        "seed": seed, "steps": steps,
                        "first_call_seconds": first_seconds,
                        "warm_seconds": float(np.median(times)),
                        "final_gap": float(result.value - problem.f_star),
                        "best_gap": float(result.best_value - problem.f_star),
                        "average_gap": float(result.average_value - problem.f_star),
                    })
                print(f"{problem_name}, samples={count}, {method}: done", flush=True)
    metadata = {"jax": jax.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "platform": platform.platform(),
                "device": str(jax.devices('cpu')[0]), "dtype": "float64",
                "dimension": 64, "many_pieces": 4096, "inner_steps": 32,
                "seeds": seeds, "sample_counts": counts, "timing_repeats": 3}
    (output_dir / "benchmark.json").write_text(
        json.dumps({"metadata": metadata, "runs": records}, indent=2) + "\n")
    np.savez_compressed(output_dir / "histories.npz", **histories)

    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.8), constrained_layout=True)
    for row, name in enumerate(factories):
        for method, color, label in (("mean", "#087e8b", "Mean"),
                                     ("minimum_norm", "#bd5b26", "Minimum norm")):
            curves = np.array([histories[f"{name}_64_{method}_{seed}"] for seed in seeds])
            axes[row, 0].semilogy(np.arange(1, steps+1),
                                   np.maximum(curves.mean(axis=0), 1e-14),
                                   color=color, label=label)
            gaps, runtimes = [], []
            for count in counts:
                rows = [r for r in records if r["problem"] == name
                        and r["method"] == method and r["samples"] == count]
                gaps.append(np.mean([r["final_gap"] for r in rows]))
                runtimes.append(np.median([r["warm_seconds"] for r in rows]) * 1000)
            axes[row, 1].loglog(counts, np.maximum(gaps, 1e-14), "o-", color=color)
            axes[row, 2].loglog(counts, runtimes, "o-", color=color)
        axes[row, 0].set(title=f"{name}: convergence (64 samples)",
                         xlabel="Iteration", ylabel="Mean objective gap")
        axes[row, 1].set(title=f"{name}: final accuracy", xlabel="Samples m",
                         ylabel="Mean final objective gap", xticks=counts)
        axes[row, 2].set(title=f"{name}: CPU scaling", xlabel="Samples m",
                         ylabel="Warm solve time (ms)", xticks=counts)
        for ax in axes[row]:
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output_dir / "aggregation_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/implementation"))
    options = parser.parse_args()
    with jax.default_device(jax.devices("cpu")[0]):
        run(options.output_dir)
