"""Exercise 3.2: balanced stochastic-block graphs and SDP label recovery.

Run from the submission root: python scripts/graph_recovery.py
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_graph(n, a, b, rng):
    """Only the generator and evaluation code know the hidden labels."""
    if n % 2 or not (0 < b < a) or a * np.log(n) / n > 1:
        raise ValueError("Need even n, 0 < b < a, and valid edge probabilities")
    labels = rng.permutation(np.repeat([-1, 1], n // 2))
    probabilities = np.where(labels[:, None] == labels[None, :], a, b)
    probabilities = probabilities * np.log(n) / n
    upper = np.triu(rng.random((n, n)) < probabilities, k=1)
    return (upper | upper.T).astype(float), labels


def recover_labels(adjacency):
    """Solve the stated SDP using A alone, then round its leading eigenvector."""
    A = np.asarray(adjacency, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or n % 2 or not np.allclose(A, A.T):
        raise ValueError("Expected a symmetric adjacency matrix of even order")
    X = cp.Variable((n, n), symmetric=True)
    problem = cp.Problem(cp.Maximize(cp.trace(A @ X)),
                         [X >> 0, cp.diag(X) == 1, X @ np.ones(n) == 0])
    start = perf_counter()
    problem.solve(solver=cp.SCS, eps=1e-5, max_iters=50000, verbose=False)
    elapsed = perf_counter() - start
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or X.value is None:
        raise RuntimeError(f"SDP failed: {problem.status}")
    matrix = (X.value + X.value.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # A rank-one optimum is y y^T. Sorting also enforces exactly balanced labels.
    order = np.argsort(eigenvectors[:, -1], kind="stable")
    recovered = -np.ones(n, dtype=int)
    recovered[order[n // 2:]] = 1
    diagnostics = {
        "status": problem.status, "objective": float(problem.value),
        "seconds": elapsed, "iterations": int(problem.solver_stats.num_iters),
        "min_eigenvalue": float(eigenvalues[0]),
        "diagonal_error_inf": float(np.max(np.abs(np.diag(matrix) - 1))),
        "balance_error_inf": float(np.max(np.abs(matrix @ np.ones(n)))),
        "leading_eigenvalue": float(eigenvalues[-1]),
        "second_eigenvalue": float(eigenvalues[-2]),
    }
    if (diagnostics["min_eigenvalue"] < -1e-3
            or diagnostics["diagonal_error_inf"] > 1e-3
            or diagnostics["balance_error_inf"] > 1e-3):
        raise RuntimeError(f"SDP feasibility residual is too large: {diagnostics}")
    return recovered, diagnostics


def run(output_dir, trials=10, seed=6606):
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = [(n, a, trial) for n in (80, 160)
                for a in range(3, 10) for trial in range(trials)]
    # Each trial gets its own independent random stream, across all settings.
    streams = np.random.SeedSequence(seed).spawn(len(settings))
    records, arrays = [], {}
    for (n, a, trial), stream in zip(settings, streams):
        A, hidden = generate_graph(n, a, 1, np.random.default_rng(stream))
        recovered, diagnostics = recover_labels(A)
        exact = bool(np.array_equal(recovered, hidden)
                     or np.array_equal(-recovered, hidden))
        errors = int(np.count_nonzero(recovered != hidden))
        record = {"n": n, "a": a, "b": 1, "trial": trial,
                  "exact": exact, "label_errors_up_to_sign": min(errors, n-errors),
                  **diagnostics}
        records.append(record)
        name = f"n{n}_a{a}_trial{trial}"
        arrays[name + "_adjacency"] = A.astype(np.uint8)
        arrays[name + "_hidden"] = hidden.astype(np.int8)
        arrays[name + "_recovered"] = recovered.astype(np.int8)
        # Checkpoint results so a long run retains every finished solve.
        (output_dir / "trials.json").write_text(json.dumps(records, indent=2) + "\n")
        print(f"n={n}, a={a}, trial={trial}: exact={exact}, "
              f"{diagnostics['seconds']:.2f}s", flush=True)
    np.savez_compressed(output_dir / "graphs_and_labels.npz", **arrays)
    summary = []
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    for n, marker in ((80, "o"), (160, "s")):
        fractions = []
        for a in range(3, 10):
            rows = [r for r in records if r["n"] == n and r["a"] == a]
            successes = sum(r["exact"] for r in rows)
            fractions.append(successes / trials)
            summary.append({"n": n, "a": a, "b": 1,
                            "successes": successes, "trials": trials,
                            "fraction": successes / trials})
        ax.plot(range(3, 10), fractions, marker=marker, label=f"n = {n}")
    ax.set(xlabel="Within-group parameter a (b = 1)",
           ylabel="Fraction with exact partition recovery", ylim=(-.04, 1.04),
           xticks=range(3, 10), yticks=np.linspace(0, 1, 6))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(output_dir / "exact_recovery.png", dpi=200)
    plt.close(fig)
    report = {"seed": seed, "trials_per_setting": trials, "solver": "SCS",
              "eps": 1e-5, "max_iters": 50000, "cvxpy_version": cp.__version__,
              "summary": summary}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/graph"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=6606)
    options = parser.parse_args()
    if options.trials < 1:
        parser.error("--trials must be positive")
    run(options.output_dir, options.trials, options.seed)
