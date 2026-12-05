"""Reproduce every submitted experiment, figure, and numerical check.

Run from any directory using the Python environment prepared in README.md.
"""

from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
environment = dict(os.environ)
environment.setdefault("MPLCONFIGDIR", str(ROOT / "tmp/matplotlib"))


def run(arguments, directory=ROOT, log=None):
    print("Running:", " ".join(arguments), flush=True)
    if log:
        destination = ROOT / log
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w") as stream:
            subprocess.run([PYTHON, *arguments], cwd=directory, env=environment,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run([PYTHON, *arguments], cwd=directory, env=environment, check=True)


if __name__ == "__main__":
    implementation = ROOT / "Implementation/projected_subgradient_jax"
    application = ROOT / "Application/jax_coordinate_optimization"
    run(["-m", "pytest", "-q"], implementation, "results/implementation/tests.txt")
    run(["-m", "pytest", "-q"], application, "results/application_tests.txt")
    for name, options in (("l1", ["--all-policies"]),
                          ("many", ["--pieces", "4096", "--samples", "64"]),
                          ("l2", [])):
        run(["examples/demo.py", "--backend", "cpu", "--dtype", "float64",
             "--problem", name, *options, "--output",
             str(ROOT / f"results/implementation/demo_{name}.json")],
            implementation, f"results/implementation/demo_{name}.txt")
    # Run numerical jobs sequentially to avoid competing for CPU during timings.
    run(["scripts/benchmark_subgradients.py"], log="results/implementation/benchmark.txt")
    for name, folder in (("inverter_dispatch", "inverter"), ("sparse_routing", "routing")):
        run(["-m", f"examples.{name}", "--dtype", "float64", "--backend", "cpu",
             "--output-dir", str(ROOT / "results" / folder)], application)
    run(["scripts/graph_recovery.py"], log="results/graph/run.txt")
    run(["scripts/validate_solutions.py"])
    run(["scripts/summarize_results.py"])
