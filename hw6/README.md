# Homework 6 - 18-660 Optimization

Completed exercises: **1.1, 2.1, 3.1, and 3.2**. The original `STUDENT TODO`
comments are preserved above the completed code. Exercise 2.2 is outside this submission.

- Combined write-up: `output/pdf/Homework_6.pdf`
- Editable LaTeX source: `Homework_6.tex`
- Numerical results, plots, and run records: `results/`
- Submission archive: `Optimization_HW6_Submission.zip`

## Install

Tested on macOS ARM64 with Python 3.14.3, JAX 0.12.1, and CPU float64.
Use Python 3.11 or newer for the dependency ranges in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e Implementation/projected_subgradient_jax -e Application/jax_coordinate_optimization
```

`requirements-tested.txt` records the exact environment used for the submitted
results. Those versions were tested with Python 3.14.3; use the unpinned ranges
above when using an older Python release. The starter's separate
`Implementation/projected_subgradient_jax/requirements-cpu-tested.txt` is the
instructor's original environment, not the environment used for these results.

## Reproduce everything

From this directory, after installation:

```bash
python scripts/reproduce.py
```

This runs the tests, all three required demos, the aggregation benchmark,
both applications, all 140 SDP graph trials, and the independent validation.
It writes into `results/`. It does not require a GPU. Timing results depend
on the machine and load. The PDF is already included; rebuilding it is separate.

## Run individual parts

Implementation, from `Implementation/projected_subgradient_jax`:

```bash
python -m pytest -q
python examples/demo.py --backend cpu --dtype float64 --problem l1 --all-policies
python examples/demo.py --backend cpu --dtype float64 --problem many --pieces 4096 --samples 64
python examples/demo.py --backend cpu --dtype float64 --problem l2
```

Applications, from `Application/jax_coordinate_optimization`:

```bash
python -m pytest -q
python -m examples.inverter_dispatch --dtype float64 --backend cpu --output-dir ../../results/inverter
python -m examples.sparse_routing --dtype float64 --backend cpu --output-dir ../../results/routing
```

Additional experiments and validation, from the submission root:

```bash
python scripts/benchmark_subgradients.py
python scripts/graph_recovery.py
python scripts/validate_solutions.py
```

- Aggregation: 256 iterations, dimension 64, sample counts 1, 8, 32, 64,
  seeds 0, 1, 2, both methods, and 4096 affine pieces for `many`.
  Both methods use the same PRNG keys and exact-Polyak step rule.
  Warm timings are medians of three synchronized solves after compilation.
- Graphs: n = 80, 160; b = 1; a = 3,...,9; ten independent trials per setting;
  root seed 6606. CVXPY/SCS solves the SDP with tolerance 1e-5.
- Validation enumerates all 16 theory payoff tables and compares the application
  objectives, gradients, feasible solutions, and regularization paths against
  independent CVXPY/Clarabel solutions.

## Rebuild the PDF and ZIP

With [Tectonic](https://tectonic-typesetting.github.io/) installed, from this directory:

```bash
tectonic Homework_6.tex --outdir output/pdf
python scripts/package_submission.py
```

Alternatively use `latexmk -pdf -outdir=output/pdf Homework_6.tex` with a standard
LaTeX installation. The ZIP excludes environments, caches, and itself, and
includes the code, assignment, LaTeX source, PDF, figures, raw results, and commands.

AI assistance is disclosed at the end of the combined write-up.
