# JAX Projected Subgradient Exercise

This directory is the student scaffold for the projected-subgradient
implementation exercise. The separate assignment PDF is the authoritative
source for the mathematical problem, required experiments, and submission
requirements. This README only explains how the code is organized and run.

## What you edit

Search the source tree for the exact phrase `STUDENT TODO`. There are five
required edit regions:

1. `l1` in `src/jaxpsg/oracles.py`
2. the inner oracle returned by `max_affine` in
   `src/jaxpsg/oracles.py`
3. `_combine` in `src/jaxpsg/aggregation.py`
4. the inner `iteration` function used by `minimum_norm` in
   `src/jaxpsg/aggregation.py`
5. the inner projection returned by `l2_ball` in
   `src/jaxpsg/projections.py`

Each TODO has a detailed docstring describing its arguments, return value,
array shapes, dtypes, edge cases, and JAX transformation requirements. The
listed files are the recommended edit locations; you may reorganize your own
submission if you preserve the public interfaces.

The incomplete scaffold imports normally. A code path that reaches an
unfinished region raises `NotImplementedError` until that TODO is completed.

## Installation

Python 3.11 or newer is required. Python 3.12 is the tested version recorded in
`requirements-cpu-tested.txt`.

On Windows PowerShell:

Ensure that `py --version` reports Python 3.11 or newer, then run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

The commands above install the standard JAX CPU package. For GPU execution,
install the JAX build appropriate for your operating system and accelerator by
following the official [JAX installation
instructions](https://docs.jax.dev/en/latest/installation.html). Accelerator
support differs by platform, so there is intentionally no single GPU install
command in this project. Install the appropriate JAX build before the editable
install; this package deliberately does not select a CUDA build.

The commands above use the dependency ranges declared by the package. If you
need to reproduce the tested CPU environment exactly, create and activate a
fresh environment as above, and then run:

```text
python -m pip install -r requirements-cpu-tested.txt
python -m pip install -e . --no-deps
```

That optional pinned installation includes the test dependencies. It is a CPU
environment and should not be combined with an accelerator-specific JAX
installation.

## Running the tests

From this directory, with the environment activated, run:

```text
python -m pytest -q
```

You can also work through the relevant test files one at a time:

```text
python -m pytest -q tests/test_oracles.py
python -m pytest -q tests/test_aggregation.py
python -m pytest -q tests/test_projections.py
```

Before the TODOs are implemented, tests that reach them are expected to stop
with the corresponding `NotImplementedError`. Tests also exercise both
`float32` and `float64`, compilation, vectorization, differentiation,
reproducible PRNG use, and important boundary cases.

## Running the examples

After completing the TODOs, run the main CPU example with:

```text
python examples/demo.py --backend cpu --dtype float64 --problem l1 --all-policies
```

The example with many simultaneously active affine pieces is:

```text
python examples/demo.py --backend cpu --dtype float64 --problem many --pieces 4096 --samples 64
```

To exercise the Euclidean-ball projection directly, run:

```text
python examples/demo.py --backend cpu --dtype float64 --problem l2
```

The differentiation example is:

```text
python examples/differentiate.py --backend cpu --dtype float64
```

To request a GPU, replace `--backend cpu` with `--backend gpu`. The program
checks the selected backend and fails clearly if no usable JAX GPU device is
available. Use `--dtype float32` or `--dtype float64` to choose precision.

For the complete list of controls and defaults, run:

```text
python examples/demo.py --help
python examples/differentiate.py --help
```

The demo accepts `--output PATH` when you want to write its result records to
a JSON file. For example:

```text
python examples/demo.py --backend cpu --problem l2 --output results/demo.json
```

It does not write a result file unless you request one.

## Code structure

- `src/jaxpsg/oracles.py` contains same-point subgradient samplers.
- `src/jaxpsg/aggregation.py` contains policies that combine a leading sample
  axis into one direction.
- `src/jaxpsg/projections.py` contains projection factories and reusable
  projection utilities.
- `src/jaxpsg/solver.py` supplies the optimization loop, PRNG-key splitting,
  vectorized subgradient sampling, optional history, and batched solves.
- `src/jaxpsg/stepsizes.py` contains the supplied step-size policies.
- `src/jaxpsg/problems.py` constructs the supplied demonstration problems.
- `src/jaxpsg/runtime.py` validates backend and precision selections before
  examples execute.
- `examples/` contains runnable command-line programs.
- `tests/` contains public behavioral checks.

At each solver iteration, the supplied solver samples several subgradients at
the current point, passes those samples to an aggregation policy, applies the
selected step-size rule, and then applies the configured projection. The
solver handles PRNG-key splitting and uses `jax.vmap` to obtain independent
samples. Students do not need to rewrite that execution machinery.

Decision variables and sampled directions are JAX arrays, not arbitrary
PyTrees. Their shapes may be scalar, vector, matrix, or higher-rank depending
on the problem. Optional problem arguments and policy parameters may be
PyTrees, and the supplied examples normally use mapping-like PyTrees. Read the
TODO docstring at each edit site for its exact local contract.
