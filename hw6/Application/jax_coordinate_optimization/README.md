# Coordinate-optimization applications

This directory is the student scaffold for the two coordinate-optimization
applications. The separate assignment document is authoritative for the
mathematical models, required experiments, and submission requirements. This
README explains only how the code is organized and run.

## What you edit

Search the source tree for the exact phrase `STUDENT TODO`. The required work
is contained in four functions:

1. `objective_tree()` in `examples/inverter_dispatch.py`
2. `make_solver()` in `examples/inverter_dispatch.py`
3. `objective_tree()` in `examples/sparse_routing.py`
4. `make_solver()` in `examples/sparse_routing.py`

The two `make_problem()` functions supply deterministic numerical inputs. The
two `run()` functions supply initialization, execution, regularization sweeps,
reporting, and plots. The `jaxcd` package supplies the coordinate-optimization
algorithm and its objective, block, optimizer, and operator interfaces.

Each TODO contains the detailed parameter and data layouts, expected output,
dtype requirements, and JAX-transformation requirements. The common
`make_solver()` assembly remains in place; students fill only the
application-specific coordinate update, proximal configuration, and reporting
regularizer. The incomplete scaffold imports normally and raises a clear
`NotImplementedError` when execution reaches unfinished work.

## Installation

Python 3.10 or newer is required. Python 3.12 is recommended.

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[examples,test]"
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[examples,test]"
```

These commands install the standard JAX CPU package. For NVIDIA GPU execution,
install the JAX build appropriate for the machine by following the official
[JAX installation instructions](https://docs.jax.dev/en/latest/installation.html)
before installing this project.

## Running the checks

From this directory, with the environment activated, run:

```text
python -m pytest -q
```

The public checks cover interfaces, array shapes, dtypes, JAX compatibility,
and basic feasibility. They do not establish that an arbitrary implementation
matches the intended mathematical model; additional semantic validation may be
performed separately.

Before the TODOs are implemented, checks that reach them are expected to stop
with `NotImplementedError`.

## Running the applications

Run both applications from this directory:

```text
python -m examples.inverter_dispatch --dtype float64 --backend cpu
python -m examples.sparse_routing --dtype float64 --backend cpu
```

Each command prints a JSON report and writes a report, raw arrays, and a PNG
plot under its default `results/` subdirectory. Use `--output-dir PATH` to
choose another location, `--sweeps N` to change the number of complete
coordinate sweeps, and `--dtype float32` to use 32-bit arithmetic.

To request an available JAX GPU, replace `--backend cpu` with
`--backend gpu`. The program fails clearly if that backend is unavailable.
For the complete command-line interface, run:

```text
python -m examples.inverter_dispatch --help
python -m examples.sparse_routing --help
```

## Code structure

- `examples/inverter_dispatch.py` contains the inverter data, student model,
  supplied driver, and reporting code.
- `examples/sparse_routing.py` contains the routing data, student model,
  supplied driver, and reporting code.
- `examples/_common.py` contains shared command-line, timing, plotting, and
  serialization utilities.
- `jaxcd/` is the supplied coordinate-optimization library.
- `tests/` contains public interface and smoke checks for the two applications.
