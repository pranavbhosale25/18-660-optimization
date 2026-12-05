"""Host-side reporting helpers; optimization itself stays entirely in JAX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp


def parser(description: str, default_output: str, default_sweeps: int = 300):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    result.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    result.add_argument("--output-dir", type=Path, default=Path(default_output))
    result.add_argument("--sweeps", type=int, default=default_sweeps)
    return result


def configure(args):
    """Call before creating arrays; never changes JAX configuration on import."""
    if args.sweeps < 1:
        raise ValueError("--sweeps must be positive")
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    try:
        device = jax.devices(args.backend)[0]
    except RuntimeError as exc:
        raise RuntimeError(
            f"Requested {args.backend!r} backend is unavailable. Install the matching "
            "JAX runtime/driver, or run with --backend cpu."
        ) from exc
    dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return dtype, device


def timed_solve(solver, initial, data, **kwargs):
    """Separate first compiled invocation from one synchronized warm invocation."""
    compiled = jax.jit(solver)
    start = perf_counter()
    result = compiled(initial, data, **kwargs)
    jax.block_until_ready(result)
    compile_and_first = perf_counter() - start
    start = perf_counter()
    result = compiled(initial, data, **kwargs)
    jax.block_until_ready(result)
    warm = perf_counter() - start
    return result, {"compile_and_first_seconds": compile_and_first,
                    "warm_solve_seconds": warm}


def save_json(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.dpi": 140})
    return plt
