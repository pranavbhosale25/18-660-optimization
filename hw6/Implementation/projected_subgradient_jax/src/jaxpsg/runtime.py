"""Explicit host-side dtype and device selection; no global changes on import."""
from __future__ import annotations

from dataclasses import dataclass
import numbers
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Runtime:
    dtype: Any
    device: Any

    def put(self, tree):
        """Place a PyTree on this device, casting floating leaves to this dtype.

        Integer, boolean, and typed PRNG-key leaves retain their dtypes. Call
        this for x0, problem args, dynamic parameters and keys before a solve.
        """
        def place(leaf):
            if hasattr(leaf, "dtype") or isinstance(leaf, numbers.Number):
                array = jnp.asarray(leaf)
                if jnp.issubdtype(array.dtype, jnp.floating):
                    array = array.astype(self.dtype)
                return jax.device_put(array, self.device)
            return leaf
        return jax.tree_util.tree_map(place, tree)

    def describe(self):
        return {"jax_version": jax.__version__, "backend": self.device.platform,
                "device": str(self.device), "dtype": str(jnp.dtype(self.dtype)),
                "x64_enabled": bool(jax.config.x64_enabled)}


def configure(dtype="float32", backend="auto", *, device_index=0) -> Runtime:
    """Choose dtype/device before creating problem arrays or compiling solvers.

    float64 explicitly enables JAX's process-wide x64 flag. float32 selects
    explicit float32 arrays but does not disable x64, so both precisions can
    safely coexist. For process-level CPU selection, set JAX_PLATFORMS=cpu
    before importing JAX. An explicit unavailable GPU request raises; it never
    silently benchmarks a CPU instead.
    """
    aliases = {"32": "float32", "64": "float64", "f32": "float32", "f64": "float64"}
    dtype = jnp.dtype(aliases.get(str(dtype), dtype))
    if dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("dtype must be float32 or float64")
    if dtype == jnp.dtype("float64"):
        jax.config.update("jax_enable_x64", True)
    if backend not in ("auto", "cpu", "gpu", "tpu"):
        raise ValueError("backend must be auto, cpu, gpu, or tpu")
    try:
        devices = jax.devices() if backend == "auto" else jax.devices(backend)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Requested backend {backend!r} is unavailable. Install the matching "
            "JAX accelerator build and driver, or explicitly select backend='cpu'."
        ) from exc
    if not isinstance(device_index, int) or not 0 <= device_index < len(devices):
        raise ValueError(f"device_index must be between 0 and {len(devices)-1}")
    return Runtime(dtype.type, devices[device_index])
