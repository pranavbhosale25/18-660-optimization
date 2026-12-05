"""Precision/device behavior, including preservation of integer/key leaves."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsg.runtime import configure


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_runtime_casts_floats_and_preserves_keys(dtype):
    runtime = configure(dtype=dtype, backend="cpu")
    tree = runtime.put({"x": np.array([1., 2.]), "index": jnp.array([1, 2]),
                        "key": jax.random.key(0), "optional": None})
    assert str(tree["x"].dtype) == dtype
    assert jnp.issubdtype(tree["index"].dtype, jnp.integer)
    assert jax.dtypes.issubdtype(tree["key"].dtype, jax.dtypes.prng_key)
    assert all(device.platform == "cpu" for device in tree["x"].devices())
    assert tree["optional"] is None


def test_both_precisions_coexist():
    high = configure("float64", "cpu")
    low = configure("float32", "cpu")
    assert jax.config.x64_enabled
    assert high.put(np.array([1.])).dtype == jnp.float64
    assert low.put(np.array([1.])).dtype == jnp.float32


@pytest.mark.parametrize("kwargs", [{"dtype": "float16"}, {"backend": "invalid"},
                                     {"backend": "cpu", "device_index": -1}])
def test_bad_configuration_errors(kwargs):
    with pytest.raises(ValueError):
        configure(**kwargs)
