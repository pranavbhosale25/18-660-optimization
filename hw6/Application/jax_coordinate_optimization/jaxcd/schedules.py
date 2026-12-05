"""Learning-rate factories; arbitrary ``schedule(context, state)`` also works."""

from __future__ import annotations

import jax.numpy as jnp


def constant(rate):
    """Return a constant scalar rate, preserving the objective's float dtype."""
    def schedule(context, state):
        del state
        return jnp.asarray(rate, dtype=context.value.dtype)
    return schedule


def inverse_time(initial, decay):
    """``initial / (1 + decay * global_update_count)``.

    The count is the number of individual block updates, not the sweep count.
    Use ``context.sweep`` or a block's state count in a custom schedule when
    that is the desired clock.  Nonnegative decay is required.
    """
    def schedule(context, state):
        del state
        dtype = context.value.dtype
        step = context.step.astype(dtype)
        return jnp.asarray(initial, dtype) / (1 + jnp.asarray(decay, dtype) * step)
    return schedule


def cosine(initial, total_steps: int, min_ratio=0.0):
    """Cosine decay over global updates, held at its floor after the horizon."""
    if total_steps <= 0:
        raise ValueError("total_steps must be a positive integer.")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be in [0, 1].")

    def schedule(context, state):
        del state
        dtype = context.value.dtype
        fraction = jnp.clip(context.step.astype(dtype) / total_steps, 0, 1)
        cosine_value = (1 + jnp.cos(jnp.asarray(jnp.pi, dtype) * fraction)) / 2
        factor = min_ratio + (1 - min_ratio) * cosine_value
        return jnp.asarray(initial, dtype) * factor
    return schedule


__all__ = ["constant", "inverse_time", "cosine"]
