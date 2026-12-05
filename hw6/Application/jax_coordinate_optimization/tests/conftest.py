"""Precision is enabled by the application, never by importing the package."""

import jax


# Permit the public checks to construct both float32 and float64 inputs. This
# is test configuration only; the application CLI configures its chosen mode.
jax.config.update("jax_enable_x64", True)
