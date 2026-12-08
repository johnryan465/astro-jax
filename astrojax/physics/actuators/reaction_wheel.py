"""Reaction-wheel actuator model with per-axis torque and momentum saturation."""

from __future__ import annotations

import jax.numpy as jnp


def effective_rw_torque(
    u_cmd: jnp.ndarray,
    h_wheel: jnp.ndarray,
    max_torque: float,
    max_momentum: float,
) -> jnp.ndarray:
    """Compute realizable 3-axis wheel torque (N*m) accounting for torque and momentum limits.

    When a wheel axis has reached +/- max_momentum, any torque pushing further into
    saturation is physically unavailable and clamped to zero, while desaturating torque
    in the opposite direction remains available.
    """
    u = jnp.clip(u_cmd, -max_torque, max_torque)
    sat_pos = (h_wheel >= max_momentum) & (u > 0.0)
    sat_neg = (h_wheel <= -max_momentum) & (u < 0.0)
    return jnp.where(sat_pos | sat_neg, 0.0, u)
