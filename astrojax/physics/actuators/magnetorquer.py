"""3-axis magnetorquer actuator model: tau = m x B."""

from __future__ import annotations

import jax.numpy as jnp


def magnetorquer_torque(
    m_cmd: jnp.ndarray,
    b_body_tesla: jnp.ndarray,
    max_dipole: float,
) -> jnp.ndarray:
    """Compute external body-frame magnetic torque (N*m) from dipole command (A*m^2) and B_body (T)."""
    m = jnp.clip(m_cmd, -max_dipole, max_dipole)
    return jnp.cross(m, b_body_tesla)
