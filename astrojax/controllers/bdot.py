"""Classical B-dot magnetorquer detumbling controller (baseline from simulation.tex & experiments.tex).

Physics sign check:
  For a slowly varying inertial magnetic field, dB_body/dt ≈ -omega x B_body.
  The B-dot control law commands magnetic dipole m = -k * dB_body/dt = +k * (omega x B_body).
  The resulting external torque is:
      tau = m x B_body = k * (omega x B_body) x B_body = k * ((omega . B) B - |B|^2 omega)
  so rotational kinetic energy satisfies:
      omega . tau = -k * |omega x B_body|^2 <= 0   (strictly dissipative for all k > 0).
"""

from __future__ import annotations

import jax.numpy as jnp


def bdot_from_omega(
    b_body_tesla: jnp.ndarray,
    omega_body: jnp.ndarray,
    max_dipole: float = 0.2,
    gain: float = 5.0e-2,
) -> jnp.ndarray:
    """Rate-aided B-dot dipole command m = clip(k * (omega x B) / |B|^2, -m_max, m_max).

    Dividing by |B|^2 normalizes the torque authority across varying geomagnetic latitudes,
    or use a large gain for bang-bang B-dot detumbling.
    """
    b_sq = jnp.maximum(jnp.sum(b_body_tesla**2), 1e-18)
    m = gain * jnp.cross(omega_body, b_body_tesla) / b_sq
    return jnp.clip(m, -max_dipole, max_dipole)


def bdot_from_measurements(
    b_body_curr: jnp.ndarray,
    b_body_prev: jnp.ndarray,
    dt: float,
    max_dipole: float = 0.2,
    gain: float = 5.0e4,
) -> jnp.ndarray:
    """Pure magnetometer B-dot dipole command m = clip(-k * (B_t - B_{t-1}) / dt, -m_max, m_max).

    Requires only magnetometer measurements (no gyro), matching OPS-SAT safe-mode hardware.
    """
    b_dot = (b_body_curr - b_body_prev) / dt
    return jnp.clip(-gain * b_dot, -max_dipole, max_dipole)
