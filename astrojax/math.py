"""Quaternion and 3D rotation utilities for astro-jax.

Convention throughout astro-jax:
  - Unit quaternions are scalar-first: q = [w, x, y, z].
  - Attitude quaternion q maps body-frame vectors to inertial (ECI) frame:
      v_inertial = quat_rotate(q, v_body)     = q * [0, v_body] * conj(q)
      v_body     = quat_rotate_inv(q, v_eci)  = conj(q) * [0, v_eci] * q
  - Kinematics with body-frame angular velocity omega:
      q_dot = 0.5 * quat_mul(q, [0, omega_x, omega_y, omega_z])
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def quat_identity() -> jnp.ndarray:
    return jnp.array([1.0, 0.0, 0.0, 0.0])


def quat_mul(q1: jnp.ndarray, q2: jnp.ndarray) -> jnp.ndarray:
    """Hamilton product for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return jnp.stack([w, x, y, z], axis=-1)


def quat_conj(q: jnp.ndarray) -> jnp.ndarray:
    """Quaternion conjugate [w, -x, -y, -z]."""
    return jnp.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_normalize(q: jnp.ndarray) -> jnp.ndarray:
    norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q / jnp.maximum(norm, 1e-12)


def quat_rotate(q: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Rotate 3-vector v by unit quaternion q (body -> inertial): q * [0, v] * conj(q)."""
    zeros = jnp.zeros_like(v[..., :1])
    v_quat = jnp.concatenate([zeros, v], axis=-1)
    return quat_mul(quat_mul(q, v_quat), quat_conj(q))[..., 1:]


def quat_rotate_inv(q: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Inverse-rotate 3-vector v by unit quaternion q (inertial -> body): conj(q) * [0, v] * q."""
    return quat_rotate(quat_conj(q), v)


def quat_derivative(q: jnp.ndarray, omega_body: jnp.ndarray) -> jnp.ndarray:
    """Time derivative dq/dt = 0.5 * q * [0, omega_body] for body-frame angular rate omega_body."""
    zeros = jnp.zeros_like(omega_body[..., :1])
    omega_quat = jnp.concatenate([zeros, omega_body], axis=-1)
    return 0.5 * quat_mul(q, omega_quat)


def quat_error(q_target: jnp.ndarray, q: jnp.ndarray) -> jnp.ndarray:
    """Sign-canonicalized body-frame error quaternion q_err = conj(q_target) * q with w >= 0."""
    q_err = quat_mul(quat_conj(q_target), q)
    sign = jnp.where(q_err[..., 0:1] < 0.0, -1.0, 1.0)
    return q_err * sign


def quat_angle_between(q1: jnp.ndarray, q2: jnp.ndarray) -> jnp.ndarray:
    """Shortest rotation angle (rad) in [0, pi] between two unit quaternions."""
    dot = jnp.clip(jnp.abs(jnp.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return 2.0 * jnp.arccos(dot)


def quat_from_axis_angle(axis: jnp.ndarray, angle_rad: jnp.ndarray | float) -> jnp.ndarray:
    """Construct unit quaternion [cos(a/2), sin(a/2) * axis_hat]."""
    axis_hat = axis / jnp.maximum(jnp.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    half = 0.5 * angle_rad
    w = jnp.cos(half)
    xyz = jnp.sin(half) * axis_hat
    return jnp.concatenate([jnp.atleast_1d(w), xyz], axis=-1)


def quat_random(rng: jax.Array) -> jnp.ndarray:
    """Uniform random unit quaternion on SO(3)."""
    return quat_normalize(jax.random.normal(rng, (4,)))


def vector_angle_between(u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Angle (rad) in [0, pi] between two 3-vectors."""
    u_hat = u / jnp.maximum(jnp.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    v_hat = v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    return jnp.arccos(jnp.clip(jnp.sum(u_hat * v_hat, axis=-1), -1.0, 1.0))
