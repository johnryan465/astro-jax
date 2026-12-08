"""6-DOF spacecraft orbital + attitude dynamics with reaction wheels, magnetorquers,
IGRF-13 geomagnetic field, and gravity-gradient torque (RK4, pure JAX).

Equations of motion (body frame for attitude, ECI for orbit):
    dr/dt       = v
    dv/dt       = -GM_EARTH * r / |r|^3  (+ J2 oblateness if enabled)
    dq/dt       = 0.5 * q (x) [0, omega]                (scalar-first body->ECI quaternion)
    I domega/dt = -omega x (I @ omega + h_wheel) - u_rw + tau_mtq + tau_gg + tau_dist
    dh_wheel/dt = u_rw
    dt_sec/dt   = 1
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from astrojax import math as amath
from astrojax.physics.actuators.magnetorquer import magnetorquer_torque
from astrojax.physics.actuators.reaction_wheel import effective_rw_torque
from astrojax.physics.earth import igrf
from astrojax.state.state import SatelliteState

GM_EARTH = 3.986004418e14  # m^3 / s^2
R_EARTH = 6378137.0  # m, WGS84 equatorial radius
J2_EARTH = 1.08262668e-3  # Earth J2 zonal harmonic


@struct.dataclass
class SpacecraftParams:
    inertia: jnp.ndarray  # (3, 3) full inertia tensor in body frame (kg*m^2)
    inv_inertia: jnp.ndarray  # (3, 3) inverse inertia tensor
    rw_max_torque: float = 1.0e-3  # N*m per axis
    rw_max_momentum: float = 5.0e-3  # N*m*s per axis
    mtq_max_dipole: float = 0.2  # A*m^2 per axis
    epoch_year: float = 2026.0  # decimal year for IGRF evaluation
    gmst0_rad: float = 0.0  # Greenwich Mean Sidereal Time at t_sec = 0 (rad)
    tau_dist: jnp.ndarray = struct.field(default_factory=lambda: jnp.zeros(3))
    gravity_gradient_enabled: bool = struct.field(default=True, pytree_node=False)
    j2_enabled: bool = struct.field(default=True, pytree_node=False)
    igrf_degree: int = struct.field(default=13, pytree_node=False)


def circular_orbit(
    altitude_m: float,
    inclination_rad: float = 0.0,
    raan_rad: float = 0.0,
    true_anomaly_rad: float = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """ECI position (m) and velocity (m/s) for a circular orbit."""
    r_mag = R_EARTH + altitude_m
    v_mag = jnp.sqrt(GM_EARTH / r_mag)
    ca, sa = jnp.cos(true_anomaly_rad), jnp.sin(true_anomaly_rad)
    ci, si = jnp.cos(inclination_rad), jnp.sin(inclination_rad)
    co, so = jnp.cos(raan_rad), jnp.sin(raan_rad)

    # Perifocal position & velocity rotated by R_z(raan) @ R_x(inclination)
    r_orb = jnp.array([r_mag * ca, r_mag * sa, 0.0])
    v_orb = jnp.array([-v_mag * sa, v_mag * ca, 0.0])

    rx = jnp.array([[1.0, 0.0, 0.0], [0.0, ci, -si], [0.0, si, ci]])
    rz = jnp.array([[co, -so, 0.0], [so, co, 0.0], [0.0, 0.0, 1.0]])
    rot = rz @ rx
    return rot @ r_orb, rot @ v_orb


def gravity_acceleration(r: jnp.ndarray, j2_enabled: bool = True) -> jnp.ndarray:
    """Earth gravitational acceleration (m/s^2) in ECI: two-body + optional J2 oblateness."""
    r_norm = jnp.linalg.norm(r)
    r2 = r_norm**2
    r3 = r_norm * r2
    a_2b = -GM_EARTH * r / r3
    if not j2_enabled:
        return a_2b
    z2_r2 = (r[2] ** 2) / r2
    factor = -1.5 * J2_EARTH * GM_EARTH * (R_EARTH**2) / (r_norm**5)
    a_j2 = factor * jnp.stack([
        r[0] * (1.0 - 5.0 * z2_r2),
        r[1] * (1.0 - 5.0 * z2_r2),
        r[2] * (3.0 - 5.0 * z2_r2),
    ])
    return a_2b + a_j2


def gravity_gradient_torque(q: jnp.ndarray, r: jnp.ndarray, inertia: jnp.ndarray) -> jnp.ndarray:
    """Gravity-gradient torque 3*(GM/|r|^3)*(n_b x (I @ n_b)) for full 3x3 inertia tensor."""
    r_norm = jnp.linalg.norm(r)
    n_eci = -r / r_norm
    n_body = amath.quat_rotate_inv(q, n_eci)
    return 3.0 * GM_EARTH / (r_norm**3) * jnp.cross(n_body, inertia @ n_body)


def b_field_body(
    state: SatelliteState,
    params: SpacecraftParams,
    igrf_coeffs: igrf.IGRFCoeffs,
) -> jnp.ndarray:
    """Earth magnetic field vector in the spacecraft body frame (Tesla)."""
    gmst = params.gmst0_rad + igrf.OMEGA_EARTH * state.t_sec
    b_eci = igrf.magnetic_field_eci(
        state.r, params.epoch_year, gmst, igrf_coeffs, degree=params.igrf_degree
    )
    return amath.quat_rotate_inv(state.q, b_eci)


def state_derivative(
    state: SatelliteState,
    u_rw_cmd: jnp.ndarray,
    m_mtq_cmd: jnp.ndarray,
    params: SpacecraftParams,
    igrf_coeffs: igrf.IGRFCoeffs,
) -> SatelliteState:
    """Continuous-time derivative of SatelliteState under reaction-wheel & magnetorquer commands."""
    I = params.inertia
    H_body = I @ state.omega + state.h_wheel
    gyro = -jnp.cross(state.omega, H_body)

    u_rw = effective_rw_torque(u_rw_cmd, state.h_wheel, params.rw_max_torque, params.rw_max_momentum)
    b_body = b_field_body(state, params, igrf_coeffs)
    tau_mtq = magnetorquer_torque(m_mtq_cmd, b_body, params.mtq_max_dipole)
    tau_gg = (
        gravity_gradient_torque(state.q, state.r, I)
        if params.gravity_gradient_enabled
        else jnp.zeros(3)
    )

    omega_dot = params.inv_inertia @ (gyro - u_rw + tau_mtq + tau_gg + params.tau_dist)
    q_dot = amath.quat_derivative(state.q, state.omega)
    v_dot = gravity_acceleration(state.r, j2_enabled=params.j2_enabled)
    return SatelliteState(
        q=q_dot,
        omega=omega_dot,
        h_wheel=u_rw,
        r=state.v,
        v=v_dot,
        t_sec=jnp.ones_like(state.t_sec),
    )


def rk4_step(
    state: SatelliteState,
    u_rw_cmd: jnp.ndarray,
    m_mtq_cmd: jnp.ndarray,
    params: SpacecraftParams,
    igrf_coeffs: igrf.IGRFCoeffs,
    dt: float,
) -> SatelliteState:
    """One fixed-step RK4 integration step of duration `dt` (seconds)."""
    def add(a: SatelliteState, b: SatelliteState, scale: float) -> SatelliteState:
        return jax.tree.map(lambda x, y: x + scale * y, a, b)

    k1 = state_derivative(state, u_rw_cmd, m_mtq_cmd, params, igrf_coeffs)
    k2 = state_derivative(add(state, k1, 0.5 * dt), u_rw_cmd, m_mtq_cmd, params, igrf_coeffs)
    k3 = state_derivative(add(state, k2, 0.5 * dt), u_rw_cmd, m_mtq_cmd, params, igrf_coeffs)
    k4 = state_derivative(add(state, k3, dt), u_rw_cmd, m_mtq_cmd, params, igrf_coeffs)
    inc = jax.tree.map(lambda a, b, c, d: (a + 2.0 * b + 2.0 * c + d) / 6.0, k1, k2, k3, k4)
    nxt = add(state, inc, dt)
    return nxt.replace(
        q=amath.quat_normalize(nxt.q),
        h_wheel=jnp.clip(nxt.h_wheel, -params.rw_max_momentum, params.rw_max_momentum),
    )


def propagate_step(
    state: SatelliteState,
    u_rw_cmd: jnp.ndarray,
    m_mtq_cmd: jnp.ndarray,
    params: SpacecraftParams,
    igrf_coeffs: igrf.IGRFCoeffs,
    dt_ctrl: float,
    substeps: int = 5,
) -> SatelliteState:
    """Propagate one control interval `dt_ctrl` using `substeps` RK4 physics substeps."""
    dt_sim = dt_ctrl / substeps

    def body(s: SatelliteState, _):
        return rk4_step(s, u_rw_cmd, m_mtq_cmd, params, igrf_coeffs, dt_sim), None

    nxt, _ = jax.lax.scan(body, state, xs=None, length=substeps)
    return nxt
