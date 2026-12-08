"""Physics validation tests for 6-DOF spacecraft dynamics, actuators, and B-dot detumbling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from astrojax import math as amath
from astrojax import opssat
from astrojax.controllers import bdot
from astrojax.physics import dynamics as dyn
from astrojax.physics.actuators import effective_rw_torque, magnetorquer_torque
from astrojax.physics.earth import igrf
from astrojax.state import SatelliteState


def test_quaternion_identities_and_rotations():
    q = amath.quat_random(jax.random.PRNGKey(0))
    assert jnp.allclose(amath.quat_mul(q, amath.quat_conj(q)), amath.quat_identity(), atol=1e-6)
    v = jnp.array([1.2, -0.5, 0.8])
    v_back = amath.quat_rotate_inv(q, amath.quat_rotate(q, v))
    assert jnp.allclose(v_back, v, atol=1e-5)
    assert float(amath.quat_angle_between(q, q)) < 1e-5
    assert float(amath.quat_angle_between(q, -q)) < 1e-5


def test_inertial_angular_momentum_conserved_with_full_nondiagonal_inertia():
    """Torque-free rigid body + reaction wheel momentum H_eci = R(q)(I omega + h_w) is conserved."""
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params(gravity_gradient_enabled=False, j2_enabled=False)
    r0, v0 = dyn.circular_orbit(opssat.OPSSAT_ALTITUDE_M, opssat.OPSSAT_INCLINATION_RAD)
    state = SatelliteState(
        q=amath.quat_normalize(jnp.array([0.9, 0.2, -0.3, 0.1])),
        omega=jnp.array([0.25, -0.15, 0.3]),
        h_wheel=jnp.array([0.001, -0.002, 0.0005]),
        r=r0,
        v=v0,
        t_sec=jnp.array(0.0),
    )
    h0_eci = amath.quat_rotate(state.q, params.inertia @ state.omega + state.h_wheel)

    def body(s, _):
        return dyn.rk4_step(s, jnp.zeros(3), jnp.zeros(3), params, coeffs, dt=0.05), None

    final_state, _ = jax.lax.scan(body, state, xs=None, length=400)
    h1_eci = amath.quat_rotate(final_state.q, params.inertia @ final_state.omega + final_state.h_wheel)
    assert jnp.allclose(h0_eci, h1_eci, atol=1e-5)


def test_attitude_dynamics_matches_independent_scipy_dop853():
    """Cross-check full 3x3 inertia + reaction wheel RK4 against standalone SciPy DOP853."""
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params(gravity_gradient_enabled=False, j2_enabled=False)
    I_np = np.asarray(params.inertia, dtype=np.float64)
    I_inv_np = np.linalg.inv(I_np)
    u_np = np.array([4e-4, -3e-4, 2e-4], dtype=np.float64)

    q0 = np.array([0.95, 0.1, -0.2, 0.15], dtype=np.float64)
    q0 /= np.linalg.norm(q0)
    om0 = np.array([0.15, -0.1, 0.2], dtype=np.float64)
    h0 = np.array([0.0005, -0.001, 0.0002], dtype=np.float64)

    def quat_mul_np(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    def ode(t, y):
        q, om, h = y[:4], y[4:7], y[7:10]
        q_dot = 0.5 * quat_mul_np(q, np.array([0.0, om[0], om[1], om[2]]))
        om_dot = I_inv_np @ (-np.cross(om, I_np @ om + h) - u_np)
        return np.concatenate([q_dot, om_dot, u_np])

    T = 5.0
    dt = 0.05
    n_steps = int(T / dt)
    sol = solve_ivp(ode, (0.0, T), np.concatenate([q0, om0, h0]), method="DOP853", rtol=1e-11, atol=1e-13)
    q_ref = sol.y[:4, -1]
    q_ref /= np.linalg.norm(q_ref)
    om_ref = sol.y[4:7, -1]
    h_ref = sol.y[7:10, -1]

    r0, v0 = dyn.circular_orbit(opssat.OPSSAT_ALTITUDE_M, opssat.OPSSAT_INCLINATION_RAD)
    state = SatelliteState(
        q=jnp.asarray(q0), omega=jnp.asarray(om0), h_wheel=jnp.asarray(h0), r=r0, v=v0, t_sec=jnp.array(0.0)
    )
    u_j = jnp.asarray(u_np)
    final_state, _ = jax.lax.scan(
        lambda s, _: (dyn.rk4_step(s, u_j, jnp.zeros(3), params, coeffs, dt), None),
        state,
        xs=None,
        length=n_steps,
    )

    ang_err = float(amath.quat_angle_between(final_state.q, jnp.asarray(q_ref)))
    om_err = float(jnp.linalg.norm(final_state.omega - jnp.asarray(om_ref)))
    h_err = float(jnp.linalg.norm(final_state.h_wheel - jnp.asarray(h_ref)))
    assert ang_err < 1e-4, f"angle err {ang_err}"
    assert om_err < 1e-4, f"omega err {om_err}"
    assert h_err < 1e-6, f"h_wheel err {h_err}"


def test_reaction_wheel_saturation_blocks_further_push_only():
    u_pos = jnp.array([0.001, 0.001, -0.001])
    h = jnp.array([0.005, 0.0, -0.005])
    eff = effective_rw_torque(u_pos, h, max_torque=0.001, max_momentum=0.005)
    # axis 0 at +max pushing + -> blocked; axis 1 free -> passes; axis 2 at -max pushing - -> blocked
    assert jnp.allclose(eff, jnp.array([0.0, 0.001, 0.0]))
    # Pushing opposite direction desaturates cleanly
    eff_desat = effective_rw_torque(-u_pos, h, max_torque=0.001, max_momentum=0.005)
    assert jnp.allclose(eff_desat, jnp.array([-0.001, -0.001, 0.001]))


def test_magnetorquer_torque_is_orthogonal_to_b_field():
    b = jnp.array([2.0e-5, -1.5e-5, 3.0e-5])
    m = jnp.array([0.15, -0.1, 0.2])
    tau = magnetorquer_torque(m, b, max_dipole=0.2)
    assert abs(float(jnp.dot(tau, b))) < 1e-18


def test_bdot_detumbling_reduces_angular_rate_with_live_igrf():
    """Verify both rate-aided B-dot and pure magnetometer B-dot damp tumbling on OPS-SAT.

    With 0.2 A*m^2 magnetorquers in ~30 uT LEO field (~6 uN*m max torque) and OPS-SAT's
    ~0.065 kg*m^2 inertia, realistic LEO magnetorquer detumbling takes ~2000-3000s (~0.5 orbit).
    """
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params()
    r0, v0 = dyn.circular_orbit(opssat.OPSSAT_ALTITUDE_M, opssat.OPSSAT_INCLINATION_RAD, true_anomaly_rad=0.4)
    init = SatelliteState(
        q=amath.quat_identity(),
        omega=jnp.array([0.2, -0.15, 0.12]),
        h_wheel=jnp.zeros(3),
        r=r0,
        v=v0,
        t_sec=jnp.array(0.0),
    )

    # 1. Rate-aided B-dot over 2500s (dt_ctrl = 2.0s)
    def step_ideal(s, _):
        b_body = dyn.b_field_body(s, params, coeffs)
        m_cmd = bdot.bdot_from_omega(b_body, s.omega, max_dipole=params.mtq_max_dipole, gain=5e-2)
        nxt = dyn.propagate_step(s, jnp.zeros(3), m_cmd, params, coeffs, dt_ctrl=2.0, substeps=4)
        return nxt, jnp.linalg.norm(nxt.omega)

    final_ideal, _ = jax.lax.scan(step_ideal, init, xs=None, length=1250)
    assert float(jnp.linalg.norm(final_ideal.omega)) < opssat.OPSSAT_DETUMBLE_TOL_RAD_S

    # 2. Pure magnetometer B-dot over 2500s (dt_ctrl = 2.0s)
    b0 = dyn.b_field_body(init, params, coeffs)

    def step_meas(carry, _):
        s, b_prev = carry
        b_curr = dyn.b_field_body(s, params, coeffs)
        m_cmd = bdot.bdot_from_measurements(b_curr, b_prev, dt=2.0, max_dipole=params.mtq_max_dipole, gain=5e4)
        nxt = dyn.propagate_step(s, jnp.zeros(3), m_cmd, params, coeffs, dt_ctrl=2.0, substeps=4)
        return (nxt, b_curr), jnp.linalg.norm(nxt.omega)

    (final_meas, _), _ = jax.lax.scan(step_meas, (init, b0), xs=None, length=1250)
    assert float(jnp.linalg.norm(final_meas.omega)) < opssat.OPSSAT_DETUMBLE_TOL_RAD_S
