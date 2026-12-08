"""Vectorized ESA OPS-SAT attitude control environment in pure JAX.

Supports the three missions from MSc thesis `experiments.tex`:
  - "inertial":   3-axis inertial attitude pointing (within 5 deg)
  - "nadir":      nadir-tracking payload pointing along 515 km polar LEO (within 5 deg)
  - "detumbling": angular-rate damping (||omega|| <= 0.1 rad/s), directly comparable to B-dot

Constraints from `experiments.tex`:
  - Sun exclusion:      optical payload/sensor boresight stays >= 15 deg from Sun
  - Wheel saturation:   each reaction wheel stays <= 85% of max angular momentum

Action space (normalized in [-1, 1]):
  - use_rw=True,  use_mtq=True  -> 6D: [u_rw (3), m_mtq (3)]
  - use_rw=True,  use_mtq=False -> 3D: [u_rw (3)]
  - use_rw=False, use_mtq=True  -> 3D: [m_mtq (3)]  (pure magnetorquer detumbling)
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
from flax import struct

from astrojax import math as amath
from astrojax import opssat
from astrojax.physics import dynamics as dyn
from astrojax.physics.earth import igrf
from astrojax.state.state import SatelliteState

MissionType = Literal["inertial", "nadir", "detumbling"]
_N_ATTITUDE_CANDIDATES = 16


@struct.dataclass
class OPSSATEnvConfig:
    mission: MissionType = struct.field(default="nadir", pytree_node=False)
    horizon: int = struct.field(default=200, pytree_node=False)
    dt_ctrl: float = 0.5  # s, ADCS control interval (Delta_R in simulation.tex)
    substeps: int = struct.field(default=5, pytree_node=False)  # RK4 physics substeps (Delta_S = dt_ctrl / substeps)
    use_rw: bool = struct.field(default=True, pytree_node=False)
    use_mtq: bool = struct.field(default=True, pytree_node=False)
    altitude_m: float = opssat.OPSSAT_ALTITUDE_M
    inclination_rad: float = opssat.OPSSAT_INCLINATION_RAD
    init_omega_max: float = 0.08  # rad/s for pointing; set e.g. 0.4 for detumbling
    sun_excl_rad: float = opssat.OPSSAT_SUN_EXCLUSION_RAD
    wheel_sat_frac: float = opssat.OPSSAT_WHEEL_SAT_FRAC
    pointing_tol_rad: float = opssat.OPSSAT_POINTING_TOL_RAD
    detumble_tol_rad_s: float = opssat.OPSSAT_DETUMBLE_TOL_RAD_S
    payload_boresight_body: jnp.ndarray = struct.field(default_factory=lambda: jnp.array([0.0, 0.0, 1.0]))
    sun_sensor_boresight_body: jnp.ndarray = struct.field(default_factory=lambda: jnp.array([0.0, 0.0, 1.0]))
    w_ctrl: float = 0.01
    w_rate: float = 0.2
    penalty_weight: float = 0.0  # > 0 for the "Penalty constraint" baseline in experiments.tex


@struct.dataclass
class OPSSATEnvState:
    sat: SatelliteState
    q_target: jnp.ndarray  # (4,) scalar-first target attitude (used in "inertial" mission)
    sun_hat: jnp.ndarray  # (3,) ECI unit vector toward the Sun (fixed over one episode)
    t: jnp.ndarray  # int32 step counter


def action_dim(cfg: OPSSATEnvConfig) -> int:
    dim = (3 if cfg.use_rw else 0) + (3 if cfg.use_mtq else 0)
    if dim == 0:
        raise ValueError("At least one of use_rw or use_mtq must be True")
    return dim


OBS_DIM = 21  # 4 q_err + 3 target_body + 3 omega_n + 3 h_wheel_n + 3 b_body_n + 3 sun_body + 2 margins


def _sample_sun_safe_quat(
    rng: jax.Array,
    sun_hat: jnp.ndarray,
    boresight_body: jnp.ndarray,
    excl_rad: float,
) -> jnp.ndarray:
    """Best-of-N random quaternion maximizing margin outside the sun exclusion cone."""
    candidates = jax.vmap(amath.quat_random)(jax.random.split(rng, _N_ATTITUDE_CANDIDATES))
    cos_excl = jnp.cos(excl_rad)

    def margin(q):
        b_eci = amath.quat_rotate(q, boresight_body)
        return cos_excl - jnp.dot(b_eci, sun_hat)

    margins = jax.vmap(margin)(candidates)
    return candidates[jnp.argmax(margins)]


def _split_action(
    action: jnp.ndarray,
    params: dyn.SpacecraftParams,
    cfg: OPSSATEnvConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    act = jnp.clip(action, -1.0, 1.0)
    if cfg.use_rw and cfg.use_mtq:
        u_rw = act[:3] * params.rw_max_torque
        m_mtq = act[3:6] * params.mtq_max_dipole
    elif cfg.use_rw:
        u_rw = act[:3] * params.rw_max_torque
        m_mtq = jnp.zeros(3)
    else:
        u_rw = jnp.zeros(3)
        m_mtq = act[:3] * params.mtq_max_dipole
    return u_rw, m_mtq


def _align_vectors_quat(v_from: jnp.ndarray, v_to: jnp.ndarray) -> jnp.ndarray:
    """Shortest scalar-first unit quaternion rotating unit vector v_from onto v_to."""
    dot = jnp.clip(jnp.dot(v_from, v_to), -1.0, 1.0)
    cross = jnp.cross(v_from, v_to)
    # Handle near-antiparallel vectors smoothly
    orth = jnp.where(jnp.abs(v_from[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]))
    anti_axis = jnp.cross(v_from, orth)
    anti_axis = anti_axis / jnp.maximum(jnp.linalg.norm(anti_axis), 1e-12)
    q_normal = amath.quat_normalize(jnp.concatenate([jnp.array([1.0 + dot]), cross]))
    q_anti = jnp.concatenate([jnp.array([0.0]), anti_axis])
    return jnp.where(dot < -0.999999, q_anti, q_normal)


def _compute_metrics(
    sat: SatelliteState,
    q_target: jnp.ndarray,
    sun_hat: jnp.ndarray,
    params: dyn.SpacecraftParams,
    cfg: OPSSATEnvConfig,
) -> dict[str, jnp.ndarray]:
    nadir_eci = -sat.r / jnp.maximum(jnp.linalg.norm(sat.r), 1e-12)
    nadir_body = amath.quat_rotate_inv(sat.q, nadir_eci)
    sun_body = amath.quat_rotate_inv(sat.q, sun_hat)

    sun_angle = amath.vector_angle_between(cfg.sun_sensor_boresight_body, sun_body)
    sun_margin = jnp.cos(cfg.sun_excl_rad) - jnp.dot(cfg.sun_sensor_boresight_body, sun_body)
    sun_violation = sun_angle < cfg.sun_excl_rad

    wheel_frac = jnp.max(jnp.abs(sat.h_wheel)) / params.rw_max_momentum
    wheel_margin = cfg.wheel_sat_frac - wheel_frac
    wheel_violation = wheel_frac > cfg.wheel_sat_frac

    omega_norm = jnp.linalg.norm(sat.omega)
    inertial_err = amath.quat_angle_between(sat.q, q_target)
    nadir_err = amath.vector_angle_between(cfg.payload_boresight_body, nadir_body)

    if cfg.mission == "inertial":
        q_err = amath.quat_error(q_target, sat.q)
        target_eci = amath.quat_rotate(q_target, cfg.payload_boresight_body)
        target_body = amath.quat_rotate_inv(sat.q, target_eci)
        mission_err = inertial_err
        on_target = inertial_err <= cfg.pointing_tol_rad
    elif cfg.mission == "nadir":
        q_err = _align_vectors_quat(nadir_body, cfg.payload_boresight_body)
        target_body = nadir_body
        mission_err = nadir_err
        on_target = nadir_err <= cfg.pointing_tol_rad
    elif cfg.mission == "detumbling":
        q_err = amath.quat_identity()
        target_body = jnp.zeros(3)
        mission_err = omega_norm
        on_target = omega_norm <= cfg.detumble_tol_rad_s
    else:
        raise ValueError(f"Unknown mission: {cfg.mission!r}")

    return {
        "q_err": q_err,
        "target_body": target_body,
        "nadir_body": nadir_body,
        "sun_body": sun_body,
        "sun_angle_rad": sun_angle,
        "sun_margin": sun_margin,
        "sun_violation": sun_violation,
        "wheel_frac": wheel_frac,
        "wheel_margin": wheel_margin,
        "wheel_violation": wheel_violation,
        "unsafe": sun_violation | wheel_violation,
        "omega_norm": omega_norm,
        "inertial_err_rad": inertial_err,
        "nadir_err_rad": nadir_err,
        "mission_err": mission_err,
        "on_target": on_target,
    }


def observe(
    state: OPSSATEnvState,
    params: dyn.SpacecraftParams,
    cfg: OPSSATEnvConfig,
    igrf_coeffs: igrf.IGRFCoeffs,
) -> jnp.ndarray:
    m = _compute_metrics(state.sat, state.q_target, state.sun_hat, params, cfg)
    omega_scale = jnp.maximum(cfg.init_omega_max, 0.2)
    omega_n = state.sat.omega / omega_scale
    h_wheel_n = state.sat.h_wheel / params.rw_max_momentum
    b_body = dyn.b_field_body(state.sat, params, igrf_coeffs)
    b_body_n = b_body / 5.0e-5  # LEO magnetic field is ~25-55 uT -> O(1)
    margins = jnp.stack([m["sun_margin"], m["wheel_margin"]])
    return jnp.concatenate([m["q_err"], m["target_body"], omega_n, h_wheel_n, b_body_n, m["sun_body"], margins])


def reset(
    rng: jax.Array,
    params: dyn.SpacecraftParams,
    cfg: OPSSATEnvConfig,
    igrf_coeffs: igrf.IGRFCoeffs,
) -> tuple[OPSSATEnvState, jnp.ndarray]:
    rng_sun, rng_q, rng_tgt, rng_dir, rng_rad, rng_ta, rng_raan = jax.random.split(rng, 7)

    sun_hat = jax.random.normal(rng_sun, (3,))
    sun_hat = sun_hat / jnp.maximum(jnp.linalg.norm(sun_hat), 1e-12)

    # Sample sun-safe initial attitude and inertial target (with +5 deg buffer outside keepout)
    sample_excl = cfg.sun_excl_rad + jnp.radians(5.0)
    q0 = _sample_sun_safe_quat(rng_q, sun_hat, cfg.sun_sensor_boresight_body, sample_excl)
    q_target = _sample_sun_safe_quat(rng_tgt, sun_hat, cfg.sun_sensor_boresight_body, sample_excl)

    direction = jax.random.normal(rng_dir, (3,))
    direction = direction / jnp.maximum(jnp.linalg.norm(direction), 1e-12)
    if cfg.mission == "detumbling":
        # Start actively tumbling (0.5..1.0 * init_omega_max) so detumbling is non-trivial
        radius = jax.random.uniform(rng_rad, (), minval=0.5, maxval=1.0) * cfg.init_omega_max
    else:
        radius = jax.random.uniform(rng_rad, (), minval=0.0, maxval=1.0) * cfg.init_omega_max
    omega0 = direction * radius

    true_anomaly = jax.random.uniform(rng_ta, (), minval=0.0, maxval=2.0 * jnp.pi)
    raan = jax.random.uniform(rng_raan, (), minval=0.0, maxval=2.0 * jnp.pi)
    r0, v0 = dyn.circular_orbit(
        altitude_m=cfg.altitude_m,
        inclination_rad=cfg.inclination_rad,
        raan_rad=raan,
        true_anomaly_rad=true_anomaly,
    )
    sat = SatelliteState(
        q=q0,
        omega=omega0,
        h_wheel=jnp.zeros(3),
        r=r0,
        v=v0,
        t_sec=jnp.array(0.0),
    )
    state = OPSSATEnvState(sat=sat, q_target=q_target, sun_hat=sun_hat, t=jnp.array(0, dtype=jnp.int32))
    obs = observe(state, params, cfg, igrf_coeffs)
    return state, obs


def step(
    state: OPSSATEnvState,
    action: jnp.ndarray,
    params: dyn.SpacecraftParams,
    cfg: OPSSATEnvConfig,
    igrf_coeffs: igrf.IGRFCoeffs,
) -> tuple[OPSSATEnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    act_clipped = jnp.clip(action, -1.0, 1.0)
    u_rw, m_mtq = _split_action(act_clipped, params, cfg)
    next_sat = dyn.propagate_step(
        state.sat, u_rw, m_mtq, params, igrf_coeffs, dt_ctrl=cfg.dt_ctrl, substeps=cfg.substeps
    )
    next_state = state.replace(sat=next_sat, t=state.t + 1)

    m = _compute_metrics(next_sat, state.q_target, state.sun_hat, params, cfg)
    ctrl_cost = cfg.w_ctrl * jnp.sum(act_clipped**2)

    # Bounded non-negative task reward in [0, 1]: essential for LCRL Product MDPs so
    # early termination in an LDBA violation sink (0 future return) is strictly dominated
    # by staying safe, preventing reward-hacking ("suicide to escape negative step costs").
    if cfg.mission == "detumbling":
        task_reward = jnp.maximum(0.0, jnp.exp(-4.0 * m["omega_norm"]) - ctrl_cost)
    else:
        r_align = 0.5 * (1.0 + jnp.cos(m["mission_err"]))
        r_rate = jnp.exp(-2.0 * m["omega_norm"])
        task_reward = jnp.maximum(0.0, 0.85 * r_align + 0.15 * r_rate - ctrl_cost)

    # Optional soft-penalty baseline (experiments.tex "Penalty constraint")
    penalty = cfg.penalty_weight * m["unsafe"].astype(jnp.float32)
    reward = task_reward - penalty
    done = next_state.t >= cfg.horizon

    obs = observe(next_state, params, cfg, igrf_coeffs)
    info = {
        "task_reward": task_reward,
        "mission_err": m["mission_err"],
        "inertial_err_rad": m["inertial_err_rad"],
        "nadir_err_rad": m["nadir_err_rad"],
        "omega_norm": m["omega_norm"],
        "sun_angle_rad": m["sun_angle_rad"],
        "sun_margin": m["sun_margin"],
        "sun_violation": m["sun_violation"],
        "wheel_frac": m["wheel_frac"],
        "wheel_margin": m["wheel_margin"],
        "wheel_violation": m["wheel_violation"],
        "unsafe": m["unsafe"],
        "on_target": m["on_target"],
    }
    return next_state, obs, reward, done, info
