"""Tests for modernized multi-body System and TwoBody benchmark."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from astrojax.env.two_body import TwoBody
from astrojax.physics.actuators import Thruster
from astrojax.physics.bodies import Body, BodyConfig
from astrojax.physics.forces import ForceConfig
from astrojax.physics.system import System, SystemConfig
from astrojax.state import PosVel


def test_body_impulse_uses_matrix_multiply():
    inertia = jnp.diag(jnp.array([2.0, 4.0, 8.0]))
    body = Body.from_configs([BodyConfig(mass=2.0, inertia=inertia, name="sat")])
    qp = PosVel.zero()
    # Apply impulse [0, 1, 0] at r = [1, 0, 0] -> torque = [0, 0, 1], dang = [0, 0, 1/8]
    dp = body.impulse(qp, jnp.array([0.0, 1.0, 0.0]), jnp.array([1.0, 0.0, 0.0]))
    assert jnp.allclose(dp.vel, jnp.array([[0.0, 0.5, 0.0]]))
    assert jnp.allclose(dp.ang, jnp.array([[0.0, 0.0, 0.125]]))


def test_thruster_system_accelerates_body():
    body = Body.from_configs([BodyConfig(mass=2.0, inertia=jnp.eye(3), name="spaceship")])
    thruster = Thruster.from_configs([ForceConfig(strength=jnp.ones(3), body="spaceship")], body, [(0, 1, 2)])
    system = System(SystemConfig(dt=0.1, substeps=2, num_bodies=1), actuators=[thruster])
    state = PosVel.zero(shape=(1,))
    nxt = system.step(state, jnp.array([2.0, 0.0, 0.0]))
    # a = F/m = 2/2 = 1 m/s^2 over 0.1s -> v = 0.1 m/s, x = 0.005 m
    assert jnp.allclose(nxt.vel[0], jnp.array([0.1, 0.0, 0.0]), atol=1e-5)
    assert jnp.allclose(nxt.pos[0], jnp.array([0.005, 0.0, 0.0]), atol=1e-5)


def test_two_body_conserves_energy_and_normalizes_quaternions():
    env = TwoBody()
    state = env.reset()
    assert jnp.allclose(state.rot[0], jnp.array([1.0, 0.0, 0.0, 0.0]))

    def energy(s: PosVel):
        ke = 0.5 * (env.cfg.earth_mass * jnp.sum(s.vel[0] ** 2) + env.cfg.spacecraft_mass * jnp.sum(s.vel[1] ** 2))
        r = jnp.linalg.norm(s.pos[1] - s.pos[0])
        pe = -env.cfg.gravity_coeff * env.cfg.earth_mass * env.cfg.spacecraft_mass / r
        return ke + pe

    e0 = energy(state)
    final_state, _ = jax.lax.scan(lambda s, _: (env.step(s), None), state, xs=None, length=200)
    e1 = energy(final_state)
    assert jnp.abs(e1 - e0) / jnp.abs(e0) < 1e-4
    assert jnp.allclose(jnp.linalg.norm(final_state.rot, axis=-1), 1.0, atol=1e-6)
