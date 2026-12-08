"""Multi-body numerical integrators (symplectic Euler and RK4)."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax import struct

from astrojax import math as amath
from astrojax.state.state import PosVel, TimeDerivatives


@struct.dataclass
class Integrator:
    """Fixed-step integrator for PosVel multi-body systems."""

    dt: float

    def kinetic(self, qp: PosVel) -> PosVel:
        """Advance positions and scalar-first attitudes by one dt step."""
        pos = qp.pos + qp.vel * self.dt
        q_dot = amath.quat_derivative(qp.rot, qp.ang)
        rot = amath.quat_normalize(qp.rot + q_dot * self.dt)
        return qp.replace(rot=rot, pos=pos)

    def update(self, qp: PosVel, acc_p: TimeDerivatives) -> PosVel:
        """Advance linear and angular velocities by acc_p * dt."""
        return qp.replace(
            vel=qp.vel + acc_p.vel * self.dt,
            ang=qp.ang + acc_p.ang * self.dt,
        )

    def rk4_step(
        self,
        qp: PosVel,
        accel_fn: Callable[[PosVel], TimeDerivatives],
    ) -> PosVel:
        """4th-order Runge-Kutta step for PosVel given an acceleration function."""
        dt = self.dt

        def deriv(s: PosVel) -> PosVel:
            acc = accel_fn(s)
            return PosVel(
                rot=amath.quat_derivative(s.rot, s.ang),
                pos=s.vel,
                vel=acc.vel,
                ang=acc.ang,
            )

        def add(a: PosVel, b: PosVel, scale: float) -> PosVel:
            return jax.tree.map(lambda x, y: x + scale * y, a, b)

        k1 = deriv(qp)
        k2 = deriv(add(qp, k1, 0.5 * dt))
        k3 = deriv(add(qp, k2, 0.5 * dt))
        k4 = deriv(add(qp, k3, dt))
        inc = jax.tree.map(lambda a, b, c, d: (a + 2.0 * b + 2.0 * c + d) / 6.0, k1, k2, k3, k4)
        nxt = add(qp, inc, dt)
        return nxt.replace(rot=amath.quat_normalize(nxt.rot))
