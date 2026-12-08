"""State containers for astro-jax (pure Flax/JAX pytrees)."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from astrojax import math as amath


@struct.dataclass
class Pos:
    """Positions and scalar-first unit quaternion attitudes [w, x, y, z]."""

    rot: jnp.ndarray  # (..., 4) [w, x, y, z]
    pos: jnp.ndarray  # (..., 3) meters

    @classmethod
    def zero(cls, shape: tuple[int, ...] = ()) -> Pos:
        rot = jnp.broadcast_to(amath.quat_identity(), shape + (4,)).copy()
        return cls(rot=rot, pos=jnp.zeros(shape + (3,)))

    def __add__(self, other: Pos) -> Pos:
        return Pos(rot=self.rot + other.rot, pos=self.pos + other.pos)


@struct.dataclass
class TimeDerivatives:
    """Linear and angular velocity (or acceleration) increments."""

    vel: jnp.ndarray  # (..., 3)
    ang: jnp.ndarray  # (..., 3)

    @classmethod
    def zero(cls, shape: tuple[int, ...] = ()) -> TimeDerivatives:
        return cls(vel=jnp.zeros(shape + (3,)), ang=jnp.zeros(shape + (3,)))

    def __add__(self, other: TimeDerivatives) -> TimeDerivatives:
        return TimeDerivatives(vel=self.vel + other.vel, ang=self.ang + other.ang)


@struct.dataclass
class PosVel:
    """Multi-body translational and rotational state (scalar-first quaternions)."""

    rot: jnp.ndarray  # (..., 4) [w, x, y, z]
    pos: jnp.ndarray  # (..., 3)
    vel: jnp.ndarray  # (..., 3)
    ang: jnp.ndarray  # (..., 3) body-frame angular velocity (rad/s)

    @classmethod
    def zero(cls, shape: tuple[int, ...] = ()) -> PosVel:
        rot = jnp.broadcast_to(amath.quat_identity(), shape + (4,)).copy()
        return cls(
            rot=rot,
            pos=jnp.zeros(shape + (3,)),
            vel=jnp.zeros(shape + (3,)),
            ang=jnp.zeros(shape + (3,)),
        )

    def to_world(self, rpos_body: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        rpos_off = amath.quat_rotate(self.rot, rpos_body)
        omega_world = amath.quat_rotate(self.rot, self.ang)
        rvel = jnp.cross(omega_world, rpos_off)
        return self.pos + rpos_off, self.vel + rvel


@struct.dataclass
class SatelliteState:
    """Full 6-DOF spacecraft state with 3-axis reaction wheels and simulation clock."""

    q: jnp.ndarray  # (4,) body-to-ECI unit quaternion, scalar-first [w, x, y, z]
    omega: jnp.ndarray  # (3,) body-frame angular velocity (rad/s)
    h_wheel: jnp.ndarray  # (3,) reaction-wheel angular momentum along body axes (N*m*s)
    r: jnp.ndarray  # (3,) ECI position (m)
    v: jnp.ndarray  # (3,) ECI velocity (m/s)
    t_sec: jnp.ndarray  # () elapsed simulation time (s) for Earth rotation / GMST
