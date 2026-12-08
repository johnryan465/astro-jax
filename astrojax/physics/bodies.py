"""Rigid body definitions for multi-body systems in astro-jax."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax.numpy as jnp
from flax import struct

from astrojax.state.state import PosVel, TimeDerivatives


@dataclass(frozen=True)
class BodyConfig:
    mass: float
    inertia: jnp.ndarray  # (3, 3) inertia tensor in body frame (kg*m^2)
    name: str
    frozen: bool = False


@struct.dataclass
class Body:
    """Vectorized rigid-body parameters stored as JAX arrays."""

    idx: jnp.ndarray  # (N,) int32
    mass: jnp.ndarray  # (N,) float
    inertia: jnp.ndarray  # (N, 3, 3) inertia tensor
    inv_inertia: jnp.ndarray  # (N, 3, 3) inverse inertia tensor
    active: jnp.ndarray  # (N,) 1.0 if dynamic else 0.0
    index: dict[str, int] = struct.field(pytree_node=False)

    @classmethod
    def from_configs(cls, bodies: Sequence[BodyConfig]) -> Body:
        inertias = jnp.stack([jnp.asarray(b.inertia, dtype=jnp.float32) for b in bodies])
        return cls(
            idx=jnp.arange(len(bodies), dtype=jnp.int32),
            mass=jnp.array([b.mass for b in bodies]),
            inertia=inertias,
            inv_inertia=jnp.linalg.inv(inertias),
            active=jnp.array([0.0 if b.frozen else 1.0 for b in bodies]),
            index={b.name: i for i, b in enumerate(bodies)},
        )

    def impulse(self, qp: PosVel, impulse: jnp.ndarray, pos: jnp.ndarray) -> TimeDerivatives:
        """Linear & angular velocity increments from an impulse applied at world position `pos`."""
        dvel = impulse / self.mass
        torque_impulse = jnp.cross(pos - qp.pos, impulse)
        # Matrix-vector multiply (fixes 2022 elementwise `*` bug)
        dang = self.inv_inertia @ torque_impulse
        return TimeDerivatives(vel=dvel, ang=dang)
