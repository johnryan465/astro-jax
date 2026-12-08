"""Translational thruster actuator (pure JAX)."""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import struct

from astrojax.physics.actuators.actuators import Actuator
from astrojax.physics.bodies import Body
from astrojax.physics.forces.forces_config import ForceConfig
from astrojax.state.state import PosVel, TimeDerivatives


@struct.dataclass
class Thruster(Actuator):
    body_idx: jnp.ndarray  # (A,) int32
    body_mass: jnp.ndarray  # (A,)
    strength: jnp.ndarray  # (A, 3)
    act_index: jnp.ndarray  # (A, 3) int32

    @classmethod
    def from_configs(
        cls, forces: Sequence[ForceConfig], body: Body, act_index: Sequence[tuple[int, int, int]]
    ) -> Thruster:
        b_idx = jnp.array([body.index[f.body] for f in forces], dtype=jnp.int32)
        return cls(
            body_idx=b_idx,
            body_mass=body.mass[b_idx],
            strength=jnp.stack([jnp.asarray(f.strength, dtype=jnp.float32) for f in forces]),
            act_index=jnp.array(act_index, dtype=jnp.int32),
        )

    def apply(self, qp: PosVel, force_data: jnp.ndarray) -> TimeDerivatives:
        act_slice = force_data[self.act_index]  # (A, 3)
        dvel = act_slice * self.strength / self.body_mass[:, None]
        n_bodies = qp.pos.shape[0]
        total_dvel = jax.ops.segment_sum(dvel, self.body_idx, n_bodies)
        return TimeDerivatives(vel=total_dvel, ang=jnp.zeros_like(qp.ang))
