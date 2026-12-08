"""Two-body Newtonian gravitational linkage (pure JAX, no brax/jumpy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
from flax import struct

from astrojax.physics.bodies import Body
from astrojax.physics.linkage.base import Linkage
from astrojax.state.state import PosVel, TimeDerivatives

G_NEWTON = 6.67430e-11  # m^3 / (kg * s^2)


@dataclass(frozen=True)
class GravityLinkageConfig:
    parent_name: str
    child_name: str
    parent_mass: float
    child_mass: float
    gravity_coeff: float = G_NEWTON


@struct.dataclass
class TwoBodyGravity(Linkage):
    """Pairwise Newtonian gravitational acceleration linkage between bodies."""

    parent_idx: jnp.ndarray  # (L,) int32
    child_idx: jnp.ndarray  # (L,) int32
    mass_p: jnp.ndarray  # (L,)
    mass_c: jnp.ndarray  # (L,)
    g: jnp.ndarray  # (L,)

    @classmethod
    def from_configs(cls, body: Body, linkages: Sequence[GravityLinkageConfig]) -> TwoBodyGravity:
        return cls(
            parent_idx=jnp.array([body.index[j.parent_name] for j in linkages], dtype=jnp.int32),
            child_idx=jnp.array([body.index[j.child_name] for j in linkages], dtype=jnp.int32),
            mass_p=jnp.array([j.parent_mass for j in linkages]),
            mass_c=jnp.array([j.child_mass for j in linkages]),
            g=jnp.array([j.gravity_coeff for j in linkages]),
        )

    def apply(self, qp: PosVel) -> TimeDerivatives:
        def pair_accel(p_idx, c_idx, m_p, m_c, g_val):
            diff = qp.pos[p_idx] - qp.pos[c_idx]
            r = jnp.maximum(jnp.linalg.norm(diff), 1e-9)
            r3 = r**3
            acc_p = -g_val * m_c * diff / r3
            acc_c = g_val * m_p * diff / r3
            return acc_p, acc_c

        acc_p, acc_c = jax.vmap(pair_accel)(
            self.parent_idx, self.child_idx, self.mass_p, self.mass_c, self.g
        )
        n_bodies = qp.pos.shape[0]
        body_idx = jnp.concatenate([self.parent_idx, self.child_idx])
        dp_vel = jax.ops.segment_sum(jnp.concatenate([acc_p, acc_c]), body_idx, n_bodies)
        dp_ang = jnp.zeros_like(qp.ang)
        return TimeDerivatives(vel=dp_vel, ang=dp_ang)
