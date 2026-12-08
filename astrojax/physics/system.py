"""Multi-body physics system with RK4 stepping (pure JAX)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp

from astrojax.physics.actuators.actuators import Actuator
from astrojax.physics.forces.forces import Force
from astrojax.physics.integrator import Integrator
from astrojax.physics.linkage.base import Linkage
from astrojax.state.state import PosVel, TimeDerivatives


@dataclass(frozen=True)
class SystemConfig:
    dt: float
    substeps: int
    num_bodies: int


class System:
    """Multi-body physics system stepping actuators, external forces, and linkages with RK4."""

    def __init__(
        self,
        config: SystemConfig,
        actuators: Sequence[Actuator] = (),
        forces: Sequence[Force] = (),
        linkages: Sequence[Linkage] = (),
    ) -> None:
        self.config = config
        self.integrator = Integrator(dt=config.dt / config.substeps)
        self.actuators = tuple(actuators)
        self.forces = tuple(forces)
        self.linkages = tuple(linkages)

    def acceleration(self, qp: PosVel, act: jnp.ndarray) -> TimeDerivatives:
        acc = TimeDerivatives.zero(shape=(self.config.num_bodies,))
        for linkage in self.linkages:
            acc = acc + linkage.apply(qp)
        for actuator in self.actuators:
            acc = acc + actuator.apply(qp, act)
        for force in self.forces:
            acc = acc + force.apply(qp)
        return acc

    def step(self, state: PosVel, act: jnp.ndarray) -> PosVel:
        def substep(qp: PosVel, _):
            next_qp = self.integrator.rk4_step(qp, lambda s: self.acceleration(s, act))
            return next_qp, None

        next_state, _ = jax.lax.scan(substep, state, xs=None, length=self.config.substeps)
        return next_state
