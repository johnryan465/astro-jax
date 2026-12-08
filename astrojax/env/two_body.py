"""Two-body orbital mechanics benchmark environment (pure JAX)."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from astrojax.physics.bodies import Body, BodyConfig
from astrojax.physics.linkage.gravity import GravityLinkageConfig, TwoBodyGravity
from astrojax.physics.system import System, SystemConfig
from astrojax.state.state import PosVel


@dataclass(frozen=True)
class TwoBodyConfig:
    earth_mass: float = 10.0
    spacecraft_mass: float = 1.0
    gravity_coeff: float = 1.0
    dt: float = 0.05
    substeps: int = 5


class TwoBody:
    """Pure functional two-body gravitational orbit environment."""

    def __init__(self, cfg: TwoBodyConfig = TwoBodyConfig()) -> None:
        self.cfg = cfg
        eye = jnp.eye(3)
        self.body = Body.from_configs([
            BodyConfig(mass=cfg.earth_mass, inertia=eye, name="earth", frozen=False),
            BodyConfig(mass=cfg.spacecraft_mass, inertia=eye, name="spacecraft", frozen=False),
        ])
        gravity = TwoBodyGravity.from_configs(
            self.body,
            [
                GravityLinkageConfig(
                    parent_name="earth",
                    child_name="spacecraft",
                    parent_mass=cfg.earth_mass,
                    child_mass=cfg.spacecraft_mass,
                    gravity_coeff=cfg.gravity_coeff,
                )
            ],
        )
        self.system = System(
            SystemConfig(dt=cfg.dt, substeps=cfg.substeps, num_bodies=2),
            linkages=[gravity],
        )

    def reset(self) -> PosVel:
        """Circular-ish two-body initial state with scalar-first identity quaternions."""
        return PosVel(
            pos=jnp.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
            vel=jnp.array([[0.0, 0.0, 0.0], [0.0, jnp.sqrt(self.cfg.gravity_coeff * self.cfg.earth_mass / 5.0), 0.0]]),
            ang=jnp.zeros((2, 3)),
            rot=jnp.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        )

    def step(self, state: PosVel, action: jnp.ndarray | None = None) -> PosVel:
        act = jnp.zeros(3) if action is None else action
        return self.system.step(state, act)
