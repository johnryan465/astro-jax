from __future__ import annotations

from abc import ABC, abstractmethod

import jax.numpy as jnp

from astrojax.state.state import PosVel, TimeDerivatives


class Actuator(ABC):
    @abstractmethod
    def apply(self, state: PosVel, actions: jnp.ndarray) -> TimeDerivatives:
        pass
