from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp


class Env(ABC):
    @abstractmethod
    def reset(self, rng: jax.Array) -> Any:
        pass

    @abstractmethod
    def step(self, state: Any, action: jnp.ndarray) -> Any:
        pass
