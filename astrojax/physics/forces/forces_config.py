from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class ForceConfig:
    strength: jnp.ndarray
    body: str
