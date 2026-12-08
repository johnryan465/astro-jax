from __future__ import annotations

from abc import ABC, abstractmethod

from astrojax.state.state import PosVel, TimeDerivatives


class Force(ABC):
    @abstractmethod
    def apply(self, state: PosVel) -> TimeDerivatives:
        pass
