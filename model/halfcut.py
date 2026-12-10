from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sdm import Substring
from .string import _bisect_decreasing


def half_string(sub: Substring) -> Substring:

    return Substring(I_L=sub.I_L / 2, I_0=sub.I_0 / 2, R_s=2 * sub.R_s, R_sh=2 * sub.R_sh, a=sub.a)


@dataclass(frozen=True)
class TabulatedString:

    I: np.ndarray
    u: np.ndarray

    @classmethod
    def from_model(cls, model, I_max, n=40001):
        I = np.linspace(-1.0, I_max, n)
        return cls(I=I, u=np.asarray(model.v_from_i(I)))

    def v_from_i(self, I):
        return np.interp(np.asarray(I, dtype=float), self.I, self.u)

    def i_from_v(self, u):
        return np.interp(-np.asarray(u, dtype=float), -self.u, self.I)

    @property
    def I_L(self):
        return float(self.i_from_v(0.0))


@dataclass(frozen=True)
class PairGroup:

    a: object
    b: object

    def i_from_v(self, u):
        return self.a.i_from_v(u) + self.b.i_from_v(u)

    def v_from_i(self, I):
        I = np.asarray(I, dtype=float)
        hi = 2.0 + max(float(np.max(self.a.v_from_i(0.0))), float(np.max(self.b.v_from_i(0.0))))
        return _bisect_decreasing(self.i_from_v, I, -5.0, hi, iters=70)

    @property
    def I_L(self):
        return float(self.i_from_v(0.0))
