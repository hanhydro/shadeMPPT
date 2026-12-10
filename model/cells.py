from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .string import _bisect_decreasing


@dataclass(frozen=True)
class Cell:
    I_L: float
    I_0: float
    R_s: float
    R_sh: float
    a: float
    R_rev: float = None
    br_b: float = 0.0
    br_V: float = -15.0
    br_m: float = 3.28

    def i_of_x(self, x):

        x = np.asarray(x, dtype=float)
        R_rev = self.R_sh if self.R_rev is None else self.R_rev
        shunt = np.where(x >= 0, x / self.R_sh, x / R_rev)
        if self.br_b > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                factor = np.where(x < 0, 1.0 + self.br_b * np.power(np.maximum(1.0 - x / self.br_V, 1e-300), -self.br_m), 1.0)
            shunt = shunt * factor
        return self.I_L - self.I_0 * np.expm1(x / self.a) - shunt

    def _x_bounds(self):
        hi = self.a * np.log((self.I_L + self.I_0 + 50.0) / self.I_0) + 1.0
        lo = self.br_V * (1 - 1e-12) if self.br_b > 0 else -2000.0
        return lo, hi

    def v_from_i(self, I):
        I = np.asarray(I, dtype=float)
        lo, hi = self._x_bounds()
        x = _bisect_decreasing(self.i_of_x, I, lo, hi, iters=110)
        return x - I * self.R_s


@dataclass(frozen=True)
class CellSubstring:
    groups: tuple

    def v_from_i(self, I):
        I = np.asarray(I, dtype=float)
        return sum(n * c.v_from_i(I) for c, n in self.groups)

    def i_from_v(self, u):

        u = np.asarray(u, dtype=float)
        i_hi = 3.0 * max(c.I_L for c, _ in self.groups) + 20.0
        return _bisect_decreasing(self.v_from_i, u, -5.0, i_hi, iters=90)

    @property
    def I_L(self):
        return max(c.I_L for c, _ in self.groups)

    def dv_di(self, I, h=1e-6):
        return (self.v_from_i(np.asarray(I) + h) - self.v_from_i(np.asarray(I) - h)) / (2 * h)


def cec_cell(name, G, T_c, R_rev=None, fixed_reverse_shunt=True, **breakdown):


    import pvlib
    from .params import cec_module
    m = cec_module(name)
    Ns = int(m["N_s"])
    kw = dict(alpha_sc=m["alpha_sc"], a_ref=m["a_ref"], I_L_ref=m["I_L_ref"], I_o_ref=m["I_o_ref"],
              R_sh_ref=m["R_sh_ref"], R_s=m["R_s"], Adjust=m["Adjust"])
    I_L, I_0, R_s, R_sh, nNsVth = pvlib.pvsystem.calcparams_cec(effective_irradiance=G, temp_cell=T_c, **kw)
    if R_rev is None and fixed_reverse_shunt:
        R_rev = float(pvlib.pvsystem.calcparams_cec(effective_irradiance=1000.0, temp_cell=T_c, **kw)[3]) / Ns
    return Cell(I_L=float(I_L), I_0=float(I_0), R_s=float(R_s) / Ns, R_sh=float(R_sh) / Ns, a=float(nNsVth) / Ns,
                R_rev=R_rev, **breakdown)
