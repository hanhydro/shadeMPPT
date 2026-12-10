from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bypass import ActiveBypass, Diode, IdealClamp
from .sdm import Substring


def _bisect_decreasing(f, target, lo, hi, iters=80):

    target = np.asarray(target, dtype=float)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), target.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, dtype=float), target.shape).copy()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = f(mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def _newton_decreasing(f, df, target, lo, hi, iters=60, tol=1e-13, x0=None):


    target = np.asarray(target, dtype=float)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), target.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, dtype=float), target.shape).copy()
    x = 0.5 * (lo + hi) if x0 is None else np.clip(np.asarray(x0, dtype=float), lo, hi)
    for _ in range(iters):
        g = f(x) - target
        lo = np.where(g > 0, x, lo)
        hi = np.where(g > 0, hi, x)
        d = df(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = x - g / d


        bad = ~np.isfinite(xn) | (xn < lo) | (xn > hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        done = (np.abs(xn - x) <= tol * (1.0 + np.abs(x))) | (g == 0.0)
        x = xn
        if np.all(done):
            break
    return x


@dataclass(frozen=True)
class SeriesString:
    subs: tuple[Substring, ...]
    bypass: tuple[IdealClamp | Diode | ActiveBypass, ...]

    def substring_voltage(self, k, I):

        I = np.asarray(I, dtype=float)
        s, b = self.subs[k], self.bypass[k]
        if isinstance(b, IdealClamp):
            return np.maximum(s.v_from_i(I), -b.V_D)


        x0 = np.maximum(s.v_from_i(I), -b.forward_voltage(np.maximum(I - s.I_L, 1e-9)))
        return _newton_decreasing(lambda u: s.i_from_v(u) + b.current(u),
                                  lambda u: s.di_dv(u) + b.dcurrent_du(u), I, -3.0, s.v_oc + 2.0, x0=x0)

    def voltage(self, I):
        return sum(self.substring_voltage(k, I) for k in range(len(self.subs)))

    def dvoltage_di(self, I):

        I = np.asarray(I, dtype=float)
        total = np.zeros_like(I)
        for k, (s, b) in enumerate(zip(self.subs, self.bypass)):
            u = self.substring_voltage(k, I)
            if isinstance(b, IdealClamp):
                total = total + np.where(u > -b.V_D, s.dv_di(I), 0.0)
            else:
                total = total + 1.0 / (s.di_dv(u) + b.dcurrent_du(u))
        return total

    def i_max(self):
        return 1.2 * max(s.I_L for s in self.subs) + 1.0

    def current(self, V, iters=80):


        if all(isinstance(b, IdealClamp) for b in self.bypass):
            return _bisect_decreasing(self.voltage, V, 0.0, self.i_max(), iters=iters)

        V = np.asarray(V, dtype=float)
        I_tab = np.linspace(0.0, self.i_max(), 257)
        V_tab = self.voltage(I_tab)
        j = np.clip(np.searchsorted(-V_tab, -V) - 1, 0, len(I_tab) - 2)
        x0 = np.interp(-V, -V_tab, I_tab)
        return _newton_decreasing(self.voltage, self.dvoltage_di, V, I_tab[j], I_tab[j + 1], x0=x0)

    def power_at_current(self, I):
        I = np.asarray(I, dtype=float)
        return I * self.voltage(I)

    def curve(self, n=4001):

        I = np.linspace(0.0, self.i_max(), n)
        V = self.voltage(I)
        keep = V >= 0.0
        I, V = I[keep], V[keep]
        order = np.argsort(V)
        return I[order], V[order], I[order] * V[order]

    def peaks(self, n=20001):

        from scipy.optimize import minimize_scalar

        I = np.linspace(0.0, self.i_max(), n)
        V = self.voltage(I)
        P = np.where(V > 0, I * V, -np.inf)
        idx = [j for j in range(1, n - 1) if P[j] >= P[j - 1] and P[j] > P[j + 1]]
        out = []
        for j in idx:
            res = minimize_scalar(lambda x: -float(self.power_at_current(x)),
                                  bounds=(I[j - 1], I[j + 1]), method="bounded",
                                  options={"xatol": 1e-10})
            Ij = float(res.x)
            Vj = float(self.voltage(Ij))
            out.append({"I": Ij, "V": Vj, "P": Ij * Vj})
        return sorted(out, key=lambda p: p["V"])
