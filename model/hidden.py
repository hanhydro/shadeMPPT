from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .bypass import IdealClamp
from .sdm import Substring
from .string import SeriesString


def _argmax_on(f, lo, hi, n=4001):

    x = np.linspace(lo, hi, n)
    y = f(x)
    j = int(np.argmax(y))
    a, b = x[max(j - 1, 0)], x[min(j + 1, n - 1)]
    res = minimize_scalar(lambda t: -float(f(t)), bounds=(a, b), method="bounded",
                          options={"xatol": 1e-12})
    xb = float(res.x)
    return xb, float(f(xb)), j in (0, n - 1)


@dataclass
class HiddenPeakModel:


    sub1: Substring
    sub2_of_G: Callable[[float], Substring]
    V_D: float
    n1: int = 1
    k: int = 1


    def onset_current(self, G2):

        return float(self.sub2_of_G(G2).i_from_v(-self.V_D))

    def string(self, G2):
        clamp = IdealClamp(self.V_D)
        n = self.n1 + self.k
        return SeriesString(subs=(self.sub1,) * self.n1 + (self.sub2_of_G(G2),) * self.k, bypass=(clamp,) * n)

    def voltage(self, I, G2):

        I = np.asarray(I, dtype=float)
        s2 = self.sub2_of_G(G2)
        return (self.n1 * np.maximum(self.sub1.v_from_i(I), -self.V_D)
                + self.k * np.maximum(s2.v_from_i(I), -self.V_D))

    def current(self, V, G2, iters=80):

        from .string import _bisect_decreasing
        return _bisect_decreasing(lambda I: self.voltage(I, G2), V, 0.0, 1.2 * self.sub1.I_L + 1.0, iters=iters)

    def shared_voltage(self, I):

        return self.n1 * self.sub1.v_from_i(I) - self.k * self.V_D


    def low_peak(self, G2_lower=0.0):


        lo = self.onset_current(G2_lower) if G2_lower > 0 else 0.0
        hi = self.sub1.I_L * 0.99999
        f = lambda I: np.asarray(I) * self.shared_voltage(I)
        I_L, P_L, edge = _argmax_on(f, lo, hi)
        return dict(I=I_L, V=float(self.shared_voltage(I_L)), P=P_L, on_boundary=edge)

    def high_peak(self, G2):

        s2 = self.sub2_of_G(G2)
        I_u = self.onset_current(G2)
        f = lambda I: np.asarray(I) * (self.n1 * self.sub1.v_from_i(I) + self.k * s2.v_from_i(I))
        I_H, P_H, edge = _argmax_on(f, 0.0, I_u)
        V_H = float(self.n1 * self.sub1.v_from_i(I_H) + self.k * s2.v_from_i(I_H))
        return dict(I=I_H, V=V_H, P=P_H, on_boundary=edge)


    def G2_for_ratio(self, ratio, P_L, G_lo=1.0, G_hi=None):

        G_hi = G_hi if G_hi is not None else 1.5 * 1000.0
        g = lambda G: self.high_peak(G)["P"] - ratio * P_L
        return brentq(g, G_lo, G_hi, xtol=1e-9)

    def G2_hide(self, I_L):

        g = lambda G: self.onset_current(G) - I_L
        return brentq(g, 1.0, 2000.0, xtol=1e-9)

    def check_voltage(self, G2_eps):
        return float(self.shared_voltage(self.onset_current(G2_eps)))


    def loss_integral_shared(self, I_from, I_to, P_ref, n=20001):

        I = np.linspace(I_from, I_to, n)
        V = self.shared_voltage(I)
        loss = P_ref - I * V
        return float(np.trapezoid(loss, V))

    def full_scan_integral(self, G2, P_ref, V_min=0.0, n=20001):


        if self.n1 == 1 and self.k == 1:
            st = self.string(G2)
            V_oc = float(st.voltage(0.0))
            V = np.linspace(V_min, V_oc, n)
            I = st.current(V)
        else:
            V_oc = float(self.voltage(0.0, G2))
            V = np.linspace(V_min, V_oc, n)
            I = self.current(V, G2)
        return float(np.trapezoid(P_ref - I * V, V)), V_min, V_oc

    def loss_integral_shared_quad(self, I_from, I_to, P_ref):

        from scipy.integrate import quad
        f = lambda I: (P_ref - I * float(self.shared_voltage(I))) * self.n1 * float(self.sub1.dv_di(I))
        val, _ = quad(f, I_from, I_to, epsabs=1e-10, epsrel=1e-10, limit=200)
        return float(val)
