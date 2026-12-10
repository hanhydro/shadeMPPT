from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import lambertw

K_B = 1.380649e-23
Q_E = 1.602176634e-19


def thermal_voltage(T_c):

    return K_B * (np.asarray(T_c, dtype=float) + 273.15) / Q_E


def lambertw_exp(L):

    L = np.asarray(L, dtype=float)
    flat = np.atleast_1d(L).ravel()
    w = np.empty_like(flat)
    small = flat < 300.0
    if np.any(small):
        w[small] = lambertw(np.exp(flat[small])).real
    big = ~small
    if np.any(big):
        Lb = flat[big]
        wb = Lb - np.log(Lb)
        for _ in range(10):
            wb = wb - (wb + np.log(wb) - Lb) / (1.0 + 1.0 / wb)
        w[big] = wb
    return w.reshape(L.shape) if L.shape else w[0]


@dataclass(frozen=True)
class Substring:
    I_L: float
    I_0: float
    R_s: float
    R_sh: float
    a: float

    def v_from_i(self, I):

        I = np.asarray(I, dtype=float)
        b = self.I_L + self.I_0 - I
        L = np.log(self.I_0 * self.R_sh / self.a) + b * self.R_sh / self.a
        x = b * self.R_sh - self.a * lambertw_exp(L)
        return x - I * self.R_s

    def i_from_v(self, u):

        u = np.asarray(u, dtype=float)
        Rs, Rsh, a = self.R_s, self.R_sh, self.a
        g = Rs + Rsh
        L = np.log(Rs * Rsh * self.I_0 / (a * g)) + Rsh * (Rs * (self.I_L + self.I_0) + u) / (a * g)
        return (Rsh * (self.I_L + self.I_0) - u) / g - (a / Rs) * lambertw_exp(L)

    def di_dv(self, u):

        u = np.asarray(u, dtype=float)
        x = u + self.i_from_v(u) * self.R_s
        k = self.I_0 / self.a * np.exp(x / self.a) + 1.0 / self.R_sh
        return -k / (1.0 + self.R_s * k)

    def dv_di(self, I):

        u = self.v_from_i(I)
        x = u + np.asarray(I, dtype=float) * self.R_s
        return -1.0 / (self.I_0 / self.a * np.exp(x / self.a) + 1.0 / self.R_sh) - self.R_s

    @property
    def v_oc(self):
        return float(self.v_from_i(0.0))

    @property
    def i_sc(self):
        return float(self.i_from_v(0.0))
