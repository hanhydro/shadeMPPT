from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .sdm import K_B, Q_E, lambertw_exp, thermal_voltage


@dataclass(frozen=True)
class IdealClamp:

    V_D: float


@dataclass(frozen=True)
class ActiveBypass:

    R_on: float
    R_off: float = 1e9
    tc_per_K: float = 0.004

    def current(self, u):
        u = np.asarray(u, dtype=float)
        return np.where(u < 0, -u / self.R_on, -u / self.R_off)

    def dcurrent_du(self, u):
        u = np.asarray(u, dtype=float)
        return np.where(u < 0, -1.0 / self.R_on, -1.0 / self.R_off)

    def forward_voltage(self, I_D):
        return np.asarray(I_D, dtype=float) * self.R_on


@dataclass(frozen=True)
class Diode:

    I_s: float
    n: float
    R_D: float
    T_c: float = 25.0
    phi_B: float = 0.65
    xti: float = 2.0

    @property
    def nVt(self):
        return self.n * float(thermal_voltage(self.T_c))

    def current(self, u):
        w = -np.asarray(u, dtype=float)
        nVt = self.nVt
        if self.R_D == 0.0:
            return self.I_s * np.expm1(w / nVt)
        L = np.log(self.I_s * self.R_D / nVt) + (w + self.I_s * self.R_D) / nVt
        return nVt / self.R_D * lambertw_exp(L) - self.I_s

    def dcurrent_du(self, u):

        I_D = self.current(u)
        return -1.0 / (self.nVt / np.maximum(I_D + self.I_s, 1e-300) + self.R_D)

    def forward_voltage(self, I_D):
        I_D = np.asarray(I_D, dtype=float)
        return self.nVt * np.log1p(I_D / self.I_s) + I_D * self.R_D

    def at_temperature(self, T_c):


        T0, T1 = self.T_c + 273.15, T_c + 273.15
        n = self.n
        scale = (T1 / T0) ** (self.xti / n) * np.exp(-(self.phi_B * Q_E / (n * K_B)) * (1.0 / T1 - 1.0 / T0))
        return replace(self, I_s=self.I_s * float(scale), T_c=T_c)

    @classmethod
    def from_datasheet(cls, V_F, I_F, n, R_D, T_c=25.0, phi_B=0.65, xti=2.0):

        nVt = n * float(thermal_voltage(T_c))
        I_s = I_F / np.expm1((V_F - I_F * R_D) / nVt)
        return cls(I_s=float(I_s), n=n, R_D=R_D, T_c=T_c, phi_B=phi_B, xti=xti)
