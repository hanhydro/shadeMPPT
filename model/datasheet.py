from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .sdm import Substring

K_B, EG, DEGDT = 8.617333e-5, 1.121, -0.0002677


def params_at(p, G, T):

    Tk, Tr = T + 273.15, 298.15
    I_L = G / 1000.0 * (p["I_L"] + p["alpha_A"] * (T - 25.0))
    Eg = EG * (1 + DEGDT * (T - 25.0))
    I_0 = p["I_0"] * (Tk / Tr) ** 3 * np.exp(EG / (K_B * Tr) - Eg / (K_B * Tk))
    R_sh = p["R_sh"] * 1000.0 / max(G, 1e-6)
    return I_L, I_0, p["R_s"], R_sh, p["a"] * Tk / Tr


def _residual(V, I, I_L, I_0, R_s, R_sh, a):
    x = V + I * R_s
    return I_L - I_0 * np.expm1(x / a) - x / R_sh - I


def fit_sheet(d):


    alpha_A, n0 = d["alpha"] * d["i_sc"], 1.3 * d["cells"] * 0.025693

    def unpack(z):
        return dict(I_L=np.exp(z[0]), I_0=np.exp(z[1]), R_s=np.exp(z[2]), R_sh=np.exp(z[3]), a=np.exp(z[4]), alpha_A=alpha_A)

    def res(z):
        p = unpack(z)
        a0 = (p["I_L"], p["I_0"], p["R_s"], p["R_sh"], p["a"])
        x = d["v_mp"] + d["i_mp"] * p["R_s"]
        g = p["I_0"] / p["a"] * np.exp(x / p["a"]) + 1 / p["R_sh"]
        return [_residual(0.0, d["i_sc"], *a0) / d["i_sc"], _residual(d["v_oc"], 0.0, *a0) / d["i_sc"],
                _residual(d["v_mp"], d["i_mp"], *a0) / d["i_sc"], (d["i_mp"] + d["v_mp"] * -g / (1 + p["R_s"] * g)) / d["i_sc"],
                _residual(d["v_oc"] * (1 + d["beta"] * 10.0), 0.0, *params_at(p, 1000.0, 35.0)) / d["i_sc"]]

    z0 = np.log([d["i_sc"], d["i_sc"] / np.expm1(d["v_oc"] / n0), 0.3 * d["cells"] / 72, 300.0, n0])
    sol = least_squares(res, z0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
    return unpack(sol.x), float(np.max(np.abs(sol.fun)))


def string_curve(p, groups, Gs, T, V_D, n_I=6000):

    subs = []
    for G in Gs:
        I_L, I_0, R_s, R_sh, a = params_at(p, G, T)
        subs.append(Substring(I_L=I_L, I_0=I_0, R_s=R_s / groups, R_sh=R_sh / groups, a=a / groups))
    I = np.linspace(0.0, 0.999 * max(s.I_L for s in subs), n_I)
    u = np.array([np.maximum(s.v_from_i(I), -V_D) for s in subs])
    return I, u.sum(axis=0), u, subs
