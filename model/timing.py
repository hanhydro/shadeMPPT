from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hidden import HiddenPeakModel


@dataclass
class HiddenProfile:
    G1: float
    G_s: float
    P_rated: float
    P_L: float
    G_th: float
    G_eps: float
    G_hide: float
    G_grid: np.ndarray
    delta_grid: np.ndarray

    def delta(self, G):

        G = np.asarray(G, dtype=float)
        d = np.interp(G, self.G_grid, self.delta_grid)
        return np.where((G > self.G_th) & (G < self.G_hide), np.maximum(d, 0.0), 0.0)


class NoHiddenWindow(Exception):
    pass


def build_profile(hm: HiddenPeakModel, G_s, G1, eps, n=80):
    low = hm.low_peak(G_s)
    P_rated = hm.high_peak(G1)["P"]
    G_hide = hm.G2_hide(low["I"])
    P_hide = hm.high_peak(0.99999 * G_hide)["P"]


    if hm.high_peak(1.0)["P"] >= low["P"]:
        raise NoHiddenWindow("high-voltage peak is better at every shade level")
    if P_hide <= low["P"]:
        raise NoHiddenWindow("no better peak exists while the shaded part is bypassed")
    G_th = hm.G2_for_ratio(1.0, low["P"], G_hi=0.99999 * G_hide)
    G_eps = hm.G2_for_ratio(1 + eps, low["P"], G_hi=0.99999 * G_hide) if P_hide > (1 + eps) * low["P"] else np.inf
    G = np.linspace(G_th, 0.99999 * G_hide, n)
    d = np.array([hm.high_peak(g)["P"] - low["P"] for g in G])
    return HiddenProfile(G1=G1, G_s=G_s, P_rated=P_rated, P_L=low["P"], G_th=G_th, G_eps=G_eps, G_hide=G_hide,
                         G_grid=G, delta_grid=d), low


def _first_detection(t_start, h, phases):

    return t_start + np.mod(phases - t_start, h)


def ramp_event(prof: HiddenProfile, T_c, policy, h=None, n_phase=2000, n_t=4000):

    t = np.linspace(0.0, T_c, n_t)
    G = prof.G_s + (prof.G1 - prof.G_s) * t / T_c
    d = prof.delta(G)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(t))])
    to_t = lambda g: np.clip((g - prof.G_s) / (prof.G1 - prof.G_s) * T_c, 0.0, T_c)
    t_th, t_hide = to_t(prof.G_th), to_t(prof.G_hide)
    E_total = float(np.interp(t_hide, t, cum) - np.interp(t_th, t, cum))
    if policy == "none":
        return E_total, 0.0
    t_start = t_th if policy == "full" else to_t(prof.G_eps) if np.isfinite(prof.G_eps) else np.inf
    if not np.isfinite(t_start) or t_start >= t_hide:
        return E_total, 0.0
    phases = (np.arange(n_phase) + 0.5) / n_phase * h
    t_det = _first_detection(t_start, h, phases)
    stop = np.minimum(t_det, t_hide)
    E = np.interp(stop, t, cum) - np.interp(t_th, t, cum)
    return float(E.mean()), float(np.mean(t_det < t_hide))


def parked_event(prof: HiddenProfile, G_p, D, policy, h=None, n_phase=2000):

    dp = float(prof.delta(G_p))
    if dp <= 0 or policy == "none":
        return dp * D, 0.0
    detectable = G_p > prof.G_th if policy == "full" else G_p >= prof.G_eps
    if not detectable:
        return dp * D, 0.0
    phases = (np.arange(n_phase) + 0.5) / n_phase * h
    return float(dp * np.minimum(phases, D).mean()), float(np.mean(phases < D))


def scan_energies(hm: HiddenPeakModel, prof: HiddenProfile, low, V_min_frac, t_sweep, check_overhead=1.4):


    V_oc = float(hm.voltage(0.0, prof.G1))
    s = V_oc / t_sweep
    full_sh, _, _ = hm.full_scan_integral(prof.G_s, prof.P_L, V_min=V_min_frac * V_oc, n=6001)
    full_un, _, _ = hm.full_scan_integral(prof.G1, prof.P_rated, V_min=V_min_frac * V_oc, n=6001)
    E_check = np.inf
    if np.isfinite(prof.G_eps):
        E_check = check_overhead * 2 * hm.loss_integral_shared_quad(low["I"], hm.onset_current(prof.G_eps), prof.P_L) / s
    return 2 * full_sh / s, 2 * full_un / s, E_check
