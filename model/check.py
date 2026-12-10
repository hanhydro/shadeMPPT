from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hidden import HiddenPeakModel


def kl_binary(alpha):

    return (1 - 2 * alpha) * np.log((1 - alpha) / alpha)


def hp_probability(alpha, delta, n_gamma=2000):


    g_max = np.log((1 - alpha) / alpha)
    gam = np.linspace(delta * 1.0001, max(g_max, delta * 1.0002), n_gamma)
    c = 1 - alpha - alpha * np.exp(gam) - np.exp(-(gam - delta) ** 2 / (4 * delta))
    return float(max(c.max(), 0.0))


@dataclass
class CheckLimits:
    hm: HiddenPeakModel
    P_L: float
    V_L: float
    G_null: float
    G_th: float
    G_eps: float
    V_oc: float
    n: int = 6001
    V: np.ndarray = field(init=False)

    def __post_init__(self):
        self.V_eps = self.hm.check_voltage(self.G_eps)

        below = np.linspace(self.V_L, self.V_eps, max(self.n // 6, 201))
        above = np.linspace(self.V_eps, self.V_oc * 0.9999, self.n)[1:]
        self.V = np.concatenate([below, above])
        self.n = len(self.V)
        self.I_null = self.hm.string(self.G_null).current(self.V)
        self.I_th = self.hm.string(self.G_th).current(self.V)
        self.I_eps = self.hm.string(self.G_eps).current(self.V)
        self.loss = np.clip(self.P_L - self.V * self.I_null, 0.0, None)
        dV = np.diff(self.V)
        self._cum_loss = np.concatenate([[0.0], np.cumsum(0.5 * (self.loss[1:] + self.loss[:-1]) * dV)])
        self.i_eps = len(below) - 1

    def info(self, sigma, pair="null"):

        I0 = self.I_null if pair == "null" else self.I_th
        return (self.I_eps - I0) ** 2 / (2 * sigma ** 2)

    def travel(self, s_max):

        return 2 * self._cum_loss / s_max

    def lower_amortized(self, sigma, delta_s, s_max, alpha):
        d = self.info(sigma)
        k = self.i_eps
        trav = self.travel(s_max)[k]
        mask = (np.arange(self.n) > k) & (d > 0)
        r_star = float(np.min(self.loss[mask] / d[mask])) if mask.any() else np.inf
        return (1 - 2 * alpha) * trav + kl_binary(alpha) * delta_s * r_star

    def path_cost(self, info_needed, sigma, delta_s, s_max):

        d = self.info(sigma)
        trav = self.travel(s_max)
        dV = np.diff(self.V)
        cum_d = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * dV)])
        info_travel = 2 * cum_d / (s_max * delta_s)
        ratio = np.where(d > 0, self.loss / np.where(d > 0, d, 1.0), np.inf)
        best_ratio = np.minimum.accumulate(ratio)
        J = np.arange(self.i_eps, self.n)
        extra = np.maximum(0.0, info_needed - info_travel[J]) * delta_s * best_ratio[J]
        cost = trav[J] + np.where(np.isfinite(extra), extra, np.inf)
        return float(np.min(cost))

    def lower_high_probability(self, sigma, delta_s, s_max, alpha, n_delta=60):
        g_max = np.log((1 - alpha) / alpha)
        best = 0.0
        for delta in np.geomspace(1e-3, g_max, n_delta):
            c = hp_probability(alpha, delta)
            if c > 0:
                best = max(best, c * self.path_cost(delta, sigma, delta_s, s_max))
        return best

    def upper_sprt_wald(self, sigma, delta_s, s_max, alpha):

        mu_th, mu_e, mu0 = self.I_th, self.I_eps, self.I_null
        gap = mu_e - mu_th
        drift = gap / sigma ** 2 * (mu0 - 0.5 * (mu_e + mu_th))
        A = np.log((1 - alpha) / alpha)
        with np.errstate(divide="ignore", invalid="ignore"):
            EN = np.where(drift < 0, np.maximum(1.0, (1 - 2 * alpha) * A / -drift), np.inf)

        finite = np.isfinite(EN)
        dwell = np.where(finite, np.where(finite, EN, 0.0) * delta_s * self.loss, np.inf)
        cost = self.travel(s_max) + dwell
        cost[: self.i_eps + 1] = np.inf
        j = int(np.argmin(cost))
        return float(cost[j]), float(self.V[j]), float(EN[j])
