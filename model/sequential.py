from __future__ import annotations

import numpy as np

from .check import CheckLimits


def _window_means(cl: CheckLimits, V_path, I_grid):

    return np.interp(V_path, cl.V, I_grid).mean(axis=1)


def simulate(cl: CheckLimits, G_true, sigma, delta_s, s_max, alpha, V_d, moving, n_trials=20000,
             k_max=20000, seed=0, n_sub=16):
    rng = np.random.default_rng(seed)
    hm = cl.hm
    I_true = hm.string(G_true).current(cl.V) if G_true not in (cl.G_null,) else cl.I_null
    loss_true = np.clip(cl.P_L - cl.V * I_true, 0.0, None)
    t_d = (V_d - cl.V_L) / s_max
    n_travel = int(np.ceil(t_d / delta_s))

    k = np.arange(k_max)
    t_sub = (k[:, None] + (np.arange(n_sub)[None, :] + 0.5) / n_sub) * delta_s
    V_path = np.minimum(cl.V_L + s_max * t_sub, V_d)
    mu_th = _window_means(cl, V_path, cl.I_th)
    mu_e = _window_means(cl, V_path, cl.I_eps)
    mu_true = _window_means(cl, V_path, I_true)
    if not moving:
        use = (k * delta_s) >= t_d
    else:
        use = np.ones(k_max, dtype=bool)
    a = np.where(use, (mu_e - mu_th) / sigma ** 2, 0.0)
    b = np.where(use, 0.5 * (mu_e + mu_th), 0.0)
    A = np.log((1 - alpha) / alpha)

    t_end = (k + 1) * delta_s
    V_end = np.minimum(cl.V_L + s_max * t_end, V_d)
    dt = delta_s / n_sub
    loss_sub = np.interp(V_path, cl.V, loss_true).sum(axis=1) * dt
    out_energy = np.cumsum(loss_sub)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (loss_true[1:] + loss_true[:-1]) * np.diff(cl.V))])
    ret_energy = np.interp(V_end, cl.V, cum) / s_max
    energy_at = out_energy + ret_energy

    first = 0 if moving else int(np.argmax(use))

    S = np.zeros(n_trials)
    decided = np.zeros(n_trials, dtype=bool)
    decision = np.zeros(n_trials, dtype=int)
    stop = np.full(n_trials, k_max - 1)
    for j in range(k_max):
        if a[j] != 0.0:
            y = mu_true[j] + sigma * rng.standard_normal(n_trials)
            S = np.where(decided, S, S + a[j] * (y - b[j]))
        up, dn = (~decided) & (S >= A), (~decided) & (S <= -A)
        if j >= first:
            decision[up], decision[dn] = 1, -1
            stop[up | dn] = j
            decided |= up | dn
        if decided.all():
            break
    trunc = ~decided
    decision[trunc] = np.where(S[trunc] >= 0, 1, -1)
    energy = energy_at[stop]
    return dict(p_better=float(np.mean(decision == 1)), mean_energy=float(energy.mean()),
                se_energy=float(energy.std(ddof=1) / np.sqrt(n_trials)), mean_samples=float(np.mean(stop + 1)),
                truncated=int(trunc.sum()), n_travel_samples=n_travel)
