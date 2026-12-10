from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Policy:
    name: str
    scan_every: int = 0
    check_every: int = 0
    phase: int = 0
    hold: str = "voltage"
    cum_trigger: float = 0.0
    gate: float = 0.0
    stop_vmax: float = 0.0
    p_search: float = 0.0
    i: int = -1
    v: float = 0.0
    p_prev: float = 0.0
    energy: float = 0.0
    scans: int = 0
    checks: int = 0
    scan_energy: float = 0.0
    check_energy: float = 0.0
    hidden_steps: int = 0
    other_missed_steps: int = 0
    bypassed_steps: int = 0
    hidden_missed: float = 0.0
    other_missed: float = 0.0
    submargin_missed: float = 0.0
    recent: list = field(default_factory=list)
    episodes: list = field(default_factory=list)
    trace: list = None
    _ep: dict = None


def _climb(P, valid, i):
    n = len(P)
    while i - 1 >= 0 and valid[i - 1] and P[i - 1] > P[i]:
        i -= 1
    while i + 1 < n and valid[i + 1] and P[i + 1] > P[i]:
        i += 1
    return i


def _integral(V, loss, lo, hi):

    if hi <= lo:
        return 0.0
    v, l = V[lo:hi + 1], loss[lo:hi + 1]
    return float(np.sum(0.5 * (l[1:] + l[:-1]) * np.abs(np.diff(v))))


def run_policies(table, g, new_day, V_min, V_oc, policies, dt=60.0, t_sweep=1.0, eps=0.05, trigger=0.10, overhead=1.4,
                 drop=0.15, drop_window=10, p_ref=None, tables=None, which=None):


    s = V_oc / t_sweep
    clamp = -table.V_D + 1e-9
    e_ideal = 0.0
    for k in range(len(g)):
        tab = table if tables is None else tables[which[k]]
        idx = np.clip(np.rint(g[k] / tab.dG).astype(int), 0, len(tab.G) - 1)
        uniq, cnt = np.unique(idx, return_counts=True)
        V = (cnt[:, None] * tab.U[uniq]).sum(axis=0)
        P = table.I * V
        valid = (V >= V_min) & (P > 0)
        if not valid.any():
            for p in policies:
                p.p_prev = 0.0
            continue
        Pv = np.where(valid, P, -np.inf)
        ig = int(np.argmax(Pv))
        vi = np.nonzero(valid)[0]
        lo, hi = int(vi[0]), int(vi[-1])
        e_ideal += P[ig] * dt
        for p in policies:
            searched, why = False, 0
            if p.i < 0 or new_day[k]:
                p.i, searched, why = ig, True, 1
                p.recent = []
            else:
                if p.hold == "voltage":
                    p.i = lo + int(np.argmin(np.abs(V[lo:hi + 1] - p.v)))
                else:
                    p.i = min(max(p.i, lo), hi)
                p.i = _climb(P, valid, p.i)
            P_op = P[p.i]
            if not searched and p.p_prev > 0 and abs(P_op - p.p_prev) > trigger * p.p_prev:
                searched, why = True, 2
            if not searched and drop and p.recent and P_op < (1 - drop) * max(p.recent):
                searched, why = True, 3
            if not searched and p.cum_trigger and p.p_search > 0 and abs(P_op - p.p_search) > p.cum_trigger * p.p_search:
                searched, why = True, 6
            if not searched and p.scan_every and (k - p.phase) % p.scan_every == 0 and \
                    (not p.gate or P_op < p.gate * p_ref[k]):
                searched, why = True, 4
            bypassed = bool(np.any(tab.U[uniq, p.i] <= clamp))
            if not searched and p.check_every and bypassed and (k - p.phase) % p.check_every == 0:
                j = p.i
                while j - 1 >= 0 and valid[j - 1] and P[j - 1] <= P[j]:
                    j -= 1
                c = overhead * 2 / s * _integral(V, np.clip(P_op - P, 0, None), j, p.i)
                p.checks += 1
                p.check_energy += c
                p.energy -= c
                if P[ig] >= (1 + eps) * P_op and ig < p.i:
                    searched, why = True, 5
            if searched:
                if not new_day[k]:
                    top = lo
                    if p.stop_vmax:
                        top = max(lo, int(np.searchsorted(table.I, P[ig] / p.stop_vmax)))
                    c = 2 / s * _integral(V, np.clip(P_op - P, 0, None), top, hi)
                    p.scans += 1
                    p.scan_energy += c
                    p.energy -= c
                p.i = ig
                P_op = P[ig]
                p.p_search = P_op
                bypassed = bool(np.any(tab.U[uniq, p.i] <= clamp))
            p.bypassed_steps += bypassed
            hidden = bypassed and P[ig] > (1 + eps) * P_op and ig < p.i
            if hidden:
                p.hidden_steps += 1
                if p._ep is None:
                    p._ep = dict(start=k, steps=0, missed=0.0, profile=[])
                p._ep["steps"] += 1
                p._ep["missed"] += (P[ig] - P_op) * dt
                p._ep["profile"].append(float(P[ig] - P_op))
            gap = (P[ig] - P_op) * dt
            if hidden:
                p.hidden_missed += gap
            elif P[ig] > (1 + eps) * P_op:
                p.other_missed_steps += 1
                p.other_missed += gap
            else:
                p.submargin_missed += gap
            if not hidden and p._ep is not None:
                p._ep["end"] = "search" if searched else "self"
                p.episodes.append(p._ep)
                p._ep = None
            p.energy += P_op * dt
            if p.trace is not None:
                p.trace.append((k, p.i, ig, P_op, float(P[ig]), bypassed, why))
            p.p_prev = P_op
            p.v = float(V[p.i])
            p.recent = (p.recent + [P_op])[-drop_window:] if not searched else [P_op]
    for p in policies:
        if p._ep is not None:
            p._ep["end"] = "open"
            p.episodes.append(p._ep)
            p._ep = None
    return e_ideal
