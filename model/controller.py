from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from model.tracker import _climb, _integral


@dataclass
class Observation:
    k: int
    minute: float
    V: float
    I: float
    P: float
    p_ref: float | None


@dataclass
class Agent:
    name: str
    stop_vmax: float = 0.0
    cum_trigger: float = 0.0
    legacy: bool = False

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
    op_energy: float = 0.0
    recent: list = field(default_factory=list)
    episodes: list = field(default_factory=list)
    trace: list = None
    _ep: dict = None
    reasons: dict = field(default_factory=dict)

    def start_day(self, k, minute):
        pass

    def decide(self, obs, truth=None):
        return 'none', 0

    def searched(self, obs, P_before, P_after, cost, why):
        pass

    def checked(self, obs, cost, found, seen):
        pass


@dataclass
class FixedSchedule(Agent):

    scan_every: int = 0
    check_every: int = 0
    phase: int = 0
    gate: float = 0.0
    legacy: bool = True
    log: list = None
    _last: float = None

    def searched(self, obs, P_before, P_after, cost, why):
        if self.log is not None and why == 4 and self._last is not None:
            self.log.append((obs.minute, obs.minute - self._last, P_after - P_before, cost, P_before, obs.p_ref))
        self._last = obs.minute

    def decide(self, obs, truth=None):
        k = obs.k
        if self.scan_every and (k - self.phase) % self.scan_every == 0 and \
                (not self.gate or obs.P < self.gate * truth['p_ref']):
            return 'search', 4
        if self.check_every and truth['bypassed'] and (k - self.phase) % self.check_every == 0:
            return 'check_legacy', 0
        return 'none', 0


class GroupModel:


    def __init__(self, table, n_groups):
        self.N = n_groups
        self.V_D = table.V_D
        self.I = table.I
        self.G = table.G
        self.U = table.U
        P = table.I[None, :] * np.maximum(table.U, 0.0)
        self.Imp = table.I[np.argmax(P, axis=1)]
        order = np.argsort(self.Imp, kind='stable')
        self._Imp_sorted, self._G_sorted = self.Imp[order], self.G[order]
        self._dG = float(self.G[1] - self.G[0])
        self._cond = self.U > -self.V_D + 1e-9
        last = self._cond.shape[1] - 1 - np.argmax(self._cond[:, ::-1], axis=1)
        self._onset = np.where(self._cond.any(axis=1), last, -1)

    def _lit(self, I_op):
        g = float(np.interp(I_op, self._Imp_sorted, self._G_sorted))
        return int(np.clip(np.rint(g / self._dG), 0, len(self.G) - 1))

    def check_target(self, V_op, I_op, P_op, k_hat, rel_error=0.0, eps=0.05, dv=0.125):


        k = int(min(max(round(k_hat), 1), self.N - 1))
        lit = (self.N - k) * self.U[self._lit(I_op)] * (1.0 + rel_error)
        occ = lit - k * self.V_D
        off = V_op - float(np.interp(I_op, self.I, occ))
        occ = occ + off
        Vs = (lit + off)[None, :] + k * self.U
        PH = np.where(self._cond & (Vs > 0), self.I[None, :] * Vs, -np.inf).max(axis=1)
        ok = np.flatnonzero(PH >= (1.0 + eps) * P_op)
        if not ok.size or self._onset[ok[0]] < 0:
            return None
        m = ok[0]
        V_eps = float(occ[self._onset[m]])
        return occ, Vs[m], V_eps + dv

    def bypassed_groups(self, V_op, I_op, rel_error=0.0):


        g = float(np.interp(I_op, self._Imp_sorted, self._G_sorted))
        j = int(np.clip(np.rint(g / self._dG), 0, len(self.G) - 1))
        v_lit = float(np.interp(I_op, self.I, self.U[j])) * (1.0 + rel_error)
        if v_lit <= 0:
            return 0.0
        return (self.N * v_lit - V_op) / (v_lit + self.V_D)


@dataclass
class ControllerParams:
    level: str = 'L1'
    rule: str = 'V1'
    kappa: float = 1.0
    kappa_c: float = 1.0
    T_bg: int = 0
    H_cap: float = 15.0
    check: str = 'none'
    stop_rule: bool = True
    bin_min: int = 10
    half_life_days: float = 14.0
    prior_weight_min: float = 60.0
    gate_ratio: float = 0.9
    detect_frac: float = 0.0
    check_factor: float = 1.0
    bypass_error: float = 0.0
    bypass_threshold: float = 0.5
    check_budget_J: float = 0.0
    dwell_s: float = 0.0
    check_eps: float = 0.05
    check_dv: float = 0.125


class EnergyController(Agent):
    def __init__(self, name, params: ControllerParams, gm: GroupModel, prior_rate, prior_cost_per_W,
                 prior_check_rate=None, prior_check_cost_per_W=0.0, stop_vmax=0.0, seed=0):
        super().__init__(name=name, stop_vmax=stop_vmax if params.stop_rule else 0.0)
        self.p = params
        self.gm = gm
        nb = int(round(1440 / params.bin_min))
        ns = 2 if params.level == 'L2' else 1
        self.prior = np.broadcast_to(np.asarray(prior_rate, float), (ns, nb)).copy()
        self.prior_c = np.zeros((ns, nb)) if prior_check_rate is None else \
            np.broadcast_to(np.asarray(prior_check_rate, float), (ns, nb)).copy()
        self.Sg, self.St = np.zeros((ns, nb)), np.zeros((ns, nb))
        self.Cg, self.Ct = np.zeros((ns, nb)), np.zeros((ns, nb))
        self.dg, self.dt_, self.cg, self.ct = (np.zeros((ns, nb)) for _ in range(4))
        self.cost_per_W, self.cost_n = float(prior_cost_per_W), 1.0
        self.ccost_per_W, self.ccost_n = float(prior_check_cost_per_W), 1.0
        self.day_cost, self.day_ccost = [], []
        self.decay = 0.5 ** (1.0 / params.half_life_days)
        self.last_search = None
        self.last_check = None
        self.rng = np.random.default_rng(seed)
        self.err = 0.0
        self.day = -1
        self.bypass_calls, self.bypass_wrong = 0, 0
        self._pending = None
        self._target = None


    def _bin(self, minute):
        return int(minute // self.p.bin_min) % self.prior.shape[1]

    def _stratum(self, obs):
        if self.p.level != 'L2':
            return 0
        return 0 if obs.P < self.p.gate_ratio * obs.p_ref else 1

    def rate(self, s, b):
        m = self.p.prior_weight_min
        return (self.Sg[s, b] + m * self.prior[s, b]) / (self.St[s, b] + m)

    def check_rate(self, s, b):
        m = self.p.prior_weight_min
        return (self.Cg[s, b] + m * self.prior_c[s, b]) / (self.Ct[s, b] + m)

    def start_day(self, k, minute):
        if self.day >= 0:
            self.Sg = self.decay * self.Sg + self.dg
            self.St = self.decay * self.St + self.dt_
            self.Cg = self.decay * self.Cg + self.cg
            self.Ct = self.decay * self.Ct + self.ct
            for buf, attr in ((self.day_cost, 'cost'), (self.day_ccost, 'ccost')):
                if buf:
                    mean, n = getattr(self, attr + '_per_W'), getattr(self, attr + '_n')
                    n_new = self.decay * n + len(buf)
                    setattr(self, attr + '_per_W', (self.decay * n * mean + sum(buf)) / n_new)
                    setattr(self, attr + '_n', n_new)
        for a in (self.dg, self.dt_, self.cg, self.ct):
            a[:] = 0.0
        self.day_cost, self.day_ccost = [], []
        self.day += 1
        self.err = self.p.bypass_error * self.rng.uniform(-1.0, 1.0) if self.p.bypass_error else 0.0
        self.last_search = None
        self.last_check = None


    def decide(self, obs, truth=None):
        if self.last_search is None:
            return 'none', 0
        dt = obs.minute - self.last_search
        if self.p.T_bg and dt >= self.p.T_bg:
            return 'search', 8
        s, b = self._stratum(obs), self._bin(obs.minute)
        r = max(self.rate(s, b), 0.0)
        C = self.cost_per_W * obs.P
        H = self.p.H_cap if not self.p.T_bg else max(min(self.p.H_cap, self.p.T_bg - dt), 0.0)
        if self.p.rule == 'V1':
            if r * dt * H * 60.0 > self.p.kappa * C:
                return 'search', 7
        elif r > 0 and C > 0:
            h = math.sqrt(2.0 * C / (r / 60.0)) / 60.0
            if dt >= self.p.kappa * h:
                return 'search', 7
        if self.p.check != 'none':
            k_hat = self.gm.bypassed_groups(obs.V, obs.I, self.err)
            bypassed = k_hat >= self.p.bypass_threshold
            if truth is not None:
                self.bypass_calls += 1
                self.bypass_wrong += int(bypassed != truth['bypassed'])
            if bypassed:
                since = obs.minute - (self.last_check if self.last_check is not None else self.last_search)
                value = max(self.check_rate(s, b), 0.0) * since * H * 60.0
                if self.p.check_budget_J > 0 or value > self.p.kappa_c * self.ccost_per_W * obs.P:
                    if self.p.check == 'model':
                        self._target = self.gm.check_target(obs.V, obs.I, obs.P, k_hat, self.err, self.p.check_eps,
                                                            self.p.check_dv)
                        if self._target is None:
                            return 'none', 0
                    self._pending = (s, b, since, value / self.p.kappa_c if self.p.kappa_c > 0 else value)
                    return 'check', 0
        return 'none', 0

    def check_budget(self):
        if self.p.check_budget_J > 0:
            return self.p.check_budget_J
        return 0.5 * self._pending[3]

    def searched(self, obs, P_before, P_after, cost, why):
        if cost > 0 and P_before > 0:
            self.day_cost.append(cost / P_before)


        if why in (7, 8) and self.last_search is not None:
            s, b = self._stratum(obs), self._bin(obs.minute)
            self.dg[s, b] += P_after - P_before
            self.dt_[s, b] += max(obs.minute - self.last_search, 1.0)
        if why == 5 and self._pending is not None:
            s, b, since, _ = self._pending
            self.cg[s, b] += P_after - P_before
            self.ct[s, b] += max(since, 1.0)
            self._pending = None
        self.last_search = obs.minute
        self.last_check = obs.minute

    def checked(self, obs, cost, found, seen):
        if obs.P > 0:
            self.day_ccost.append(cost / obs.P)
        if not found and self._pending is not None:
            s, b, since, _ = self._pending
            self.ct[s, b] += max(since, 1.0)
            self._pending = None
        self.last_check = obs.minute


def observe_check(V, P, valid, i, lo, P_op, budget_out, s, factor, detect_frac, dwell=0.0):


    j, c_out, seen = i, 0.0, P_op
    found = False
    while j - 1 >= lo and valid[j - 1]:
        d0, d1 = max(P_op - P[j], 0.0), max(P_op - P[j - 1], 0.0)
        seg = factor * 0.5 * (d0 + d1) * abs(V[j - 1] - V[j]) / s
        if c_out + seg > budget_out:
            break
        c_out += seg
        j -= 1
        seen = max(seen, P[j])
        if P[j] > (1.0 + detect_frac) * P_op:
            found = True
            break
    cost = c_out if found else 2.0 * c_out
    if dwell > 0:
        cost += dwell * max(P_op - P[j], 0.0)
    return found, cost, seen


def observe_check_fast(V, P, valid, i, lo, P_op, budget_out, s, factor, detect_frac, dwell=0.0):


    j, c_out, seen = i, 0.0, P_op
    found = False
    thr = (1.0 + detect_frac) * P_op
    f = factor * 0.5
    while j - 1 >= lo and valid[j - 1]:
        pj, pn = P[j], P[j - 1]
        d0 = P_op - pj
        d0 = d0 if d0 > 0.0 else 0.0
        d1 = P_op - pn
        d1 = d1 if d1 > 0.0 else 0.0
        seg = f * (d0 + d1) * abs(V[j - 1] - V[j]) / s
        if c_out + seg > budget_out:
            break
        c_out += seg
        j -= 1
        if pn > seen:
            seen = pn
        if pn > thr:
            found = True
            break
    cost = c_out if found else 2.0 * c_out
    if dwell > 0:
        d = P_op - P[j]
        cost += dwell * (d if d > 0.0 else 0.0)
    return found, cost, seen


def model_check(V, P, valid, I, i, lo, P_op, s, target, factor, dwell=0.0):


    occ, Vm, V_t = target
    j, c_out, seen = i, 0.0, P_op
    while V[j] < V_t and j - 1 >= lo and valid[j - 1]:
        d0, d1 = max(P_op - P[j], 0.0), max(P_op - P[j - 1], 0.0)
        c_out += factor * 0.5 * (d0 + d1) * abs(V[j - 1] - V[j]) / s
        j -= 1
        seen = max(seen, P[j])
    found = False
    if V[j] >= V_t:
        if j + 1 < len(V) and V[j + 1] < V_t:
            I_meas = I[j] + (V[j] - V_t) / (V[j] - V[j + 1]) * (I[j + 1] - I[j])
        else:
            I_meas = I[j]
        I_occ = float(np.interp(V_t, occ[::-1], I[::-1]))
        I_eps = float(np.interp(V_t, Vm[::-1], I[::-1]))
        found = I_eps > I_occ and I_meas - I_occ > 0.5 * (I_eps - I_occ)
    cost = c_out if found else 2.0 * c_out
    if dwell > 0:
        cost += dwell * max(P_op - P[j], 0.0)
    return found, cost, seen


def run_agents(table, g, new_day, V_min, V_oc, agents, dt=60.0, t_sweep=1.0, eps=0.05, trigger=0.10, overhead=1.4,
               drop=0.15, drop_window=10, p_ref=None, minute=None, tables=None, which=None, curve=None):


    s = V_oc / t_sweep
    clamp = -table.V_D + 1e-9
    e_ideal = 0.0
    n_steps = len(g) if curve is None else len(new_day)
    for k in range(n_steps):
        if new_day[k]:
            for a in agents:
                a.start_day(k, None if minute is None else float(minute[k]))
        if curve is None:
            tab = table if tables is None else tables[which[k]]
            idx = np.clip(np.rint(g[k] / tab.dG).astype(int), 0, len(tab.G) - 1)
            uniq, cnt = np.unique(idx, return_counts=True)
            V = (cnt[:, None] * tab.U[uniq]).sum(axis=0)
            rows = tab.U[uniq]
        else:
            V, rows = curve(k)
        P = table.I * V
        valid = (V >= V_min) & (P > 0)
        if not valid.any():
            for a in agents:
                a.p_prev = 0.0
            continue
        Pv = np.where(valid, P, -np.inf)
        ig = int(np.argmax(Pv))
        vi = np.nonzero(valid)[0]
        lo, hi = int(vi[0]), int(vi[-1])
        e_ideal += P[ig] * dt
        lists = None
        for a in agents:
            searched, why = False, 0
            if a.i < 0 or new_day[k]:
                a.i, searched, why = ig, True, 1
                a.recent = []
            else:
                a.i = lo + int(np.argmin(np.abs(V[lo:hi + 1] - a.v)))
                a.i = _climb(P, valid, a.i)
            P_op = P[a.i]
            if not searched and a.p_prev > 0 and abs(P_op - a.p_prev) > trigger * a.p_prev:
                searched, why = True, 2
            if not searched and drop and a.recent and P_op < (1 - drop) * max(a.recent):
                searched, why = True, 3
            if not searched and a.cum_trigger and a.p_search > 0 and abs(P_op - a.p_search) > a.cum_trigger * a.p_search:
                searched, why = True, 6
            bypassed = bool(np.any(rows[:, a.i] <= clamp))
            obs = Observation(k=k, minute=float(minute[k]) if minute is not None else float(k), V=float(V[a.i]),
                              I=float(table.I[a.i]), P=float(P_op),
                              p_ref=float(p_ref[k]) if (p_ref is not None and (a.legacy or a.p.level == 'L2')) else None)
            P_before = P_op
            if not searched:
                truth = dict(bypassed=bypassed, p_ref=None if p_ref is None else float(p_ref[k]))
                action, reason = a.decide(obs, truth if a.legacy else dict(bypassed=bypassed))
                if action == 'search':
                    searched, why = True, reason
                elif action == 'check_legacy':
                    j = a.i
                    while j - 1 >= 0 and valid[j - 1] and P[j - 1] <= P[j]:
                        j -= 1
                    c = overhead * 2 / s * _integral(V, np.clip(P_op - P, 0, None), j, a.i)
                    a.checks += 1
                    a.check_energy += c
                    a.energy -= c
                    if P[ig] >= (1 + eps) * P_op and ig < a.i:
                        searched, why = True, 5
                elif action == 'check':
                    if a.p.check == 'model':
                        found, c, seen = model_check(V, P, valid, table.I, a.i, lo, P_op, s, a._target,
                                                     a.p.check_factor, a.p.dwell_s)
                    else:
                        if lists is None:
                            lists = (V.tolist(), P.tolist(), valid.tolist())
                        found, c, seen = observe_check_fast(*lists, a.i, lo, P_op, a.check_budget(), s,
                                                            a.p.check_factor, a.p.detect_frac, a.p.dwell_s)
                    a.checks += 1
                    a.check_energy += c
                    a.energy -= c
                    hook = getattr(a, 'legs_hook', None)
                    if hook is not None:
                        hook('check', V=V, P=P, valid=valid, i=a.i, lo=lo, P_op=P_op, s=s, found=found, cost=c)
                    a.checked(obs, c, found, seen)
                    if found:
                        searched, why = True, 5
            if searched:
                c = 0.0
                if not new_day[k]:
                    top = lo
                    if a.stop_vmax:
                        top = max(lo, int(np.searchsorted(table.I, P[ig] / a.stop_vmax)))
                    c = 2 / s * _integral(V, np.clip(P_op - P, 0, None), top, hi)
                    a.scans += 1
                    a.scan_energy += c
                    a.energy -= c
                    hook = getattr(a, 'legs_hook', None)
                    if hook is not None:
                        hook('search', V=V, P=P, i=a.i, top=top, hi=hi, ig=ig, P_op=P_op, s=s, cost=c, why=why)
                a.i = ig
                P_op = P[ig]
                a.p_search = P_op
                bypassed = bool(np.any(rows[:, a.i] <= clamp))
                a.reasons[why] = a.reasons.get(why, 0) + 1
                a.searched(obs, P_before, P_op, c, why)
            a.bypassed_steps += bypassed
            hidden = bypassed and P[ig] > (1 + eps) * P_op and ig < a.i
            if hidden:
                a.hidden_steps += 1
                if a._ep is None:
                    a._ep = dict(start=k, steps=0, missed=0.0, profile=[])
                a._ep["steps"] += 1
                a._ep["missed"] += (P[ig] - P_op) * dt
                a._ep["profile"].append(float(P[ig] - P_op))
            gap = (P[ig] - P_op) * dt
            if hidden:
                a.hidden_missed += gap
            elif P[ig] > (1 + eps) * P_op:
                a.other_missed_steps += 1
                a.other_missed += gap
            else:
                a.submargin_missed += gap
            if not hidden and a._ep is not None:
                a._ep["end"] = "search" if searched else "self"
                a.episodes.append(a._ep)
                a._ep = None
            a.energy += P_op * dt
            a.op_energy += P_op * dt
            if a.trace is not None:
                a.trace.append((k, a.i, ig, P_op, float(P[ig]), bypassed, why))
            a.p_prev = P_op
            a.v = float(V[a.i])
            a.recent = (a.recent + [P_op])[-drop_window:] if not searched else [P_op]
    for a in agents:
        if a._ep is not None:
            a._ep["end"] = "open"
            a.episodes.append(a._ep)
            a._ep = None
    return e_ideal
