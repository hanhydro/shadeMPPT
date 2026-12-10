from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pvlib
from matplotlib.path import Path

from .rooftop import (ArrayLayout, Obstacle, beam_transmission, cylinder, group_irradiance, half_cut_irradiance,
                      roof_basis, shadow_polygon, sky_blocking, sphere)

KINDS = ("chimney", "vent", "pole", "tree", "building")
KIND_P = (0.20, 0.30, 0.15, 0.25, 0.10)
PITCH_DEG = (18.4, 22.6, 26.6, 30.3, 33.7)
AZIMUTHS = ((180.0, 0.4), (135.0, 0.2), (225.0, 0.2), (90.0, 0.1), (270.0, 0.1))
ALBEDO = 0.2


def prism(corners_xy, z0, z1, kind, n_z=30, porosity=0.0):

    zs = np.linspace(z0, z1, n_z)
    pts = np.array([[x, y, z] for z in zs for x, y in corners_xy])
    return Obstacle(kind, pts, porosity)


@dataclass
class Scene:
    tilt: float
    azimuth: float
    eave_height: float
    obstacles: list
    layout: ArrayLayout

    @property
    def basis(self):
        return roof_basis(self.tilt, self.azimuth)


def clear_of_array(p, half_w, basis, W, H, gap=0.05):


    ex, ey, n = basis
    c = np.array([[p[0] + sx * half_w, p[1] + sy * half_w] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    P = np.column_stack([c, -(n[0] * c[:, 0] + n[1] * c[:, 1]) / n[2]])
    fp = np.column_stack([P @ ex, P @ ey])
    lo, hi = np.array([-gap, -gap]), np.array([W + gap, H + gap])
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    if not (((fp >= lo) & (fp <= hi)).all(axis=1).any() or Path(fp).contains_points(rect).any()):
        return p
    xr, yr = p @ ex, p @ ey
    shifts = ([np.array([lo[0] - fp[:, 0].max(), 0.0])] if xr < 0 else []) + \
             ([np.array([hi[0] - fp[:, 0].min(), 0.0])] if xr > W else []) + \
             ([np.array([0.0, lo[1] - fp[:, 1].max()])] if yr < 0 else []) + \
             ([np.array([0.0, hi[1] - fp[:, 1].min()])] if yr > H else [])
    if not shifts:
        return p
    d = min(shifts, key=lambda v: np.abs(v).sum())
    return p + d[0] * ex + d[1] * ey


def draw_scene(rng, lam, layout=None, fixed_kinds=None):

    layout = layout or ArrayLayout()
    tilt = float(rng.choice(PITCH_DEG))
    az = float(rng.choice([a for a, _ in AZIMUTHS], p=[p for _, p in AZIMUTHS]))
    eave_h = float(rng.choice([3.0, 6.0], p=[0.6, 0.4]))
    ex, ey, n = roof_basis(tilt, az)
    W, H = layout.width, layout.height
    roof = lambda xr, yr: xr * ex + yr * ey
    z_ground = -0.5 * ey[2] - eave_h
    face = np.array([np.sin(np.radians(az)), np.cos(np.radians(az)), 0.0])
    center = roof(W / 2, H / 2)

    def ground_point(max_angle, d_lo, d_hi):
        a = np.radians(rng.uniform(-max_angle, max_angle))
        u = np.cos(a) * face + np.sin(a) * ex
        return center[:2] + rng.uniform(d_lo, d_hi) * u[:2]

    def roof_point(x_lo, x_hi, y_lo, y_hi, margin):
        for _ in range(200):
            xr, yr = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
            if not (-margin < xr < W + margin and -margin < yr < H + margin):
                return roof(xr, yr)
        return roof(x_lo, y_lo)

    obstacles = []

    def make(kind):
        if kind == "chimney":
            p = roof_point(-2.5, W + 2.5, -0.3, H + 1.0, 0.3)
            w, h = rng.uniform(0.5, 0.9), rng.uniform(0.6, 1.5)
            p = clear_of_array(p, w / 2, (ex, ey, n), W, H)
            c = [(p[0] + sx * w / 2, p[1] + sy * w / 2) for sx in (-1, 1) for sy in (-1, 1)]
            obstacles.append(prism(c, p[2] - 0.6, p[2] + h, "chimney"))
        elif kind == "vent":
            p = roof_point(-1.0, W + 1.0, -0.3, H + 0.8, 0.1)
            r, h = rng.uniform(0.04, 0.08), rng.uniform(0.3, 0.8)
            obstacles.append(cylinder(p[0], p[1], r, p[2] - 0.3, p[2] + h, kind="vent"))
        elif kind == "pole":
            q = ground_point(75, 4, 15)
            obstacles.append(cylinder(q[0], q[1], rng.uniform(0.12, 0.18), z_ground, z_ground + rng.uniform(7, 11), kind="pole"))
        elif kind == "tree":
            q = ground_point(90, 5, 20)
            r = rng.uniform(1.5, 4.0)
            zc = z_ground + max(rng.uniform(5, 12), r + 1.5)
            obstacles.append(sphere(q[0], q[1], zc, r, porosity=rng.uniform(0.1, 0.4), kind="tree"))
            obstacles.append(cylinder(q[0], q[1], 0.15, z_ground, zc, kind="trunk"))
        else:
            q = ground_point(60, 8, 18)
            h = rng.uniform(4, 9)
            fx, ux = face[:2], ex[:2]
            c = [tuple(q + sx * 5.0 * ux + sy * 4.0 * fx) for sx in (-1, 1) for sy in (-1, 1)]
            obstacles.append(prism(c, z_ground, z_ground + h, "building"))

    if fixed_kinds is None:
        for _ in range(rng.poisson(lam)):
            make(rng.choice(KINDS, p=KIND_P))
    else:
        for kind in fixed_kinds:
            make(kind)
    return Scene(tilt, az, eave_h, obstacles, layout)


def year_irradiance(tmy, lat, lon, step_min=5, year=2015, extra=()):


    t = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:59", freq=f"{step_min}min", tz="UTC")
    key = lambda idx: (idx.month * 100 + idx.day) * 1440 + idx.hour * 60 + idx.minute
    hourly = tmy.copy()
    hourly.index = key(hourly.index) + 30
    hourly = hourly[~hourly.index.duplicated()].sort_index()
    k = key(t)
    out = {c: np.interp(k, hourly.index.values, hourly[c].values) for c in ("ghi", "dni", "dhi") + tuple(extra)}
    sp = pvlib.solarposition.get_solarposition(t, lat, lon)
    return t, sp, out


def measured_irradiance(data, lat, lon, step_min=1, altitude=None, max_gap_min=30):


    t = pd.date_range(data.index[0].floor("D"), data.index[-1].ceil("D") - pd.Timedelta(minutes=step_min),
                      freq=f"{step_min}min", tz="UTC")
    d = data[["ghi", "dni", "dhi"]].reindex(t).clip(lower=0.0)
    d = d.interpolate(limit=max_gap_min // step_min, limit_area="inside").fillna(0.0)
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, altitude=altitude)
    return t, sp, {c: d[c].values for c in ("ghi", "dni", "dhi")}


def run_scene(scene, t, sp, irr, min_elev=3.0, half_cut=False):


    lay = scene.layout
    aoi = pvlib.irradiance.aoi(scene.tilt, scene.azimuth, sp["apparent_zenith"].values, sp["azimuth"].values)
    beam = irr["dni"] * np.clip(np.cos(np.radians(aoi)), 0, None)
    sky = irr["dhi"] * (1 + np.cos(np.radians(scene.tilt))) / 2
    ground = irr["ghi"] * ALBEDO * (1 - np.cos(np.radians(scene.tilt))) / 2
    diff = sky + ground
    day = (sp["apparent_elevation"].values > min_elev) & (beam + diff > 20)
    idx = np.nonzero(day)[0]
    sun = np.stack([np.sin(np.radians(sp["azimuth"].values)) * np.cos(np.radians(sp["apparent_elevation"].values)),
                    np.cos(np.radians(sp["azimuth"].values)) * np.cos(np.radians(sp["apparent_elevation"].values)),
                    np.sin(np.radians(sp["apparent_elevation"].values))], axis=1)
    basis = scene.basis
    ex, ey, nrm = basis
    s_r = np.stack([sun[idx] @ ex, sun[idx] @ ey, sun[idx] @ nrm], axis=1)
    lo, hi = lay.samples.min(axis=0), lay.samples.max(axis=0)

    hits = np.zeros((len(idx), len(scene.obstacles)), bool)
    front = (s_r[:, 2] > 1e-6) & (beam[idx] > 20)
    for j, o in enumerate(scene.obstacles):
        P = np.stack([o.points @ ex, o.points @ ey, o.points @ nrm], axis=1)
        P = P[P[:, 2] > 1e-6]
        if len(P) < 3:
            continue
        for c0 in range(0, len(idx), 4000):
            sl = slice(c0, c0 + 4000)
            f = front[sl]
            sz = np.where(f, s_r[sl, 2], 1.0)
            X = P[None, :, 0] - P[None, :, 2] * (s_r[sl, 0] / sz)[:, None]
            Y = P[None, :, 1] - P[None, :, 2] * (s_r[sl, 1] / sz)[:, None]
            hits[sl, j] = f & (X.max(1) >= lo[0]) & (X.min(1) <= hi[0]) & (Y.max(1) >= lo[1]) & (Y.min(1) <= hi[1])
    n_cells = len(lay.cells_xy)
    ones = np.ones(n_cells)
    sb = sky_blocking(lay, scene.obstacles, basis)
    sb_sum = float(sb.sum())
    g = np.empty((len(idx), lay.n_groups))
    gh = np.empty((len(idx), lay.n_groups)) if half_cut else None
    lost = 0.0
    for m, k in enumerate(idx):
        trans, rows = ones, None
        if hits[m].any():
            polys = [(shadow_polygon(scene.obstacles[j].points, sun[k], basis), scene.obstacles[j].porosity)
                     for j in np.nonzero(hits[m])[0]]
            if half_cut:
                trans, rows = beam_transmission(lay, polys, rows=True)
            else:
                trans = beam_transmission(lay, polys)
            lost += beam[k] * float(np.sum(1.0 - trans))
        lost += sky[k] * sb_sum
        g[m], _ = group_irradiance(lay, beam[k], sky[k] * (1.0 - sb) + ground[k], trans)
        if half_cut:
            gh[m] = half_cut_irradiance(lay, beam[k], sky[k] * (1.0 - sb) + ground[k], rows)
    total = float(np.sum(beam[idx] + diff[idx])) * n_cells
    out = (day, (beam + diff)[day], beam[day], g, (lost / total if total > 0 else 0.0))
    return out + (gh,) if half_cut else out


def module_power(table, g_mod):

    idx = np.clip(np.rint(g_mod / table.dG).astype(int), 0, len(table.G) - 1)
    return (table.I[None, :] * table.U[idx].sum(axis=1)).max(axis=1)


def module_events(scene, day, Gu, g, t, sp, lon, table, P_un_by_level, step_min, shaded_ratio=0.9):


    n_mod = scene.layout.rows * scene.layout.cols
    gm = g.reshape(len(g), n_mod, 3)
    P = np.empty((len(g), n_mod))
    P[:] = P_un_by_level[np.clip(np.rint(Gu / table.dG).astype(int), 0, len(table.G) - 1)][:, None]
    pairs = np.argwhere((gm < Gu[:, None, None] - 1.0).any(axis=2))
    for c0 in range(0, len(pairs), 5000):
        pr = pairs[c0:c0 + 5000]
        P[pr[:, 0], pr[:, 1]] = module_power(table, gm[pr[:, 0], pr[:, 1]])
    ref = np.median(P, axis=1)
    tt = t[day]
    elev = sp["apparent_elevation"].values[day]
    ok = (Gu > 150) & (elev > 10) & (ref > 0)
    r = np.where(ok[:, None], P / np.where(ref > 0, ref, 1)[:, None], 1.0)
    local = tt.tz_convert(None) + pd.to_timedelta(lon / 15.0, unit="h")
    solar_h = (local.hour + local.minute / 60).values
    dnum = (local.normalize() - local.normalize().min()).days.values
    qbin = np.floor(solar_h * 4).astype(int)
    gap = np.diff(tt.values).astype("timedelta64[s]").astype(float)
    events = []
    for j in range(n_mod):
        sh = ok & (r[:, j] < shaded_ratio)
        if not sh.any():
            continue
        idx = np.nonzero(sh)[0]
        slots = set(zip(dnum[idx].tolist(), qbin[idx].tolist()))
        br = np.nonzero((np.diff(idx) > 1) | (gap[idx[:-1]] > 60 * step_min + 1))[0]
        starts, ends = np.concatenate([[0], br + 1]), np.concatenate([br, [len(idx) - 1]])
        for a, b in zip(starts, ends):
            n = b - a + 1
            if n < 2:
                continue
            k0, k1 = idx[a], idx[b]
            e = dict(module=j, minutes=step_min * n, depth=float(1 - r[k0:k1 + 1, j].min()), solar_h=float(solar_h[k0]),
                     recurring=None)
            if e["minutes"] >= 30:
                d0, q0 = int(dnum[k0]), int(qbin[k0])
                hits = sum(any((d0 + dd, q0 + dq) in slots for dq in (-2, -1, 0, 1, 2)) for dd in (-3, -2, -1, 1, 2, 3))
                e["recurring"] = hits >= 3
            events.append(e)
    return events, n_mod * len(np.unique(dnum[ok])) / 365.0


def peer_statistics(scene, day, Gu, g, t, sp, lon, table, P_un_by_level, step_min, shaded_ratio=0.9):


    n_mod = scene.layout.rows * scene.layout.cols
    gm = g.reshape(len(g), n_mod, 3)
    P = np.empty((len(g), n_mod))
    P[:] = P_un_by_level[np.clip(np.rint(Gu / table.dG).astype(int), 0, len(table.G) - 1)][:, None]
    pairs = np.argwhere((gm < Gu[:, None, None] - 1.0).any(axis=2))
    for c0 in range(0, len(pairs), 5000):
        pr = pairs[c0:c0 + 5000]
        P[pr[:, 0], pr[:, 1]] = module_power(table, gm[pr[:, 0], pr[:, 1]])
    ref = np.median(P, axis=1)
    tt = t[day]
    elev = sp["apparent_elevation"].values[day]
    ok = (Gu > 150) & (elev > 10) & (ref > 0)
    r = np.where(ok[:, None], P / np.where(ref > 0, ref, 1)[:, None], 1.0)
    hi = ok & (ref >= np.percentile(ref[ok], 75)) if ok.any() else ok
    cal = np.median(r[hi], axis=0) if hi.any() else np.ones(n_mod)
    r = np.where(ok[:, None], r / np.where(cal > 0, cal, 1)[None, :], 1.0)
    deficit = float(np.sum(((1 - r) * ref[:, None])[ok]) / max(np.sum(ref[ok]) * n_mod, 1e-9))
    local = tt.tz_convert(None) + pd.to_timedelta(lon / 15.0, unit="h")
    solar_h = (local.hour + local.minute / 60).values
    dnum = (local.normalize() - local.normalize().min()).days.values
    qbin = np.floor(solar_h * 4).astype(int)
    gap = np.diff(tt.values).astype("timedelta64[s]").astype(float)
    events = []
    for j in range(n_mod):
        sh = ok & (r[:, j] < shaded_ratio)
        if not sh.any():
            continue
        idx = np.nonzero(sh)[0]
        slots = set(zip(dnum[idx].tolist(), qbin[idx].tolist()))
        br = np.nonzero((np.diff(idx) > 1) | (gap[idx[:-1]] > 60 * step_min + 1))[0]
        starts, ends = np.concatenate([[0], br + 1]), np.concatenate([br, [len(idx) - 1]])
        for a, b in zip(starts, ends):
            n = b - a + 1
            if n < 2:
                continue
            k0, k1 = idx[a], idx[b]
            e = dict(module=j, minutes=step_min * n, depth=float(1 - r[k0:k1 + 1, j].min()), solar_h=float(solar_h[k0]),
                     recurring=None)
            if e["minutes"] >= 30:
                d0, q0 = int(dnum[k0]), int(qbin[k0])
                hits = sum(any((d0 + dd, q0 + dq) in slots for dq in (-2, -1, 0, 1, 2)) for dd in (-3, -2, -1, 1, 2, 3))
                e["recurring"] = hits >= 3
            events.append(e)
    return events, n_mod * len(np.unique(dnum[ok])) / 365.0, deficit
