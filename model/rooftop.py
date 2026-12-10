from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path
from scipy.spatial import ConvexHull, QhullError

from .params import cec_substring


def roof_basis(tilt_deg, azimuth_deg):

    b, g = np.radians(tilt_deg), np.radians(azimuth_deg)
    face = np.array([np.sin(g), np.cos(g), 0.0])
    ex = np.array([np.cos(g), -np.sin(g), 0.0])
    ey = -face * np.cos(b) + np.array([0.0, 0.0, np.sin(b)])
    n = face * np.sin(b) + np.array([0.0, 0.0, np.cos(b)])
    return ex, ey, n


def sun_vectors(azimuth_deg, elevation_deg):

    a, h = np.radians(np.asarray(azimuth_deg, float)), np.radians(np.asarray(elevation_deg, float))
    return np.stack([np.sin(a) * np.cos(h), np.cos(a) * np.cos(h), np.sin(h)], axis=-1)


def roof_height_enu(x, y, basis):

    _, _, n = basis
    return -(n[0] * x + n[1] * y) / n[2]


@dataclass
class Obstacle:
    kind: str
    points: np.ndarray
    porosity: float = 0.0


def box(cx, cy, wx, wy, z0, z1, kind="box"):
    xs, ys, zs = [cx - wx / 2, cx + wx / 2], [cy - wy / 2, cy + wy / 2], [z0, z1]
    return Obstacle(kind, np.array([[x, y, z] for x in xs for y in ys for z in zs]))


def cylinder(cx, cy, r, z0, z1, kind="cylinder", n_ang=16, n_z=24):
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    zs = np.linspace(z0, z1, n_z)
    pts = [[cx + r * np.cos(a), cy + r * np.sin(a), z] for z in zs for a in ang]
    return Obstacle(kind, np.array(pts))


def sphere(cx, cy, cz, r, porosity=0.0, kind="sphere", n=300):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    pts = np.stack([cx + r * np.cos(th) * np.sin(phi), cy + r * np.sin(th) * np.sin(phi), cz + r * np.cos(phi)], axis=1)
    return Obstacle(kind, pts, porosity)


def shadow_polygon(points_enu, sun_enu, basis, eps=1e-6):

    ex, ey, n = basis
    s = np.array([sun_enu @ ex, sun_enu @ ey, sun_enu @ n])
    if s[2] <= eps:
        return None
    P = np.stack([points_enu @ ex, points_enu @ ey, points_enu @ n], axis=1)
    P = P[P[:, 2] > eps]
    if len(P) < 3:
        return None
    xy = P[:, :2] - (P[:, 2] / s[2])[:, None] * s[None, :2]
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    return xy[hull.vertices]


@dataclass
class ArrayLayout:


    rows: int = 2
    cols: int = 5
    mod_w: float = 0.992
    mod_h: float = 1.650
    gap: float = 0.02
    cell: float = 0.156
    sub: int = 3
    cells_xy: np.ndarray = field(init=False)
    samples: np.ndarray = field(init=False)
    group_of_cell: np.ndarray = field(init=False)
    module_of_group: np.ndarray = field(init=False)
    half_of_cell: np.ndarray = field(init=False)

    def __post_init__(self):
        mx = (self.mod_w - 6 * self.cell) / 2
        my = (self.mod_h - 10 * self.cell) / 2
        centers, groups, halves = [], [], []
        g0 = 0
        for r in range(self.rows):
            for c in range(self.cols):
                x0, y0 = c * (self.mod_w + self.gap), r * (self.mod_h + self.gap)
                for cy in range(10):
                    for cx in range(6):
                        centers.append([x0 + mx + (cx + 0.5) * self.cell, y0 + my + (cy + 0.5) * self.cell])
                        groups.append(g0 + cx // 2)
                        halves.append(int(cy >= 5))
                g0 += 3
        self.cells_xy = np.array(centers)
        self.group_of_cell = np.array(groups)
        self.half_of_cell = np.array(halves)
        self.module_of_group = np.arange(g0) // 3
        off = (np.arange(self.sub) + 0.5) / self.sub - 0.5
        dx, dy = np.meshgrid(off * self.cell, off * self.cell)
        self.samples = (self.cells_xy[:, None, :] + np.stack([dx.ravel(), dy.ravel()], axis=1)[None, :, :]).reshape(-1, 2)

    @property
    def n_groups(self):
        return int(self.group_of_cell.max()) + 1

    @property
    def width(self):
        return self.cols * self.mod_w + (self.cols - 1) * self.gap

    @property
    def height(self):
        return self.rows * self.mod_h + (self.rows - 1) * self.gap


def beam_transmission(layout, polygons, rows=False):


    n_s = layout.sub * layout.sub
    t = np.ones(len(layout.samples))
    lo, hi = layout.samples.min(axis=0), layout.samples.max(axis=0)
    for poly, por in polygons:
        if poly is None:
            continue
        if (poly[:, 0].max() < lo[0] or poly[:, 0].min() > hi[0] or poly[:, 1].max() < lo[1] or poly[:, 1].min() > hi[1]):
            continue
        inside = Path(poly).contains_points(layout.samples)
        if inside.any():
            t[inside] = np.minimum(t[inside], por)
    if rows:
        return t.reshape(-1, n_s).mean(axis=1), t.reshape(-1, layout.sub, layout.sub).mean(axis=2)
    return t.reshape(-1, n_s).mean(axis=1)


def sky_blocking(layout, obstacles, basis, n_dirs=256):


    ex, ey, n = basis
    k = np.arange(n_dirs) + 0.5
    u1, phi = k / n_dirs, np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(u1)
    local = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - u1)], axis=1)
    dirs = local[:, :1] * ex + local[:, 1:2] * ey + local[:, 2:3] * n
    dirs = dirs[dirs[:, 2] > 0]
    blocked = np.zeros(len(layout.cells_xy))
    if not obstacles or not len(dirs):
        return blocked
    for d in dirs:
        t = np.ones(len(layout.cells_xy))
        for o in obstacles:
            poly = shadow_polygon(o.points, d, basis)
            if poly is None:
                continue
            inside = Path(poly).contains_points(layout.cells_xy)
            if inside.any():
                t[inside] = np.minimum(t[inside], o.porosity)
        blocked += 1.0 - t
    return blocked / len(dirs)


def group_irradiance(layout, poa_beam, poa_diffuse, trans, sky_block=0.0):

    shaded = 1.0 - trans
    G_cell = poa_beam * trans + poa_diffuse * (1.0 - sky_block * shaded)
    g = np.full(layout.n_groups, np.inf)
    np.minimum.at(g, layout.group_of_cell, G_cell)
    return g, G_cell


def half_cut_irradiance(layout, poa_beam, poa_diffuse, rows=None):


    sub = layout.sub
    i = np.arange(sub)
    w_lo = np.clip(sub / 2 - i, 0.0, 1.0) / (sub / 2)
    w_hi = np.clip(i + 1 - sub / 2, 0.0, 1.0) / (sub / 2)
    t_lo = np.ones(len(layout.cells_xy)) if rows is None else rows @ w_lo
    t_hi = np.ones(len(layout.cells_xy)) if rows is None else rows @ w_hi
    G_half = np.minimum(poa_beam * t_lo + poa_diffuse, poa_beam * t_hi + poa_diffuse)
    g = np.full((layout.n_groups, 2), np.inf)
    np.minimum.at(g, (layout.group_of_cell, layout.half_of_cell), G_half)
    return g.mean(axis=1)


class CurveTable:


    def __init__(self, name, T, V_D, G_max=1400.0, dG=2.0, n_I=500, I_top=None):

        self.V_D = V_D
        self.G = np.arange(0.0, G_max + dG, dG)
        I_top = 1.05 * cec_substring(name, G_max, T).I_L if I_top is None else I_top
        self.I = np.linspace(0.0, I_top, n_I)
        U = np.empty((len(self.G), n_I))
        for k, g in enumerate(self.G):
            if g <= 0:
                U[k] = -V_D
                continue
            u = cec_substring(name, float(g), T).v_from_i(self.I)
            U[k] = np.maximum(np.where(np.isfinite(u), u, -np.inf), -V_D)
        self.U = U
        self.dG = dG

    def string_voltage(self, g):

        idx = np.clip(np.rint(np.asarray(g) / self.dG).astype(int), 0, len(self.G) - 1)
        uniq, cnt = np.unique(idx, return_counts=True)
        return (cnt[:, None] * self.U[uniq]).sum(axis=0)

    def peaks(self, g):

        P = self.I * self.string_voltage(g)
        i = np.arange(1, len(P) - 1)
        loc = i[(P[i] >= P[i - 1]) & (P[i] > P[i + 1]) & (P[i] > 0)]
        if len(P) > 1 and P[0] > P[1] and P[0] > 0:
            loc = np.concatenate([[0], loc])
        return P, loc
