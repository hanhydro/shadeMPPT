from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pvlib

SHADE, MIN_DAYS, MIN_FACE, GAP_H, FAULTY = 0.9, 200, 3, 0.25, 0.10


def classify(rV, rI, rP, valid):

    shaded = valid & (rP < SHADE)
    cls = np.zeros(rP.shape, int)
    cls[valid] = 1
    cls[shaded] = 4
    cls[shaded & (rV >= 0.45) & (rV <= 0.78) & (rI >= 0.85)] = 2
    cls[shaded & (rV >= 0.9) & (rI < 0.85)] = 3
    return cls


def enphase_modules(cache="data/raw/enphase_cache", year="2015"):


    inv = json.load(open(os.path.join(cache, f"inventory_{year}.json")))
    for meta in inv["sites"]:
        path = os.path.join(cache, f"site_{meta['site']}_{year}.npz")
        if not os.path.exists(path) or not meta.get("lat"):
            continue
        fam = (meta.get("family") or "?").split()[0]
        z = np.load(path)
        t = pd.DatetimeIndex(z["t"].astype("datetime64[ns]"), tz="UTC")
        V, I = z["V"].astype(float), z["I"].astype(float)
        sp = pvlib.solarposition.get_solarposition(t, meta["lat"], meta["lon"])
        day = sp["apparent_elevation"].values > 10
        eot = pvlib.solarposition.equation_of_time_spencer71(t.dayofyear.values) / 60.0
        solar_h = ((t.hour.values + t.minute.values / 60 + meta["lon"] / 15 + eot) % 24)
        local = t.tz_convert(None) + pd.to_timedelta(meta["lon"] / 15.0, unit="h")
        dnum = ((local.normalize() - local.normalize().min()).days).values
        n_days = int(np.unique(dnum[day & (np.nanmedian(I, axis=1) > 1.0)]).size)
        hb = np.round(solar_h * 4) / 4
        prof = pd.DataFrame(np.where(day[:, None], I, np.nan)).groupby(hb).mean()
        cent = (prof.index.values[:, None] * prof.fillna(0).values).sum(0) / np.maximum(prof.fillna(0).values.sum(0), 1e-9)
        cnt = np.sum(np.isfinite(I) & day[:, None], axis=0)
        good = np.nonzero(np.isfinite(cent) & (cnt >= 0.5 * cnt.max()))[0]
        order = good[np.argsort(cent[good])]
        faces, cur = [], [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            if cent[b] - cent[a] > GAP_H:
                faces.append(cur)
                cur = []
            cur.append(b)
        faces.append(cur)
        faces = [f for f in faces if len(f) >= MIN_FACE]
        if n_days < MIN_DAYS or not faces:
            continue
        mods = []
        for f in faces:
            Vf, If = V[:, f], I[:, f]
            with np.errstate(all="ignore"):
                Vm, Im = np.nanmedian(Vf, axis=1), np.nanmedian(If, axis=1)
            ok = day & (Im > 1.0) & (Vm > 15.0)
            hi = ok & (Im >= np.nanpercentile(Im[ok], 75))
            cI = np.nanmedian(If[hi] / Im[hi, None], axis=0)
            cV = np.nanmedian(Vf[hi] / Vm[hi, None], axis=0)
            rI = If / (cI[None, :] * Im[:, None])
            rV = Vf / (cV[None, :] * Vm[:, None])
            rP = rI * rV
            valid = ok[:, None] & np.isfinite(rP)
            cls = classify(rV, rI, rP, valid)
            for j in range(len(f)):
                c = cls[:, j]
                if (c == 2).sum() > FAULTY * max((c > 0).sum(), 1):
                    continue
                mods.append((rV[:, j], rI[:, j], rP[:, j], c))
        yield meta, fam, mods, n_days
