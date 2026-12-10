import glob
import gzip
import io
import json
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

SRC, OUT = "/duramat", "data/raw/enphase_cache"
YEAR = sys.argv[1] if len(sys.argv) > 1 else "2015"


def gzip_name(path):
    with open(path, "rb") as f:
        head = f.read(512)
    if head[:2] != b"\x1f\x8b" or not head[3] & 0x08:
        return None
    i = 10
    if head[3] & 0x04:
        i += 2 + int.from_bytes(head[10:12], "little")
    return head[i:head.index(b"\x00", i)].decode("latin-1")


def inventory():
    sites, infos = {}, {}
    for city in sorted(os.listdir(SRC)):
        for path in sorted(glob.glob(os.path.join(SRC, city, "*"))):
            if path.endswith(".txt"):
                continue
            if os.path.getsize(path) < 20000:
                text = open(path, encoding="latin-1").read()
                if text.startswith("Enphase Site ID"):
                    infos[city] = pd.read_csv(io.StringIO(text)).iloc[:, :8]
                continue
            name = None
            if zipfile.is_zipfile(path):
                names = [n for n in zipfile.ZipFile(path).namelist() if n.endswith(".csv")]
                name, kind = (names[0] if names else None), "zip"
            else:
                name, kind = gzip_name(path), "gzip"
            if not name:
                continue
            sid = int("".join(c for c in name.split("_")[-1 if "readings" in name else 0] if c.isdigit()))
            if sid not in sites:
                sites[sid] = dict(site=sid, city=city, path=path, kind=kind, member=name)
    return sites, infos


def extract(job):
    sid, rec = job
    out = os.path.join(OUT, f"site_{sid}_{YEAR}.npz")
    if os.path.exists(out):
        return dict(site=sid, cached=True)
    if rec["kind"] == "zip":
        handle = zipfile.ZipFile(rec["path"]).open(rec["member"])
    else:
        handle = gzip.open(rec["path"], "rb")
    parts = []
    for chunk in pd.read_csv(handle, usecols=[0, 1, 5, 6], header=0, names=["serial", "t", "V", "I"], dtype={"t": str},
                             chunksize=2_000_000, low_memory=False):
        keep = chunk["t"].str.startswith(YEAR) & (pd.to_numeric(chunk["I"], errors="coerce") > 0)
        if keep.any():
            parts.append(chunk[keep])
    if not parts:
        return dict(site=sid, rows=0)
    d = pd.concat(parts)
    d["t"] = pd.to_datetime(d["t"], utc=True, format="mixed")
    d["V"], d["I"] = pd.to_numeric(d["V"], errors="coerce"), pd.to_numeric(d["I"], errors="coerce")
    d = d.dropna().drop_duplicates(["serial", "t"])
    V = d.pivot(index="t", columns="serial", values="V").astype("float32")
    I = d.pivot(index="t", columns="serial", values="I").astype("float32").reindex_like(V)
    np.savez_compressed(out, t=V.index.values.astype("datetime64[ns]").astype("int64"), serial=V.columns.values.astype("int64"),
                        V=V.values, I=I.values)
    return dict(site=sid, rows=len(d), modules=V.shape[1], times=V.shape[0])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sites, infos = inventory()
    meta = []
    for sid, rec in sorted(sites.items()):
        info = infos.get(rec["city"])
        row = info[info["Enphase Site ID"] == sid] if info is not None else None
        m = dict(rec)
        if row is not None and len(row):
            r = row.iloc[0]
            m.update(lat=float(r["Latitude"]), lon=float(r["Longitude"]), inverters=int(r["Inverter Count"]),
                     family=str(r["Inverter Family"]), module_maker=str(r["PV Module Manufacturer"]),
                     module_model=str(r["PV Module Model"]))
        meta.append(m)
    with Pool(8) as pool:
        res = {r["site"]: r for r in pool.map(extract, sorted(sites.items()))}
    for m in meta:
        m.update(res.get(m["site"], {}))
    json.dump(dict(year=YEAR, sites=meta, info_cities=sorted(infos)), open(os.path.join(OUT, f"inventory_{YEAR}.json"), "w"),
              indent=1, default=str)
    for m in meta:
        print(m["city"], m["site"], m.get("family"), m.get("module_model"), m.get("rows"), m.get("modules"), m.get("times"),
              "cached" if m.get("cached") else "")
    print(len(meta), "sites")
