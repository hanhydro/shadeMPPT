import calendar
import io
import json
import os
import sys
import urllib.request

import pandas as pd

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2021
URL = "https://midcdmz.nlr.gov/apps/data_api.pl?site=BMS&begin={b}&end={e}"
COLS = {"Global CMP22 (vent/cor) [W/m^2]": "ghi", "Direct CHP1-1 [W/m^2]": "dni", "Diffuse CM22-1 (vent/cor) [W/m^2]": "dhi"}
OUT = "data/raw/midc_bms"
os.makedirs(OUT, exist_ok=True)
parts = []
for m in range(1, 13):
    b, e = f"{YEAR}{m:02d}01", f"{YEAR}{m:02d}{calendar.monthrange(YEAR, m)[1]:02d}"
    d = pd.read_csv(io.BytesIO(urllib.request.urlopen(URL.format(b=b, e=e), timeout=600).read()))
    hh, mm = divmod(d["MST"].astype(int), 100)
    t = (pd.to_datetime(d["Year"].astype(str), format="%Y") + pd.to_timedelta(d["DOY"] - 1, unit="D")
         + pd.to_timedelta(hh * 60 + mm, unit="min") + pd.Timedelta(hours=7)).dt.tz_localize("UTC")
    part = d[list(COLS)].rename(columns=COLS)
    part.index = t
    parts.append(part)
    print(b, e, len(part), int(part.isna().any(axis=1).sum()), "rows with gaps")
data = pd.concat(parts)
data = data[~data.index.duplicated()].sort_index()
data.index.name = "time(UTC)"
data.to_csv(os.path.join(OUT, f"bms_{YEAR}.csv"), float_format="%.2f")
json.dump(dict(station="NREL/NLR SRRL BMS, Golden, Colorado", lat=39.742, lon=-105.18, elevation_m=1828.8, year=YEAR,
               columns=COLS, rows=len(data), url=URL, annual_ghi_kwh_m2=float(data["ghi"].clip(lower=0).sum() / 60 / 1000)),
          open(os.path.join(OUT, "sources.json"), "w"), indent=1)
print(len(data), "rows", round(float(data["ghi"].clip(lower=0).sum() / 60 / 1000), 1), "kWh/m2")
