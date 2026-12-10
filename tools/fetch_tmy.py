import hashlib
import json
from pathlib import Path

from pvlib.iotools import get_pvgis_tmy


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/raw/tmy"
    sites = json.loads((directory / "sources.json").read_text())
    register = json.loads((root / "data/input_register.json").read_text())
    columns = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
    for city, site in sites.items():
        path = directory / f"{city}.csv"
        expected = register["input_files"][path.relative_to(root).as_posix()]["sha256"]
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        meteo = site["meteo"]
        data, _, _, _ = get_pvgis_tmy(
            site["lat"], site["lon"], startyear=meteo["year_min"],
            endyear=meteo["year_max"], usehorizon=meteo["use_horizon"],
            outputformat="json", map_variables=True,
        )
        csv = data[columns].to_csv(lineterminator="\n").encode("utf-8")
        if hashlib.sha256(csv).hexdigest() != expected:
            raise ValueError(f"PVGIS response for {city} differs from the archived study input.")
        path.write_bytes(csv)
        print(path.name)


if __name__ == "__main__":
    main()
