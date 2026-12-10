from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
BASE = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9069_OEDI/data/"


def verify(path, expected):
    with path.open("rb") as source:
        actual = file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path.name}: {actual}")


def string_current_files(directory):
    directory = Path(directory)
    expected = {
        f"c01{combiner:02d}_s{channel:02d}.csv"
        for combiner, count in enumerate((13, 12, 12), start=1)
        for channel in range(1, count + 1)
    }
    actual = {path.name for path in directory.glob("c01*_s*.csv") if path.is_file()}
    if actual != expected:
        missing = ", ".join(sorted(expected - actual)) or "none"
        extra = ", ".join(sorted(actual - expected)) or "none"
        raise ValueError(f"PVDAQ string inputs in {directory}: missing {missing}, unexpected {extra}. "
                         "Check this directory and run python tools/fetch_pvdaq.py.")
    return [directory / name for name in sorted(expected)]


def main():
    destination = ROOT / "data" / "raw" / "pvdaq9069"
    destination.mkdir(parents=True, exist_ok=True)
    files = json.loads((ROOT / "data" / "pvdaq_files.json").read_text(encoding="utf-8"))
    for entry in files:
        path = destination / entry["file"]
        if path.exists():
            verify(path, entry["sha256"])
            continue
        with NamedTemporaryFile(dir=destination, delete=False) as output:
            temporary = Path(output.name)
        try:
            with urlopen(BASE + quote(entry["object"]), timeout=180) as incoming, temporary.open("wb") as output:
                copyfileobj(incoming, output)
            verify(temporary, entry["sha256"])
            temporary.replace(path)
            print(path.name, flush=True)
        finally:
            temporary.unlink(missing_ok=True)
    string_current_files(destination)


if __name__ == "__main__":
    main()
