from __future__ import annotations

import datetime as _dt
import json
import os
import platform
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if hasattr(x, "__dataclass_fields__"):
        return {k: _jsonable(getattr(x, k)) for k in x.__dataclass_fields__}
    return x


def _code_fingerprint(case_dir: Path):


    import hashlib
    import shutil
    import sys

    root = RESULTS.parent
    out = {"model": {}}
    script = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else None
    if script and script.is_file():
        out["script"] = str(script.relative_to(root)) if root in script.parents else str(script)
        out["script_sha256"] = hashlib.sha256(script.read_bytes()).hexdigest()
        shutil.copyfile(script, case_dir / "script_snapshot.py")
    for f in sorted((root / "model").glob("*.py")):
        out["model"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


class Run:
    def __init__(self, case: str, title: str, study: str, params: dict):
        self.case = case
        self.dir = RESULTS / case
        self.dir.mkdir(parents=True, exist_ok=True)
        import matplotlib, pvlib, scipy
        self.record = {
            "code": _code_fingerprint(self.dir),
            "case": case,
            "title": title,
            "study": study,
            "started": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
            "git_dirty": os.environ.get("GIT_DIRTY", "unknown"),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pvlib": pvlib.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "params": _jsonable(params),
            "outputs": {},
            "checks": [],
        }

    def output(self, name: str, value):
        self.record["outputs"][name] = _jsonable(value)

    def check(self, name: str, value, criterion: str, passed: bool):
        self.record["checks"].append(
            {"name": name, "value": _jsonable(value), "criterion": criterion, "passed": bool(passed)}
        )
        flag = "PASS" if passed else "FAIL"
        print(f"[{flag}] {name}: {value} ({criterion})")

    def path(self, filename: str) -> Path:
        return self.dir / filename

    def save(self):
        checks = self.record["checks"]
        self.record["all_checks_passed"] = all(c["passed"] for c in checks) if checks else None
        self.record["finished"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        with open(self.dir / "run.json", "w") as f:
            json.dump(self.record, f, indent=2)
        n_fail = sum(not c["passed"] for c in checks)
        print(f"{self.case}: {len(checks)} checks, {n_fail} failed. Record saved to results/{self.case}/run.json")
