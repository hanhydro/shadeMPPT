import json
from pathlib import Path


def main():
    record = Path(__file__).resolve().parent / "results" / "C092" / "run.json"
    outputs = json.loads(record.read_text(encoding="utf-8"))["outputs"]
    roofs = [roof for roof in outputs["roofs"] if roof["representation"] == "cells"]
    reference = sum(roof["e_ideal"] for roof in roofs)
    baseline = [roof["agents"]["trigger only"]["energy"] for roof in roofs]
    scanned = [roof["agents"]["scan 15 min"]["energy"] for roof in roofs]
    gains = sum(scan > trigger for scan, trigger in zip(scanned, baseline))
    losses = sum(scan < trigger for scan, trigger in zip(scanned, baseline))
    print(f"Cell-resolved comparison roofs: {len(roofs)}")
    print(f"Trigger-only loss: {100 * (1 - sum(baseline) / reference):.4f}%")
    print(f"Fifteen-minute scan loss: {100 * (1 - sum(scanned) / reference):.4f}%")
    print(f"Roofs gaining / losing energy: {gains} / {losses}")
    delta = sum(roof["agents"]["frozen L1"]["energy"] -
                roof["agents"]["scan 6 min, stop rule"]["energy"] for roof in roofs)
    comparison = outputs["summary"]["representations"]["cells"]["all 60"]["comparisons"]["L1"]
    lower, upper = comparison["interval_pct"]
    print(f"Terminal-measurement controller gain: {100 * delta / reference:.3f} percentage points")
    print(f"Recorded 95% roof-bootstrap interval: {lower:.3f} to {upper:.3f} percentage points")


if __name__ == "__main__":
    main()
