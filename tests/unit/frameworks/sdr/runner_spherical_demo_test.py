from pathlib import Path
import csv
import numpy as np

from tbp.monty.frameworks.sdr.runner_spherical_demo import run

def test_runner_generates_metrics(tmp_path: Path):
    out = tmp_path / "metrics.csv"
    run(episodes=1, steps=5, out_csv=out)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 5
    # Basic field presence
    for field in ["entropy","peakiness","jaccard_recon","A_FP_deg"]:
        assert field in rows[0]
    # Entropy should be non-negative and may decrease
    entropies = [float(r["entropy"]) for r in rows]
    assert all(e >= 0 for e in entropies)
