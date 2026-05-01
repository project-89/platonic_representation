"""reproduce_all.py — run every experiment from scratch and regenerate figures.

Assumes embeddings are already cached in embeddings/. To pull additional
encoders, see 01_compute_embeddings.py.

Order:
    02_headline_2x2          (Procrustes vs P+Lohe, in-sample vs held-out)
    03_dimensional_collapse  (D-sweep — headline plot)
    04_encoder_zoo           (pairwise + triangle closure)
    05_anchor_scaling        (n_anchors curve)
    06_pas_floor_ablation    (legality-corridor sweep)
    07_domain_holdout        (leave-one-domain-out)
    08_negative_control      (random rotation + noise sweep)
    plot_all                 (regenerate figures from data/)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "02_headline_2x2.py",
    "03_dimensional_collapse.py",
    "04_encoder_zoo.py",
    "05_anchor_scaling.py",
    "06_pas_floor_ablation.py",
    "07_domain_holdout.py",
    "08_negative_control.py",
    "09_narrowing_dstar.py",
    "10_capability_convergence.py",
    "11_platonic_score.py",
    "plot_all.py",
]


def main() -> int:
    for s in SCRIPTS:
        path = ROOT / s
        if not path.exists():
            print(f"  [skip] {s}: not found")
            continue
        print(f"\n=== {s} ===")
        rc = subprocess.call([sys.executable, str(path)])
        if rc != 0:
            print(f"  [FAIL] {s} exited with code {rc}", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
