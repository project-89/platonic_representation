"""03: Dimensional collapse curve — where does the Platonic rotation live?

Sweeps the common-chart dimension D over a wide range. At each D, fits the
rotation on a 70/30 train split (Procrustes only and Procrustes + Lohe) and
evaluates on the held-out 30%.

The headline finding: held-out retrieval saturates above some intrinsic
dimension D*. Below D* the rotation cannot be recovered (collapse); above D*
extra dimensions are noise. D* measures the dimensionality of the manifold
on which two trained text embedders actually agree, embedded in the
high-dimensional containers each model nominally uses.

This is the cross-model analog of the inside-the-transformer d_eff finding
in our prior coherence-guided pruning paper.

Output: data/dimensional_collapse.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_lohe, fit_procrustes, harmonize, spherical_pca_chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def pca_variance_captured(X: np.ndarray, D: int) -> float:
    """Cumulative variance fraction captured by top-D PCs."""
    Xc = X - X.mean(0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    if S.size == 0:
        return 0.0
    energy = (S ** 2)
    return float(energy[:D].sum() / energy.sum())


def evaluate_at_D(X_ref: np.ndarray, X_alt: np.ndarray, *,
                  D: int, train_idx: np.ndarray, held_idx: np.ndarray,
                  lohe_kwargs: dict) -> dict:
    """One row of the sweep: fit at this D, audit train+held for both methods."""
    Yr, Ya = harmonize(X_ref, X_alt, D=D)
    Yr_tr, Ya_tr = Yr[train_idx], Ya[train_idx]
    Yr_he, Ya_he = Yr[held_idx], Ya[held_idx]

    # Procrustes
    m_proc = fit_procrustes(Yr_tr, Ya_tr)
    proc_train = audit(Yr_tr, Ya_tr, Ya_tr @ m_proc.R)
    proc_held = audit(Yr_he, Ya_he, Ya_he @ m_proc.R)

    # P + Lohe (legality-gated)
    m_lohe, tele = fit_lohe(Yr_tr, Ya_tr, **lohe_kwargs)
    lohe_train = audit(Yr_tr, Ya_tr, Ya_tr @ m_lohe.R)
    lohe_held = audit(Yr_he, Ya_he, Ya_he @ m_lohe.R)

    return {
        "D": int(D),
        "var_captured_ref": pca_variance_captured(X_ref, D),
        "var_captured_alt": pca_variance_captured(X_alt, D),
        "procrustes": {"train": proc_train, "held": proc_held},
        "lohe": {"train": lohe_train, "held": lohe_held, "telemetry": tele},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--Ds", type=int, nargs="+",
                    default=[2, 5, 10, 20, 50, 100, 200, 300, 500, 768],
                    help="chart dimensions to sweep")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lohe-steps", type=int, default=300)
    ap.add_argument("--lohe-K", type=float, default=1.25)
    ap.add_argument("--lohe-pas-floor", type=float, default=0.70)
    ap.add_argument("--out", default=str(DATA_DIR / "dimensional_collapse.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    if not cached:
        print("No cached embeddings.", file=sys.stderr)
        return 1
    ref = args.ref or cached[0]
    alt = args.alt or next(c for c in cached if c != ref)
    print(f"[D-sweep] ref={ref}  alt={alt}")
    print(f"[Ds] {args.Ds}\n")

    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    X_alt = np.load(EMB_DIR / f"{alt}.npy")
    if X_ref.shape[0] != X_alt.shape[0]:
        print("N mismatch", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(X_ref.shape[0])
    n_train = int(round(args.train_frac * X_ref.shape[0]))
    train_idx = perm[:n_train]
    held_idx = perm[n_train:]

    lohe_kwargs = dict(steps=args.lohe_steps, K=args.lohe_K,
                       pas_floor=args.lohe_pas_floor, eps_dpas=1e-4,
                       eps_speed=1e3, use_nn_targets=True)

    rows: list[dict] = []
    print(f"{'D':>5} {'var_ref':>8} {'var_alt':>8}  "
          f"{'P_held_top1':>11} {'L_held_top1':>11}  "
          f"{'P_held_mknn':>11} {'L_held_mknn':>11}  "
          f"{'P_held_dist':>11} {'L_held_dist':>11}")
    print("-" * 110)
    for D in args.Ds:
        max_dim = min(X_ref.shape[1], X_alt.shape[1])
        if D > max_dim:
            print(f"  skip D={D} > min(d_ref, d_alt)={max_dim}")
            continue
        row = evaluate_at_D(X_ref, X_alt, D=D,
                            train_idx=train_idx, held_idx=held_idx,
                            lohe_kwargs=lohe_kwargs)
        rows.append(row)
        ph = row["procrustes"]["held"]
        lh = row["lohe"]["held"]
        print(f"{D:>5} {row['var_captured_ref']:>8.3f} {row['var_captured_alt']:>8.3f}  "
              f"{ph['xspace_top1']:>11.3f} {lh['xspace_top1']:>11.3f}  "
              f"{ph['mknn_at_10']:>11.3f} {lh['mknn_at_10']:>11.3f}  "
              f"{ph['max_distortion']:>11.3f} {lh['max_distortion']:>11.3f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "ref": ref, "alt": alt,
        "split": {"n_train": int(n_train),
                  "n_held": int(X_ref.shape[0] - n_train),
                  "seed": int(args.seed)},
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
