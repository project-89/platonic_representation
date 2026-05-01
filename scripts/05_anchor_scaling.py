"""05: Anchor scaling curve — how many paired anchors does the rotation need?

Sweeps n_anchors over a range. At each n, fits Procrustes (and Procrustes+Lohe)
on n_train randomly drawn rows, evaluates on a fixed held-out 600.

If the rotation is overdetermined (a property of real geometry, not of the data),
held-out retrieval should saturate at small n_anchors. If alignment quality
keeps climbing with n, the alignment is fitted-to-data rather than discovered.

Output: data/anchor_scaling.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_lohe, fit_procrustes, harmonize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--ns", type=int, nargs="+",
                    default=[20, 50, 100, 200, 400, 800, 1400])
    ap.add_argument("--n-held", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lohe-pas-floor", type=float, default=0.70)
    ap.add_argument("--lohe-steps", type=int, default=300)
    ap.add_argument("--out", default=str(DATA_DIR / "anchor_scaling.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    ref = args.ref or cached[0]
    alt = args.alt or next(c for c in cached if c != ref)
    print(f"[anchor-scaling] ref={ref}  alt={alt}  D={args.D}")

    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    X_alt = np.load(EMB_DIR / f"{alt}.npy")
    Yr, Ya = harmonize(X_ref, X_alt, D=args.D)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(X_ref.shape[0])
    held_idx = perm[:args.n_held]
    pool = perm[args.n_held:]

    lohe_kwargs = dict(steps=args.lohe_steps, K=1.25,
                       pas_floor=args.lohe_pas_floor, eps_dpas=1e-4,
                       eps_speed=1e3, use_nn_targets=True)

    rows: list[dict] = []
    print(f"\n{'n_anchors':>10}  {'P_top1':>7} {'P_mrr':>7} {'P_mknn':>7} "
          f"{'L_top1':>7} {'L_mrr':>7} {'L_mknn':>7}")
    for n in args.ns:
        if n > len(pool):
            print(f"  skip n={n} > pool size {len(pool)}")
            continue
        train_idx = pool[:n]
        # Procrustes
        m_p = fit_procrustes(Yr[train_idx], Ya[train_idx])
        rep_p = audit(Yr[held_idx], Ya[held_idx], Ya[held_idx] @ m_p.R)
        # Lohe
        m_l, tele = fit_lohe(Yr[train_idx], Ya[train_idx], **lohe_kwargs)
        rep_l = audit(Yr[held_idx], Ya[held_idx], Ya[held_idx] @ m_l.R)
        rows.append({
            "n_anchors": int(n),
            "procrustes_held": rep_p,
            "lohe_held": rep_l,
            "lohe_telemetry": tele,
        })
        print(f"{n:>10}  "
              f"{rep_p['xspace_top1']:>7.3f} {rep_p['xspace_mrr10']:>7.3f} {rep_p['mknn_at_10']:>7.3f} "
              f"{rep_l['xspace_top1']:>7.3f} {rep_l['xspace_mrr10']:>7.3f} {rep_l['mknn_at_10']:>7.3f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "ref": ref, "alt": alt,
               "held_idx": held_idx.tolist(), "rows": rows}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
