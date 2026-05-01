"""02: Headline 2x2 — Procrustes vs Procrustes+Lohe, in-sample vs held-out.

The load-bearing experiment of the paper. Random 70/30 train/held-out split
of the 2000-text corpus. Four conditions:

    +-----------+--------------+------------+
    |           | Procrustes   | P + Lohe   |
    +-----------+--------------+------------+
    | in-sample |     A        |     B      |
    +-----------+--------------+------------+
    | held-out  |     C        |     D      |
    +-----------+--------------+------------+

Falsifiable prediction:
    A ≈ B  (in-sample, Procrustes is already optimal SVD solution)
    D > C  (held-out, the Lohe coupling closes the residual that pure
            Procrustes leaves on unseen text)

Repeats over multiple encoder pairs (any cached embeddings).

Output: data/headline_2x2.json with all four conditions × all encoder pairs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import (audit, fit_lohe, fit_procrustes, harmonize)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def list_cached_encoders() -> list[str]:
    return sorted(p.stem for p in EMB_DIR.glob("*.npy"))


def four_conditions(X_ref: np.ndarray, X_alt: np.ndarray, *,
                    D: int, train_frac: float, seed: int,
                    lohe_kwargs: dict) -> dict:
    """Run all four cells of the 2x2 on a single encoder pair."""
    rng = np.random.default_rng(seed)
    N = X_ref.shape[0]
    perm = rng.permutation(N)
    n_train = int(round(train_frac * N))
    train_idx = perm[:n_train]
    held_idx = perm[n_train:]

    # Common chart on full corpus, then split.
    Yr, Ya = harmonize(X_ref, X_alt, D=D)
    Yr_tr, Ya_tr = Yr[train_idx], Ya[train_idx]
    Yr_he, Ya_he = Yr[held_idx], Ya[held_idx]

    # --- A: Procrustes only, evaluated in-sample ---
    m_proc = fit_procrustes(Yr_tr, Ya_tr)
    A = audit(Yr_tr, Ya_tr, Ya_tr @ m_proc.R)

    # --- C: Procrustes only, evaluated held-out ---
    C = audit(Yr_he, Ya_he, Ya_he @ m_proc.R)

    # --- B: Procrustes + Lohe, in-sample ---
    m_lohe, tele_b = fit_lohe(Yr_tr, Ya_tr, **lohe_kwargs)
    B = audit(Yr_tr, Ya_tr, Ya_tr @ m_lohe.R)

    # --- D: Procrustes + Lohe, held-out ---
    # Same model from training, applied to held-out
    D_ = audit(Yr_he, Ya_he, Ya_he @ m_lohe.R)

    return {
        "split": {"N": int(N), "n_train": int(n_train), "n_held": int(N - n_train),
                  "train_frac": float(train_frac), "seed": int(seed)},
        "chart": {"D": int(D)},
        "lohe_kwargs": lohe_kwargs,
        "A_procrustes_insample": A,
        "B_lohe_insample": B,
        "C_procrustes_heldout": C,
        "D_lohe_heldout": D_,
        "telemetry_lohe": tele_b,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=128, help="common chart dimension")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lohe-steps", type=int, default=300)
    ap.add_argument("--lohe-K", type=float, default=1.25)
    ap.add_argument("--lohe-pas-floor", type=float, default=0.0,
                    help="0.0 = no PAS gate; raise to 0.7+ for the strict legality corridor")
    ap.add_argument("--ref", default=None,
                    help="reference encoder slug (default: first cached)")
    ap.add_argument("--out", default=str(DATA_DIR / "headline_2x2.json"))
    args = ap.parse_args(argv)

    cached = list_cached_encoders()
    if not cached:
        print("No cached embeddings found in", EMB_DIR, file=sys.stderr)
        return 1
    ref = args.ref or cached[0]
    if ref not in cached:
        print(f"ref {ref!r} not in cache. cached: {cached}", file=sys.stderr)
        return 1

    lohe_kwargs = dict(steps=args.lohe_steps, K=args.lohe_K,
                       pas_floor=args.lohe_pas_floor, eps_dpas=1e-4,
                       eps_speed=1e3, use_nn_targets=True)

    print(f"[headline 2x2] ref={ref}  D={args.D}  "
          f"train_frac={args.train_frac}  seed={args.seed}")
    print(f"[lohe]  steps={args.lohe_steps}  K={args.lohe_K}  "
          f"pas_floor={args.lohe_pas_floor}\n")

    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    pairs: list[dict] = []
    for alt in cached:
        if alt == ref:
            continue
        X_alt = np.load(EMB_DIR / f"{alt}.npy")
        if X_alt.shape[0] != X_ref.shape[0]:
            print(f"  skip {alt}: N mismatch")
            continue
        print(f"--- pair: {ref}  vs  {alt} ---")
        result = four_conditions(X_ref, X_alt, D=args.D,
                                 train_frac=args.train_frac, seed=args.seed,
                                 lohe_kwargs=lohe_kwargs)
        result["pair"] = {"ref": ref, "alt": alt}
        pairs.append(result)
        # short summary
        for label, key in [("A in-sample P    ", "A_procrustes_insample"),
                           ("B in-sample P+L  ", "B_lohe_insample"),
                           ("C held-out  P    ", "C_procrustes_heldout"),
                           ("D held-out  P+L  ", "D_lohe_heldout")]:
            r = result[key]
            print(f"  {label}  top1={r['xspace_top1']:.3f}  "
                  f"mrr10={r['xspace_mrr10']:.3f}  mknn@10={r['mknn_at_10']:.3f}  "
                  f"max_dist={r['max_distortion']:.3f}  "
                  f"corr_dist={r['corr_dist_ref_aligned']:.3f}")
        # held-out lift
        c, d = result["C_procrustes_heldout"], result["D_lohe_heldout"]
        d_top1 = d["xspace_top1"] - c["xspace_top1"]
        d_mrr = d["xspace_mrr10"] - c["xspace_mrr10"]
        d_mknn = d["mknn_at_10"] - c["mknn_at_10"]
        print(f"  held-out lift Δ:  top1 {d_top1:+.3f}   mrr10 {d_mrr:+.3f}   "
              f"mknn@10 {d_mknn:+.3f}\n")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "encoders_cached": cached,
        "ref": ref,
        "results": pairs,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
