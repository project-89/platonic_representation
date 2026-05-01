"""08: Negative control — random rotation applied to alt before fitting.

Apply a uniformly random orthogonal rotation R_random to X_alt, then run the
full CRT pipeline. The fit should recover R_random^{-1}, restoring full
alignment, demonstrating that CRT correctly identifies legitimate rotations.

Then add Gaussian noise of various magnitudes ε to alt rows and refit. As
noise grows, alignment quality degrades smoothly — this calibrates the
audit suite's sensitivity. CRT cannot recover from a non-rotation perturbation
of the underlying geometry.

Output: data/negative_control.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_procrustes, harmonize, l2n  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def random_orthogonal(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))   # canonicalize
    if np.linalg.det(Q) < 0:
        Q[:, -1] *= -1
    return Q


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--noise-levels", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.2, 0.4, 0.8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA_DIR / "negative_control.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    ref = args.ref or cached[0]
    alt = args.alt or next(c for c in cached if c != ref)
    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    X_alt = np.load(EMB_DIR / f"{alt}.npy")
    Yr, Ya = harmonize(X_ref, X_alt, D=args.D)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(Yr.shape[0])
    n_train = int(round(0.7 * Yr.shape[0]))
    train_idx, held_idx = perm[:n_train], perm[n_train:]

    print(f"[negative-control] D={args.D}  ref={ref}  alt={alt}\n")

    # 1. Random orthogonal rotation applied to alt — CRT should fully recover it.
    print("(1) random orthogonal rotation applied to alt before CRT:")
    R_rand = random_orthogonal(args.D, seed=args.seed)
    Ya_rotated = Ya @ R_rand
    m = fit_procrustes(Yr[train_idx], Ya_rotated[train_idx])
    rep = audit(Yr[held_idx], Ya_rotated[held_idx], Ya_rotated[held_idx] @ m.R)
    R_recovery = float(np.linalg.norm(m.R @ R_rand.T - np.eye(args.D), ord="fro")
                       / np.sqrt(args.D))
    rotation_check = {
        "held_top1": rep["xspace_top1"],
        "held_mrr10": rep["xspace_mrr10"],
        "held_max_dist": rep["max_distortion"],
        "recovery_residual": R_recovery,
    }
    print(f"    held-out top1={rep['xspace_top1']:.3f}  "
          f"mrr10={rep['xspace_mrr10']:.3f}  max_dist={rep['max_distortion']:.3f}  "
          f"R-recovery residual={R_recovery:.4f}")
    print(f"    {'(R recovered to identity)' if R_recovery < 0.05 else '(R NOT recovered)'}\n")

    # 2. Noise sweep — non-rotation perturbations should degrade CRT smoothly.
    print("(2) Gaussian noise applied to alt rows (per-row, then renormalize):")
    print(f"    {'eps':>6}  {'top1':>7} {'mrr10':>7} {'mknn@10':>9} {'max_dist':>9}")
    noise_rows: list[dict] = []
    rng_noise = np.random.default_rng(args.seed + 1)
    for eps in args.noise_levels:
        N = rng_noise.standard_normal(Ya.shape) * eps
        Ya_noisy = l2n(Ya + N)
        m = fit_procrustes(Yr[train_idx], Ya_noisy[train_idx])
        rep = audit(Yr[held_idx], Ya_noisy[held_idx], Ya_noisy[held_idx] @ m.R)
        noise_rows.append({"eps": float(eps), "audit": rep})
        print(f"    {eps:>6.2f}  {rep['xspace_top1']:>7.3f} {rep['xspace_mrr10']:>7.3f} "
              f"{rep['mknn_at_10']:>9.3f} {rep['max_distortion']:>9.3f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "ref": ref, "alt": alt,
               "rotation_recovery": rotation_check,
               "noise_sweep": noise_rows}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
