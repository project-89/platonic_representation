"""06: PAS-floor legality-corridor ablation.

Sweeps pas_floor ∈ {0.0, 0.5, 0.7, 0.85, 0.95}. With pas_floor=0 the Lohe flow
is just sphere-tangent gradient descent. As pas_floor rises, the legality
corridor restricts the flow to remain in the synchronized phase (PAS above
floor). At pas_floor close to current PAS, the flow becomes a no-op.

Tests whether the *coherence constraint* — the paradigm-flavored part — is
doing meaningful work, or whether iteration count alone explains any effect.

Output: data/pas_floor_ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_lohe, harmonize, l2n  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--D", type=int, default=20,
                    help="low-D where Procrustes leaves residual gap")
    ap.add_argument("--floors", type=float, nargs="+",
                    default=[0.0, 0.3, 0.5, 0.7, 0.85, 0.95])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA_DIR / "pas_floor_ablation.json"))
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

    pas_initial = float(np.linalg.norm(l2n(Yr[train_idx]).mean(axis=0)))
    print(f"[pas-floor ablation] D={args.D}  initial PAS(ref) ≈ {pas_initial:.3f}\n")
    print(f"{'pas_floor':>10}  {'steps_acc':>9} {'backtracks':>10}  "
          f"{'top1_held':>9} {'mrr_held':>9} {'mknn_held':>9} {'final_pas':>9}")

    rows: list[dict] = []
    for pf in args.floors:
        kwargs = dict(steps=args.steps, K=1.25, pas_floor=pf,
                      eps_dpas=1e-4, eps_speed=1e3, use_nn_targets=True)
        m, tele = fit_lohe(Yr[train_idx], Ya[train_idx], **kwargs)
        rep = audit(Yr[held_idx], Ya[held_idx], Ya[held_idx] @ m.R)
        rows.append({"pas_floor": float(pf), "telemetry": tele,
                     "held": rep})
        print(f"{pf:>10.2f}  {tele['steps_accepted']:>9d} {tele['backtracks']:>10d}  "
              f"{rep['xspace_top1']:>9.3f} {rep['xspace_mrr10']:>9.3f} "
              f"{rep['mknn_at_10']:>9.3f} {tele['final_pas']:>9.3f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "ref": ref, "alt": alt,
               "pas_initial_ref": pas_initial, "rows": rows}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
