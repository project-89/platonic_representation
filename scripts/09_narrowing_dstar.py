"""09: Bisect to find the exact intrinsic alignment dimension D*.

The D-sweep in 03_dimensional_collapse.py shows top-1 saturates somewhere
between D=100 (0.987) and D=200 (0.998) on the Gemini ↔ OpenAI pair.
"Exact" depends on tolerance: held-out top-1 has standard error
~ sqrt(p(1-p)/n_held) ≈ 0.004 per seed at p≈0.99 and n_held=600. We
average over k seeds to drop noise below the tolerance, then bisect.

Algorithm:
    1.  Evaluate at high D (asymptote): score_sat = mean over k seeds of top-1.
    2.  Bisect on D ∈ [low, high]:
            mid := floor((low + high) / 2)
            score := mean over k seeds of top-1 at D=mid
            if (sat - score) ≤ tol:   high := mid     (saturated; search lower)
            else:                     low := mid       (not yet saturated; go higher)
    3.  Return high — the smallest integer D meeting the tolerance.

We additionally report the saturation INTERVAL: the largest D where
(sat - score) > tol (the "still climbing" boundary) and the smallest D
where (sat - score) ≤ tol (the "saturated" boundary). D* lives between
these two integers.

Output: data/narrowing_dstar.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_procrustes, harmonize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def evaluate_at_D(X_ref: np.ndarray, X_alt: np.ndarray, *,
                  D: int, n_held: int, seeds: list[int]) -> dict:
    """Average held-out audit at chart-dim D over k seeds."""
    Yr, Ya = harmonize(X_ref, X_alt, D=D)
    N = Yr.shape[0]
    per_seed: list[dict] = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(N)
        held = perm[:n_held]
        train = perm[n_held:]
        m = fit_procrustes(Yr[train], Ya[train])
        rep = audit(Yr[held], Ya[held], Ya[held] @ m.R)
        per_seed.append(rep)
    keys = ["xspace_top1", "xspace_mrr10", "mknn_at_10", "max_distortion"]
    means = {k: float(np.mean([r[k] for r in per_seed])) for k in keys}
    stds = {k: float(np.std([r[k] for r in per_seed])) for k in keys}
    return {"D": int(D), "n_seeds": len(seeds), "mean": means, "std": stds}


def bisect_dstar(X_ref: np.ndarray, X_alt: np.ndarray, *,
                 metric: str, tol: float, low: int, high: int,
                 n_held: int, seeds: list[int],
                 sat_D: int = 768, max_dim: int | None = None
                 ) -> dict:
    """Bisect for smallest D where (sat - mean_metric) ≤ tol.

    Returns trajectory + bounds. metric is one of the audit keys.
    """
    if max_dim is not None:
        sat_D = min(sat_D, max_dim)
        high = min(high, max_dim)

    print(f"[bisect] metric={metric} tol={tol} seeds={len(seeds)} "
          f"n_held={n_held} sat_D={sat_D}")
    sat = evaluate_at_D(X_ref, X_alt, D=sat_D, n_held=n_held, seeds=seeds)
    sat_score = sat["mean"][metric]
    sat_std = sat["std"][metric]
    print(f"  asymptote at D={sat_D}: {metric}={sat_score:.4f} ± {sat_std:.4f}")

    trajectory: list[dict] = []
    # bracket sanity check
    lo_eval = evaluate_at_D(X_ref, X_alt, D=low, n_held=n_held, seeds=seeds)
    hi_eval = evaluate_at_D(X_ref, X_alt, D=high, n_held=n_held, seeds=seeds)
    trajectory.extend([
        {"D": low,  "step": "bracket_low",  "score": lo_eval["mean"][metric],
         "gap": sat_score - lo_eval["mean"][metric], "saturated": (sat_score - lo_eval["mean"][metric]) <= tol,
         "stds": lo_eval["std"]},
        {"D": high, "step": "bracket_high", "score": hi_eval["mean"][metric],
         "gap": sat_score - hi_eval["mean"][metric], "saturated": (sat_score - hi_eval["mean"][metric]) <= tol,
         "stds": hi_eval["std"]},
    ])
    print(f"  bracket: D={low} → {metric}={lo_eval['mean'][metric]:.4f} "
          f"(gap {sat_score - lo_eval['mean'][metric]:+.4f})  |  "
          f"D={high} → {metric}={hi_eval['mean'][metric]:.4f} "
          f"(gap {sat_score - hi_eval['mean'][metric]:+.4f})")

    if (sat_score - lo_eval["mean"][metric]) <= tol:
        print(f"  bracket low already saturated — D* ≤ {low}")
        return {"sat_D": sat_D, "sat_score": sat_score, "sat_std": sat_std,
                "tol": tol, "metric": metric, "trajectory": trajectory,
                "D_star": low,
                "interval": {"D_below_sat": None, "D_at_sat": low}}

    if (sat_score - hi_eval["mean"][metric]) > tol:
        print(f"  bracket high not saturated — widen the bracket (high={high})")
        return {"sat_D": sat_D, "sat_score": sat_score, "sat_std": sat_std,
                "tol": tol, "metric": metric, "trajectory": trajectory,
                "D_star": None,
                "interval": {"D_below_sat": high, "D_at_sat": None}}

    iter_idx = 0
    D_below_sat = low      # latest D where we know we're below saturation
    D_at_sat = high        # latest D where we know we're at saturation
    while high - low > 1:
        iter_idx += 1
        mid = (low + high) // 2
        ev = evaluate_at_D(X_ref, X_alt, D=mid, n_held=n_held, seeds=seeds)
        score = ev["mean"][metric]
        gap = sat_score - score
        saturated = gap <= tol
        decision = "saturated → search lower" if saturated else "below sat → search higher"
        trajectory.append({
            "iter": iter_idx, "D": mid, "step": "bisect",
            "score": score, "gap": gap, "saturated": saturated,
            "decision": decision, "stds": ev["std"],
        })
        print(f"  iter {iter_idx:2d}: D={mid:4d}  {metric}={score:.4f}  "
              f"gap={gap:+.4f}  {'OK' if saturated else 'BELOW'}  → {decision}")
        if saturated:
            high = mid
            D_at_sat = mid
        else:
            low = mid
            D_below_sat = mid

    print(f"\n  D* = {high}    (interval: ({D_below_sat}, {high}])")
    return {
        "sat_D": sat_D,
        "sat_score": sat_score,
        "sat_std": sat_std,
        "tol": tol,
        "metric": metric,
        "trajectory": trajectory,
        "D_star": high,
        "interval": {"D_below_sat": D_below_sat, "D_at_sat": high},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--metric", default="xspace_top1",
                    choices=["xspace_top1", "xspace_mrr10",
                             "mknn_at_10", "max_distortion"])
    ap.add_argument("--tol", type=float, default=0.005,
                    help="how close to the asymptote counts as saturated")
    ap.add_argument("--low", type=int, default=20,
                    help="lower bracket (should be below saturation)")
    ap.add_argument("--high", type=int, default=400,
                    help="upper bracket (should be at saturation)")
    ap.add_argument("--n-held", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=5,
                    help="seeds averaged at each evaluated D")
    ap.add_argument("--sat-D", type=int, default=768,
                    help="dimension at which to estimate the asymptote")
    ap.add_argument("--out", default=str(DATA_DIR / "narrowing_dstar.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    ref = args.ref or cached[0]
    alt = args.alt or next(c for c in cached if c != ref)
    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    X_alt = np.load(EMB_DIR / f"{alt}.npy")
    max_dim = min(X_ref.shape[1], X_alt.shape[1])
    print(f"[narrowing] ref={ref}  alt={alt}  max_dim={max_dim}\n")

    seeds = list(range(args.seeds))
    result = bisect_dstar(X_ref, X_alt, metric=args.metric, tol=args.tol,
                          low=args.low, high=args.high,
                          n_held=args.n_held, seeds=seeds,
                          sat_D=args.sat_D, max_dim=max_dim)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "ref": ref, "alt": alt, **result}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")

    # Also tighten on a stricter tolerance, for the paper
    if args.metric == "xspace_top1" and args.tol >= 0.005:
        print("\n--- stricter pass at tol=0.002 ---")
        result2 = bisect_dstar(X_ref, X_alt, metric=args.metric, tol=0.002,
                               low=max(20, result["interval"]["D_below_sat"] or 20),
                               high=max_dim, n_held=args.n_held,
                               seeds=seeds, sat_D=args.sat_D, max_dim=max_dim)
        out2 = Path(args.out).with_name(Path(args.out).stem + "_tight.json")
        out2.write_text(json.dumps({"config": vars(args), "ref": ref,
                                    "alt": alt, **result2}, indent=2))
        print(f"[saved] {out2}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
