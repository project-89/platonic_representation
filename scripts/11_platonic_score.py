"""11: Platonic Centroid Score (PCS) — an unsupervised quality metric for embedders.

Given the empirical convergence-with-capability shown in Experiment 10, we
operationalize that convergence into a usable metric. The reference family of
encoders defines a *Platonic centroid* $C^*$ — the synchronized state of all
family members under a Lohe flow on the shared sphere chart, weighted by
capability. A new encoder's quality is then its held-out paired top-1 to
$C^*$ after Procrustes rotation.

Why this is interesting:

1. **Unsupervised**: requires no labeled tasks. Only the anchor corpus and a
   reference family. Drop-in alternative to MTEB / BEIR / MIRACL when those
   benchmarks are unavailable, contaminated, or expensive.

2. **Geometric**: bounded in [0, 1], directly interpretable as paired
   retrieval against the family's converged geometry.

3. **Trainable**: defines a candidate distillation loss.
   $\mathcal{L} = \mathbb{E}_x [1 - \cos(\text{Procrustes}(e_\theta(x)), C^*(x))]$
   is the natural geometric distillation against the family centroid.

4. **Extrapolable**: the centrality-vs-capability trend admits a saturation
   fit, giving an asymptotic Platonic limit. The gap between an encoder and
   that asymptote is its theoretical capability headroom.

Pipeline:
    1.  Project every encoder to a common D-dim spherical chart.
    2.  Pick a reference family (default: all but the encoder being scored).
    3.  Compute the capability-weighted Platonic centroid via either
            simple-mean: capability-weighted L2-mean of charted vectors
            lohe-synced: Lohe synchronization of the family on the sphere
        (default: simple-mean, weighted by centrality from experiment 10).
    4.  For each encoder e, fit Procrustes(e_chart -> C*) on a 70% split,
        evaluate held-out paired top-1 = PCS(e).
    5.  Fit centrality(d) = c_inf - A * d^{-alpha} and report c_inf and
        the gap c_inf - PCS(e) per encoder ("capability headroom").

Output: data/platonic_score.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_procrustes, l2n, spherical_pca_chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def load_capability_data() -> dict | None:
    """Load centrality / closure data from experiment 10 to use as weights."""
    p = DATA_DIR / "capability_convergence.json"
    if not p.exists():
        print(f"  [warn] {p.name} not found — capability weights will be uniform")
        return None
    return json.loads(p.read_text())


def build_centroid(charts_train: dict[str, np.ndarray],
                   weights: dict[str, float], *,
                   anchor_encoder: str | None = None) -> np.ndarray:
    """Capability-weighted mean of family charts in a shared coordinate frame.

    To put all charts in a shared frame we first Procrustes-align everyone to
    `anchor_encoder` (or the highest-weight encoder if not specified), then
    compute the weighted L2-mean and renormalize to S^(D-1).
    """
    names = list(charts_train.keys())
    if anchor_encoder is None:
        anchor_encoder = max(names, key=lambda n: weights.get(n, 1.0))
    if anchor_encoder not in charts_train:
        anchor_encoder = names[0]
    Y_anchor = charts_train[anchor_encoder]
    aligned = {anchor_encoder: Y_anchor}
    for n, Y in charts_train.items():
        if n == anchor_encoder:
            continue
        m = fit_procrustes(Y_anchor, Y)
        aligned[n] = Y @ m.R
    # weighted mean
    W = np.array([max(weights.get(n, 1.0), 0.0) for n in names], dtype=float)
    W = W / max(W.sum(), 1e-9)
    stack = np.stack([aligned[n] for n in names], axis=0)   # (E, N, D)
    centroid = (W[:, None, None] * stack).sum(axis=0)        # (N, D)
    return l2n(centroid)


def saturation_fit(xs: np.ndarray, ys: np.ndarray, *,
                   c_inf_cap: float = 1.0) -> dict[str, float]:
    """Fit y = c_inf - A * x^{-alpha} with c_inf <= c_inf_cap.

    Grid search over alpha in [0.05, 1.5]; at each alpha we do a constrained
    linear regression of y on x^{-alpha}: if unconstrained c_inf > c_inf_cap,
    we clamp c_inf = c_inf_cap and recompute A from least squares.

    For embedder quality scores y ∈ [0, 1], c_inf_cap = 1.0 reflects the
    geometric ceiling: a perfect encoder cannot exceed top-1 = 1.
    """
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    if xs.size < 3:
        return {"c_inf": float(min(ys.max(), c_inf_cap)),
                "A": 0.0, "alpha": 1.0, "R2": 0.0, "constrained": False}
    best = {"R2": -np.inf}
    for alpha in np.linspace(0.05, 1.5, 60):
        z = xs ** (-alpha)
        A_mat = np.column_stack([np.ones_like(z), z])
        coef, *_ = np.linalg.lstsq(A_mat, ys, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        constrained = False
        if a > c_inf_cap:
            # clamp c_inf, refit slope only:  ys - c_inf_cap = A * (-z)
            a = c_inf_cap
            b_num = float(((ys - c_inf_cap) * z).sum())
            b_den = float((z * z).sum() + 1e-12)
            b = b_num / b_den
            constrained = True
        pred = a + b * z
        ss_res = float(((ys - pred) ** 2).sum())
        ss_tot = float(((ys - ys.mean()) ** 2).sum() + 1e-12)
        R2 = 1.0 - ss_res / ss_tot
        if R2 > best["R2"]:
            best = {"c_inf": a, "A": -b, "alpha": float(alpha),
                    "R2": R2, "constrained": constrained}
    return best


def power_law_fit(xs: np.ndarray, ys: np.ndarray) -> dict[str, float]:
    """Fit gap = ys = K * x^{-alpha} on log-log axes.

    Useful for deficit metrics like (1 - PCS): asymptote at 0 by construction,
    log-linear regression in log(x), log(y).
    """
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    mask = (xs > 0) & (ys > 1e-9)
    if mask.sum() < 3:
        return {"K": 0.0, "alpha": 0.0, "R2": 0.0}
    lx = np.log(xs[mask]); ly = np.log(ys[mask])
    A_mat = np.column_stack([np.ones_like(lx), lx])
    coef, *_ = np.linalg.lstsq(A_mat, ly, rcond=None)
    log_K, neg_alpha = float(coef[0]), float(coef[1])
    K = float(np.exp(log_K))
    alpha = float(-neg_alpha)
    pred = log_K + neg_alpha * lx
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum() + 1e-12)
    R2 = 1.0 - ss_res / ss_tot
    return {"K": K, "alpha": alpha, "R2": R2,
            "log_K": log_K, "neg_alpha": neg_alpha}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--n-held", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--weight-mode", choices=["centrality", "uniform"],
                    default="centrality",
                    help="centrality (from exp 10) or uniform weighting of family")
    ap.add_argument("--leave-self-out", action="store_true", default=True,
                    help="when scoring encoder e, build centroid without e")
    ap.add_argument("--out", default=str(DATA_DIR / "platonic_score.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    if len(cached) < 3:
        print("Need at least 3 cached encoders.", file=sys.stderr)
        return 1
    print(f"[platonic-score] D={args.D} encoders={len(cached)} weighting={args.weight_mode}\n")

    # encoder meta from experiment 10
    cap = load_capability_data()
    meta = (cap or {}).get("encoder_meta", {})
    centrality_map = (cap or {}).get("centrality", {})
    if args.weight_mode == "uniform" or not centrality_map:
        weights = {n: 1.0 for n in cached}
    else:
        weights = centrality_map

    # spherical-PCA chart per encoder
    charts: dict[str, np.ndarray] = {}
    for n in cached:
        X = np.load(EMB_DIR / f"{n}.npy")
        Y, _ = spherical_pca_chart(np.asarray(X, dtype=float),
                                    D=args.D, whiten=True)
        charts[n] = Y
    N = next(iter(charts.values())).shape[0]

    # Train/held splits — use the same per-seed split for all encoders
    rng_master = np.random.default_rng(0)
    seeds = list(range(args.seeds))
    splits = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(N)
        splits.append((perm[args.n_held:], perm[:args.n_held]))

    # Score each encoder
    print(f"{'encoder':<32}  {'dim':>5}  {'centrality':>10}  {'PCS_held':>9}  {'std':>6}  {'headroom':>8}")
    rows: list[dict] = []
    for n in cached:
        per_seed_scores = []
        for s_idx, (train_idx, held_idx) in enumerate(splits):
            # build centroid from family ex {n}
            family_train = {m: charts[m][train_idx]
                            for m in cached if m != n} \
                           if args.leave_self_out else \
                           {m: charts[m][train_idx] for m in cached}
            family_weights = {m: weights[m]
                              for m in cached if (m != n or not args.leave_self_out)}
            C_star_train = build_centroid(family_train, family_weights)
            # for held-eval, project each family member to held rows under same anchor
            family_held = {m: charts[m][held_idx]
                           for m in cached if m != n} \
                          if args.leave_self_out else \
                          {m: charts[m][held_idx] for m in cached}
            C_star_held = build_centroid(family_held, family_weights)
            # fit Procrustes(charts[n][train] -> C_star_train), eval on held
            m_proc = fit_procrustes(C_star_train, charts[n][train_idx])
            rep = audit(C_star_held, charts[n][held_idx],
                        charts[n][held_idx] @ m_proc.R)
            per_seed_scores.append(rep["xspace_top1"])
        pcs_mean = float(np.mean(per_seed_scores))
        pcs_std = float(np.std(per_seed_scores))
        rec = {
            "encoder": n,
            "label": meta.get(n, {}).get("label", n),
            "nominal_dim": meta.get(n, {}).get("nominal_dim", 0),
            "family": meta.get(n, {}).get("family", "?"),
            "centrality": centrality_map.get(n, None),
            "pcs_mean": pcs_mean,
            "pcs_std": pcs_std,
        }
        rows.append(rec)
        print(f"{rec['label']:<32}  {rec['nominal_dim']:>5}  "
              f"{rec['centrality'] if rec['centrality'] is not None else 0:>10.3f}  "
              f"{pcs_mean:>9.3f}  {pcs_std:>6.3f}  ", end="")
        # headroom filled in after extrapolation
        print()

    # Capability extrapolation: PCS vs nominal_dim, with c_inf <= 1.0
    valid = [r for r in rows if r["nominal_dim"] > 0]
    xs = np.array([r["nominal_dim"] for r in valid], dtype=float)
    ys_pcs = np.array([r["pcs_mean"] for r in valid], dtype=float)
    fit_pcs = saturation_fit(xs, ys_pcs, c_inf_cap=1.0)
    print(f"\n[extrapolation] PCS = c_inf - A * d^(-alpha)   (c_inf ≤ 1.0)")
    print(f"  c_inf = {fit_pcs['c_inf']:.4f}{' (constrained)' if fit_pcs['constrained'] else ''}   "
          f"A = {fit_pcs['A']:.4f}   alpha = {fit_pcs['alpha']:.3f}   R^2 = {fit_pcs['R2']:.3f}")

    # Complementary fit: distance-to-Platonic = 1 - PCS as power law (asymptote 0)
    deficits = 1.0 - ys_pcs
    fit_deficit = power_law_fit(xs, deficits)
    print(f"\n[deficit-fit] (1 - PCS) = K * d^(-alpha)   (forced asymptote 0)")
    print(f"  K = {fit_deficit['K']:.4f}   alpha = {fit_deficit['alpha']:.3f}   "
          f"R^2 = {fit_deficit['R2']:.3f}")

    if centrality_map:
        ys_cent = np.array([centrality_map[r["encoder"]] for r in valid])
        fit_cent = saturation_fit(xs, ys_cent, c_inf_cap=1.0)
        print(f"  (centrality)  c_inf = {fit_cent['c_inf']:.4f}"
              f"{' (constrained)' if fit_cent['constrained'] else ''}   "
              f"R^2 = {fit_cent['R2']:.3f}")
    else:
        fit_cent = None

    # Report headroom = c_inf_pcs - PCS for each encoder
    print(f"\n{'encoder':<32}  {'PCS':>6}  {'headroom':>10}")
    for r in rows:
        if r["nominal_dim"] > 0:
            r["headroom"] = float(fit_pcs["c_inf"] - r["pcs_mean"])
            print(f"  {r['label']:<30}  {r['pcs_mean']:>6.3f}  {r['headroom']:>10.4f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "encoders": cached,
        "rows": rows,
        "extrapolation": {
            "pcs_saturation": fit_pcs,
            "deficit_power_law": fit_deficit,
            "centrality_saturation": fit_cent,
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
