"""plot_all.py — regenerate publication figures from data/ artifacts.

No model evaluation; reads JSON files only. Produces:
    figures/headline_2x2.png
    figures/dimensional_collapse.png
    figures/anchor_scaling.png
    figures/pas_floor_ablation.png
    figures/domain_holdout.png
    figures/negative_control.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def load(name: str) -> dict | None:
    p = DATA / name
    if not p.exists():
        print(f"  [skip] {name}: not found")
        return None
    return json.loads(p.read_text())


def plot_headline_2x2() -> None:
    d = load("headline_2x2.json")
    if d is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    metrics = ["xspace_top1", "xspace_mrr10", "mknn_at_10"]
    labels = ["top-1", "MRR@10", "mkNN@10"]
    for i, pair in enumerate(d["results"][:1]):  # single pair for now
        groups = ["A_procrustes_insample", "B_lohe_insample",
                  "C_procrustes_heldout", "D_lohe_heldout"]
        bar_labels = ["A: P / in", "B: P+L / in", "C: P / held", "D: P+L / held"]
        x = np.arange(len(bar_labels))
        width = 0.25
        for j, m in enumerate(metrics):
            vals = [pair[g][m] for g in groups]
            ax[0].bar(x + j*width, vals, width, label=labels[j])
        ax[0].set_xticks(x + width)
        ax[0].set_xticklabels(bar_labels, rotation=10, fontsize=9)
        ax[0].set_ylabel("score (held-out)")
        ax[0].set_title(f"Headline 2×2: {pair['pair']['ref']} vs {pair['pair']['alt']}")
        ax[0].legend(fontsize=8); ax[0].set_ylim(0, 1.05); ax[0].grid(alpha=0.3, axis='y')

    # held-out lift bar
    if d["results"]:
        r = d["results"][0]
        c, dd = r["C_procrustes_heldout"], r["D_lohe_heldout"]
        deltas = {m: dd[m] - c[m] for m in metrics}
        ax[1].bar(labels, [deltas[m] for m in metrics],
                  color=["#3a82f7", "#3a82f7", "#3a82f7"])
        ax[1].axhline(0, color="black", lw=0.7)
        ax[1].set_ylabel("Δ (Lohe − Procrustes), held-out")
        ax[1].set_title("Held-out lift from Lohe coupling step")
        ax[1].grid(alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(FIG / "headline_2x2.png", dpi=150)
    plt.close(fig)
    print("  wrote figures/headline_2x2.png")


def plot_dimensional_collapse() -> None:
    d = load("dimensional_collapse.json")
    if d is None:
        return
    rows = d["rows"]
    Ds = np.array([r["D"] for r in rows])
    p_top1 = np.array([r["procrustes"]["held"]["xspace_top1"] for r in rows])
    p_mrr = np.array([r["procrustes"]["held"]["xspace_mrr10"] for r in rows])
    p_mknn = np.array([r["procrustes"]["held"]["mknn_at_10"] for r in rows])
    p_dist = np.array([r["procrustes"]["held"]["max_distortion"] for r in rows])
    p_var = np.array([r["var_captured_ref"] for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    # left: alignment quality vs D
    ax[0].plot(Ds, p_top1, "o-", label="top-1 (paired)", color="#1f77b4", lw=2)
    ax[0].plot(Ds, p_mrr, "s-", label="MRR@10", color="#2ca02c", lw=1.5)
    ax[0].plot(Ds, p_mknn, "^-", label="mkNN@10 (PRH)", color="#ff7f0e", lw=1.5)
    ax[0].plot(Ds, 1 - p_dist, "v-", label="1 − max distortion", color="#9467bd", lw=1.2)
    ax[0].plot(Ds, p_var, ":", label="var captured (ref)", color="grey", lw=1.2)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("common-chart dimension D")
    ax[0].set_ylabel("held-out alignment quality")
    ax[0].set_title(f"Dimensional collapse: {d['ref']}  vs  {d['alt']}")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8); ax[0].set_ylim(-0.05, 1.05)

    # right: identify the knee (D*)
    # use largest D where top1 drops below 0.95 of saturation
    sat = p_top1[-1]
    knee_D = float(Ds[np.searchsorted(p_top1, 0.95 * sat)])
    ax[1].plot(Ds, p_top1, "o-", color="#1f77b4", lw=2, label="top-1 held-out")
    ax[1].axhline(0.95 * sat, color="grey", lw=0.7, ls="--", label="95% saturation")
    ax[1].axvline(knee_D, color="red", lw=1, ls=":", label=f"D* ≈ {int(knee_D)}")
    ax[1].set_xscale("log"); ax[1].set_xlabel("D"); ax[1].set_ylabel("held-out top-1")
    ax[1].set_title("Intrinsic alignment dimension D*")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8); ax[1].set_ylim(-0.05, 1.05)

    fig.tight_layout()
    fig.savefig(FIG / "dimensional_collapse.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/dimensional_collapse.png  (D* ≈ {int(knee_D)})")


def plot_encoder_zoo() -> None:
    d = load("encoder_zoo.json")
    if d is None or len(d.get("pair_audits", [])) < 2:
        return
    pairs = d["pair_audits"]
    triangles = d.get("triangles", [])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

    # left: pairwise alignment quality vs ref
    names = [p["alt"].replace("st__", "").split("__")[-1] for p in pairs]
    top1 = [p["xspace_top1"] for p in pairs]
    mrr = [p["xspace_mrr10"] for p in pairs]
    mknn = [p["mknn_at_10"] for p in pairs]
    x = np.arange(len(names))
    w = 0.27
    ax[0].bar(x - w, top1, w, label="top-1")
    ax[0].bar(x, mrr, w, label="MRR@10")
    ax[0].bar(x + w, mknn, w, label="mkNN@10")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax[0].set_title(f"Pairwise alignment to {d['ref']} (D={d['config']['D']})")
    ax[0].set_ylabel("alignment quality")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, axis="y"); ax[0].set_ylim(0, 1.05)

    # right: triangle closure histogram
    if triangles:
        residuals = np.array([t["closure_residual"] for t in triangles])
        angles = np.array([t["closure_angle_deg"] for t in triangles])
        ax[1].hist(residuals, bins=12, color="#9467bd", edgecolor="black", alpha=0.85)
        ax[1].axvline(np.median(residuals), color="red", lw=1.5, ls="--",
                      label=f"median={np.median(residuals):.3f}")
        ax[1].set_xlabel("triangle closure residual ‖R_AB·R_BC·R_CA − I‖_F / √D")
        ax[1].set_ylabel("# triangles")
        ax[1].set_title(f"Triangle closure ({len(triangles)} triples; "
                        f"mean angle {np.mean(angles):.1f}°)")
        ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "encoder_zoo.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/encoder_zoo.png  ({len(pairs)} pairs, "
          f"{len(triangles)} triangles)")


def plot_anchor_scaling() -> None:
    d = load("anchor_scaling.json")
    if d is None:
        return
    rows = d["rows"]
    ns = np.array([r["n_anchors"] for r in rows])
    p_top1 = np.array([r["procrustes_held"]["xspace_top1"] for r in rows])
    p_mrr = np.array([r["procrustes_held"]["xspace_mrr10"] for r in rows])
    p_mknn = np.array([r["procrustes_held"]["mknn_at_10"] for r in rows])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, p_top1, "o-", lw=2, label="top-1 (paired)")
    ax.plot(ns, p_mrr, "s-", lw=1.5, label="MRR@10")
    ax.plot(ns, p_mknn, "^-", lw=1.2, label="mkNN@10")
    D = d["config"]["D"]
    ax.axvline(D, color="red", lw=1, ls=":", label=f"D = {D}")
    ax.set_xscale("log"); ax.set_xlabel("N paired anchors"); ax.set_ylabel("held-out alignment")
    ax.set_title(f"Anchor scaling: {d['ref']} vs {d['alt']} at chart D={D}")
    ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "anchor_scaling.png", dpi=150)
    plt.close(fig)
    print("  wrote figures/anchor_scaling.png")


def plot_pas_floor() -> None:
    d = load("pas_floor_ablation.json")
    if d is None:
        return
    rows = d["rows"]
    floors = np.array([r["pas_floor"] for r in rows])
    steps = np.array([r["telemetry"]["steps_accepted"] for r in rows])
    top1 = np.array([r["held"]["xspace_top1"] for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(floors, steps, "o-", lw=2, color="#9467bd")
    ax[0].set_xlabel("pas_floor"); ax[0].set_ylabel("Lohe steps accepted")
    ax[0].set_title("Legality corridor activity")
    ax[0].grid(alpha=0.3)
    ax[0].axhline(0, color="black", lw=0.7)

    ax[1].plot(floors, top1, "o-", lw=2, color="#1f77b4")
    ax[1].set_xlabel("pas_floor"); ax[1].set_ylabel("held-out top-1")
    ax[1].set_title(f"Alignment vs PAS floor   (D={d['config']['D']})")
    ax[1].grid(alpha=0.3); ax[1].set_ylim(-0.05, 1.05)

    fig.tight_layout()
    fig.savefig(FIG / "pas_floor_ablation.png", dpi=150)
    plt.close(fig)
    print("  wrote figures/pas_floor_ablation.png")


def plot_domain_holdout() -> None:
    d = load("domain_holdout.json")
    if d is None:
        return
    rows = d["by_domain"]
    domains = [r["held_domain"] for r in rows]
    top1 = [r["audit"]["xspace_top1"] for r in rows]
    mrr = [r["audit"]["xspace_mrr10"] for r in rows]
    mknn = [r["audit"]["mknn_at_10"] for r in rows]

    base = d["random_baseline"]
    base_top1 = float(np.mean([b["audit"]["xspace_top1"] for b in base]))
    base_mknn = float(np.mean([b["audit"]["mknn_at_10"] for b in base]))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(domains))
    w = 0.27
    ax.bar(x - w, top1, w, label="top-1")
    ax.bar(x, mrr, w, label="MRR@10")
    ax.bar(x + w, mknn, w, label="mkNN@10")
    ax.axhline(base_top1, color="red", ls="--", lw=1,
               label=f"random-200 top-1 baseline ({base_top1:.3f})")
    ax.axhline(base_mknn, color="orange", ls=":", lw=1,
               label=f"random-200 mkNN baseline ({base_mknn:.3f})")
    ax.set_xticks(x); ax.set_xticklabels(domains, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("held-out alignment")
    ax.set_title(f"By-domain holdout (D={d['config']['D']}): leave-one-domain-out")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3, axis="y"); ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "domain_holdout.png", dpi=150)
    plt.close(fig)
    print("  wrote figures/domain_holdout.png")


def plot_multi_pair_dstar() -> None:
    """Cross-pair D* comparison from any narrowing_dstar*.json files."""
    files = sorted(DATA.glob("narrowing_dstar*.json"))
    if len(files) < 2:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    pairs = []
    for fp in files:
        if fp.stem.endswith("_tight"):
            continue
        d = json.loads(fp.read_text())
        if d.get("D_star") is None:
            continue
        ref = d["ref"].replace("st__", "").split("__")[-1]
        alt = d["alt"].replace("st__", "").split("__")[-1]
        label = f"{ref} ↔ {alt}\nD*={d['D_star']}, asym={d['sat_score']:.3f}"
        traj = [t for t in d["trajectory"] if t.get("step") == "bisect"]
        Ds = [t["D"] for t in traj]
        scores = [t["score"] for t in traj]
        ax.plot(Ds, scores, "o-", lw=1.5, label=label, markersize=6, alpha=0.8)
        ax.axvline(d["D_star"], color=ax.lines[-1].get_color(), lw=0.8, ls=":", alpha=0.5)
        pairs.append((ref, alt, d["D_star"], d["sat_score"]))
    ax.set_xscale("log")
    ax.set_xlabel("chart dimension D")
    ax.set_ylabel("held-out top-1 (5-seed mean)")
    ax.set_title("Cross-pair narrowing: D* and asymptote vary by encoder pair")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.4, 1.02)
    fig.tight_layout()
    fig.savefig(FIG / "multi_pair_dstar.png", dpi=150)
    plt.close(fig)
    print(f"  wrote figures/multi_pair_dstar.png  ({len(pairs)} pairs)")


def plot_narrowing_dstar() -> None:
    for tag, fname in [("loose", "narrowing_dstar.json"),
                       ("tight", "narrowing_dstar_tight.json")]:
        d = load(fname)
        if d is None:
            continue
        traj = d["trajectory"]
        # Bisection trajectory: x = iteration, y = D probed, color = saturated?
        bisect_steps = [t for t in traj if t.get("step") == "bisect"]
        if not bisect_steps:
            continue
        iters = [t["iter"] for t in bisect_steps]
        Ds = [t["D"] for t in bisect_steps]
        sat = [t["saturated"] for t in bisect_steps]
        scores = [t["score"] for t in bisect_steps]

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))

        # left: D probed at each iteration with saturated/below colour
        for i, D, s in zip(iters, Ds, sat):
            color = "#2ca02c" if s else "#d62728"
            ax[0].scatter([i], [D], s=80, color=color, edgecolor="black", zorder=3)
        ax[0].plot(iters, Ds, color="grey", lw=0.8, alpha=0.6, zorder=2)
        ax[0].axhline(d["D_star"], color="blue", lw=1, ls="--",
                      label=f"D* = {d['D_star']}")
        ax[0].set_xlabel("bisection iteration")
        ax[0].set_ylabel("D probed")
        ax[0].set_title(f"Bisection trajectory  (tol={d['tol']})")
        ax[0].grid(alpha=0.3)
        ax[0].legend(fontsize=9)

        # right: score at each probed D with asymptote band
        sat_score = d["sat_score"]; sat_std = d["sat_std"]
        ax[1].axhline(sat_score, color="black", lw=1,
                      label=f"asymptote {sat_score:.4f} ± {sat_std:.4f}")
        ax[1].axhspan(sat_score - d["tol"], sat_score + d["tol"],
                      color="grey", alpha=0.15,
                      label=f"saturation band (±{d['tol']})")
        for D, sc, s in zip(Ds, scores, sat):
            color = "#2ca02c" if s else "#d62728"
            ax[1].scatter([D], [sc], s=80, color=color, edgecolor="black", zorder=3)
        ax[1].axvline(d["D_star"], color="blue", lw=1, ls="--",
                      label=f"D* = {d['D_star']}")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("D")
        ax[1].set_ylabel(d["metric"])
        ax[1].set_title(f"Score at each probed D  (tol={d['tol']})")
        ax[1].grid(alpha=0.3)
        ax[1].legend(fontsize=8, loc="lower right")

        fig.tight_layout()
        out = FIG / f"narrowing_dstar_{tag}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  wrote figures/{out.name}  (D*={d['D_star']}, tol={d['tol']})")


def plot_platonic_score() -> None:
    d = load("platonic_score.json")
    if d is None:
        return
    rows = sorted(d["rows"], key=lambda r: -r["pcs_mean"])
    labels = [r["label"] for r in rows]
    pcs = np.array([r["pcs_mean"] for r in rows])
    pcs_std = np.array([r["pcs_std"] for r in rows])
    cent = np.array([r["centrality"] or 0.0 for r in rows])
    nominal = np.array([r["nominal_dim"] for r in rows], dtype=float)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

    # left: PCS ranking with error bars
    y = np.arange(len(rows))
    ax[0].barh(y, pcs, xerr=pcs_std, color="#3a82f7", alpha=0.85,
               edgecolor="black", error_kw=dict(ecolor="black", capsize=3))
    ax[0].scatter(cent, y, color="#d62728", marker="D", s=60, zorder=3,
                  label="centrality (exp 10)")
    ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=10)
    ax[0].set_xlabel("score")
    ax[0].set_xlim(0.94, 1.005)
    ax[0].axvline(1.0, color="black", lw=0.7, ls=":")
    ax[0].set_title("(a) Platonic Centroid Score (held-out, 3-seed)")
    ax[0].legend(loc="lower right", fontsize=9)
    ax[0].grid(alpha=0.3, axis="x")
    ax[0].invert_yaxis()

    # right: PCS vs nominal dim with extrapolation
    fit_p = d["extrapolation"]["pcs_saturation"]
    fit_d = d["extrapolation"]["deficit_power_law"]
    ax[1].errorbar(nominal, pcs, yerr=pcs_std, fmt="o", markersize=10,
                   color="#3a82f7", ecolor="black", capsize=3, elinewidth=1)
    for x, y_, lab in zip(nominal, pcs, labels):
        ax[1].annotate(lab, (x, y_), xytext=(7, 0), textcoords="offset points",
                       fontsize=8)
    # show the constrained saturation curve (R^2 may be low; we report it honestly)
    if nominal.size > 0:
        xx = np.geomspace(nominal.min() * 0.7, nominal.max() * 4, 50)
        yy = fit_p["c_inf"] - fit_p["A"] * xx ** (-fit_p["alpha"])
        ax[1].plot(xx, yy, "k--", lw=1, alpha=0.5,
                   label=f"saturation: c∞={fit_p['c_inf']:.3f}, "
                         f"α={fit_p['alpha']:.2f}, R²={fit_p['R2']:.2f}")
        ax[1].axhline(fit_p["c_inf"], color="grey", lw=0.7, ls=":")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("encoder nominal output dimension")
    ax[1].set_ylabel("Platonic Centroid Score (held-out top-1)")
    ax[1].set_title("(b) PCS vs capability  (extrapolation cap c∞ ≤ 1.0)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].set_ylim(0.94, 1.005)

    fig.suptitle("Platonic Centroid Score: an unsupervised quality metric",
                 fontsize=13, y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "platonic_score.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/platonic_score.png  "
          f"(PCS range {pcs.min():.3f}–{pcs.max():.3f}; "
          f"saturation R²={fit_p['R2']:.2f})")


def plot_capability_convergence() -> None:
    d = load("capability_convergence.json")
    if d is None:
        return

    meta = d["encoder_meta"]
    centrality = d["centrality"]
    burden = d["closure_burden"]
    pairs = d["pair_results"]
    bge = d["bge_scaling"]
    encoders = d["encoders"]

    # color by family
    family_colors = {
        "Google":  "#4285F4",
        "OpenAI":  "#10A37F",
        "BGE":     "#FF6F00",
        "E5":      "#9467BD",
        "MPNet":   "#8C564B",
        "Cohere":  "#E91E63",
    }

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # -------- (A) capability (nominal dim) vs centrality ----------
    xs, ys, labels, fams = [], [], [], []
    for n in encoders:
        xs.append(meta[n]["nominal_dim"])
        ys.append(centrality[n])
        labels.append(meta[n]["label"])
        fams.append(meta[n]["family"])
    xs_a = np.array(xs, dtype=float); ys_a = np.array(ys)
    for x, y, lab, f in zip(xs_a, ys_a, labels, fams):
        ax_a.scatter(x, y, s=120, color=family_colors.get(f, "grey"),
                     edgecolor="black", zorder=3, label=f if f not in ax_a.get_legend_handles_labels()[1] else None)
        ax_a.annotate(lab, (x, y), xytext=(6, 6), textcoords="offset points",
                      fontsize=8)
    # log-linear trend on capability
    log_x = np.log10(xs_a)
    coef = np.polyfit(log_x, ys_a, 1)
    xx = np.linspace(log_x.min() - 0.05, log_x.max() + 0.05, 50)
    ax_a.plot(10**xx, np.polyval(coef, xx), "k--", lw=1, alpha=0.6,
              label=f"trend (slope={coef[0]:.3f}/decade)")
    ax_a.set_xscale("log")
    ax_a.set_xlabel("encoder nominal output dimension (log scale)")
    ax_a.set_ylabel("centrality:  mean top-1 to all other encoders")
    ax_a.set_title("(a) Capability → centrality on family graph")
    ax_a.grid(alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=8)

    # -------- (B) capability vs closure burden ----------
    ys_b = np.array([burden[n] for n in encoders])
    for x, y, lab, f in zip(xs_a, ys_b, labels, fams):
        ax_b.scatter(x, y, s=120, color=family_colors.get(f, "grey"),
                     edgecolor="black", zorder=3)
        ax_b.annotate(lab, (x, y), xytext=(6, 6), textcoords="offset points",
                      fontsize=8)
    coef_b = np.polyfit(log_x, ys_b, 1)
    ax_b.plot(10**xx, np.polyval(coef_b, xx), "k--", lw=1, alpha=0.6,
              label=f"trend (slope={coef_b[0]:.4f}/decade)")
    ax_b.set_xscale("log")
    ax_b.set_xlabel("encoder nominal output dimension (log scale)")
    ax_b.set_ylabel("closure burden:  mean triangle residual containing encoder")
    ax_b.set_title("(b) Capability → less family-chart inconsistency")
    ax_b.grid(alpha=0.3)
    ax_b.legend(loc="upper right", fontsize=8)
    ax_b.invert_yaxis()  # lower burden is better, plot up = better

    # -------- (C) BGE within-family scaling vs fixed external reference ----------
    if bge:
        bge_x = [r["nominal_dim"] for r in bge]
        bge_y = [r["audit"]["xspace_top1"] for r in bge]
        bge_lab = [meta[r["encoder"]]["label"] for r in bge]
        ax_c.plot(bge_x, bge_y, "o-", lw=2, markersize=12,
                  color=family_colors["BGE"], markeredgecolor="black")
        for x, y, lab in zip(bge_x, bge_y, bge_lab):
            ax_c.annotate(lab, (x, y), xytext=(8, -10), textcoords="offset points",
                          fontsize=10, fontweight="bold")
        ax_c.set_xscale("log")
        ax_c.set_xlabel(f"BGE encoder size (nominal dim, log scale)")
        ax_c.set_ylabel(f"top-1 alignment to {meta[bge[0]['ref']]['label']}")
        ax_c.set_title("(c) Within-family scaling:  larger BGE → tighter alignment to OpenAI")
        ax_c.grid(alpha=0.3)
        # add y-margin
        ymin = min(bge_y) - 0.01; ymax = max(bge_y) + 0.005
        ax_c.set_ylim(ymin, ymax)

    # -------- (D) all-pairs alignment heatmap, sorted by centrality ----------
    order = sorted(encoders, key=lambda n: -centrality[n])
    short_labels = [meta[n]["label"] for n in order]
    n_enc = len(order)
    M = np.full((n_enc, n_enc), np.nan)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i == j:
                M[i, j] = 1.0
                continue
            key = f"{a}::{b}" if f"{a}::{b}" in pairs else f"{b}::{a}"
            if key in pairs:
                M[i, j] = pairs[key]["xspace_top1"]
    # symmetric heatmap
    im = ax_d.imshow(M, cmap="viridis", vmin=0.93, vmax=1.0, aspect="auto")
    ax_d.set_xticks(range(n_enc)); ax_d.set_yticks(range(n_enc))
    ax_d.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=8)
    ax_d.set_yticklabels(short_labels, fontsize=8)
    ax_d.set_title("(d) All-pairs alignment top-1   (rows/cols by centrality)")
    for i in range(n_enc):
        for j in range(n_enc):
            v = M[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.97 else "black"
                ax_d.text(j, i, f"{v:.2f}", ha="center", va="center",
                          fontsize=7, color=color)
    plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04, label="top-1")

    fig.suptitle("Capability → convergence on the Platonic manifold",
                 fontsize=14, y=0.995, fontweight="bold")
    fig.savefig(FIG / "capability_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/capability_convergence.png  "
          f"(centrality slope = {coef[0]:+.3f}/decade, "
          f"burden slope = {coef_b[0]:+.4f}/decade)")


def plot_negative_control() -> None:
    d = load("negative_control.json")
    if d is None:
        return
    rows = d["noise_sweep"]
    eps = np.array([r["eps"] for r in rows])
    top1 = np.array([r["audit"]["xspace_top1"] for r in rows])
    mrr = np.array([r["audit"]["xspace_mrr10"] for r in rows])
    mknn = np.array([r["audit"]["mknn_at_10"] for r in rows])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(eps, top1, "o-", lw=2, label="top-1")
    ax.plot(eps, mrr, "s-", lw=1.5, label="MRR@10")
    ax.plot(eps, mknn, "^-", lw=1.2, label="mkNN@10")
    ax.set_xlabel("Gaussian noise σ added to alt rows (then renormalized)")
    ax.set_ylabel("held-out alignment quality")
    ax.set_title("Negative control: noise sensitivity")
    ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "negative_control.png", dpi=150)
    plt.close(fig)
    print("  wrote figures/negative_control.png")


def main() -> int:
    plot_headline_2x2()
    plot_dimensional_collapse()
    plot_encoder_zoo()
    plot_anchor_scaling()
    plot_pas_floor()
    plot_domain_holdout()
    plot_negative_control()
    plot_narrowing_dstar()
    plot_multi_pair_dstar()
    plot_capability_convergence()
    plot_platonic_score()
    return 0


if __name__ == "__main__":
    sys.exit(main())
