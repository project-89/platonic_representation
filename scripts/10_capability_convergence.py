"""10: Capability vs convergence — does encoder capability predict alignment?

The Platonic Representation Hypothesis (Huh et al. 2024) claims that
representations across independently-trained models *converge* with capability.
Here we test that claim directly with our encoder zoo.

For each ordered pair (A, B) of cached encoders we compute the held-out
paired top-1 alignment after a Procrustes rotation in a common D-dim chart.
Then per encoder we compute:
    centrality_top1   = mean held-out top-1 to all OTHER encoders
                        (how close is this encoder to the family centroid?)
    closure_burden    = mean triangle closure residual over all triangles
                        in which this encoder participates
                        (how much does this encoder destabilize the family?)

If PRH-capability holds: centrality should rise with capability, closure
burden should fall with capability.

We additionally compute a within-family scaling curve: BGE-small / base /
large each aligned to OpenAI-3-large as a fixed external reference. As BGE
parameter count rises, alignment to OpenAI should improve monotonically.

Output: data/capability_convergence.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import (audit, fit_procrustes, harmonize, spherical_pca_chart,  # noqa: E402
                 triangle_closure)

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"

# A best-effort capability ordering. nominal_dim is a noisy proxy; we also
# track a coarse capability_rank derived from public model-card facts.
ENCODER_META = {
    # name (slug)                              : (nominal_dim, capability_rank, family, label)
    "gemini-embedding-001":                       (768,  6, "Google",  "Gemini-emb"),
    "openai-text-embedding-3-large":              (3072, 7, "OpenAI",  "OpenAI-3-large"),
    "openai-text-embedding-3-small":              (1536, 5, "OpenAI",  "OpenAI-3-small"),
    "openai-text-embedding-ada-002":              (1536, 4, "OpenAI",  "ada-002"),
    "cohere-embed-english-v3.0":                  (1024, 5, "Cohere",  "Cohere-v3"),
    "st__BAAI__bge-large-en-v1.5":                (1024, 5, "BGE",     "BGE-large"),
    "st__BAAI__bge-base-en-v1.5":                 (768,  4, "BGE",     "BGE-base"),
    "st__BAAI__bge-small-en-v1.5":                (384,  3, "BGE",     "BGE-small"),
    "st__intfloat__e5-large-v2":                  (1024, 5, "E5",      "E5-large"),
    "st__intfloat__e5-base-v2":                   (768,  4, "E5",      "E5-base"),
    "st__sentence-transformers__all-mpnet-base-v2": (768, 3, "MPNet",  "MPNet-base"),
}


def meta(name: str) -> tuple[int, int, str, str]:
    return ENCODER_META.get(name, (0, 0, "?", name))


def all_pairs_alignment(spaces: dict, *, D: int, n_held: int, seeds: list[int]
                        ) -> dict[tuple[str, str], dict]:
    """Pairwise held-out alignment for every (A, B) pair (A ≠ B)."""
    print(f"[all-pairs] D={D}  n_held={n_held}  seeds={len(seeds)}  "
          f"encoders={len(spaces)}\n")
    # one chart per encoder
    charts = {n: spherical_pca_chart(np.asarray(X, dtype=float), D=D, whiten=True)[0]
              for n, X in spaces.items()}
    N = next(iter(charts.values())).shape[0]
    pair_results: dict[tuple[str, str], dict] = {}
    names = list(spaces.keys())
    print(f"{'A':>32}  {'B':>32}  {'top1_held':>9} {'mknn':>7}")
    for a, b in itertools.combinations(names, 2):
        # average over seeds
        per_seed = []
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(N)
            held = perm[:n_held]; train = perm[n_held:]
            m = fit_procrustes(charts[b][train], charts[a][train])  # a → b
            rep = audit(charts[b][held], charts[a][held], charts[a][held] @ m.R)
            per_seed.append(rep)
        keys = ["xspace_top1", "xspace_mrr10", "mknn_at_10", "max_distortion"]
        means = {k: float(np.mean([r[k] for r in per_seed])) for k in keys}
        pair_results[(a, b)] = means
        a_lbl = meta(a)[3]; b_lbl = meta(b)[3]
        print(f"{a_lbl:>32}  {b_lbl:>32}  {means['xspace_top1']:>9.3f} {means['mknn_at_10']:>7.3f}")
    return pair_results


def per_encoder_centrality(pair_results: dict, names: list[str]) -> dict:
    """Per-encoder mean alignment to all others (centrality on the family graph)."""
    centrality = {}
    for n in names:
        scores = []
        for (a, b), rep in pair_results.items():
            if n in (a, b):
                scores.append(rep["xspace_top1"])
        centrality[n] = float(np.mean(scores)) if scores else 0.0
    return centrality


def per_encoder_closure_burden(charts: dict, names: list[str]) -> dict:
    """Mean closure residual of triangles containing each encoder."""
    burden_sum = {n: 0.0 for n in names}
    burden_count = {n: 0 for n in names}
    for a, b, c in itertools.combinations(names, 3):
        result = triangle_closure(charts, a, b, c)
        for n in (a, b, c):
            burden_sum[n] += result["closure_residual"]
            burden_count[n] += 1
    return {n: burden_sum[n] / max(burden_count[n], 1) for n in names}


def bge_family_scaling(spaces: dict, *, ref_name: str, D: int,
                       n_held: int, seeds: list[int]) -> list[dict]:
    """Fit each BGE-* against a fixed external reference."""
    bge_members = sorted([n for n in spaces if "bge-" in n.lower()],
                         key=lambda n: meta(n)[0])  # by nominal dim
    if ref_name not in spaces:
        print(f"  [skip BGE scaling] reference {ref_name!r} not cached")
        return []
    Y_ref_full = np.asarray(spaces[ref_name], dtype=float)
    rows = []
    for bge in bge_members:
        Y_bge_full = np.asarray(spaces[bge], dtype=float)
        Yr, Ya = harmonize(Y_ref_full, Y_bge_full, D=D)
        N = Yr.shape[0]
        per_seed = []
        for s in seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(N)
            held = perm[:n_held]; train = perm[n_held:]
            m = fit_procrustes(Yr[train], Ya[train])
            rep = audit(Yr[held], Ya[held], Ya[held] @ m.R)
            per_seed.append(rep)
        keys = ["xspace_top1", "xspace_mrr10", "mknn_at_10", "max_distortion"]
        means = {k: float(np.mean([r[k] for r in per_seed])) for k in keys}
        rows.append({"encoder": bge, "ref": ref_name,
                     "nominal_dim": meta(bge)[0], "audit": means})
        print(f"  BGE → {meta(ref_name)[3]:<16}  {meta(bge)[3]:<12} "
              f"(d={meta(bge)[0]:>4})  top1={means['xspace_top1']:.3f}  "
              f"mknn={means['mknn_at_10']:.3f}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--n-held", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bge-ref", default="openai-text-embedding-3-large")
    ap.add_argument("--out", default=str(DATA_DIR / "capability_convergence.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    if len(cached) < 3:
        print("Need at least 3 encoders cached.", file=sys.stderr)
        return 1
    print(f"[cap-conv] encoders={cached}\n")
    spaces = {n: np.load(EMB_DIR / f"{n}.npy") for n in cached}
    seeds = list(range(args.seeds))

    # 1. all-pairs alignment matrix
    pair_results = all_pairs_alignment(spaces, D=args.D, n_held=args.n_held,
                                       seeds=seeds)

    # 2. per-encoder centrality
    print("\n[centrality] mean held-out top-1 to all other encoders")
    centrality = per_encoder_centrality(pair_results, cached)
    for n in sorted(cached, key=lambda x: -centrality[x]):
        print(f"  {meta(n)[3]:<20} d={meta(n)[0]:>4}  "
              f"centrality={centrality[n]:.3f}")

    # 3. per-encoder closure burden
    charts = {n: spherical_pca_chart(np.asarray(spaces[n], dtype=float),
                                     D=args.D, whiten=True)[0]
              for n in cached}
    print("\n[closure burden] mean triangle closure residual containing this encoder")
    burden = per_encoder_closure_burden(charts, cached)
    for n in sorted(cached, key=lambda x: burden[x]):
        print(f"  {meta(n)[3]:<20} d={meta(n)[0]:>4}  burden={burden[n]:.3f}")

    # 4. BGE within-family scaling against fixed external reference
    print(f"\n[BGE scaling] each BGE-* aligned to {meta(args.bge_ref)[3]}")
    scaling = bge_family_scaling(spaces, ref_name=args.bge_ref,
                                 D=args.D, n_held=args.n_held, seeds=seeds)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "encoders": cached,
        "encoder_meta": {n: {"nominal_dim": meta(n)[0],
                             "capability_rank": meta(n)[1],
                             "family": meta(n)[2],
                             "label": meta(n)[3]}
                         for n in cached},
        "pair_results": {f"{a}::{b}": v for (a, b), v in pair_results.items()},
        "centrality": centrality,
        "closure_burden": burden,
        "bge_scaling": scaling,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
