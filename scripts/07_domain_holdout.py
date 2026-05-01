"""07: By-domain holdout — does the rotation generalize across topics?

The corpus is 10 blocks of 200 sentences each, one per domain (astronomy,
neuroscience, thermodynamics, optics, molecular biology, cryptography,
compilers, NLP, statistics, mathematics).

For each held-out domain, fit the rotation on the 1800 sentences from the
other 9 domains, then evaluate paired retrieval and audit metrics on the
200-sentence held-out domain. Also report random by-sample holdout as a
comparison baseline.

If the rotation is universal (PRH-style), held-out domains should align
nearly as well as held-out random samples. If alignment depends on
in-distribution training, by-domain numbers should be measurably worse.

Output: data/domain_holdout.json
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


def domains_from_corpus() -> list[tuple[str, np.ndarray]]:
    corpus = (EMB_DIR / "corpus.jsonl").read_text().splitlines()
    domain_to_idx: dict[str, list[int]] = {}
    for line in corpus:
        if not line.strip():
            continue
        rec = json.loads(line)
        domain_to_idx.setdefault(rec["domain"], []).append(rec["idx"])
    return [(d, np.asarray(sorted(idx))) for d, idx in domain_to_idx.items()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None)
    ap.add_argument("--alt", default=None)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--out", default=str(DATA_DIR / "domain_holdout.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    ref = args.ref or cached[0]
    alt = args.alt or next(c for c in cached if c != ref)
    X_ref = np.load(EMB_DIR / f"{ref}.npy")
    X_alt = np.load(EMB_DIR / f"{alt}.npy")
    Yr, Ya = harmonize(X_ref, X_alt, D=args.D)

    domains = domains_from_corpus()
    print(f"[domain-holdout] D={args.D}  ref={ref}  alt={alt}")
    print(f"  domains: {[d for d, _ in domains]}\n")

    rows: list[dict] = []
    print(f"{'held_domain':>20}  {'n_train':>8} {'n_held':>7}  "
          f"{'top1':>7} {'mrr10':>7} {'mknn@10':>9} {'max_dist':>9}")
    for held_name, held_idx in domains:
        all_idx = np.arange(Yr.shape[0])
        train_idx = np.setdiff1d(all_idx, held_idx)
        m = fit_procrustes(Yr[train_idx], Ya[train_idx])
        rep = audit(Yr[held_idx], Ya[held_idx], Ya[held_idx] @ m.R)
        rows.append({"held_domain": held_name,
                     "n_train": int(train_idx.size),
                     "n_held": int(held_idx.size),
                     "audit": rep})
        print(f"{held_name:>20}  {train_idx.size:>8d} {held_idx.size:>7d}  "
              f"{rep['xspace_top1']:>7.3f} {rep['xspace_mrr10']:>7.3f} "
              f"{rep['mknn_at_10']:>9.3f} {rep['max_distortion']:>9.3f}")

    # baseline: random by-sample 200-of-2000 holdout, same-size, averaged over 10 seeds
    print("\nrandom 200-of-2000 holdout baseline (seeds 0..9):")
    base: list[dict] = []
    for s in range(10):
        rng = np.random.default_rng(s)
        perm = rng.permutation(Yr.shape[0])
        held_idx = perm[:200]; train_idx = perm[200:]
        m = fit_procrustes(Yr[train_idx], Ya[train_idx])
        rep = audit(Yr[held_idx], Ya[held_idx], Ya[held_idx] @ m.R)
        base.append({"seed": s, "audit": rep})
    print(f"  mean top1     = {np.mean([b['audit']['xspace_top1'] for b in base]):.3f}")
    print(f"  mean mrr10    = {np.mean([b['audit']['xspace_mrr10'] for b in base]):.3f}")
    print(f"  mean mknn@10  = {np.mean([b['audit']['mknn_at_10'] for b in base]):.3f}")
    print(f"  mean max_dist = {np.mean([b['audit']['max_distortion'] for b in base]):.3f}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args), "ref": ref, "alt": alt,
               "by_domain": rows, "random_baseline": base}
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
