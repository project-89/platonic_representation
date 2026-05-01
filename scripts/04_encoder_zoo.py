"""04: Encoder zoo — pairwise CRT and triangle closure across all cached embedders.

Tests whether the Platonic rotation is universal across the embedder family.
For each pair (A, B), fits a Procrustes rotation. For each triangle (A, B, C),
computes closure error || R_AB · R_BC · R_CA - I ||_F / sqrt(D).

If the family is geometrically consistent (PRH-style claim), pairwise rotations
should compose to identity. Closure error close to zero is the strong evidence.

Output: data/encoder_zoo.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crt import audit, fit_family, harmonize, triangle_closure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--ref", default=None,
                    help="reference encoder (default: first cached)")
    ap.add_argument("--out", default=str(DATA_DIR / "encoder_zoo.json"))
    args = ap.parse_args(argv)

    cached = sorted(p.stem for p in EMB_DIR.glob("*.npy"))
    if len(cached) < 2:
        print("Need at least 2 cached encoders.", file=sys.stderr)
        return 1
    ref = args.ref or cached[0]
    print(f"[zoo] D={args.D}  ref={ref}  encoders={cached}\n")

    spaces: dict[str, np.ndarray] = {}
    for name in cached:
        arr = np.load(EMB_DIR / f"{name}.npy")
        spaces[name] = arr
        print(f"  {name:50s} shape={arr.shape}")

    # check N consistency
    Ns = [v.shape[0] for v in spaces.values()]
    if len(set(Ns)) > 1:
        print(f"\nN mismatch: {Ns}. Ensure all encoders share the corpus.",
              file=sys.stderr)
        return 1

    # fit family (everyone → ref)
    print(f"\n[fit_family] fitting Procrustes for each encoder → {ref}")
    ref_name, models, charts = fit_family(spaces, ref=ref, D=args.D, use_lohe=False)

    # pairwise audits (ref vs each other in chart)
    pairs: list[dict] = []
    Y_ref = charts[ref_name]
    for name in cached:
        if name == ref_name:
            continue
        Y_alt = charts[name]
        Y_aligned = Y_alt @ models[name].R
        rep = audit(Y_ref, Y_alt, Y_aligned)
        pairs.append({"alt": name, **rep})
        print(f"  {name:40s}  top1={rep['xspace_top1']:.3f}  "
              f"mrr10={rep['xspace_mrr10']:.3f}  mknn@10={rep['mknn_at_10']:.3f}  "
              f"max_dist={rep['max_distortion']:.3f}")

    # triangle closure: independently-fit pairwise rotations (real test, not a tautology)
    print(f"\n[triangles] independently-fit pairwise closure  (a→b→c→a)")
    triangles: list[dict] = []
    for a, b, c in itertools.combinations(cached, 3):
        result = triangle_closure(charts, a, b, c)
        triangles.append({"triangle": [a, b, c], **result})
    print(f"  total triangles: {len(triangles)}")
    print(f"\n  best closures (lowest residual):")
    for t in sorted(triangles, key=lambda x: x["closure_residual"])[:5]:
        print(f"    residual={t['closure_residual']:.4f}  "
              f"angle={t['closure_angle_deg']:6.2f}°  "
              f"{' → '.join(s.replace('st__', '').split('__')[-1] for s in t['triangle'])}")
    print(f"\n  worst closures (highest residual):")
    for t in sorted(triangles, key=lambda x: x["closure_residual"], reverse=True)[:5]:
        print(f"    residual={t['closure_residual']:.4f}  "
              f"angle={t['closure_angle_deg']:6.2f}°  "
              f"{' → '.join(s.replace('st__', '').split('__')[-1] for s in t['triangle'])}")
    closures = [t["closure_residual"] for t in triangles]
    print(f"\n  closure residual: mean={np.mean(closures):.4f}  "
          f"median={np.median(closures):.4f}  max={np.max(closures):.4f}")
    angles = [t["closure_angle_deg"] for t in triangles]
    print(f"  effective angle:  mean={np.mean(angles):.2f}°  "
          f"median={np.median(angles):.2f}°  max={np.max(angles):.2f}°")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "ref": ref_name,
        "encoders": cached,
        "pair_audits": pairs,
        "triangles": triangles,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[saved] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
