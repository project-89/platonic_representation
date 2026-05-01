# Data artifacts

Each experiment in `scripts/` writes a single JSON file here. Re-running an experiment
overwrites its file in place. `plot_all.py` reads only from this directory; no compute
is required to regenerate figures from these artifacts.

| File | Produced by | Contents |
|---|---|---|
| `headline_2x2.json` | `02_headline_2x2.py` | All four conditions of the Procrustes-vs-Lohe × in-sample-vs-held-out matrix per encoder pair |
| `dimensional_collapse.json` | `03_dimensional_collapse.py` | Per-D audit on train + held splits, plus PCA variance captured at each D |
| `encoder_zoo.json` | `04_encoder_zoo.py` | Pairwise audits + triangle-closure residuals across all cached encoders |
| `anchor_scaling.json` | `05_anchor_scaling.py` | Held-out alignment as a function of N paired anchors |
| `pas_floor_ablation.json` | `06_pas_floor_ablation.py` | Lohe telemetry + held-out audit at each PAS-floor value |
| `domain_holdout.json` | `07_domain_holdout.py` | Leave-one-domain-out audits + random by-sample baseline |
| `negative_control.json` | `08_negative_control.py` | Random-rotation recovery test + Gaussian-noise sweep |

All audit reports use the same key schema:

```json
{
  "n": 600,
  "xspace_top1": 0.987,
  "xspace_mrr10": 0.994,
  "mknn_at_10": 0.516,
  "xspace_diag_cos": 0.872,
  "xspace_residual": 0.123,
  "max_distortion": 0.357,
  "corr_angle_ref_alt": 0.876,
  "corr_angle_ref_aligned": 0.876,
  "corr_curv_ref_alt": 0.824,
  "corr_curv_ref_aligned": 0.824,
  "corr_pas_ref_alt": 0.78,
  "corr_pas_ref_aligned": 0.78,
  "corr_dist_ref_alt": 0.50,
  "corr_dist_ref_aligned": 0.50
}
```

See `scripts/crt.py:audit()` for the definitions.
