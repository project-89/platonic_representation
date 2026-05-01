"""Canonical Resonance Transform (CRT) — self-contained reference implementation.

Pure NumPy. No dependency on the parent coherence_lattice library.
Companion code for the paper:
  "The Platonic Rotation: Constructive Alignment Between Text Embedding Models
   via Lohe Dynamics on the Hypersphere"

Pipeline:
  1. Spherical-PCA chart  : project two heterogeneous embedding spaces into a
                            common dimension D, whitened, on S^(D-1).
  2. Procrustes rotation  : weighted orthogonal Procrustes (det=+1).
  3. Lohe / Kuramoto flow : tangent-projected nearest-neighbor pull on S^(D-1)
                            under a coherence-floor (PAS) legality corridor.
  4. Final Procrustes     : polish, reads off R from the flowed positions.

All routines accept and return numpy.ndarray with shape (N, d).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Geometric primitives
# --------------------------------------------------------------------------- #

def l2n(v: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization onto S^(d-1)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True) + EPS
    return v / n


def kinematics(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-step angle and curvature for a unit-vector trajectory on S^(d-1).

    angle[t] = arccos(<x_t, x_{t-1}>);   curvature[t] is the normalized rejection
    of v_t = x_t - x_{t-1} from v_{t-1}, capturing turning rate.
    """
    X = l2n(np.asarray(X, dtype=float))
    T = X.shape[0]
    ang = np.zeros(T, dtype=float)
    curv = np.zeros(T, dtype=float)
    if T > 1:
        dots = np.sum(X[1:] * X[:-1], axis=1)
        ang[1:] = np.arccos(np.clip(dots, -1.0, 1.0))
    if T > 2:
        V = X[1:] - X[:-1]
        v_prev, v_curr = V[:-1], V[1:]
        norm_prev = np.linalg.norm(v_prev, axis=1, keepdims=True)
        proj = (np.sum(v_curr * v_prev, axis=1, keepdims=True) / (norm_prev**2 + EPS)) * v_prev
        diff = v_curr - proj
        curv[2:] = np.linalg.norm(diff, axis=1) / (np.linalg.norm(v_curr, axis=1) + EPS)
    return ang, curv


def pas_ema(X: np.ndarray, alpha: float = 0.90) -> np.ndarray:
    """Phase-Alignment Score via EMA of unit vectors. Returns pas[t] = ||m_t||.

    PAS is the magnitude of the running mean direction — the Kuramoto order
    parameter |<e^{iθ}>| generalized to S^(d-1).
    """
    X = l2n(np.asarray(X, dtype=float))
    m = np.zeros(X.shape[1], dtype=float)
    out = np.zeros(X.shape[0], dtype=float)
    for i, x in enumerate(X):
        m = alpha * m + (1 - alpha) * x
        out[i] = float(np.linalg.norm(m))
    return out


# --------------------------------------------------------------------------- #
# Spherical-PCA chart
# --------------------------------------------------------------------------- #

def spherical_pca_chart(X: np.ndarray, D: int, *, whiten: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Project rows of X onto top-D principal directions and renormalize to S^(D-1).

    Returns (Y, U) where Y has shape (N, D), unit-rows, and U is the d×D basis.
    If whiten=True, divides each principal axis by its singular value scale.
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    D = min(D, Vt.shape[0])
    basis = Vt[:D].T               # d × D
    Y = Xc @ basis                 # N × D
    if whiten and S[:D].min() > EPS:
        Y = Y / (S[:D] / np.sqrt(max(X.shape[0] - 1, 1)))
    return l2n(Y), basis


def harmonize(X_ref: np.ndarray, X_alt: np.ndarray, D: int, *, whiten: bool = True
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Bring two heterogeneous spaces into a common D-dimensional spherical chart."""
    Yr, _ = spherical_pca_chart(X_ref, D, whiten=whiten)
    Ya, _ = spherical_pca_chart(X_alt, D, whiten=whiten)
    return Yr, Ya


# --------------------------------------------------------------------------- #
# Procrustes (rotation only, det=+1)
# --------------------------------------------------------------------------- #

@dataclass
class CRSModel:
    R: np.ndarray          # (D, D) orthogonal, det=+1
    mu_ref: np.ndarray     # (D,) — zero unless center=True
    mu_alt: np.ndarray     # (D,)


def fit_procrustes(X_ref: np.ndarray, X_alt: np.ndarray,
                   weights: Optional[np.ndarray] = None,
                   *, center: bool = False) -> CRSModel:
    """Weighted orthogonal Procrustes: argmin_R || (X_alt - mu) R - (X_ref - mu) ||_F.

    Pure rotation: R orthogonal with det(R) = +1.
    """
    Xr = l2n(np.asarray(X_ref, dtype=float))
    Xa = l2n(np.asarray(X_alt, dtype=float))
    if center:
        mu_r, mu_a = Xr.mean(0), Xa.mean(0)
        Ar, Aa = Xr - mu_r, Xa - mu_a
    else:
        mu_r = np.zeros(Xr.shape[1]); mu_a = np.zeros(Xa.shape[1])
        Ar, Aa = Xr, Xa
    if weights is not None:
        w = np.asarray(weights, dtype=float).reshape(-1)
        w = w / (w.sum() + EPS)
        M = (Aa * w[:, None]).T @ (Ar * w[:, None])
    else:
        M = Aa.T @ Ar
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    if np.linalg.det(R) < 0:        # ensure proper rotation
        U[:, -1] *= -1
        R = U @ Vt
    return CRSModel(R=R, mu_ref=mu_r, mu_alt=mu_a)


def apply_crs(model: CRSModel, X_alt: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Map X_alt → ref-space coordinates via the fitted rotation."""
    Xa = l2n(np.asarray(X_alt, dtype=float))
    if center:
        Xa = Xa - model.mu_alt
    Y = Xa @ model.R
    if center:
        Y = Y + model.mu_ref
    return l2n(Y)


# --------------------------------------------------------------------------- #
# Lohe / Kuramoto flow on S^(D-1)
# --------------------------------------------------------------------------- #

def _project_tangent(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Project Y onto the tangent space of S^(d-1) at X (row-wise)."""
    dots = np.sum(X * Y, axis=1, keepdims=True)
    return Y - dots * X


def fit_lohe(X_ref: np.ndarray, X_alt: np.ndarray, *,
             steps: int = 300,
             dt: float = 0.20,
             K: float = 1.25,
             pas_floor: float = 0.70,
             eps_dpas: float = 1e-4,
             eps_speed: float = 1e3,
             use_nn_targets: bool = True,
             anchors: Optional[np.ndarray] = None) -> Tuple[CRSModel, Dict[str, float]]:
    """Lohe / vector-Kuramoto flow on S^(D-1) with PAS-floor legality corridor.

    Update (per row, in tangent space):
        x ← normalize(x + dt*K * P_T(x, t - x))

    where t is either (i) the nearest-neighbor of x in X_ref (use_nn_targets=True)
    or (ii) X_ref[anchors] when explicit pair indices are given.

    Legality gate (each step): energy must descend, speed bounded, PAS must not
    drop below pas_floor and must not decrease by more than eps_dpas. Backtracks
    by halving dt up to 5× before terminating.

    Returns (CRSModel, telemetry) where the rotation is read off by Procrustes
    on the flowed positions.
    """
    Xr = l2n(np.asarray(X_ref, dtype=float))
    Xa = l2n(np.asarray(X_alt, dtype=float))
    N, d = Xa.shape
    if Xr.shape[1] != d:
        raise ValueError("ref and alt must share dimensionality; chart first via harmonize()")

    # initial targets
    if anchors is not None:
        Ti = Xr[anchors]
    elif use_nn_targets:
        S = Xa @ Xr.T
        Ti = Xr[np.argmax(S, axis=1)]
    else:
        if Xr.shape[0] != N:
            raise ValueError("paired mode requires N_ref == N_alt")
        Ti = Xr

    def energy(X: np.ndarray, T: np.ndarray) -> float:
        return float(np.mean(1.0 - np.sum(X * T, axis=1)))

    X = Xa.copy()
    E_prev = energy(X, Ti)
    dt_curr = float(dt)
    accepted = 0
    backtracks = 0
    for _ in range(max(1, int(steps))):
        V = _project_tangent(X, Ti - X)
        speed = float(np.mean(np.linalg.norm(V, axis=1)))
        bt, updated = 0, False
        while bt < 5:
            X_new = l2n(X + dt_curr * K * V)
            E_new = energy(X_new, Ti)
            PAS_prev = float(np.linalg.norm(X.mean(axis=0)))
            PAS_new = float(np.linalg.norm(X_new.mean(axis=0)))
            dPAS = PAS_new - PAS_prev
            if (E_new <= E_prev and speed <= eps_speed
                    and dPAS >= -eps_dpas and PAS_new >= pas_floor):
                X, E_prev = X_new, E_new
                updated = True
                accepted += 1
                break
            dt_curr *= 0.5
            backtracks += 1
            bt += 1
        if not updated:
            break
        if use_nn_targets:
            S = X @ Xr.T
            Ti = Xr[np.argmax(S, axis=1)]

    # final Procrustes on flowed positions
    model = fit_procrustes(Xr, X, center=False)
    telemetry = {
        "steps_accepted": int(accepted),
        "backtracks": int(backtracks),
        "final_energy": float(E_prev),
        "final_pas": float(np.linalg.norm(X.mean(axis=0))),
    }
    return model, telemetry


# --------------------------------------------------------------------------- #
# Pipeline: chart + Procrustes (+ optional Lohe)
# --------------------------------------------------------------------------- #

def crt_pipeline(X_ref: np.ndarray, X_alt: np.ndarray, *,
                 D: int = 256,
                 use_lohe: bool = True,
                 lohe_kwargs: Optional[dict] = None,
                 train_idx: Optional[np.ndarray] = None
                 ) -> Tuple[CRSModel, np.ndarray, np.ndarray, Dict[str, float]]:
    """Full CRT pipeline.

    Args:
        X_ref, X_alt : (N, d_ref), (N, d_alt) — paired anchors (same N, same row order).
        D            : common-chart dimension.
        use_lohe     : if True, Procrustes + Lohe + final Procrustes; else Procrustes only.
        train_idx    : optional indices into X_ref/X_alt to use for fitting.
                       If None, all rows are used for fitting (in-sample).

    Returns:
        model        : CRSModel (the rotation, in chart coordinates)
        Yr, Ya_chart : reference and alt-in-chart, both unit-rows in (N, D)
        telemetry    : dict of flow stats (empty if use_lohe=False)
    """
    Yr, Ya = harmonize(X_ref, X_alt, D=D)
    if train_idx is None:
        Yr_fit, Ya_fit = Yr, Ya
    else:
        Yr_fit, Ya_fit = Yr[train_idx], Ya[train_idx]
    if use_lohe:
        kw = lohe_kwargs or {}
        model, tele = fit_lohe(Yr_fit, Ya_fit, **kw)
    else:
        model = fit_procrustes(Yr_fit, Ya_fit)
        tele = {}
    return model, Yr, Ya, tele


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    a = a - a.mean(); b = b - b.mean()
    da, db = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float((a @ b) / (da * db))


def _condensed_cos(X: np.ndarray) -> np.ndarray:
    Xn = l2n(X)
    S = Xn @ Xn.T
    D = 1.0 - np.clip(S, -1.0, 1.0)
    iu = np.triu_indices(D.shape[0], 1)
    return D[iu]


def audit(X_ref: np.ndarray, X_alt: np.ndarray, X_alt_aligned: np.ndarray) -> Dict[str, float]:
    """Comprehensive audit: cross-space retrieval, invariants, distortion, MKNN.

    All inputs must have the same shape (N, D) and be paired row-wise.
    """
    Xr = l2n(np.asarray(X_ref, dtype=float))
    Xa = l2n(np.asarray(X_alt, dtype=float))
    Xc = l2n(np.asarray(X_alt_aligned, dtype=float))
    n = Xr.shape[0]

    # invariants (rotation-invariant within a single space)
    ar_ang, ar_curv = kinematics(Xr)
    aa_ang, aa_curv = kinematics(Xa)
    ac_ang, ac_curv = kinematics(Xc)
    ar_pas = pas_ema(Xr); aa_pas = pas_ema(Xa); ac_pas = pas_ema(Xc)
    ar_d = _condensed_cos(Xr); aa_d = _condensed_cos(Xa); ac_d = _condensed_cos(Xc)

    # cross-space retrieval (paired rows)
    diag_cos = float(np.mean(np.sum(Xr * Xc, axis=1)))
    S = Xr @ Xc.T
    nn = np.argmax(S, axis=1)
    top1 = float(np.mean(nn == np.arange(n)))
    k = 10
    order = np.argsort(-S, axis=1)[:, :k]
    mrr = []
    for i in range(n):
        hits = np.where(order[i] == i)[0]
        mrr.append(1.0 / (1 + hits[0]) if hits.size > 0 else 0.0)
    mrr10 = float(np.mean(mrr))
    residual = float(np.linalg.norm(Xc - Xr, ord='fro') / np.sqrt(n * Xr.shape[1]))

    # mutual k-NN agreement (Huh+ 2024 Platonic-Rep style)
    SA = Xr @ Xr.T; SB = Xc @ Xc.T
    np.fill_diagonal(SA, -np.inf); np.fill_diagonal(SB, -np.inf)
    iA = np.argsort(-SA, axis=1)[:, :k]
    iB = np.argsort(-SB, axis=1)[:, :k]
    mknn = float(np.mean([len(set(a).intersection(set(b))) for a, b in zip(iA, iB)]) / k)

    # geometric distortion / roundtrip
    denom = float(np.max(ar_d) + 1e-12)
    max_distortion = float(np.max(np.abs(ar_d - ac_d)) / denom) if ar_d.size > 0 else 0.0

    return {
        "n": int(n),
        "xspace_diag_cos": diag_cos,
        "xspace_top1": top1,
        "xspace_mrr10": mrr10,
        "xspace_residual": residual,
        "mknn_at_10": mknn,
        "corr_angle_ref_alt": _corr(ar_ang, aa_ang),
        "corr_angle_ref_aligned": _corr(ar_ang, ac_ang),
        "corr_curv_ref_alt": _corr(ar_curv, aa_curv),
        "corr_curv_ref_aligned": _corr(ar_curv, ac_curv),
        "corr_pas_ref_alt": _corr(ar_pas, aa_pas),
        "corr_pas_ref_aligned": _corr(ar_pas, ac_pas),
        "corr_dist_ref_alt": _corr(ar_d, aa_d),
        "corr_dist_ref_aligned": _corr(ar_d, ac_d),
        "max_distortion": max_distortion,
    }


# --------------------------------------------------------------------------- #
# Multi-encoder family + triangle closure
# --------------------------------------------------------------------------- #

def fit_family(spaces: Dict[str, np.ndarray], ref: Optional[str] = None, *,
               D: int = 256, use_lohe: bool = False,
               lohe_kwargs: Optional[dict] = None
               ) -> Tuple[str, Dict[str, CRSModel], Dict[str, np.ndarray]]:
    """Fit pairwise CRS models from every encoder onto a common reference encoder.

    Returns (ref_name, models, charts) where models[name] maps name → ref in chart
    space, and charts[name] is the (N, D) spherical-PCA chart for that encoder.
    """
    keys = list(spaces.keys())
    ref_name = ref or keys[0]
    if ref_name not in spaces:
        raise KeyError(f"ref '{ref_name}' not in spaces")
    charts: Dict[str, np.ndarray] = {}
    for name, X in spaces.items():
        Y, _ = spherical_pca_chart(np.asarray(X, dtype=float), D=D, whiten=True)
        charts[name] = Y
    Y_ref = charts[ref_name]
    models: Dict[str, CRSModel] = {}
    models[ref_name] = CRSModel(R=np.eye(Y_ref.shape[1]),
                                mu_ref=np.zeros(Y_ref.shape[1]),
                                mu_alt=np.zeros(Y_ref.shape[1]))
    for name, Y in charts.items():
        if name == ref_name:
            continue
        if use_lohe:
            kw = lohe_kwargs or {}
            m, _ = fit_lohe(Y_ref, Y, **kw)
        else:
            m = fit_procrustes(Y_ref, Y)
        models[name] = m
    return ref_name, models, charts


def triangle_closure(charts: Dict[str, np.ndarray],
                     a: str, b: str, c: str,
                     train_idx: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Closure error for a→b→c→a chain using INDEPENDENTLY-fit pairwise rotations.

    Fits R_{a→b}, R_{b→c}, R_{c→a} directly via Procrustes between each pair
    (not through a shared reference). For mutually consistent geometry, the
    chain product should equal identity; deviation is a real test of family
    consistency, not a tautology of the fitting procedure.

    Returns:
        {
          "closure_residual": ||R_chain - I||_F / sqrt(D),
          "closure_angle_deg": effective rotation angle of the residual,
          "pair_residuals": individual ||R_xy − R_xy_through_ref||_F values
        }

    NOTE: charts must already be in a common D-dimensional spherical chart.
    """
    Ya = charts[a]; Yb = charts[b]; Yc = charts[c]
    if train_idx is not None:
        Ya = Ya[train_idx]; Yb = Yb[train_idx]; Yc = Yc[train_idx]
    # fit_procrustes(X_ref, X_alt) returns R so that X_alt @ R ≈ X_ref.
    # We want R_{a→b}: applied to a, gives b. So set X_ref=Yb, X_alt=Ya.
    R_ab = fit_procrustes(Yb, Ya).R
    R_bc = fit_procrustes(Yc, Yb).R
    R_ca = fit_procrustes(Ya, Yc).R
    R_chain = R_ab @ R_bc @ R_ca
    D = R_chain.shape[0]
    I = np.eye(D)
    closure = float(np.linalg.norm(R_chain - I, ord="fro") / np.sqrt(D))
    # effective rotation angle from trace: cos(theta) = (tr(R) - 1) / 2 in 3D;
    # in d>3, use mean eigen-angle proxy: arccos((tr(R)/D))
    tr = float(np.trace(R_chain)) / D
    angle_deg = float(np.degrees(np.arccos(np.clip(tr, -1.0, 1.0))))
    return {"closure_residual": closure, "closure_angle_deg": angle_deg,
            "trace_over_D": tr}


__all__ = [
    "CRSModel",
    "l2n", "kinematics", "pas_ema",
    "spherical_pca_chart", "harmonize",
    "fit_procrustes", "apply_crs",
    "fit_lohe",
    "crt_pipeline", "audit",
    "fit_family", "triangle_closure",
]
