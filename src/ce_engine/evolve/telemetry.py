"""Geometric telemetry, >=5-point BIC-averaged scaling fits, and 3-tier inverse pattern distillation.

Turns raw GPU/exact evaluation runs across a ladder of sizes ``N_1 < ... < N_k`` into
structured mathematical diagnostics for bi-level LLM generator mutation and breach-probability
bandit scheduling:
  1. Overdetermined >=5-point BIC model averaging over three 2-parameter scaling laws
     (``c0 + c1/N``, ``c0 + c1/sqrt(N)``, ``a - b*ln(N)`` — >= 3 DOF each) with
     residual-bootstrap ``P_breach(N <= 512)`` and predicted crossing size ``n_breach_hat``.
  2. Held-out ``N_val`` generalization & pathology detection (integrality gap,
     eigenvalue coalescence, tight-zero plateau, small-N overfitting).
  3. 3-Tier Deterministic Inverse Pattern Distiller:
     - Tier 1: 1-WL color refinement / equitable quotient extraction.
     - Tier 2: 1D DFT shift-invariance / circulant sparsity detector.
     - Tier 3: Compact rational block blueprint dictionary for LLM prompting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ce_engine.spec.spec import ExactWitness


@dataclass(slots=True)
class ScalingFitSummary:
    """BIC-averaged 2-parameter scaling fit across ``>= 5`` distinct problem sizes."""

    n_points: int
    dof: int
    model_weights: dict[str, float]
    model_params: dict[str, tuple[float, float]]
    bic_slope: float
    p_breach_512: float
    n_breach_hat: float | None
    pred_at_512: float
    underdetermined: bool = False


@dataclass(slots=True)
class GeometricTelemetryPacket:
    """Rich geometric & scaling-law feedback packet emitted per evolved generator."""

    generator_id: str
    ladder_results: list[tuple[int, float, float, float]]
    n_val_result: tuple[int, float] | None
    bic_slope: float
    p_breach_512: float
    n_breach_hat: float | None
    eigen_gap: float | None
    pathology_flags: list[str] = field(default_factory=list)
    inverse_blueprint: dict[str, Any] = field(default_factory=dict)

    def to_prompt_summary(self) -> str:
        """Render concise deterministic diagnostic text for LLM mutation prompts."""
        ladder_str = ", ".join(
            f"N={n}: exact={fe:.5g} (tilde={ft:.5g}, gap={g:.3g})"
            for n, ft, fe, g in self.ladder_results
        )
        val_str = (
            f"N_val={self.n_val_result[0]} -> exact={self.n_val_result[1]:.5g}"
            if self.n_val_result is not None
            else "none"
        )
        return (
            f"Generator {self.generator_id}\n"
            f"  Ladder: {ladder_str}\n"
            f"  Held-out: {val_str}\n"
            f"  BIC d(margin)/d(ln N): {self.bic_slope:.6g} | "
            f"P_breach(<=512): {self.p_breach_512:.3f} | "
            f"n_breach_hat: {self.n_breach_hat}\n"
            f"  Eigen-gap: {self.eigen_gap} | Pathologies: {self.pathology_flags}\n"
            f"  Inverse blueprint: {self.inverse_blueprint.get('prompt_summary', 'generic')}"
        )


def _basis_feature(model_name: str, ns: np.ndarray) -> np.ndarray:
    nf = ns.astype(np.float64)
    if model_name == "inv_n":
        return 1.0 / nf
    if model_name == "inv_sqrt_n":
        return 1.0 / np.sqrt(nf)
    if model_name == "log_n":
        return np.log(nf)
    msg = f"Unknown scaling model: {model_name!r}"
    raise ValueError(msg)


def _basis_d_dlogn(model_name: str, n_eval: float, c1: float) -> float:
    # Derivative of c0 + c1 * phi(N) with respect to ln(N) = N * d/dN
    if model_name == "inv_n":
        return -c1 / n_eval
    if model_name == "inv_sqrt_n":
        return -0.5 * c1 / math.sqrt(n_eval)
    if model_name == "log_n":
        return c1
    return 0.0


def _fit_ols_2param(x_feat: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    design = np.column_stack([np.ones_like(x_feat), x_feat])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    c0, c1 = float(coef[0]), float(coef[1])
    pred = c0 + c1 * x_feat
    resid = y - pred
    rss = float(np.dot(resid, resid))
    return c0, c1, resid, rss


def fit_bic_scaling_laws(
    ns: list[int] | np.ndarray,
    margins: list[float] | np.ndarray,
    *,
    max_horizon: int = 512,
    n_bootstrap: int = 256,
    seed: int = 42,
) -> ScalingFitSummary:
    """Fit 3 two-parameter scaling laws with BIC averaging and bootstrap breach probability."""
    n_arr = np.asarray(ns, dtype=np.float64)
    y_arr = np.asarray(margins, dtype=np.float64)
    order = np.argsort(n_arr)
    n_arr = n_arr[order]
    y_arr = y_arr[order]
    m_pts = int(n_arr.size)

    if m_pts < 2:
        val = float(y_arr[0]) if m_pts == 1 else math.inf
        return ScalingFitSummary(
            n_points=m_pts,
            dof=0,
            model_weights={"inv_n": 1 / 3, "inv_sqrt_n": 1 / 3, "log_n": 1 / 3},
            model_params={"inv_n": (val, 0.0), "inv_sqrt_n": (val, 0.0), "log_n": (val, 0.0)},
            bic_slope=0.0,
            p_breach_512=1.0 if val < -1e-6 else 0.0,
            n_breach_hat=float(n_arr[0]) if (m_pts == 1 and val < -1e-6) else None,
            pred_at_512=val,
            underdetermined=True,
        )

    underdetermined = m_pts < 5
    dof = max(0, m_pts - 2)
    model_names = ("inv_n", "inv_sqrt_n", "log_n")

    params: dict[str, tuple[float, float]] = {}
    resids: dict[str, np.ndarray] = {}
    bics: dict[str, float] = {}
    feats: dict[str, np.ndarray] = {}

    for name in model_names:
        x = _basis_feature(name, n_arr)
        c0, c1, resid, rss = _fit_ols_2param(x, y_arr)
        params[name] = (c0, c1)
        resids[name] = resid
        feats[name] = x
        # BIC = k * ln(m) + m * ln(RSS / m), floored to prevent -inf on noiseless synthetic curves
        sigma2 = max(rss / float(m_pts), 1e-18)
        bics[name] = 2.0 * math.log(float(m_pts)) + float(m_pts) * math.log(sigma2)

    min_bic = min(bics.values())
    raw_w = {name: math.exp(max(-60.0, -0.5 * (bics[name] - min_bic))) for name in model_names}
    w_sum = sum(raw_w.values())
    weights = {name: raw_w[name] / w_sum for name in model_names}

    # BIC-averaged log-slope evaluated at max(N_train)
    n_max = float(n_arr[-1])
    bic_slope = sum(
        weights[name] * _basis_d_dlogn(name, n_max, params[name][1]) for name in model_names
    )

    # Evaluate BIC-averaged curve on dense grid up to max(2048, max_horizon)
    horizon_hi = max(2048, int(max_horizon))
    n_grid = np.unique(
        np.concatenate(
            [
                np.arange(max(2, int(n_arr[0])), min(horizon_hi, max_horizon) + 1, dtype=np.float64),
                np.geomspace(max(2.0, float(max_horizon)), float(horizon_hi), 64),
            ]
        )
    )
    pred_grid = np.zeros_like(n_grid)
    for name in model_names:
        c0, c1 = params[name]
        pred_grid += weights[name] * (c0 + c1 * _basis_feature(name, n_grid))

    # Predicted crossing size n_breach_hat
    n_breach_hat: float | None = None
    neg_idx = np.flatnonzero(pred_grid < -1e-6)
    if neg_idx.size > 0:
        n_breach_hat = round(float(n_grid[int(neg_idx[0])]), 2)

    pred_512 = sum(
        weights[name] * (params[name][0] + params[name][1] * float(_basis_feature(name, np.array([float(max_horizon)]))[0]))
        for name in model_names
    )

    # Already breached inside observed ladder -> P_breach = 1.0
    if float(np.min(y_arr)) < -1e-6:
        p_breach = 1.0
    else:
        rng = np.random.default_rng(seed)
        eval_grid_512 = np.unique(
            np.geomspace(max(2.0, float(n_arr[-1])), float(max_horizon), 32)
        )
        grid_feats = {name: _basis_feature(name, eval_grid_512) for name in model_names}
        model_probs = np.asarray([weights[name] for name in model_names], dtype=np.float64)
        breach_hits = 0
        for _ in range(max(16, int(n_bootstrap))):
            chosen = model_names[int(rng.choice(len(model_names), p=model_probs))]
            c0, c1 = params[chosen]
            y_hat = c0 + c1 * feats[chosen]
            # Wild/residual bootstrap preserving heteroscedasticity & small-sample variance
            r_sample = rng.choice(resids[chosen], size=m_pts, replace=True)
            signs = rng.choice(np.array([-1.0, 1.0]), size=m_pts)
            y_boot = y_hat + signs * np.abs(r_sample)
            bc0, bc1, _, _ = _fit_ols_2param(feats[chosen], y_boot)
            curve = bc0 + bc1 * grid_feats[chosen]
            if float(np.min(curve)) < -1e-6:
                breach_hits += 1
        p_breach = float(breach_hits) / float(max(16, int(n_bootstrap)))

    return ScalingFitSummary(
        n_points=m_pts,
        dof=dof,
        model_weights={k: round(v, 6) for k, v in weights.items()},
        model_params={k: (round(v[0], 8), round(v[1], 8)) for k, v in params.items()},
        bic_slope=round(float(bic_slope), 8),
        p_breach_512=round(float(p_breach), 6),
        n_breach_hat=n_breach_hat,
        pred_at_512=round(float(pred_512), 8),
        underdetermined=underdetermined,
    )


def _predict_bic_at_n(fit: ScalingFitSummary, n_val: int) -> float:
    val = 0.0
    n_arr = np.array([float(n_val)], dtype=np.float64)
    for name, w in fit.model_weights.items():
        c0, c1 = fit.model_params[name]
        val += w * (c0 + c1 * float(_basis_feature(name, n_arr)[0]))
    return float(val)


# ---------------------------------------------------------------------------
# 3-Tier Deterministic Inverse Pattern Distiller
# ---------------------------------------------------------------------------


def _wl1_equitable_quotient(adj: np.ndarray, max_iters: int = 20) -> dict[str, Any]:
    """Tier 1: 1-WL color refinement and equitable quotient matrix extraction."""
    a = (np.asarray(adj) > 0.5).astype(np.int64)
    n = int(a.shape[0])
    if n == 0:
        return {"num_colors": 0, "color_class_sizes": [], "quotient_matrix": [], "is_regular": True}

    degrees = a.sum(axis=1)
    colors = degrees.copy()
    for _ in range(max_iters):
        sigs: list[tuple[int, tuple[int, ...]]] = []
        for u in range(n):
            nbr_colors = tuple(sorted(int(colors[v]) for v in range(n) if a[u, v]))
            sigs.append((int(colors[u]), nbr_colors))
        unique_sigs = sorted(set(sigs))
        mapping = {s: idx for idx, s in enumerate(unique_sigs)}
        new_colors = np.array([mapping[s] for s in sigs], dtype=np.int64)
        if np.array_equal(new_colors, colors):
            break
        colors = new_colors

    # Canonicalize color order by descending class size then ascending degree
    classes: list[list[int]] = []
    for c_id in sorted({int(x) for x in colors}):
        members = [u for u in range(n) if int(colors[u]) == c_id]
        classes.append(members)
    classes.sort(key=lambda grp: (-len(grp), int(degrees[grp[0]])))

    k = len(classes)
    sizes = [len(grp) for grp in classes]
    q_mat: list[list[float]] = []
    exact_equitable = True
    for i in range(k):
        row_q: list[float] = []
        for j in range(k):
            counts = [int(a[u, classes[j]].sum()) for u in classes[i]]
            if min(counts) != max(counts):
                exact_equitable = False
            row_q.append(round(float(sum(counts)) / float(len(counts)), 4))
        q_mat.append(row_q)

    deg_hist: dict[str, int] = {}
    for d_val in sorted({int(x) for x in degrees}):
        deg_hist[str(d_val)] = int(np.sum(degrees == d_val))

    return {
        "num_colors": k,
        "color_class_sizes": sizes,
        "quotient_matrix": q_mat if k <= 12 else q_mat[:12],
        "is_equitable_exact": exact_equitable,
        "is_regular": (len(deg_hist) == 1),
        "degree_histogram": deg_hist,
    }


def _dft_circulant_analysis(mat: np.ndarray) -> dict[str, Any]:
    """Tier 2: 1D DFT shift-invariance & circulant sparsity detector."""
    a = np.asarray(mat, dtype=np.float64)
    n = int(a.shape[0])
    norm_a = float(np.linalg.norm(a))
    if n < 2 or norm_a <= 1e-12:
        return {
            "circulant_residual": 0.0,
            "shift_invariance_score": 1.0,
            "dominant_jumps": [],
            "top_dft_modes": [],
        }

    # Project onto exact circulant subspace by averaging along cyclic diagonals
    first_row = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    for shift in range(n):
        first_row[shift] = float(np.mean(a[idx, (idx + shift) % n]))
    circ_proj = np.empty_like(a)
    for i in range(n):
        circ_proj[i] = np.roll(first_row, i)
    residual = float(np.linalg.norm(a - circ_proj)) / norm_a
    shift_score = float(np.clip(1.0 - residual, 0.0, 1.0))

    spec = np.abs(np.fft.rfft(first_row))
    top_modes = [
        {"freq": int(f), "mag": round(float(spec[f]), 4)}
        for f in np.argsort(-spec)[: min(5, spec.size)]
    ]
    jumps = [int(s) for s in range(1, (n // 2) + 1) if first_row[s] >= 0.5]
    return {
        "circulant_residual": round(residual, 6),
        "shift_invariance_score": round(shift_score, 6),
        "dominant_jumps": jumps[:12],
        "top_dft_modes": top_modes,
    }


def distill_inverse_blueprint(witness: ExactWitness | None) -> dict[str, Any]:
    """Run 3-tier deterministic inverse pattern distillation on a candidate witness."""
    if witness is None:
        return {
            "pattern_class": "none",
            "recommended_generator_template": "parametric_random_seed",
            "prompt_summary": "no witness available",
        }

    kind = witness.kind
    data = witness.data
    if kind in ("graph_adj", "digraph_adj") and isinstance(data, np.ndarray) and data.ndim == 2:
        wl1 = _wl1_equitable_quotient(data)
        dft = _dft_circulant_analysis(data)
        k = int(wl1["num_colors"])
        shift_score = float(dft["shift_invariance_score"])
        if shift_score >= 0.85 and dft["dominant_jumps"]:
            p_class = "circulant_or_cayley"
            template = f"circulant(n, jumps={dft['dominant_jumps'][:6]})"
        elif k <= max(6, witness.n // 4):
            p_class = "equitable_quotient_blowup"
            template = f"quotient_blowup(parts={wl1['color_class_sizes'][:6]})"
        elif wl1["is_regular"]:
            p_class = "regular_structured"
            template = "regular_switch_or_cayley"
        else:
            p_class = "irregular_multi_orbit"
            template = "comet_or_split_perturbed"
        summary = (
            f"class={p_class}; n={witness.n}; wl1_colors={k} "
            f"(sizes={wl1['color_class_sizes'][:6]}); "
            f"circulant_score={shift_score:.3f}; template={template}"
        )
        return {
            "pattern_class": p_class,
            "wl1_quotient": wl1,
            "dft_circulant": dft,
            "recommended_generator_template": template,
            "prompt_summary": summary,
        }

    if isinstance(data, np.ndarray) and data.ndim == 2:
        svals = np.linalg.svd(data.astype(np.complex128), compute_uv=False)
        eff_rank = int(np.sum(svals > 1e-6 * max(1.0, float(svals[0])))) if svals.size else 0
        dft = _dft_circulant_analysis(np.real(data)) if data.shape[0] == data.shape[1] else {}
        p_class = "low_rank_gram" if eff_rank <= max(2, data.shape[0] // 2) else "full_rank_matrix"
        return {
            "pattern_class": p_class,
            "shape": list(data.shape),
            "effective_rank": eff_rank,
            "top_singular_values": [round(float(x), 5) for x in svals[:6]],
            "dft_circulant": dft,
            "recommended_generator_template": f"{p_class}(rank={eff_rank})",
            "prompt_summary": f"class={p_class}; shape={list(data.shape)}; eff_rank={eff_rank}",
        }

    return {
        "pattern_class": f"structured_{kind}",
        "n": witness.n,
        "recommended_generator_template": f"parametric_{kind}",
        "prompt_summary": f"class=structured_{kind}; n={witness.n}",
    }


def build_telemetry_packet(
    *,
    generator_id: str,
    ladder_results: list[tuple[int, float, float, float]],
    n_val_result: tuple[int, float] | None = None,
    eigen_gap: float | None = None,
    best_witness: ExactWitness | None = None,
    max_horizon: int = 512,
    seed: int = 42,
) -> GeometricTelemetryPacket:
    """Build a complete :class:`GeometricTelemetryPacket` from multi-size ladder evaluations."""
    ns = [int(row[0]) for row in ladder_results]
    f_tildes = [float(row[1]) for row in ladder_results]
    f_exacts = [float(row[2]) for row in ladder_results]
    gaps = [float(row[3]) for row in ladder_results]

    fit = fit_bic_scaling_laws(ns, f_exacts, max_horizon=max_horizon, seed=seed)
    flags: list[str] = []

    if fit.underdetermined:
        flags.append("underdetermined_ladder_lt5")

    if gaps and all(g > 0.05 for g in gaps) and any(ft < -1e-4 for ft in f_tildes) and all(
        fe >= 0.0 for fe in f_exacts
    ):
        flags.append("persistent_integrality_gap")

    if eigen_gap is not None and math.isfinite(eigen_gap) and eigen_gap < 1e-3:
        flags.append("eigenvalue_coalescence")

    if f_exacts and all(abs(fe) <= 1e-9 for fe in f_exacts):
        flags.append("tight_zero_plateau")

    if n_val_result is not None and len(ladder_results) >= 3:
        n_val, f_val = int(n_val_result[0]), float(n_val_result[1])
        pred_val = _predict_bic_at_n(fit, n_val)
        scale = max(1e-3, float(np.std(f_exacts)), abs(pred_val))
        if f_val > pred_val + 0.5 * scale and f_val > min(f_exacts) + 0.25 * scale:
            flags.append("heldout_n_val_overfit")

    blueprint = distill_inverse_blueprint(best_witness)
    blueprint["bic_model_weights"] = fit.model_weights
    blueprint["pred_at_512"] = fit.pred_at_512

    return GeometricTelemetryPacket(
        generator_id=generator_id,
        ladder_results=list(ladder_results),
        n_val_result=n_val_result,
        bic_slope=fit.bic_slope,
        p_breach_512=fit.p_breach_512,
        n_breach_hat=fit.n_breach_hat,
        eigen_gap=eigen_gap,
        pathology_flags=flags,
        inverse_blueprint=blueprint,
    )
