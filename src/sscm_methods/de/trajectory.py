"""Trajectory & Continuous Pseudotime NB-GAM Differential Expression (`sscm_methods.de.trajectory`).

Implements:
- `tradeseq_gam` + `TradeSeqGAMResult`: Van den Berge et al. (2020) `tradeSeq` multi-lineage cubic B-spline
  penalized NB-GAM (`association_test`, `start_vs_end_test`, `diff_end_test`, `pattern_test`), supporting both
  exact cell-level PIRLS and 2D `(pseudotime, log_lib)` grid quadrature!
- `pseudotime_de`: Song & Li (2021) `PseudotimeDE` trajectory-uncertainty-calibrated DE via zero-copy `O(1)`
  80%-cell `sscm.linalg.pca` subsample pseudotime re-inference + 1-pass stacked multi-panel `rmatmul` +
  C11 NB-GAM quadratic forms & Gamma null MLE!
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.special import chdtrc, gammaincc
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust
from .mixed_effects import _encode_covariate_columns, _extract_obs_df, _prepare_sscm_count_input


def _get_c_mod():
    return load_or_build_c_module("_c_glm_gam", "c_glm_gam.c")


def _build_cubic_bspline_spec(t_valid: np.ndarray, n_knots: int) -> tuple[np.ndarray, int, float, float]:
    """Construct clamped cubic B-spline knot vector with `K = n_knots` basis functions on `[0, 1]`."""
    K = max(3, int(n_knots))
    deg = min(3, K - 1)
    n_int = K - (deg + 1)
    t_min = float(np.nanmin(t_valid))
    t_max = float(np.nanmax(t_valid))
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min + 1e-12:
        t_min, t_max = 0.0, 1.0
    u_valid = np.clip((t_valid - t_min) / max(t_max - t_min, 1e-12), 0.0, 1.0)

    if n_int > 0:
        qs = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
        interior = np.quantile(u_valid, qs)
        # Ensure strict knot monotonicity inside (0, 1) even if pseudotime has ties
        eps_grid = np.linspace(1e-4, 1.0 - 1e-4, n_int)
        interior = 0.98 * interior + 0.02 * eps_grid
    else:
        interior = np.empty(0, dtype=np.float64)

    knots = np.concatenate([
        np.zeros(deg + 1, dtype=np.float64),
        interior,
        np.ones(deg + 1, dtype=np.float64),
    ])
    return knots, deg, t_min, t_max


def _eval_bspline_basis(u_norm: np.ndarray, knots: np.ndarray, deg: int) -> np.ndarray:
    """Evaluate all `K` clamped B-spline basis functions on normalized `u_norm in [0, 1]`."""
    u = np.clip(np.asarray(u_norm, dtype=np.float64), 0.0, 1.0)
    B = BSpline.design_matrix(u, knots, deg).toarray()
    return np.ascontiguousarray(B, dtype=np.float64)


def _second_diff_penalty(K: int) -> np.ndarray:
    """Second-difference smoothness penalty matrix `D_2^T D_2` (`K x K`), identically zero on constants!"""
    if K <= 2:
        D1 = np.diff(np.eye(K, dtype=np.float64), n=1, axis=0)
        return D1.T @ D1
    D2 = np.diff(np.eye(K, dtype=np.float64), n=2, axis=0)
    return D2.T @ D2


def _parse_pseudotime_and_weights(
    pm: PreparedMatrix,
    pseudotime: Any,
    cell_weights: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize `(pseudotime, cell_weights)` into `float64[N, L]` arrays (`u in [0, 1]`, row-normalized `W`)."""
    N = pm.n_obs
    obs_df = pm.obs

    if isinstance(pseudotime, str):
        if obs_df is None or pseudotime not in obs_df.columns:
            raise KeyError(f"Pseudotime column {pseudotime!r} not found in obs")
        pt_raw = np.asarray(obs_df[pseudotime], dtype=np.float64)[:, None]
    elif isinstance(pseudotime, Sequence) and not isinstance(pseudotime, (np.ndarray, pd.Series, pd.DataFrame)):
        if len(pseudotime) > 0 and isinstance(pseudotime[0], str):
            if obs_df is None:
                raise ValueError("Lineage column names require `AnnData.obs`")
            pt_raw = np.column_stack([np.asarray(obs_df[c], dtype=np.float64) for c in pseudotime])
        else:
            arr = np.asarray(pseudotime, dtype=np.float64)
            pt_raw = arr[:, None] if arr.ndim == 1 else arr
    elif isinstance(pseudotime, pd.DataFrame):
        pt_raw = pseudotime.to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(pseudotime, dtype=np.float64)
        pt_raw = arr[:, None] if arr.ndim == 1 else arr

    if pt_raw.shape[0] != N:
        raise ValueError(f"pseudotime has {pt_raw.shape[0]} rows, expected n_obs={N}")

    if cell_weights is None:
        L = pt_raw.shape[1]
        finite_mask = np.isfinite(pt_raw)
        W = finite_mask.astype(np.float64)
    else:
        W = cell_weights.to_numpy(dtype=np.float64) if isinstance(cell_weights, pd.DataFrame) else np.asarray(cell_weights, dtype=np.float64)
        if W.ndim == 1:
            W = W[:, None]
        if W.shape[0] != N:
            raise ValueError(f"cell_weights has {W.shape[0]} rows, expected n_obs={N}")
        L = W.shape[1]
        if pt_raw.shape[1] == 1 and L > 1:
            pt_raw = np.repeat(pt_raw, L, axis=1)
        elif pt_raw.shape[1] != L:
            raise ValueError(f"pseudotime lineages ({pt_raw.shape[1]}) != cell_weights columns ({L})")

    W = np.maximum(np.where(np.isfinite(W) & np.isfinite(pt_raw), W, 0.0), 0.0)
    row_sums = W.sum(axis=1, keepdims=True)
    valid_cells = row_sums[:, 0] > 0.0
    W = np.divide(W, row_sums, out=np.zeros_like(W), where=row_sums > 0.0)
    pt_clean = np.where(np.isfinite(pt_raw), pt_raw, 0.0)
    return pt_clean, W, valid_cells


def _build_2d_quadrature_grid(
    B_cell: np.ndarray,
    s_cell: np.ndarray,
    u_norm: np.ndarray,
    W_lin: np.ndarray,
    n_t_bins: int = 64,
    n_s_bins: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compress `N` cells onto a fine `(lineage, pseudotime_bin, log_lib_bin)` quadrature grid."""
    N, p = B_cell.shape
    L = W_lin.shape[1]
    dom_lin = np.argmax(W_lin, axis=1)
    u_dom = u_norm[np.arange(N), dom_lin]

    t_bin = np.clip((u_dom * n_t_bins).astype(np.int32), 0, n_t_bins - 1)
    log_s = np.log(np.maximum(s_cell, 1e-6))
    s_edges = np.quantile(log_s, np.linspace(0.0, 1.0, n_s_bins + 1))
    s_edges[-1] += 1e-9
    s_bin = np.clip(np.searchsorted(s_edges[1:], log_s, side="right"), 0, n_s_bins - 1)

    # Also stratify pure vs shared-progenitor weight cells when L > 1 for <1e-5 quadrature accuracy
    w_max = W_lin[np.arange(N), dom_lin]
    w_tier = 0 if L == 1 else np.clip((w_max * 4.0).astype(np.int32), 0, 3)

    cell_key = ((dom_lin * 4 + w_tier) * n_t_bins + t_bin) * n_s_bins + s_bin
    uniq_keys, inv = np.unique(cell_key, return_inverse=True)
    M_q = len(uniq_keys)

    w_quad = np.bincount(inv, minlength=M_q).astype(np.float64)
    s_quad = np.bincount(inv, weights=s_cell, minlength=M_q) / w_quad
    B_quad = np.empty((M_q, p), dtype=np.float64)
    for j in range(p):
        B_quad[:, j] = np.bincount(inv, weights=B_cell[:, j], minlength=M_q) / w_quad

    return (
        np.ascontiguousarray(B_quad, dtype=np.float64),
        np.ascontiguousarray(s_quad, dtype=np.float64),
        np.ascontiguousarray(w_quad, dtype=np.float64),
    )


def _batched_wald_contrast_test(
    beta: np.ndarray,      # [G, p]
    cov_mat: np.ndarray,   # [G, p, p]
    L_mat: np.ndarray,     # [p, r]
    gene_nnz: np.ndarray,  # [G]
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `stat_g = (L^T beta_g)^T (L^T Sigma_g L)^+ (L^T beta_g)` across all `G` genes."""
    G = beta.shape[0]
    diff = beta @ L_mat  # [G, r]
    # C_sub[g] = L^T @ cov_mat[g] @ L -> [G, r, r]
    C_sub = np.einsum("pr,gpq,qs->grs", L_mat, cov_mat, L_mat, optimize=True)
    C_sub = 0.5 * (C_sub + np.swapaxes(C_sub, 1, 2))

    stat = np.zeros(G, dtype=np.float64)
    pval = np.ones(G, dtype=np.float64)
    active = gene_nnz >= 2
    if not np.any(active):
        return stat, pval

    evals, evecs = np.linalg.eigh(C_sub[active])  # [Ga, r], [Ga, r, r]
    max_ev = np.maximum(evals[:, -1:], 0.0)
    keep = evals > np.maximum(1e-8 * max_ev, 1e-12)
    proj = np.einsum("gr,grk->gk", diff[active], evecs)
    inv_ev = np.where(keep, 1.0 / np.where(keep, evals, 1.0), 0.0)
    stat_a = np.sum(proj * proj * inv_ev, axis=1)
    df_a = np.sum(keep, axis=1).astype(np.float64)

    ok_df = df_a >= 1.0
    stat_act = np.where(ok_df, np.maximum(stat_a, 0.0), 0.0)
    pval_act = np.ones(len(stat_act), dtype=np.float64)
    pval_act[ok_df] = np.clip(chdtrc(df_a[ok_df], stat_act[ok_df]), 0.0, 1.0)

    stat[active] = stat_act
    pval[active] = pval_act
    return stat, pval


@dataclass
class TradeSeqGAMResult:
    """Fitted multi-lineage Negative Binomial GAM (`tradeSeq`) supporting downstream Wald trajectory tests."""

    var_names: np.ndarray
    beta: np.ndarray              # float64[G, p]
    cov_freq: np.ndarray          # float64[G, p, p] exact frequentist sandwich H^{-1} F H^{-1}
    cov_bayes: np.ndarray         # float64[G, p, p] posterior covariance H^{-1}
    alpha: np.ndarray             # float64[G] NB overdispersion 1 / phi
    gene_nnz: np.ndarray          # int64[G]
    n_lineages: int
    n_knots: int
    knots_per_lineage: list[tuple[np.ndarray, int]]
    fit_runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def _eval_lineage_basis(self, l_idx: int, u_pts: np.ndarray) -> np.ndarray:
        knots, deg = self.knots_per_lineage[l_idx]
        return _eval_bspline_basis(u_pts, knots, deg)

    def predict_smooth(self, u_grid: np.ndarray | None = None, lineage: int = 0) -> np.ndarray:
        """Evaluate fitted smooth log-expression curve `float64[G, len(u_grid)]` on `u_grid in [0, 1]`."""
        if u_grid is None:
            u_grid = np.linspace(0.0, 1.0, 50)
        K = self.n_knots
        phi = self._eval_lineage_basis(lineage, np.asarray(u_grid, dtype=np.float64))
        b_lin = self.beta[:, lineage * K : (lineage + 1) * K]
        return b_lin @ phi.T

    def association_test(self) -> DEResult:
        """Test overall expression variation along pseudotime across all lineages (`tradeSeq::associationTest`)."""
        t0 = time.perf_counter()
        G, p = self.beta.shape
        L, K = self.n_lineages, self.n_knots
        cols: list[np.ndarray] = []
        for l_idx in range(L):
            off = l_idx * K
            for k in range(K - 1):
                c = np.zeros(p, dtype=np.float64)
                c[off + k] = -1.0
                c[off + k + 1] = 1.0
                cols.append(c)
        L_mat = np.column_stack(cols)
        stat, pval = _batched_wald_contrast_test(self.beta, self.cov_freq, L_mat, self.gene_nnz)

        u_grid = np.linspace(0.0, 1.0, 32)
        ranges = np.zeros(G, dtype=np.float64)
        signs = np.ones(G, dtype=np.float64)
        for l_idx in range(L):
            curve = self.predict_smooth(u_grid, lineage=l_idx)
            rng_l = curve.max(axis=1) - curve.min(axis=1)
            better = rng_l > ranges
            ranges = np.where(better, rng_l, ranges)
            s_l = np.where(curve[:, -1] >= curve[:, 0], 1.0, -1.0)
            signs = np.where(better, s_l, signs)
        log2fc = np.where(self.gene_nnz >= 2, signs * ranges / np.log(2.0), 0.0)

        padj = np.ones(G, dtype=np.float64)
        act = self.gene_nnz >= 2
        if np.any(act):
            padj[act] = bh_adjust(pval[act])

        table = pd.DataFrame({
            "gene": self.var_names,
            "log2fc": log2fc,
            "stat": stat,
            "pval": pval,
            "padj": padj,
        })
        return DEResult("tradeseq_association", table, self.fit_runtime_s + (time.perf_counter() - t0))

    def start_vs_end_test(self, t_start: float = 0.05, t_end: float = 0.95) -> DEResult:
        """Test progenitor (`t_start`) vs differentiated (`t_end`) expression (`tradeSeq::startVsEndTest`)."""
        t0 = time.perf_counter()
        G, p = self.beta.shape
        L, K = self.n_lineages, self.n_knots
        u_pair = np.array([float(t_start), float(t_end)], dtype=np.float64)
        cols: list[np.ndarray] = []
        fc_accum = np.zeros(G, dtype=np.float64)

        for l_idx in range(L):
            phi_pair = self._eval_lineage_basis(l_idx, u_pair)  # [2, K]
            delta_phi = phi_pair[1] - phi_pair[0]
            c = np.zeros(p, dtype=np.float64)
            c[l_idx * K : (l_idx + 1) * K] = delta_phi
            cols.append(c)
            fc_accum += self.beta @ c

        L_mat = np.column_stack(cols)
        stat, pval = _batched_wald_contrast_test(self.beta, self.cov_freq, L_mat, self.gene_nnz)
        log2fc = np.where(self.gene_nnz >= 2, (fc_accum / float(L)) / np.log(2.0), 0.0)

        padj = np.ones(G, dtype=np.float64)
        act = self.gene_nnz >= 2
        if np.any(act):
            padj[act] = bh_adjust(pval[act])

        table = pd.DataFrame({
            "gene": self.var_names,
            "log2fc": log2fc,
            "stat": stat,
            "pval": pval,
            "padj": padj,
        })
        return DEResult("tradeseq_start_vs_end", table, self.fit_runtime_s + (time.perf_counter() - t0))

    def diff_end_test(self, t_end: float = 1.0) -> DEResult:
        """Test divergent terminal fate expression across `L >= 2` lineages (`tradeSeq::diffEndTest`)."""
        if self.n_lineages < 2:
            raise ValueError(f"diff_end_test requires n_lineages >= 2, got {self.n_lineages}")
        t0 = time.perf_counter()
        G, p = self.beta.shape
        L, K = self.n_lineages, self.n_knots
        u_end = np.array([float(t_end)], dtype=np.float64)
        phi_0 = self._eval_lineage_basis(0, u_end)[0]

        cols: list[np.ndarray] = []
        for l_idx in range(1, L):
            phi_l = self._eval_lineage_basis(l_idx, u_end)[0]
            c = np.zeros(p, dtype=np.float64)
            c[0:K] = -phi_0
            c[l_idx * K : (l_idx + 1) * K] = phi_l
            cols.append(c)

        L_mat = np.column_stack(cols)
        stat, pval = _batched_wald_contrast_test(self.beta, self.cov_freq, L_mat, self.gene_nnz)
        log2fc = np.where(self.gene_nnz >= 2, (self.beta @ cols[0]) / np.log(2.0), 0.0)

        padj = np.ones(G, dtype=np.float64)
        act = self.gene_nnz >= 2
        if np.any(act):
            padj[act] = bh_adjust(pval[act])

        table = pd.DataFrame({
            "gene": self.var_names,
            "log2fc": log2fc,
            "stat": stat,
            "pval": pval,
            "padj": padj,
        })
        return DEResult("tradeseq_diff_end", table, self.fit_runtime_s + (time.perf_counter() - t0))

    def pattern_test(self, n_points: int = 50) -> DEResult:
        """Test divergent dynamic trajectory shape across `L >= 2` lineages (`tradeSeq::patternTest`)."""
        if self.n_lineages < 2:
            raise ValueError(f"pattern_test requires n_lineages >= 2, got {self.n_lineages}")
        t0 = time.perf_counter()
        G, p = self.beta.shape
        L, K = self.n_lineages, self.n_knots
        m_pts = max(8, int(n_points))
        u_grid = np.linspace(0.02, 0.98, m_pts)
        phi_0 = self._eval_lineage_basis(0, u_grid)  # [m_pts, K]

        raw_cols: list[np.ndarray] = []
        max_abs_diff = np.zeros(G, dtype=np.float64)
        sign_diff = np.ones(G, dtype=np.float64)

        for l_idx in range(1, L):
            phi_l = self._eval_lineage_basis(l_idx, u_grid)
            C_l = np.zeros((p, m_pts), dtype=np.float64)
            C_l[0:K, :] = -phi_0.T
            C_l[l_idx * K : (l_idx + 1) * K, :] = phi_l.T
            # Compress m_pts grid contrasts onto orthonormal span (rank <= K) just like tradeSeq::patternTest
            u_svd, s_svd, _ = np.linalg.svd(C_l, full_matrices=False)
            keep = s_svd > 1e-8 * max(float(s_svd[0]), 1.0)
            raw_cols.append(u_svd[:, keep])

            curve_diff = self.beta @ C_l  # [G, m_pts]
            idx_max = np.argmax(np.abs(curve_diff), axis=1)
            peak = curve_diff[np.arange(G), idx_max]
            bigger = np.abs(peak) > max_abs_diff
            max_abs_diff = np.where(bigger, np.abs(peak), max_abs_diff)
            sign_diff = np.where(bigger, np.where(peak >= 0.0, 1.0, -1.0), sign_diff)

        L_mat = np.hstack(raw_cols)
        stat, pval = _batched_wald_contrast_test(self.beta, self.cov_freq, L_mat, self.gene_nnz)
        log2fc = np.where(self.gene_nnz >= 2, sign_diff * max_abs_diff / np.log(2.0), 0.0)

        padj = np.ones(G, dtype=np.float64)
        act = self.gene_nnz >= 2
        if np.any(act):
            padj[act] = bh_adjust(pval[act])

        table = pd.DataFrame({
            "gene": self.var_names,
            "log2fc": log2fc,
            "stat": stat,
            "pval": pval,
            "padj": padj,
        })
        return DEResult("tradeseq_pattern", table, self.fit_runtime_s + (time.perf_counter() - t0))


def tradeseq_gam(
    data: Any,
    pseudotime: Any,
    *,
    cell_weights: Any = None,
    covariates: Sequence[str] | None = None,
    n_knots: int = 6,
    penalty_lambda: float = 1.0,
    use_grid_quadrature: bool = False,
    layer: str | None = None,
    n_threads: int = 8,
) -> TradeSeqGAMResult:
    """Fit Van den Berge et al. (2020) `tradeSeq` penalized Negative Binomial GAM across all genes on SSCM."""
    t0 = time.perf_counter()
    nt = max(1, int(n_threads))
    K = max(3, int(n_knots))
    c_mod = _get_c_mod()

    with sscm.num_threads(nt):
        pm = _prepare_sscm_count_input(data, layer=layer)
        G = pm.n_vars
        pt_mat, W_lin, valid_cells = _parse_pseudotime_and_weights(pm, pseudotime, cell_weights)
        L = W_lin.shape[1]

        mean_lib = float(np.mean(pm.lib_sizes))
        s_cell = np.where(pm.lib_sizes > 0.0, pm.lib_sizes / max(mean_lib, 1e-12), 1.0)
        s_cell = np.ascontiguousarray(np.clip(s_cell, 1e-4, 1e4), dtype=np.float64)

        X_fit = pm.X_raw
        obs_df = _extract_obs_df(pm, None)
        if not np.all(valid_cells):
            n_act = int(valid_cells.sum())
            if n_act < K + 1:
                raise ValueError(
                    f"tradeseq_gam requires at least {K + 1} cells with valid pseudotime and positive lineage weight, got {n_act}"
                )
            sel_rows = np.flatnonzero(valid_cells).astype(np.int64)
            X_fit = X_fit[sel_rows]
            s_cell = np.ascontiguousarray(s_cell[sel_rows], dtype=np.float64)
            pt_mat = pt_mat[sel_rows]
            W_lin = W_lin[sel_rows]
            if obs_df is not None:
                obs_df = obs_df.iloc[sel_rows]
        N = int(X_fit.shape[0])
        if N < K + 1:
            raise ValueError(f"tradeseq_gam requires at least {K + 1} cells, got {N}")

        u_norm = np.zeros_like(pt_mat)
        knots_per_lineage: list[tuple[np.ndarray, int]] = []
        lineage_blocks: list[np.ndarray] = []

        for l_idx in range(L):
            active_l = W_lin[:, l_idx] > 1e-6
            t_ref = pt_mat[active_l, l_idx] if np.any(active_l) else pt_mat[:, l_idx]
            knots, deg, t_min, t_max = _build_cubic_bspline_spec(t_ref, K)
            knots_per_lineage.append((knots, deg))
            u_l = np.clip((pt_mat[:, l_idx] - t_min) / max(t_max - t_min, 1e-12), 0.0, 1.0)
            u_norm[:, l_idx] = u_l
            phi_l = _eval_bspline_basis(u_l, knots, deg)
            lineage_blocks.append(phi_l * W_lin[:, l_idx : l_idx + 1])

        cov_cols: list[np.ndarray] = []
        if covariates:
            if obs_df is None:
                raise ValueError("Covariate names require `AnnData.obs`")
            cov_cols = _encode_covariate_columns(obs_df, covariates, center_numeric=True)

        B_cell = np.ascontiguousarray(
            np.hstack(lineage_blocks + ([np.column_stack(cov_cols)] if cov_cols else [])),
            dtype=np.float64,
        )
        p = B_cell.shape[1]
        if p > 64:
            raise ValueError(f"Spline + covariate basis has {p} columns (maximum supported is 64)")

        # Construct smoothness penalty matrix S_pen (identically 0 on flat constant genes!)
        S_pen = np.zeros((p, p), dtype=np.float64)
        D2_pen = _second_diff_penalty(K)
        lam = max(0.0, float(penalty_lambda))
        for l_idx in range(L):
            off = l_idx * K
            S_pen[off : off + K, off : off + K] = lam * D2_pen

        # Gentle shared-progenitor root tie when multiple lineages overlap at t = 0 (still 0 on flat genes!)
        if L >= 2:
            root_tie = max(1e-2 * lam, 1e-3)
            for l_idx in range(1, L):
                S_pen[0, 0] += root_tie
                S_pen[l_idx * K, l_idx * K] += root_tie
                S_pen[0, l_idx * K] -= root_tie
                S_pen[l_idx * K, 0] -= root_tie
        S_pen += 1e-6 * np.eye(p, dtype=np.float64)
        S_pen = np.ascontiguousarray(S_pen, dtype=np.float64)

        # 1-Pass Poisson-GAM warm-start via `X_fit.T @ B_cell` + weighted Fisher solve
        S_raw = np.asarray(X_fit.T @ B_cell, dtype=np.float64)  # [G, p]
        gene_nnz = np.asarray(X_fit.getnnz(axis=0), dtype=np.int64)
        gene_totals = np.asarray(X_fit.sum(axis=0), dtype=np.float64)
        sum_s = float(np.sum(s_cell))

        # Initialize each gene around its flat log-rate + 1-step penalized Poisson score update
        r0_vec = (gene_totals + 0.25) / max(sum_s, 1e-12)
        beta_init = np.zeros((G, p), dtype=np.float64)
        beta_init[:, : L * K] = np.clip(np.log(r0_vec), -18.0, 12.0)[:, None]
        F_unit = (B_cell.T * s_cell[None, :]) @ B_cell  # [p, p]
        s_b_sum = B_cell.T @ s_cell                     # [p]
        # 1-step Fisher update: delta_g = (r0_g * F_unit + S_pen)^{-1} (S_raw_g - r0_g * s_b_sum)
        rhs_ws = S_raw - r0_vec[:, None] * s_b_sum[None, :]
        active_ws = gene_nnz >= 2
        if np.any(active_ws):
            H_ws = r0_vec[active_ws, None, None] * F_unit[None, :, :] + S_pen[None, :, :]
            step_ws = np.linalg.solve(H_ws, rhs_ws[active_ws, :, None])[..., 0]
            beta_init[active_ws] += np.clip(step_ws, -2.5, 2.5)
        beta_init = np.ascontiguousarray(beta_init, dtype=np.float64)

        if use_grid_quadrature:
            B_dense, s_dense, w_quad = _build_2d_quadrature_grid(B_cell, s_cell, u_norm, W_lin)
            is_quad = 1
        else:
            B_dense = B_cell
            s_dense = s_cell
            w_quad = np.ones(N, dtype=np.float64)
            is_quad = 0

        beta_out = np.zeros((G, p), dtype=np.float64)
        cov_freq = np.zeros((G, p, p), dtype=np.float64)
        cov_bayes = np.zeros((G, p, p), dtype=np.float64)
        alpha_out = np.zeros(G, dtype=np.float64)

        for c0, c1 in pm.tile_col_slabs(max_slab_cols=512):
            sub_csc = X_fit[:, c0:c1].tocsc()
            ip = np.ascontiguousarray(sub_csc.indptr, dtype=np.int64)
            idx = np.ascontiguousarray(sub_csc.indices, dtype=np.int32)
            dat = np.ascontiguousarray(sub_csc.data, dtype=np.int32)
            b_in = np.ascontiguousarray(beta_init[c0:c1], dtype=np.float64)
            Gs = c1 - c0
            b_s = np.empty((Gs, p), dtype=np.float64)
            cf_s = np.empty((Gs, p, p), dtype=np.float64)
            cb_s = np.empty((Gs, p, p), dtype=np.float64)
            al_s = np.empty(Gs, dtype=np.float64)

            c_mod.tradeseq_nb_gam_slab(
                B_cell, s_cell, B_dense, s_dense, w_quad, S_pen,
                ip, idx, dat, b_in,
                b_s, cf_s, cb_s, al_s,
                is_quad, nt,
            )
            beta_out[c0:c1] = b_s
            cov_freq[c0:c1] = cf_s
            cov_bayes[c0:c1] = cb_s
            alpha_out[c0:c1] = al_s

    fit_runtime_s = time.perf_counter() - t0
    return TradeSeqGAMResult(
        var_names=pm.var_names,
        beta=beta_out,
        cov_freq=cov_freq,
        cov_bayes=cov_bayes,
        alpha=alpha_out,
        gene_nnz=gene_nnz,
        n_lineages=L,
        n_knots=K,
        knots_per_lineage=knots_per_lineage,
        fit_runtime_s=fit_runtime_s,
        extra={
            "B_cell": B_cell,
            "S_pen": S_pen,
            "use_grid_quadrature": bool(use_grid_quadrature),
            "n_quad_nodes": int(B_dense.shape[0]),
        },
    )


def _centered_spline_panel(
    t_vals: np.ndarray,
    s_weights: np.ndarray,
    n_knots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `s`-orthogonalized `(K - 1)` cubic B-spline panel `B_check` (`sum_i s_i B_check[i] == 0`) & `S_pen`."""
    K = max(3, int(n_knots))
    knots, deg, t_min, t_max = _build_cubic_bspline_spec(t_vals, K)
    u = np.clip((t_vals - t_min) / max(t_max - t_min, 1e-12), 0.0, 1.0)
    Phi = _eval_bspline_basis(u, knots, deg)  # [m, K], rows sum to 1

    # Drop first basis col (identifiability with intercept) and s-center remaining k = K - 1 columns
    Phi_sub = Phi[:, 1:]  # [m, K - 1]
    s_sum = max(float(np.sum(s_weights)), 1e-12)
    s_bar = (s_weights @ Phi_sub) / s_sum
    B_check = Phi_sub - s_bar[None, :]

    D2_full = _second_diff_penalty(K)
    S_sub = np.ascontiguousarray(D2_full[1:, 1:], dtype=np.float64)
    return B_check, S_sub


def pseudotime_de(
    data: Any,
    pseudotime_or_fn: Callable[[np.ndarray], np.ndarray] | str | Sequence[float] | np.ndarray,
    *,
    subsamples: Any = None,
    n_subsamples: int = 100,
    subsample_frac: float = 0.8,
    n_knots: int = 6,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Song & Li (2021) `PseudotimeDE` calibrating trajectory-inference uncertainty via SSCM subsamples + Gamma null."""
    t0 = time.perf_counter()
    nt = max(1, int(n_threads))
    K = max(3, int(n_knots))
    k_sp = K - 1
    if k_sp > 64:
        raise ValueError(f"n_knots={n_knots} exceeds maximum supported basis dimension 65")
    rng = np.random.default_rng(seed)
    c_mod = _get_c_mod()

    with sscm.num_threads(nt):
        pm = _prepare_sscm_count_input(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars
        mean_lib = float(np.mean(pm.lib_sizes))
        s_cell_full = np.where(pm.lib_sizes > 0.0, pm.lib_sizes / max(mean_lib, 1e-12), 1.0)
        s_cell_full = np.ascontiguousarray(np.clip(s_cell_full, 1e-4, 1e4), dtype=np.float64)

        X_fit = pm.X_raw
        s_cell = s_cell_full
        n_sub_default = max(K + 2, min(N, int(round(float(subsample_frac) * N))))
        k_pca = min(10, N - 1, G)

        # 1. Resolve observed pseudotime & subsample `(rows_b, t_sub_b)` pairs
        sub_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        if callable(pseudotime_or_fn):
            pcs_full = sscm.linalg.pca(
                pm.X_norm, n_components=k_pca, svd_solver="randomized", n_iter=2, n_oversamples=8, random_state=int(seed)
            ).X_pca
            t_obs = np.asarray(pseudotime_or_fn(pcs_full), dtype=np.float64).reshape(-1)
            if len(t_obs) != N:
                raise ValueError(f"pseudotime_fn returned length {len(t_obs)}, expected n_obs={N}")

            if subsamples is None:
                B = max(1, int(n_subsamples))
                for _ in range(B):
                    rows_b = np.sort(rng.choice(N, size=n_sub_default, replace=False)).astype(np.int64)
                    # Zero-copy O(1) SSCMMatrix row-subset view + compressed PCA!
                    pcs_b = sscm.linalg.pca(
                        pm.X_norm[rows_b],
                        n_components=min(k_pca, len(rows_b) - 1),
                        svd_solver="randomized",
                        n_iter=1,
                        n_oversamples=6,
                        random_state=int(rng.integers(0, 1 << 30)),
                    ).X_pca
                    t_b = np.asarray(pseudotime_or_fn(pcs_b), dtype=np.float64).reshape(-1)
                    # Anchor orientation sign to observed pseudotime to avoid arbitrary PC sign flips
                    if len(t_b) == len(rows_b) and np.corrcoef(t_b, t_obs[rows_b])[0, 1] < 0.0:
                        t_b = -t_b
                    sub_pairs.append((rows_b, t_b))
            else:
                for item in subsamples:
                    if isinstance(item, tuple) and len(item) == 2:
                        sub_pairs.append((np.asarray(item[0], dtype=np.int64), np.asarray(item[1], dtype=np.float64)))
                    else:
                        rows_b = np.asarray(item, dtype=np.int64)
                        pcs_b = sscm.linalg.pca(
                            pm.X_norm[rows_b],
                            n_components=min(k_pca, len(rows_b) - 1),
                            svd_solver="randomized",
                            n_iter=1,
                            n_oversamples=6,
                            random_state=int(rng.integers(0, 1 << 30)),
                        ).X_pca
                        sub_pairs.append((rows_b, np.asarray(pseudotime_or_fn(pcs_b), dtype=np.float64).reshape(-1)))
                B = len(sub_pairs)
        else:
            if isinstance(pseudotime_or_fn, str):
                if pm.obs is None or pseudotime_or_fn not in pm.obs.columns:
                    raise KeyError(f"Pseudotime column {pseudotime_or_fn!r} not found in obs")
                t_obs = np.asarray(pm.obs[pseudotime_or_fn], dtype=np.float64).reshape(-1)
            else:
                t_obs = np.asarray(pseudotime_or_fn, dtype=np.float64).reshape(-1)
            if len(t_obs) != N:
                raise ValueError(f"pseudotime length {len(t_obs)} != n_obs {N}")

            finite_obs = np.isfinite(t_obs)
            if not np.all(finite_obs):
                valid_idx = np.flatnonzero(finite_obs).astype(np.int64)
                if len(valid_idx) < K + 2:
                    raise ValueError(
                        f"pseudotime_de requires at least {K + 2} cells with finite pseudotime, got {len(valid_idx)}"
                    )
                inv_map = np.full(N, -1, dtype=np.int64)
                inv_map[valid_idx] = np.arange(len(valid_idx), dtype=np.int64)
                X_fit = X_fit[valid_idx]
                s_cell = np.ascontiguousarray(s_cell_full[valid_idx], dtype=np.float64)
                t_obs = t_obs[valid_idx]
                N = len(valid_idx)
                n_sub_default = max(K + 2, min(N, int(round(float(subsample_frac) * N))))
                if subsamples is not None:
                    if isinstance(subsamples, np.ndarray) and subsamples.ndim == 2 and subsamples.shape[1] == pm.n_obs:
                        subsamples = subsamples[:, valid_idx]
                    else:
                        remapped = []
                        for item in subsamples:
                            if isinstance(item, tuple) and len(item) == 2:
                                rb = np.asarray(item[0], dtype=np.int64)
                                tb = np.asarray(item[1], dtype=np.float64)
                                keep_m = (inv_map[rb] >= 0) & np.isfinite(tb)
                                remapped.append((inv_map[rb[keep_m]], tb[keep_m]))
                            else:
                                rb = np.asarray(item, dtype=np.int64)
                                keep_m = inv_map[rb] >= 0
                                remapped.append(inv_map[rb[keep_m]])
                        subsamples = remapped

            if subsamples is None:
                B = max(1, int(n_subsamples))
                for _ in range(B):
                    rows_b = np.sort(rng.choice(N, size=n_sub_default, replace=False)).astype(np.int64)
                    sub_pairs.append((rows_b, t_obs[rows_b]))
            elif isinstance(subsamples, np.ndarray) and subsamples.ndim == 2 and subsamples.shape[1] == N:
                B = subsamples.shape[0]
                for b_idx in range(B):
                    row_vals = subsamples[b_idx]
                    ok = np.isfinite(row_vals)
                    rows_b = np.flatnonzero(ok).astype(np.int64)
                    sub_pairs.append((rows_b, row_vals[rows_b].astype(np.float64)))
            else:
                for item in subsamples:
                    if isinstance(item, tuple) and len(item) == 2:
                        sub_pairs.append((np.asarray(item[0], dtype=np.int64), np.asarray(item[1], dtype=np.float64)))
                    else:
                        rows_b = np.asarray(item, dtype=np.int64)
                        sub_pairs.append((rows_b, t_obs[rows_b]))
                B = len(sub_pairs)

        s2_cell = s_cell * s_cell

        # 2. Estimate exact null NB rate & overdispersion per gene in C11 (<64 count-histogram LUT)
        gene_nnz = np.asarray(X_fit.getnnz(axis=0), dtype=np.int64)
        gene_totals = np.asarray(X_fit.sum(axis=0), dtype=np.float64)
        r_null = np.ascontiguousarray(gene_totals / max(float(np.sum(s_cell)), 1e-12), dtype=np.float64)
        alpha_null = np.zeros(G, dtype=np.float64)

        for c0, c1 in pm.tile_col_slabs(max_slab_cols=512):
            sub_csc = X_fit[:, c0:c1].tocsc()
            ip = np.ascontiguousarray(sub_csc.indptr, dtype=np.int64)
            idx = np.ascontiguousarray(sub_csc.indices, dtype=np.int32)
            dat = np.ascontiguousarray(sub_csc.data, dtype=np.int32)
            rn_s = np.ascontiguousarray(r_null[c0:c1], dtype=np.float64)
            al_s = np.empty(c1 - c0, dtype=np.float64)
            c_mod.null_nb_dispersion_slab(s_cell, rn_s, ip, idx, dat, al_s, nt)
            alpha_null[c0:c1] = al_s

        # 3. Build stacked `(B + 1)` spline design [observed + B permuted subsamples] for 1-pass SSCM rmatmul!
        B_stacked = np.zeros((N, (B + 1) * k_sp), dtype=np.float64)
        M1_all = np.empty((B + 1, k_sp, k_sp), dtype=np.float64)
        M2_all = np.empty((B + 1, k_sp, k_sp), dtype=np.float64)
        lam_vec = np.empty(B + 1, dtype=np.float64)

        B_obs, S_pen = _centered_spline_panel(t_obs, s_cell, K)
        B_stacked[:, 0:k_sp] = B_obs
        M1_all[0] = (B_obs.T * s_cell[None, :]) @ B_obs
        M2_all[0] = (B_obs.T * s2_cell[None, :]) @ B_obs
        lam_base = 0.05
        lam_vec[0] = lam_base

        for b_idx, (rows_b, t_b) in enumerate(sub_pairs, start=1):
            t_perm = rng.permutation(t_b)
            sb = s_cell[rows_b]
            s2b = s2_cell[rows_b]
            B_b, _ = _centered_spline_panel(t_perm, sb, K)
            c_lo = b_idx * k_sp
            c_hi = c_lo + k_sp
            B_stacked[rows_b, c_lo:c_hi] = B_b
            M1_all[b_idx] = (B_b.T * sb[None, :]) @ B_b
            M2_all[b_idx] = (B_b.T * s2b[None, :]) @ B_b
            lam_vec[b_idx] = lam_base * (float(len(rows_b)) / float(N))

        # 4. Single multi-panel SSCM `rmatmul` pass across observed + all B null subsamples simultaneously!
        U_all = np.ascontiguousarray(np.asarray(X_fit.T @ B_stacked, dtype=np.float64))

        # 5. C11 batched quadratic forms + per-gene Gamma MLE null fitting
        stat_obs = np.zeros(G, dtype=np.float64)
        gamma_shape = np.ones(G, dtype=np.float64)
        gamma_scale = np.ones(G, dtype=np.float64)
        emp_pval = np.ones(G, dtype=np.float64)

        c_mod.pseudotime_de_quadform_gamma(
            U_all, M1_all, M2_all, S_pen, lam_vec, r_null, alpha_null,
            stat_obs, gamma_shape, gamma_scale, emp_pval,
            B, k_sp, nt,
        )

        # Evaluate parametric Gamma survival function P(Gamma(a, scale) >= T_obs) = gammaincc(a, T_obs / scale)
        active = (gene_nnz >= 2) & (r_null > 1e-12)
        pval = np.ones(G, dtype=np.float64)
        pval[active] = np.clip(
            gammaincc(gamma_shape[active], stat_obs[active] / np.maximum(gamma_scale[active], 1e-15)),
            0.0,
            1.0,
        )
        padj = np.ones(G, dtype=np.float64)
        if np.any(active):
            padj[active] = bh_adjust(pval[active])

        # Compute directional end-vs-start log2FC summary along observed pseudotime in 1 vector dot
        # (using exposure-proportional pseudocount rate so unequal library sizes induce zero log2FC bias!)
        q_lo = np.quantile(t_obs, 0.20)
        q_hi = np.quantile(t_obs, 0.80)
        hi_mask = (t_obs >= q_hi).astype(np.float64)
        lo_mask = (t_obs <= q_lo).astype(np.float64)
        w_contrast = np.column_stack([lo_mask, hi_mask])
        sums_lh = np.asarray(X_fit.T @ w_contrast, dtype=np.float64)  # [G, 2]
        s_lo = max(float(s_cell @ lo_mask), 1e-12)
        s_hi = max(float(s_cell @ hi_mask), 1e-12)
        eps_rate = 0.5 / max(0.5 * (s_lo + s_hi), 1e-12)
        rate_lo = (sums_lh[:, 0] / s_lo) + eps_rate
        rate_hi = (sums_lh[:, 1] / s_hi) + eps_rate
        log2fc = np.where(active, np.log2(rate_hi / rate_lo), 0.0)

        table = pd.DataFrame({
            "gene": pm.var_names,
            "log2fc": log2fc,
            "stat": stat_obs,
            "pval": pval,
            "padj": padj,
            "emp_pval": emp_pval,
            "gamma_shape": gamma_shape,
            "gamma_scale": gamma_scale,
        })

    runtime_s = time.perf_counter() - t0
    return DEResult(
        method="pseudotime_de",
        table=table,
        runtime_s=runtime_s,
        extra={
            "n_subsamples": B,
            "t_obs": t_obs,
            "alpha_null": alpha_null,
        },
    )


__all__ = ["TradeSeqGAMResult", "tradeseq_gam", "pseudotime_de"]
