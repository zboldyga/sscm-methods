"""Assay-Constrained Spatial Transcriptomics Probe Panel Selection (`Spapros`).

Implements Kümmerle et al. (2024 *Nature Methods*) `Spapros`:
1. **Optical-Crowding & Detection Penalty Filter**: Evaluates exact detection rates (`gene_nnz`) and
   upper 99th-percentile raw counts (`q99`) directly on `SSCMMatrix` raw counts (`X_raw`), applying
   hard bounds (`min_expr_pct`, `max_q99_count`) plus smooth saturation penalty kernels.
2. **Constraint-Weighted PCA + Zero-Densification Correlation De-Redundancy**: Computes variation-covering
   loadings via `sscm.linalg.pca` and exact gene-gene Pearson correlation $R$ via `sscm.linalg.gram_matrix`
   (`0 B` `[N, M]` densification), greedily selecting orthogonal probes (`|R_{ij}| <= max_corr`).
3. **Wilcoxon DE + C11 Sparse-Histogram Tree Refinement**: When `clusters` are supplied, runs 1-pass
   `X_norm.wilcoxon` and C11 256-bin histogram OOB $F_1$ tree ensembles per cell type, swapping redundant
   PCA probes for cluster-discriminating markers on under-classified cell types while preserving all
   optical-crowding and correlation bounds.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import PanelResult
from .._wilcoxon import wilcoxon
from .combinatorial import _encode_clusters, _prepare_canonical_pm

_C = load_or_build_c_module("_c_combinatorial", "c_combinatorial.c")


def _pearson_corr_from_sscm_gram(x_sub: sscm.SSCMMatrix) -> np.ndarray:
    """Compute exact `M x M` gene-gene Pearson correlation matrix via `sscm.linalg.gram_matrix` (`0 B` `[N, M]`)."""
    n_obs, m_cols = x_sub.shape
    if m_cols == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n_obs <= 1:
        return np.eye(m_cols, dtype=np.float64)
    gram, col_sum = sscm.linalg.gram_matrix(x_sub, gram_dtype="float64")
    col_mean = col_sum / float(n_obs)
    cov = (gram / float(n_obs)) - np.outer(col_mean, col_mean)
    cov = 0.5 * (cov + cov.T)
    std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    denom = np.outer(std, std)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-15)
    np.clip(corr, -1.0, 1.0, out=corr)
    np.fill_diagonal(corr, 1.0)
    return corr


def _eval_panel_oob_f1(
    x_norm: sscm.SSCMMatrix,
    panel_cols: np.ndarray,
    codes: np.ndarray,
    n_clusters: int,
    seed: int,
    n_threads: int,
    n_trees: int = 32,
    max_depth: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate per-cluster OOB F1 & Gini feature importances using C11 256-bin sparse-histogram RF."""
    n_obs = x_norm.shape[0]
    m_p = len(panel_cols)
    gini = np.zeros((n_clusters, m_p), dtype=np.float64)
    oob_f1 = np.zeros(n_clusters, dtype=np.float64)
    if m_p == 0 or n_clusters <= 1:
        return oob_f1, gini

    csr_p = x_norm[:, panel_cols].tocsr()
    _C.sparse_hist_rf_ovr(
        n_obs,
        m_p,
        n_clusters,
        np.ascontiguousarray(csr_p.indptr, dtype=np.int64),
        np.ascontiguousarray(csr_p.indices, dtype=np.int32),
        np.ascontiguousarray(csr_p.data, dtype=np.float64),
        codes,
        int(n_trees),
        int(max_depth),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1,
        int(max(1, n_threads)),
        gini,
        oob_f1,
    )
    return oob_f1, gini


def spapros_probes(
    data: Any,
    clusters: Any = None,
    *,
    n_probes: int = 50,
    min_expr_pct: float = 0.01,
    max_q99_count: float | None = None,
    max_corr: float = 0.75,
    n_pcs: int = 30,
    n_de_per_cluster: int = 5,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> PanelResult:
    """Select an optical-crowding-constrained spatial transcriptomics probe panel via `Spapros`.

    Parameters
    ----------
    data
        SSCM-backed input (`sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM expression, or SSCM-backed `AnnData`).
    clusters
        Optional 1D cluster labels (or `data.obs` column name) enabling Wilcoxon DE + C11 histogram-tree
        cell-type classification refinement.
    n_probes
        Target number of spatial probes to select.
    min_expr_pct
        Minimum fraction of cells expressing each selected gene (`[0, 1]`).
    max_q99_count
        Optional upper bound on the 99th-percentile raw UMI count per gene to prevent optical crowding /
        fluorescence spot saturation. Strictly enforced on all selected probes.
    max_corr
        Maximum allowed absolute pairwise Pearson correlation `|R_{ij}|` between selected probes.
    n_pcs
        Number of principal components used for variation-covering loading scores.
    n_de_per_cluster
        Candidate DE markers per cluster considered during Step 3 tree refinement.
    """
    t0 = time.perf_counter()
    if n_probes < 1:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")
    if not (0.0 < max_corr <= 1.0):
        raise ValueError(f"max_corr must be in (0, 1], got {max_corr}")
    if not (0.0 <= min_expr_pct <= 1.0):
        raise ValueError(f"min_expr_pct must be in [0, 1], got {min_expr_pct}")

    pm = _prepare_canonical_pm(data, layer=layer)
    n_obs, n_vars = pm.n_obs, pm.n_vars
    nt = max(1, int(n_threads))
    var_names = pm.var_names if pm.var_names is not None else np.array([f"gene_{i}" for i in range(n_vars)])

    codes: np.ndarray | None = None
    cluster_names: list[Any] = []
    if clusters is not None:
        codes, cluster_names = _encode_clusters(clusters, pm)

    # ------------------------------------------------------------------
    # Step 1: Optical-Crowding & Detection Penalty Filter on X_raw
    # ------------------------------------------------------------------
    gene_nnz = pm.X_raw.axis_nnz(axis=0)
    expr_pct = gene_nnz.astype(np.float64) / float(max(n_obs, 1))

    q99_counts = np.zeros(n_vars, dtype=np.float64)
    if n_obs > 0 and n_vars > 0:
        pos_f = 0.99 * float(n_obs - 1)
        min_nnz_for_q99 = max(1, n_obs - int(np.ceil(pos_f)) - 1)
        q99_cols = np.flatnonzero(gene_nnz >= min_nnz_for_q99).astype(np.int64)
        if len(q99_cols) > 0:
            csr_raw_q = pm.X_raw[:, q99_cols].tocsr()
            q99_sub = np.zeros(len(q99_cols), dtype=np.float64)
            _C.csr_col_quantiles(
                n_obs,
                len(q99_cols),
                np.ascontiguousarray(csr_raw_q.indptr, dtype=np.int64),
                np.ascontiguousarray(csr_raw_q.indices, dtype=np.int32),
                np.ascontiguousarray(csr_raw_q.data, dtype=np.float64),
                0.99,
                nt,
                q99_sub,
            )
            q99_counts[q99_cols] = q99_sub

    penalties = np.ones(n_vars, dtype=np.float64)
    if min_expr_pct > 0.0:
        penalties[expr_pct < float(min_expr_pct)] = 0.0
        ramp = (expr_pct >= float(min_expr_pct)) & (expr_pct < 2.0 * float(min_expr_pct))
        penalties[ramp] *= 0.6 + 0.4 * ((expr_pct[ramp] - float(min_expr_pct)) / float(min_expr_pct))
    else:
        penalties[gene_nnz == 0] = 0.0

    if max_q99_count is not None:
        q_lim = float(max_q99_count)
        penalties[q99_counts > q_lim] = 0.0
        if q_lim > 0.0:
            soft_zone = (q99_counts > 0.75 * q_lim) & (q99_counts <= q_lim) & (penalties > 0.0)
            z_soft = (q99_counts[soft_zone] - 0.75 * q_lim) / (0.25 * q_lim)
            penalties[soft_zone] *= np.exp(-0.35 * z_soft * z_soft)
    else:
        pos_q = q99_counts[q99_counts > 0.0]
        if len(pos_q) > 10:
            q_ref = float(np.quantile(pos_q, 0.98))
            if q_ref > 0.0:
                high_q = (q99_counts > q_ref) & (penalties > 0.0)
                z_soft = (q99_counts[high_q] - q_ref) / max(q_ref, 1.0)
                penalties[high_q] *= np.maximum(0.25, np.exp(-0.25 * z_soft * z_soft))

    valid_cols = np.flatnonzero(penalties > 0.0).astype(np.int64)
    if len(valid_cols) == 0 or n_obs < 2:
        empty_df = pd.DataFrame(
            columns=[
                "rank",
                "gene",
                "gene_index",
                "pca_score",
                "penalty",
                "expr_pct",
                "q99_count",
                "max_abs_corr_in_panel",
                "source",
            ]
        )
        return PanelResult(
            method="spapros",
            selected_indices=np.zeros(0, dtype=np.int64),
            selected_genes=[],
            scores=empty_df,
            runtime_s=time.perf_counter() - t0,
            extra={"q99_counts": q99_counts, "expr_pct": expr_pct, "penalties": penalties},
        )

    # ------------------------------------------------------------------
    # Step 2: Constraint-Weighted PCA + Zero-Densification Gram Correlation
    # ------------------------------------------------------------------
    x_valid = pm.X_norm if len(valid_cols) == n_vars else pm.X_norm[:, valid_cols]
    _, var_v = x_valid.mean_var(axis=0, correction=1)
    disp_v = var_v

    n_hvg_pca = min(len(valid_cols), 2000)
    if len(valid_cols) <= n_hvg_pca:
        hvg_local = np.arange(len(valid_cols), dtype=np.int64)
    else:
        hvg_local = np.sort(np.argpartition(disp_v, -n_hvg_pca)[-n_hvg_pca:]).astype(np.int64)
    hvg_cols = valid_cols[hvg_local]

    k_pca = min(int(n_pcs), n_obs - 1, len(hvg_cols))
    pca_scores_valid = np.zeros(len(valid_cols), dtype=np.float64)
    if k_pca >= 1:
        pca_res = sscm.linalg.pca(
            pm.X_norm[:, hvg_cols],
            n_components=k_pca,
            random_state=int(seed),
        )
        # Variance-weighted L2/L1 loading score across principal axes
        weights = np.maximum(np.asarray(pca_res.variance, dtype=np.float64), 0.0)
        if weights.sum() <= 0.0:
            weights = np.ones(k_pca, dtype=np.float64)
        comps = np.asarray(pca_res.components, dtype=np.float64)  # [k_pca, len(hvg_cols)]
        load_score = np.sqrt((weights[:, None] * (comps * comps)).sum(axis=0)) + 0.25 * (
            weights[:, None] * np.abs(comps)
        ).sum(axis=0) / max(float(weights.sum()), 1e-12)
        if load_score.max() > 0.0:
            load_score = load_score / float(load_score.max())
        pca_scores_valid[hvg_local] = load_score * penalties[hvg_cols]
    else:
        pca_scores_valid = (var_v / max(float(var_v.max()), 1e-12)) * penalties[valid_cols]

    # Pre-compute 1-pass Wilcoxon DE on valid_cols when clusters are supplied
    n_clusters = len(cluster_names)
    z_wcx_valid: np.ndarray | None = None
    de_local_per_k: list[np.ndarray] = []
    if codes is not None and n_clusters > 1:
        z_wcx_valid = wilcoxon(x_valid, codes, n_clusters)  # [K, len(valid_cols)]
        de_quota = max(int(n_de_per_cluster) * 4, 16)
        for k in range(n_clusters):
            zk_pen = np.maximum(z_wcx_valid[k], 0.0) * penalties[valid_cols]
            ord_k = np.argsort(zk_pen, kind="mergesort")[::-1][: min(len(valid_cols), de_quota)]
            de_local_per_k.append(ord_k[zk_pen[ord_k] > 0.0])

    # Build unified candidate pool for single-pass Gram correlation matrix
    max_cand = min(len(valid_cols), max(int(n_probes) * 10, 512))
    pca_order_valid = np.argsort(pca_scores_valid, kind="mergesort")[::-1]
    cand_mask = np.zeros(len(valid_cols), dtype=np.bool_)
    cand_mask[pca_order_valid[:max_cand]] = True
    for dk in de_local_per_k:
        cand_mask[dk] = True
    cand_valid_idx = np.flatnonzero(cand_mask).astype(np.int64)
    cand_cols = valid_cols[cand_valid_idx]
    cand_pca_scores = pca_scores_valid[cand_valid_idx]

    corr_cand = _pearson_corr_from_sscm_gram(pm.X_norm[:, cand_cols])

    # Greedy correlation-constrained PCA selection (|R_{ij}| <= max_corr)
    corr_tol = float(max_corr) - (1e-12 if max_corr < 1.0 else 0.0)
    cand_rank = np.argsort(cand_pca_scores, kind="mergesort")[::-1]
    selected_cpos: list[int] = []
    target_k = min(int(n_probes), len(valid_cols))

    for c_pos in cand_rank:
        cp = int(c_pos)
        if len(selected_cpos) == 0 or float(np.max(np.abs(corr_cand[cp, selected_cpos]))) <= corr_tol:
            selected_cpos.append(cp)
            if len(selected_cpos) >= target_k:
                break

    # If cand_cols had heavy collinearity and more valid_cols remain, expand once to fill remaining slots
    if len(selected_cpos) < target_k and len(cand_cols) < len(valid_cols) and len(valid_cols) <= 4096:
        cand_valid_idx = np.arange(len(valid_cols), dtype=np.int64)
        cand_cols = valid_cols
        cand_pca_scores = pca_scores_valid
        corr_cand = _pearson_corr_from_sscm_gram(x_valid)
        cand_rank = np.argsort(cand_pca_scores, kind="mergesort")[::-1]
        selected_cpos = []
        for c_pos in cand_rank:
            cp = int(c_pos)
            if len(selected_cpos) == 0 or float(np.max(np.abs(corr_cand[cp, selected_cpos]))) <= corr_tol:
                selected_cpos.append(cp)
                if len(selected_cpos) >= target_k:
                    break

    probe_sources = ["pca"] * len(selected_cpos)

    # ------------------------------------------------------------------
    # Step 3: Wilcoxon DE + C11 Sparse-Histogram Tree Classification Refinement
    # ------------------------------------------------------------------
    f1_before = np.zeros(n_clusters, dtype=np.float64)
    f1_after = np.zeros(n_clusters, dtype=np.float64)
    f1_ref = np.zeros(n_clusters, dtype=np.float64)

    if codes is not None and z_wcx_valid is not None and n_clusters > 1 and len(selected_cpos) > 0:
        # Reference tree ensemble on top PCA+DE candidates (capped at <= 256 cols for fast L2 evaluation)
        ref_order = np.argsort(cand_pca_scores, kind="mergesort")[::-1][: min(len(cand_cols), 160)]
        ref_mask = np.zeros(len(cand_cols), dtype=np.bool_)
        ref_mask[ref_order] = True
        valid_to_cpos = {int(v_idx): idx for idx, v_idx in enumerate(cand_valid_idx)}
        for dk in de_local_per_k:
            for v_idx in dk[: max(int(n_de_per_cluster), 5)]:
                if int(v_idx) in valid_to_cpos:
                    ref_mask[valid_to_cpos[int(v_idx)]] = True
        ref_cols = cand_cols[np.flatnonzero(ref_mask)]

        f1_ref, _ = _eval_panel_oob_f1(pm.X_norm, ref_cols, codes, n_clusters, seed=seed, n_threads=nt)
        f1_before, gini_cur = _eval_panel_oob_f1(
            pm.X_norm, cand_cols[selected_cpos], codes, n_clusters, seed=seed + 1, n_threads=nt
        )
        f1_after = f1_before.copy()

        # Rank currently selected probes by combined tree importance + PCA rank so we only swap weak tail probes
        mean_gini_sel = gini_cur.mean(axis=0) if gini_cur.size > 0 else np.zeros(len(selected_cpos))
        protected = np.zeros(len(selected_cpos), dtype=np.bool_)
        # Protect the top half of PCA probes to preserve continuous variation
        n_protect = max(1, len(selected_cpos) // 2)
        protected[:n_protect] = True

        gaps = f1_ref - f1_before
        under_clusters = np.argsort(gaps)[::-1]
        max_total_swaps = max(1, min(len(selected_cpos) - n_protect, n_clusters * max(1, int(n_de_per_cluster))))
        swaps_done = 0
        in_panel_set = set(selected_cpos)

        for k_cl in under_clusters:
            k_int = int(k_cl)
            if gaps[k_int] <= 0.015 or swaps_done >= max_total_swaps:
                continue
            if k_int >= len(de_local_per_k):
                continue

            swapped_for_k = 0
            for v_idx in de_local_per_k[k_int]:
                if swapped_for_k >= max(1, min(int(n_de_per_cluster), 2)) or swaps_done >= max_total_swaps:
                    break
                c_pos_de = valid_to_cpos.get(int(v_idx), -1)
                if c_pos_de < 0 or c_pos_de in in_panel_set:
                    continue

                # Find replaceable slot with lowest importance where c_pos_de respects |R| <= max_corr!
                evict_candidates = [
                    slot
                    for slot in range(len(selected_cpos) - 1, -1, -1)
                    if not protected[slot]
                ]
                evict_candidates.sort(key=lambda s: float(mean_gini_sel[s]) + 0.1 * float(cand_pca_scores[selected_cpos[s]]))

                chosen_slot = -1
                for slot in evict_candidates:
                    rem_cpos = [selected_cpos[s] for s in range(len(selected_cpos)) if s != slot]
                    if len(rem_cpos) == 0 or float(np.max(np.abs(corr_cand[c_pos_de, rem_cpos]))) <= corr_tol:
                        chosen_slot = slot
                        break

                if chosen_slot >= 0:
                    old_cp = selected_cpos[chosen_slot]
                    in_panel_set.remove(old_cp)
                    selected_cpos[chosen_slot] = c_pos_de
                    in_panel_set.add(c_pos_de)
                    protected[chosen_slot] = True
                    probe_sources[chosen_slot] = "de_refinement"
                    swapped_for_k += 1
                    swaps_done += 1

        if swaps_done > 0:
            f1_after, _ = _eval_panel_oob_f1(
                pm.X_norm, cand_cols[selected_cpos], codes, n_clusters, seed=seed + 1, n_threads=nt
            )

    sel_indices = np.asarray(cand_cols[selected_cpos], dtype=np.int64)
    sel_genes = [str(var_names[i]) for i in sel_indices]
    panel_corr = corr_cand[np.ix_(selected_cpos, selected_cpos)].copy()

    max_abs_corr_in_panel = np.zeros(len(selected_cpos), dtype=np.float64)
    if len(selected_cpos) > 1:
        abs_pc = np.abs(panel_corr)
        np.fill_diagonal(abs_pc, 0.0)
        max_abs_corr_in_panel = abs_pc.max(axis=1)

    pca_scores_full = np.zeros(n_vars, dtype=np.float64)
    pca_scores_full[valid_cols] = pca_scores_valid

    scores_df = pd.DataFrame(
        {
            "rank": np.arange(1, len(sel_indices) + 1, dtype=np.int32),
            "gene": sel_genes,
            "gene_index": sel_indices,
            "pca_score": pca_scores_full[sel_indices],
            "penalty": penalties[sel_indices],
            "expr_pct": expr_pct[sel_indices],
            "q99_count": q99_counts[sel_indices],
            "max_abs_corr_in_panel": max_abs_corr_in_panel,
            "source": probe_sources,
        }
    )

    return PanelResult(
        method="spapros",
        selected_indices=sel_indices,
        selected_genes=sel_genes,
        scores=scores_df,
        runtime_s=time.perf_counter() - t0,
        extra={
            "corr_matrix": panel_corr,
            "q99_counts": q99_counts,
            "expr_pct": expr_pct,
            "penalties": penalties,
            "cluster_f1_ref": f1_ref,
            "cluster_f1_before": f1_before,
            "cluster_f1_after": f1_after,
            "cluster_names": cluster_names,
            "max_corr": max_corr,
            "max_q99_count": max_q99_count,
        },
    )


__all__ = ["spapros_probes"]
