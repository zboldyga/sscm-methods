"""Combinatorial Boolean FACS Gates & Minimal Decision-Tree Barcodes (`COMET`, `NS-Forest`).

Implements:
- `comet_markers`: Delaney et al. (2019 *Mol. Syst. Biol.*) XL-mHG singleton thresholding + 64-bit packed
  bitmask `AND` + `POPCNT` + inclusion-exclusion + hypergeometric branch-and-bound over 1-, 2-, and 3-gene
  boolean gates (`++, +-, -+, --` and 8 triplet gates).
- `nsforest_markers`: Aevermann et al. (`NS-Forest` v4) 1-pass `SSCMMatrix.group_reduce` zero-median filter +
  C11 quickselect cluster medians & Binary Expression Score (`BES`) + C11 256-bin sparse-nonzero histogram
  Random Forest (`Sibling = Parent - SmallerChild`) + combinatorial $F_\\beta$ CART barcode selection.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import PanelResult, PreparedMatrix, prepare_matrix

_C = load_or_build_c_module("_c_combinatorial", "c_combinatorial.c")


def _prepare_canonical_pm(data: Any, *, layer: str | None = None) -> PreparedMatrix:
    """Wrap `prepare_matrix` while canonicalizing lazy transformed expressions and transposed `.T` views."""
    pm = prepare_matrix(data, layer=layer)
    x_in = pm.X_raw
    need_rebuild = False

    if not getattr(x_in, "is_raw", True):
        # Recover exact underlying raw integer count view from lazy transformed SSCMMatrix
        x_base = sscm.SSCMMatrix(x_in._store, dtype=np.int32)
        if getattr(x_in, "_row_idx", None) is not None:
            x_base = x_base[x_in._row_idx]
        if getattr(x_in, "_col_idx", None) is not None:
            x_base = x_base[:, x_in._col_idx]
        if getattr(x_in, "_T", False):
            x_base = x_base.T
        x_in = x_base
        need_rebuild = True

    if getattr(x_in, "_T", False):
        # Re-encode transposed count view once with observations on rows (_T == False)
        x_in = sscm.SSCMMatrix(x_in.tocsr(), dtype=np.int32)
        need_rebuild = True

    if not need_rebuild:
        return pm

    pm2 = prepare_matrix(x_in, target_sum=pm.target_sum)
    pm2.obs = pm.obs
    pm2.obs_names = pm.obs_names
    pm2.var_names = pm.var_names
    return pm2


def xlmhg_exact_pval(n_obs: int, n_cluster: int, x_min: int, l_max: int, s_log_pval: float) -> float:
    """Compute exact Wagner (2015) XL-mHG multiple-testing-adjusted p-value via lattice dynamic programming."""
    return float(_C.comet_xlmhg_exact_pval(int(n_obs), int(n_cluster), int(x_min), int(l_max), float(s_log_pval)))


def _encode_clusters(clusters: Any, pm: PreparedMatrix) -> tuple[np.ndarray, list[Any]]:
    """Normalize cluster assignments into contiguous `int32[N]` codes `0..K-1` and ordered cluster names."""
    if isinstance(clusters, str):
        if pm.obs is None or clusters not in pm.obs.columns:
            raise ValueError(f"Cluster column {clusters!r} not found in data.obs")
        raw = pm.obs[clusters]
    else:
        raw = clusters

    if isinstance(raw, pd.Series) and isinstance(raw.dtype, pd.CategoricalDtype):
        cat = raw.cat.remove_unused_categories()
        codes = np.ascontiguousarray(cat.cat.codes.to_numpy(), dtype=np.int32)
        names = list(cat.cat.categories)
    elif isinstance(raw, pd.Categorical):
        cat = raw.remove_unused_categories()
        codes = np.ascontiguousarray(cat.codes, dtype=np.int32)
        names = list(cat.categories)
    else:
        arr = np.asarray(raw)
        if arr.ndim != 1 or arr.shape[0] != pm.n_obs:
            raise ValueError(f"clusters must be 1D of length n_obs={pm.n_obs}, got shape={arr.shape}")
        uniq, inv = np.unique(arr, return_inverse=True)
        codes = np.ascontiguousarray(inv, dtype=np.int32)
        names = [u.item() if isinstance(u, np.generic) else u for u in uniq]

    if codes.shape[0] != pm.n_obs:
        raise ValueError(f"clusters length {codes.shape[0]} != n_obs {pm.n_obs}")
    return codes, names


def pack_bool_bitmasks_u64(bool_cols: np.ndarray) -> np.ndarray:
    """Pack a 2D boolean matrix `[N, M]` (or 1D `[N]`) into little-endian `uint64[M, ceil(N/64)]` (or `[W]`)."""
    arr = np.asarray(bool_cols, dtype=np.bool_)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n_obs, m_cols = arr.shape
    w_words = (n_obs + 63) // 64
    pad = w_words * 64 - n_obs
    arr_t = np.ascontiguousarray(arr.T)  # [M, N]
    if pad > 0:
        arr_t = np.pad(arr_t, ((0, 0), (0, pad)), mode="constant", constant_values=False)
    packed_u8 = np.packbits(arr_t.reshape(m_cols, w_words, 64), axis=2, bitorder="little")
    masks_u64 = np.ascontiguousarray(packed_u8.view(np.uint64).reshape(m_cols, w_words))
    return masks_u64[0] if is_1d else masks_u64


def comet_pairwise_contingency(
    masks_u64: np.ndarray,
    c_mask_u64: np.ndarray,
    n_obs: int,
    *,
    n_threads: int = 8,
) -> dict[str, np.ndarray]:
    """Compute exact 4-gate (`++, +-, -+, --`) pairwise `(TP, Pos)` arrays across all `M*(M-1)//2` pairs."""
    masks_c = np.ascontiguousarray(masks_u64, dtype=np.uint64)
    cmask_c = np.ascontiguousarray(c_mask_u64, dtype=np.uint64).reshape(-1)
    if masks_c.ndim != 2:
        raise ValueError(f"masks_u64 must be 2D [M, W], got shape={masks_c.shape}")
    m_cand, w_words = int(masks_c.shape[0]), int(masks_c.shape[1])
    if cmask_c.shape[0] != w_words:
        raise ValueError(f"c_mask_u64 length {cmask_c.shape[0]} != W={w_words}")

    n_pairs = m_cand * (m_cand - 1) // 2
    tp_pp = np.empty(n_pairs, dtype=np.int32)
    pos_pp = np.empty(n_pairs, dtype=np.int32)
    tp_pm = np.empty(n_pairs, dtype=np.int32)
    pos_pm = np.empty(n_pairs, dtype=np.int32)
    tp_mp = np.empty(n_pairs, dtype=np.int32)
    pos_mp = np.empty(n_pairs, dtype=np.int32)
    tp_mm = np.empty(n_pairs, dtype=np.int32)
    pos_mm = np.empty(n_pairs, dtype=np.int32)

    _C.comet_pairwise_all_counts(
        m_cand,
        w_words,
        int(n_obs),
        masks_c,
        cmask_c,
        int(max(1, n_threads)),
        tp_pp,
        pos_pp,
        tp_pm,
        pos_pm,
        tp_mp,
        pos_mp,
        tp_mm,
        pos_mm,
    )
    return {
        "tp_pp": tp_pp,
        "pos_pp": pos_pp,
        "tp_pm": tp_pm,
        "pos_pm": pos_pm,
        "tp_mp": tp_mp,
        "pos_mp": pos_mp,
        "tp_mm": tp_mm,
        "pos_mm": pos_mm,
    }


def _format_gate_string(gene_names: list[str], gate_bits: int) -> str:
    parts = []
    for d, gname in enumerate(gene_names):
        sign = "+" if ((gate_bits >> d) & 1) else "-"
        parts.append(f"{gname}{sign}")
    return " & ".join(parts)


def comet_markers(
    data: Any,
    clusters: Any,
    *,
    max_comb: int = 2,
    n_candidates: int = 256,
    xl_min_pct: float = 0.15,
    xl_max_frac: float = 0.5,
    top_k_per_cluster: int = 10,
    layer: str | None = None,
    n_threads: int = 8,
) -> PanelResult:
    """Discover minimal 1-, 2-, and 3-gene boolean marker gates per cluster via `COMET` (Delaney et al. 2019).

    Parameters
    ----------
    data
        SSCM-backed input (`sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM expression, or SSCM-backed `AnnData`).
    clusters
        1D cluster labels of length `n_obs` (or column name in `data.obs`).
    max_comb
        Maximum boolean gate arity (`1`, `2`, or `3`).
    n_candidates
        Maximum candidate genes packed into 64-cell bitmasks per cluster.
    xl_min_pct
        Minimum cluster sensitivity (`TPR`) required in XL-mHG thresholding & combinatorial gates.
    xl_max_frac
        Upper positive fraction bound $L / N$ for positive XL-mHG thresholding.
    top_k_per_cluster
        Number of top-ranked boolean marker combinations returned per cluster.
    """
    t0 = time.perf_counter()
    if max_comb not in (1, 2, 3):
        raise ValueError(f"max_comb must be 1, 2, or 3, got {max_comb}")
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
    if top_k_per_cluster < 1:
        raise ValueError(f"top_k_per_cluster must be >= 1, got {top_k_per_cluster}")
    if not (0.0 <= xl_min_pct <= 1.0):
        raise ValueError(f"xl_min_pct must be in [0, 1], got {xl_min_pct}")
    if not (0.0 < xl_max_frac <= 1.0):
        raise ValueError(f"xl_max_frac must be in (0, 1], got {xl_max_frac}")

    pm = _prepare_canonical_pm(data, layer=layer)
    codes, cluster_names = _encode_clusters(clusters, pm)
    n_obs, n_vars = pm.n_obs, pm.n_vars
    n_clusters = len(cluster_names)
    nt = max(1, int(n_threads))

    if n_obs == 0 or n_vars == 0 or n_clusters <= 1:
        empty_df = pd.DataFrame(
            columns=[
                "cluster",
                "rank",
                "gate",
                "genes",
                "gene_indices",
                "comb_size",
                "TP",
                "FP",
                "FN",
                "TN",
                "TPR",
                "TNR",
                "hypergeom_pval",
                "log_pval",
            ]
        )
        return PanelResult(
            method="comet",
            selected_indices=np.zeros(0, dtype=np.int64),
            selected_genes=[],
            scores=empty_df,
            runtime_s=time.perf_counter() - t0,
            extra={"cluster_names": cluster_names},
        )

    # Skip completely unexpressed genes via O(G) SSCM gene_nnz metadata
    gene_nnz = pm.X_raw.axis_nnz(axis=0)
    expr_cols = np.flatnonzero(gene_nnz > 0).astype(np.int64)
    if len(expr_cols) == 0:
        empty_df = pd.DataFrame(
            columns=[
                "cluster",
                "rank",
                "gate",
                "genes",
                "gene_indices",
                "comb_size",
                "TP",
                "FP",
                "FN",
                "TN",
                "TPR",
                "TNR",
                "hypergeom_pval",
                "log_pval",
            ]
        )
        return PanelResult(
            method="comet",
            selected_indices=np.zeros(0, dtype=np.int64),
            selected_genes=[],
            scores=empty_df,
            runtime_s=time.perf_counter() - t0,
            extra={"cluster_names": cluster_names},
        )

    x_expr = pm.X_norm if len(expr_cols) == n_vars else pm.X_norm[:, expr_cols]
    csr_norm = x_expr.tocsr()
    indptr = np.ascontiguousarray(csr_norm.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(csr_norm.indices, dtype=np.int32)
    dat = np.ascontiguousarray(csr_norm.data, dtype=np.float64)
    g_expr = len(expr_cols)

    # Step 1: Multi-threaded C11 XL-mHG singleton thresholding across all K clusters simultaneously
    thr_eg = np.zeros((n_clusters, g_expr), dtype=np.float64)
    thr_pos = np.zeros((n_clusters, g_expr), dtype=np.float64)
    logp_pos = np.zeros((n_clusters, g_expr), dtype=np.float64)
    logp_neg = np.zeros((n_clusters, g_expr), dtype=np.float64)
    tp_pos = np.zeros((n_clusters, g_expr), dtype=np.int32)
    pos_pos = np.zeros((n_clusters, g_expr), dtype=np.int32)

    _C.comet_singleton_xlmhg(
        n_obs,
        g_expr,
        n_clusters,
        indptr,
        indices,
        dat,
        codes,
        float(xl_min_pct),
        float(xl_max_frac),
        nt,
        thr_eg,
        thr_pos,
        logp_pos,
        logp_neg,
        tp_pos,
        pos_pos,
    )

    best_sister_k = np.argmin(logp_pos, axis=0)
    best_sister_lp = logp_pos[best_sister_k, np.arange(g_expr)]
    best_sister_thr = thr_pos[best_sister_k, np.arange(g_expr)]

    logp_min = np.minimum(logp_pos, logp_neg)
    own_informative_all = logp_min < -1e-9
    eff_thr_eg = np.where(own_informative_all, thr_eg, best_sister_thr[None, :])

    w_words = (n_obs + 63) // 64
    clust_counts = np.bincount(codes, minlength=n_clusters)
    records: list[dict[str, Any]] = []
    panel_order: list[int] = []
    seen_panel: set[int] = set()
    var_names = pm.var_names if pm.var_names is not None else np.array([f"gene_{i}" for i in range(n_vars)])

    # Step 2: Per-cluster 64-bit bitmask packing + AND/POPCNT + inclusion-exclusion + branch-and-bound
    for k in range(n_clusters):
        n_c = int(clust_counts[k])
        if n_c == 0 or n_c == n_obs:
            continue

        m_k = min(g_expr, int(n_candidates))
        if g_expr <= m_k:
            cand_local = np.arange(g_expr, dtype=np.int32)
        else:
            q_pos = max(1, m_k // 2)
            q_neg = max(1, m_k // 4)
            pos_ord = np.argsort(logp_pos[k], kind="mergesort")
            neg_ord = np.argsort(logp_neg[k], kind="mergesort")
            sis_ord = np.argsort(best_sister_lp, kind="mergesort")

            chosen: list[int] = []
            used = np.zeros(g_expr, dtype=np.bool_)
            for arr_ord, quota in ((pos_ord, q_pos), (neg_ord, q_pos + q_neg), (sis_ord, m_k)):
                for idx_g in arr_ord:
                    ig = int(idx_g)
                    if not used[ig]:
                        used[ig] = True
                        chosen.append(ig)
                        if len(chosen) >= quota:
                            break
            cand_local = np.asarray(chosen, dtype=np.int32)

        # Order cand_local by strongest singleton relevance in cluster k (so top M' feed max_comb=3 triplets)
        rel_k = logp_min[k, cand_local]
        cand_local = np.ascontiguousarray(cand_local[np.argsort(rel_k, kind="mergesort")], dtype=np.int32)
        m_actual = len(cand_local)
        thr_cand = np.ascontiguousarray(eff_thr_eg[k, cand_local], dtype=np.float64)

        masks_u64 = np.empty((m_actual, w_words), dtype=np.uint64)
        _C.comet_pack_bitmasks_csr(
            n_obs,
            g_expr,
            m_actual,
            indptr,
            indices,
            dat,
            cand_local,
            thr_cand,
            nt,
            masks_u64,
        )
        c_mask_u64 = pack_bool_bitmasks_u64(codes == k)

        out_g1 = np.empty(top_k_per_cluster, dtype=np.int32)
        out_g2 = np.empty(top_k_per_cluster, dtype=np.int32)
        out_g3 = np.empty(top_k_per_cluster, dtype=np.int32)
        out_csz = np.empty(top_k_per_cluster, dtype=np.int32)
        out_gb = np.empty(top_k_per_cluster, dtype=np.int32)
        out_tp = np.empty(top_k_per_cluster, dtype=np.int32)
        out_fp = np.empty(top_k_per_cluster, dtype=np.int32)
        out_lp = np.empty(top_k_per_cluster, dtype=np.float64)

        max_trip_cand = min(m_actual, 96)
        n_found = int(
            _C.comet_scan_cluster_gates(
                m_actual,
                w_words,
                n_obs,
                masks_u64,
                c_mask_u64,
                int(max_comb),
                int(top_k_per_cluster),
                float(xl_min_pct),
                int(max_trip_cand),
                nt,
                out_g1,
                out_g2,
                out_g3,
                out_csz,
                out_gb,
                out_tp,
                out_fp,
                out_lp,
            )
        )

        n_bg = n_obs - n_c
        for r_idx in range(n_found):
            csz = int(out_csz[r_idx])
            loc_ids = [int(out_g1[r_idx])]
            if csz >= 2:
                loc_ids.append(int(out_g2[r_idx]))
            if csz >= 3:
                loc_ids.append(int(out_g3[r_idx]))

            orig_ids = tuple(int(expr_cols[cand_local[lid]]) for lid in loc_ids)
            g_names = [str(var_names[oid]) for oid in orig_ids]
            gbits = int(out_gb[r_idx])
            gate_str = _format_gate_string(g_names, gbits)

            tp = int(out_tp[r_idx])
            fp = int(out_fp[r_idx])
            fn = n_c - tp
            tn = n_bg - fp
            tpr = float(tp) / float(n_c)
            tnr = float(tn) / float(max(n_bg, 1))
            lp = float(out_lp[r_idx])
            pval = float(np.exp(max(lp, -745.0))) if lp > -745.0 else 0.0

            if r_idx == 0:
                for oid in orig_ids:
                    if oid not in seen_panel:
                        seen_panel.add(oid)
                        panel_order.append(oid)

            records.append(
                {
                    "cluster": cluster_names[k],
                    "rank": r_idx + 1,
                    "gate": gate_str,
                    "genes": tuple(g_names),
                    "gene_indices": orig_ids,
                    "comb_size": csz,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "TN": tn,
                    "TPR": tpr,
                    "TNR": tnr,
                    "hypergeom_pval": pval,
                    "log_pval": lp,
                }
            )

    scores_df = pd.DataFrame(records)
    sel_idx = np.asarray(panel_order, dtype=np.int64)
    sel_genes = [str(var_names[i]) for i in sel_idx]

    full_thr = np.zeros((n_clusters, n_vars), dtype=np.float64)
    full_lp_min = np.zeros((n_clusters, n_vars), dtype=np.float64)
    full_lp_pos = np.zeros((n_clusters, n_vars), dtype=np.float64)
    full_lp_neg = np.zeros((n_clusters, n_vars), dtype=np.float64)
    full_thr_pos = np.zeros((n_clusters, n_vars), dtype=np.float64)
    full_thr[:, expr_cols] = eff_thr_eg
    full_lp_min[:, expr_cols] = logp_min
    full_lp_pos[:, expr_cols] = logp_pos
    full_lp_neg[:, expr_cols] = logp_neg
    full_thr_pos[:, expr_cols] = thr_pos

    return PanelResult(
        method="comet",
        selected_indices=sel_idx,
        selected_genes=sel_genes,
        scores=scores_df,
        runtime_s=time.perf_counter() - t0,
        extra={
            "singleton_thresholds": full_thr,
            "singleton_pos_thresholds": full_thr_pos,
            "singleton_log_pvals": full_lp_min,
            "singleton_log_pvals_pos": full_lp_pos,
            "singleton_log_pvals_neg": full_lp_neg,
            "cluster_names": cluster_names,
            "max_comb": max_comb,
            "n_candidates": n_candidates,
        },
    )


def nsforest_markers(
    data: Any,
    clusters: Any,
    *,
    n_trees: int = 200,
    max_depth: int = 6,
    n_top_candidates: int = 15,
    n_eval: int = 6,
    beta: float = 0.5,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> PanelResult:
    """Discover minimal cluster marker barcodes via `NS-Forest` v4 (Aevermann et al.).

    Steps
    -----
    1. **1-Pass Exact Cluster Medians & BES**: Uses `X_norm.group_reduce(..., want_nnz=True)` to prune
       all `(cluster, gene)` pairs with `< ceil(n_k / 2)` nonzeros (`median == 0.0` exactly), followed
       by C11 quickselect medians on active nonzeros and exact Binary Expression Score (`BES` in `[0, 1]`).
    2. **C11 256-Bin Sparse-Nonzero Histogram Random Forest**: Builds `K` 1-vs-rest Random Forests with
       `hist[0] = n_node - sum_{b>=1} hist[b]` and `Sibling = Parent - SmallerChild` subtraction.
    3. **Combinatorial $F_\\beta$ Decision-Tree Barcode Selection**: Evaluates all $2^{\\text{n\\_eval}} - 1$
       shallow CART trees per cluster to select each cluster's minimal high-precision marker barcode.
    """
    t0 = time.perf_counter()
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if n_eval < 1 or n_eval > 12:
        raise ValueError(f"n_eval must be in [1, 12], got {n_eval}")

    pm = _prepare_canonical_pm(data, layer=layer)
    codes, cluster_names = _encode_clusters(clusters, pm)
    n_obs, n_vars = pm.n_obs, pm.n_vars
    n_clusters = len(cluster_names)
    nt = max(1, int(n_threads))
    var_names = pm.var_names if pm.var_names is not None else np.array([f"gene_{i}" for i in range(n_vars)])

    if n_obs == 0 or n_vars == 0 or n_clusters <= 1:
        empty_df = pd.DataFrame(
            columns=[
                "cluster",
                "barcode_genes",
                "barcode_indices",
                "n_markers",
                "f_beta",
                "ppv",
                "recall",
                "TP",
                "FP",
                "FN",
                "TN",
                "on_target_fraction",
                "mean_bes",
            ]
        )
        return PanelResult(
            method="nsforest",
            selected_indices=np.zeros(0, dtype=np.int64),
            selected_genes=[],
            scores=empty_df,
            runtime_s=time.perf_counter() - t0,
            extra={
                "cluster_medians": np.zeros((n_clusters, n_vars), dtype=np.float64),
                "bes": np.zeros((n_clusters, n_vars), dtype=np.float64),
                "gini_importance": np.zeros((n_clusters, n_vars), dtype=np.float64),
                "top_candidates": {cn: [] for cn in cluster_names},
                "cluster_names": cluster_names,
                "beta": beta,
            },
        )

    # Step 1: 1-pass group_reduce zero-median filter + C11 exact quickselect medians + BES
    clust_counts = np.bincount(codes, minlength=n_clusters)
    red = pm.X_norm.group_reduce(codes, n_clusters, want_nnz=True, want_sum=True, want_sumsq=False)
    gnnz = red["nnz"]
    gsum = red["sum"]
    tot_sum_all = gsum.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cluster_means = np.where(clust_counts[:, None] > 0, gsum / np.maximum(clust_counts[:, None], 1), 0.0)
        rest_counts = np.maximum(n_obs - clust_counts[:, None], 1)
        mean_rest = np.where(n_obs > clust_counts[:, None], (tot_sum_all[None, :] - gsum) / rest_counts, 0.0)

    need_nnz = ((clust_counts + 1) // 2)[:, None]
    active_kg = (gnnz >= need_nnz) & (clust_counts[:, None] > 0)
    active_cols = np.flatnonzero(active_kg.any(axis=0)).astype(np.int64)

    cluster_medians = np.zeros((n_clusters, n_vars), dtype=np.float64)
    if len(active_cols) > 0:
        csr_act = pm.X_norm[:, active_cols].tocsr()
        act_sub = np.ascontiguousarray(active_kg[:, active_cols], dtype=np.uint8)
        med_act = np.zeros((n_clusters, len(active_cols)), dtype=np.float64)
        _C.csr_cluster_medians(
            n_obs,
            len(active_cols),
            n_clusters,
            np.ascontiguousarray(csr_act.indptr, dtype=np.int64),
            np.ascontiguousarray(csr_act.indices, dtype=np.int32),
            np.ascontiguousarray(csr_act.data, dtype=np.float64),
            codes,
            act_sub,
            nt,
            med_act,
        )
        cluster_medians[:, active_cols] = med_act

    bes = np.zeros((n_clusters, n_vars), dtype=np.float64)
    if n_clusters == 1:
        bes[0, cluster_medians[0] > 0.0] = 1.0
    elif n_clusters > 1:
        denom_bes = float(n_clusters - 1)
        for t_idx in range(n_clusters):
            pos_m = cluster_medians[t_idx] > 0.0
            if np.any(pos_m):
                ratios = cluster_medians[:, pos_m] / cluster_medians[t_idx, pos_m][None, :]
                # Note: for k == t_idx, 1.0 - ratio == 0.0, so summing over all k equals summing over k != t_idx
                score_t = np.maximum(0.0, 1.0 - ratios).sum(axis=0) / denom_bes
                bes[t_idx, pos_m] = np.clip(score_t, 0.0, 1.0)

    # Step 2: Select L2-friendly RF feature pool preserving all positive-median & up-regulated cluster markers
    max_rf_cols = min(256, max(128, n_clusters * max(n_top_candidates, 12)))
    per_k_quota = max(n_top_candidates + 4, max_rf_cols // max(n_clusters, 1))
    pool = np.zeros(n_vars, dtype=np.bool_)
    pos_med_cols = np.flatnonzero(bes.max(axis=0) > 0.0)
    if len(pos_med_cols) <= max_rf_cols // 2:
        pool[pos_med_cols] = True
    for k in range(n_clusters):
        score_k = bes[k] + 0.35 * np.maximum(cluster_means[k] - mean_rest[k], 0.0)
        top_k_idx = np.argsort(score_k, kind="mergesort")[::-1][: min(n_vars, per_k_quota)]
        pool[top_k_idx[score_k[top_k_idx] > 0.0]] = True
    expr_any = pm.X_raw.axis_nnz(axis=0) > 0
    rf_cols = np.flatnonzero(pool & expr_any).astype(np.int64)
    if len(rf_cols) == 0:
        rf_cols = np.flatnonzero(expr_any)[:max_rf_cols].astype(np.int64)

    gini_importance = np.zeros((n_clusters, n_vars), dtype=np.float64)
    if len(rf_cols) > 0 and n_clusters > 1:
        x_rf = pm.X_norm if len(rf_cols) == n_vars else pm.X_norm[:, rf_cols]
        csr_rf = x_rf.tocsr()
        gini_sub = np.zeros((n_clusters, len(rf_cols)), dtype=np.float64)
        dummy_f1 = np.zeros(n_clusters, dtype=np.float64)
        _C.sparse_hist_rf_ovr(
            n_obs,
            len(rf_cols),
            n_clusters,
            np.ascontiguousarray(csr_rf.indptr, dtype=np.int64),
            np.ascontiguousarray(csr_rf.indices, dtype=np.int32),
            np.ascontiguousarray(csr_rf.data, dtype=np.float64),
            codes,
            int(max(1, n_trees)),
            int(max(1, max_depth)),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            0,
            nt,
            gini_sub,
            dummy_f1,
        )
        gini_importance[:, rf_cols] = gini_sub

    # Step 3: Per-cluster positive-marker candidate ranking + combinatorial F_beta shallow CART barcode selection
    eval_sets_per_k: list[np.ndarray] = []
    top_cands_per_k: dict[Any, list[str]] = {}
    union_eval_set: set[int] = set()

    for k in range(n_clusters):
        # NS-Forest v4 strictly restricts markers to genes positively enriched in cluster k (BES > 0 or mean_k > mean_rest)
        pos_bes = np.flatnonzero((cluster_medians[k] > 0.0) & (bes[k] > 0.0))
        if len(pos_bes) >= min(n_vars, n_eval):
            cand_pool = pos_bes
        else:
            up_mean = np.flatnonzero(cluster_means[k] > mean_rest[k] + 1e-12)
            cand_union = np.union1d(pos_bes, up_mean)
            if len(cand_union) > 0:
                cand_pool = cand_union.astype(np.int64)
            else:
                pos_mean = np.flatnonzero(cluster_means[k] > 0.0)
                cand_pool = pos_mean if len(pos_mean) > 0 else np.arange(n_vars, dtype=np.int64)

        if len(cand_pool) == 0:
            eval_sets_per_k.append(np.zeros(0, dtype=np.int64))
            top_cands_per_k[cluster_names[k]] = []
            continue

        # Take top n_top_candidates by RF Gini importance, then re-rank by (BES, relative_Gini)
        g_scores = gini_importance[k, cand_pool]
        n_top = min(len(cand_pool), int(n_top_candidates))
        top_local = cand_pool[np.argsort(g_scores, kind="mergesort")[::-1][:n_top]]

        max_g = float(np.max(gini_importance[k, top_local])) if len(top_local) > 0 else 0.0
        rel_g = gini_importance[k, top_local] / max_g if max_g > 1e-12 else np.zeros(len(top_local))
        rerank_score = 0.5 * bes[k, top_local] + 0.5 * rel_g
        ordered_top = top_local[np.argsort(rerank_score, kind="mergesort")[::-1]]
        top_cands_per_k[cluster_names[k]] = [str(var_names[i]) for i in ordered_top]

        eval_k = ordered_top[: min(len(ordered_top), int(n_eval))]
        eval_sets_per_k.append(eval_k)
        union_eval_set.update(int(i) for i in eval_k)

    # Extract all top evaluation columns across all K clusters in a SINGLE SSCM slice!
    union_eval_cols = np.asarray(sorted(union_eval_set), dtype=np.int64)
    col_to_u = {int(c): idx for idx, c in enumerate(union_eval_cols)}
    dense_union = (
        np.ascontiguousarray(pm.X_norm[:, union_eval_cols].toarray(), dtype=np.float64)
        if len(union_eval_cols) > 0
        else np.zeros((n_obs, 0), dtype=np.float64)
    )

    med_col_sums = cluster_medians.sum(axis=0)
    mean_col_sums = cluster_means.sum(axis=0)
    records: list[dict[str, Any]] = []
    panel_order: list[int] = []
    seen_panel: set[int] = set()

    for k in range(n_clusters):
        eval_k = eval_sets_per_k[k]
        n_c = int(clust_counts[k])
        if len(eval_k) == 0 or n_c == 0:
            continue

        m_ev = len(eval_k)
        u_pos = [col_to_u[int(c)] for c in eval_k]
        x_dense_k = np.ascontiguousarray(dense_union[:, u_pos], dtype=np.float64)
        y_bin = np.ascontiguousarray((codes == k), dtype=np.uint8)

        n_masks = 1 << m_ev
        out_fb = np.zeros(n_masks, dtype=np.float64)
        out_ppv = np.zeros(n_masks, dtype=np.float64)
        out_rec = np.zeros(n_masks, dtype=np.float64)
        out_tp = np.zeros(n_masks, dtype=np.int32)
        out_fp = np.zeros(n_masks, dtype=np.int32)

        min_leaf = max(2, min(10, n_c // 20))
        _C.eval_fbeta_barcodes(
            n_obs,
            m_ev,
            x_dense_k,
            y_bin,
            float(beta),
            int(max(2, max_depth)),
            int(min_leaf),
            out_fb,
            out_ppv,
            out_rec,
            out_tp,
            out_fp,
        )

        # Parsimonious minimal barcode: within 0.008 of max F_beta, pick smallest marker set size!
        max_fb = float(np.max(out_fb[1:]))
        best_mask = 1
        best_sz = m_ev + 1
        best_fb = -1.0
        for mask in range(1, n_masks):
            fb_m = float(out_fb[mask])
            if fb_m >= max_fb - 0.008:
                sz_m = int(mask.bit_count())
                if sz_m < best_sz or (sz_m == best_sz and fb_m > best_fb):
                    best_sz = sz_m
                    best_fb = fb_m
                    best_mask = mask

        chosen_cols = tuple(int(eval_k[b]) for b in range(m_ev) if (best_mask >> b) & 1)
        chosen_names = tuple(str(var_names[c]) for c in chosen_cols)
        for c in chosen_cols:
            if c not in seen_panel:
                seen_panel.add(c)
                panel_order.append(c)

        otf_vals = []
        for c in chosen_cols:
            if med_col_sums[c] > 0.0:
                otf_vals.append(float(cluster_medians[k, c] / med_col_sums[c]))
            elif mean_col_sums[c] > 0.0:
                otf_vals.append(float(cluster_means[k, c] / mean_col_sums[c]))
            else:
                otf_vals.append(0.0)
        on_target_frac = float(np.clip(np.mean(otf_vals), 0.0, 1.0)) if otf_vals else 0.0

        tp = int(out_tp[best_mask])
        fp = int(out_fp[best_mask])
        fn = n_c - tp
        tn = (n_obs - n_c) - fp

        records.append(
            {
                "cluster": cluster_names[k],
                "barcode_genes": chosen_names,
                "barcode_indices": chosen_cols,
                "n_markers": len(chosen_cols),
                "f_beta": float(out_fb[best_mask]),
                "ppv": float(out_ppv[best_mask]),
                "recall": float(out_rec[best_mask]),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "on_target_fraction": on_target_frac,
                "mean_bes": float(np.mean([bes[k, c] for c in chosen_cols])),
            }
        )

    scores_df = pd.DataFrame(records)
    sel_idx = np.asarray(panel_order, dtype=np.int64)
    sel_genes = [str(var_names[i]) for i in sel_idx]

    return PanelResult(
        method="nsforest",
        selected_indices=sel_idx,
        selected_genes=sel_genes,
        scores=scores_df,
        runtime_s=time.perf_counter() - t0,
        extra={
            "cluster_medians": cluster_medians,
            "bes": bes,
            "gini_importance": gini_importance,
            "top_candidates": top_cands_per_k,
            "cluster_names": cluster_names,
            "beta": beta,
        },
    )


__all__ = [
    "comet_markers",
    "comet_pairwise_contingency",
    "nsforest_markers",
    "pack_bool_bitmasks_u64",
    "xlmhg_exact_pval",
]
