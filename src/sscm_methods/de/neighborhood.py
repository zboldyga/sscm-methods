"""Cluster-Free Overlapping Neighborhood & Continuous Manifold GP DE (`miloDE`, `Kompot`).

Implements:
- `milode`: Missarova et al. (2024) `miloDE` end-to-end on SSCM — Stage 1 `sscm.linalg.pca` +
  SNN-refined 2nd-order overlapping neighborhoods, Stage 2 compressed `rmatmul_sparse` `(nhood × sample)`
  count aggregation, and Stage 3 multi-threaded C11 batched `edgeR-QLF` quasi-likelihood F-test
  with TMM offsets, Cox-Reid APL NB dispersion, Smyth Empirical Bayes `squeezeVar`, and spatial
  overlap-weighted Benjamini-Hochberg FDR.
- `kompot_de`: Setty Lab `Kompot` continuous manifold Gaussian Process DE with zero-copy lazy
  `pm.X_norm[cond_c].T @ K_NL_c` landmark projection, Matern-5/2 inducing-point GP Cholesky,
  multi-sample C11 Woodbury empirical replicate covariance, and Satterthwaite chi-square p-values.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
import scipy.spatial
import scipy.stats
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust, prepare_matrix


def _get_c_mod():
    return load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")


def _unwrap_sscm_to_raw(X: sscm.SSCMMatrix) -> sscm.SSCMMatrix:
    """Recover zero-copy raw `int32` count `SSCMMatrix` view from any lazy/multi/transposed `SSCMMatrix`."""
    if X.is_raw and X.dtype == np.dtype(np.int32):
        return X
    raw_pipe = sscm.SSCMMatrix(X._store, dtype=np.int32)._pipe
    if X._multi is not None:
        m = X._multi
        r_idx = np.empty(len(m.pipe_of_row), dtype=np.int64)
        for st_r, out_r in zip(m.formula_store_rows, m.formula_out_rows, strict=False):
            r_idx[out_r] = st_r
        r_idx.setflags(write=False)
    else:
        r_idx = X._row_idx
    return sscm.SSCMMatrix._from_parts(
        X._store,
        raw_pipe,
        row_idx=r_idx,
        col_idx=X._col_idx,
        transposed=X._T,
    )


def _prepare_count_matrix(data: Any, *, layer: str | None = None) -> PreparedMatrix:
    """Wrap `prepare_matrix` while unwrapping lazy `SSCMMatrix` views and re-orienting transposed views."""
    if isinstance(data, sscm.SSCMMatrix) and (not data.is_raw or data.dtype != np.dtype(np.int32)):
        data = _unwrap_sscm_to_raw(data)
    pm = prepare_matrix(data, layer=layer)
    need_rebuild = False
    X_raw = pm.X_raw
    if not X_raw.is_raw or X_raw.dtype != np.dtype(np.int32):
        X_raw = _unwrap_sscm_to_raw(X_raw)
        need_rebuild = True
    if X_raw._T:
        try:
            X_raw = sscm.SSCMMatrix(X_raw.tocsr(), dtype=np.int32)
            need_rebuild = True
        except sscm.MemoryLimitError:
            pass
    if need_rebuild:
        pm2 = prepare_matrix(X_raw, target_sum=pm.target_sum)
        pm2.obs = pm.obs
        pm2.obs_names = pm.obs_names
        pm2.var_names = pm.var_names
        return pm2
    return pm


def _sort_levels(vals: Sequence[Any] | np.ndarray) -> list[Any]:
    try:
        return sorted(vals)
    except TypeError:
        return sorted(vals, key=lambda x: str(x))


def _extract_obs_vector(val: Any, pm: PreparedMatrix, name: str) -> np.ndarray:
    if isinstance(val, str):
        if pm.obs is None or val not in pm.obs.columns:
            raise ValueError(f"{name} column {val!r} not found in data.obs")
        arr = np.asarray(pm.obs[val])
    else:
        arr = np.asarray(val)
    if arr.ndim != 1 or len(arr) != pm.n_obs:
        raise ValueError(f"{name} must be a 1D vector of length n_obs={pm.n_obs}, got shape={arr.shape}")
    return arr


def _weighted_bh_adjust(pvals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Genovese, Roeder & Wasserman (2006) weighted Benjamini-Hochberg FDR adjustment."""
    p = np.asarray(pvals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    out = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(w) & (w > 0.0)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(p[valid], 0.0, 1.0)
    wv = w[valid]
    # Normalize weights to have mean 1.0 across valid hypotheses
    w_norm = wv * (float(m) / float(wv.sum()))
    p_eff = np.clip(pv / w_norm, 0.0, 1.0)
    order = np.argsort(p_eff, kind="mergesort")
    ranked = p_eff[order]
    q = ranked * (float(m) / np.arange(1, m + 1, dtype=np.float64))
    q = np.minimum.accumulate(q[::-1])[::-1]
    np.clip(q, 0.0, 1.0, out=q)
    inv = np.empty(m, dtype=np.intp)
    inv[order] = np.arange(m, dtype=np.intp)
    out[valid] = q[inv]
    return out


def _knn_indices(latent: np.ndarray, k: int, n_threads: int) -> np.ndarray:
    """Compute `(N, k_eff)` nearest neighbor indices (including self) via BLAS distances or cKDTree."""
    N = latent.shape[0]
    k_eff = min(max(int(k) + 1, 2), N)
    Z = np.ascontiguousarray(latent, dtype=np.float32)
    if N <= 10240:
        norms = np.einsum("ij,ij->i", Z, Z)
        d2 = norms[:, None] + norms[None, :] - 2.0 * (Z @ Z.T)
        np.fill_diagonal(d2, -1.0)
        if k_eff < N:
            part = np.argpartition(d2, kth=k_eff - 1, axis=1)[:, :k_eff]
        else:
            part = np.broadcast_to(np.arange(N, dtype=np.int64), (N, N)).copy()
        row_i = np.arange(N)[:, None]
        sub_d = d2[row_i, part]
        ord_k = np.argsort(sub_d, axis=1)
        return part[row_i, ord_k].astype(np.int32)
    tree = scipy.spatial.cKDTree(Z)
    _, idx = tree.query(Z, k=k_eff, workers=max(1, int(n_threads)))
    return np.asarray(idx, dtype=np.int32).reshape(N, k_eff)


def _kmeans_pp_landmarks(latent: np.ndarray, n_select: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic k-means++ / farthest-probabilistic seeding for even manifold coverage."""
    N = latent.shape[0]
    L = min(max(1, int(n_select)), N)
    if L == N:
        return np.arange(N, dtype=np.int64)
    Z = np.ascontiguousarray(latent, dtype=np.float64)
    chosen = np.empty(L, dtype=np.int64)
    chosen[0] = int(rng.integers(0, N))
    min_d2 = np.sum((Z - Z[chosen[0]]) ** 2, axis=1)
    min_d2[chosen[0]] = 0.0

    for j in range(1, L):
        tot = float(min_d2.sum())
        if tot <= 1e-18:
            rem = np.setdiff1d(np.arange(N, dtype=np.int64), chosen[:j], assume_unique=False)
            chosen[j:] = rem[: L - j]
            break
        probs = min_d2 / tot
        pick = int(rng.choice(N, p=probs))
        chosen[j] = pick
        d2_new = np.sum((Z - Z[pick]) ** 2, axis=1)
        np.minimum(min_d2, d2_new, out=min_d2)
        min_d2[pick] = 0.0
    return np.sort(chosen)


def _build_refined_2nd_order_nhoods(
    latent: np.ndarray,
    *,
    k: int,
    prop: float,
    n_samples: int,
    min_cells_per_sample: int,
    seed: int,
    n_threads: int,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Construct Missarova et al. (2024) `miloDE` SNN-refined 2nd-order overlapping neighborhoods `H[N, M]`."""
    N = latent.shape[0]
    rng = np.random.default_rng(seed)
    knn = _knn_indices(latent, k=k, n_threads=n_threads)
    k_eff = knn.shape[1]

    # Symmetric binary kNN graph W_sym [N, N]
    rows = np.repeat(np.arange(N, dtype=np.int32), k_eff)
    cols = knn.ravel()
    W_dir = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    W_sym = ((W_dir + W_dir.T) > 0).astype(np.float32).tocsr()

    # Sample candidate index cells with k-means++ seeding + Milo triangle-density vertex refinement
    M_init = max(4, min(N, int(round(float(prop) * N))))
    cand = _kmeans_pp_landmarks(latent, M_init, rng)

    # Triangle density per node = sum of shared neighbors across incident edges
    W2_diag_cand = W_sym[cand] @ W_sym
    refined: list[int] = []
    for idx_m, c in enumerate(cand):
        nbrs = knn[c]
        # Score each 1-hop neighbor of c by shared neighbors with c
        scores = np.asarray(W2_diag_cand[idx_m, nbrs].todense()).ravel()
        best_v = int(nbrs[int(np.argmax(scores))])
        refined.append(best_v)
    centers = np.unique(np.asarray(refined, dtype=np.int32))
    M = len(centers)

    # 2nd-order SNN-ranked neighborhood expansion (~60..180 cells/nhood, bounded away from leaking clusters)
    target_sz = min(
        max(3 * int(k), n_samples * max(int(min_cells_per_sample), 2) * 3, 64),
        max(k_eff, min(200, max(N // 4, k_eff))),
    )
    S2 = (W_sym[centers] @ W_sym).tocsr()

    col_indptr = np.zeros(M + 1, dtype=np.int64)
    row_parts: list[np.ndarray] = []
    for m in range(M):
        c = centers[m]
        s0, s1 = int(S2.indptr[m]), int(S2.indptr[m + 1])
        cand_cells = S2.indices[s0:s1]
        cand_scores = S2.data[s0:s1].copy()
        # Guarantee all 1-hop neighbors of center c are included first
        hop1 = knn[c]
        in_hop1 = np.isin(cand_cells, hop1)
        cand_scores[in_hop1] += 1e6
        if len(cand_cells) > target_sz:
            top_idx = np.argpartition(-cand_scores, kth=target_sz - 1)[:target_sz]
            sel = np.sort(cand_cells[top_idx])
        else:
            sel = np.sort(cand_cells)
        row_parts.append(sel.astype(np.int32))
        col_indptr[m + 1] = col_indptr[m] + len(sel)

    all_rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
    H_csc = sp.csc_matrix(
        (np.ones(len(all_rows), dtype=np.float64), all_rows, col_indptr),
        shape=(N, M),
    )
    H_csc.sort_indices()
    return H_csc, centers


def _build_sample_design(
    sample_codes: np.ndarray,
    n_samples: int,
    condition_arr: np.ndarray,
    covariates: Any,
    pm: PreparedMatrix,
) -> tuple[np.ndarray, list[Any]]:
    """Construct sample-level design matrix `X_design[D, p]` (`col 0 = 1`, `col 1 = condition`)."""
    # Map condition per sample
    uniq_cond = pd.unique(pd.Series(condition_arr))
    if len(uniq_cond) < 2:
        raise ValueError(f"condition must have at least 2 distinct values, got {uniq_cond!r}")

    if len(uniq_cond) == 2:
        levels = _sort_levels(uniq_cond)
        cond_num_cell = (condition_arr == levels[1]).astype(np.float64)
    else:
        levels = list(uniq_cond)
        cond_num_cell = np.asarray(condition_arr, dtype=np.float64)

    sample_counts = np.maximum(np.bincount(sample_codes, minlength=n_samples), 1).astype(np.float64)
    cond_by_sample = np.bincount(sample_codes, weights=cond_num_cell, minlength=n_samples) / sample_counts

    cols: list[np.ndarray] = [np.ones(n_samples, dtype=np.float64), cond_by_sample]

    if covariates is not None:
        N = pm.n_obs
        if isinstance(covariates, str):
            if pm.obs is None or covariates not in pm.obs.columns:
                raise ValueError(f"Covariate {covariates!r} not found in data.obs")
            cov_df = pm.obs[[covariates]]
        elif (
            isinstance(covariates, Sequence)
            and not isinstance(covariates, np.ndarray)
            and len(covariates) > 0
            and all(isinstance(c, str) for c in covariates)
            and pm.obs is not None
            and all(c in pm.obs.columns for c in covariates)
        ):
            cov_df = pm.obs[list(covariates)]
        elif isinstance(covariates, pd.DataFrame):
            cov_df = covariates
        else:
            arr = np.asarray(covariates)
            if arr.ndim == 1:
                cov_df = pd.DataFrame({"cov0": arr})
            else:
                cov_df = pd.DataFrame(arr)

        if len(cov_df) == n_samples:
            for col in cov_df.columns:
                s = cov_df[col]
                if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s):
                    dum = pd.get_dummies(s.astype(str), drop_first=True, dtype=np.float64)
                    for j in range(dum.shape[1]):
                        cols.append(dum.iloc[:, j].to_numpy(dtype=np.float64))
                else:
                    cols.append(s.to_numpy(dtype=np.float64))
        elif len(cov_df) == N:
            for col in cov_df.columns:
                s = cov_df[col]
                if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s):
                    dum = pd.get_dummies(s.astype(str), drop_first=True, dtype=np.float64)
                    for j in range(dum.shape[1]):
                        v_cell = dum.iloc[:, j].to_numpy(dtype=np.float64)
                        cols.append(np.bincount(sample_codes, weights=v_cell, minlength=n_samples) / sample_counts)
                else:
                    v_cell = s.to_numpy(dtype=np.float64)
                    cols.append(np.bincount(sample_codes, weights=v_cell, minlength=n_samples) / sample_counts)
        else:
            raise ValueError(f"covariates length {len(cov_df)} matches neither n_obs={N} nor n_samples={n_samples}")

    # Standardize optional covariates (cols 2..) and drop collinear columns
    X_base = np.column_stack(cols[:2])
    if len(cols) > 2:
        extra_kept: list[np.ndarray] = []
        for c in cols[2:]:
            sd = float(np.std(c))
            if sd > 1e-8:
                c_std = (c - float(np.mean(c))) / sd
                cand = np.column_stack([X_base, *extra_kept, c_std])
                if np.linalg.matrix_rank(cand) == cand.shape[1] and cand.shape[1] < min(n_samples - 1, 16):
                    extra_kept.append(c_std)
        if extra_kept:
            X_base = np.column_stack([X_base, *extra_kept])

    return np.ascontiguousarray(X_base, dtype=np.float64), levels


def milode(
    data: Any,
    sample_ids: Any,
    condition: Any,
    *,
    covariates: Any = None,
    latent: np.ndarray | None = None,
    nhood_matrix: Any = None,
    k: int = 20,
    prop: float = 0.1,
    min_cells_per_sample: int = 3,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run Missarova et al. (2024) `miloDE` overlapping neighborhood multi-condition DE on SSCM.

    Executes:
    1. Stage 1: 30-PC `sscm.linalg.pca` (when `latent is None`) + SNN-refined 2nd-order overlapping
       kNN neighborhoods `H` (`[N, M]`).
    2. Stage 2: Overlapping `(nhood × sample)` count aggregation via compressed `X_raw.rmatmul_sparse`.
    3. Stage 3: Multi-threaded C11 batched `edgeR-QLF` quasi-likelihood F-test (TMM log-offsets +
       Cox-Reid APL NB dispersion + Smyth Empirical Bayes `squeezeVar`) + spatial overlap-weighted BH FDR.
    """
    t0 = time.perf_counter()
    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = _prepare_count_matrix(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars

        sample_raw = _extract_obs_vector(sample_ids, pm, "sample_ids")
        cond_raw = _extract_obs_vector(condition, pm, "condition")
        uniq_samples, sample_codes = np.unique(np.asarray(sample_raw, dtype=object), return_inverse=True)
        sample_codes = sample_codes.astype(np.int32)
        D = len(uniq_samples)
        if D < 3:
            raise ValueError(f"milode requires at least 3 biological samples/replicates, got {D}")

        X_design, cond_levels = _build_sample_design(sample_codes, D, cond_raw, covariates, pm)
        p = X_design.shape[1]

        # Stage 1: Neighborhood assignment H_csc [N, M]
        if nhood_matrix is not None:
            if isinstance(nhood_matrix, sscm.SSCMMatrix):
                H_csc = nhood_matrix.tocsc().astype(np.float64)
            elif sp.issparse(nhood_matrix):
                H_csc = sp.csc_matrix(nhood_matrix, dtype=np.float64)
            else:
                H_csc = sp.csc_matrix(np.asarray(nhood_matrix) > 0, dtype=np.float64)
            if H_csc.shape[0] != N:
                raise ValueError(f"nhood_matrix shape {H_csc.shape} incompatible with n_obs={N}")
            H_csc.sum_duplicates()
            H_csc.sort_indices()
            if H_csc.nnz > 0:
                H_csc.data[:] = 1.0
            centers = np.arange(H_csc.shape[1], dtype=np.int32)
        else:
            if latent is None:
                n_pcs = min(30, max(1, N - 1), max(1, G))
                pca_solver = "randomized" if pm.X_norm._T else "auto"
                lat_arr = sscm.linalg.pca(
                    pm.X_norm, n_components=n_pcs, svd_solver=pca_solver, random_state=seed
                ).X_pca
            else:
                lat_arr = np.asarray(latent, dtype=np.float64)
                if lat_arr.ndim != 2 or lat_arr.shape[0] != N:
                    raise ValueError(f"latent shape {lat_arr.shape} incompatible with n_obs={N}")
            H_csc, centers = _build_refined_2nd_order_nhoods(
                lat_arr,
                k=k,
                prop=prop,
                n_samples=D,
                min_cells_per_sample=min_cells_per_sample,
                seed=seed,
                n_threads=n_threads,
            )

        M = H_csc.shape[1]

        # Stage 2: Intersect H_csc [N, M] with sample_codes [N] -> active (nhood, sample) rows A_T_csr [K_agg, N]
        nhood_of_nz = np.repeat(np.arange(M, dtype=np.int32), np.diff(H_csc.indptr))
        rows_of_nz = H_csc.indices.astype(np.int32)
        ms_flat = nhood_of_nz.astype(np.int64) * D + sample_codes[rows_of_nz].astype(np.int64)
        ms_counts = np.bincount(ms_flat, minlength=M * D).reshape(M, D)

        active_mask_2d = ms_counts >= max(1, int(min_cells_per_sample))
        nhood_active_counts = active_mask_2d.sum(axis=1).astype(np.int32)
        nhood_ptr = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(nhood_active_counts, out=nhood_ptr[1:])
        K_agg = int(nhood_ptr[-1])

        ms_to_agg = np.full(M * D, -1, dtype=np.int32)
        active_flat_ids = np.flatnonzero(active_mask_2d.ravel())
        ms_to_agg[active_flat_ids] = np.arange(K_agg, dtype=np.int32)
        sample_of_row = np.ascontiguousarray((active_flat_ids % D).astype(np.int32), dtype=np.int32)

        agg_id_of_nz = ms_to_agg[ms_flat]
        keep_nz = agg_id_of_nz >= 0
        A_T_csr = sp.csr_matrix(
            (
                np.ones(int(keep_nz.sum()), dtype=np.float64),
                (agg_id_of_nz[keep_nz], rows_of_nz[keep_nz]),
            ),
            shape=(K_agg, N),
        )
        A_T_csr.sum_duplicates()
        A_T_csr.sort_indices()
        if A_T_csr.nnz > 0:
            A_T_csr.data[:] = 1.0

        P_agg = (
            np.ascontiguousarray(pm.X_raw.rmatmul_sparse(A_T_csr, dense=True, dtype=np.float64), dtype=np.float64)
            if K_agg > 0
            else np.zeros((0, G), dtype=np.float64)
        )

        # Stage 3: Multi-threaded C11 batched edgeR-QLF across all M neighborhoods x G genes
        lfc_2d = np.zeros((M, G), dtype=np.float64)
        fstat_2d = np.full((M, G), np.nan, dtype=np.float64)
        pval_2d = np.full((M, G), np.nan, dtype=np.float64)
        disp_m = np.full(M, np.nan, dtype=np.float64)
        d0_m = np.full(M, np.nan, dtype=np.float64)
        s02_m = np.full(M, np.nan, dtype=np.float64)

        if K_agg > 0 and M > 0:
            C = _get_c_mod()
            C.milode_edger_qlf(
                M,
                D,
                G,
                p,
                5.0,
                P_agg.ctypes.data,
                nhood_ptr.ctypes.data,
                sample_of_row.ctypes.data,
                X_design.ctypes.data,
                lfc_2d.ctypes.data,
                fstat_2d.ctypes.data,
                pval_2d.ctypes.data,
                disp_m.ctypes.data,
                d0_m.ctypes.data,
                s02_m.ctypes.data,
                int(n_threads),
            )

        # Milo / miloDE spatial graph-overlap weights: w_m = sum_{i in N_m} (1 / overlap_i)
        cell_overlap = np.asarray(H_csc.sum(axis=1)).ravel()
        inv_overlap = np.where(cell_overlap > 0.0, 1.0 / np.maximum(cell_overlap, 1.0), 0.0)
        nhood_weights = np.asarray(H_csc.T @ inv_overlap, dtype=np.float64).ravel()
        nhood_sizes = np.diff(H_csc.indptr).astype(np.int64)

        w_2d = np.broadcast_to(nhood_weights[:, None], (M, G))
        padj_global = _weighted_bh_adjust(pval_2d.ravel(), w_2d.ravel())

        # Per-gene spatial FDR across neighborhoods (miloDE's `pval_corrected_across_nhoods`)
        padj_across_nhoods = np.full((M, G), np.nan, dtype=np.float64)
        for g in range(G):
            padj_across_nhoods[:, g] = _weighted_bh_adjust(pval_2d[:, g], nhood_weights)

        df = pd.DataFrame({
            "nhood": np.repeat(np.arange(M, dtype=np.int32), G),
            "gene": np.tile(pm.var_names, M),
            "log2fc": lfc_2d.ravel(),
            "stat": fstat_2d.ravel(),
            "pval": pval_2d.ravel(),
            "padj": padj_global,
            "padj_nhood": padj_across_nhoods.ravel(),
            "nhood_size": np.repeat(nhood_sizes, G),
        })

        # Gene-level summary across neighborhoods (minimum spatial padj & peak neighborhood LFC)
        fin_p = np.isfinite(pval_2d)
        has_valid_g = np.any(fin_p, axis=0)
        pval_safe = np.where(fin_p, pval_2d, 2.0)
        min_pval_gene = np.where(has_valid_g, np.min(pval_safe, axis=0), np.nan)
        fin_q = np.isfinite(padj_across_nhoods)
        has_valid_q = np.any(fin_q, axis=0)
        min_padj_gene = np.where(has_valid_q, np.min(np.where(fin_q, padj_across_nhoods, 2.0), axis=0), np.nan)
        best_m_gene = np.where(has_valid_g, np.argmin(pval_safe, axis=0), 0)
        gene_summary = pd.DataFrame({
            "gene": pm.var_names,
            "best_nhood": best_m_gene,
            "peak_log2fc": lfc_2d[best_m_gene, np.arange(G)],
            "min_pval": min_pval_gene,
            "min_spatial_padj": min_padj_gene,
            "n_sig_nhoods": np.sum(padj_global.reshape(M, G) <= 0.05, axis=0),
        })

        return DEResult(
            method="milode",
            table=df,
            runtime_s=time.perf_counter() - t0,
            extra={
                "n_nhoods": M,
                "n_samples": D,
                "k_agg_groups": K_agg,
                "centers": centers,
                "nhood_matrix": H_csc,
                "nhood_sizes": nhood_sizes,
                "nhood_weights": nhood_weights,
                "nb_disp": disp_m,
                "eb_d0": d0_m,
                "eb_s02": s02_m,
                "condition_levels": cond_levels,
                "gene_summary": gene_summary,
            },
        )
    finally:
        sscm.set_num_threads(prev_nt)


def _matern52_kernel(X1: np.ndarray, X2: np.ndarray, lengthscale: float) -> np.ndarray:
    """Evaluate Matern-5/2 covariance matrix `[len(X1), len(X2)]`."""
    d2 = scipy.spatial.distance.cdist(X1, X2, metric="sqeuclidean")
    np.maximum(d2, 0.0, out=d2)
    r = np.sqrt(d2) * (np.sqrt(5.0) / max(float(lengthscale), 1e-8))
    return (1.0 + r + (1.0 / 3.0) * (r * r)) * np.exp(-r)


def kompot_de(
    data: Any,
    condition: Any,
    *,
    latent: np.ndarray | None = None,
    sample_ids: Any = None,
    n_landmarks: int = 256,
    ls_factor: float = 1.0,
    sigma_n: float = 0.1,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run Setty Lab `Kompot` continuous manifold Gaussian Process DE on SSCM.

    Projects log-normalized expression lazily via `pm.X_norm[cond_c].T @ K_NL_c` (`0 B` normalized
    matrix materialization), solves Matern-5/2 inducing-point GP posteriors via Cholesky, supports
    both homoscedastic GP covariance and multi-sample C11 Woodbury empirical replicate variance `V_g`,
    and computes Satterthwaite chi-square calibrated manifold Mahalanobis p-values.
    """
    t0 = time.perf_counter()
    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = _prepare_count_matrix(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars

        cond_raw = _extract_obs_vector(condition, pm, "condition")
        uniq_cond = _sort_levels(pd.unique(pd.Series(cond_raw)))
        if len(uniq_cond) != 2:
            raise ValueError(f"kompot_de expects exactly 2 conditions, got {uniq_cond!r}")
        cond_A_val, cond_B_val = uniq_cond[0], uniq_cond[1]
        rows_A = np.flatnonzero(cond_raw == cond_A_val).astype(np.int64)
        rows_B = np.flatnonzero(cond_raw == cond_B_val).astype(np.int64)
        N_A, N_B = len(rows_A), len(rows_B)
        if N_A < 2 or N_B < 2:
            raise ValueError(f"kompot_de requires >= 2 cells per condition, got N_A={N_A}, N_B={N_B}")

        # 1. Latent embedding (sscm.linalg.pca if latent is None)
        if latent is None:
            n_pcs = min(20, max(1, N - 1), max(1, G))
            pca_solver = "randomized" if pm.X_norm._T else "auto"
            Z_lat = np.asarray(
                sscm.linalg.pca(pm.X_norm, n_components=n_pcs, svd_solver=pca_solver, random_state=seed).X_pca,
                dtype=np.float64,
            )
        else:
            Z_lat = np.asarray(latent, dtype=np.float64)
            if Z_lat.ndim != 2 or Z_lat.shape[0] != N:
                raise ValueError(f"latent shape {Z_lat.shape} incompatible with n_obs={N}")

        rng = np.random.default_rng(seed)
        L = min(max(8, int(n_landmarks)), N)
        lm_idx = _kmeans_pp_landmarks(Z_lat, L, rng)
        X_L = Z_lat[lm_idx]

        # Characteristic manifold lengthscale from median k-th landmark distance
        d_ll = scipy.spatial.distance.cdist(X_L, X_L, metric="euclidean")
        k_ls = min(max(3, L // 16), L - 1)
        kth_d = np.partition(d_ll, kth=k_ls, axis=1)[:, k_ls]
        base_ls = max(float(np.median(kth_d)) * 1.5, 1e-4) * float(ls_factor)

        K_LL = _matern52_kernel(X_L, X_L, base_ls)
        K_LL[np.diag_indices(L)] += 1e-6
        K_NL_A = np.ascontiguousarray(_matern52_kernel(Z_lat[rows_A], X_L, base_ls), dtype=np.float64)
        K_NL_B = np.ascontiguousarray(_matern52_kernel(Z_lat[rows_B], X_L, base_ls), dtype=np.float64)

        # 2. Zero-copy lazy SSCM projections: pm.X_norm[cond_c].T @ K_NL_c (0 B dense X_norm allocation!)
        X_norm_A = pm.X_norm[rows_A]
        X_norm_B = pm.X_norm[rows_B]
        mean_A, var_A = X_norm_A.mean_var(axis=0, correction=0)
        mean_B, var_B = X_norm_B.mean_var(axis=0, correction=0)
        mean_A = np.asarray(mean_A, dtype=np.float64).ravel()
        var_A = np.asarray(var_A, dtype=np.float64).ravel()
        mean_B = np.asarray(mean_B, dtype=np.float64).ravel()
        var_B = np.asarray(var_B, dtype=np.float64).ravel()

        m0 = (N_A * mean_A + N_B * mean_B) / float(N_A + N_B)
        ss_tot_A = float(N_A) * (var_A + (mean_A - m0) ** 2)
        ss_tot_B = float(N_B) * (var_B + (mean_B - m0) ** 2)

        # Lazy transposed SpMM directly on SSCM pipeline!
        P_A_raw = np.asarray(X_norm_A.T @ K_NL_A, dtype=np.float64)  # [G, L]
        P_B_raw = np.asarray(X_norm_B.T @ K_NL_B, dtype=np.float64)  # [G, L]
        P_A = P_A_raw - np.outer(m0, K_NL_A.sum(axis=0))
        P_B = P_B_raw - np.outer(m0, K_NL_B.sum(axis=0))

        # 3. Inducing-point GP posterior means & exact manifold residual variance tau2_g
        lam = max(float(sigma_n) ** 2, 1e-4) * max(1.0, 0.25 * float(N_A + N_B) / float(L))
        G_A = K_NL_A.T @ K_NL_A
        G_B = K_NL_B.T @ K_NL_B
        iso_A = max(0.005 * float(np.trace(G_A)) / float(L), 1e-4)
        iso_B = max(0.005 * float(np.trace(G_B)) / float(L), 1e-4)
        M_A = lam * K_LL + G_A + iso_A * np.eye(L, dtype=np.float64)
        M_B = lam * K_LL + G_B + iso_B * np.eye(L, dtype=np.float64)

        cho_A = scipy.linalg.cho_factor(M_A, lower=False, check_finite=False)
        cho_B = scipy.linalg.cho_factor(M_B, lower=False, check_finite=False)

        Z_A = scipy.linalg.cho_solve(cho_A, P_A.T, check_finite=False)  # [L, G]
        Z_B = scipy.linalg.cho_solve(cho_B, P_B.T, check_finite=False)  # [L, G]

        mu_L_A = K_LL @ Z_A + m0[None, :]  # [L, G]
        mu_L_B = K_LL @ Z_B + m0[None, :]  # [L, G]
        Delta_L = K_LL @ (Z_B - Z_A)       # [L, G]

        # Exact residual sum-of-squares ||(Y_c - m0) - K_NL_c @ Z_c||_2^2 in O(L^2 + L*G) with 0 B densification!
        rss_A = ss_tot_A - 2.0 * np.einsum("lg,gl->g", Z_A, P_A) + np.einsum("lg,lg->g", Z_A, G_A @ Z_A)
        rss_B = ss_tot_B - 2.0 * np.einsum("lg,gl->g", Z_B, P_B) + np.einsum("lg,lg->g", Z_B, G_B @ Z_B)
        df_A = float(np.trace(scipy.linalg.cho_solve(cho_A, G_A, check_finite=False)))
        df_B = float(np.trace(scipy.linalg.cho_solve(cho_B, G_B, check_finite=False)))
        df_res = max(float(N_A + N_B) - df_A - df_B - 1.0, 1.0)
        tau2_raw = np.maximum(rss_A + rss_B, 0.0) / df_res

        # Mild EB floor on ultra-sparse genes so near-zero genes never divide by 0
        pos_tau = tau2_raw[tau2_raw > 1e-6]
        tau2_prior = float(np.median(pos_tau)) * 0.1 if len(pos_tau) > 0 else 1e-4
        df_prior = 4.0
        tau2 = (df_res * tau2_raw + df_prior * tau2_prior) / (df_res + df_prior)
        tau2 = np.maximum(tau2, 1e-8)

        # 4. Null GP sampling covariance C_Delta = K_LL (M_A^{-1} G_A M_A^{-1} + M_B^{-1} G_B M_B^{-1}) K_LL
        H_A = scipy.linalg.cho_solve(cho_A, G_A, check_finite=False)
        C_ZA = scipy.linalg.cho_solve(cho_A, H_A.T, check_finite=False)
        H_B = scipy.linalg.cho_solve(cho_B, G_B, check_finite=False)
        C_ZB = scipy.linalg.cho_solve(cho_B, H_B.T, check_finite=False)
        C_Delta = K_LL @ (C_ZA + C_ZB) @ K_LL
        C_Delta = 0.5 * (C_Delta + C_Delta.T)

        reg_scale = max(0.02 * float(np.trace(C_Delta)) / float(L), 1e-8)
        Sigma_L = C_Delta + reg_scale * np.eye(L, dtype=np.float64)
        R_L = scipy.linalg.cholesky(Sigma_L, lower=False, check_finite=False)
        # Whitened landmark shift: Delta_tilde = R_L^{-T} Delta_L [L, G]
        Delta_tilde = scipy.linalg.solve_triangular(R_L, Delta_L, trans="T", lower=False, check_finite=False)

        # Whitened null eigenvalues nu_l = eigvalsh(R_L^{-T} C_Delta R_L^{-1})
        W_null = scipy.linalg.solve_triangular(R_L, C_Delta, trans="T", lower=False, check_finite=False)
        W_null = scipy.linalg.solve_triangular(R_L, W_null.T, trans="T", lower=False, check_finite=False)
        W_null = 0.5 * (W_null + W_null.T)
        nu = np.maximum(scipy.linalg.eigvalsh(W_null), 0.0)
        sum_nu = max(float(np.sum(nu)), 1e-12)
        sum_nu2 = max(float(np.sum(nu * nu)), 1e-18)
        c_satt = sum_nu2 / sum_nu
        df_satt = float(np.clip((sum_nu * sum_nu) / sum_nu2, 1.0, float(L)))
        valid_gene = (mean_A + mean_B) > 0.0
        dfn_per_gene: np.ndarray | None = None
        dfd_per_gene: np.ndarray | None = None

        if sample_ids is None:
            mahal = np.maximum(np.sum(Delta_tilde * Delta_tilde, axis=0) / tau2, 0.0)
            pvals = scipy.stats.chi2.sf(mahal / c_satt, df=df_satt)
        else:
            # Multi-sample empirical replicate covariance V_g = U_g U_g^T solved via C11 Woodbury!
            samp_raw = _extract_obs_vector(sample_ids, pm, "sample_ids")
            uniq_s = pd.unique(pd.Series(samp_raw))
            s_A_list: list[np.ndarray] = []
            s_B_list: list[np.ndarray] = []
            C_cell_A = np.zeros((L, L), dtype=np.float64)
            C_cell_B = np.zeros((L, L), dtype=np.float64)
            rss_within = np.zeros(G, dtype=np.float64)
            df_within = 0.0
            ones_LL = np.ones((L, L), dtype=np.float64)

            for sv in uniq_s:
                for r_s, s_list, C_acc in (
                    (np.flatnonzero((samp_raw == sv) & (cond_raw == cond_A_val)).astype(np.int64), s_A_list, C_cell_A),
                    (np.flatnonzero((samp_raw == sv) & (cond_raw == cond_B_val)).astype(np.int64), s_B_list, C_cell_B),
                ):
                    ns = len(r_s)
                    if ns >= 2:
                        ms_s, vs_s = pm.X_norm[r_s].mean_var(axis=0, correction=0)
                        ms_s = np.asarray(ms_s, dtype=np.float64).ravel()
                        vs_s = np.asarray(vs_s, dtype=np.float64).ravel()
                        K_s = np.ascontiguousarray(_matern52_kernel(Z_lat[r_s], X_L, base_ls), dtype=np.float64)
                        ks_sum = K_s.sum(axis=0)
                        P_sc = np.asarray(pm.X_norm[r_s].T @ K_s, dtype=np.float64) - np.outer(ms_s, ks_sum)
                        Gs = K_s.T @ K_s
                        lam_s = max(float(sigma_n) ** 2, 1e-4) * max(0.2, 0.25 * float(ns) / float(L))
                        iso_s = max(0.005 * float(np.trace(Gs)) / float(L), 1e-4)
                        M_s = lam_s * K_LL + Gs + iso_s * np.eye(L, dtype=np.float64)
                        cho_s = scipy.linalg.cho_factor(M_s, lower=False, check_finite=False)
                        Z_sc = scipy.linalg.cho_solve(cho_s, P_sc.T, check_finite=False)
                        # Sample curve centered at ms_s + smooth GP residual prevents Runge boundary shrinkage
                        s_list.append((ms_s - m0)[None, :] + (K_LL @ Z_sc))
                        Gs_c = Gs - np.outer(ks_sum, ks_sum) / float(ns)
                        Hs_c = scipy.linalg.cho_solve(cho_s, Gs_c, check_finite=False)
                        C_acc += (K_LL @ scipy.linalg.cho_solve(cho_s, Hs_c.T, check_finite=False) @ K_LL) + (
                            1.0 / float(ns)
                        ) * ones_LL
                        rss_s = (
                            float(ns) * vs_s
                            - 2.0 * np.einsum("lg,gl->g", Z_sc, P_sc)
                            + np.einsum("lg,lg->g", Z_sc, Gs_c @ Z_sc)
                        )
                        rss_within += np.maximum(rss_s, 0.0)
                        df_within += max(float(ns) - float(np.trace(Hs_c)) - 1.0, 0.5)

            D_A, D_B = len(s_A_list), len(s_B_list)
            if D_A >= 2 and D_B >= 2:
                # Within-donor manifold residual variance (uncontaminated by between-donor batch shifts!)
                tau2_w_raw = rss_within / max(df_within, 1.0)
                pos_tw = tau2_w_raw[tau2_w_raw > 1e-6]
                tw_prior = float(np.median(pos_tw)) * 0.1 if len(pos_tw) > 0 else 1e-4
                tau2_w = np.maximum((df_within * tau2_w_raw + 4.0 * tw_prior) / (df_within + 4.0), 1e-8)

                arr_A = np.stack(s_A_list, axis=0)  # [D_A, L, G]
                arr_B = np.stack(s_B_list, axis=0)  # [D_B, L, G]
                mean_f_A = arr_A.mean(axis=0)       # [L, G]
                mean_f_B = arr_B.mean(axis=0)       # [L, G]
                mu_L_A = mean_f_A + m0[None, :]
                mu_L_B = mean_f_B + m0[None, :]
                Delta_L = mean_f_B - mean_f_A

                C_Delta_rep = C_cell_A / float(D_A * D_A) + C_cell_B / float(D_B * D_B)
                C_Delta_rep = 0.5 * (C_Delta_rep + C_Delta_rep.T)
                reg_rep = max(0.02 * float(np.trace(C_Delta_rep)) / float(L), 1e-8)
                Sigma_rep = C_Delta_rep + reg_rep * np.eye(L, dtype=np.float64)
                R_rep = scipy.linalg.cholesky(Sigma_rep, lower=False, check_finite=False)
                Delta_tilde = scipy.linalg.solve_triangular(
                    R_rep, Delta_L, trans="T", lower=False, check_finite=False
                )

                W_null_rep = scipy.linalg.solve_triangular(
                    R_rep, C_Delta_rep, trans="T", lower=False, check_finite=False
                )
                W_null_rep = scipy.linalg.solve_triangular(
                    R_rep, W_null_rep.T, trans="T", lower=False, check_finite=False
                )
                W_null_rep = 0.5 * (W_null_rep + W_null_rep.T)
                nu_rep = np.maximum(scipy.linalg.eigvalsh(W_null_rep), 0.0)
                sum_nu_rep = max(float(np.sum(nu_rep)), 1e-12)
                sum_nu2_rep = max(float(np.sum(nu_rep * nu_rep)), 1e-18)
                c_cell = sum_nu2_rep / sum_nu_rep
                df_cell = float(np.clip((sum_nu_rep * sum_nu_rep) / sum_nu2_rep, 1.0, float(L)))

                res_A = (arr_A - mean_f_A[None, :, :]) / np.sqrt(float(D_A * (D_A - 1)))
                res_B = (arr_B - mean_f_B[None, :, :]) / np.sqrt(float(D_B * (D_B - 1)))
                U_all = np.concatenate([res_A, res_B], axis=0)  # [D_rep, L, G]
                D_rep = U_all.shape[0]
                m_df = float(max(D_A + D_B - 2, 2))

                # Box (1954) unwhitened curve effective rank r_box & donor variance fraction donor_frac_u
                U_unw = U_all.transpose(2, 0, 1)  # [G, D_rep, L]
                tr_u = np.maximum(np.einsum("gdl,gdl->g", U_unw, U_unw), 1e-16)
                if D_rep <= L:
                    gr_u = np.einsum("gdl,gel->gde", U_unw, U_unw)
                    frob2_u = np.maximum(np.einsum("gde,gde->g", gr_u, gr_u), 1e-32)
                else:
                    gr_u = np.einsum("gdl,gdk->glk", U_unw, U_unw)
                    frob2_u = np.maximum(np.einsum("glk,glk->g", gr_u, gr_u), 1e-32)
                r_box = np.clip((tr_u * tr_u) / frob2_u, 1.0, min(m_df, float(L)))

                tr_cell_u = np.maximum(tau2_w * max(float(np.trace(C_Delta_rep)), 1e-12), 1e-16)
                ratio_u = tr_u / tr_cell_u
                d0_eb = 4.0
                med_u = max(float(np.median(ratio_u[valid_gene])) if np.any(valid_gene) else 1.0, 1.0)
                ratio_u_eb = np.maximum((m_df * ratio_u + d0_eb * med_u) / (m_df + d0_eb), 0.5 * med_u)
                donor_frac_u = np.clip((ratio_u_eb - 1.0) / np.maximum(ratio_u_eb, 1.0), 0.0, 1.0)

                # Whiten each sample residual slice by R_rep^{-T}
                U_flat = U_all.transpose(1, 0, 2).reshape(L, D_rep * G)
                Ut_flat = scipy.linalg.solve_triangular(
                    R_rep, U_flat, trans="T", lower=False, check_finite=False
                )  # [L, D_rep * G]
                Ut_gdl = np.ascontiguousarray(
                    Ut_flat.reshape(L, D_rep, G).transpose(2, 1, 0), dtype=np.float64
                )  # [G, D_rep, L]

                tr_rep = np.maximum(np.einsum("gdl,gdl->g", Ut_gdl, Ut_gdl), 1e-16)
                if D_rep <= L:
                    gram_rep = np.einsum("gdl,gel->gde", Ut_gdl, Ut_gdl)
                    frob2_rep = np.maximum(np.einsum("gde,gde->g", gram_rep, gram_rep), 1e-32)
                else:
                    gram_rep = np.einsum("gdl,gdk->glk", Ut_gdl, Ut_gdl)
                    frob2_rep = np.maximum(np.einsum("glk,glk->g", gram_rep, gram_rep), 1e-32)
                r_samp = np.clip((tr_rep * tr_rep) / frob2_rep, 1.0, min(m_df, float(L)))

                tr_cell = np.maximum(tau2_w * sum_nu_rep, 1e-16)
                raw_ratio = tr_rep / tr_cell
                med_ratio = max(float(np.median(raw_ratio[valid_gene])) if np.any(valid_gene) else 1.0, 1.0)
                ratio_eb = np.maximum((m_df * raw_ratio + d0_eb * med_ratio) / (m_df + d0_eb), 0.5 * med_ratio)

                tr_rep_mod = np.maximum(tr_rep, ratio_eb * tr_cell)
                excess_tr = np.maximum(tr_rep_mod - tr_cell, 0.0)
                w_ut = 0.5 * donor_frac_u
                t2_woodbury = np.ascontiguousarray(
                    np.maximum(tau2_w + (1.0 - w_ut) * (excess_tr / r_samp), 1e-10), dtype=np.float64
                )
                Ut_scaled = np.ascontiguousarray(Ut_gdl * np.sqrt(w_ut)[:, None, None], dtype=np.float64)
                Dt_gl = np.ascontiguousarray(Delta_tilde.T, dtype=np.float64)  # [G, L]
                mahal = np.zeros(G, dtype=np.float64)

                C = _get_c_mod()
                C.kompot_mahalanobis_woodbury(
                    G,
                    L,
                    D_rep,
                    Dt_gl.ctypes.data,
                    Ut_scaled.ctypes.data,
                    t2_woodbury.ctypes.data,
                    mahal.ctypes.data,
                    int(n_threads),
                )
                np.maximum(mahal, 0.0, out=mahal)

                dfn_eff = np.clip((1.0 - donor_frac_u) * df_cell + donor_frac_u * r_box, 1.0, float(L))
                scale_eff = (1.0 - donor_frac_u) * c_cell + donor_frac_u * (r_samp / np.maximum(r_box, 1.0))
                dfd_eff = np.where(
                    donor_frac_u > 0.05,
                    (m_df + d0_eb) * r_box / np.maximum(donor_frac_u, 0.05),
                    1e6,
                )
                pvals = scipy.stats.f.sf(mahal / np.maximum(dfn_eff * scale_eff, 1e-12), dfn=dfn_eff, dfd=dfd_eff)

                df_satt = float(np.clip(np.median(dfn_eff[valid_gene]) if np.any(valid_gene) else df_cell, 1.0, float(L)))
                c_satt = float(np.median(scale_eff[valid_gene]) if np.any(valid_gene) else c_cell)
                dfn_per_gene = dfn_eff
                dfd_per_gene = dfd_eff
            else:
                mahal = np.maximum(np.sum(Delta_tilde * Delta_tilde, axis=0) / tau2, 0.0)
                pvals = scipy.stats.chi2.sf(mahal / c_satt, df=df_satt)

        # Density-weighted mean landmark LFC & signed peak landmark LFC (in log2 units)
        inv_ln2 = 1.0 / np.log(2.0)
        lm_density = K_NL_A.sum(axis=0) + K_NL_B.sum(axis=0)
        lm_weights = lm_density / max(float(lm_density.sum()), 1e-12)
        mean_lfc = (lm_weights @ Delta_L) * inv_ln2
        peak_idx = np.argmax(np.abs(Delta_L), axis=0)
        peak_lfc = Delta_L[peak_idx, np.arange(G)] * inv_ln2

        # Report `log2fc`: if a shift is localized with opposing signs, mean_lfc can cancel while peak_lfc captures it;
        # keep `log2fc` as mean_lfc when |mean_lfc| >= 0.25*|peak_lfc|, else peak_lfc, and store both columns!
        log2fc_col = np.where(np.abs(mean_lfc) >= 0.25 * np.abs(peak_lfc), mean_lfc, peak_lfc)

        mahal = np.where(valid_gene, np.maximum(mahal, 0.0), 0.0)
        pvals = np.where(valid_gene, np.clip(pvals, 1e-300, 1.0), np.nan)
        padj = bh_adjust(pvals)

        df = pd.DataFrame({
            "gene": pm.var_names,
            "log2fc": log2fc_col,
            "mean_log2fc": mean_lfc,
            "peak_log2fc": peak_lfc,
            "stat": mahal,
            "mahalanobis": mahal,
            "pval": pvals,
            "padj": padj,
        })
        extra_dict: dict[str, Any] = {
            "n_landmarks": L,
            "landmark_indices": lm_idx,
            "lengthscale": base_ls,
            "df_satterthwaite": df_satt,
            "scale_satterthwaite": c_satt,
            "landmark_lfc": Delta_L * inv_ln2,
            "mu_landmark_A": mu_L_A,
            "mu_landmark_B": mu_L_B,
            "condition_levels": [cond_A_val, cond_B_val],
        }
        if dfn_per_gene is not None:
            extra_dict["df_satterthwaite_per_gene"] = dfn_per_gene
        if dfd_per_gene is not None:
            extra_dict["dfd_replicate"] = dfd_per_gene

        return DEResult(
            method="kompot_de",
            table=df,
            runtime_s=time.perf_counter() - t0,
            extra=extra_dict,
        )
    finally:
        sscm.set_num_threads(prev_nt)
