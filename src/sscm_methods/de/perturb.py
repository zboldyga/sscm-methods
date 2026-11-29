"""Perturb-seq Conditional Resampling & Shared-Memory Count-GLM Screens (`SCEPTRE`, `RapidGLM`).

Implements:
- `sceptre_crt`: Barry et al. (2021, 2024) `SCEPTRE` (`v0.10+`) Negative Binomial conditional
  randomization score test with C11 `<64` digamma recurrence LUT, rank-$R$ smooth weight SVD
  factorization, 64-way `uint64_t` bitmask Bernoulli/stratified resampling, SSCM `want_mask` cis
  tile skipping, and 3-parameter Skew-Normal tail extrapolation.
- `rapid_glm_screen`: Shared-memory multi-threaded C11 covariate-projected count-GLM Wald/score +
  64-bit covariate-stratified permutation Perturb-seq screen.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
import scipy.special
import sscm
from sscm.linalg import _tile_grouped_col_slabs

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust, prepare_matrix

_NTC_TOKENS = frozenset({
    "ntc",
    "non-targeting",
    "nontargeting",
    "non_targeting",
    "ctrl",
    "control",
    "unperturbed",
    "negctrl",
    "negative_control",
    "none",
    "",
})


def _get_c_mod():
    return load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")


def _is_ntc_name(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return True
    s = str(val).strip().lower()
    return s in _NTC_TOKENS or s.startswith(("ntc_", "ntc-", "non-targeting", "nontargeting"))


def _parse_guides(
    guides: Any, pm: PreparedMatrix
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Normalize `guides` into `(D_csc[N, P], guide_names[P], ntc_idx[n_ntc])`."""
    N = pm.n_obs

    if isinstance(guides, str):
        if pm.obs is None or guides not in pm.obs.columns:
            raise ValueError(f"Guide column {guides!r} not found in data.obs")
        guides = pm.obs[guides]

    if isinstance(guides, sscm.SSCMMatrix):
        csc = guides.tocsc()
        if csc.shape[0] != N:
            raise ValueError(f"guides row count {csc.shape[0]} != n_obs {N}")
        csc = csc.copy()
        csc.sum_duplicates()
        csc.sort_indices()
        if csc.nnz > 0:
            keep = csc.data > 0
            if not np.all(keep):
                csc.data = csc.data.astype(np.int8) * keep.astype(np.int8)
                csc.eliminate_zeros()
            else:
                csc.data = np.ones(csc.nnz, dtype=np.int8)
        row_nnz = np.asarray(csc.getnnz(axis=1)).ravel()
        ntc_idx = np.flatnonzero(row_nnz == 0).astype(np.int32)
        g_names = np.array([f"guide_{j}" for j in range(csc.shape[1])], dtype=object)
        return csc, g_names, ntc_idx

    if isinstance(guides, pd.DataFrame):
        if len(guides) != N:
            raise ValueError(f"guides DataFrame length {len(guides)} != n_obs {N}")
        cols = list(guides.columns)
        ntc_cols = [i for i, c in enumerate(cols) if _is_ntc_name(c)]
        tgt_cols = [i for i, c in enumerate(cols) if not _is_ntc_name(c)]
        arr = np.asarray(guides.iloc[:, tgt_cols].to_numpy() > 0, dtype=np.int8)
        csc = sp.csc_matrix(arr)
        csc.sort_indices()
        if ntc_cols:
            ntc_mask = np.any(guides.iloc[:, ntc_cols].to_numpy() > 0, axis=1) & (
                np.asarray(csc.getnnz(axis=1)).ravel() == 0
            )
            ntc_idx = np.flatnonzero(ntc_mask).astype(np.int32)
        else:
            ntc_idx = np.flatnonzero(np.asarray(csc.getnnz(axis=1)).ravel() == 0).astype(np.int32)
        g_names = np.array([str(cols[i]) for i in tgt_cols], dtype=object)
        return csc, g_names, ntc_idx

    if sp.issparse(guides):
        csc = sp.csc_matrix(guides)
        if csc.shape[0] != N:
            raise ValueError(f"guides shape {csc.shape} incompatible with n_obs {N}")
        csc = csc.copy()
        csc.sum_duplicates()
        csc.sort_indices()
        if csc.nnz > 0:
            csc.data = (csc.data > 0).astype(np.int8)
            csc.eliminate_zeros()
        row_nnz = np.asarray(csc.getnnz(axis=1)).ravel()
        ntc_idx = np.flatnonzero(row_nnz == 0).astype(np.int32)
        g_names = np.array([f"guide_{j}" for j in range(csc.shape[1])], dtype=object)
        return csc, g_names, ntc_idx

    arr = np.asarray(guides)
    if arr.ndim == 1:
        if len(arr) != N:
            raise ValueError(f"1D guides length {len(arr)} != n_obs {N}")
        is_ntc = np.array([_is_ntc_name(v) for v in arr], dtype=bool)
        ntc_idx = np.flatnonzero(is_ntc).astype(np.int32)
        tgt_rows = np.flatnonzero(~is_ntc)
        if len(tgt_rows) == 0:
            raise ValueError("No non-control targeting guides found in 1D guides vector")
        tgt_vals = np.array([str(arr[i]) for i in tgt_rows], dtype=object)
        uniq_guides, inv = np.unique(tgt_vals, return_inverse=True)
        P = len(uniq_guides)
        csc = sp.csc_matrix(
            (np.ones(len(tgt_rows), dtype=np.int8), (tgt_rows.astype(np.int32), inv.astype(np.int32))),
            shape=(N, P),
        )
        csc.sort_indices()
        return csc, uniq_guides, ntc_idx

    if arr.ndim == 2:
        if arr.shape[0] != N:
            raise ValueError(f"2D guides shape {arr.shape} != n_obs {N}")
        bin_arr = (arr > 0).astype(np.int8)
        csc = sp.csc_matrix(bin_arr)
        csc.sort_indices()
        ntc_idx = np.flatnonzero(bin_arr.sum(axis=1) == 0).astype(np.int32)
        g_names = np.array([f"guide_{j}" for j in range(arr.shape[1])], dtype=object)
        return csc, g_names, ntc_idx

    raise ValueError(f"Unsupported guides input of type {type(guides)!r}")


def _encode_covariate_df(df: pd.DataFrame) -> np.ndarray:
    parts: list[np.ndarray] = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s):
            dummies = pd.get_dummies(s.astype(str), drop_first=True, dtype=np.float64)
            if dummies.shape[1] > 0:
                parts.append(dummies.to_numpy(dtype=np.float64))
        else:
            v = s.to_numpy(dtype=np.float64, copy=True)
            parts.append(v.reshape(-1, 1))
    if not parts:
        return np.empty((len(df), 0), dtype=np.float64)
    return np.hstack(parts)


def _build_perturb_covariates(pm: PreparedMatrix, covariates: Any) -> np.ndarray:
    """Build full-rank standardized covariate matrix `Z[N, p]` (`col 0 = 1.0`)."""
    N = pm.n_obs
    cols: list[np.ndarray] = [
        np.log1p(np.maximum(pm.lib_sizes, 0.0)),
        np.log1p(np.maximum(pm.cell_nnz.astype(np.float64), 0.0)),
    ]

    if covariates is not None:
        if isinstance(covariates, str):
            if pm.obs is None or covariates not in pm.obs.columns:
                raise ValueError(f"Covariate {covariates!r} not found in data.obs")
            extra = _encode_covariate_df(pm.obs[[covariates]])
        elif (
            isinstance(covariates, Sequence)
            and not isinstance(covariates, np.ndarray)
            and len(covariates) > 0
            and all(isinstance(c, str) for c in covariates)
            and pm.obs is not None
            and all(c in pm.obs.columns for c in covariates)
        ):
            extra = _encode_covariate_df(pm.obs[list(covariates)])
        elif isinstance(covariates, pd.DataFrame):
            if len(covariates) != N:
                raise ValueError(f"covariates DataFrame length {len(covariates)} != n_obs {N}")
            extra = _encode_covariate_df(covariates)
        elif isinstance(covariates, pd.Series):
            extra = _encode_covariate_df(covariates.to_frame())
        else:
            arr = np.asarray(covariates)
            if arr.ndim == 1:
                if len(arr) != N:
                    raise ValueError(f"1D covariates length {len(arr)} != n_obs {N}")
                if arr.dtype.kind in ("U", "S", "O"):
                    extra = _encode_covariate_df(pd.DataFrame({"cov": arr}))
                else:
                    extra = arr.astype(np.float64).reshape(N, 1)
            elif arr.ndim == 2:
                if arr.shape[0] != N:
                    raise ValueError(f"2D covariates shape {arr.shape} != n_obs {N}")
                extra = arr.astype(np.float64)
            else:
                raise ValueError(f"Unsupported covariates ndim={arr.ndim}")
        if extra.shape[1] > 0:
            for j in range(extra.shape[1]):
                cols.append(extra[:, j])

    # Standardize non-constant candidate columns and keep linearly independent subset via pivoted QR
    cand_std: list[np.ndarray] = []
    for c in cols:
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        sd = float(np.std(c))
        if sd > 1e-8:
            cand_std.append((c - float(np.mean(c))) / sd)

    Z_full = np.column_stack([np.ones(N, dtype=np.float64), *cand_std]) if cand_std else np.ones((N, 1), dtype=np.float64)
    if Z_full.shape[1] > 1:
        # Project candidate columns orthogonal to intercept to select independent columns cleanly
        C_sub = Z_full[:, 1:]
        _, R_qr, piv = scipy.linalg.qr(C_sub, mode="economic", pivoting=True)
        diag_r = np.abs(np.diag(R_qr))
        tol = 1e-6 * np.sqrt(float(N))
        keep_rank = int(np.sum(diag_r > tol))
        if keep_rank == 0:
            Z_out = np.ones((N, 1), dtype=np.float64)
        else:
            sel = np.sort(piv[: min(keep_rank, 31)])
            Z_out = np.column_stack([np.ones(N, dtype=np.float64), C_sub[:, sel]])
    else:
        Z_out = Z_full
    return np.ascontiguousarray(Z_out, dtype=np.float64)


def _normalize_cis_pairs(
    cis_pairs: Any, guide_names: np.ndarray, var_names: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `cis_pairs` into `(pair_guide_idx[K], pair_gene_idx[K])`."""
    g_map = {str(name): idx for idx, name in enumerate(guide_names)}
    v_map = {str(name): idx for idx, name in enumerate(var_names)}
    P = len(guide_names)
    G = len(var_names)

    def _resolve_g(x: Any) -> int:
        if isinstance(x, (int, np.integer)):
            ix = int(x)
            if 0 <= ix < P:
                return ix
            raise ValueError(f"Guide index {ix} out of bounds [0, {P})")
        sx = str(x)
        if sx in g_map:
            return g_map[sx]
        raise ValueError(f"Unknown guide name {x!r}")

    def _resolve_v(x: Any) -> int:
        if isinstance(x, (int, np.integer)):
            ix = int(x)
            if 0 <= ix < G:
                return ix
            raise ValueError(f"Gene index {ix} out of bounds [0, {G})")
        sx = str(x)
        if sx in v_map:
            return v_map[sx]
        raise ValueError(f"Unknown gene name {x!r}")

    p_guides: list[int] = []
    p_genes: list[int] = []

    if isinstance(cis_pairs, pd.DataFrame):
        g_col = "guide" if "guide" in cis_pairs.columns else cis_pairs.columns[0]
        v_col = "gene" if "gene" in cis_pairs.columns else cis_pairs.columns[1]
        for gv, vv in zip(cis_pairs[g_col], cis_pairs[v_col], strict=False):
            p_guides.append(_resolve_g(gv))
            p_genes.append(_resolve_v(vv))
    elif isinstance(cis_pairs, Mapping):
        for gv, gene_list in cis_pairs.items():
            gi = _resolve_g(gv)
            for vv in gene_list:
                p_guides.append(gi)
                p_genes.append(_resolve_v(vv))
    else:
        for item in cis_pairs:
            gv, vv = item[0], item[1]
            p_guides.append(_resolve_g(gv))
            p_genes.append(_resolve_v(vv))

    return np.asarray(p_guides, dtype=np.int32), np.asarray(p_genes, dtype=np.int64)


def _fit_stage1_nb_and_basis(
    X_mat: sscm.SSCMMatrix,
    Z: np.ndarray,
    *,
    rank_r: int = 16,
    n_threads: int = 8,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Fit Stage-1 Null NB GLMs across SSCM Tile-Column slabs and build rank-R smooth basis `(Phi_ext, Psi)`."""
    C = _get_c_mod()
    N, G = X_mat.shape
    p = Z.shape[1]

    gamma = np.zeros((G, p), dtype=np.float64)
    alpha = np.zeros(G, dtype=np.float64)
    rinv = np.zeros((G, p, p), dtype=np.float64)
    rcorr = np.zeros((G, p), dtype=np.float64)
    valid = np.zeros(G, dtype=np.uint8)

    slabs_raw = _tile_grouped_col_slabs(X_mat, b_max=2048)
    csc_slabs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for out_pos, col_sel in slabs_raw:
        sub_X = X_mat if (len(col_sel) == G and np.array_equal(col_sel, np.arange(G))) else X_mat[:, col_sel]
        csc = sub_X.tocsc()
        Gs = len(out_pos)
        col_ptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
        row_idx = np.ascontiguousarray(csc.indices, dtype=np.int32)
        vals = np.ascontiguousarray(csc.data, dtype=np.int32)

        gam_s = np.zeros((Gs, p), dtype=np.float64)
        alp_s = np.zeros(Gs, dtype=np.float64)
        rinv_s = np.zeros((Gs, p, p), dtype=np.float64)
        rcorr_s = np.zeros((Gs, p), dtype=np.float64)
        val_s = np.zeros(Gs, dtype=np.uint8)

        C.sceptre_fit_null_nb(
            N,
            Gs,
            p,
            col_ptr.ctypes.data,
            row_idx.ctypes.data,
            vals.ctypes.data,
            Z.ctypes.data,
            gam_s.ctypes.data,
            alp_s.ctypes.data,
            rinv_s.ctypes.data,
            rcorr_s.ctypes.data,
            val_s.ctypes.data,
            int(n_threads),
        )
        gamma[out_pos] = gam_s
        alpha[out_pos] = alp_s
        rinv[out_pos] = rinv_s
        rcorr[out_pos] = rcorr_s
        valid[out_pos] = val_s
        csc_slabs.append((out_pos, col_ptr, row_idx, vals))

    # Build orthonormal basis Phi[N, R] from S <= 80 expressed genes spanning intercept/dispersion space
    valid_idx = np.flatnonzero(valid > 0)
    if len(valid_idx) == 0:
        R_eff = 1
        Phi = np.zeros((N, 1), dtype=np.float64)
        Phi[:, 0] = 1.0 / np.sqrt(max(N, 1))
        Psi = np.zeros((G, 1), dtype=np.float64)
    else:
        order = valid_idx[np.argsort(gamma[valid_idx, 0])]
        S = min(len(order), 80)
        pick = np.ascontiguousarray(order[np.linspace(0, len(order) - 1, S, dtype=np.int64)], dtype=np.int64)
        A_sub = np.empty((N, S), dtype=np.float64)
        C.sceptre_eval_a_cols(
            N,
            S,
            p,
            pick.ctypes.data,
            Z.ctypes.data,
            gamma.ctypes.data,
            alpha.ctypes.data,
            valid.ctypes.data,
            A_sub.ctypes.data,
            int(n_threads),
        )
        # Fast Gram eigendecomposition of A_sub.T @ A_sub [S, S]
        gram_s = A_sub.T @ A_sub
        evals, evecs = scipy.linalg.eigh(gram_s)
        pos = evals > (1e-13 * max(float(evals[-1]), 1e-30))
        n_pos = int(np.sum(pos))
        R_eff = max(1, min(rank_r, n_pos, S))
        top_v = evecs[:, -R_eff:][:, ::-1]
        top_s = np.sqrt(np.maximum(evals[-R_eff:][::-1], 1e-30))
        Phi = np.ascontiguousarray((A_sub @ top_v) / top_s[None, :], dtype=np.float64)
        # Re-orthonormalize via thin QR for machine-precision orthogonality
        Phi, _ = scipy.linalg.qr(Phi, mode="economic")
        Phi = np.ascontiguousarray(Phi[:, :R_eff], dtype=np.float64)

        Psi = np.zeros((G, R_eff), dtype=np.float64)
        C.sceptre_project_psi(
            N,
            G,
            p,
            R_eff,
            Z.ctypes.data,
            gamma.ctypes.data,
            alpha.ctypes.data,
            valid.ctypes.data,
            Phi.ctypes.data,
            Psi.ctypes.data,
            int(n_threads),
        )

    # Form Phi_ext[N, p * R_eff] where block k = Z[:, k:k+1] * Phi (note Z[:, 0] == 1 -> block 0 == Phi!)
    Phi_ext = np.empty((N, p * R_eff), dtype=np.float64)
    for k in range(p):
        Phi_ext[:, k * R_eff : (k + 1) * R_eff] = Z[:, k : k + 1] * Phi

    return csc_slabs, gamma, alpha, rinv, rcorr, valid, Phi_ext, Psi


def sceptre_crt(
    data: Any,
    guides: Any,
    *,
    covariates: Any = None,
    pairs: str = "trans",
    cis_pairs: Any = None,
    moi: str = "high",
    n_resamples: int = 499,
    fit_skew_normal: bool = True,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run Barry et al. (2021, 2024) `SCEPTRE` (`v0.10+`) conditional randomization Perturb-seq DE.

    Parameters
    ----------
    data
        SSCM-backed single-cell count matrix (`SSCMMatrix`, `Store`, or SSCM-backed `AnnData`).
    guides
        `(n_obs, n_guides)` binary/count perturbation matrix (`SSCMMatrix`, `scipy.sparse`, `DataFrame`,
        `ndarray`) or 1D cell-level guide assignment vector / `obs` column name.
    covariates
        Optional technical covariates (`DataFrame`, `ndarray`, or `obs` column name(s)) appended to
        `[1, log1p(lib_size), log1p(cell_nnz)]`.
    pairs
        `"trans"` (all `P * G` pairs) or `"cis"` (tests `cis_pairs` using SSCM `want_mask` tile skipping).
    cis_pairs
        Sequence of `(guide, gene)` pairs, `dict[guide, list[gene]]`, or `DataFrame` when `pairs="cis"`.
    moi
        `"high"` (logistic propensity Bernoulli CRT across all cells) or `"low"` (propensity-stratified
        permutation on `{perturbed U NTC}` pools).
    n_resamples
        Number of synthetic conditional resamples `B` per guide (`default = 499`).
    fit_skew_normal
        Fit 3-parameter Skew-Normal tail via MoM + C11 penalized MLE Newton (`default = True`).
    """
    t0 = time.perf_counter()
    if moi not in ("high", "low"):
        raise ValueError(f"moi must be 'high' or 'low', got {moi!r}")
    if pairs not in ("trans", "cis"):
        raise ValueError(f"pairs must be 'trans' or 'cis', got {pairs!r}")
    if n_resamples < 9:
        raise ValueError(f"n_resamples must be >= 9, got {n_resamples}")

    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = prepare_matrix(data, layer=layer)
        N, G_all = pm.n_obs, pm.n_vars
        D_csc, guide_names, ntc_idx = _parse_guides(guides, pm)
        P = D_csc.shape[1]
        if P == 0:
            empty_df = pd.DataFrame(columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "n_perturbed"])
            return DEResult(method="sceptre_crt", table=empty_df, runtime_s=time.perf_counter() - t0)

        Z = _build_perturb_covariates(pm, covariates)
        p = Z.shape[1]
        B = int(n_resamples)
        W = (B + 1 + 63) // 64
        low_moi_flag = 1 if moi == "low" else 0
        fit_sn_flag = 1 if fit_skew_normal else 0
        ntc_contig = np.ascontiguousarray(ntc_idx, dtype=np.int32)
        C = _get_c_mod()

        is_cis_mode = (pairs == "cis") or (cis_pairs is not None)
        if is_cis_mode:
            if cis_pairs is None:
                raise ValueError("cis_pairs must be provided when pairs='cis'")
            pair_g_idx, pair_v_idx = _normalize_cis_pairs(cis_pairs, guide_names, pm.var_names)
            n_pairs = len(pair_g_idx)
            if n_pairs == 0:
                empty_df = pd.DataFrame(columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "n_perturbed"])
                return DEResult(method="sceptre_crt", table=empty_df, runtime_s=time.perf_counter() - t0)

            uniq_genes, pair_v_local = np.unique(pair_v_idx, return_inverse=True)
            uniq_guides, pair_g_compact = np.unique(pair_g_idx, return_inverse=True)
            # SSCM Tile-Column `want_mask` view skipping all non-cis tiles!
            X_cis = pm.X_raw[:, uniq_genes]
            G_cis = len(uniq_genes)

            csc_slabs, gamma, alpha, rinv, rcorr, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
                X_cis, Z, rank_r=16, n_threads=n_threads
            )
            R_eff = Psi.shape[1]
            pR = p * R_eff

            stat_out = np.zeros(n_pairs, dtype=np.float64)
            pval_out = np.ones(n_pairs, dtype=np.float64)
            lfc_out = np.zeros(n_pairs, dtype=np.float64)

            max_p_chunk = max(1, 16384 // (W * 64))
            P_act = len(uniq_guides)
            D_act = D_csc[:, uniq_guides].tocsc()

            for gp0 in range(0, P_act, max_p_chunk):
                gp1 = min(gp0 + max_p_chunk, P_act)
                P_chunk = gp1 - gp0
                D_sub = D_act[:, gp0:gp1].tocsc()
                d_ptr = np.ascontiguousarray(D_sub.indptr, dtype=np.int64)
                d_idx = np.ascontiguousarray(D_sub.indices, dtype=np.int32)

                mask_buf = np.zeros((N, P_chunk * W), dtype=np.uint64)
                W_phi = np.zeros((P_chunk * W * 64, pR), dtype=np.float64)

                C.sceptre_pack_crt(
                    N,
                    P_chunk,
                    p,
                    B,
                    W,
                    pR,
                    low_moi_flag,
                    d_ptr.ctypes.data,
                    d_idx.ctypes.data,
                    ntc_contig.ctypes.data,
                    len(ntc_contig),
                    Z.ctypes.data,
                    Phi_ext.ctypes.data,
                    mask_buf.ctypes.data,
                    W_phi.ctypes.data,
                    int(seed),
                    int(gp0),
                    int(n_threads),
                )

                in_chunk = (pair_g_compact >= gp0) & (pair_g_compact < gp1)
                if not np.any(in_chunk):
                    continue
                chunk_orig_idx = np.flatnonzero(in_chunk).astype(np.int64)
                chunk_g_loc = (pair_g_compact[in_chunk] - gp0).astype(np.int32)
                chunk_v_loc = pair_v_local[in_chunk].astype(np.int64)

                for out_pos, col_ptr, row_idx, vals in csc_slabs:
                    Gs = len(out_pos)
                    # Map local cis gene idx -> slab-local gene idx
                    slab_map = np.full(G_cis, -1, dtype=np.int64)
                    slab_map[out_pos] = np.arange(Gs, dtype=np.int64)
                    sl_v = slab_map[chunk_v_loc]
                    ok_s = sl_v >= 0
                    if not np.any(ok_s):
                        continue

                    sv_ok = sl_v[ok_s]
                    gl_ok = chunk_g_loc[ok_s]
                    oi_ok = chunk_orig_idx[ok_s]
                    ord_v = np.argsort(sv_ok, kind="mergesort")
                    sv_sorted = sv_ok[ord_v]
                    pg_loc = np.ascontiguousarray(gl_ok[ord_v], dtype=np.int32)
                    p_out = np.ascontiguousarray(oi_ok[ord_v], dtype=np.int64)
                    pg_ptr = np.ascontiguousarray(
                        np.searchsorted(sv_sorted, np.arange(Gs + 1, dtype=np.int64)), dtype=np.int64
                    )

                    gam_s = np.ascontiguousarray(gamma[out_pos], dtype=np.float64)
                    alp_s = np.ascontiguousarray(alpha[out_pos], dtype=np.float64)
                    rinv_s = np.ascontiguousarray(rinv[out_pos], dtype=np.float64)
                    rcorr_s = np.ascontiguousarray(rcorr[out_pos], dtype=np.float64)
                    val_s = np.ascontiguousarray(valid[out_pos], dtype=np.uint8)
                    psi_s = np.ascontiguousarray(Psi[out_pos], dtype=np.float64)

                    C.sceptre_crt_eval(
                        N,
                        Gs,
                        P_chunk,
                        p,
                        B,
                        W,
                        R_eff,
                        fit_sn_flag,
                        1,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        pg_ptr.ctypes.data,
                        pg_loc.ctypes.data,
                        p_out.ctypes.data,
                        stat_out.ctypes.data,
                        pval_out.ctypes.data,
                        lfc_out.ctypes.data,
                        0,
                        0,
                        int(n_threads),
                    )

            n_pert_all = np.diff(D_csc.indptr).astype(np.int64)
            padj_out = bh_adjust(pval_out)
            df = pd.DataFrame({
                "guide": guide_names[pair_g_idx],
                "gene": pm.var_names[pair_v_idx],
                "log2fc": lfc_out,
                "stat": stat_out,
                "pval": pval_out,
                "padj": padj_out,
                "n_perturbed": n_pert_all[pair_g_idx],
            })
            return DEResult(
                method="sceptre_crt",
                table=df,
                runtime_s=time.perf_counter() - t0,
                extra={
                    "pairs": "cis",
                    "moi": moi,
                    "n_resamples": B,
                    "n_cis_genes_decoded": G_cis,
                    "n_total_genes": G_all,
                },
            )

        # Genome-wide TRANS screen across all P x G_all pairs
        csc_slabs, gamma, alpha, rinv, rcorr, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
            pm.X_raw, Z, rank_r=16, n_threads=n_threads
        )
        R_eff = Psi.shape[1]
        pR = p * R_eff

        stat_2d = np.zeros((P, G_all), dtype=np.float64)
        pval_2d = np.ones((P, G_all), dtype=np.float64)
        lfc_2d = np.zeros((P, G_all), dtype=np.float64)

        max_p_chunk = max(1, 16384 // (W * 64))
        for gp0 in range(0, P, max_p_chunk):
            gp1 = min(gp0 + max_p_chunk, P)
            P_chunk = gp1 - gp0
            D_sub = D_csc[:, gp0:gp1].tocsc()
            d_ptr = np.ascontiguousarray(D_sub.indptr, dtype=np.int64)
            d_idx = np.ascontiguousarray(D_sub.indices, dtype=np.int32)

            mask_buf = np.zeros((N, P_chunk * W), dtype=np.uint64)
            W_phi = np.zeros((P_chunk * W * 64, pR), dtype=np.float64)

            C.sceptre_pack_crt(
                N,
                P_chunk,
                p,
                B,
                W,
                pR,
                low_moi_flag,
                d_ptr.ctypes.data,
                d_idx.ctypes.data,
                ntc_contig.ctypes.data,
                len(ntc_contig),
                Z.ctypes.data,
                Phi_ext.ctypes.data,
                mask_buf.ctypes.data,
                W_phi.ctypes.data,
                int(seed),
                int(gp0),
                int(n_threads),
            )

            for out_pos, col_ptr, row_idx, vals in csc_slabs:
                Gs = len(out_pos)
                is_full_contig = Gs == G_all and np.array_equal(out_pos, np.arange(G_all))
                if is_full_contig:
                    C.sceptre_crt_eval(
                        N,
                        G_all,
                        P_chunk,
                        p,
                        B,
                        W,
                        R_eff,
                        fit_sn_flag,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gamma.ctypes.data,
                        alpha.ctypes.data,
                        rinv.ctypes.data,
                        rcorr.ctypes.data,
                        valid.ctypes.data,
                        Psi.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
                        stat_2d.ctypes.data,
                        pval_2d.ctypes.data,
                        lfc_2d.ctypes.data,
                        G_all,
                        gp0,
                        int(n_threads),
                    )
                else:
                    stat_s = np.zeros((P_chunk, Gs), dtype=np.float64)
                    pval_s = np.ones((P_chunk, Gs), dtype=np.float64)
                    lfc_s = np.zeros((P_chunk, Gs), dtype=np.float64)
                    gam_s = np.ascontiguousarray(gamma[out_pos], dtype=np.float64)
                    alp_s = np.ascontiguousarray(alpha[out_pos], dtype=np.float64)
                    rinv_s = np.ascontiguousarray(rinv[out_pos], dtype=np.float64)
                    rcorr_s = np.ascontiguousarray(rcorr[out_pos], dtype=np.float64)
                    val_s = np.ascontiguousarray(valid[out_pos], dtype=np.uint8)
                    psi_s = np.ascontiguousarray(Psi[out_pos], dtype=np.float64)

                    C.sceptre_crt_eval(
                        N,
                        Gs,
                        P_chunk,
                        p,
                        B,
                        W,
                        R_eff,
                        fit_sn_flag,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
                        stat_s.ctypes.data,
                        pval_s.ctypes.data,
                        lfc_s.ctypes.data,
                        Gs,
                        0,
                        int(n_threads),
                    )
                    stat_2d[gp0:gp1, out_pos] = stat_s
                    pval_2d[gp0:gp1, out_pos] = pval_s
                    lfc_2d[gp0:gp1, out_pos] = lfc_s

        n_pert_all = np.diff(D_csc.indptr).astype(np.int64)
        flat_pval = pval_2d.ravel()
        # Only adjust expressed genes so completely unexpressed genes don't inflate/distort BH if desired,
        # while keeping valid finite p-values in [0, 1]
        padj_flat = bh_adjust(flat_pval)
        df = pd.DataFrame({
            "guide": np.repeat(guide_names, G_all),
            "gene": np.tile(pm.var_names, P),
            "log2fc": lfc_2d.ravel(),
            "stat": stat_2d.ravel(),
            "pval": flat_pval,
            "padj": padj_flat,
            "n_perturbed": np.repeat(n_pert_all, G_all),
        })
        return DEResult(
            method="sceptre_crt",
            table=df,
            runtime_s=time.perf_counter() - t0,
            extra={
                "pairs": "trans",
                "moi": moi,
                "n_resamples": B,
                "n_guides": P,
                "n_genes": G_all,
                "alpha_nb": alpha,
            },
        )
    finally:
        sscm.set_num_threads(prev_nt)


def rapid_glm_screen(
    data: Any,
    guides: Any,
    *,
    covariates: Any = None,
    n_perms: int = 499,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run shared-memory multi-threaded C11 `RapidGLM` count-GLM Wald/score + permutation screen.

    Projects technical covariates `Z` once per gene via C11 Negative Binomial IRLS + rank-`R`
    smooth weight factorization, stratifies cells across joint technical-covariate quantiles, and
    evaluates 64-way bit-packed permutation + asymptotic Wald statistics across all `(guide, gene)` pairs.
    """
    t0 = time.perf_counter()
    if n_perms < 0:
        raise ValueError(f"n_perms must be >= 0, got {n_perms}")

    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = prepare_matrix(data, layer=layer)
        N, G_all = pm.n_obs, pm.n_vars
        D_csc, guide_names, _ = _parse_guides(guides, pm)
        P = D_csc.shape[1]
        if P == 0:
            empty_df = pd.DataFrame(
                columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "pval_wald", "n_perturbed"]
            )
            return DEResult(method="rapid_glm_screen", table=empty_df, runtime_s=time.perf_counter() - t0)

        Z = _build_perturb_covariates(pm, covariates)
        p = Z.shape[1]
        B = int(n_perms)
        W = (B + 1 + 63) // 64
        C = _get_c_mod()

        csc_slabs, gamma, alpha, rinv, rcorr, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
            pm.X_raw, Z, rank_r=16, n_threads=n_threads
        )
        R_eff = Psi.shape[1]
        pR = p * R_eff

        # Construct shared covariate strata across all N cells (joint discrete-covariate + log_umi strata)
        n_strata = min(24, max(1, N // 48))
        if p > 1:
            # Separate binary/discrete covariates from continuous log_umi for clean joint stratification
            umi_z = Z[:, 1]
            if p > 3:
                disc_key = np.zeros(N, dtype=np.int64)
                for k_col in range(3, min(p, 7)):
                    disc_key = disc_key * 3 + (Z[:, k_col] > 0.0).astype(np.int64)
                uniq_d, d_inv = np.unique(disc_key, return_inverse=True)
                n_d = len(uniq_d)
                q_per_d = max(1, n_strata // max(n_d, 1))
                # Sort by (discrete bucket, continuous log_umi)
                ord_cells = np.lexsort((umi_z, d_inv)).astype(np.int32)
                n_strata = min(28, max(1, n_d * q_per_d))
            else:
                ord_cells = np.argsort(umi_z, kind="mergesort").astype(np.int32)
        else:
            ord_cells = np.arange(N, dtype=np.int32)

        s_bounds = np.linspace(0, N, n_strata + 1, dtype=np.int64)
        cell_stratum = np.empty(N, dtype=np.int32)
        for s in range(n_strata):
            cell_stratum[ord_cells[s_bounds[s] : s_bounds[s + 1]]] = s

        s_bounds_c = np.ascontiguousarray(s_bounds, dtype=np.int64)
        s_cells_c = np.ascontiguousarray(ord_cells, dtype=np.int32)
        c_strat_c = np.ascontiguousarray(cell_stratum, dtype=np.int32)

        stat_2d = np.zeros((P, G_all), dtype=np.float64)
        pval_perm_2d = np.ones((P, G_all), dtype=np.float64)
        lfc_2d = np.zeros((P, G_all), dtype=np.float64)

        max_p_chunk = max(1, 16384 // (W * 64))
        fit_tail = 1 if B >= 30 else 0

        for gp0 in range(0, P, max_p_chunk):
            gp1 = min(gp0 + max_p_chunk, P)
            P_chunk = gp1 - gp0
            D_sub = D_csc[:, gp0:gp1].tocsc()
            d_ptr = np.ascontiguousarray(D_sub.indptr, dtype=np.int64)
            d_idx = np.ascontiguousarray(D_sub.indices, dtype=np.int32)

            mask_buf = np.zeros((N, P_chunk * W), dtype=np.uint64)
            W_phi = np.zeros((P_chunk * W * 64, pR), dtype=np.float64)

            C.rapid_pack_perms(
                N,
                P_chunk,
                B,
                W,
                pR,
                n_strata,
                d_ptr.ctypes.data,
                d_idx.ctypes.data,
                s_bounds_c.ctypes.data,
                s_cells_c.ctypes.data,
                c_strat_c.ctypes.data,
                Phi_ext.ctypes.data,
                mask_buf.ctypes.data,
                W_phi.ctypes.data,
                int(seed),
                int(gp0),
                int(n_threads),
            )

            for out_pos, col_ptr, row_idx, vals in csc_slabs:
                Gs = len(out_pos)
                is_full_contig = Gs == G_all and np.array_equal(out_pos, np.arange(G_all))
                if is_full_contig:
                    C.sceptre_crt_eval(
                        N,
                        G_all,
                        P_chunk,
                        p,
                        B,
                        W,
                        R_eff,
                        fit_tail,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gamma.ctypes.data,
                        alpha.ctypes.data,
                        rinv.ctypes.data,
                        rcorr.ctypes.data,
                        valid.ctypes.data,
                        Psi.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
                        stat_2d.ctypes.data,
                        pval_perm_2d.ctypes.data,
                        lfc_2d.ctypes.data,
                        G_all,
                        gp0,
                        int(n_threads),
                    )
                else:
                    stat_s = np.zeros((P_chunk, Gs), dtype=np.float64)
                    pval_s = np.ones((P_chunk, Gs), dtype=np.float64)
                    lfc_s = np.zeros((P_chunk, Gs), dtype=np.float64)
                    gam_s = np.ascontiguousarray(gamma[out_pos], dtype=np.float64)
                    alp_s = np.ascontiguousarray(alpha[out_pos], dtype=np.float64)
                    rinv_s = np.ascontiguousarray(rinv[out_pos], dtype=np.float64)
                    rcorr_s = np.ascontiguousarray(rcorr[out_pos], dtype=np.float64)
                    val_s = np.ascontiguousarray(valid[out_pos], dtype=np.uint8)
                    psi_s = np.ascontiguousarray(Psi[out_pos], dtype=np.float64)

                    C.sceptre_crt_eval(
                        N,
                        Gs,
                        P_chunk,
                        p,
                        B,
                        W,
                        R_eff,
                        fit_tail,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
                        stat_s.ctypes.data,
                        pval_s.ctypes.data,
                        lfc_s.ctypes.data,
                        Gs,
                        0,
                        int(n_threads),
                    )
                    stat_2d[gp0:gp1, out_pos] = stat_s
                    pval_perm_2d[gp0:gp1, out_pos] = pval_s
                    lfc_2d[gp0:gp1, out_pos] = lfc_s

        flat_stat = stat_2d.ravel()
        pval_wald = scipy.special.erfc(np.abs(flat_stat) * 0.7071067811865476)
        pval_final = pval_perm_2d.ravel() if B > 0 else pval_wald
        padj_final = bh_adjust(pval_final)
        n_pert_all = np.diff(D_csc.indptr).astype(np.int64)

        df = pd.DataFrame({
            "guide": np.repeat(guide_names, G_all),
            "gene": np.tile(pm.var_names, P),
            "log2fc": lfc_2d.ravel(),
            "stat": flat_stat,
            "pval": pval_final,
            "padj": padj_final,
            "pval_wald": pval_wald,
            "n_perturbed": np.repeat(n_pert_all, G_all),
        })
        return DEResult(
            method="rapid_glm_screen",
            table=df,
            runtime_s=time.perf_counter() - t0,
            extra={
                "n_perms": B,
                "n_strata": n_strata,
                "n_guides": P,
                "n_genes": G_all,
            },
        )
    finally:
        sscm.set_num_threads(prev_nt)
