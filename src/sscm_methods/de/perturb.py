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

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust, prepare_matrix


def _col_slab_pairs(X_in: sscm.SSCMMatrix, *, b_max: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(cols, cols) for cols in X_in.column_slabs(max_cols=b_max)]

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


def _build_perturb_covariates(
    pm: PreparedMatrix, covariates: Any, *, exact_log: bool = False
) -> np.ndarray:
    """Build full-rank standardized covariate matrix `Z[N, p]` (`col 0 = 1.0`)."""
    N = pm.n_obs
    if exact_log:
        c_lib = (
            np.log1p(np.maximum(pm.lib_sizes, 0.0))
            if np.any(pm.lib_sizes <= 0.0)
            else np.log(pm.lib_sizes)
        )
        nnz_f = pm.cell_nnz.astype(np.float64)
        c_nnz = np.log1p(np.maximum(nnz_f, 0.0)) if np.any(pm.cell_nnz <= 0) else np.log(nnz_f)
        cols: list[np.ndarray] = [c_lib, c_nnz]
    else:
        cols = [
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
    fit_rows: np.ndarray | None = None,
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
    u_tot = np.zeros(G, dtype=np.float64)
    a_tot = np.zeros(G, dtype=np.float64)
    valid = np.zeros(G, dtype=np.uint8)

    Z_fit = np.ascontiguousarray(Z[fit_rows], dtype=np.float64) if fit_rows is not None else Z
    N_fit = int(len(fit_rows)) if fit_rows is not None else N

    slabs_raw = _col_slab_pairs(X_mat, b_max=2048)
    csc_slabs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for out_pos, col_sel in slabs_raw:
        sub_X = X_mat if (len(col_sel) == G and np.array_equal(col_sel, np.arange(G))) else X_mat[:, col_sel]
        csc = sub_X.tocsc()
        Gs = len(out_pos)
        col_ptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
        row_idx = np.ascontiguousarray(csc.indices, dtype=np.int32)
        vals = np.ascontiguousarray(csc.data, dtype=np.int32)

        if fit_rows is not None:
            csc_fit = csc[fit_rows, :].tocsc()
            csc_fit.sort_indices()
            cptr_f = np.ascontiguousarray(csc_fit.indptr, dtype=np.int64)
            ridx_f = np.ascontiguousarray(csc_fit.indices, dtype=np.int32)
            vals_f = np.ascontiguousarray(csc_fit.data, dtype=np.int32)
        else:
            cptr_f, ridx_f, vals_f = col_ptr, row_idx, vals

        gam_s = np.zeros((Gs, p), dtype=np.float64)
        alp_s = np.zeros(Gs, dtype=np.float64)
        rinv_s = np.zeros((Gs, p, p), dtype=np.float64)
        rcorr_s = np.zeros((Gs, p), dtype=np.float64)
        utot_s = np.zeros(Gs, dtype=np.float64)
        atot_s = np.zeros(Gs, dtype=np.float64)
        val_s = np.zeros(Gs, dtype=np.uint8)

        C.sceptre_fit_null_nb(
            N_fit,
            Gs,
            p,
            cptr_f.ctypes.data,
            ridx_f.ctypes.data,
            vals_f.ctypes.data,
            Z_fit.ctypes.data,
            gam_s.ctypes.data,
            alp_s.ctypes.data,
            rinv_s.ctypes.data,
            rcorr_s.ctypes.data,
            utot_s.ctypes.data,
            atot_s.ctypes.data,
            val_s.ctypes.data,
            int(n_threads),
        )

        if fit_rows is not None:
            # Genes silent in NTCs (`val_s == 0`) that are expressed in perturbed cells (`nnz_full > 0`)
            # receive a minimal baseline rate on `N_fit` so CRISPRa activations from 0 are still tested!
            nnz_full = np.diff(col_ptr)
            silent_ntc_expr = (val_s == 0) & (nnz_full > 0)
            if np.any(silent_ntc_expr):
                gam_s[silent_ntc_expr, 0] = np.log(0.5 / float(max(N_fit, 1)))
                gam_s[silent_ntc_expr, 1:] = 0.0
                alp_s[silent_ntc_expr] = 0.1
                val_s[silent_ntc_expr] = 1

        gamma[out_pos] = gam_s
        alpha[out_pos] = alp_s
        rinv[out_pos] = rinv_s
        rcorr[out_pos] = rcorr_s
        u_tot[out_pos] = utot_s
        a_tot[out_pos] = atot_s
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

    return csc_slabs, gamma, alpha, rinv, rcorr, u_tot, a_tot, valid, Phi_ext, Psi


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
    approx: bool = False,
    b2_resamples: int | None = None,
    b3_resamples: int | None = None,
    resampling_mechanism: str = "default",
    control_group: str = "default",
    side: str = "both",
    min_nonzero_trt: int = 1,
    min_nonzero_ctrl: int = 1,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run Barry et al. (2021, 2024) `SCEPTRE` (`v0.99.1`) conditional randomization Perturb-seq DE.

    Parameters
    ----------
    data
        SSCM-backed single-cell count matrix (`SSCMMatrix`, `Store`, or SSCM-backed `AnnData`).
    guides
        `(n_obs, n_guides)` binary/count perturbation matrix (`SSCMMatrix`, `scipy.sparse`, `DataFrame`,
        `ndarray`) or 1D cell-level guide assignment vector / `obs` column name.
    covariates
        Optional technical covariates (`DataFrame`, `ndarray`, or `obs` column name(s)) appended to
        `[1, log(response_n_umis), log(response_n_nonzero)]` (using `log1p` only when zeros are present).
    pairs
        `"trans"` (all `P * G` pairs) or `"cis"` (tests `cis_pairs` using SSCM `want_mask` tile skipping).
    cis_pairs
        Sequence of `(guide, gene)` pairs, `dict[guide, list[gene]]`, or `DataFrame` when `pairs="cis"`.
    moi
        `"high"` (default control group `"complement"`, resampling `"crt"`) or `"low"` (default control
        group `"nt_cells"` strictly on `{perturbed U NTC}` pools, resampling `"permutations"`).
    n_resamples
        Stage-1 resamples `B1` (`default = 499`) when `approx=False`, or total single-stage resamples `B`
        when `approx=True`.
    fit_skew_normal
        Fit 3-parameter Skew-Normal tail (`default = True`).
    approx
        If `False` (`default`), runs exact upstream `sceptre` (`v0.99.1`) multi-stage algorithm
        (unpenalized Poisson IRLS + exact Fisher-scoring `estimate_theta`, exact per-pair full score
        denominator without rank-16 SVD, 3-stage `B1/B2/B3` resampling, closed-form MoM Skew-Normal with
        outlier & 19-quantile active-tail check). If `True`, runs the fast rank-16 smooth weight SVD +
        1-step Fisher projection + single-stage `B=n_resamples` approximation.
    b2_resamples
        Stage-2 fresh resamples for Skew-Normal curve fitting when `approx=False` (`default = 4999` when
        `fit_skew_normal=True`, `0` otherwise).
    b3_resamples
        Stage-3 fresh fallback resamples when `approx=False` (`default = 24999` for `"permutations"` and
        `0` for `"crt"`, matching upstream `sceptre`).
    resampling_mechanism
        `"default"` (`"permutations"` for `moi="low"`, `"crt"` for `moi="high"`), `"permutations"`, or `"crt"`.
    control_group
        `"default"` (`"nt_cells"` for `moi="low"` when NTCs exist, `"complement"` for `moi="high"`),
        `"nt_cells"`, or `"complement"`.
    side
        Test sidedness: `"both"` (`default`), `"left"`, or `"right"`.
    min_nonzero_trt, min_nonzero_ctrl
        Pairwise QC thresholds (`default = 1`) matching `n_nonzero_trt_thresh` and `n_nonzero_cntrl_thresh`
        when `approx=False`; pairs failing QC receive `NaN` and are excluded from BH multiplicity count.
    """
    t0 = time.perf_counter()
    if moi not in ("high", "low"):
        raise ValueError(f"moi must be 'high' or 'low', got {moi!r}")
    if pairs not in ("trans", "cis"):
        raise ValueError(f"pairs must be 'trans' or 'cis', got {pairs!r}")
    if n_resamples < 9:
        raise ValueError(f"n_resamples must be >= 9, got {n_resamples}")
    if side not in ("both", "left", "right"):
        raise ValueError(f"side must be 'both', 'left', or 'right', got {side!r}")
    if resampling_mechanism not in ("default", "permutations", "crt"):
        raise ValueError(
            f"resampling_mechanism must be 'default', 'permutations', or 'crt', got {resampling_mechanism!r}"
        )
    if control_group not in ("default", "nt_cells", "complement"):
        raise ValueError(f"control_group must be 'default', 'nt_cells', or 'complement', got {control_group!r}")
    if min_nonzero_trt < 0 or min_nonzero_ctrl < 0:
        raise ValueError("min_nonzero_trt and min_nonzero_ctrl must be >= 0")

    side_code = 0 if side == "both" else (-1 if side == "left" else 1)
    eff_mech = (
        ("permutations" if moi == "low" else "crt")
        if resampling_mechanism == "default"
        else resampling_mechanism
    )

    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = _prepare_count_matrix(data, layer=layer)
        N, G_all = pm.n_obs, pm.n_vars
        D_csc, guide_names, ntc_idx = _parse_guides(guides, pm)
        P = D_csc.shape[1]
        if P == 0:
            empty_df = pd.DataFrame(columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "n_perturbed"])
            return DEResult(method="sceptre_crt", table=empty_df, runtime_s=time.perf_counter() - t0)

        ntc_contig = np.ascontiguousarray(ntc_idx, dtype=np.int32)
        C = _get_c_mod()
        is_cis_mode = (pairs == "cis") or (cis_pairs is not None)

        if not approx:
            if control_group == "default":
                eff_ctrl = "nt_cells" if (moi == "low" and len(ntc_contig) > 0) else "complement"
            elif control_group == "nt_cells" and len(ntc_contig) == 0:
                eff_ctrl = "complement"
            else:
                eff_ctrl = control_group

            B1 = int(n_resamples)
            if not fit_skew_normal:
                B2 = 0
            else:
                B2 = 4999 if b2_resamples is None else int(b2_resamples)
                if B2 < 0 or (0 < B2 < 9):
                    raise ValueError(f"b2_resamples must be 0 or >= 9, got {B2}")
            B3 = (24999 if eff_mech == "permutations" else 0) if b3_resamples is None else int(b3_resamples)
            if B3 < 0:
                raise ValueError(f"b3_resamples must be >= 0, got {B3}")

            Z = _build_perturb_covariates(pm, covariates, exact_log=True)
            p = Z.shape[1]
            fit_sn_int = 1 if (fit_skew_normal and B2 >= 9) else 0
            use_crt_int = 1 if eff_mech == "crt" else 0
            mnz_trt = int(min_nonzero_trt)
            mnz_ctrl = int(min_nonzero_ctrl)

            if eff_ctrl == "nt_cells":
                slab_bmax = 2048
            else:
                slab_bmax = max(64, min(2048, int(33_554_432 // max(N * (p + 1), 1))))

            if is_cis_mode:
                if cis_pairs is None:
                    raise ValueError("cis_pairs must be provided when pairs='cis'")
                orig_pair_g, orig_pair_v = _normalize_cis_pairs(cis_pairs, guide_names, pm.var_names)
                if len(orig_pair_g) == 0:
                    empty_df = pd.DataFrame(
                        columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "n_perturbed"]
                    )
                    return DEResult(method="sceptre_crt", table=empty_df, runtime_s=time.perf_counter() - t0)

                uniq_gv, inv_pairs = np.unique(
                    np.column_stack([orig_pair_g.astype(np.int64), orig_pair_v.astype(np.int64)]),
                    axis=0,
                    return_inverse=True,
                )
                pair_g_idx = uniq_gv[:, 0].astype(np.int32)
                pair_v_idx = uniq_gv[:, 1].astype(np.int64)
                n_pairs = len(pair_g_idx)

                uniq_genes, pair_v_local = np.unique(pair_v_idx, return_inverse=True)
                uniq_guides, pair_g_compact = np.unique(pair_g_idx, return_inverse=True)
                X_cis = pm.X_raw[:, uniq_genes]
                G_cis = len(uniq_genes)
                P_act = len(uniq_guides)
                D_act = D_csc[:, uniq_guides].tocsc()
                d_ptr = np.ascontiguousarray(D_act.indptr, dtype=np.int64)
                d_idx = np.ascontiguousarray(D_act.indices, dtype=np.int32)
                gid_arr = np.ascontiguousarray(uniq_guides, dtype=np.int32)

                stat_u = np.full(n_pairs, np.nan, dtype=np.float64)
                pval_u = np.full(n_pairs, np.nan, dtype=np.float64)
                lfc_u = np.full(n_pairs, np.nan, dtype=np.float64)

                slabs_raw = _col_slab_pairs(X_cis, b_max=slab_bmax)
                for out_pos, col_sel in slabs_raw:
                    sub_X = (
                        X_cis
                        if (len(col_sel) == G_cis and np.array_equal(col_sel, np.arange(G_cis)))
                        else X_cis[:, col_sel]
                    )
                    csc = sub_X.tocsc()
                    csc.sort_indices()
                    Gs = len(out_pos)
                    slab_map = np.full(G_cis, -1, dtype=np.int32)
                    slab_map[out_pos] = np.arange(Gs, dtype=np.int32)
                    sl_v = slab_map[pair_v_local]
                    ok_s = sl_v >= 0
                    if not np.any(ok_s):
                        continue

                    g_ok = pair_g_compact[ok_s].astype(np.int32)
                    v_ok = sl_v[ok_s].astype(np.int32)
                    o_ok = np.flatnonzero(ok_s).astype(np.int64)
                    ord_gv = np.lexsort((v_ok, g_ok))
                    g_sorted = g_ok[ord_gv]
                    gp_gene = np.ascontiguousarray(v_ok[ord_gv], dtype=np.int32)
                    gp_out = np.ascontiguousarray(o_ok[ord_gv], dtype=np.int64)
                    gp_ptr = np.ascontiguousarray(
                        np.searchsorted(g_sorted, np.arange(P_act + 1, dtype=np.int32)), dtype=np.int64
                    )

                    col_ptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
                    row_idx = np.ascontiguousarray(csc.indices, dtype=np.int32)
                    vals = np.ascontiguousarray(csc.data, dtype=np.int32)

                    if eff_ctrl == "nt_cells":
                        C.sceptre_exact_ntcells(
                            N,
                            Gs,
                            P_act,
                            p,
                            B1,
                            B2,
                            B3,
                            fit_sn_int,
                            use_crt_int,
                            side_code,
                            mnz_trt,
                            mnz_ctrl,
                            1,
                            col_ptr.ctypes.data,
                            row_idx.ctypes.data,
                            vals.ctypes.data,
                            Z.ctypes.data,
                            ntc_contig.ctypes.data,
                            len(ntc_contig),
                            d_ptr.ctypes.data,
                            d_idx.ctypes.data,
                            gp_ptr.ctypes.data,
                            gp_gene.ctypes.data,
                            gp_out.ctypes.data,
                            0,
                            0,
                            stat_u.ctypes.data,
                            pval_u.ctypes.data,
                            lfc_u.ctypes.data,
                            int(seed),
                            gid_arr.ctypes.data,
                            int(n_threads),
                        )
                    else:
                        C.sceptre_exact_complement(
                            N,
                            Gs,
                            P_act,
                            p,
                            B1,
                            B2,
                            B3,
                            fit_sn_int,
                            use_crt_int,
                            side_code,
                            mnz_trt,
                            mnz_ctrl,
                            1,
                            col_ptr.ctypes.data,
                            row_idx.ctypes.data,
                            vals.ctypes.data,
                            Z.ctypes.data,
                            d_ptr.ctypes.data,
                            d_idx.ctypes.data,
                            gp_ptr.ctypes.data,
                            gp_gene.ctypes.data,
                            gp_out.ctypes.data,
                            0,
                            0,
                            stat_u.ctypes.data,
                            pval_u.ctypes.data,
                            lfc_u.ctypes.data,
                            0,
                            int(seed),
                            gid_arr.ctypes.data,
                            int(n_threads),
                        )

                stat_out = stat_u[inv_pairs]
                pval_out = pval_u[inv_pairs]
                lfc_out = lfc_u[inv_pairs]
                n_pert_all = np.diff(D_csc.indptr).astype(np.int64)
                padj_out = bh_adjust(pval_out)
                df = pd.DataFrame({
                    "guide": guide_names[orig_pair_g],
                    "gene": pm.var_names[orig_pair_v],
                    "log2fc": lfc_out,
                    "stat": stat_out,
                    "pval": pval_out,
                    "padj": padj_out,
                    "n_perturbed": n_pert_all[orig_pair_g],
                })
                return DEResult(
                    method="sceptre_crt",
                    table=df,
                    runtime_s=time.perf_counter() - t0,
                    extra={
                        "pairs": "cis",
                        "moi": moi,
                        "approx": False,
                        "resampling_mechanism": eff_mech,
                        "control_group": eff_ctrl,
                        "side": side,
                        "n_resamples": B1,
                        "b2_resamples": B2,
                        "b3_resamples": B3,
                        "n_cis_genes_decoded": G_cis,
                        "n_total_genes": G_all,
                    },
                )

            # Exact Genome-Wide TRANS screen across all P x G_all pairs
            d_ptr = np.ascontiguousarray(D_csc.indptr, dtype=np.int64)
            d_idx = np.ascontiguousarray(D_csc.indices, dtype=np.int32)
            gid_arr = np.ascontiguousarray(np.arange(P, dtype=np.int32), dtype=np.int32)

            stat_2d = np.full((P, G_all), np.nan, dtype=np.float64)
            pval_2d = np.full((P, G_all), np.nan, dtype=np.float64)
            lfc_2d = np.full((P, G_all), np.nan, dtype=np.float64)
            alpha_nb = np.zeros(G_all, dtype=np.float64) if eff_ctrl == "complement" else None

            slabs_raw = _col_slab_pairs(pm.X_raw, b_max=slab_bmax)
            for out_pos, col_sel in slabs_raw:
                sub_X = (
                    pm.X_raw
                    if (len(col_sel) == G_all and np.array_equal(col_sel, np.arange(G_all)))
                    else pm.X_raw[:, col_sel]
                )
                csc = sub_X.tocsc()
                csc.sort_indices()
                Gs = len(out_pos)
                out_pos_c = np.ascontiguousarray(out_pos, dtype=np.int64)
                col_ptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
                row_idx = np.ascontiguousarray(csc.indices, dtype=np.int32)
                vals = np.ascontiguousarray(csc.data, dtype=np.int32)

                if eff_ctrl == "nt_cells":
                    C.sceptre_exact_ntcells(
                        N,
                        Gs,
                        P,
                        p,
                        B1,
                        B2,
                        B3,
                        fit_sn_int,
                        use_crt_int,
                        side_code,
                        mnz_trt,
                        mnz_ctrl,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        ntc_contig.ctypes.data,
                        len(ntc_contig),
                        d_ptr.ctypes.data,
                        d_idx.ctypes.data,
                        0,
                        0,
                        0,
                        G_all,
                        out_pos_c.ctypes.data,
                        stat_2d.ctypes.data,
                        pval_2d.ctypes.data,
                        lfc_2d.ctypes.data,
                        int(seed),
                        gid_arr.ctypes.data,
                        int(n_threads),
                    )
                else:
                    alp_s = np.zeros(Gs, dtype=np.float64)
                    C.sceptre_exact_complement(
                        N,
                        Gs,
                        P,
                        p,
                        B1,
                        B2,
                        B3,
                        fit_sn_int,
                        use_crt_int,
                        side_code,
                        mnz_trt,
                        mnz_ctrl,
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        d_ptr.ctypes.data,
                        d_idx.ctypes.data,
                        0,
                        0,
                        0,
                        G_all,
                        out_pos_c.ctypes.data,
                        stat_2d.ctypes.data,
                        pval_2d.ctypes.data,
                        lfc_2d.ctypes.data,
                        alp_s.ctypes.data,
                        int(seed),
                        gid_arr.ctypes.data,
                        int(n_threads),
                    )
                    if alpha_nb is not None:
                        alpha_nb[out_pos] = alp_s

            n_pert_all = np.diff(D_csc.indptr).astype(np.int64)
            flat_pval = pval_2d.ravel()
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
                    "approx": False,
                    "resampling_mechanism": eff_mech,
                    "control_group": eff_ctrl,
                    "side": side,
                    "n_resamples": B1,
                    "b2_resamples": B2,
                    "b3_resamples": B3,
                    "n_guides": P,
                    "n_genes": G_all,
                    "alpha_nb": alpha_nb,
                    "ntc_pool_cells": int(len(ntc_contig)) if eff_ctrl == "nt_cells" else 0,
                },
            )

        # Fast Approximate Mode (`approx=True`): Rank-16 smooth weight SVD + 1-step Fisher + single-stage B
        Z = _build_perturb_covariates(pm, covariates, exact_log=False)
        p = Z.shape[1]
        p_sym = (p * (p + 1)) // 2
        B = int(n_resamples)
        W = (B + 1 + 63) // 64
        low_moi_flag = 1 if moi == "low" else 0
        fit_sn_flag = (1 if fit_skew_normal else 0) | ((side_code + 2) << 2)
        use_low_pool = (low_moi_flag == 1) and (len(ntc_contig) >= 1)
        low_moi_eval = 1 if use_low_pool else 0
        fit_rows_stage1 = ntc_contig if (low_moi_flag == 1 and len(ntc_contig) >= max(p + 1, 3)) else None
        if use_low_pool:
            is_ntc_u8 = np.zeros(N, dtype=np.uint8)
            is_ntc_u8[ntc_contig] = 1
            is_ntc_ptr = is_ntc_u8.ctypes.data
        else:
            is_ntc_u8 = None
            is_ntc_ptr = 0
        if is_cis_mode:
            if cis_pairs is None:
                raise ValueError("cis_pairs must be provided when pairs='cis'")
            orig_pair_g, orig_pair_v = _normalize_cis_pairs(cis_pairs, guide_names, pm.var_names)
            if len(orig_pair_g) == 0:
                empty_df = pd.DataFrame(columns=["guide", "gene", "log2fc", "stat", "pval", "padj", "n_perturbed"])
                return DEResult(method="sceptre_crt", table=empty_df, runtime_s=time.perf_counter() - t0)

            # Deduplicate identical (guide, gene) pairs so C11 per-guide `term1` never double-accumulates!
            uniq_gv, inv_pairs = np.unique(
                np.column_stack([orig_pair_g.astype(np.int64), orig_pair_v.astype(np.int64)]),
                axis=0,
                return_inverse=True,
            )
            pair_g_idx = uniq_gv[:, 0].astype(np.int32)
            pair_v_idx = uniq_gv[:, 1].astype(np.int64)
            n_pairs = len(pair_g_idx)

            uniq_genes, pair_v_local = np.unique(pair_v_idx, return_inverse=True)
            uniq_guides, pair_g_compact = np.unique(pair_g_idx, return_inverse=True)
            # SSCM Tile-Column `want_mask` view skipping all non-cis tiles!
            X_cis = pm.X_raw[:, uniq_genes]
            G_cis = len(uniq_genes)

            csc_slabs, gamma, alpha, rinv, rcorr, u_tot, a_tot, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
                X_cis, Z, fit_rows=fit_rows_stage1, rank_r=16, n_threads=n_threads
            )
            R_eff = Psi.shape[1]
            pR = p * R_eff

            stat_u = np.zeros(n_pairs, dtype=np.float64)
            pval_u = np.ones(n_pairs, dtype=np.float64)
            lfc_u = np.zeros(n_pairs, dtype=np.float64)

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
                if use_low_pool:
                    Q_pool = np.zeros((P_chunk, p_sym * R_eff), dtype=np.float64)
                    pool_sz = np.zeros(P_chunk, dtype=np.int64)
                    q_pool_ptr = Q_pool.ctypes.data
                    pool_sz_ptr = pool_sz.ctypes.data
                else:
                    Q_pool = None
                    pool_sz = None
                    q_pool_ptr = 0
                    pool_sz_ptr = 0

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
                    q_pool_ptr,
                    pool_sz_ptr,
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
                    utot_s = np.ascontiguousarray(u_tot[out_pos], dtype=np.float64)
                    atot_s = np.ascontiguousarray(a_tot[out_pos], dtype=np.float64)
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
                        low_moi_eval,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        utot_s.ctypes.data,
                        atot_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        d_ptr.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        is_ntc_ptr,
                        q_pool_ptr,
                        pool_sz_ptr,
                        pg_ptr.ctypes.data,
                        pg_loc.ctypes.data,
                        p_out.ctypes.data,
                        stat_u.ctypes.data,
                        pval_u.ctypes.data,
                        lfc_u.ctypes.data,
                        0,
                        0,
                        int(n_threads),
                    )

            stat_out = stat_u[inv_pairs]
            pval_out = pval_u[inv_pairs]
            lfc_out = lfc_u[inv_pairs]
            n_pert_all = np.diff(D_csc.indptr).astype(np.int64)
            padj_out = bh_adjust(pval_out)
            df = pd.DataFrame({
                "guide": guide_names[orig_pair_g],
                "gene": pm.var_names[orig_pair_v],
                "log2fc": lfc_out,
                "stat": stat_out,
                "pval": pval_out,
                "padj": padj_out,
                "n_perturbed": n_pert_all[orig_pair_g],
            })
            return DEResult(
                method="sceptre_crt",
                table=df,
                runtime_s=time.perf_counter() - t0,
                extra={
                    "pairs": "cis",
                    "moi": moi,
                    "approx": True,
                    "n_resamples": B,
                    "n_cis_genes_decoded": G_cis,
                    "n_total_genes": G_all,
                },
            )

        # Genome-wide TRANS screen across all P x G_all pairs
        csc_slabs, gamma, alpha, rinv, rcorr, u_tot, a_tot, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
            pm.X_raw, Z, fit_rows=fit_rows_stage1, rank_r=16, n_threads=n_threads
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
            if use_low_pool:
                Q_pool = np.zeros((P_chunk, p_sym * R_eff), dtype=np.float64)
                pool_sz = np.zeros(P_chunk, dtype=np.int64)
                q_pool_ptr = Q_pool.ctypes.data
                pool_sz_ptr = pool_sz.ctypes.data
            else:
                Q_pool = None
                pool_sz = None
                q_pool_ptr = 0
                pool_sz_ptr = 0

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
                q_pool_ptr,
                pool_sz_ptr,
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
                        low_moi_eval,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gamma.ctypes.data,
                        alpha.ctypes.data,
                        rinv.ctypes.data,
                        rcorr.ctypes.data,
                        u_tot.ctypes.data,
                        a_tot.ctypes.data,
                        valid.ctypes.data,
                        Psi.ctypes.data,
                        d_ptr.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        is_ntc_ptr,
                        q_pool_ptr,
                        pool_sz_ptr,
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
                    utot_s = np.ascontiguousarray(u_tot[out_pos], dtype=np.float64)
                    atot_s = np.ascontiguousarray(a_tot[out_pos], dtype=np.float64)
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
                        low_moi_eval,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        utot_s.ctypes.data,
                        atot_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        d_ptr.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        is_ntc_ptr,
                        q_pool_ptr,
                        pool_sz_ptr,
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
                "approx": True,
                "n_resamples": B,
                "n_guides": P,
                "n_genes": G_all,
                "alpha_nb": alpha,
                "ntc_pool_cells": int(len(ntc_contig)) if use_low_pool else 0,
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
        pm = _prepare_count_matrix(data, layer=layer)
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

        csc_slabs, gamma, alpha, rinv, rcorr, u_tot, a_tot, valid, Phi_ext, Psi = _fit_stage1_nb_and_basis(
            pm.X_raw, Z, fit_rows=None, rank_r=16, n_threads=n_threads
        )
        R_eff = Psi.shape[1]
        pR = p * R_eff

        # Construct shared covariate strata across all N cells (joint discrete-covariate + continuous UMI strata)
        n_strata = min(24, max(1, N // 16))
        if p > 1:
            disc_cols: list[int] = []
            cont_cols: list[int] = []
            for k_col in range(1, p):
                n_u = len(np.unique(np.round(Z[:, k_col], 6)))
                if n_u <= 8:
                    disc_cols.append(k_col)
                else:
                    cont_cols.append(k_col)
            cont_z = Z[:, cont_cols[0]] if cont_cols else Z[:, 1]
            if disc_cols:
                disc_key = np.zeros(N, dtype=np.int64)
                for k_col in disc_cols[:4]:
                    _, col_codes = np.unique(np.round(Z[:, k_col], 6), return_inverse=True)
                    disc_key = disc_key * 9 + col_codes.astype(np.int64)
                uniq_d, d_inv = np.unique(disc_key, return_inverse=True)
                n_d = len(uniq_d)
                q_per_d = max(1, n_strata // max(n_d, 1))
                ord_cells = np.lexsort((cont_z, d_inv)).astype(np.int32)
                n_strata = min(28, max(1, n_d * q_per_d))
            else:
                ord_cells = np.argsort(cont_z, kind="mergesort").astype(np.int32)
        else:
            ord_cells = np.arange(N, dtype=np.int32)
        n_strata = min(28, max(1, int(n_strata)))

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
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gamma.ctypes.data,
                        alpha.ctypes.data,
                        rinv.ctypes.data,
                        rcorr.ctypes.data,
                        u_tot.ctypes.data,
                        a_tot.ctypes.data,
                        valid.ctypes.data,
                        Psi.ctypes.data,
                        d_ptr.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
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
                    utot_s = np.ascontiguousarray(u_tot[out_pos], dtype=np.float64)
                    atot_s = np.ascontiguousarray(a_tot[out_pos], dtype=np.float64)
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
                        0,
                        col_ptr.ctypes.data,
                        row_idx.ctypes.data,
                        vals.ctypes.data,
                        Z.ctypes.data,
                        gam_s.ctypes.data,
                        alp_s.ctypes.data,
                        rinv_s.ctypes.data,
                        rcorr_s.ctypes.data,
                        utot_s.ctypes.data,
                        atot_s.ctypes.data,
                        val_s.ctypes.data,
                        psi_s.ctypes.data,
                        d_ptr.ctypes.data,
                        mask_buf.ctypes.data,
                        W_phi.ctypes.data,
                        0,
                        0,
                        0,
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
