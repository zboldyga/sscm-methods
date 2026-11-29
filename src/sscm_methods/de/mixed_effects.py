"""Multi-donor cell-level Negative Binomial Generalized Linear Mixed Models (`sscm_methods.de.mixed_effects`).

Implements:
- `nebula_ln`: He et al. (2021) `NEBULA-LN` (1-pass SSCM warm-start + REML marginal donor-block GLS NBMM)
- `nebula_hl`: He et al. (2021) `NEBULA-HL` (hybrid `NEBULA-LN` + exact Lee & Nelder NB-Gamma `h-likelihood`)
- `nb_glmm_laplace`: Exact Laplace-approximated Log-Normal NB-GLMM (`glmmTMB` `nbinom2` / `lme4::glmer.nb`)
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import stdtr
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust, prepare_matrix


def _get_c_mod():
    return load_or_build_c_module("_c_glm_gam", "c_glm_gam.c")


def _unwrap_raw_sscm(mat: sscm.SSCMMatrix) -> sscm.SSCMMatrix:
    """Recover underlying raw integer `SSCMMatrix` (`_T == False`, `is_identity == True`) from any SSCM view."""
    if not mat.is_identity:
        base = mat._base_matrix()
        raw_view = sscm.SSCMMatrix(base._store, dtype=np.int32)
        if getattr(base, "_multi", None) is not None:
            m = base._multi
            base_ridx = np.empty(base._base_rows, dtype=np.int64)
            for p_idx in range(m.n_pipes):
                out_r = m.formula_out_rows[p_idx]
                base_ridx[out_r] = m.formula_store_rows[p_idx]
            raw_view = raw_view[base_ridx]
        elif base._row_idx is not None:
            raw_view = raw_view[base._row_idx]
        if base._col_idx is not None:
            raw_view = raw_view[:, base._col_idx]
        if mat._T:
            raw_view = raw_view.T
    else:
        raw_view = mat

    if raw_view._T:
        # Re-orient transposed SSCM views so `group_reduce` and `sscm.linalg.pca` operate on un-transposed rows
        raw_view = sscm.SSCMMatrix(raw_view.tocsr(), dtype=np.int32)
    return raw_view


def _prepare_sscm_count_input(data: Any, *, layer: str | None = None) -> PreparedMatrix:
    """Recover underlying raw integer `SSCMMatrix` view (preserving `AnnData` metadata and re-orienting `.T`)."""
    if isinstance(data, sscm.SSCMMatrix):
        return prepare_matrix(_unwrap_raw_sscm(data))

    if hasattr(data, "n_obs") and hasattr(data, "n_vars") and hasattr(data, "obs"):
        if layer is not None:
            raw_obj = data.layers[layer]
        elif "counts" in getattr(data, "layers", {}) and isinstance(data.layers["counts"], sscm.SSCMMatrix):
            raw_obj = data.layers["counts"]
        else:
            raw_obj = data.X

        if isinstance(raw_obj, sscm.SSCMMatrix) and (not raw_obj.is_identity or raw_obj._T):
            pm = prepare_matrix(_unwrap_raw_sscm(raw_obj))
            pm.obs = data.obs
            pm.obs_names = np.asarray(data.obs_names)
            pm.var_names = np.asarray(data.var_names)
            return pm

    return prepare_matrix(data, layer=layer)


def _extract_obs_df(pm: PreparedMatrix, design_or_obs: Any) -> pd.DataFrame | None:
    if isinstance(design_or_obs, pd.DataFrame):
        return design_or_obs
    if isinstance(design_or_obs, dict):
        return pd.DataFrame(design_or_obs)
    if design_or_obs is None:
        return pm.obs
    return None


def _encode_covariate_columns(obs_df: pd.DataFrame, covariates: Sequence[str] | None, center_numeric: bool = True) -> list[np.ndarray]:
    cols: list[np.ndarray] = []
    if not covariates:
        return cols
    for cov in covariates:
        if cov not in obs_df.columns:
            raise KeyError(f"Covariate {cov!r} not found in obs columns {list(obs_df.columns)}")
        s = obs_df[cov]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s) or s.dtype == bool:
            codes, uniques = pd.factorize(s, sort=True)
            if (codes < 0).any():
                raise ValueError(f"Missing/NaN values are not allowed in categorical covariate {cov!r}")
            for k in range(1, len(uniques)):
                v = (codes == k).astype(np.float64)
                cols.append(v - v.mean() if center_numeric else v)
        else:
            v = np.asarray(s, dtype=np.float64)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"Non-finite/NaN values are not allowed in numeric covariate {cov!r}")
            cols.append(v - v.mean() if center_numeric else v)
    return cols


def _build_design_and_contrast(
    pm: PreparedMatrix,
    design_or_obs: Any,
    contrast: Any,
    covariates: Sequence[str] | None,
    *,
    center_covariates: bool = True,
) -> tuple[np.ndarray, int]:
    """Construct C-contiguous `float64[N, p]` design matrix `Z` (`Z[:, 0] == 1.0`) and `contrast_col`."""
    N = pm.n_obs

    # Direct numeric 2D design matrix supplied
    if isinstance(design_or_obs, np.ndarray) and design_or_obs.ndim == 2:
        Z_in = np.asarray(design_or_obs, dtype=np.float64)
        if Z_in.shape[0] != N:
            raise ValueError(f"Design matrix rows {Z_in.shape[0]} != n_obs {N}")
        if not np.all(np.isfinite(Z_in)):
            raise ValueError("Design matrix must not contain NaN or Inf values")
        has_intercept = Z_in.shape[1] > 0 and np.allclose(Z_in[:, 0], 1.0)
        Z_base = Z_in if has_intercept else np.column_stack([np.ones(N, dtype=np.float64), Z_in])
        shift = 0 if has_intercept else 1

        if isinstance(contrast, (int, np.integer)):
            c_idx = int(contrast) + shift
            if c_idx <= 0 or c_idx >= Z_base.shape[1]:
                raise ValueError(f"Contrast index {c_idx} out of bounds for design shape {Z_base.shape}")
            return np.ascontiguousarray(Z_base, dtype=np.float64), c_idx

        c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
        if not has_intercept and len(c_arr) == Z_in.shape[1]:
            c_arr = np.concatenate([[0.0], c_arr])
        if len(c_arr) == Z_base.shape[1]:
            nz = np.flatnonzero(np.abs(c_arr) > 1e-12)
            if len(nz) == 1 and np.isclose(c_arr[nz[0]], 1.0):
                return np.ascontiguousarray(Z_base, dtype=np.float64), int(nz[0])
            # Reparameterize Z -> Z @ T^{-1} so coordinate `pivot` equals `c_arr @ beta`
            if len(nz) == 0:
                raise ValueError("Contrast vector must not be identically zero")
            piv = int(nz[-1]) if int(nz[-1]) > 0 else int(nz[0])
            T = np.eye(Z_base.shape[1], dtype=np.float64)
            T[piv, :] = c_arr
            Z_reparam = Z_base @ np.linalg.inv(T)
            return np.ascontiguousarray(Z_reparam, dtype=np.float64), piv
        raise ValueError(f"Unsupported contrast={contrast!r} for 2D numeric design matrix")

    obs_df = _extract_obs_df(pm, design_or_obs)
    cols: list[np.ndarray] = [np.ones(N, dtype=np.float64)]

    if isinstance(contrast, tuple) and len(contrast) == 3:
        if obs_df is None:
            raise ValueError("Tuple contrast `(col, level_test, level_ref)` requires an `obs` DataFrame or dict")
        col_name, lvl_test, lvl_ref = contrast
        if col_name not in obs_df.columns:
            raise KeyError(f"Contrast column {col_name!r} not found in obs")
        if pd.isna(obs_df[col_name]).any():
            raise ValueError(f"Missing/NaN values are not allowed in contrast column {col_name!r}")
        vals = np.asarray(obs_df[col_name])
        uniques = pd.unique(vals)
        if lvl_test not in uniques or lvl_ref not in uniques:
            raise ValueError(f"Contrast levels ({lvl_test!r}, {lvl_ref!r}) not both present in {col_name!r}")
        cols.append((vals == lvl_test).astype(np.float64))
        for u in uniques:
            if u != lvl_ref and u != lvl_test:
                cols.append((vals == u).astype(np.float64))
    elif isinstance(contrast, str):
        if obs_df is None or contrast not in obs_df.columns:
            raise KeyError(f"Contrast column {contrast!r} not found in obs")
        s = obs_df[contrast]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or pd.api.types.is_string_dtype(s) or s.dtype == bool:
            codes, uniques = pd.factorize(s, sort=True)
            if (codes < 0).any():
                raise ValueError(f"Missing/NaN values are not allowed in categorical contrast {contrast!r}")
            if len(uniques) < 2:
                raise ValueError(f"Categorical contrast {contrast!r} must have at least 2 levels")
            cols.append((codes == 1).astype(np.float64))
            for k in range(2, len(uniques)):
                cols.append((codes == k).astype(np.float64))
        else:
            v = np.asarray(s, dtype=np.float64)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"Non-finite/NaN values are not allowed in numeric contrast {contrast!r}")
            cols.append(v)
    else:
        v = np.asarray(contrast, dtype=np.float64).reshape(-1)
        if len(v) != N:
            raise ValueError(f"1D contrast array length {len(v)} != n_obs {N}")
        if not np.all(np.isfinite(v)):
            raise ValueError("1D contrast array must not contain NaN or Inf values")
        cols.append(v)

    if covariates:
        if obs_df is None:
            raise ValueError("Covariate names require `design_or_obs` or `AnnData.obs`")
        cols.extend(_encode_covariate_columns(obs_df, covariates, center_numeric=center_covariates))

    Z = np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
    return Z, 1


def _resolve_donor_codes(pm: PreparedMatrix, design_or_obs: Any, group: Any) -> tuple[np.ndarray, int]:
    obs_df = _extract_obs_df(pm, design_or_obs)
    if isinstance(group, str):
        if obs_df is None or group not in obs_df.columns:
            raise KeyError(f"Group/donor column {group!r} not found in obs")
        raw_grp = obs_df[group]
    else:
        raw_grp = np.asarray(group)
        if len(raw_grp) != pm.n_obs:
            raise ValueError(f"group length {len(raw_grp)} != n_obs {pm.n_obs}")
    codes, uniques = pd.factorize(raw_grp, sort=True)
    if (codes < 0).any():
        raise ValueError("Missing/NaN donor labels are not allowed in `group`")
    return np.ascontiguousarray(codes, dtype=np.int32), len(uniques)


def _fit_nb_glmm_common(
    data: Any,
    design_or_obs: Any,
    *,
    group: Any,
    contrast: Any,
    covariates: Sequence[str] | None,
    layer: str | None,
    mode: int,
    method_name: str,
    kappa_threshold: float,
    n_threads: int,
) -> DEResult:
    t0 = time.perf_counter()
    nt = max(1, int(n_threads))
    c_mod = _get_c_mod()

    with sscm.num_threads(nt):
        pm = _prepare_sscm_count_input(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars
        Z, c_col = _build_design_and_contrast(pm, design_or_obs, contrast, covariates, center_covariates=True)
        p = Z.shape[1]
        if p > 64:
            raise ValueError(f"Design matrix has {p} columns (maximum supported is 64)")
        donor_codes, D = _resolve_donor_codes(pm, design_or_obs, group)
        if D < 2:
            raise ValueError(f"{method_name} requires at least 2 donors/subjects, got D={D}")

        # Size factors normalized to mean 1.0 (matching NEBULA's CPS scaling)
        mean_lib = float(np.mean(pm.lib_sizes))
        s_off = np.where(pm.lib_sizes > 0.0, pm.lib_sizes / max(mean_lib, 1e-12), 1.0)
        s_off = np.ascontiguousarray(np.clip(s_off, 1e-4, 1e4), dtype=np.float64)

        # O(N log N) donor row ordering + O(1) zero-copy SSCMMatrix view
        donor_perm = np.argsort(donor_codes, kind="mergesort").astype(np.int64)
        donor_counts = np.bincount(donor_codes, minlength=D).astype(np.int32)
        donor_cuts = np.zeros(D + 1, dtype=np.int32)
        np.cumsum(donor_counts, dtype=np.int32, out=donor_cuts[1:])

        X_sorted = pm.X_raw[donor_perm]
        Z_sorted = np.ascontiguousarray(Z[donor_perm], dtype=np.float64)
        s_sorted = np.ascontiguousarray(s_off[donor_perm], dtype=np.float64)

        # 1-Pass Poisson GLM warm-start over SSCM (`X_sorted.T @ Z_sorted` + C11 batched Newton)
        tri_i, tri_j = np.triu_indices(p)
        U_vech = np.ascontiguousarray(Z_sorted[:, tri_i] * Z_sorted[:, tri_j], dtype=np.float64)
        S_raw = np.ascontiguousarray(np.asarray(X_sorted.T @ Z_sorted, dtype=np.float64))
        # Donor sufficient stats via SSCM group_reduce (validates donor totals / CPS stats)
        donor_sorted_codes = donor_codes[donor_perm]
        grp_stats = X_sorted.group_reduce(donor_sorted_codes, D, nnz=True, sum=True, sumsq=False)

        beta_init = np.empty((G, p), dtype=np.float64)
        c_mod.poisson_glm_warmstart_batch(Z_sorted, U_vech, s_sorted, S_raw, beta_init, 1e-4, 7, nt)

        beta_out = np.zeros((G, p), dtype=np.float64)
        se_out = np.full((G, p), np.nan, dtype=np.float64)
        var_re_out = np.zeros(G, dtype=np.float64)
        alpha_out = np.zeros(G, dtype=np.float64)
        df_out = np.full(G, float(max(N - p, 1)), dtype=np.float64)

        # Determine initial solver mode:
        # - nebula_ln (mode=0): run LN on all slabs
        # - nebula_hl with finite threshold (mode=1): run LN on all slabs, then refine kappa < threshold with HL!
        # - nebula_hl with inf threshold (mode=1) or nb_glmm_laplace (mode=2): run exact mode directly on all slabs!
        hybrid_hl = (mode == 1) and np.isfinite(kappa_threshold)
        first_pass_mode = 0 if hybrid_hl else mode

        for c0, c1 in pm.tile_col_slabs(max_slab_cols=512):
            sub_csc = X_sorted[:, c0:c1].tocsc()
            ip = np.ascontiguousarray(sub_csc.indptr, dtype=np.int64)
            idx = np.ascontiguousarray(sub_csc.indices, dtype=np.int32)
            dat = np.ascontiguousarray(sub_csc.data, dtype=np.int32)
            b_in = np.ascontiguousarray(beta_init[c0:c1], dtype=np.float64)
            Gs = c1 - c0
            b_s = np.empty((Gs, p), dtype=np.float64)
            se_s = np.empty((Gs, p), dtype=np.float64)
            vr_s = np.empty(Gs, dtype=np.float64)
            al_s = np.empty(Gs, dtype=np.float64)
            df_s = np.empty(Gs, dtype=np.float64)

            c_mod.nb_glmm_slab(
                Z_sorted, s_sorted, donor_cuts, ip, idx, dat, b_in,
                b_s, se_s, vr_s, al_s, df_s,
                D, p, c_col, first_pass_mode, nt,
            )
            beta_out[c0:c1] = b_s
            se_out[c0:c1] = se_s
            var_re_out[c0:c1] = vr_s
            alpha_out[c0:c1] = al_s
            df_out[c0:c1] = df_s

        cps = float(N) / float(D)
        cv2_plus_1 = float(np.mean(s_sorted * s_sorted))
        phi_est = np.divide(1.0, np.maximum(alpha_out, 1e-6))
        kappa = (cps * phi_est) / max(cv2_plus_1, 1.0)
        gene_nnz = grp_stats["nnz"].sum(axis=0)
        hl_refined = np.zeros(G, dtype=bool)

        if hybrid_hl:
            hl_mask = (gene_nnz >= 2) & (kappa < float(kappa_threshold))
            hl_idx = np.flatnonzero(hl_mask).astype(np.int64)
            hl_refined[hl_idx] = True
            for p0 in range(0, len(hl_idx), 512):
                sel = hl_idx[p0 : p0 + 512]
                sub_csc = X_sorted[:, sel].tocsc()
                ip = np.ascontiguousarray(sub_csc.indptr, dtype=np.int64)
                idx = np.ascontiguousarray(sub_csc.indices, dtype=np.int32)
                dat = np.ascontiguousarray(sub_csc.data, dtype=np.int32)
                b_in = np.ascontiguousarray(beta_out[sel], dtype=np.float64)
                Gs = len(sel)
                b_s = np.empty((Gs, p), dtype=np.float64)
                se_s = np.empty((Gs, p), dtype=np.float64)
                vr_s = np.empty(Gs, dtype=np.float64)
                al_s = np.empty(Gs, dtype=np.float64)
                df_s = np.empty(Gs, dtype=np.float64)

                c_mod.nb_glmm_slab(
                    Z_sorted, s_sorted, donor_cuts, ip, idx, dat, b_in,
                    b_s, se_s, vr_s, al_s, df_s,
                    D, p, c_col, 1, nt,
                )
                beta_out[sel] = b_s
                se_out[sel] = se_s
                var_re_out[sel] = vr_s
                alpha_out[sel] = al_s
                df_out[sel] = df_s
        elif mode == 1:
            hl_refined[:] = gene_nnz >= 2

    beta_c = beta_out[:, c_col]
    se_c = se_out[:, c_col]
    valid = np.isfinite(se_c) & (se_c > 0.0) & (gene_nnz >= 2)

    stat = np.zeros(G, dtype=np.float64)
    pval = np.ones(G, dtype=np.float64)
    stat[valid] = beta_c[valid] / se_c[valid]
    pval[valid] = 2.0 * stdtr(df_out[valid], -np.abs(stat[valid]))
    pval = np.clip(pval, 0.0, 1.0)

    padj = np.ones(G, dtype=np.float64)
    if np.any(valid):
        padj[valid] = bh_adjust(pval[valid])

    log2fc = np.where(valid, beta_c / np.log(2.0), 0.0)

    table = pd.DataFrame({
        "gene": pm.var_names,
        "log2fc": log2fc,
        "beta": np.where(valid, beta_c, 0.0),
        "se": se_c,
        "stat": stat,
        "pval": pval,
        "padj": padj,
        "sigma2_re": var_re_out,
        "alpha_nb": alpha_out,
    })

    runtime_s = time.perf_counter() - t0
    return DEResult(
        method=method_name,
        table=table,
        runtime_s=runtime_s,
        extra={
            "n_donors": D,
            "cps": cps,
            "kappa": kappa,
            "hl_refined": hl_refined,
            "df_satterthwaite": df_out,
            "beta_full": beta_out,
            "se_full": se_out,
            "design_matrix": Z,
            "contrast_index": c_col,
        },
    )


def nebula_ln(
    data: Any,
    design_or_obs: Any = None,
    *,
    group: str | Sequence[Any] | np.ndarray,
    contrast: Any,
    covariates: Sequence[str] | None = None,
    layer: str | None = None,
    min_cp: float = 800.0,
    n_threads: int = 8,
) -> DEResult:
    """He et al. (2021) `NEBULA-LN` multi-donor Negative Binomial mixed-effects model on SSCM."""
    res = _fit_nb_glmm_common(
        data,
        design_or_obs,
        group=group,
        contrast=contrast,
        covariates=covariates,
        layer=layer,
        mode=0,
        method_name="nebula_ln",
        kappa_threshold=float(min_cp),
        n_threads=n_threads,
    )
    res.extra["low_cp_flag"] = res.extra["kappa"] < float(min_cp)
    return res


def nebula_hl(
    data: Any,
    design_or_obs: Any = None,
    *,
    group: str | Sequence[Any] | np.ndarray,
    contrast: Any,
    covariates: Sequence[str] | None = None,
    layer: str | None = None,
    kappa_hl_threshold: float = 800.0,
    n_threads: int = 8,
) -> DEResult:
    """He et al. (2021) `NEBULA-HL` hybrid `NEBULA-LN` + exact Lee & Nelder NB-Gamma `h-likelihood`."""
    return _fit_nb_glmm_common(
        data,
        design_or_obs,
        group=group,
        contrast=contrast,
        covariates=covariates,
        layer=layer,
        mode=1,
        method_name="nebula_hl",
        kappa_threshold=float(kappa_hl_threshold),
        n_threads=n_threads,
    )


def nb_glmm_laplace(
    data: Any,
    design_or_obs: Any = None,
    *,
    group: str | Sequence[Any] | np.ndarray,
    contrast: Any,
    covariates: Sequence[str] | None = None,
    layer: str | None = None,
    n_threads: int = 8,
) -> DEResult:
    """Exact Laplace-approximated Log-Normal NB-GLMM (`glmmTMB(..., family=nbinom2)` / `lme4::glmer.nb`)."""
    return _fit_nb_glmm_common(
        data,
        design_or_obs,
        group=group,
        contrast=contrast,
        covariates=covariates,
        layer=layer,
        mode=2,
        method_name="nb_glmm_laplace",
        kappa_threshold=float("inf"),
        n_threads=n_threads,
    )


__all__ = ["nebula_ln", "nebula_hl", "nb_glmm_laplace"]
