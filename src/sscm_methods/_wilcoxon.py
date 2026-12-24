"""Exact tie-corrected Mann-Whitney-Wilcoxon differential ranking on compressed `SSCMMatrix`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

import sscm
from sscm import SSCMMatrix

from ._spatial import _chunk_bytes, _ext, _resolve_c_api


def wilcoxon(
    X: SSCMMatrix,
    group_id: np.ndarray | Sequence[int],
    n_groups: int,
    *,
    ref_group: int = -1,
    tie_correct: bool = True,
    rank_dtype: Literal["float64", "view"] = "float64",
) -> np.ndarray:
    """Exact tie-corrected Mann-Whitney-Wilcoxon z-scores (`float64[K, C]`, `ref_group=-1` for vs-rest).

    Parameters
    ----------
    X
        Un-transposed `SSCMMatrix` (`rows = observations`, `cols = features`).
    group_id
        1D integer group assignments of length `X.shape[0]` in `[-1, n_groups)` (`-1` excludes rows).
    n_groups
        Number of groups `K >= 0`.
    ref_group
        Reference group index in `[0, n_groups)`, or `-1` (default) for one-vs-rest.
    tie_correct
        Apply exact Mann-Whitney tie variance correction.
    rank_dtype
        `"float64"` (default) evaluates lazy transforms in `float64` before tie-ranking.
        `"view"` preserves `X.dtype` rounding (e.g. `float32`) so rank ties match materialized
        `X.tocsr()` bit-for-bit.
    """
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"sscm_methods.wilcoxon expects an SSCMMatrix, got {type(X)!r}")
    if rank_dtype not in ("float64", "view"):
        raise ValueError(f"rank_dtype must be 'float64' or 'view', got {rank_dtype!r}")
    if X.is_transposed:
        raise ValueError("wilcoxon requires an un-transposed SSCMMatrix (rows = observations)")
    R, C = X.shape
    K = int(n_groups)
    if K < 0:
        raise ValueError(f"n_groups must be >= 0, got {K}")
    ref_i = int(ref_group)
    if ref_i < -1 or (K > 0 and ref_i >= K) or (K == 0 and ref_i >= 0):
        raise ValueError(f"ref_group must be -1 or in [0, {K}), got {ref_group}")
    gid = np.ascontiguousarray(group_id, dtype=np.int32)
    if gid.ndim != 1 or len(gid) != R:
        raise ValueError(f"group_id must be 1D of length {R}, got {gid.shape}")
    if R > 0 and (int(gid.min()) < -1 or int(gid.max()) >= K):
        raise ValueError(f"group_id entries must be in [-1, {K}), got [{int(gid.min())}, {int(gid.max())}]")
    out_z = np.zeros((K, C), dtype=np.float64)
    if R == 0 or C == 0 or K == 0:
        return out_z

    force_f64 = rank_dtype == "float64"
    # Direct C kernel path when single-pipeline and either no offset or a finite constant-across-rows
    # column offset (under `rank_dtype="view"` with `float32`, adding a nonzero column offset before
    # `float32` rounding can alter ties, so only strip constant column offsets in `float64`).
    strip_col_offset = force_f64 or X.dtype == np.dtype("float64")
    cv = X.core_view(force_f64=force_f64, strip_constant_col_offset=strip_col_offset)
    if cv is not None:
        c_api = _resolve_c_api()
        nt = sscm.get_num_threads()
        tie_b = bool(tie_correct)
        MAX_WIN_COLS = 8192
        MAX_SLAB_NNZ = 16_000_000
        if C <= MAX_WIN_COLS and not X.has_index_view and X.store.nnz <= MAX_SLAB_NNZ:
            _ext.wilcoxon_slab(c_api, cv, gid, K, ref_i, tie_b, nt, out_z)
            return out_z

        flat_z: np.ndarray | None = None
        flat_cap = 0
        for slab_cols in X.iter_column_slabs(max_cols=MAX_WIN_COLS, max_nnz=MAX_SLAB_NNZ):
            b = len(slab_cols)
            if b == 0:
                continue
            if (
                b == C
                and int(slab_cols[0]) == 0
                and int(slab_cols[-1]) == C - 1
                and bool(np.array_equal(slab_cols, np.arange(C, dtype=np.int64)))
            ):
                _ext.wilcoxon_slab(c_api, cv, gid, K, ref_i, tie_b, nt, out_z)
                return out_z
            sub_cv = X[:, slab_cols].core_view(
                force_f64=force_f64,
                strip_constant_col_offset=strip_col_offset,
            )
            assert sub_cv is not None
            need = K * b
            if flat_z is None or flat_cap < need:
                flat_cap = max(need, K * min(C, MAX_WIN_COLS))
                flat_z = np.empty(flat_cap, dtype=np.float64)
            z_buf = flat_z[:need].reshape(K, b)
            _ext.wilcoxon_slab(c_api, sub_cv, gid, K, ref_i, tie_b, nt, z_buf)
            out_z[:, slab_cols] = z_buf
        return out_z

    # Fallback when row-varying / non-finite offsets or multi-formula pipelines alter cross-row ranks:
    # evaluate exact Mann-Whitney U z-scores in bounded column chunks without full dense allocation.
    pos_mask = gid >= 0
    gid_v = gid[pos_mask]
    n_tot = len(gid_v)
    if n_tot == 0:
        return out_z

    eval_mat = X.astype(np.float64) if force_f64 else X
    col_step = max(1, min(256, _chunk_bytes(64 << 20) // max(R * 8 * 2, 1)))
    from scipy.stats import rankdata

    grp_counts = np.bincount(gid_v, minlength=K)[:K].astype(np.float64)
    for c0 in range(0, C, col_step):
        c1 = min(c0 + col_step, C)
        blk_all = eval_mat[:, c0:c1].toarray().astype(np.float64, copy=False)
        blk = blk_all[pos_mask]
        if ref_i < 0:
            nan_cols = np.isnan(blk).any(axis=0)
            if np.all(nan_cols):
                out_z[:, c0:c1] = np.nan
                continue
            ok_cols = np.flatnonzero(~nan_cols)
            blk_ok = blk[:, ok_cols]
            w_ok = len(ok_cols)
            ranks = rankdata(blk_ok, axis=0, method="average")
            tie_term = np.zeros(w_ok, dtype=np.float64)
            if tie_correct:
                s_blk = np.sort(blk_ok, axis=0)
                for j in range(w_ok):
                    _, cnts = np.unique(s_blk[:, j], return_counts=True)
                    ties = cnts[cnts > 1].astype(np.float64)
                    if len(ties) > 0:
                        tie_term[j] = np.sum(ties**3 - ties)
            N_f = float(n_tot)
            denom_tie = N_f * (N_f - 1.0)
            z_sub = np.zeros((K, w_ok), dtype=np.float64)
            for k in range(K):
                n1 = grp_counts[k]
                n2 = N_f - n1
                if n1 == 0.0 or n2 == 0.0:
                    continue
                r_sum = ranks[gid_v == k].sum(axis=0)
                u1 = r_sum - n1 * (n1 + 1.0) * 0.5
                mu = 0.5 * n1 * n2
                var_u = (n1 * n2 / 12.0) * ((N_f + 1.0) - (tie_term / denom_tie if denom_tie > 0 else 0.0))
                z_sub[k] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
            out_z[:, c0:c1][:, ok_cols] = z_sub
            if np.any(nan_cols):
                out_z[:, c0:c1][:, nan_cols] = np.nan
        else:
            ref_mask = gid_v == ref_i
            n2 = float(np.count_nonzero(ref_mask))
            if n2 > 0.0:
                w_blk = c1 - c0
                z_sub = np.zeros((K, w_blk), dtype=np.float64)
                for k in range(K):
                    if k == ref_i or grp_counts[k] == 0.0:
                        continue
                    pair_mask = (gid_v == k) | ref_mask
                    sub_b = blk[pair_mask]
                    nan_pair = np.isnan(sub_b).any(axis=0)
                    if np.all(nan_pair):
                        z_sub[k] = np.nan
                        continue
                    ok_p = np.flatnonzero(~nan_pair)
                    sub_ok = sub_b[:, ok_p]
                    sub_is_k = gid_v[pair_mask] == k
                    n1 = grp_counts[k]
                    N_p = n1 + n2
                    ranks = rankdata(sub_ok, axis=0, method="average")
                    tie_term = np.zeros(len(ok_p), dtype=np.float64)
                    if tie_correct:
                        s_sub = np.sort(sub_ok, axis=0)
                        for j in range(len(ok_p)):
                            _, cnts = np.unique(s_sub[:, j], return_counts=True)
                            ties = cnts[cnts > 1].astype(np.float64)
                            if len(ties) > 0:
                                tie_term[j] = np.sum(ties**3 - ties)
                    r_sum = ranks[sub_is_k].sum(axis=0)
                    u1 = r_sum - n1 * (n1 + 1.0) * 0.5
                    mu = 0.5 * n1 * n2
                    var_u = (n1 * n2 / 12.0) * ((N_p + 1.0) - tie_term / (N_p * (N_p - 1.0)))
                    z_sub[k, ok_p] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
                    if np.any(nan_pair):
                        z_sub[k, nan_pair] = np.nan
                out_z[:, c0:c1] = z_sub
    return out_z
