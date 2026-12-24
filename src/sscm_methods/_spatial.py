"""Spatial graph preparation, compressed spatial lag, and tile-grid column slabbed Moran's I."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

import sscm
from sscm import SSCMMatrix

try:
    from . import _ext  # type: ignore[attr-defined]
except ImportError:
    from ._core.build_ext import load_or_build_c_module

    _ext = load_or_build_c_module("_ext", "methods_ext.c")

try:
    from sscm._lib import C_API as _DEFAULT_C_API
except ImportError:
    from sscm._lib import M as _SSCM_M

    _DEFAULT_C_API = getattr(_SSCM_M, "_C_API", None)


def _resolve_c_api() -> Any:
    """Return the active `sscm._C_API` `PyCapsule`."""
    if _DEFAULT_C_API is not None:
        return _DEFAULT_C_API
    from sscm._lib import M as sscm_m

    c_api = getattr(sscm_m, "_C_API", None)
    if c_api is None:
        raise RuntimeError("Installed sscm C backend does not export sscm._C_API")
    return c_api


def _chunk_bytes(default: int) -> int:
    """Byte budget for a transient streaming chunk (bounded by physical RAM / active decode limit)."""
    limit = sscm.get_decode_limit()
    if limit is None:
        return default
    cap = sscm.available_memory() if limit == "auto" else limit
    if cap is None:
        return default
    return max(min(default, cap // 8), 1 << 12)


def _check_single_col_budget(n_bytes: int, n_obs: int) -> None:
    """Enforce active `sscm` decode limit on a single-column dense fallback slab."""
    lim = sscm.get_decode_limit()
    if isinstance(lim, int) and n_bytes > lim:
        raise sscm.SSCMMemoryError(
            f"morans_i single-column slab ({n_obs} x 1) needs {n_bytes:,} bytes, "
            f"exceeding active decode limit ({lim:,} bytes)."
        )
    if lim == "auto" and n_bytes >= (64 << 20):
        avail = sscm.available_memory()
        if avail is not None and n_bytes > avail * 2:
            raise sscm.SSCMMemoryError(
                f"morans_i single-column slab ({n_obs} x 1) needs {n_bytes:,} bytes, "
                f"exceeding available memory ({avail:,} bytes)."
            )


def prepare_spatial_graph(
    W: sp.spmatrix | sp.sparray,
    n_obs: int,
    *,
    row_normalize: bool = False,
) -> sp.csr_matrix:
    """Validate and canonicalize an `(n_obs, n_obs)` sparse spatial weights matrix `W` to CSR.

    Parameters
    ----------
    W
        Sparse `(n_obs, n_obs)` spatial weights / adjacency matrix.
    n_obs
        Expected observation count along both axes.
    row_normalize
        If `True`, divide each non-zero row by its row sum (leaving zero-sum rows as `0.0`
        and handling subnormal row sums without reciprocal overflow).
    """
    if not sp.issparse(W):
        raise TypeError(f"Expected a scipy.sparse spatial weights matrix W, got {type(W)!r}")
    if W.shape != (n_obs, n_obs):
        raise ValueError(f"Spatial weights matrix W shape {W.shape} must match (n_obs, n_obs)=({n_obs}, {n_obs})")
    w_csr = sp.csr_matrix(W)
    if not w_csr.has_canonical_format:
        w_csr = w_csr.copy()
        w_csr.sum_duplicates()
    if row_normalize and w_csr.nnz > 0:
        row_sums = np.asarray(w_csr.sum(axis=1), dtype=np.float64).ravel()
        counts = np.diff(w_csr.indptr)
        w_dat = w_csr.data.astype(np.float64, copy=True)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            inv = np.where(row_sums != 0.0, 1.0 / np.where(row_sums != 0.0, row_sums, 1.0), 0.0)
        if np.all(np.isfinite(inv)):
            w_dat *= np.repeat(inv, counts)
        else:
            rep_sums = np.repeat(row_sums, counts)
            rep_inv = np.repeat(inv, counts)
            nz = rep_sums != 0.0
            fin = nz & np.isfinite(rep_inv)
            subn = nz & ~np.isfinite(rep_inv)
            w_dat[~nz] = 0.0
            w_dat[fin] *= rep_inv[fin]
            w_dat[subn] /= rep_sums[subn]
        w_csr = sp.csr_matrix((w_dat, w_csr.indices.copy(), w_csr.indptr.copy()), shape=w_csr.shape)
    return w_csr


def spatial_lag(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    dense: bool = False,
    dtype: Any = None,
) -> sp.csr_matrix | np.ndarray:
    """Compute spatial lag `W @ X` (`[N, G]`) directly on compressed `SSCMMatrix`."""
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"spatial_lag expects X to be an SSCMMatrix, got {type(X)!r}")
    w_csr = prepare_spatial_graph(W, X.shape[0], row_normalize=row_normalize)
    return X.rmatmul_sparse(w_csr, dense=dense, dtype=dtype)


def morans_i(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    slab_cols: int | None = None,
) -> np.ndarray:
    """Compute exact per-feature spatial Moran's I (`float64[G]`) in L3-resident tile-grid column slabs.

    Computes
        I_g = (N / S_0) * (sum_{i,j} W_{ij} (X_{ig} - mean_g)(X_{jg} - mean_g)) / sum_i (X_{ig} - mean_g)^2
    without ever materializing `X.tocsr()`, dense `[N, G]`, or dense `[N, G]` `W @ X`, while strictly
    honoring `sscm.decode_limit(...)`. Constant features (`den == 0`) return `np.nan`.
    """
    if not isinstance(X, SSCMMatrix):
        raise TypeError(f"sscm_methods.morans_i expects an SSCMMatrix, got {type(X)!r}")
    if slab_cols is not None and slab_cols < 1:
        raise ValueError(f"slab_cols must be >= 1, got {slab_cols}")

    N, G = X.shape
    w_csr = prepare_spatial_graph(W, N, row_normalize=row_normalize)
    if G == 0:
        return np.empty(0, dtype=np.float64)
    if N <= 1 or w_csr.nnz == 0:
        return np.full(G, np.nan, dtype=np.float64)

    s0 = float(np.sum(w_csr.data, dtype=np.float64))
    if s0 == 0.0 or not np.isfinite(s0):
        return np.full(G, np.nan, dtype=np.float64)

    use_f32 = bool(X.dtype == np.dtype("float32") and not X.has_offset)
    slab_dt = np.dtype("float32") if use_f32 else np.dtype("float64")
    elem_sz = 4 if use_f32 else 8
    nt = sscm.get_num_threads()
    fast_direct = X.core_view(force_f64=(not use_f32)) is not None

    lim = sscm.get_decode_limit()
    _check_single_col_budget(N * elem_sz, N)
    if isinstance(lim, int):
        max_by_lim = max(1, lim // max(N * elem_sz, 1))
        b_dense_max = max(1, min(int(slab_cols) if slab_cols is not None else 256, int(max_by_lim), G))
        b_sparse_max = b_dense_max
        max_slab_nnz: int | None = max(1, lim // 24)
        hard_slab_nnz: int | None = max_slab_nnz
    else:
        chunk_b = _chunk_bytes(128 << 20)
        max_by_lim = max(1, chunk_b // max(N * elem_sz, 1))
        b_dense_max = max(1, min(int(slab_cols) if slab_cols is not None else 256, int(max_by_lim), G))
        if fast_direct:
            req_sp = 32768 if slab_cols is None else min(int(slab_cols), 32768)
            b_sparse_max = max(1, min(req_sp, max(b_dense_max, chunk_b // max(68 * (nt + 2), 1)), G))
            max_slab_nnz = max(65536, min(393216, chunk_b // 24)) if slab_cols is None else None
            hard_slab_nnz = 32_000_000 if slab_cols is None else None
        else:
            b_sparse_max = b_dense_max
            max_slab_nnz = None
            hard_slab_nnz = None

    c_api = _resolve_c_api()
    ip = np.ascontiguousarray(w_csr.indptr, dtype=np.int64)
    idx = np.ascontiguousarray(w_csr.indices, dtype=np.int32)
    dat = np.ascontiguousarray(w_csr.data, dtype=np.float64)
    w_nnz = len(dat)

    buf_cap = max(b_sparse_max, b_dense_max)
    num_buf = np.empty(buf_cap, dtype=np.float64)
    den_buf = np.empty(buf_cap, dtype=np.float64)
    out = np.full(G, np.nan, dtype=np.float64)
    scale = float(N) / s0

    rc_sum = (
        np.ascontiguousarray(
            np.asarray(w_csr.sum(axis=1), dtype=np.float64).ravel()
            + np.asarray(w_csr.sum(axis=0), dtype=np.float64).ravel(),
            dtype=np.float64,
        )
        if fast_direct
        else None
    )
    flat_buf: np.ndarray | None = None
    w_checked = False
    try:
        col_slabs = X.column_slabs(
            max_cols=b_sparse_max,
            max_nnz=max_slab_nnz,
            hard_slab_nnz=hard_slab_nnz,
        )
    except TypeError:
        col_slabs = X.column_slabs(max_cols=b_sparse_max, max_nnz=max_slab_nnz)

    for sel_cols in col_slabs:
        b = len(sel_cols)
        x_sub = X[:, sel_cols]
        num_s = num_buf[:b]
        den_s = den_buf[:b]

        done_sparse = False
        if fast_direct and rc_sum is not None and b <= 32768:
            sub_cv = x_sub.core_view(force_f64=(not use_f32))
            if sub_cv is None:
                fast_direct = False
            else:
                done_sparse = bool(
                    _ext.morans_i_sparse(
                        c_api, sub_cv, ip, idx, dat, w_nnz, rc_sum, s0, use_f32, nt, num_s, den_s, w_checked
                    )
                )
                if done_sparse:
                    w_checked = True
        if not done_sparse:
            if flat_buf is None:
                flat_buf = np.empty(N * b_dense_max, dtype=slab_dt)
            for p in range(0, b, b_dense_max):
                sub_cols = sel_cols[p : p + b_dense_max]
                bp = len(sub_cols)
                x_p = X[:, sub_cols]
                slab_view = flat_buf[: N * bp].reshape(N, bp)
                src_p = x_p if (x_p.has_offset or x_p.dtype == slab_dt) else x_p.astype(slab_dt)
                src_p.toarray(out=slab_view)
                _ext.csr_morans_slab(
                    c_api, N, bp, ip, idx, dat, w_nnz, slab_view, use_f32, nt, num_s[p : p + bp], den_s[p : p + bp]
                )

        valid = den_s > 0.0
        vals = np.full(b, np.nan, dtype=np.float64)
        if np.isfinite(scale) and abs(scale) >= 1e-290:
            vals[valid] = scale * (num_s[valid] / den_s[valid])
        else:
            vals[valid] = float(N) * ((num_s[valid] / s0) / den_s[valid])
        out[sel_cols] = vals

    return out
