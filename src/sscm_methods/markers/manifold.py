r"""Unsupervised Manifold-Preserving Marker Panel Selection (`geneBasis`, `SCMER`).

Implements:
1. `genebasis_panel`: Missarova et al. (*Genome Biology* 2021) greedy Minkowski $L_p$ kNN graph-lag
   panel selection accelerated with C11 + Accelerate `cblas_sgemm` tiled kNN and L1-slabbed graph-lag kernels.
2. `scmer_panel`: Liang et al. (*Nature Computational Science* 2021) L1-regularized UMAP/Student-$t$
   manifold similarity-preserving feature selection via support-pruned OWL-QN and exact Graph-Laplacian
   slabbed gradients.
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
import sscm
from sscm._lib import M
from sscm.linalg import _svd_flip, _tile_grouped_col_slabs

from .._core.build_ext import load_or_build_c_module
from .._input import PanelResult, PreparedMatrix, prepare_matrix

_C = load_or_build_c_module("_c_manifold_neural", "c_manifold_neural.c")

_MAX_SLAB_COLS = 512


def _extract_sscm_target(data: Any, *, layer: str | None = None) -> Any:
    if hasattr(data, "n_obs") and hasattr(data, "n_vars") and hasattr(data, "obs"):
        if layer is not None:
            return data.layers[layer]
        layers = getattr(data, "layers", {})
        if "counts" in layers and isinstance(layers["counts"], (sscm.SSCMMatrix, sscm.Store)):
            return layers["counts"]
        return data.X
    return data


def _validate_sscm_input(data: Any, *, layer: str | None = None) -> None:
    """Enforce SSCM-backed inputs (`SSCMMatrix`, `Store`, lazy SSCM expression, or SSCM-backed `AnnData`)."""
    raw_obj = _extract_sscm_target(data, layer=layer)
    is_sscm = (
        isinstance(raw_obj, (sscm.SSCMMatrix, sscm.Store))
        or (hasattr(raw_obj, "_store") and hasattr(raw_obj, "pipeline"))
    )
    if not is_sscm:
        raise TypeError(
            "sscm_methods requires an SSCM-backed input (`sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM "
            f"expression, or `AnnData` backed by `SSCMMatrix`), got {type(raw_obj).__name__}."
        )


def _recover_raw_sscm_view(mat: sscm.SSCMMatrix) -> sscm.SSCMMatrix:
    """Recover zero-copy raw integer count `SSCMMatrix` view from a lazy transformed `SSCMMatrix`."""
    base_raw = sscm.SSCMMatrix(mat._store, dtype=np.int32)
    if mat._multi is not None:
        base_ridx = np.empty(mat._base_rows, dtype=np.int64)
        for p_idx in range(mat._multi.n_pipes):
            out_r = mat._multi.formula_out_rows[p_idx]
            base_ridx[out_r] = mat._multi.formula_store_rows[p_idx]
        base_raw = base_raw[base_ridx]
        if mat._col_idx is not None:
            base_raw = base_raw[:, mat._col_idx]
    else:
        if mat._row_idx is not None:
            base_raw = base_raw[mat._row_idx]
        if mat._col_idx is not None:
            base_raw = base_raw[:, mat._col_idx]
    if mat._T:
        base_raw = base_raw.T
    return base_raw


def _prepare_sscm_panel_input(data: Any, *, layer: str | None = None) -> PreparedMatrix:
    """Validate and prepare SSCM input, handling lazy `log1p`/transformed views and `Store` layers cleanly."""
    _validate_sscm_input(data, layer=layer)
    is_adata = hasattr(data, "n_obs") and hasattr(data, "n_vars") and hasattr(data, "obs")
    raw_obj = _extract_sscm_target(data, layer=layer)

    if isinstance(raw_obj, sscm.SSCMMatrix) and not raw_obj.is_identity:
        clean_raw = _recover_raw_sscm_view(raw_obj)
        pm = prepare_matrix(clean_raw)
        if is_adata:
            pm.obs = data.obs
            pm.obs_names = np.asarray(data.obs_names)
            pm.var_names = np.asarray(data.var_names)
        return pm

    if is_adata and isinstance(raw_obj, sscm.Store):
        pm = prepare_matrix(raw_obj)
        pm.obs = data.obs
        pm.obs_names = np.asarray(data.obs_names)
        pm.var_names = np.asarray(data.var_names)
        return pm

    return prepare_matrix(data, layer=layer)


def _decode_sscm_into(
    X_sub: sscm.SSCMMatrix,
    out_buf: np.ndarray,
    *,
    force_f64: bool,
    nt: int,
) -> None:
    """Decode `X_sub` directly into C-contiguous `out_buf` (`float32` or `float64`), supporting `_T`, `_multi`, and offsets."""
    if out_buf.size == 0:
        return
    ok_tag = M.OK_F64 if force_f64 else M.OK_F32
    if X_sub._multi is None and not X_sub.has_offset:
        if not X_sub._T:
            M.to_dense(X_sub._core_view(force_f64=force_f64), out_buf, ok_tag, False, nt)
        else:
            M.to_dense(X_sub._base_matrix()._core_view(force_f64=force_f64), out_buf, ok_tag, True, nt)
    else:
        X_sub.toarray(out=out_buf)


def _pca_sscm(
    X: sscm.SSCMMatrix,
    n_components: int,
    seed: int,
    nt: int,
) -> np.ndarray:
    """Compute compressed SSCM PCA (`float32[N, k]`), supporting transposed `X._T` views seamlessly."""
    N, G = int(X.shape[0]), int(X.shape[1])
    k = int(n_components)
    if not X._T or G > 8192:
        pca_res = sscm.linalg.pca(
            X,
            n_components=k,
            gram_dtype="float64",
            random_state=int(seed),
            dtype=np.float32,
        )
        return np.ascontiguousarray(pca_res.X_pca, dtype=np.float32)

    lim = sscm.get_decode_limit()
    row_budget = min(64 << 20, max(lim // 2, G * 8)) if isinstance(lim, int) else (64 << 20)
    step_r = max(1, min(N, row_budget // max(G * 8, 1)))
    panel = np.empty((step_r, G), dtype=np.float64)
    gram = np.zeros((G, G), dtype=np.float64)
    col_sum = np.zeros(G, dtype=np.float64)
    for r0 in range(0, N, step_r):
        r1 = min(r0 + step_r, N)
        cur_n = r1 - r0
        p_view = panel if cur_n == step_r else panel[:cur_n]
        _decode_sscm_into(X[r0:r1], p_view, force_f64=True, nt=nt)
        col_sum += p_view.sum(axis=0)
        gram += p_view.T @ p_view

    col_mean = col_sum / float(N)
    dof = float(max(N - 1, 1))
    cov = (gram - float(N) * np.outer(col_mean, col_mean)) / dof
    cov = 0.5 * (cov + cov.T)
    _, evecs = scipy.linalg.eigh(cov, subset_by_index=(G - k, G - 1))
    vt = evecs[:, ::-1].T.copy()
    scores = np.asarray(X @ vt.T, dtype=np.float64) - (col_mean @ vt.T)[None, :]
    scores, _ = _svd_flip(scores, vt, u_based_decision=False)
    return np.ascontiguousarray(scores, dtype=np.float32)


def _build_col_slabs(
    X: sscm.SSCMMatrix,
    slab_cols: int,
    elem_sz: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build bounded `[N, B]` (`B <= 512`) column slabs honoring `decode_limit` and additive offsets."""
    N, G = int(X.shape[0]), int(X.shape[1])
    if G == 0:
        return []
    lim = sscm.get_decode_limit()
    if isinstance(lim, int):
        max_by_lim = max(1, lim // max(N * elem_sz, 1))
        b_max = max(1, min(int(slab_cols), _MAX_SLAB_COLS, int(max_by_lim), G))
    else:
        b_max = max(1, min(int(slab_cols), _MAX_SLAB_COLS, G))

    specs = _tile_grouped_col_slabs(X, b_max)
    if X.has_offset:
        covered = np.zeros(G, dtype=bool)
        for out_pos, _ in specs:
            covered[out_pos] = True
        if not np.all(covered):
            missing = np.flatnonzero(~covered).astype(np.int64)
            for p in range(0, len(missing), b_max):
                sub = np.ascontiguousarray(missing[p : p + b_max], dtype=np.int64)
                specs.append((sub, sub))
    return specs


def _resolve_candidate_indices(
    pm: PreparedMatrix,
    candidate_genes: Sequence[int | str] | np.ndarray | None,
) -> np.ndarray:
    if candidate_genes is None:
        return np.arange(pm.n_vars, dtype=np.int64)
    arr = np.asarray(candidate_genes)
    if arr.dtype == np.bool_:
        if arr.shape != (pm.n_vars,):
            raise ValueError(f"Boolean candidate_genes mask shape {arr.shape} != ({pm.n_vars},)")
        idx = np.flatnonzero(arr).astype(np.int64)
    elif arr.size == 0:
        idx = np.empty(0, dtype=np.int64)
    elif np.issubdtype(arr.dtype, np.integer):
        idx = arr.astype(np.int64).reshape(-1)
        if np.any((idx < 0) | (idx >= pm.n_vars)):
            raise ValueError("Integer candidate_genes index out of range [0, n_vars)")
    else:
        name_to_idx = {str(g): i for i, g in enumerate(pm.var_names)}
        try:
            idx = np.array([name_to_idx[str(g)] for g in arr.reshape(-1)], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Candidate gene {exc.args[0]!r} not found in var_names") from exc
    if idx.size == 0:
        raise ValueError("candidate_genes resolved to 0 genes")
    # Preserve order while deduplicating if needed
    _, first_pos = np.unique(idx, return_index=True)
    return np.ascontiguousarray(idx[np.sort(first_pos)], dtype=np.int64)


def _c11_knn_euclidean(
    X_emb: np.ndarray,
    k: int,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact top-`k` Euclidean kNN (`(knn_idx, knn_dist2)`) via C11 + BLAS tiled kernel."""
    X_c = np.ascontiguousarray(X_emb, dtype=np.float32)
    N, D = X_c.shape
    knn_idx = np.empty((N, k), dtype=np.int32)
    knn_d2 = np.empty((N, k), dtype=np.float32)
    _C.knn_euclidean_f32(X_c, knn_idx, knn_d2, int(N), int(D), int(k), int(n_threads))
    return knn_idx, knn_d2


def _sample_random_knn_graph(n_obs: int, k: int, seed: int) -> np.ndarray:
    """Uniform random `k`-NN neighbor indices (`int32[N, k]`) without self-loops or duplicate neighbors."""
    rng = np.random.default_rng(seed)
    m = n_obs - 1
    chosen = np.empty((n_obs, k), dtype=np.int32)
    for step in range(k):
        r = rng.integers(0, m - step, size=n_obs, dtype=np.int32)
        for prev in range(step):
            r += (chosen[:, prev] <= r).astype(np.int32)
        chosen[:, step] = r
        if step > 0:
            chosen[:, : step + 1].sort(axis=1)
    rows = np.arange(n_obs, dtype=np.int32)[:, None]
    chosen += (chosen >= rows).astype(np.int32)
    return np.ascontiguousarray(chosen, dtype=np.int32)


class _TileSlabStore:
    """Manages bounded `[N, B]` (`B <= 256`) Tile-Column slabs with automatic cache vs streaming fallback."""

    def __init__(
        self,
        X_norm_f32: sscm.SSCMMatrix,
        *,
        slab_cols: int = 256,
        n_threads: int = 8,
        cache_budget_bytes: int = 128 << 20,
    ) -> None:
        self.X = X_norm_f32
        self.N, self.G = int(X_norm_f32.shape[0]), int(X_norm_f32.shape[1])
        self.nt = max(1, int(n_threads))
        self.slab_specs = _build_col_slabs(X_norm_f32, int(slab_cols), elem_sz=4)

        lim = sscm.get_decode_limit()
        eff_budget = min(cache_budget_bytes, lim // 2) if isinstance(lim, int) else cache_budget_bytes
        total_slab_bytes = sum(self.N * len(sel) * 4 for _, sel in self.slab_specs)

        self.cached_slabs: list[np.ndarray] | None = None
        self.cached_pos: list[np.ndarray] | None = None
        self._col_loc: tuple[np.ndarray, np.ndarray] | None = None

        if total_slab_bytes <= eff_budget and self.G > 0:
            slabs: list[np.ndarray] = []
            pos_list: list[np.ndarray] = []
            slab_of_col = np.full(self.G, -1, dtype=np.int32)
            off_of_col = np.zeros(self.G, dtype=np.int32)
            for s_idx, (out_pos, sel_cols) in enumerate(self.slab_specs):
                b = len(sel_cols)
                buf = np.empty((self.N, b), dtype=np.float32)
                _decode_sscm_into(self.X[:, sel_cols], buf, force_f64=False, nt=self.nt)
                pos_c = np.ascontiguousarray(out_pos, dtype=np.int64)
                slabs.append(buf)
                pos_list.append(pos_c)
                slab_of_col[pos_c] = s_idx
                off_of_col[pos_c] = np.arange(b, dtype=np.int32)
            self.cached_slabs = slabs
            self.cached_pos = pos_list
            self._col_loc = (slab_of_col, off_of_col)

    def minkowski_lag(self, knn_idx: np.ndarray, p: int) -> np.ndarray:
        N, G = self.N, self.G
        k = int(knn_idx.shape[1])
        out = np.zeros(G, dtype=np.float64)
        if not self.slab_specs:
            return out
        if self.cached_slabs is not None and self.cached_pos is not None:
            _C.minkowski_lag_slabs_f32(
                self.cached_slabs, self.cached_pos, knn_idx, out, N, G, k, int(p), self.nt
            )
            return out

        max_b = max(len(sel) for _, sel in self.slab_specs)
        slab_buf = np.empty((N, max_b), dtype=np.float32)
        tmp_out = np.empty(max_b, dtype=np.float64)
        for out_pos, sel_cols in self.slab_specs:
            b = len(sel_cols)
            vb = slab_buf if b == max_b else np.empty((N, b), dtype=np.float32)
            _decode_sscm_into(self.X[:, sel_cols], vb, force_f64=False, nt=self.nt)
            tb = tmp_out[:b]
            _C.minkowski_lag_slab_f32(vb, knn_idx, tb, N, b, k, int(p), self.nt)
            out[out_pos] = tb
        return out

    def laplacian_quadform(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        alpha_data: np.ndarray,
        r_vec: np.ndarray,
    ) -> np.ndarray:
        N, G = self.N, self.G
        out = np.zeros(G, dtype=np.float64)
        if not self.slab_specs:
            return out
        if self.cached_slabs is not None and self.cached_pos is not None:
            _C.laplacian_quadform_slabs_f32(
                self.cached_slabs, self.cached_pos, indptr, indices, alpha_data, r_vec, out, N, G, self.nt
            )
            return out

        max_b = max(len(sel) for _, sel in self.slab_specs)
        slab_buf = np.empty((N, max_b), dtype=np.float32)
        tmp_out = np.empty(max_b, dtype=np.float64)
        for out_pos, sel_cols in self.slab_specs:
            b = len(sel_cols)
            vb = slab_buf if b == max_b else np.empty((N, b), dtype=np.float32)
            _decode_sscm_into(self.X[:, sel_cols], vb, force_f64=False, nt=self.nt)
            tb = tmp_out[:b]
            _C.laplacian_quadform_slab(vb, indptr, indices, alpha_data, r_vec, tb, N, b, 0, self.nt)
            out[out_pos] = tb
        return out

    def extract_single_col_into(self, col_idx: int, dest_1d: np.ndarray) -> None:
        if self.cached_slabs is not None and self._col_loc is not None:
            s_id = int(self._col_loc[0][col_idx])
            if s_id < 0:
                dest_1d.fill(0.0)
            else:
                off = int(self._col_loc[1][col_idx])
                dest_1d[:] = self.cached_slabs[s_id][:, off]
            return
        tmp = np.empty((self.N, 1), dtype=np.float32)
        _decode_sscm_into(self.X[:, [int(col_idx)]], tmp, force_f64=False, nt=self.nt)
        dest_1d[:] = tmp[:, 0]

    def extract_cols(self, cols: np.ndarray) -> np.ndarray:
        cols_i64 = np.ascontiguousarray(cols, dtype=np.int64)
        m = len(cols_i64)
        if m == 0:
            return np.empty((self.N, 0), dtype=np.float32)
        out = np.empty((self.N, m), dtype=np.float32)
        if self.cached_slabs is not None and self._col_loc is not None:
            s_ids = self._col_loc[0][cols_i64]
            offs = self._col_loc[1][cols_i64]
            for j in range(m):
                s_id = int(s_ids[j])
                if s_id < 0:
                    out[:, j] = 0.0
                else:
                    out[:, j] = self.cached_slabs[s_id][:, int(offs[j])]
            return out
        _decode_sscm_into(self.X[:, cols_i64], out, force_f64=False, nt=self.nt)
        return out


def minkowski_graph_discrepancy(
    X_norm: sscm.SSCMMatrix,
    knn_idx: np.ndarray,
    *,
    p_minkowski: int = 3,
    slab_cols: int = 256,
    n_threads: int = 8,
    stream_only: bool = False,
) -> np.ndarray:
    """Compute exact Minkowski $L_p$ graph-lag discrepancy across all columns of `X_norm` in `[N, B]` slabs."""
    X_f32 = X_norm if X_norm.dtype == np.dtype("float32") else X_norm.astype(np.float32)
    knn_c = np.ascontiguousarray(knn_idx, dtype=np.int32)
    budget = 0 if stream_only else (128 << 20)
    store = _TileSlabStore(X_f32, slab_cols=slab_cols, n_threads=n_threads, cache_budget_bytes=budget)
    return store.minkowski_lag(knn_c, int(p_minkowski))


def _project_panel_pcs(X_panel: np.ndarray, n_cols: int, n_pcs: int) -> np.ndarray:
    """Project `X_panel[:, :n_cols]` to `n_pcs` principal components when `n_cols > n_pcs`."""
    sub = X_panel[:, :n_cols]
    if n_cols <= n_pcs:
        return np.ascontiguousarray(sub, dtype=np.float32)
    sub64 = sub.astype(np.float64)
    mean = sub64.mean(axis=0)
    centered = sub64 - mean[None, :]
    cov = centered.T @ centered
    cov = 0.5 * (cov + cov.T)
    _, evecs = scipy.linalg.eigh(cov, subset_by_index=(n_cols - n_pcs, n_cols - 1))
    proj = centered @ evecs[:, ::-1]
    return np.ascontiguousarray(proj, dtype=np.float32)


def _knn_overlap_fraction(knn_a: np.ndarray, knn_b: np.ndarray) -> float:
    """Mean per-cell Jaccard/recall fraction `|N_a(i) cap N_b(i)| / k`."""
    N, k = knn_a.shape
    sa = np.sort(knn_a, axis=1)
    sb = np.sort(knn_b, axis=1)
    # Vectorized merge intersection across small sorted rows (k <= 32 typically)
    hits = np.zeros(N, dtype=np.int32)
    for m in range(k):
        hits += np.any(sb == sa[:, m : m + 1], axis=1)
    return float(hits.sum()) / float(max(N * k, 1))


def genebasis_panel(
    data: Any,
    n_genes: int = 50,
    *,
    k: int = 5,
    p_minkowski: int = 3,
    n_pcs: int = 50,
    candidate_genes: Sequence[int | str] | np.ndarray | None = None,
    stat_type: str = "idle",
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> PanelResult:
    """Select an unsupervised manifold-preserving panel via `geneBasis` (Missarova et al. 2021).

    Uses `sscm.linalg.pca`, a tiled C11 + Accelerate `cblas_sgemm` Euclidean kNN kernel, and
    multi-threaded L1-slabbed Minkowski $L_p$ graph-lag discrepancies with zero `[N, G]` residual allocation.
    """
    t0 = time.perf_counter()
    _validate_sscm_input(data, layer=layer)
    nt = max(1, int(n_threads))
    if p_minkowski < 1:
        raise ValueError(f"p_minkowski must be >= 1, got {p_minkowski}")
    if stat_type not in ("idle", "sd", "zscore", "norm_rand"):
        raise ValueError(f"stat_type must be 'idle', 'sd', 'zscore', or 'norm_rand', got {stat_type!r}")

    with sscm.num_threads(nt):
        pm = _prepare_sscm_panel_input(data, layer=layer)
        N = pm.n_obs
        if N < 2 or k < 1 or k >= N:
            raise ValueError(f"Require N >= 2 and 1 <= k < N, got N={N}, k={k}")

        cand_idx = _resolve_candidate_indices(pm, candidate_genes)
        G_cand = len(cand_idx)
        P = int(n_genes)
        if P < 1 or P > G_cand:
            raise ValueError(f"n_genes={P} must be in [1, len(candidate_genes)={G_cand}]")

        X_cand_norm = pm.X_norm if G_cand == pm.n_vars and np.array_equal(cand_idx, np.arange(pm.n_vars)) else pm.X_norm[:, cand_idx]
        n_pcs_eff = max(1, min(int(n_pcs), N - 1, G_cand))

        # 1. True kNN graph from compressed SSCM PCA
        X_pca_true = _pca_sscm(X_cand_norm, n_pcs_eff, int(seed), nt)
        knn_true, _ = _c11_knn_euclidean(X_pca_true, int(k), nt)

        # 2. Tile-Column float32 slabs + baseline True Minkowski L_p discrepancies
        X_cand_f32 = X_cand_norm.astype(np.float32)
        slab_store = _TileSlabStore(X_cand_f32, slab_cols=256, n_threads=nt)
        d_true = slab_store.minkowski_lag(knn_true, int(p_minkowski))

        inv_scale: np.ndarray | None = None
        if stat_type in ("sd", "zscore"):
            _, col_vars = X_cand_norm.mean_var(axis=0, correction=1)
            stds = np.sqrt(np.maximum(np.asarray(col_vars, dtype=np.float64), 0.0))
            inv_scale = np.where(stds > 1e-12, 1.0 / stds, 0.0)

        # 3. Greedy outer loop t = 1 .. P
        X_panel = np.empty((N, P), dtype=np.float32)
        knn_rand = _sample_random_knn_graph(N, int(k), int(seed))
        d_rand = slab_store.minkowski_lag(knn_rand, int(p_minkowski))
        rand_excess_mean = max(float(np.mean(np.maximum(d_rand - d_true, 0.0))), 1e-12)
        if stat_type == "norm_rand":
            gap_r = np.maximum(d_rand - d_true, 0.0)
            inv_scale = np.where(gap_r > 1e-12, 1.0 / gap_r, 0.0)

        chosen_local = np.empty(P, dtype=np.int64)
        chosen_mask = np.zeros(G_cand, dtype=bool)
        pick_scores = np.empty(P, dtype=np.float64)
        pick_d_sel = np.empty(P, dtype=np.float64)
        step_manifold_scores = np.empty(P + 1, dtype=np.float64)

        knn_sel = knn_rand
        d_sel = d_rand

        for step in range(P):
            if step > 0:
                prev_g = int(chosen_local[step - 1])
                slab_store.extract_single_col_into(prev_g, X_panel[:, step - 1])
                if stat_type == "zscore" and inv_scale is not None:
                    X_panel[:, step - 1] *= np.float32(inv_scale[prev_g])
                emb = _project_panel_pcs(X_panel, step, int(n_pcs))
                knn_sel, _ = _c11_knn_euclidean(emb, int(k), nt)
                d_sel = slab_store.minkowski_lag(knn_sel, int(p_minkowski))

            cur_excess = float(np.mean(np.maximum(d_sel - d_true, 0.0)))
            step_manifold_scores[step] = 1.0 - cur_excess / rand_excess_mean

            diff = d_sel - d_true
            obj = diff if inv_scale is None else (diff * inv_scale)
            obj_masked = obj.copy()
            obj_masked[chosen_mask] = -np.inf
            best_g = int(np.argmax(obj_masked))

            chosen_local[step] = best_g
            chosen_mask[best_g] = True
            pick_scores[step] = float(obj[best_g])
            pick_d_sel[step] = float(d_sel[best_g])

        # Final panel graph after adding the P-th gene
        last_g = int(chosen_local[P - 1])
        slab_store.extract_single_col_into(last_g, X_panel[:, P - 1])
        if stat_type == "zscore" and inv_scale is not None:
            X_panel[:, P - 1] *= np.float32(inv_scale[last_g])
        emb_final = _project_panel_pcs(X_panel, P, int(n_pcs))
        knn_final, _ = _c11_knn_euclidean(emb_final, int(k), nt)
        d_final = slab_store.minkowski_lag(knn_final, int(p_minkowski))
        final_excess = float(np.mean(np.maximum(d_final - d_true, 0.0)))
        step_manifold_scores[P] = 1.0 - final_excess / rand_excess_mean
        final_overlap = _knn_overlap_fraction(knn_true, knn_final)

        gene_denom = np.maximum(d_rand - d_true, 1e-12)
        final_gene_scores = np.clip(1.0 - np.maximum(d_final - d_true, 0.0) / gene_denom, 0.0, 1.0)

    selected_indices = cand_idx[chosen_local]
    selected_genes = [str(pm.var_names[i]) for i in selected_indices]
    scores_df = pd.DataFrame(
        {
            "gene": selected_genes,
            "gene_index": selected_indices,
            "rank": np.arange(1, P + 1, dtype=np.int64),
            "score": pick_scores,
            "minkowski_true": d_true[chosen_local],
            "minkowski_sel_at_pick": pick_d_sel,
            "manifold_score": step_manifold_scores[1:],
            "final_gene_score": final_gene_scores[chosen_local],
        }
    )

    runtime_s = time.perf_counter() - t0
    return PanelResult(
        method="geneBasis",
        selected_indices=selected_indices,
        selected_genes=selected_genes,
        scores=scores_df,
        runtime_s=runtime_s,
        extra={
            "k": int(k),
            "p_minkowski": int(p_minkowski),
            "n_pcs": int(n_pcs_eff),
            "stat_type": stat_type,
            "step_manifold_scores": step_manifold_scores,
            "final_manifold_score": float(step_manifold_scores[P]),
            "final_knn_overlap": final_overlap,
            "minkowski_true_all": d_true,
            "minkowski_rand_all": d_rand,
            "minkowski_final_all": d_final,
            "candidate_indices": cand_idx,
        },
    )


# ============================================================================================================
# SCMER (`UmapL1` Similarity-Preserving L1 Feature Selection via OWL-QN + C11 Laplacian Slab Gradients)
# ============================================================================================================


def scmer_laplacian_gradient(
    X_norm: sscm.SSCMMatrix,
    A_csr: sp.spmatrix | sp.sparray,
    *,
    slab_cols: int = 256,
    n_threads: int = 8,
    force_f64: bool = False,
) -> np.ndarray:
    """Evaluate exact Graph-Laplacian gradient `(X**2).T @ r - 2 * diag(X.T @ A @ X)` in Tile-Column slabs.

    Equals `sum_{i, j} A_{ij} * (X_{ig} - X_{jg})^2` for any sparse matrix `A_csr` (`[N, N]`), including
    signed attractive/repulsive edge matrices where `sum(A) == 0`, with zero edge-by-gene allocation.
    """
    N, G = int(X_norm.shape[0]), int(X_norm.shape[1])
    a_mat = sp.csr_matrix(A_csr)
    if a_mat.shape != (N, N):
        raise ValueError(f"A_csr shape {a_mat.shape} != ({N}, {N})")
    if not a_mat.has_canonical_format:
        a_mat = a_mat.copy()
        a_mat.sum_duplicates()

    indptr = np.ascontiguousarray(a_mat.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(a_mat.indices, dtype=np.int32)
    dat = np.ascontiguousarray(a_mat.data, dtype=np.float64)
    r_vec = np.ascontiguousarray(
        np.asarray(a_mat.sum(axis=1), dtype=np.float64).ravel()
        + np.asarray(a_mat.sum(axis=0), dtype=np.float64).ravel(),
        dtype=np.float64,
    )

    nt = max(1, int(n_threads))
    use_f64 = bool(force_f64 or X_norm.dtype == np.dtype("float64"))
    if not use_f64:
        store = _TileSlabStore(X_norm.astype(np.float32), slab_cols=slab_cols, n_threads=nt, cache_budget_bytes=0)
        return store.laplacian_quadform(indptr, indices, dat, r_vec)

    X64 = X_norm if X_norm.dtype == np.dtype("float64") else X_norm.astype(np.float64)
    out = np.zeros(G, dtype=np.float64)
    slab_specs = _build_col_slabs(X64, int(slab_cols), elem_sz=8)
    if not slab_specs:
        return out
    max_b = max(len(sel) for _, sel in slab_specs)
    slab_buf = np.empty((N, max_b), dtype=np.float64)
    tmp_out = np.empty(max_b, dtype=np.float64)

    with sscm.num_threads(nt):
        for out_pos, sel_cols in slab_specs:
            b = len(sel_cols)
            vb = slab_buf if b == max_b else np.empty((N, b), dtype=np.float64)
            _decode_sscm_into(X64[:, sel_cols], vb, force_f64=True, nt=nt)
            tb = tmp_out[:b]
            _C.laplacian_quadform_slab(vb, indptr, indices, dat, r_vec, tb, N, b, 1, nt)
            out[out_pos] = tb
    return out


def _build_scmer_reference_edges(
    X_pca: np.ndarray,
    k: int,
    seed: int,
    n_threads: int,
    neg_per_pos: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct sorted undirected positive + negative edge set and canonical upper-triangular CSR layout."""
    N = int(X_pca.shape[0])
    knn_idx, knn_d2 = _c11_knn_euclidean(X_pca, int(k), int(n_threads))
    rho = np.empty(N, dtype=np.float64)
    sigma = np.empty(N, dtype=np.float64)
    _C.umap_smooth_knn_f64(knn_d2, rho, sigma, N, int(k), int(n_threads))

    dists = np.sqrt(np.maximum(knn_d2.astype(np.float64), 0.0))
    gaps = np.maximum(dists - rho[:, None], 0.0)
    p_dir = np.exp(-gaps / sigma[:, None])

    rows = np.repeat(np.arange(N, dtype=np.int32), k)
    cols = knn_idx.reshape(-1)
    w_dir = p_dir.reshape(-1)
    p_csr = sp.csr_matrix((w_dir, (rows, cols)), shape=(N, N))
    # Fuzzy t-conorm symmetrization: P + P.T - P * P.T
    p_sym = p_csr + p_csr.T - p_csr.multiply(p_csr.T)
    p_upper = sp.triu(p_sym, k=1).tocoo()

    pos_u = p_upper.row.astype(np.int32)
    pos_v = p_upper.col.astype(np.int32)
    pos_p = p_upper.data.astype(np.float64)
    m_pos = len(pos_u)

    total_pairs = N * (N - 1) // 2
    max_neg = max(0, total_pairs - m_pos)

    if max_neg == 0:
        edge_u = pos_u
        edge_v = pos_v
        p_raw = pos_p
        gamma = np.ones(m_pos, dtype=np.float64)
    elif total_pairs <= 65536 and max_neg <= neg_per_pos * m_pos * 2:
        # Small N: exact all-pairs graph (zero sampling noise!)
        iu, iv = np.triu_indices(N, k=1)
        full_p = np.asarray(p_sym[iu, iv], dtype=np.float64).ravel()
        edge_u = iu.astype(np.int32)
        edge_v = iv.astype(np.int32)
        p_raw = full_p
        gamma = np.ones(len(edge_u), dtype=np.float64)
    else:
        target_neg = min(max_neg, int(neg_per_pos) * m_pos)
        rng = np.random.default_rng(seed)
        pos_keys = pos_u.astype(np.int64) * N + pos_v.astype(np.int64)
        pos_keys_sorted = np.sort(pos_keys)

        # Oversample slightly to filter collisions & positive edges in 1 vectorized pass
        n_draw = int(target_neg * 1.25) + 64
        ru = rng.integers(0, N, size=n_draw, dtype=np.int64)
        rv = rng.integers(0, N - 1, size=n_draw, dtype=np.int64)
        rv += (rv >= ru).astype(np.int64)
        u_lo = np.minimum(ru, rv)
        v_hi = np.maximum(ru, rv)
        cand_keys = np.unique(u_lo * N + v_hi)

        idx_in_pos = np.searchsorted(pos_keys_sorted, cand_keys)
        in_pos = (idx_in_pos < len(pos_keys_sorted)) & (pos_keys_sorted[np.minimum(idx_in_pos, len(pos_keys_sorted) - 1)] == cand_keys)
        neg_keys = cand_keys[~in_pos]
        if len(neg_keys) > target_neg:
            perm = rng.choice(len(neg_keys), size=target_neg, replace=False)
            perm.sort()
            neg_keys = neg_keys[perm]

        neg_u = (neg_keys // N).astype(np.int32)
        neg_v = (neg_keys % N).astype(np.int32)
        m_neg = len(neg_u)
        gamma_neg = float(max_neg) / float(max(m_neg, 1))

        all_u = np.concatenate([pos_u, neg_u])
        all_v = np.concatenate([pos_v, neg_v])
        all_p = np.concatenate([pos_p, np.zeros(m_neg, dtype=np.float64)])
        all_g = np.concatenate([np.ones(m_pos, dtype=np.float64), np.full(m_neg, gamma_neg, dtype=np.float64)])

        # Lexicographic sort by (u, v) so edge array IS directly canonical upper-triangular CSR!
        sort_keys = all_u.astype(np.int64) * N + all_v.astype(np.int64)
        order = np.argsort(sort_keys, kind="mergesort")
        edge_u = np.ascontiguousarray(all_u[order], dtype=np.int32)
        edge_v = np.ascontiguousarray(all_v[order], dtype=np.int32)
        p_raw = np.ascontiguousarray(all_p[order], dtype=np.float64)
        gamma = np.ascontiguousarray(all_g[order], dtype=np.float64)

    # Ensure sorted (u, v) for exact CSR mapping
    sort_keys = edge_u.astype(np.int64) * N + edge_v.astype(np.int64)
    if np.any(sort_keys[1:] < sort_keys[:-1]):
        order = np.argsort(sort_keys, kind="mergesort")
        edge_u = np.ascontiguousarray(edge_u[order], dtype=np.int32)
        edge_v = np.ascontiguousarray(edge_v[order], dtype=np.int32)
        p_raw = np.ascontiguousarray(p_raw[order], dtype=np.float64)
        gamma = np.ascontiguousarray(gamma[order], dtype=np.float64)

    p_sum = float(p_raw.sum())
    p_tilde = np.ascontiguousarray(p_raw / max(p_sum, 1e-300), dtype=np.float64)
    indptr_A = np.ascontiguousarray(np.searchsorted(edge_u, np.arange(N + 1)), dtype=np.int64)
    indices_A = edge_v  # identical view!
    return edge_u, edge_v, p_tilde, gamma, indptr_A, indices_A


def _scmer_pseudo_grad(w: np.ndarray, grad_smooth: np.ndarray, l1: float) -> np.ndarray:
    """Exact OWL-QN pseudo-gradient on the non-negative orthant `w >= 0`."""
    g_l1 = grad_smooth + l1
    return np.where(w > 0.0, g_l1, np.minimum(0.0, g_l1))


def _owlqn_subspace_solve(
    X_work: np.ndarray,
    w_sub_init: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    p_tilde: np.ndarray,
    gamma: np.ndarray,
    indptr_A: np.ndarray,
    indices_A: np.ndarray,
    l1: float,
    l2: float,
    max_steps: int,
    n_threads: int,
    tol: float = 1e-6,
    obj_trace: list[float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray, int]:
    """Run L-BFGS (`m=10`) OWL-QN on working set `X_work` (`float32[N, W]`)."""
    N, W = X_work.shape
    M_edges = len(edge_u)
    w = w_sub_init.copy()
    alpha = np.empty(M_edges, dtype=np.float64)
    dummy_x = np.empty(1, dtype=np.float32)
    dummy_w = np.empty(1, dtype=np.float64)

    def eval_loss_and_grad(w_vec: np.ndarray, need_grad: bool) -> tuple[float, np.ndarray | None]:
        act = np.flatnonzero(w_vec > 0.0)
        n_act = len(act)
        if n_act == 0:
            kl = float(
                _C.scmer_forward_kl_f32(
                    dummy_x, dummy_w, edge_u, edge_v, p_tilde, gamma, alpha,
                    N, 0, M_edges, 1 if need_grad else 0, n_threads,
                )
            )
        else:
            x_act = np.ascontiguousarray(X_work[:, act], dtype=np.float32)
            w_act = np.ascontiguousarray(w_vec[act], dtype=np.float64)
            kl = float(
                _C.scmer_forward_kl_f32(
                    x_act, w_act, edge_u, edge_v, p_tilde, gamma, alpha,
                    N, n_act, M_edges, 1 if need_grad else 0, n_threads,
                )
            )
        obj = kl + l1 * float(w_vec.sum()) + l2 * float(np.dot(w_vec, w_vec))
        if not need_grad:
            return obj, None

        r_vec = np.ascontiguousarray(
            np.bincount(edge_u, weights=alpha, minlength=N)
            + np.bincount(edge_v, weights=alpha, minlength=N),
            dtype=np.float64,
        )
        grad_kl = np.empty(W, dtype=np.float64)
        # Chunk W by 512 if W > 512
        for c0 in range(0, W, 512):
            c1 = min(c0 + 512, W)
            sub_s = X_work if (c0 == 0 and c1 == W) else np.ascontiguousarray(X_work[:, c0:c1], dtype=np.float32)
            tb = grad_kl[c0:c1]
            _C.laplacian_quadform_slab(sub_s, indptr_A, indices_A, alpha, r_vec, tb, N, c1 - c0, 0, n_threads)
        grad_smooth = grad_kl + (2.0 * l2) * w_vec
        return obj, grad_smooth

    obj, grad_s = eval_loss_and_grad(w, True)
    assert grad_s is not None
    if obj_trace is not None and len(obj_trace) == 0:
        obj_trace.append(float(obj))

    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    m_hist = 10
    steps_done = 0

    for _ in range(max_steps):
        pg = _scmer_pseudo_grad(w, grad_s, l1)
        pg_inf = float(np.max(np.abs(pg))) if W > 0 else 0.0
        if pg_inf <= tol:
            break

        # Two-loop L-BFGS recursion on steepest descent direction `-pg`
        q = -pg.copy()
        k_h = len(s_hist)
        alphas_lbfgs = np.empty(k_h, dtype=np.float64)
        for i in range(k_h - 1, -1, -1):
            a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas_lbfgs[i] = a_i
            q -= a_i * y_hist[i]
        if k_h > 0:
            ys = float(np.dot(y_hist[-1], s_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma_k = ys / max(yy, 1e-30)
            direction = gamma_k * q
        else:
            # Scale initial step so max delta_w is O(1)
            direction = q / max(pg_inf, 1e-6)
        for i in range(k_h):
            b_i = rho_hist[i] * float(np.dot(y_hist[i], direction))
            direction += s_hist[i] * (alphas_lbfgs[i] - b_i)

        # OWL-QN orthant alignment (`sign(d_g) == sign(-pg_g)`)
        direction = np.where(direction * (-pg) > 0.0, direction, 0.0)
        if not np.any(direction != 0.0):
            direction = -pg / max(pg_inf, 1e-6)

        # Backtracking projected line search onto non-negative orthant `w >= 0`
        step_sz = 1.0
        accepted = False
        w_new = w
        for _ls in range(20):
            w_cand = np.maximum(0.0, w + step_sz * direction)
            dw = w_cand - w
            dir_deriv = float(np.dot(pg, dw))
            if dir_deriv >= 0.0:
                step_sz *= 0.5
                continue
            cand_obj, _ = eval_loss_and_grad(w_cand, False)
            if cand_obj <= obj + 1e-4 * dir_deriv:
                w_new = w_cand
                accepted = True
                break
            step_sz *= 0.5

        if not accepted:
            # Reset stale curvature history and backtrack along steepest pseudo-gradient `-pg`
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            sd_dir = -pg / max(pg_inf, 1.0)
            sd_step = 1.0
            for _sd in range(32):
                w_cand = np.maximum(0.0, w + sd_step * sd_dir)
                dw = w_cand - w
                dir_deriv = float(np.dot(pg, dw))
                if dir_deriv >= 0.0:
                    sd_step *= 0.5
                    continue
                cand_obj, _ = eval_loss_and_grad(w_cand, False)
                if cand_obj <= obj + 1e-4 * dir_deriv and cand_obj < obj:
                    w_new = w_cand
                    accepted = True
                    break
                sd_step *= 0.5
            if not accepted:
                break

        obj_eval, grad_new = eval_loss_and_grad(w_new, True)
        assert grad_new is not None
        steps_done += 1
        s_k = w_new - w
        y_k = grad_new - grad_s
        sy = float(np.dot(s_k, y_k))
        if sy > 1e-14:
            if len(s_hist) >= m_hist:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)

        rel_drop = abs(obj - obj_eval) / max(abs(obj), 1e-12)
        w = w_new
        obj = obj_eval
        grad_s = grad_new
        if obj_trace is not None:
            obj_trace.append(float(obj))
        if rel_drop < 1e-12 and float(np.max(np.abs(_scmer_pseudo_grad(w, grad_s, l1)))) <= tol:
            break

    # Ensure `alpha` reflects final `w`
    _, _ = eval_loss_and_grad(w, True)
    return w, obj, alpha, steps_done


def _solve_scmer_global_kkt(
    slab_store: _TileSlabStore,
    w_init: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    p_tilde: np.ndarray,
    gamma: np.ndarray,
    indptr_A: np.ndarray,
    indices_A: np.ndarray,
    l1: float,
    l2: float,
    target_k: int,
    max_iter: int,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Working-set OWL-QN with exact all-gene C11 slabbed Laplacian KKT verification."""
    N, G = slab_store.N, slab_store.G
    M_edges = len(edge_u)
    w = w_init.copy()
    alpha = np.empty(M_edges, dtype=np.float64)
    dummy_x = np.empty(1, dtype=np.float32)
    dummy_w = np.empty(1, dtype=np.float64)

    def all_gene_eval(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        act = np.flatnonzero(w_vec > 0.0)
        if len(act) == 0:
            kl = float(
                _C.scmer_forward_kl_f32(
                    dummy_x, dummy_w, edge_u, edge_v, p_tilde, gamma, alpha,
                    N, 0, M_edges, 1, n_threads,
                )
            )
        else:
            x_act = slab_store.extract_cols(act)
            w_act = np.ascontiguousarray(w_vec[act], dtype=np.float64)
            kl = float(
                _C.scmer_forward_kl_f32(
                    x_act, w_act, edge_u, edge_v, p_tilde, gamma, alpha,
                    N, len(act), M_edges, 1, n_threads,
                )
            )
        r_vec = np.ascontiguousarray(
            np.bincount(edge_u, weights=alpha, minlength=N)
            + np.bincount(edge_v, weights=alpha, minlength=N),
            dtype=np.float64,
        )
        grad_kl = slab_store.laplacian_quadform(indptr_A, indices_A, alpha, r_vec)
        grad_s = grad_kl + (2.0 * l2) * w_vec
        obj = kl + l1 * float(w_vec.sum()) + l2 * float(np.dot(w_vec, w_vec))
        return obj, grad_s

    obj, grad_all = all_gene_eval(w)
    obj_trace: list[float] = [float(obj)]
    work_cap = min(G, max(min(4 * target_k, 384), 2 * target_k, 128))
    total_budget = max(1, int(max_iter))
    inner_chunk = max(12, min(35, total_budget))
    steps_used = 0
    kkt_tol = 1e-6

    while steps_used < total_budget:
        pg_all = _scmer_pseudo_grad(w, grad_all, l1)
        if float(np.max(np.abs(pg_all))) <= kkt_tol:
            break

        # Keep 100% of strictly positive weights so subspace objective == global objective!
        work_mask = w > 0.0
        inact_viol = np.flatnonzero((~work_mask) & (pg_all < -kkt_tol))
        if len(inact_viol) > 0:
            top_v = inact_viol[np.argsort(pg_all[inact_viol])[:work_cap]]
            work_mask[top_v] = True
        if not np.any(work_mask):
            extra = np.argsort(grad_all)[: min(G, max(2 * target_k, 16))]
            work_mask[extra] = True

        work_idx = np.flatnonzero(work_mask)
        X_work = slab_store.extract_cols(work_idx)
        rem_steps = min(inner_chunk, total_budget - steps_used)
        w_sub, _, _, used = _owlqn_subspace_solve(
            X_work,
            w[work_idx],
            edge_u,
            edge_v,
            p_tilde,
            gamma,
            indptr_A,
            indices_A,
            l1,
            l2,
            rem_steps,
            n_threads,
            tol=kkt_tol,
            obj_trace=obj_trace,
        )
        w[work_idx] = w_sub
        obj, grad_all = all_gene_eval(w)
        if float(np.max(np.abs(_scmer_pseudo_grad(w, grad_all, l1)))) <= kkt_tol:
            break
        if used == 0:
            break
        steps_used += used

    return w, grad_all, obj, np.asarray(obj_trace, dtype=np.float64)


def scmer_panel(
    data: Any,
    n_genes: int = 50,
    *,
    k: int = 15,
    l1_penalty: float | None = None,
    l2_penalty: float = 1e-4,
    max_iter: int = 100,
    n_pcs: int = 50,
    candidate_genes: Sequence[int | str] | np.ndarray | None = None,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> PanelResult:
    """Select an unsupervised manifold-preserving marker panel via `SCMER` (`UmapL1`, Liang et al. 2021).

    Optimizes non-negative feature weights `w >= 0` under L1 + L2 regularization via OWL-QN using:
    - Support-pruned `O(E * |A_t|)` C11 forward KL evaluation on active genes `w_g > 0`, and
    - Exact C11 Graph-Laplacian slabbed gradients `(X**2).T @ r - 2 * diag(X.T @ A @ X)` across all genes.
    """
    t0 = time.perf_counter()
    nt = max(1, int(n_threads))

    with sscm.num_threads(nt):
        pm = _prepare_sscm_panel_input(data, layer=layer)
        N = pm.n_obs
        if N < 3 or k < 1 or k >= N:
            raise ValueError(f"Require N >= 3 and 1 <= k < N, got N={N}, k={k}")

        cand_idx = _resolve_candidate_indices(pm, candidate_genes)
        G_cand = len(cand_idx)
        P = int(n_genes)
        if P < 1 or P > G_cand:
            raise ValueError(f"n_genes={P} must be in [1, len(candidate_genes)={G_cand}]")

        X_cand_raw_norm = pm.X_norm if G_cand == pm.n_vars and np.array_equal(cand_idx, np.arange(pm.n_vars)) else pm.X_norm[:, cand_idx]
        # Unit-variance column scaling (`c_post`, 0 B copy, preserves sparsity; mean cancels in (X_i - X_j)^2 & centered PCA!)
        _, col_vars = X_cand_raw_norm.mean_var(axis=0, correction=1)
        stds = np.sqrt(np.maximum(np.asarray(col_vars, dtype=np.float64).ravel(), 0.0))
        nz_stds = stds[stds > 1e-12]
        std_floor = float(np.percentile(nz_stds, 50)) if len(nz_stds) > 0 else 1.0
        inv_std = np.where(stds > 1e-12, 1.0 / np.maximum(stds, std_floor), 0.0)
        X_cand_norm = X_cand_raw_norm * inv_std[None, :]

        n_pcs_eff = max(1, min(int(n_pcs), N - 1, G_cand, max(2, N // 6)))

        X_pca_ref = _pca_sscm(X_cand_norm, n_pcs_eff, int(seed), nt)
        edge_u, edge_v, p_tilde, gamma, indptr_A, indices_A = _build_scmer_reference_edges(
            X_pca_ref, int(k), int(seed), nt
        )

        X_cand_f32 = X_cand_norm.astype(np.float32)
        slab_store = _TileSlabStore(X_cand_f32, slab_cols=256, n_threads=nt)

        w_zero = np.zeros(G_cand, dtype=np.float64)
        l2 = max(0.0, float(l2_penalty))
        tune_history: list[dict[str, float | int]] = []

        if l1_penalty is not None:
            chosen_l1 = max(0.0, float(l1_penalty))
            w_opt, grad_final, obj_final, obj_history = _solve_scmer_global_kkt(
                slab_store, w_zero, edge_u, edge_v, p_tilde, gamma,
                indptr_A, indices_A, chosen_l1, l2, P, int(max_iter), nt
            )
            tune_history.append({"l1": chosen_l1, "nnz": int(np.sum(w_opt > 0.0)), "loss": float(obj_final)})
        else:
            # Exact critical threshold lambda_max = max_g(-grad_KL(0)) via 1 slabbed Laplacian pass
            alpha0 = np.empty(len(edge_u), dtype=np.float64)
            _C.scmer_forward_kl_f32(
                np.empty(1, dtype=np.float32), np.empty(1, dtype=np.float64),
                edge_u, edge_v, p_tilde, gamma, alpha0, N, 0, len(edge_u), 1, nt
            )
            r0 = np.ascontiguousarray(
                np.bincount(edge_u, weights=alpha0, minlength=N)
                + np.bincount(edge_v, weights=alpha0, minlength=N),
                dtype=np.float64,
            )
            neg_g0 = -slab_store.laplacian_quadform(indptr_A, indices_A, alpha0, r0)
            pos_drives = np.sort(np.maximum(neg_g0, 0.0))[::-1]
            lam_max = max(float(pos_drives[0]), 1e-6)

            hi = lam_max * 0.95
            pivot = float(pos_drives[min(G_cand - 1, P)])
            lo = max(pivot * 0.65 if pivot > 0.0 else lam_max * 0.05, lam_max * 1e-4)
            if lo >= hi:
                lo = hi * 0.2

            # Fast subspace screening pool for bisection probes, followed by exact global KKT solve
            w_pool_sz = min(G_cand, max(min(4 * P, 384), P + max(64, P // 2), 160))
            pool_idx = np.sort(np.argsort(-neg_g0, kind="mergesort")[:w_pool_sz])
            X_pool = slab_store.extract_cols(pool_idx)
            tune_steps = max(15, min(int(max_iter) // 3, 22))

            best_w_pool = np.zeros(w_pool_sz, dtype=np.float64)
            best_l1 = lo
            best_gap = G_cand + 1

            def _probe_l1(l1_val: float, w_seed_pool: np.ndarray) -> int:
                nonlocal best_w_pool, best_l1, best_gap
                wp, objp, _, _ = _owlqn_subspace_solve(
                    X_pool, w_seed_pool, edge_u, edge_v, p_tilde, gamma,
                    indptr_A, indices_A, l1_val, l2, tune_steps, nt
                )
                nnz_t = int(np.sum(wp > 1e-10))
                tune_history.append({"l1": float(l1_val), "nnz": nnz_t, "loss": float(objp)})
                gap = (nnz_t - P) if nnz_t >= P else (P - nnz_t) + G_cand // 2
                if gap < best_gap:
                    best_gap = gap
                    best_w_pool = wp
                    best_l1 = l1_val
                return nnz_t

            w_zero_pool = np.zeros(w_pool_sz, dtype=np.float64)
            nnz_lo = _probe_l1(lo, w_zero_pool)
            for _ in range(4):
                if nnz_lo >= P:
                    break
                hi = lo
                lo *= 0.25
                nnz_lo = _probe_l1(lo, best_w_pool)

            tol_cnt = max(3, P // 8)
            if not (P <= nnz_lo <= P + tol_cnt):
                for _ in range(7):
                    mid = float(0.5 * (lo + hi)) if (hi / max(lo, 1e-12) < 4.0) else float(np.sqrt(lo * hi))
                    nnz_mid = _probe_l1(mid, w_zero_pool)
                    if P <= nnz_mid <= P + tol_cnt:
                        break
                    if nnz_mid > P:
                        lo = mid
                    else:
                        hi = mid

            # Full-dataset global KKT verification & polish across all G_cand genes
            chosen_l1 = best_l1
            w_seed_full = np.zeros(G_cand, dtype=np.float64)
            w_seed_full[pool_idx] = best_w_pool
            polish_iters = max(30, min(int(max_iter), 60))
            w_opt, grad_final, obj_final, obj_history = _solve_scmer_global_kkt(
                slab_store, w_seed_full, edge_u, edge_v, p_tilde, gamma,
                indptr_A, indices_A, chosen_l1, l2, P, polish_iters, nt
            )

    # Scale-free lexicographic rank: positive weights descending first, then strongest negative gradient
    is_pos_w = w_opt > 1e-12
    top_local = np.lexsort((
        np.arange(G_cand, dtype=np.int64),
        grad_final,
        -w_opt,
        ~is_pos_w,
    ))[:P]

    selected_indices = cand_idx[top_local]
    selected_genes = [str(pm.var_names[i]) for i in selected_indices]
    scores_df = pd.DataFrame(
        {
            "gene": selected_genes,
            "gene_index": selected_indices,
            "rank": np.arange(1, P + 1, dtype=np.int64),
            "weight": w_opt[top_local],
            "score": w_opt[top_local],
            "grad_smooth": grad_final[top_local],
        }
    )

    runtime_s = time.perf_counter() - t0
    return PanelResult(
        method="SCMER",
        selected_indices=selected_indices,
        selected_genes=selected_genes,
        scores=scores_df,
        runtime_s=runtime_s,
        extra={
            "k": int(k),
            "l1_penalty": float(chosen_l1),
            "l2_penalty": float(l2),
            "final_objective": float(obj_final),
            "objective_history": obj_history,
            "nnz_weights": int(np.sum(w_opt > 1e-10)),
            "weights_all": w_opt,
            "grad_smooth_all": grad_final,
            "candidate_indices": cand_idx,
            "n_edges": int(len(edge_u)),
            "tune_history": tune_history,
        },
    )
