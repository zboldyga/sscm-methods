"""Zero-copy SSCM-only input validation and structured result types for `sscm_methods`.

Strictly accepts SSCM-backed inputs (`sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM transform views,
or `anndata.AnnData` whose `.X` / `.layers[layer]` is an `SSCMMatrix`). Non-SSCM matrices (e.g.
`scipy.sparse` CSR/CSC or `numpy.ndarray`) are rejected with a clear `TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import sscm


@dataclass
class PreparedMatrix:
    """Normalized zero-copy handle exposing both raw integer counts (`X_raw`) and lazy `log1p` view (`X_norm`)."""

    X_raw: sscm.SSCMMatrix
    X_norm: Any  # lazy `log1p((X_raw / lib_size) * target_sum)` `float64`/`float32` SSCM expression
    store: sscm.Store
    n_obs: int
    n_vars: int
    nnz: int
    lib_sizes: np.ndarray        # float64[n_obs] exact row UMI totals
    cell_nnz: np.ndarray         # int64[n_obs] exact expressed gene counts per cell (CDR * n_vars)
    cdr: np.ndarray              # float64[n_obs] Cellular Detection Rate in [0, 1]
    obs_names: np.ndarray | None
    var_names: np.ndarray | None
    obs: pd.DataFrame | None
    target_sum: float = 1e4

    def tile_col_slabs(self, max_slab_cols: int = 512) -> list[tuple[int, int]]:
        """Return contiguous stored/source column slabs `[c0, c1)` of width `<= max_slab_cols`."""
        G = self.n_vars
        return [(c0, min(c0 + max_slab_cols, G)) for c0 in range(0, G, max_slab_cols)]


def prepare_matrix(
    data: Any,
    *,
    layer: str | None = None,
    target_sum: float = 1e4,
    size_factors: np.ndarray | None = None,
) -> PreparedMatrix:
    """Validate and wrap an SSCM-backed matrix into a zero-copy `PreparedMatrix`.

    - Accepts `sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM transform views, or `AnnData` whose
      `.X` / `.layers[layer]` is an `SSCMMatrix` (`O(1)` zero-copy view construction).
    - Non-SSCM inputs (`scipy.sparse` CSR/CSC, `numpy.ndarray`) raise `TypeError`.
    """
    obs_df: pd.DataFrame | None = None
    obs_names: np.ndarray | None = None
    var_names: np.ndarray | None = None

    raw_obj = data
    if hasattr(data, "n_obs") and hasattr(data, "n_vars") and hasattr(data, "obs"):
        # AnnData-like container (must hold an SSCMMatrix in `.layers[layer]`, `.layers['counts']`, or `.X`)
        obs_df = data.obs
        obs_names = np.asarray(data.obs_names)
        var_names = np.asarray(data.var_names)
        if layer is not None:
            raw_obj = data.layers[layer]
        elif "counts" in getattr(data, "layers", {}) and isinstance(data.layers["counts"], sscm.SSCMMatrix):
            raw_obj = data.layers["counts"]
        else:
            raw_obj = data.X

    if isinstance(raw_obj, sscm.Store):
        X_raw = sscm.SSCMMatrix(raw_obj, dtype=np.int32)
    elif isinstance(raw_obj, sscm.SSCMMatrix):
        if not raw_obj.is_identity:
            base = raw_obj._base_matrix()
            X_raw = sscm.SSCMMatrix(base._store, dtype=np.int32)
            if getattr(base, "_multi", None) is not None:
                m = base._multi
                base_ridx = np.empty(base._base_rows, dtype=np.int64)
                for p_idx in range(m.n_pipes):
                    out_r = m.formula_out_rows[p_idx]
                    base_ridx[out_r] = m.formula_store_rows[p_idx]
                X_raw = X_raw[base_ridx]
            elif base._row_idx is not None:
                X_raw = X_raw[base._row_idx]
            if base._col_idx is not None:
                X_raw = X_raw[:, base._col_idx]
            if raw_obj._T:
                X_raw = X_raw.T
        else:
            X_raw = raw_obj
    elif hasattr(raw_obj, "_store") and hasattr(raw_obj, "pipeline"):
        # Lazy transformed SSCM expression: recover underlying count matrix view
        st = raw_obj._store
        X_raw = sscm.SSCMMatrix(st, dtype=np.int32)
        if getattr(raw_obj, "_row_idx", None) is not None:
            X_raw = X_raw[raw_obj._row_idx]
        if getattr(raw_obj, "_col_idx", None) is not None:
            X_raw = X_raw[:, raw_obj._col_idx]
    else:
        raise TypeError(
            f"sscm_methods strictly requires an SSCM-backed matrix (sscm.SSCMMatrix, sscm.Store, "
            f"or AnnData backed by SSCMMatrix), got {type(raw_obj).__name__}. "
            f"Convert inputs via `sscm.SSCMMatrix(...)` or `sscm.read_h5ad(...)` first."
        )

    n_obs, n_vars = int(X_raw.shape[0]), int(X_raw.shape[1])
    lib_sizes = np.asarray(X_raw.sum(axis=1), dtype=np.float64).reshape(-1)
    cell_nnz = np.asarray(X_raw.getnnz(axis=1), dtype=np.int64).reshape(-1)
    cdr = cell_nnz.astype(np.float64) / float(max(n_vars, 1))

    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf.shape[0] != n_obs:
            raise ValueError(f"size_factors length {sf.shape[0]} != n_obs {n_obs}")
        inv_sf = np.divide(1.0, sf, out=np.ones_like(sf), where=sf > 0.0)
    else:
        inv_sf = np.divide(float(target_sum), lib_sizes, out=np.ones_like(lib_sizes), where=lib_sizes > 0.0)

    X_norm = np.log1p(X_raw.astype(np.float64) * inv_sf[:, None])
    if var_names is None:
        var_names = np.array([f"gene_{i}" for i in range(n_vars)], dtype=object)
    if obs_names is None:
        obs_names = np.array([f"cell_{i}" for i in range(n_obs)], dtype=object)

    return PreparedMatrix(
        X_raw=X_raw,
        X_norm=X_norm,
        store=X_raw._store,
        n_obs=n_obs,
        n_vars=n_vars,
        nnz=int(X_raw.nnz),
        lib_sizes=lib_sizes,
        cell_nnz=cell_nnz,
        cdr=cdr,
        obs_names=obs_names,
        var_names=var_names,
        obs=obs_df,
        target_sum=float(target_sum),
    )


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR adjustment preserving NaNs and `[0, 1]` bounds."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    q = ranked * (float(m) / np.arange(1, m + 1, dtype=np.float64))
    q = np.minimum.accumulate(q[::-1])[::-1]
    np.clip(q, 0.0, 1.0, out=q)
    inv = np.empty(m, dtype=np.intp)
    inv[order] = np.arange(m, dtype=np.intp)
    out[valid] = q[inv]
    return out


@dataclass
class DEResult:
    """Standardized Differential Expression output across all `sscm_methods.de` algorithms."""

    method: str
    table: pd.DataFrame  # Guaranteed columns: `gene`, `log2fc` (or `effect`), `stat`, `pval`, `padj`
    runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return self.table.copy()

    def significant(self, alpha: float = 0.05) -> pd.DataFrame:
        return self.table[self.table["padj"] <= alpha].sort_values("padj", kind="mergesort").reset_index(drop=True)


@dataclass
class PanelResult:
    """Standardized Marker / Spatial Probe Panel output across `sscm_methods.markers` algorithms."""

    method: str
    selected_indices: np.ndarray  # int64[k]
    selected_genes: list[str]
    scores: pd.DataFrame
    runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        return self.scores.copy()


@dataclass
class ClusteringResult:
    """Standardized Hierarchical / Validated Clustering output (e.g., `choir_clustering`)."""

    method: str
    labels: np.ndarray  # int32[n_obs]
    n_clusters: int
    merge_records: pd.DataFrame
    runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)
