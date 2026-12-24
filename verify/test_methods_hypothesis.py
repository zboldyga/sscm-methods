"""Standalone Hypothesis property-based verification suite for `sscm-methods` (`wilcoxon`, `morans_i`, `spatial_lag`)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import rankdata
import scipy.sparse as sp

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

import sscm  # noqa: E402
import sscm_methods  # noqa: E402


def _dense_wilcoxon_oracle(ora: np.ndarray, gid: np.ndarray, n_groups: int) -> np.ndarray:
    R, C = ora.shape
    out = np.zeros((n_groups, C), dtype=np.float64)
    mask = gid >= 0
    if not np.any(mask) or C == 0 or n_groups == 0:
        return out
    sub = ora[mask].astype(np.float64, copy=False)
    gv = gid[mask]
    n_f = float(len(gv))
    if n_f <= 1.0:
        return out
    ranks = rankdata(sub, axis=0, method="average")
    tie_term = np.zeros(C, dtype=np.float64)
    s_sub = np.sort(sub, axis=0)
    for j in range(C):
        _, cnts = np.unique(s_sub[:, j], return_counts=True)
        ties = cnts[cnts > 1].astype(np.float64)
        if len(ties) > 0:
            tie_term[j] = float(np.sum(ties**3 - ties))
    denom_tie = n_f * (n_f - 1.0)
    for k in range(n_groups):
        n1 = float(np.sum(gv == k))
        n2 = n_f - n1
        if n1 == 0.0 or n2 == 0.0:
            continue
        r_sum = ranks[gv == k].sum(axis=0)
        u1 = r_sum - n1 * (n1 + 1.0) * 0.5
        mu = 0.5 * n1 * n2
        var_u = (n1 * n2 / 12.0) * ((n_f + 1.0) - tie_term / denom_tie)
        out[k] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
    return out


def _dense_morans_i_oracle(ora: np.ndarray, w: sp.csr_matrix) -> np.ndarray:
    n_rows, n_cols = ora.shape
    out = np.full(n_cols, np.nan, dtype=np.float64)
    s0 = float(w.data.sum())
    if n_rows <= 1 or n_cols == 0 or w.nnz == 0 or s0 == 0.0:
        return out
    z = ora.astype(np.float64) - ora.astype(np.float64).mean(axis=0, keepdims=True)
    wz = w @ z
    num = np.sum(z * wz, axis=0)
    den = np.sum(z * z, axis=0)
    valid = den > 0.0
    out[valid] = (float(n_rows) / s0) * (num[valid] / den[valid])
    return out


@settings(max_examples=40, deadline=None)
@given(
    n_rows=st.integers(min_value=6, max_value=96),
    n_cols=st.integers(min_value=2, max_value=40),
    n_groups=st.integers(min_value=2, max_value=4),
    tile_height=st.sampled_from([1, 4, 16]),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_methods_wilcoxon_and_morans_i_hypothesis(
    n_rows: int, n_cols: int, n_groups: int, tile_height: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    raw = (rng.random((n_rows, n_cols)) < 0.2).astype(np.uint32) * rng.integers(1, 20, size=(n_rows, n_cols), dtype=np.uint32)
    raw[:, 0] = 0  # Ensure constant-zero column case
    mat = sscm.SSCMMatrix(sp.csr_matrix(raw), tile_height=tile_height)
    scales = rng.uniform(-2.0, 2.5, size=(n_rows, 1))
    view = (mat * scales).log1p() if np.all(scales >= 0.0) else (mat * scales)
    ora = view.toarray()

    gid = rng.integers(-1, n_groups, size=n_rows, dtype=np.int32)
    got_z = sscm_methods.wilcoxon(view, gid, n_groups)
    exp_z = _dense_wilcoxon_oracle(ora, gid, n_groups)
    np.testing.assert_allclose(got_z, exp_z, rtol=1e-9, atol=1e-9)

    rows_w = np.arange(n_rows, dtype=np.int32)
    cols_w = (rows_w + 1) % n_rows
    w_adj = sp.csr_matrix((np.ones(n_rows, dtype=np.float64), (rows_w, cols_w)), shape=(n_rows, n_rows))
    got_mi = sscm_methods.morans_i(view, w_adj, slab_cols=max(1, min(16, n_cols)))
    exp_mi = _dense_morans_i_oracle(ora, w_adj)
    np.testing.assert_allclose(got_mi, exp_mi, rtol=1e-9, atol=1e-9, equal_nan=True)
