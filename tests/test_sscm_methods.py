"""Unit tests for `sscm_methods` (`prepare_spatial_graph`, `spatial_lag`, `morans_i`, `wilcoxon`)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, rankdata

import sscm
import sscm_methods
from sscm_methods import morans_i, prepare_spatial_graph, spatial_lag, wilcoxon


def _reference_morans_i(x_dense: np.ndarray, w_csr: sp.csr_matrix) -> np.ndarray:
    n, g = x_dense.shape
    out = np.full(g, np.nan, dtype=np.float64)
    if n <= 1 or g == 0 or w_csr.nnz == 0:
        return out
    s0 = float(np.sum(w_csr.data, dtype=np.float64))
    if s0 == 0.0 or not np.isfinite(s0):
        return out
    z = x_dense.astype(np.float64) - x_dense.astype(np.float64).mean(axis=0, keepdims=True)
    wz = w_csr.astype(np.float64) @ z
    num = np.sum(z * wz, axis=0)
    den = np.sum(z * z, axis=0)
    valid = den > 0.0
    out[valid] = (float(n) / s0) * (num[valid] / den[valid])
    return out


def _reference_wilcoxon(
    dense: np.ndarray,
    gid: np.ndarray,
    n_groups: int,
    *,
    ref_group: int = -1,
    tie_correct: bool = True,
) -> np.ndarray:
    g_cols = dense.shape[1]
    out = np.zeros((n_groups, g_cols), dtype=np.float64)
    for k in range(n_groups):
        if ref_group >= 0 and k == ref_group:
            continue
        if ref_group < 0:
            m1 = gid == k
            m2 = (gid >= 0) & (gid != k)
        else:
            m1 = gid == k
            m2 = gid == ref_group
        n1 = int(m1.sum())
        n2 = int(m2.sum())
        if n1 == 0 or n2 == 0:
            continue
        a = dense[m1]
        b = dense[m2]
        comb = np.vstack([a, b])
        nan_cols = np.isnan(comb).any(axis=0)
        ok_cols = np.flatnonzero(~nan_cols)
        if np.any(nan_cols):
            out[k, nan_cols] = np.nan
        if len(ok_cols) == 0:
            continue
        comb_ok = comb[:, ok_cols]
        ranks = rankdata(comb_ok, axis=0, method="average")
        u1 = ranks[:n1].sum(axis=0) - n1 * (n1 + 1.0) * 0.5
        mu = 0.5 * n1 * n2
        n_tot = float(n1 + n2)
        if tie_correct:
            res = mannwhitneyu(
                a[:, ok_cols],
                b[:, ok_cols],
                alternative="two-sided",
                method="asymptotic",
                use_continuity=False,
                axis=0,
            )
            np.testing.assert_allclose(u1, res.statistic, rtol=1e-12, atol=1e-12)
            tie_t = np.zeros(len(ok_cols), dtype=np.float64)
            for j in range(len(ok_cols)):
                _, cnts = np.unique(comb_ok[:, j], return_counts=True)
                t = cnts[cnts > 1].astype(np.float64)
                if len(t) > 0:
                    tie_t[j] = np.sum(t**3 - t)
            var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_t / (n_tot * (n_tot - 1.0)))
        else:
            var_u = np.full(len(ok_cols), n1 * n2 * (n_tot + 1.0) / 12.0, dtype=np.float64)
        out[k, ok_cols] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
    return out


def test_exports_and_public_api_hygiene() -> None:
    assert {"morans_i", "prepare_spatial_graph", "spatial_lag", "wilcoxon"} <= set(sscm_methods.__all__)
    from sscm_methods._spatial import _ext as ext_mod

    assert ext_mod.C_API_VERSION == 1
    for fn_name in ("wilcoxon_slab", "morans_i_sparse", "csr_morans_slab"):
        assert callable(getattr(ext_mod, fn_name))

    pkg_dir = Path(sscm_methods.__file__).resolve().parent
    forbidden_core_calls = {"wilcoxon", "morans_i_sparse", "csr_morans_slab", "dense_f32_shifted"}
    for py_file in (pkg_dir / "_spatial.py", pkg_dir / "_wilcoxon.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert not node.attr.startswith("_"), f"Forbidden private attr .{node.attr} in {py_file.name}"
                if isinstance(node.value, ast.Name) and node.value.id == "M":
                    assert node.attr not in forbidden_core_calls, (
                        f"Forbidden legacy core call M.{node.attr} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("sscm."):
                assert node.module == "sscm._lib", f"Unexpected sscm submodule import {node.module} in {py_file.name}"


def test_prepare_spatial_graph_edge_cases() -> None:
    with pytest.raises(TypeError, match=r"scipy\.sparse"):
        prepare_spatial_graph(np.eye(4), 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must match"):
        prepare_spatial_graph(sp.eye(3, format="csr"), 4)

    # Duplicate coordinates + zero row + exact binary subnormal row (`2^-1050`) + decimal subnormal (`1e-315`)
    sub_u = math.ldexp(1.0, -1050)
    rows = np.array([0, 0, 0, 2, 2], dtype=np.int32)
    cols = np.array([1, 1, 2, 0, 3], dtype=np.int32)
    vals = np.array([1.0, 2.0, 1.0, sub_u, 3.0 * sub_u], dtype=np.float64)
    w_coo = sp.coo_matrix((vals, (rows, cols)), shape=(4, 4))
    w_rn = prepare_spatial_graph(w_coo, 4, row_normalize=True)
    assert isinstance(w_rn, sp.csr_matrix)
    dense = w_rn.toarray()
    np.testing.assert_allclose(dense[0], [0.0, 0.75, 0.25, 0.0], rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(dense[1], np.zeros(4))
    np.testing.assert_allclose(dense[2], [0.25, 0.0, 0.0, 0.75], rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(dense[3], np.zeros(4))

    w_dec = prepare_spatial_graph(
        sp.coo_matrix(([1e-315, 3e-315], ([0, 0], [0, 1])), shape=(2, 2)), 2, row_normalize=True
    )
    np.testing.assert_allclose(w_dec.toarray()[0], [0.25, 0.75], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("tile_height", [1, 16])
@pytest.mark.parametrize("dt", [np.float32, np.float64, np.uint32])
def test_morans_i_and_spatial_lag_all_paths(tile_height: int, dt: type) -> None:
    rng = np.random.default_rng(2026)
    n_obs, n_var = 180, 48
    counts = rng.poisson(0.5, size=(n_obs, n_var)).astype(np.int32)
    counts[:, 5] = 0  # constant zero column
    counts[:, 9] = 3  # constant non-zero column
    st = sscm.Store.from_csr(sp.csr_matrix(counts), cut_step=16, tile_height=tile_height)
    x_raw = sscm.SSCMMatrix(st, dtype=dt)

    w = sp.random(n_obs, n_obs, density=0.06, format="csr", random_state=42, dtype=np.float64)
    w.setdiag(0.0)
    w.eliminate_zeros()

    ref_raw = _reference_morans_i(x_raw.toarray(), w)
    rtol = 5e-5 if dt == np.float32 else 1e-11
    atol = 5e-5 if dt == np.float32 else 1e-11

    with sscm.decode_limit(8192):
        got_raw = morans_i(x_raw, w, slab_cols=8)
    np.testing.assert_allclose(got_raw, ref_raw, rtol=rtol, atol=atol, equal_nan=True)
    assert np.isnan(got_raw[5]) and np.isnan(got_raw[9])

    # Offset path + transposed path + multi-pipeline vstack path
    x_f = x_raw.astype(np.float64)
    x_off = x_f - x_f.mean(axis=0)
    np.testing.assert_allclose(morans_i(x_off, w, slab_cols=10), ref_raw, rtol=1e-11, atol=1e-11, equal_nan=True)

    w_var = sp.random(n_var, n_var, density=0.15, format="csr", random_state=7, dtype=np.float64)
    np.testing.assert_allclose(
        morans_i(x_f.T, w_var, slab_cols=12),
        _reference_morans_i(x_f.T.toarray(), w_var),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )

    x_multi = sscm.vstack([np.log1p(x_f[:90]), np.sqrt(x_f[90:])])
    np.testing.assert_allclose(
        morans_i(x_multi, w, slab_cols=9),
        _reference_morans_i(x_multi.toarray(), w),
        rtol=1e-11,
        atol=1e-11,
        equal_nan=True,
    )

    # Spatial lag (sparse CSR and dense with row_normalize=True)
    w_rn = prepare_spatial_graph(w, n_obs, row_normalize=True)
    lag_sp = spatial_lag(x_raw, w, row_normalize=True, dense=False)
    assert isinstance(lag_sp, sp.csr_matrix)
    np.testing.assert_allclose(lag_sp.toarray(), w_rn @ x_raw.toarray(), rtol=rtol, atol=atol)
    lag_dn = spatial_lag(x_off, w, row_normalize=True, dense=True)
    assert isinstance(lag_dn, np.ndarray)
    np.testing.assert_allclose(lag_dn, w_rn @ x_off.toarray(), rtol=1e-11, atol=1e-11)

    with sscm.decode_limit(32), pytest.raises(sscm.SSCMMemoryError):
        morans_i(x_raw, w)


@pytest.mark.parametrize("ref_group", [-1, 0])
@pytest.mark.parametrize("tie_correct", [True, False])
@pytest.mark.parametrize(
    "variant",
    ["raw", "const_col_offset", "row_varying_offset", "vstack_multi"],
)
def test_wilcoxon_vs_rankdata_all_paths(ref_group: int, tie_correct: bool, variant: str) -> None:
    rng = np.random.default_rng(31415)
    n_obs, n_var, n_groups = 144, 40, 4
    counts = rng.poisson(0.75, size=(n_obs, n_var)).astype(np.int32)
    counts[:, 3] = 0  # all-zero tied column
    counts[:, 7] = 5  # constant non-zero column
    st = sscm.Store.from_csr(sp.csr_matrix(counts), cut_step=16, tile_height=8)
    gid = rng.integers(-1, n_groups, size=n_obs, dtype=np.int32)  # includes `-1` excluded observations

    x_base = sscm.SSCMMatrix(st, dtype=np.float64)
    r_scale = rng.uniform(0.6, 1.7, size=(n_obs, 1))
    if variant == "raw":
        x_mat = x_base
        assert x_mat.core_view(force_f64=True, strip_constant_col_offset=True) is not None
    elif variant == "const_col_offset":
        # `LowRankOffset.from_col_vec` constant-across-rows offset -> stripped cleanly onto fast C kernel
        col_shift = rng.normal(0.0, 1.0, size=(1, n_var))
        x_mat = np.log1p(x_base * r_scale) - col_shift
        assert x_mat.has_offset
        assert x_mat.core_view(force_f64=True, strip_constant_col_offset=True) is not None
    elif variant == "row_varying_offset":
        # Row-varying offset alters cross-row ranks -> triggers chunked rankdata fallback
        b_id = rng.integers(0, 3, size=n_obs, dtype=np.int32)
        b_tab = rng.normal(0.0, 0.5, size=(3, n_var))
        x_mat = np.log1p(x_base * r_scale).add_group_offset(b_id, b_tab, subtract=True)
        assert x_mat.core_view(force_f64=True, strip_constant_col_offset=True) is None
    else:
        # `sscm.vstack` multi-pipeline matrix -> triggers chunked rankdata fallback
        mid = n_obs // 2
        x_mat = sscm.vstack([np.log1p(x_base[:mid] * r_scale[:mid]), np.sqrt(x_base[mid:] * r_scale[mid:])])
        assert x_mat.core_view(force_f64=True, strip_constant_col_offset=True) is None

    expected = _reference_wilcoxon(x_mat.toarray(), gid, n_groups, ref_group=ref_group, tie_correct=tie_correct)
    with sscm.decode_limit(32_768):
        got = wilcoxon(x_mat, gid, n_groups, ref_group=ref_group, tie_correct=tie_correct)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11, equal_nan=True)


def test_wilcoxon_rank_dtype_and_validation() -> None:
    # Construct two distinct row multipliers whose `log1p(1 * r_i)` values differ in `float64`
    # yet round to the exact same `float32` value.
    n_obs, n_var, n_groups = 40, 8, 2
    counts = np.zeros((n_obs, n_var), dtype=np.int32)
    counts[:20, 0] = 1
    counts[20:30, 0] = 2
    r_mult = np.ones((n_obs, 1), dtype=np.float64)
    r_mult[:10, 0] = 1.0
    r_mult[10:20, 0] = 1.0 + 1e-10

    gid = np.zeros(n_obs, dtype=np.int32)
    gid[10:25] = 1

    st = sscm.Store.from_csr(sp.csr_matrix(counts), cut_step=8, tile_height=1)
    x_f32 = np.log1p(sscm.SSCMMatrix(st, dtype=np.float32) * r_mult).astype(np.float32)
    csr_f32_dense = x_f32.tocsr().toarray().astype(np.float64)
    f64_dense = np.log1p(sscm.SSCMMatrix(st, dtype=np.float64) * r_mult).toarray()
    assert len(np.unique(csr_f32_dense[:20, 0])) == 1
    assert len(np.unique(f64_dense[:20, 0])) == 2

    z_f64 = wilcoxon(x_f32, gid, n_groups, rank_dtype="float64")
    z_view = wilcoxon(x_f32, gid, n_groups, rank_dtype="view")

    exp_f64 = _reference_wilcoxon(f64_dense, gid, n_groups, ref_group=-1, tie_correct=True)
    exp_view = _reference_wilcoxon(csr_f32_dense, gid, n_groups, ref_group=-1, tie_correct=True)
    assert not np.allclose(exp_f64[:, 0], exp_view[:, 0], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(z_f64, exp_f64, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(z_view, exp_view, rtol=1e-13, atol=1e-13)

    # `float32` Layer-1 + constant-column offset (`float64` offset view) preserves Layer-1 `float32` rounding ties
    col_off = np.array([[1e6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    x_f32_off = x_f32 + col_off
    z_off_view = wilcoxon(x_f32_off, gid, n_groups, rank_dtype="view")
    exp_off_view = _reference_wilcoxon(
        x_f32_off.toarray().astype(np.float64), gid, n_groups, ref_group=-1, tie_correct=True
    )
    np.testing.assert_allclose(z_off_view, exp_off_view, rtol=1e-13, atol=1e-13)

    # Validation guards
    with pytest.raises(TypeError, match="SSCMMatrix"):
        wilcoxon(counts, gid, n_groups)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="un-transposed"):
        wilcoxon(x_f32.T, np.zeros(n_var, dtype=np.int32), n_groups)
    with pytest.raises(ValueError, match="rank_dtype"):
        wilcoxon(x_f32, gid, n_groups, rank_dtype="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_groups"):
        wilcoxon(x_f32, gid, -1)
    with pytest.raises(ValueError, match="ref_group"):
        wilcoxon(x_f32, gid, n_groups, ref_group=n_groups)
    with pytest.raises(ValueError, match="group_id"):
        wilcoxon(x_f32, gid[:5], n_groups)
