"""Behavioral and numerical accuracy tests for `sscm_methods.wilcoxon` vs SciPy `mannwhitneyu`."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

import sscm
from sscm_methods import wilcoxon

def _structured_count_matrix(seed: int = 42, n_rows: int = 240, n_cols: int = 90) -> sp.csr_matrix:
    """Generate a count matrix with orthogonal gene modules so top PCs have well-separated singular values."""
    rng = np.random.default_rng(seed)
    rates = rng.uniform(0.05, 0.25, size=(n_rows, n_cols))
    # 5 orthogonal cell-state / gene-module blocks with distinct amplitudes so top-4 PCs have clean spectral gaps
    amps = [48.0, 30.0, 18.0, 10.5, 5.0]
    r_step = max(n_rows // 5, 1)
    c_step = max(n_cols // 5, 1)
    for f, amp in enumerate(amps):
        r0, r1 = f * r_step, (n_rows if f == 4 else (f + 1) * r_step)
        c0, c1 = f * c_step, (n_cols if f == 4 else (f + 1) * c_step)
        u_f = rng.uniform(0.6, 1.4, size=(r1 - r0, 1))
        v_f = rng.uniform(0.6, 1.4, size=(1, c1 - c0))
        rates[r0:r1, c0:c1] += amp * (u_f @ v_f)
    counts = rng.poisson(rates).astype(np.int32)
    drop = rng.random(counts.shape) < 0.65
    counts[drop] = 0
    return sp.csr_matrix(counts)


def _scipy_wilcoxon_oracle(
    dense: np.ndarray, gid: np.ndarray, K: int, ref_group: int, tie_correct: bool
) -> np.ndarray:
    from scipy.stats import rankdata

    G = dense.shape[1]
    out = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        if ref_group >= 0 and k == ref_group:
            continue
        if ref_group < 0:
            # vs-rest: unselected observations (`gid == -1`) are excluded consistently with `group_reduce` & `illico`.
            sub_d = dense
            m1 = gid == k
            m2 = (gid >= 0) & (gid != k)
        else:
            sub_d = dense
            m1 = gid == k
            m2 = gid == ref_group
        n1 = int(m1.sum())
        n2 = int(m2.sum())
        if n1 == 0 or n2 == 0:
            continue
        if tie_correct:
            # Verify directly against `scipy.stats.mannwhitneyu(..., use_continuity=False)`!
            a = sub_d[m1]
            b = sub_d[m2]
            res = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=False, axis=0)
            mu = 0.5 * n1 * n2
            # Compute signed z from U1 and ranks
            comb = np.vstack([a, b])
            ranks = rankdata(comb, axis=0, method="average")
            u1 = ranks[:n1].sum(axis=0) - n1 * (n1 + 1.0) * 0.5
            N_tot = float(n1 + n2)
            tie_t = np.zeros(G, dtype=np.float64)
            for j in range(G):
                _, cnts = np.unique(comb[:, j], return_counts=True)
                t = cnts[cnts > 1].astype(np.float64)
                tie_t[j] = np.sum(t**3 - t)
            var_u = (n1 * n2 / 12.0) * ((N_tot + 1.0) - tie_t / (N_tot * (N_tot - 1.0)))
            z = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
            # Cross-check U statistic against scipy.stats.mannwhitneyu!
            np.testing.assert_allclose(u1, res.statistic, rtol=1e-12, atol=1e-12)
            out[k] = z
        else:
            comb = np.vstack([sub_d[m1], sub_d[m2]])
            ranks = rankdata(comb, axis=0, method="average")
            u1 = ranks[:n1].sum(axis=0) - n1 * (n1 + 1.0) * 0.5
            mu = 0.5 * n1 * n2
            var_u = n1 * n2 * (n1 + n2 + 1.0) / 12.0
            out[k] = (u1 - mu) / np.sqrt(var_u)
    return out


@pytest.mark.parametrize("ref_group", [-1, 1])
@pytest.mark.parametrize("tie_correct", [True, False])
@pytest.mark.parametrize("mode", ["raw", "log1p_colshift", "group_offset_fallback"])
def test_wilcoxon_matches_scipy_mannwhitneyu(ref_group: int, tie_correct: bool, mode: str):
    rng = np.random.default_rng(314)
    N, G, K = 150, 48, 4
    csr = _structured_count_matrix(seed=88, n_rows=N, n_cols=G)
    gid = rng.integers(-1, K, size=N, dtype=np.int32)  # includes `-1` excluded cells

    if mode == "raw":
        X = sscm.SSCMMatrix(csr, dtype=np.float64)
    elif mode == "log1p_colshift":
        # Constant-across-rows column shift preserves exact within-column ranks -> uses fast C kernel!
        r_w = rng.uniform(0.6, 1.8, size=(N, 1))
        col_shift = rng.normal(0.0, 1.0, size=(1, G))
        X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64) * r_w) - col_shift
    else:
        # Row-varying GroupOffset changes cross-batch ranks -> uses bounded column-chunk fallback!
        b_id = rng.integers(0, 3, size=N, dtype=np.int32)
        b_tab = rng.normal(0.0, 0.5, size=(3, G))
        X = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float64)).add_group_offset(b_id, b_tab, subtract=True)

    dense = X.toarray()
    expected = _scipy_wilcoxon_oracle(dense, gid, K, ref_group, tie_correct)
    with sscm.decode_limit(40_000):
        got = wilcoxon(X, gid, K, ref_group=ref_group, tie_correct=tie_correct)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11)


def test_pca_and_gram_matrix_explicit_gram_dtype_controls():
    csr = _structured_count_matrix(seed=303, n_rows=200, n_cols=64)
    rng = np.random.default_rng(303)
    r_w = rng.uniform(0.5, 2.0, size=(200, 1)).astype(np.float32)

    X32 = np.log1p(sscm.SSCMMatrix(csr, dtype=np.float32) * r_w)
    X64 = X32.astype(np.float64)

    ref64 = X64.toarray()
    gram_exact = ref64.T @ ref64

    # 1. `gram_dtype="float64"` on a `float32` view forces exact `float64` `dsyrk`/`gram_csr`!
    g_auto_32, cs_auto_32 = sscm.linalg.gram_matrix(X32, gram_dtype="auto")
    g_f64_on_32, cs_f64_on_32 = sscm.linalg.gram_matrix(X32, gram_dtype="float64")
    g_f32_on_64, cs_f32_on_64 = sscm.linalg.gram_matrix(X64, gram_dtype="float32")

    np.testing.assert_allclose(g_f64_on_32, gram_exact, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cs_f64_on_32, ref64.sum(axis=0), rtol=1e-12, atol=1e-12)
    # `gram_dtype="float32"` on `X64` matches `gram_dtype="auto"` on `X32` (both run shifted `ssyrk`)
    np.testing.assert_allclose(g_f32_on_64, g_auto_32, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cs_f32_on_64, cs_auto_32, rtol=1e-12, atol=1e-12)

    # 2. `sscm.linalg.pca(..., gram_dtype="float64")` on `X32` achieves float64-exact singular values (`< 1e-11` vs SVD)
    res_f64 = sscm.linalg.pca(X32, n_components=5, svd_solver="covariance_eigh", gram_dtype="float64", dtype=np.float64)
    res_f32 = sscm.linalg.pca(X64, n_components=5, svd_solver="covariance_eigh", gram_dtype="float32", dtype=np.float64)
    _, s_ref, _ = scipy.linalg.svd(ref64 - ref64.mean(axis=0, keepdims=True), full_matrices=False)
    np.testing.assert_allclose(res_f64.singular_values, s_ref[:5], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_f32.singular_values, s_ref[:5], rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="gram_dtype"):
        sscm.linalg.pca(X32, n_components=3, gram_dtype="float16")  # type: ignore[arg-type]


def test_wilcoxon_rank_dtype_float64_vs_view_float32_ties():
    """Verify `rank_dtype='view'` preserves `float32` rounding ties while `rank_dtype='float64'` breaks them."""
    # Construct two distinct row multipliers whose `log1p(1 * r_i)` values differ in `float64`
    # (`log1p(1.0)` vs `log1p(1.0 + 1e-10)`) yet round to the EXACT SAME `float32` value!
    N, G, K = 40, 8, 2
    counts = np.zeros((N, G), dtype=np.int32)
    counts[:20, 0] = 1
    counts[20:30, 0] = 2
    r_mult = np.ones((N, 1), dtype=np.float64)
    r_mult[:10, 0] = 1.0
    r_mult[10:20, 0] = 1.0 + 1e-10  # distinct in float64, identical in float32 after log1p!

    gid = np.zeros(N, dtype=np.int32)
    gid[10:25] = 1

    X_f32 = np.log1p(sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float32) * r_mult).astype(np.float32)
    csr_f32_dense = X_f32.tocsr().toarray().astype(np.float64)
    f64_dense = np.log1p(sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float64) * r_mult).toarray()
    # Confirm the two dense representations genuinely have different tie counts on column 0!
    assert len(np.unique(csr_f32_dense[:20, 0])) == 1
    assert len(np.unique(f64_dense[:20, 0])) == 2

    z_f64 = wilcoxon(X_f32, gid, K, rank_dtype="float64")
    z_view = wilcoxon(X_f32, gid, K, rank_dtype="view")

    exp_f64 = _scipy_wilcoxon_oracle(f64_dense, gid, K, -1, True)
    exp_view = _scipy_wilcoxon_oracle(csr_f32_dense, gid, K, -1, True)

    assert not np.allclose(exp_f64[:, 0], exp_view[:, 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(z_f64, exp_f64, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(z_view, exp_view, rtol=1e-13, atol=1e-13)

    with pytest.raises(ValueError, match="rank_dtype"):
        wilcoxon(X_f32, gid, K, rank_dtype="invalid")  # type: ignore[arg-type]
