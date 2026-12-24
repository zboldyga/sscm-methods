"""Tests for `ops_wilcoxon.h` scoped Pass-2 per-slot scratch & fast column sort:
- Scoped per-slot Pass-2 scratch in `sscm_wilcoxon` (`0` per-column `malloc`s AND `0 B` retained `SSCM_POOL` heap/RSS)
- `n <= 48` in-place insertion sort + `diff`-skip `uint32_t cnt[256]` radix sort (`diff == 0` constant-key shortcut)
- Exact parity on `vs_rest` (`ref_group = -1`) and `vs_reference` (`ref_group >= 0`), `tie_correct = True/False`,
  signed (`c_post < 0`) + implicit zero + positive entries, `tile_height in (1, 16)`, wide multi-window `G = 9000`,
  and high-`nnz` columns (`max_col_nnz >= 500,000`).
"""

from __future__ import annotations

import gc
import os
import platform

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, rankdata

import sscm
from sscm_methods import wilcoxon


def _current_rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except ImportError:
        pass
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru) if platform.system() == "Darwin" else int(ru) * 1024
    return 0


def _darwin_heap_in_use() -> int | None:
    if platform.system() != "Darwin":
        return None
    import ctypes

    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class _MallocStats(ctypes.Structure):
        _fields_ = [
            ("blocks_in_use", ctypes.c_uint),
            ("size_in_use", ctypes.c_size_t),
            ("max_size_in_use", ctypes.c_size_t),
            ("size_allocated", ctypes.c_size_t),
        ]

    st_m = _MallocStats()
    libc.malloc_zone_statistics(None, ctypes.byref(st_m))
    return int(st_m.size_in_use)


def _wilcoxon_oracle(dense: np.ndarray, gid: np.ndarray, K: int, ref_group: int, tie_correct: bool) -> np.ndarray:
    G = dense.shape[1]
    out = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        if ref_group >= 0 and k == ref_group:
            continue
        m1 = gid == k
        m2 = ((gid >= 0) & (gid != k)) if ref_group < 0 else (gid == ref_group)
        n1, n2 = int(m1.sum()), int(m2.sum())
        if n1 == 0 or n2 == 0:
            continue
        a, b = dense[m1], dense[m2]
        comb = np.vstack([a, b])
        ranks = rankdata(comb, axis=0, method="average")
        u1 = ranks[:n1].sum(axis=0) - 0.5 * n1 * (n1 + 1.0)
        mu = 0.5 * n1 * n2
        N_tot = float(n1 + n2)
        if tie_correct:
            res = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic", use_continuity=False, axis=0)
            np.testing.assert_allclose(u1, res.statistic, rtol=1e-12, atol=1e-12)
            tie_t = np.zeros(G, dtype=np.float64)
            for j in range(G):
                _, cnts = np.unique(comb[:, j], return_counts=True)
                t = cnts[cnts > 1].astype(np.float64)
                tie_t[j] = np.sum(t**3 - t)
            var_u = (n1 * n2 / 12.0) * ((N_tot + 1.0) - tie_t / (N_tot * (N_tot - 1.0)))
            out[k] = np.where(var_u > 0.0, (u1 - mu) / np.sqrt(np.maximum(var_u, 1e-300)), 0.0)
        else:
            var_u = n1 * n2 * (N_tot + 1.0) / 12.0
            out[k] = (u1 - mu) / np.sqrt(var_u)
    return out


@pytest.mark.parametrize("ref_group", [-1, 2])
@pytest.mark.parametrize("tie_correct", [True, False])
def test_wilcoxon_scoped_scratch_and_sort_regimes(ref_group: int, tie_correct: bool) -> None:
    """Exercise scoped Pass-2 slot scratch, `nnz <= 48` insertion sort, `diff == 0` constant-key shortcut,
    `uint32_t` radix sort, unsorted/empty/`-1` groups, negative values, and `tile_height in (1, 16)`."""
    rng = np.random.default_rng(909)
    N, G, K = 320, 128, 6
    dense_u32 = np.zeros((N, G), dtype=np.uint32)

    for c in range(G):
        if c % 5 == 0:
            pass  # Empty column (`nnz == 0`)
        elif c % 5 == 1:
            nnz = (c % 48) + 1  # `1 <= nnz <= 48`, in-place insertion sort (`b_tmp == 0`)
            rows = rng.choice(N, size=nnz, replace=False)
            dense_u32[rows, c] = rng.integers(1, 20, size=nnz, dtype=np.uint32)
        elif c % 5 == 2:
            rows = rng.choice(N, size=95, replace=False)  # `diff == 0ULL` constant-key shortcut on raw view!
            dense_u32[rows, c] = 1
        elif c % 5 == 3:
            rows = rng.choice(N, size=180, replace=False)  # `uint32_t cnt[256]` byte-skip radix sort
            dense_u32[rows, c] = rng.integers(1, 500, size=180, dtype=np.uint32)
        else:
            dense_u32[:, c] = rng.integers(1, 50, size=N, dtype=np.uint32)  # Fully dense (`nnz == N`)

    gid = rng.choice(np.array([-1, 0, 1, 2, 3, 5], dtype=np.int32), size=N)
    gid[:5] = np.array([2, 0, -1, 5, 1], dtype=np.int32)

    for tile_height in (1, 16):
        st = sscm.Store.from_csr(sp.csr_matrix(dense_u32), cut_step=64, tile_height=tile_height, validate=True)
        X_raw = sscm.SSCMMatrix(st, dtype=np.float64)
        exp_raw = _wilcoxon_oracle(dense_u32.astype(np.float64), gid, K, ref_group, tie_correct)
        with sscm.num_threads(4):
            got_raw = wilcoxon(X_raw, gid, K, ref_group=ref_group, tie_correct=tie_correct)
        np.testing.assert_allclose(got_raw, exp_raw, rtol=1e-12, atol=1e-12)

        sf = rng.uniform(0.5, 2.0, size=(N, 1))
        c_signed = rng.uniform(-2.0, 2.0, size=(1, G))
        Y = np.log1p(X_raw * sf) * c_signed
        exp = _wilcoxon_oracle(Y.toarray(), gid, K, ref_group, tie_correct)
        with sscm.num_threads(4):
            got = wilcoxon(Y, gid, K, ref_group=ref_group, tie_correct=tie_correct)
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(got[4], np.zeros(G, dtype=np.float64))


def test_wilcoxon_wide_multi_window_and_high_nnz_no_pool_rss_retention() -> None:
    """Verify multi-window slot growth (`G = 9000`) AND zero retained `SSCM_POOL` heap/RSS on `max_col_nnz >= 500,000`."""
    rng = np.random.default_rng(777)
    # Part 1: Wide multi-window `G = 9000` (`> M_max = 4096`) where later window has higher `max_col_nnz`
    N_w, G_w, K_w = 240, 9000, 5
    sp_w = sp.random(N_w, G_w, density=0.015, format="csr", random_state=rng, dtype=np.float64).tolil()
    sp_w[:, 6500] = rng.integers(1, 20, size=(N_w, 1))
    sp_csr = sp_w.tocsr()
    sp_csr.data = rng.integers(1, 15, size=sp_csr.nnz, dtype=np.int32).astype(np.float64)
    X_w = np.log1p(sscm.SSCMMatrix(sp_csr.astype(np.int32), dtype=np.float32)).astype(np.float32)
    gid_w = rng.integers(0, K_w, size=N_w, dtype=np.int32)
    with sscm.num_threads(4):
        got_w = wilcoxon(X_w, gid_w, K_w, rank_dtype="view")
    chk_cols = np.unique(np.append(np.linspace(0, G_w - 1, 35, dtype=np.int64), 6500))
    exp_w = _wilcoxon_oracle(X_w[:, chk_cols].toarray().astype(np.float64), gid_w, K_w, -1, True)
    np.testing.assert_allclose(got_w[:, chk_cols], exp_w, rtol=1e-12, atol=1e-12)

    # Part 2: High-`nnz` columns (`N = 560,000, G = 8`, `col_nnz[0] = 540,000`, `col_nnz[1..7] = 560,000 >= 500,000`)
    # Pooling Pass-2 scratch in `SSCM_POOL` permanently retained ~80-95 MiB across 8 worker threads!
    N_hi, G_hi, K_hi = 560_000, 8, 4
    indptr = np.arange(0, (N_hi + 1) * G_hi, G_hi, dtype=np.int64)
    indices = np.tile(np.arange(G_hi, dtype=np.int32), N_hi)
    data = rng.integers(1, 50, size=N_hi * G_hi, dtype=np.int32)
    data[0 : 20_000 * G_hi : G_hi] = 0
    csr_hi = sp.csr_matrix((data, indices, indptr), shape=(N_hi, G_hi))
    csr_hi.eliminate_zeros()
    X_hi = np.log1p(sscm.SSCMMatrix(csr_hi, dtype=np.float64) * rng.uniform(0.8, 1.5, size=(N_hi, 1)))
    del csr_hi, indptr, indices, data
    gid_hi = rng.integers(0, K_hi, size=N_hi, dtype=np.int32)

    with sscm.num_threads(8):
        _ = X_hi.sum(axis=0)
    gc.collect()

    heap_before = _darwin_heap_in_use()
    rss_before = _current_rss_bytes()
    with sscm.num_threads(8):
        got_hi = wilcoxon(X_hi, gid_hi, K_hi, ref_group=-1, tie_correct=True)
        got_hi_ref = wilcoxon(X_hi, gid_hi, K_hi, ref_group=0, tie_correct=True)
    gc.collect()
    heap_after = _darwin_heap_in_use()
    rss_after_first = _current_rss_bytes()

    with sscm.num_threads(8):
        for r in range(1, K_hi):
            _ = wilcoxon(X_hi, gid_hi, K_hi, ref_group=r, tie_correct=True)
    gc.collect()
    rss_after_repeat = _current_rss_bytes()

    dense_sub = X_hi[:, :2].toarray()
    exp_hi = _wilcoxon_oracle(dense_sub, gid_hi, K_hi, -1, True)
    exp_hi_ref = _wilcoxon_oracle(dense_sub, gid_hi, K_hi, 0, True)
    np.testing.assert_allclose(got_hi[:, :2], exp_hi, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(got_hi_ref[:, :2], exp_hi_ref, rtol=1e-11, atol=1e-11)

    if heap_before is not None and heap_after is not None:
        heap_delta_mb = (heap_after - heap_before) / (1024.0 * 1024.0)
        assert heap_delta_mb < 1.0, f"Retained C heap after high-nnz wilcoxon: {heap_delta_mb:.3f} MiB"
    if platform.system() == "Linux" and os.path.exists("/proc/self/status") and rss_before > 0:
        retained_mb = (rss_after_first - rss_before) / (1024.0 * 1024.0)
        assert retained_mb < 16.0, f"Retained Linux VmRSS after high-nnz wilcoxon: {retained_mb:.2f} MiB"
    if rss_after_first > 0 and rss_after_repeat > 0:
        repeat_growth_mb = (rss_after_repeat - rss_after_first) / (1024.0 * 1024.0)
        assert repeat_growth_mb < 8.0, f"RSS grew across repeated high-nnz wilcoxon calls: {repeat_growth_mb:.2f} MiB"
