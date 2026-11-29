r"""Stream 3 Benchmarks: Manifold-Preserving (`geneBasis`, `SCMER`) & Differentiable Concrete-Gate
(`PERSIST` Supervised & Unsupervised Hurdle) Panel Selection on SSCM (`N = 4,096, G = 2,048`).

Compares `sscm_methods.markers` (C11 + `pthread` + Apple Accelerate `cblas_sgemm` + ARM NEON over
compressed `SSCMMatrix`) against clean dense / SciPy CSR Python reference baselines, capping slow
baselines at <= 25s total and writing structured JSON + Markdown reports to:
  - `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream3_manifold_neural.json`
  - `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream3_manifold_neural.md`
"""

from __future__ import annotations

from pathlib import Path
import json
import platform
import time
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import sscm

from sscm_methods.markers import genebasis_panel, persist_panel, scmer_panel
from sscm_methods.markers.manifold import _build_scmer_reference_edges, _sample_random_knn_graph

OUT_DIR = Path("/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval")
OUT_JSON = OUT_DIR / "bench_stream3_manifold_neural.json"
OUT_MD = OUT_DIR / "bench_stream3_manifold_neural.md"


def make_realistic_manifold_atlas(
    n_obs: int = 4096,
    n_vars: int = 2048,
    n_classes: int = 8,
    density: float = 0.065,
    seed: int = 42,
) -> tuple[sscm.SSCMMatrix, sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray]:
    """Generate a realistic `4,096 x 2,048` NB count matrix with 8 cell types + smooth manifold programs."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, size=n_obs, dtype=np.int32)
    theta = (labels.astype(np.float64) + rng.uniform(0.0, 1.0, size=n_obs)) * (2.0 * np.pi / n_classes)

    # Heavy-tailed baseline expression probabilities (~6.5% overall density)
    base_prob = rng.lognormal(mean=-0.3, sigma=1.0, size=n_vars)
    base_prob = np.clip(base_prob / base_prob.mean() * density, 0.002, 0.55)

    nnz_per_row = rng.binomial(n_vars, density, size=n_obs)
    nnz_per_row = np.maximum(nnz_per_row, 8)
    total_nnz = int(nnz_per_row.sum())
    indptr = np.zeros(n_obs + 1, dtype=np.int32)
    np.cumsum(nnz_per_row, out=indptr[1:])

    cdf = np.cumsum(base_prob)
    cdf /= cdf[-1]
    cols = np.searchsorted(cdf, rng.random(total_nnz)).astype(np.int32)
    vals = (rng.negative_binomial(n=1, p=0.45, size=total_nnz) + 1).astype(np.int32)
    rows = np.repeat(np.arange(n_obs, dtype=np.int32), nnz_per_row)
    bg_csr = sp.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_vars), dtype=np.int32)
    bg_csr.sum_duplicates()

    # Plant 64 crisp class/manifold driver genes (0..63) + 256 downstream co-regulated program genes (64..319)
    sig_rows: list[np.ndarray] = []
    sig_cols: list[np.ndarray] = []
    sig_vals: list[np.ndarray] = []

    for c in range(n_classes):
        c_rows = np.flatnonzero(labels == c).astype(np.int32)
        # 8 primary markers per class (genes 0..63)
        for m in range(8):
            g = c * 8 + m
            keep = c_rows[rng.random(len(c_rows)) < 0.85]
            sig_rows.append(keep)
            sig_cols.append(np.full(len(keep), g, dtype=np.int32))
            sig_vals.append(rng.integers(4, 18, size=len(keep), dtype=np.int32))
        # 32 downstream program targets per class (genes 64..319)
        for m in range(32):
            g = 64 + c * 32 + m
            keep = c_rows[rng.random(len(c_rows)) < 0.50]
            sig_rows.append(keep)
            sig_cols.append(np.full(len(keep), g, dtype=np.int32))
            sig_vals.append(rng.integers(2, 10, size=len(keep), dtype=np.int32))

    # Smooth continuous manifold gradients on genes 320..351
    for m in range(32):
        g = 320 + m
        phase = 2.0 * np.pi * (m / 32.0)
        rate = 3.5 * np.exp(1.8 * np.cos(theta - phase) - 1.2)
        cnt = rng.poisson(rate).astype(np.int32)
        nz = np.flatnonzero(cnt > 0).astype(np.int32)
        sig_rows.append(nz)
        sig_cols.append(np.full(len(nz), g, dtype=np.int32))
        sig_vals.append(cnt[nz])

    sr = np.concatenate(sig_rows)
    sc = np.concatenate(sig_cols)
    sv = np.concatenate(sig_vals)
    sig_csr = sp.csr_matrix((sv, (sr, sc)), shape=(n_obs, n_vars), dtype=np.int32)

    X_raw_csr = (bg_csr + sig_csr).tocsr().astype(np.int32)
    X_raw_csr.sum_duplicates()
    X_raw_csr.sort_indices()

    X_sscm = sscm.SSCMMatrix(sscm.encode_csr(X_raw_csr), dtype=np.int32)
    lib = np.asarray(X_raw_csr.sum(axis=1), dtype=np.float64).ravel()
    inv_sf = np.where(lib > 0.0, 1e4 / lib, 1.0)
    X_norm_csr = (X_sscm.astype(np.float64) * inv_sf[:, None])
    X_norm_csr = np.log1p(X_norm_csr).astype(np.float32).tocsr()
    planted_drivers = np.arange(64, dtype=np.int64)
    return X_sscm, X_raw_csr, X_norm_csr, labels, planted_drivers


# ------------------------------------------------------------------------------------------------
# Clean Reference Baselines (Capped at <= 8s per baseline so total benchmark finishes fast)
# ------------------------------------------------------------------------------------------------


def _numpy_exact_knn(X_emb: np.ndarray, k: int) -> np.ndarray:
    """Reference NumPy Euclidean kNN with deterministic `(dist2, j)` tie-breaking excluding self."""
    X64 = np.asarray(X_emb, dtype=np.float64)
    N = X64.shape[0]
    norms = np.sum(X64 * X64, axis=1)
    knn = np.empty((N, k), dtype=np.int32)
    j_idx = np.arange(N, dtype=np.int32)
    for r0 in range(0, N, 512):
        r1 = min(r0 + 512, N)
        d2 = np.maximum(norms[r0:r1, None] + norms[None, :] - 2.0 * (X64[r0:r1] @ X64.T), 0.0)
        for m in range(r1 - r0):
            row_d2 = d2[m]
            row_d2[r0 + m] = np.inf
            # Stable argsort breaks exact ties (e.g. 0.0 on sparse 1-gene panels) by smaller j!
            order = np.argsort(row_d2, kind="mergesort")[: k + 16]
            diff = X64[r0 + m] - X64[order]
            ed2 = np.sum(diff * diff, axis=1)
            sub_ord = np.lexsort((j_idx[order], ed2))
            knn[r0 + m] = order[sub_ord[:k]]
    return knn


def baseline_genebasis_sparse_csr(
    X_norm_csr: sp.csr_matrix,
    n_genes: int = 50,
    k: int = 5,
    p_minkowski: int = 3,
    n_pcs: int = 50,
    seed: int = 42,
    time_cap_s: float = 4.0,
) -> dict[str, Any]:
    """Reference SciPy CSR `geneBasis` (`X_csr - W @ X_csr`, measuring fill-in & step cost)."""
    t0 = time.perf_counter()
    N, G = X_norm_csr.shape
    X_d64 = X_norm_csr.toarray().astype(np.float64)
    centered = X_d64 - X_d64.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(N - 1)
    _, evecs = scipy.linalg.eigh(cov, subset_by_index=(G - n_pcs, G - 1))
    X_pca = (centered @ evecs[:, ::-1]).astype(np.float32)

    knn_true = _numpy_exact_knn(X_pca, k)

    def build_w_csr(knn: np.ndarray) -> sp.csr_matrix:
        indptr = np.arange(0, (N + 1) * k, k, dtype=np.int32)
        dat = np.full(N * k, 1.0 / k, dtype=np.float32)
        return sp.csr_matrix((dat, knn.ravel(), indptr), shape=(N, N))

    def csr_minkowski(W: sp.csr_matrix) -> tuple[np.ndarray, int]:
        res = (X_norm_csr - (W @ X_norm_csr)).tocsc()
        ad = np.abs(res.data).astype(np.float64)
        p_val = ad * ad * ad if p_minkowski == 3 else ad ** p_minkowski
        counts = np.diff(res.indptr)
        sums = np.where(counts > 0, np.add.reduceat(p_val, np.minimum(res.indptr[:-1], max(len(p_val) - 1, 0))), 0.0)
        return np.cbrt(sums) if p_minkowski == 3 else sums ** (1.0 / p_minkowski), int(res.nnz)

    d_true, residual_nnz = csr_minkowski(build_w_csr(knn_true))
    t_init = time.perf_counter() - t0

    knn_rand = _sample_random_knn_graph(N, k, seed)
    selected: list[int] = []
    t_steps_start = time.perf_counter()
    completed_steps = 0

    for step in range(n_genes):
        if step == 0:
            knn_sel = knn_rand
        else:
            sub = X_norm_csr[:, selected].toarray()
            if sub.shape[1] > n_pcs:
                sc = sub - sub.mean(axis=0, keepdims=True)
                _, sev = scipy.linalg.eigh(sc.T @ sc, subset_by_index=(sub.shape[1] - n_pcs, sub.shape[1] - 1))
                sub = (sc @ sev[:, ::-1]).astype(np.float32)
            knn_sel = _numpy_exact_knn(sub, k)

        d_sel, _ = csr_minkowski(build_w_csr(knn_sel))
        diff = d_sel - d_true
        diff[selected] = -np.inf
        selected.append(int(np.argmax(diff)))
        completed_steps += 1
        if (time.perf_counter() - t0) >= time_cap_s and completed_steps >= 5:
            break

    elapsed_steps = time.perf_counter() - t_steps_start
    est_total_s = t_init + elapsed_steps * (float(n_genes) / float(completed_steps))
    return {
        "runtime_s": float(est_total_s),
        "measured_s": float(time.perf_counter() - t0),
        "completed_steps": completed_steps,
        "total_steps": n_genes,
        "extrapolated": completed_steps < n_genes,
        "residual_nnz_fill_in_ratio": float(residual_nnz / max(X_norm_csr.nnz, 1)),
        "selected_prefix": selected,
    }


def baseline_genebasis_dense_numpy(
    X_norm_csr: sp.csr_matrix,
    n_genes: int = 50,
    k: int = 5,
    p_minkowski: int = 3,
    n_pcs: int = 50,
    seed: int = 42,
    time_cap_s: float = 4.0,
) -> dict[str, Any]:
    """Reference Pre-Materialized Dense `float32` NumPy `geneBasis`."""
    t0 = time.perf_counter()
    N, G = X_norm_csr.shape
    X32 = X_norm_csr.toarray()
    X64 = X32.astype(np.float64)
    centered = X64 - X64.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(N - 1)
    _, evecs = scipy.linalg.eigh(cov, subset_by_index=(G - n_pcs, G - 1))
    X_pca = (centered @ evecs[:, ::-1]).astype(np.float32)

    knn_true = _numpy_exact_knn(X_pca, k)

    def build_w_f32(knn: np.ndarray) -> sp.csr_matrix:
        indptr = np.arange(0, (N + 1) * k, k, dtype=np.int32)
        dat = np.full(N * k, 1.0 / k, dtype=np.float32)
        return sp.csr_matrix((dat, knn.ravel(), indptr), shape=(N, N))

    def dense_minkowski(W: sp.csr_matrix) -> np.ndarray:
        diff = np.abs(X32 - (W @ X32))
        if p_minkowski == 3:
            return np.cbrt(np.sum(diff * diff * diff, axis=0, dtype=np.float64))
        return np.sum(diff ** p_minkowski, axis=0, dtype=np.float64) ** (1.0 / p_minkowski)

    d_true = dense_minkowski(build_w_f32(knn_true))
    t_init = time.perf_counter() - t0

    knn_rand = _sample_random_knn_graph(N, k, seed)
    selected: list[int] = []
    t_steps = time.perf_counter()
    completed = 0

    for step in range(n_genes):
        if step == 0:
            knn_sel = knn_rand
        else:
            sub = X32[:, selected]
            knn_sel = _numpy_exact_knn(sub, k)
        d_sel = dense_minkowski(build_w_f32(knn_sel))
        diff = d_sel - d_true
        diff[selected] = -np.inf
        selected.append(int(np.argmax(diff)))
        completed += 1
        if (time.perf_counter() - t0) >= time_cap_s and completed >= 6:
            break

    est_s = t_init + (time.perf_counter() - t_steps) * (float(n_genes) / float(completed))
    return {
        "runtime_s": float(est_s),
        "measured_s": float(time.perf_counter() - t0),
        "completed_steps": completed,
        "total_steps": n_genes,
        "extrapolated": completed < n_genes,
        "working_ram_bytes": int(N * G * 4 * 3),  # X32 + WX + diff
    }


def baseline_scmer_dense_pairwise(
    X_norm_csr: sp.csr_matrix,
    total_evals_target: int,
    k: int = 15,
    n_pcs: int = 50,
    seed: int = 42,
    time_cap_s: float = 4.0,
) -> dict[str, Any]:
    """Reference Dense Unpruned Pairwise-Edge `SCMER` (touching all `G` genes per OWL-QN step)."""
    t0 = time.perf_counter()
    N, G = X_norm_csr.shape
    X32 = X_norm_csr.toarray()
    stds = np.std(X32, axis=0, ddof=1)
    X32 = (X32 / np.where(stds > 1e-12, stds, 1.0)[None, :]).astype(np.float32)

    centered = X32 - X32.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(N - 1)
    _, evecs = scipy.linalg.eigh(cov.astype(np.float64), subset_by_index=(G - n_pcs, G - 1))
    X_pca = (centered @ evecs[:, ::-1].astype(np.float32)).astype(np.float32)

    edge_u, edge_v, p_tilde, gamma, _, _ = _build_scmer_reference_edges(X_pca, k, seed, 8)
    t_init = time.perf_counter() - t0

    w = np.full(G, 1e-3, dtype=np.float32)
    M_edges = len(edge_u)
    chunk = 8192
    completed_evals = 0
    t_loop = time.perf_counter()

    while completed_evals < total_evals_target:
        d2 = np.empty(M_edges, dtype=np.float64)
        for e0 in range(0, M_edges, chunk):
            e1 = min(e0 + chunk, M_edges)
            diff = X32[edge_u[e0:e1]] - X32[edge_v[e0:e1]]
            sq = diff * diff
            d2[e0:e1] = sq @ w

        q = gamma / (1.0 + d2)
        Q = q / q.sum()
        alpha = ((p_tilde - Q) / (1.0 + d2)).astype(np.float32)

        grad = np.zeros(G, dtype=np.float32)
        for e0 in range(0, M_edges, chunk):
            e1 = min(e0 + chunk, M_edges)
            diff = X32[edge_u[e0:e1]] - X32[edge_v[e0:e1]]
            grad += alpha[e0:e1] @ (diff * diff)

        w = np.maximum(0.0, w - 0.05 * (grad + 1e-3))
        completed_evals += 1
        if (time.perf_counter() - t0) >= time_cap_s and completed_evals >= 3:
            break

    elapsed_loop = time.perf_counter() - t_loop
    est_s = t_init + elapsed_loop * (float(total_evals_target) / float(max(completed_evals, 1)))
    return {
        "runtime_s": float(est_s),
        "measured_s": float(time.perf_counter() - t0),
        "completed_evals": completed_evals,
        "target_evals": total_evals_target,
        "extrapolated": completed_evals < total_evals_target,
    }


def _np_adamw(
    p: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    lr: float,
    wd: float,
    step: int,
) -> None:
    gc = np.clip(g, -10.0, 10.0)
    m *= 0.9
    m += 0.1 * gc
    v *= 0.999
    v += 0.001 * (gc * gc)
    b1 = 1.0 - (0.9 ** step)
    b2 = 1.0 - (0.999 ** step)
    p *= 1.0 - lr * wd
    p -= (lr / b1) * m / (np.sqrt(v / b2) + 1e-8)


def baseline_persist_python_csr(
    X_raw_csr: sp.csr_matrix,
    X_norm_csr: sp.csr_matrix,
    *,
    labels: np.ndarray | None,
    n_genes: int = 32,
    n_hidden: int = 128,
    eliminate_epochs: int = 40,
    select_epochs: int = 60,
    batch_size: int = 256,
    seed: int = 42,
    time_cap_s: float = 4.0,
) -> dict[str, Any]:
    """Reference Python/NumPy + SciPy CSR mini-batch `PERSIST` (two-state CSR slicing + NumPy BLAS + AdamW)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, G = X_raw_csr.shape
    is_sup = labels is not None
    if is_sup:
        assert labels is not None
        C = int(labels.max()) + 1
        O_dim = C
        G_t = 0
    else:
        G_t = min(G, 1024)
        O_dim = 2 * G_t

    H = n_hidden
    alpha = np.full(G, 0.5, dtype=np.float32)
    W1 = rng.normal(0.0, 0.05, size=(G, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0.0, 0.1, size=(H, H)).astype(np.float32)
    b2 = np.zeros(H, dtype=np.float32)
    Wh = rng.normal(0.0, 0.1, size=(H, O_dim)).astype(np.float32)
    bh = np.zeros(O_dim, dtype=np.float32)

    m_a, v_a = np.zeros_like(alpha), np.zeros_like(alpha)
    m_W1, v_W1 = np.zeros_like(W1), np.zeros_like(W1)
    m_b1, v_b1 = np.zeros_like(b1), np.zeros_like(b1)
    m_W2, v_W2 = np.zeros_like(W2), np.zeros_like(W2)
    m_b2, v_b2 = np.zeros_like(b2), np.zeros_like(b2)
    m_Wh, v_Wh = np.zeros_like(Wh), np.zeros_like(Wh)
    m_bh, v_bh = np.zeros_like(bh), np.zeros_like(bh)

    s1_done = 0
    step1 = 0
    t_s1_start = time.perf_counter()
    for _ in range(eliminate_epochs):
        perm = rng.permutation(N)
        for i0 in range(0, N, batch_size):
            rows = perm[i0 : i0 + batch_size]
            B = len(rows)
            xb = (X_raw_csr[rows].toarray() > 0).astype(np.float32)
            u = np.clip(rng.random(G, dtype=np.float32), 1e-6, 1.0 - 1e-6)
            m = 1.0 / (1.0 + np.exp(-(np.log(u / (1.0 - u)) + alpha)))
            z1 = (xb * m[None, :]) @ W1 + b1
            h1 = np.maximum(z1, 0.0)
            z2 = h1 @ W2 + b2
            h2 = np.maximum(z2, 0.0)
            out = h2 @ Wh + bh

            if is_sup:
                assert labels is not None
                yb = labels[rows]
                mx = out.max(axis=1, keepdims=True)
                ex = np.exp(out - mx)
                probs = ex / ex.sum(axis=1, keepdims=True)
                dout = probs
                dout[np.arange(B), yb] -= 1.0
                dout /= float(B)
            else:
                yb_n = X_norm_csr[rows, :G_t].toarray()
                is_pos = (yb_n > 0.0).astype(np.float32)
                logits = out[:, :G_t]
                mu = out[:, G_t:]
                prob = np.where(logits >= 0, 1.0 / (1.0 + np.exp(-logits)), np.exp(logits) / (1.0 + np.exp(logits)))
                d_pres = (prob - is_pos) / float(B * G_t)
                d_expr = (2.0 * is_pos * (mu - yb_n)) / float(B * G_t)
                dout = np.concatenate([d_pres, d_expr], axis=1)

            dWh = h2.T @ dout
            dbh = dout.sum(axis=0)
            dh2 = dout @ Wh.T
            dz2 = np.where(z2 > 0.0, dh2, 0.0)
            dW2 = h1.T @ dz2
            db2 = dz2.sum(axis=0)
            dh1 = dz2 @ W2.T
            dz1 = np.where(z1 > 0.0, dh1, 0.0)
            db1 = dz1.sum(axis=0)
            graw = xb.T @ dz1
            dW1 = m[:, None] * graw
            dm = np.sum(W1 * graw, axis=1)
            dalpha = dm * m * (1.0 - m)

            step1 += 1
            _np_adamw(alpha, dalpha, m_a, v_a, 3e-2, 0.0, step1)
            _np_adamw(W1, dW1, m_W1, v_W1, 3e-3, 1e-4, step1)
            _np_adamw(b1, db1, m_b1, v_b1, 3e-3, 0.0, step1)
            _np_adamw(W2, dW2, m_W2, v_W2, 3e-3, 1e-4, step1)
            _np_adamw(b2, db2, m_b2, v_b2, 3e-3, 0.0, step1)
            _np_adamw(Wh, dWh, m_Wh, v_Wh, 3e-3, 1e-4, step1)
            _np_adamw(bh, dbh, m_bh, v_bh, 3e-3, 0.0, step1)

        s1_done += 1
        if (time.perf_counter() - t0) >= (time_cap_s * 0.55) and s1_done >= 3:
            break
    t_s1 = (time.perf_counter() - t_s1_start) * (float(eliminate_epochs) / float(max(s1_done, 1)))

    G_sub = min(G, max(4 * n_genes, 128))
    sub_cols = np.sort(np.argsort(-alpha)[:G_sub])
    Theta = rng.normal(0.0, 0.2, size=(n_genes, G_sub)).astype(np.float32)
    W1_s = rng.normal(0.0, 0.1, size=(n_genes, H)).astype(np.float32)
    m_Th, v_Th = np.zeros_like(Theta), np.zeros_like(Theta)
    m_W1s, v_W1s = np.zeros_like(W1_s), np.zeros_like(W1_s)

    s2_done = 0
    step2 = 0
    total_s2_ep = select_epochs + 12
    t_s2_start = time.perf_counter()
    for _ in range(total_s2_ep):
        perm = rng.permutation(N)
        for i0 in range(0, N, batch_size):
            rows = perm[i0 : i0 + batch_size]
            B = len(rows)
            xb = (X_raw_csr[rows][:, sub_cols].toarray() > 0).astype(np.float32)
            u = np.clip(rng.random((n_genes, G_sub), dtype=np.float32), 1e-6, 1.0 - 1e-6)
            gumb = -np.log(-np.log(u))
            v = Theta + gumb
            v -= v.max(axis=1, keepdims=True)
            ex_m = np.exp(v)
            M_soft = ex_m / ex_m.sum(axis=1, keepdims=True)

            z0 = xb @ M_soft.T
            z1 = z0 @ W1_s + b1
            h1 = np.maximum(z1, 0.0)
            z2 = h1 @ W2 + b2
            h2 = np.maximum(z2, 0.0)
            out = h2 @ Wh + bh

            if is_sup:
                assert labels is not None
                yb = labels[rows]
                mx = out.max(axis=1, keepdims=True)
                ex = np.exp(out - mx)
                probs = ex / ex.sum(axis=1, keepdims=True)
                dout = probs
                dout[np.arange(B), yb] -= 1.0
                dout /= float(B)
            else:
                yb_n = X_norm_csr[rows, :G_t].toarray()
                is_pos = (yb_n > 0.0).astype(np.float32)
                logits = out[:, :G_t]
                mu = out[:, G_t:]
                prob = np.where(logits >= 0, 1.0 / (1.0 + np.exp(-logits)), np.exp(logits) / (1.0 + np.exp(logits)))
                dout = np.concatenate(
                    [(prob - is_pos) / float(B * G_t), (2.0 * is_pos * (mu - yb_n)) / float(B * G_t)],
                    axis=1,
                )

            dWh = h2.T @ dout
            dbh = dout.sum(axis=0)
            dh2 = dout @ Wh.T
            dz2 = np.where(z2 > 0.0, dh2, 0.0)
            dW2 = h1.T @ dz2
            db2 = dz2.sum(axis=0)
            dh1 = dz2 @ W2.T
            dz1 = np.where(z1 > 0.0, dh1, 0.0)
            db1 = dz1.sum(axis=0)
            dW1s = z0.T @ dz1
            dz0 = dz1 @ W1_s.T
            dM = dz0.T @ xb
            dot = np.sum(M_soft * dM, axis=1, keepdims=True)
            dTh = M_soft * (dM - dot)

            step2 += 1
            _np_adamw(Theta, dTh, m_Th, v_Th, 3e-2, 0.0, step2)
            _np_adamw(W1_s, dW1s, m_W1s, v_W1s, 3e-3, 1e-4, step2)
            _np_adamw(b1, db1, m_b1, v_b1, 3e-3, 0.0, step2)
            _np_adamw(W2, dW2, m_W2, v_W2, 3e-3, 1e-4, step2)
            _np_adamw(b2, db2, m_b2, v_b2, 3e-3, 0.0, step2)
            _np_adamw(Wh, dWh, m_Wh, v_Wh, 3e-3, 1e-4, step2)
            _np_adamw(bh, dbh, m_bh, v_bh, 3e-3, 0.0, step2)

        s2_done += 1
        if (time.perf_counter() - t0) >= time_cap_s and s2_done >= 3:
            break
    t_s2 = (time.perf_counter() - t_s2_start) * (float(total_s2_ep) / float(max(s2_done, 1)))

    return {
        "runtime_s": float(t_s1 + t_s2),
        "measured_s": float(time.perf_counter() - t0),
        "stage1_epochs_done": s1_done,
        "stage2_epochs_done": s2_done,
        "extrapolated": (s1_done < eliminate_epochs) or (s2_done < total_s2_ep),
    }


def _median_run(fn, warmup: int = 1, reps: int = 3):
    out = None
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


def main() -> None:
    t_script0 = time.perf_counter()
    N, G = 4096, 2048
    n_threads = 8

    X_sscm, X_raw_csr, X_norm_csr, labels, planted_drivers = make_realistic_manifold_atlas(
        n_obs=N, n_vars=G, n_classes=8, density=0.065, seed=42
    )

    sscm_store_bytes = int(X_sscm._store.nbytes)
    csr_two_state_bytes = int(
        X_raw_csr.data.nbytes + X_raw_csr.indices.nbytes + X_raw_csr.indptr.nbytes
        + X_norm_csr.data.nbytes + X_norm_csr.indices.nbytes + X_norm_csr.indptr.nbytes
    )
    dense_persist_bytes = int(N * G * 4 * 2)  # X_bin + Y_norm dense float32

    # 1. geneBasis (`n_genes=50`)
    t_gb_sscm, res_gb = _median_run(
        lambda: genebasis_panel(X_sscm, n_genes=50, k=5, p_minkowski=3, n_pcs=50, seed=42, n_threads=n_threads),
        warmup=1,
        reps=3,
    )
    base_gb_csr = baseline_genebasis_sparse_csr(X_norm_csr, n_genes=50, k=5, p_minkowski=3, n_pcs=50, seed=42)
    base_gb_dense = baseline_genebasis_dense_numpy(X_norm_csr, n_genes=50, k=5, p_minkowski=3, n_pcs=50, seed=42)

    # Verify exact prefix match against CSR reference
    n_chk = len(base_gb_csr["selected_prefix"])
    exact_prefix_match = bool(np.array_equal(res_gb.selected_indices[:n_chk], base_gb_csr["selected_prefix"]))

    # 2. SCMER (`n_genes=50`)
    t_scmer_sscm, res_scmer = _median_run(
        lambda: scmer_panel(X_sscm, n_genes=50, k=15, max_iter=100, n_pcs=50, seed=42, n_threads=n_threads),
        warmup=1,
        reps=2,
    )
    # Match equivalent OWL-QN iteration budget (~120 forward+grad steps across tuning + polish)
    n_scmer_trials = max(1, len(res_scmer.extra["tune_history"]) + 1)
    equiv_evals = n_scmer_trials * 20
    base_scmer = baseline_scmer_dense_pairwise(X_norm_csr, total_evals_target=equiv_evals, k=15, n_pcs=50, seed=42)

    # 3. PERSIST Supervised (`n_genes=32`)
    t_persist_sup, res_psup = _median_run(
        lambda: persist_panel(
            X_sscm, n_genes=32, labels=labels, n_hidden=128,
            eliminate_epochs=40, select_epochs=60, batch_size=256, seed=42, n_threads=n_threads,
        ),
        warmup=1,
        reps=2,
    )
    base_psup = baseline_persist_python_csr(
        X_raw_csr, X_norm_csr, labels=labels, n_genes=32, n_hidden=128,
        eliminate_epochs=40, select_epochs=60, batch_size=256, seed=42,
    )

    # 4. PERSIST Unsupervised Hurdle (`n_genes=32`)
    t_persist_unsup, res_punsup = _median_run(
        lambda: persist_panel(
            X_sscm, n_genes=32, labels=None, n_hidden=128,
            eliminate_epochs=40, select_epochs=60, batch_size=256, seed=42, n_threads=n_threads,
        ),
        warmup=1,
        reps=2,
    )
    base_punsup = baseline_persist_python_csr(
        X_raw_csr, X_norm_csr, labels=None, n_genes=32, n_hidden=128,
        eliminate_epochs=40, select_epochs=60, batch_size=256, seed=42,
    )

    planted_program_set = set(range(352))
    summary: dict[str, Any] = {
        "benchmark": "stream3_manifold_and_neural_panels",
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "active_isa": sscm.active_isa(),
            "n_threads": n_threads,
        },
        "dataset": {
            "n_obs": N,
            "n_vars": G,
            "nnz": int(X_raw_csr.nnz),
            "density": float(X_raw_csr.nnz / (N * G)),
            "sscm_store_mb": sscm_store_bytes / 1e6,
            "sscm_bits_per_nnz": float(sscm_store_bytes * 8.0 / X_raw_csr.nnz),
            "scipy_two_state_csr_mb": csr_two_state_bytes / 1e6,
            "dense_persist_two_state_mb": dense_persist_bytes / 1e6,
            "compression_vs_two_state_csr": float(csr_two_state_bytes / sscm_store_bytes),
            "compression_vs_dense_persist": float(dense_persist_bytes / sscm_store_bytes),
        },
        "methods": {
            "genebasis_panel_50": {
                "n_genes": 50,
                "sscm_c11_s": t_gb_sscm,
                "baseline_sparse_csr_s": base_gb_csr["runtime_s"],
                "baseline_dense_numpy_s": base_gb_dense["runtime_s"],
                "speedup_vs_sparse_csr": float(base_gb_csr["runtime_s"] / t_gb_sscm),
                "speedup_vs_dense_numpy": float(base_gb_dense["runtime_s"] / t_gb_sscm),
                "csr_residual_fill_in_x": base_gb_csr["residual_nnz_fill_in_ratio"],
                "exact_selection_prefix_match": exact_prefix_match,
                "final_manifold_score": float(res_gb.extra["final_manifold_score"]),
                "planted_program_hits": int(len(set(res_gb.selected_indices) & planted_program_set)),
                "baseline_sparse_details": base_gb_csr,
                "baseline_dense_details": base_gb_dense,
            },
            "scmer_panel_50": {
                "n_genes": 50,
                "sscm_c11_s": t_scmer_sscm,
                "baseline_dense_pairwise_s": base_scmer["runtime_s"],
                "speedup_vs_dense_pairwise": float(base_scmer["runtime_s"] / t_scmer_sscm),
                "nnz_weights": int(res_scmer.extra["nnz_weights"]),
                "planted_program_hits": int(len(set(res_scmer.selected_indices) & planted_program_set)),
                "baseline_details": base_scmer,
            },
            "persist_supervised_32": {
                "n_genes": 32,
                "sscm_c11_s": t_persist_sup,
                "baseline_python_csr_s": base_psup["runtime_s"],
                "speedup_vs_python_csr": float(base_psup["runtime_s"] / t_persist_sup),
                "classification_accuracy": float(res_psup.extra["accuracy"]),
                "planted_driver_hits_of_32": int(len(set(res_psup.selected_indices) & set(planted_drivers))),
                "planted_program_hits_of_32": int(len(set(res_psup.selected_indices) & planted_program_set)),
                "baseline_details": base_psup,
            },
            "persist_unsupervised_hurdle_32": {
                "n_genes": 32,
                "sscm_c11_s": t_persist_unsup,
                "baseline_python_csr_s": base_punsup["runtime_s"],
                "speedup_vs_python_csr": float(base_punsup["runtime_s"] / t_persist_unsup),
                "final_hurdle_loss": float(res_punsup.extra["final_loss"]),
                "conditional_pos_mse": float(res_punsup.extra["conditional_pos_mse"]),
                "planted_program_hits_of_32": int(len(set(res_punsup.selected_indices) & planted_program_set)),
                "baseline_details": base_punsup,
            },
        },
        "total_benchmark_wall_s": float(time.perf_counter() - t_script0),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    gb = summary["methods"]["genebasis_panel_50"]
    sc = summary["methods"]["scmer_panel_50"]
    ps = summary["methods"]["persist_supervised_32"]
    pu = summary["methods"]["persist_unsupervised_hurdle_32"]
    ds = summary["dataset"]

    md_lines = [
        "# Stream 3 Benchmark Report: Manifold (`geneBasis`, `SCMER`) & Neural (`PERSIST`) Marker Panels",
        "",
        f"- **Hardware:** `{summary['hardware']['machine']}` (`{summary['hardware']['active_isa']}`, `{n_threads}` threads)",
        f"- **Dataset:** `{N:,} cells × {G:,} genes` (`nnz = {ds['nnz']:,}`, density `{ds['density']*100:.2f}%`, 8 cell types + continuous manifold programs)",
        f"- **Storage Footprint (Raw + `log1p` + `X > 0`):** SSCM single `Store` = **`{ds['sscm_store_mb']:.2f} MB`** (`{ds['sscm_bits_per_nnz']:.2f} bits/nnz`) vs Two-State SciPy CSR = `{ds['scipy_two_state_csr_mb']:.2f} MB` (**`{ds['compression_vs_two_state_csr']:.1f}x` smaller**) vs Dense `PERSIST` tensors = `{ds['dense_persist_two_state_mb']:.2f} MB` (**`{ds['compression_vs_dense_persist']:.1f}x` smaller**)",
        "",
        "## End-to-End Runtime & Speedup Summary",
        "",
        "| Method | Panel Size | SSCM + C11 + BLAS | Reference Baseline | Speedup | Key Quality / Fidelity Metric |",
        "|---|---:|---:|---:|---:|---|",
        (
            f"| **`genebasis_panel`** (Minkowski $p=3$, $k=5$) | `50` | **`{gb['sscm_c11_s']:.3f} s`** "
            f"| `{gb['baseline_sparse_csr_s']:.2f} s` (Sparse CSR, `{gb['csr_residual_fill_in_x']:.1f}x` fill-in) / `{gb['baseline_dense_numpy_s']:.2f} s` (Dense) "
            f"| **`{gb['speedup_vs_sparse_csr']:.1f}x`** vs CSR (`{gb['speedup_vs_dense_numpy']:.1f}x` vs Dense) "
            f"| Exact greedy match = `{gb['exact_selection_prefix_match']}`, manifold score = `{gb['final_manifold_score']:.3f}` |"
        ),
        (
            f"| **`scmer_panel`** (`UmapL1` OWL-QN, $k=15$) | `50` | **`{sc['sscm_c11_s']:.3f} s`** "
            f"| `{sc['baseline_dense_pairwise_s']:.2f} s` (Unpruned Dense Pairwise) "
            f"| **`{sc['speedup_vs_dense_pairwise']:.1f}x`** "
            f"| Active L1 `nnz(w) = {sc['nnz_weights']}`, `{sc['planted_program_hits']}/50` true manifold genes |"
        ),
        (
            f"| **`persist_panel` (Supervised CE)** (`40+60` ep) | `32` | **`{ps['sscm_c11_s']:.3f} s`** "
            f"| `{ps['baseline_python_csr_s']:.2f} s` (SciPy CSR + NumPy MLP) "
            f"| **`{ps['speedup_vs_python_csr']:.1f}x`** "
            f"| Binary-probe accuracy = **`{ps['classification_accuracy']*100:.2f}%`**, `{ps['planted_program_hits_of_32']}/32` program markers |"
        ),
        (
            f"| **`persist_panel` (Unsupervised Hurdle)** (`40+60` ep) | `32` | **`{pu['sscm_c11_s']:.3f} s`** "
            f"| `{pu['baseline_python_csr_s']:.2f} s` (Two-State CSR + NumPy Hurdle) "
            f"| **`{pu['speedup_vs_python_csr']:.1f}x`** "
            f"| Final Hurdle loss = `{pu['final_hurdle_loss']:.4f}` (`pos_mse = {pu['conditional_pos_mse']:.4f}`), `{pu['planted_program_hits_of_32']}/32` program genes |"
        ),
        "",
        f"*Total benchmark script wall-clock time (with baseline time-capping): `{summary['total_benchmark_wall_s']:.2f} s`.*",
    ]
    OUT_MD.write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
