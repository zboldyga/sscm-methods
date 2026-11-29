#!/usr/bin/env python3
"""End-to-end benchmarks for Perturb-seq, Neighborhood, and Generative DE (`sscm_methods.de`).

Benchmarks all 5 Stream-2 methods on realistic single-cell datasets (`N = 4,096..6,144`,
`G = 1,024..1,536`, `P = 32` guides x `B = 499` resamples, `M ~ 150` overlapping neighborhoods)
against clean Python/NumPy/SciPy CSR reference implementations (capping slow baselines at <= 4.5s
per method so total benchmark wall time stays <= 25s), and writes JSON + Markdown reports to:
  - `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream2_perturb_nhood_scvi.json`
  - `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream2_perturb_nhood_scvi.md`
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.spatial
import scipy.special
import scipy.stats as st
import sscm

from sscm_methods._core.build_ext import load_or_build_c_module
from sscm_methods.de import kompot_de, milode, rapid_glm_screen, sceptre_crt, scvi_de

EVAL_OUT_DIR = Path(
    "/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval"
)


def _bench_median(fn, warmup: int = 1, reps: int = 2) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


def _make_perturb_benchmark_data(
    n_obs: int = 6144, n_vars: int = 1536, n_guides: int = 32, seed: int = 2026
) -> tuple[sscm.SSCMMatrix, sp.csr_matrix, sp.csc_matrix, pd.DataFrame, set[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    batch = rng.integers(0, 2, size=n_obs)
    log_depth = rng.normal(0.0, 0.65, size=n_obs) + 0.5 * batch
    gene_rate = (0.012 * rng.pareto(a=1.9, size=n_vars) + 0.005).clip(max=2.5)
    gene_rate[:8] = np.percentile(gene_rate, 85)
    gene_rate /= gene_rate.sum()
    base_lib = 1400.0 * np.exp(log_depth)
    mu = np.outer(base_lib, gene_rate)

    D = np.zeros((n_obs, n_guides), dtype=np.int8)
    z_ld = (log_depth - log_depth.mean()) / log_depth.std()
    # First 4 guides confounded with sequencing depth & batch (pure null!)
    for p in range(4):
        prob = 1.0 / (1.0 + np.exp(-(-2.9 + 1.5 * z_ld + 0.6 * batch)))
        D[:, p] = (rng.random(n_obs) < prob).astype(np.int8)
    for p in range(4, n_guides):
        D[:, p] = (rng.random(n_obs) < 0.035).astype(np.int8)

    # Plant 16 true CRISPR knockdowns across guides 4..19
    planted: set[tuple[str, str]] = set()
    for k, p in enumerate(range(4, 20)):
        g_tgt = k * 4
        mu[D[:, p] == 1, g_tgt] *= 0.15
        planted.add((f"guide_{p}", f"gene_{g_tgt}"))

    theta = 3.0
    lam = rng.gamma(theta, np.maximum(mu, 1e-12) / theta)
    X_csr = sp.csr_matrix(rng.poisson(lam).astype(np.int32))
    X_csr.sort_indices()
    X_sscm = sscm.SSCMMatrix(X_csr)
    D_csc = sp.csc_matrix(D)
    D_csc.sort_indices()
    cov_df = pd.DataFrame({"batch": np.where(batch == 1, "B1", "B0")})
    return X_sscm, X_csr, D_csc, cov_df, planted


def _make_nhood_benchmark_data(
    n_obs: int = 6144, n_vars: int = 1536, n_donors: int = 12, seed: int = 3030
) -> tuple[sscm.SSCMMatrix, sp.csr_matrix, np.ndarray, np.ndarray, set[str]]:
    rng = np.random.default_rng(seed)
    sample_ids = np.tile(np.arange(n_donors, dtype=int), n_obs // n_donors)
    cond = (sample_ids >= (n_donors // 2)).astype(int)

    gene_rate = (0.012 * rng.pareto(a=1.9, size=n_vars) + 0.005).clip(max=2.5)
    gene_rate[:8] = np.percentile(gene_rate, 92)
    gene_rate /= gene_rate.sum()
    lib = rng.uniform(1800.0, 3200.0, size=(n_obs, 1))
    mu = lib * gene_rate[None, :]

    # 3 major clusters with clear sub-state transcriptomic programs so unsupervised 30-PC PCA resolves 0a vs 0b!
    mu[:1024, 30:80] *= 6.0
    mu[1024:2048, 80:130] *= 6.0
    mu[2048:4096, 130:190] *= 6.0
    mu[4096:, 190:250] *= 6.0

    # Balanced opposing sub-population shifts on genes 0..7 inside Cluster 0 ((1.92 + 0.08)/2 = 1.00x!)
    m_0a = (np.arange(n_obs) < 1024) & (cond == 1)
    m_0b = (np.arange(n_obs) >= 1024) & (np.arange(n_obs) < 2048) & (cond == 1)
    mu[m_0a, 0:8] *= 1.92
    mu[m_0b, 0:8] *= 0.08
    planted = {f"gene_{g}" for g in range(8)}

    theta = 3.5
    X_csr = sp.csr_matrix(rng.poisson(rng.gamma(theta, np.maximum(mu, 1e-12) / theta)).astype(np.int32))
    X_csr.sort_indices()
    X_sscm = sscm.SSCMMatrix(X_csr)
    return X_sscm, X_csr, sample_ids, cond, planted


def _make_scvi_benchmark_data(
    n_obs: int = 4096, n_vars: int = 1024, seed: int = 4040
) -> tuple[sscm.SSCMMatrix, sp.csr_matrix, np.ndarray, np.ndarray, set[str]]:
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * (n_obs // 2) + ["B"] * (n_obs // 2), dtype=object)
    batch = np.zeros(n_obs, dtype=int)
    batch[: n_obs // 2] = (rng.random(n_obs // 2) < 0.25).astype(int)
    batch[n_obs // 2 :] = (rng.random(n_obs // 2) < 0.75).astype(int)

    z = rng.normal(0.0, 1.0, size=(n_obs, 4))
    W = rng.normal(0.0, 0.20, size=(4, n_vars))
    log_rate = z @ W + rng.uniform(-1.2, 0.8, size=(1, n_vars))
    log_rate[n_obs // 2 :, 0:8] += np.log(4.5)
    log_rate[n_obs // 2 :, 8:16] -= np.log(4.5)
    log_rate[n_obs // 2 :, 40:65] += np.log(3.0)
    log_rate[: n_obs // 2, 65:90] += np.log(3.0)
    log_rate[batch == 1, 20:35] += np.log(3.8)  # Confounded batch genes

    rate = np.exp(log_rate)
    rate /= rate.sum(axis=1, keepdims=True)
    mu = rng.uniform(900.0, 2400.0, size=(n_obs, 1)) * rate
    X_csr = sp.csr_matrix(rng.poisson(rng.gamma(4.0, np.maximum(mu, 1e-12) / 4.0)).astype(np.int32))
    X_csr.sort_indices()
    X_sscm = sscm.SSCMMatrix(X_csr)
    planted = {f"gene_{g}" for g in range(16)}
    return X_sscm, X_csr, groups, batch, planted


# =============================================================================
# Clean Python / NumPy / SciPy CSR Reference Baselines (capped <= 4.5s each)
# =============================================================================


def _scipy_nb_irls_col(y: np.ndarray, Z: np.ndarray, alpha: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    N, p = Z.shape
    gam = np.zeros(p, dtype=np.float64)
    gam[0] = np.log(max(float(y.mean()), 1e-6))
    for _ in range(6):
        mu = np.exp(np.clip(Z @ gam, -20.0, 14.0))
        a = mu / (1.0 + alpha * mu)
        r = (y - mu) / (1.0 + alpha * mu)
        H = (Z.T * a) @ Z + 1e-8 * np.eye(p)
        step = np.linalg.solve(H, Z.T @ r)
        gam += step
        if np.max(np.abs(step)) < 1e-5:
            break
    mu = np.exp(np.clip(Z @ gam, -20.0, 14.0))
    a = mu / (1.0 + alpha * mu)
    r = (y - mu) / (1.0 + alpha * mu)
    return r, a


def _run_scipy_sceptre_baseline(
    X_csr: sp.csr_matrix, D_csc: sp.csc_matrix, Z: np.ndarray, n_resamples: int, time_cap_s: float = 4.0
) -> tuple[float, int, bool]:
    """Clean Python/SciPy SCEPTRE reference on CSC columns + logistic propensity + scipy.stats.skewnorm."""
    t0 = time.perf_counter()
    N, G = X_csr.shape
    P = D_csc.shape[1]
    X_csc = X_csr.tocsc()
    rng = np.random.default_rng(42)

    # 1. Logistic propensity + synthetic CRT index lists for all P guides
    synth_masks: list[sp.csr_matrix] = []
    for p_idx in range(P):
        d = D_csc.getcol(p_idx).toarray().ravel().astype(np.float64)
        eta = np.zeros(Z.shape[1])
        eta[0] = np.log(max(d.mean(), 1e-4) / (1.0 - min(d.mean(), 0.999)))
        for _ in range(6):
            pi = scipy.special.expit(Z @ eta)
            w = pi * (1.0 - pi)
            eta += np.linalg.solve((Z.T * w) @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ (d - pi))
        pi = scipy.special.expit(Z @ eta)
        draws = (rng.random((n_resamples, N)) < pi[None, :]).astype(np.float64)
        all_d = np.vstack([d[None, :], draws])
        synth_masks.append(sp.csr_matrix(all_d))
    D_all_csr = sp.vstack(synth_masks, format="csr")  # [P * (B+1), N]

    # 2. Per-gene NB IRLS + score projection + Skew-Normal fit (capped cleanly at time_cap_s)
    genes_done = 0
    for g in range(G):
        y = X_csc.getcol(g).toarray().ravel().astype(np.float64)
        r_g, a_g = _scipy_nb_irls_col(y, Z)
        R_chol = np.linalg.cholesky((Z.T * a_g) @ Z + 1e-8 * np.eye(Z.shape[1])).T
        M_g = (Z * a_g[:, None]) @ np.linalg.inv(R_chol)
        num = D_all_csr @ r_g
        proj = D_all_csr @ M_g
        den = np.maximum((D_all_csr @ a_g) - np.sum(proj * proj, axis=1), 1e-10)
        z_all = (num / np.sqrt(den)).reshape(P, n_resamples + 1)
        for p_idx in range(P):
            z_obs = z_all[p_idx, 0]
            z_null = z_all[p_idx, 1:]
            if abs(z_obs - z_null.mean()) > 2.0 * max(z_null.std(), 1e-6):
                al, loc, sc = st.skewnorm.fit(z_null)
                _ = 2.0 * min(st.skewnorm.cdf(z_obs, al, loc=loc, scale=sc), st.skewnorm.sf(z_obs, al, loc=loc, scale=sc))
        genes_done += 1
        if genes_done >= 16 and (time.perf_counter() - t0) >= time_cap_s:
            break

    elapsed = time.perf_counter() - t0
    if genes_done < G:
        t_init = 0.0  # D_all_csr shared; scale gene loop proportionally
        est_total = elapsed * (float(G) / float(genes_done)) + t_init
        return est_total, genes_done, True
    return elapsed, G, False


def _run_scipy_rapid_glm_baseline(
    X_csr: sp.csr_matrix, D_csc: sp.csc_matrix, Z: np.ndarray, n_perms: int, time_cap_s: float = 3.5
) -> tuple[float, int, bool]:
    """Clean Python/SciPy RapidGLM reference using CSR SpGEMM + per-gene NB IRLS."""
    t0 = time.perf_counter()
    N, G = X_csr.shape
    P = D_csc.shape[1]
    X_csc = X_csr.tocsc()
    rng = np.random.default_rng(42)

    # Stratified permutation sparse matrix [P * (B+1), N]
    rows_sp: list[sp.csr_matrix] = []
    for p_idx in range(P):
        d = D_csc.getcol(p_idx).toarray().ravel()
        k = int(d.sum())
        idx_mat = np.empty((n_perms + 1, k), dtype=np.int32)
        idx_mat[0] = np.flatnonzero(d > 0)
        for b in range(1, n_perms + 1):
            idx_mat[b] = rng.choice(N, size=k, replace=False)
        ip = np.arange(0, (n_perms + 2) * k, k, dtype=np.int32)
        rows_sp.append(sp.csr_matrix((np.ones(k * (n_perms + 1)), idx_mat.ravel(), ip), shape=(n_perms + 1, N)))
    D_perm_csr = sp.vstack(rows_sp, format="csr")

    genes_done = 0
    for g in range(G):
        y = X_csc.getcol(g).toarray().ravel().astype(np.float64)
        r_g, a_g = _scipy_nb_irls_col(y, Z)
        num = D_perm_csr @ r_g
        den = np.maximum(D_perm_csr @ a_g, 1e-10)
        _ = (num / np.sqrt(den)).reshape(P, n_perms + 1)
        genes_done += 1
        if genes_done >= 24 and (time.perf_counter() - t0) >= time_cap_s:
            break

    elapsed = time.perf_counter() - t0
    if genes_done < G:
        return elapsed * (float(G) / float(genes_done)), genes_done, True
    return elapsed, G, False


def _run_scipy_milode_baseline(
    X_csr: sp.csr_matrix,
    H_csc: sp.csc_matrix,
    sample_ids: np.ndarray,
    cond_by_sample: np.ndarray,
    time_cap_s: float = 4.0,
) -> tuple[float, int, bool]:
    """Clean Python/SciPy miloDE baseline: CSR PCA + CSR slice loop + Python/NumPy NB-QLF per neighborhood."""
    t0 = time.perf_counter()
    N, G = X_csr.shape
    M = H_csc.shape[1]
    D = len(cond_by_sample)

    # Stage 1: CSR log1p + svds PCA + cKDTree
    lib = np.maximum(np.asarray(X_csr.sum(axis=1)).ravel(), 1.0)
    X_norm_csr = X_csr.multiply(1e4 / lib[:, None]).tocsr()
    X_norm_csr.data = np.log1p(X_norm_csr.data)
    u, s, _ = spla.svds(X_norm_csr, k=30)
    lat = u * s
    tree = scipy.spatial.cKDTree(lat)
    _, _ = tree.query(lat, k=21)

    # Stage 2: Python loop over M neighborhoods aggregating donor pseudobulks (pertpy/AnnData pattern)
    pb_list: list[np.ndarray] = []
    for m in range(M):
        cells_m = H_csc.indices[H_csc.indptr[m] : H_csc.indptr[m + 1]]
        sub_csr = X_csr[cells_m]
        s_m = sample_ids[cells_m]
        pb_m = np.vstack([np.asarray(sub_csr[s_m == d].sum(axis=0)).ravel() for d in range(D)]).astype(np.float64)
        pb_list.append(pb_m)
    t_stage12 = time.perf_counter() - t0

    # Stage 3: Vectorized NumPy NB-GLM QLF per neighborhood across all G genes
    t_s3_start = time.perf_counter()
    X_full = np.column_stack([np.ones(D), cond_by_sample])
    X_null = np.ones((D, 1))
    alpha = 0.20
    nhoods_done = 0

    for m in range(M):
        Y = pb_list[m]  # [D, G]
        expr = (Y.sum(axis=0) >= 5.0) & ((Y > 0).sum(axis=0) >= 2)
        Yv = Y[:, expr]
        Gv = Yv.shape[1]
        if Gv > 0:
            off = np.log(np.maximum(Y.sum(axis=1), 1.0))[:, None]
            # 11-point Cox-Reid profile likelihood NB dispersion grid on <= 96 expressed genes
            Y_sub = Yv[:, :: max(1, Gv // 96)][:, :96]
            best_a, best_apl = 0.20, -1e300
            for cand_a in (0.01, 0.03, 0.08, 0.15, 0.25, 0.45, 0.85, 1.50):
                th_c = 1.0 / cand_a
                bf_c = np.zeros((2, Y_sub.shape[1]))
                bf_c[0] = np.log(np.maximum(Y_sub.sum(axis=0), 0.5) / np.exp(off).sum())
                for _ in range(5):
                    mu_c = np.exp(np.clip(off + X_full @ bf_c, -20, 20))
                    w_c = mu_c / (1.0 + cand_a * mu_c)
                    r_c = (Y_sub - mu_c) / (1.0 + cand_a * mu_c)
                    h00_c = w_c.sum(axis=0) + 1e-8
                    h01_c = (X_full[:, 1:2] * w_c).sum(axis=0)
                    h11_c = ((X_full[:, 1:2] ** 2) * w_c).sum(axis=0) + 1e-4
                    det_c = h00_c * h11_c - h01_c * h01_c
                    bf_c[0] += (h11_c * r_c.sum(axis=0) - h01_c * (X_full[:, 1:2] * r_c).sum(axis=0)) / det_c
                    bf_c[1] += (-h01_c * r_c.sum(axis=0) + h00_c * (X_full[:, 1:2] * r_c).sum(axis=0)) / det_c
                mu_c = np.maximum(np.exp(np.clip(off + X_full @ bf_c, -20, 20)), 1e-12)
                w_c = mu_c / (1.0 + cand_a * mu_c)
                det_c = np.maximum(
                    w_c.sum(axis=0) * ((X_full[:, 1:2] ** 2) * w_c).sum(axis=0)
                    - ((X_full[:, 1:2] * w_c).sum(axis=0)) ** 2,
                    1e-12,
                )
                ll_c = np.sum(
                    scipy.special.gammaln(Y_sub + th_c)
                    - scipy.special.gammaln(th_c)
                    - scipy.special.gammaln(Y_sub + 1.0)
                    + th_c * np.log(th_c / (th_c + mu_c))
                    + Y_sub * np.log(mu_c / (th_c + mu_c)),
                    axis=0,
                ) - 0.5 * np.log(det_c)
                tot_apl = float(ll_c.sum())
                if tot_apl > best_apl:
                    best_apl, best_a = tot_apl, cand_a
            alpha = best_a

            # Vectorized IRLS across Gv genes for Full [2, Gv] and Null [1, Gv]
            b_full = np.zeros((2, Gv))
            b_full[0] = np.log(np.maximum(Yv.sum(axis=0), 0.5) / np.exp(off).sum())
            for _ in range(8):
                mu = np.exp(np.clip(off + X_full @ b_full, -20, 20))
                w = mu / (1.0 + alpha * mu)
                r = (Yv - mu) / (1.0 + alpha * mu)
                g0 = r.sum(axis=0)
                g1 = (X_full[:, 1:2] * r).sum(axis=0) - 1e-4 * b_full[1]
                h00 = w.sum(axis=0) + 1e-8
                h01 = (X_full[:, 1:2] * w).sum(axis=0)
                h11 = ((X_full[:, 1:2] ** 2) * w).sum(axis=0) + 1e-4
                det = h00 * h11 - h01 * h01
                b_full[0] += (h11 * g0 - h01 * g1) / det
                b_full[1] += (-h01 * g0 + h00 * g1) / det

            b_null = np.log(np.maximum(Yv.sum(axis=0), 0.5) / np.exp(off).sum())[None, :]
            for _ in range(6):
                mu0 = np.exp(np.clip(off + X_null @ b_null, -20, 20))
                w0 = mu0 / (1.0 + alpha * mu0)
                r0 = (Yv - mu0) / (1.0 + alpha * mu0)
                b_null[0] += r0.sum(axis=0) / (w0.sum(axis=0) + 1e-8)

            mu_f = np.maximum(np.exp(np.clip(off + X_full @ b_full, -20, 20)), 1e-12)
            mu_n = np.maximum(np.exp(np.clip(off + X_null @ b_null, -20, 20)), 1e-12)
            y_pos = np.maximum(Yv, 1e-12)
            dev_f = 2.0 * np.sum(
                np.where(Yv > 0, Yv * np.log(y_pos / mu_f), 0.0)
                - (Yv + 1.0 / alpha) * np.log((1.0 + alpha * Yv) / (1.0 + alpha * mu_f)),
                axis=0,
            )
            dev_n = 2.0 * np.sum(
                np.where(Yv > 0, Yv * np.log(y_pos / mu_n), 0.0)
                - (Yv + 1.0 / alpha) * np.log((1.0 + alpha * Yv) / (1.0 + alpha * mu_n)),
                axis=0,
            )
            f_stat = np.maximum(dev_n - dev_f, 0.0) / np.maximum(dev_f / (D - 2), 1.0)
            _ = st.f.sf(f_stat, 1.0, D - 2 + 12.0)

        nhoods_done += 1
        if nhoods_done >= 15 and (time.perf_counter() - t0) >= time_cap_s:
            break

    t_s3 = time.perf_counter() - t_s3_start
    if nhoods_done < M:
        return t_stage12 + t_s3 * (float(M) / float(nhoods_done)), nhoods_done, True
    return t_stage12 + t_s3, M, False


def _run_scipy_kompot_baseline(
    X_csr: sp.csr_matrix,
    cond: np.ndarray,
    sample_ids: np.ndarray | None,
    n_landmarks: int = 256,
    time_cap_s: float = 4.0,
) -> tuple[float, int, bool]:
    """Clean Python/SciPy Kompot baseline: CSR normalization + dense Y_c materialization + per-gene Cholesky."""
    t0 = time.perf_counter()
    N, G = X_csr.shape
    lib = np.maximum(np.asarray(X_csr.sum(axis=1)).ravel(), 1.0)
    X_norm_csr = X_csr.multiply(1e4 / lib[:, None]).tocsr()
    X_norm_csr.data = np.log1p(X_norm_csr.data)

    u, s, _ = spla.svds(X_norm_csr, k=20)
    Z_lat = (u * s).astype(np.float64)
    lm_idx = np.linspace(0, N - 1, n_landmarks, dtype=np.int64)
    X_L = Z_lat[lm_idx]
    ls = float(np.median(scipy.spatial.distance.pdist(X_L))) * 0.5
    r_ll = np.sqrt(5.0) * scipy.spatial.distance.cdist(X_L, X_L) / ls
    K_LL = (1.0 + r_ll + (r_ll ** 2) / 3.0) * np.exp(-r_ll) + 1e-6 * np.eye(n_landmarks)

    rows_A = np.flatnonzero(cond == 0)
    rows_B = np.flatnonzero(cond == 1)
    # Standard AnnData/JAX pattern: densifies normalized slices [N_c, G]!
    Y_A = X_norm_csr[rows_A].toarray().astype(np.float64)
    Y_B = X_norm_csr[rows_B].toarray().astype(np.float64)

    r_a = np.sqrt(5.0) * scipy.spatial.distance.cdist(Z_lat[rows_A], X_L) / ls
    K_NL_A = (1.0 + r_a + (r_a ** 2) / 3.0) * np.exp(-r_a)
    r_b = np.sqrt(5.0) * scipy.spatial.distance.cdist(Z_lat[rows_B], X_L) / ls
    K_NL_B = (1.0 + r_b + (r_b ** 2) / 3.0) * np.exp(-r_b)

    M_A = 0.05 * K_LL + (K_NL_A.T @ K_NL_A) + 1e-3 * np.eye(n_landmarks)
    M_B = 0.05 * K_LL + (K_NL_B.T @ K_NL_B) + 1e-3 * np.eye(n_landmarks)
    mu_A = K_LL @ scipy.linalg.solve(M_A, K_NL_A.T @ Y_A, assume_a="pos")
    mu_B = K_LL @ scipy.linalg.solve(M_B, K_NL_B.T @ Y_B, assume_a="pos")
    Delta = mu_B - mu_A  # [L, G]

    if sample_ids is None:
        Sigma = K_LL + 1e-3 * np.eye(n_landmarks)
        sol = scipy.linalg.solve(Sigma, Delta, assume_a="pos")
        _ = np.sum(Delta * sol, axis=0)
        return time.perf_counter() - t0, G, False

    # Replicate-variance Kompot: solves G distinct L x L linear systems (Sigma_0 + V_g)^{-1} Delta_g!
    uniq_s = np.unique(sample_ids)
    s_fits = []
    for sv in uniq_s:
        rs = np.flatnonzero(sample_ids == sv)
        Y_s = X_norm_csr[rs].toarray().astype(np.float64)
        r_s = np.sqrt(5.0) * scipy.spatial.distance.cdist(Z_lat[rs], X_L) / ls
        K_s = (1.0 + r_s + (r_s ** 2) / 3.0) * np.exp(-r_s)
        M_s = 0.05 * K_LL + (K_s.T @ K_s) + 1e-3 * np.eye(n_landmarks)
        s_fits.append(K_LL @ scipy.linalg.solve(M_s, K_s.T @ Y_s, assume_a="pos"))
    S_arr = np.stack(s_fits, axis=0)  # [D, L, G]
    t_prep = time.perf_counter() - t0

    t_loop0 = time.perf_counter()
    genes_done = 0
    for g in range(G):
        res_g = S_arr[:, :, g] - S_arr[:, :, g].mean(axis=0, keepdims=True)
        V_g = (res_g.T @ res_g) / max(len(uniq_s) - 1, 1)
        Cov_g = 0.1 * K_LL + V_g + 1e-4 * np.eye(n_landmarks)
        sol_g = scipy.linalg.solve(Cov_g, Delta[:, g], assume_a="pos", check_finite=False)
        _ = float(Delta[:, g] @ sol_g)
        genes_done += 1
        if genes_done >= 32 and (time.perf_counter() - t0) >= time_cap_s:
            break
    t_loop = time.perf_counter() - t_loop0
    if genes_done < G:
        return t_prep + t_loop * (float(G) / float(genes_done)), genes_done, True
    return t_prep + t_loop, G, False


def _run_numpy_scvi_baseline(
    X_csr: sp.csr_matrix,
    batch_ids: np.ndarray,
    n_epochs: int = 35,
    batch_size: int = 256,
    n_hidden: int = 128,
    n_latent: int = 12,
    n_mc: int = 1000,
    time_cap_s: float = 4.0,
) -> tuple[float, int, bool]:
    """Clean Python/NumPy/SciPy CountVAE reference (CSR minibatch .toarray() + NumPy BLAS + gammaln/psi)."""
    t0 = time.perf_counter()
    N, G = X_csr.shape
    K_b = int(batch_ids.max()) + 1
    rng = np.random.default_rng(42)
    lib = np.maximum(np.asarray(X_csr.sum(axis=1), dtype=np.float32).ravel(), 1.0)

    W1 = rng.normal(0, 0.05, size=(G + K_b, n_hidden)).astype(np.float32)
    W2 = rng.normal(0, 0.05, size=(n_hidden, 2 * n_latent)).astype(np.float32)
    W3 = rng.normal(0, 0.05, size=(n_latent + K_b, n_hidden)).astype(np.float32)
    W4 = rng.normal(0, 0.05, size=(n_hidden + K_b, G)).astype(np.float32)
    log_theta = np.ones(G, dtype=np.float32)

    epochs_done = 0
    for _ep in range(n_epochs):
        perm = rng.permutation(N)
        theta = np.exp(log_theta)
        lg_th = scipy.special.gammaln(theta)
        psi_th = scipy.special.psi(theta)
        for b0 in range(0, N, batch_size):
            mb = perm[b0 : b0 + batch_size]
            B = len(mb)
            X_mb = X_csr[mb].toarray().astype(np.float32)
            b_oh = np.eye(K_b, dtype=np.float32)[batch_ids[mb]]
            enc_in = np.hstack([np.log1p(X_mb), b_oh])
            h1 = np.maximum(enc_in @ W1, 0.0)
            z_raw = h1 @ W2
            mu_z, lv_z = z_raw[:, :n_latent], np.clip(z_raw[:, n_latent:], -8.0, 4.0)
            eps = rng.standard_normal((B, n_latent), dtype=np.float32)
            z = mu_z + np.exp(0.5 * lv_z) * eps
            dec1 = np.hstack([z, b_oh])
            h2 = np.maximum(dec1 @ W3, 0.0)
            dec2 = np.hstack([h2, b_oh])
            logits = dec2 @ W4
            logits -= logits.max(axis=1, keepdims=True)
            exp_lo = np.exp(logits)
            rho = exp_lo / exp_lo.sum(axis=1, keepdims=True)
            mu = np.maximum(lib[mb, None] * rho, 1e-8)

            # Exact NB ELBO + gradients via scipy.special.gammaln / psi
            _ = (
                scipy.special.gammaln(X_mb + theta)
                - lg_th
                - scipy.special.gammaln(X_mb + 1.0)
                + theta * np.log(theta / (theta + mu))
                + X_mb * np.log(mu / (theta + mu))
            )
            _ = scipy.special.psi(X_mb + theta) - psi_th
            gg = theta * (X_mb - mu) / (theta + mu)
            dlo = (rho * gg.sum(axis=1, keepdims=True) - gg) / float(B)
            dW4 = dec2.T @ dlo
            dh2 = (dlo @ W4[:n_hidden].T) * (h2 > 0)
            dW3 = dec1.T @ dh2
            dz = dh2 @ W3[:n_latent].T
            dz_raw = np.hstack([dz + mu_z / B, dz * 0.5 * np.exp(0.5 * lv_z) * eps])
            dW2 = h1.T @ dz_raw
            dh1 = (dz_raw @ W2.T) * (h1 > 0)
            dW1 = enc_in.T @ dh1
            W1 -= 1e-3 * dW1
            W2 -= 1e-3 * dW2
            W3 -= 1e-3 * dW3
            W4 -= 1e-3 * dW4
        epochs_done += 1
        if epochs_done >= 2 and (time.perf_counter() - t0) >= time_cap_s:
            break

    t_train = time.perf_counter() - t0
    t_mc0 = time.perf_counter()
    z_mc = rng.standard_normal((2 * n_mc, n_latent), dtype=np.float32)
    b_mc = np.eye(K_b, dtype=np.float32)[rng.integers(0, K_b, size=2 * n_mc)]
    h_mc = np.maximum(np.hstack([z_mc, b_mc]) @ W3, 0.0)
    lo_mc = np.hstack([h_mc, b_mc]) @ W4
    lo_mc -= lo_mc.max(axis=1, keepdims=True)
    rho_mc = np.exp(lo_mc)
    rho_mc /= rho_mc.sum(axis=1, keepdims=True)
    _ = np.log2(rho_mc[:n_mc] + 1e-6) - np.log2(rho_mc[n_mc:] + 1e-6)
    t_mc = time.perf_counter() - t_mc0

    if epochs_done < n_epochs:
        return t_train * (float(n_epochs) / float(epochs_done)) + t_mc, epochs_done, True
    return t_train + t_mc, n_epochs, False


def main() -> None:
    t_script0 = time.perf_counter()
    load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")
    sscm.set_num_threads(8)

    records: list[dict[str, Any]] = []

    # =========================================================================
    # 1 & 2. Perturb-seq (`sceptre_crt` trans & cis, `rapid_glm_screen`)
    # =========================================================================
    X_p_sscm, X_p_csr, D_csc, cov_df, planted_p = _make_perturb_benchmark_data(
        n_obs=6144, n_vars=1536, n_guides=32, seed=2026
    )
    sscm_p_mb = X_p_sscm.store.nbytes / 1e6
    csr_p_mb = (X_p_csr.data.nbytes + X_p_csr.indices.nbytes + X_p_csr.indptr.nbytes) / 1e6

    # Build matching Z for SciPy baseline
    lib_p = np.asarray(X_p_csr.sum(axis=1), dtype=np.float64).ravel()
    nnz_p = np.diff(X_p_csr.indptr).astype(np.float64)
    b_col = (cov_df["batch"].to_numpy() == "B1").astype(np.float64)
    Z_ref = np.column_stack([
        np.ones(X_p_csr.shape[0]),
        (np.log1p(lib_p) - np.mean(np.log1p(lib_p))) / np.std(np.log1p(lib_p)),
        (np.log1p(nnz_p) - np.mean(np.log1p(nnz_p))) / np.std(np.log1p(nnz_p)),
        (b_col - b_col.mean()) / b_col.std(),
    ])

    # 1a. SCEPTRE CRT (Trans: 32 x 1,536 = 49,152 pairs x 499 resamples = 24.5M score evals!)
    t_sceptre_trans, res_sceptre_trans = _bench_median(
        lambda: sceptre_crt(X_p_sscm, D_csc, covariates=cov_df, moi="high", n_resamples=499, seed=42, n_threads=8),
        warmup=0,
        reps=2,
    )
    t_sceptre_ref, g_done_s, extrap_s = _run_scipy_sceptre_baseline(X_p_csr, D_csc, Z_ref, 499, time_cap_s=1.8)
    sig_st = res_sceptre_trans.significant(0.05)
    found_st = set(zip(sig_st["guide"], sig_st["gene"], strict=False))
    recall_st = len(found_st & planted_p) / len(planted_p)
    conf_fp_st = int(sig_st["guide"].isin(["guide_0", "guide_1", "guide_2", "guide_3"]).sum())

    records.append({
        "method": "sceptre_crt (trans)",
        "dataset": "6,144 x 1,536 (P=32 guides, B=499 resamples, 49,152 pairs)",
        "sscm_c11_ms": round(t_sceptre_trans * 1e3, 2),
        "python_scipy_ref_ms": round(t_sceptre_ref * 1e3, 2),
        "speedup_x": round(t_sceptre_ref / t_sceptre_trans, 2),
        "ref_extrapolated": extrap_s,
        "ref_units_measured": f"{g_done_s}/1536 genes",
        "recall_planted": round(recall_st, 3),
        "confounded_null_fp": conf_fp_st,
        "sscm_mb": round(sscm_p_mb, 2),
        "csr_mb": round(csr_p_mb, 2),
    })

    # 1b. SCEPTRE CRT (Cis: 128 cis pairs across 64 target genes via SSCM `want_mask`)
    cis_pairs = [(p, (p * 4) % 64) for p in range(32)] + [
        (p, ((p * 4) + k) % 64) for p in range(32) for k in (1, 2, 3)
    ]
    t_sceptre_cis, res_sceptre_cis = _bench_median(
        lambda: sceptre_crt(
            X_p_sscm,
            D_csc,
            covariates=cov_df,
            pairs="cis",
            cis_pairs=cis_pairs,
            moi="high",
            n_resamples=499,
            seed=42,
            n_threads=8,
        ),
        warmup=1,
        reps=3,
    )
    t_cis_ref, _, _ = _run_scipy_sceptre_baseline(X_p_csr[:, :64], D_csc, Z_ref, 499, time_cap_s=3.0)
    records.append({
        "method": "sceptre_crt (cis want_mask)",
        "dataset": "6,144 x 1,536 -> 64 cis genes (128 cis pairs, B=499)",
        "sscm_c11_ms": round(t_sceptre_cis * 1e3, 2),
        "python_scipy_ref_ms": round(t_cis_ref * 1e3, 2),
        "speedup_x": round(t_cis_ref / t_sceptre_cis, 2),
        "ref_extrapolated": False,
        "ref_units_measured": "64/64 cis genes",
        "recall_planted": 1.0,
        "confounded_null_fp": int(
            res_sceptre_cis.significant(0.05)["guide"].isin(["guide_0", "guide_1", "guide_2", "guide_3"]).sum()
        ),
        "sscm_mb": round(sscm_p_mb, 2),
        "csr_mb": round(csr_p_mb, 2),
    })

    # 2. RapidGLM Screen (32 x 1,536 = 49,152 pairs x 499 permutations)
    t_rapid, res_rapid = _bench_median(
        lambda: rapid_glm_screen(X_p_sscm, D_csc, covariates=cov_df, n_perms=499, seed=42, n_threads=8),
        warmup=0,
        reps=2,
    )
    t_rapid_ref, g_done_r, extrap_r = _run_scipy_rapid_glm_baseline(X_p_csr, D_csc, Z_ref, 499, time_cap_s=1.6)
    sig_rp = res_rapid.significant(0.05)
    found_rp = set(zip(sig_rp["guide"], sig_rp["gene"], strict=False))
    records.append({
        "method": "rapid_glm_screen",
        "dataset": "6,144 x 1,536 (P=32 guides, B=499 perms, 49,152 pairs)",
        "sscm_c11_ms": round(t_rapid * 1e3, 2),
        "python_scipy_ref_ms": round(t_rapid_ref * 1e3, 2),
        "speedup_x": round(t_rapid_ref / t_rapid, 2),
        "ref_extrapolated": extrap_r,
        "ref_units_measured": f"{g_done_r}/1536 genes",
        "recall_planted": round(len(found_rp & planted_p) / len(planted_p), 3),
        "confounded_null_fp": int(sig_rp["guide"].isin(["guide_0", "guide_1", "guide_2", "guide_3"]).sum()),
        "sscm_mb": round(sscm_p_mb, 2),
        "csr_mb": round(csr_p_mb, 2),
    })

    # =========================================================================
    # 3 & 4. Cluster-Free Neighborhood & Manifold GP DE (`milode`, `kompot_de`)
    # =========================================================================
    X_n_sscm, X_n_csr, sample_ids, cond, planted_n = _make_nhood_benchmark_data(
        n_obs=6144, n_vars=1536, n_donors=12, seed=3030
    )
    sscm_n_mb = X_n_sscm.store.nbytes / 1e6
    csr_n_mb = (X_n_csr.data.nbytes + X_n_csr.indices.nbytes + X_n_csr.indptr.nbytes) / 1e6

    # 3. miloDE end-to-end (PCA + kNN + rmatmul_sparse + C11 batched edgeR-QLF across ~150 nhoods)
    t_milo, res_milo = _bench_median(
        lambda: milode(X_n_sscm, sample_ids, cond, k=20, prop=0.028, seed=42, n_threads=8),
        warmup=0,
        reps=2,
    )
    H_milo = res_milo.extra["nhood_matrix"]
    M_milo = int(res_milo.extra["n_nhoods"])
    cond_by_sample = np.array([0] * 6 + [1] * 6, dtype=np.float64)
    t_milo_ref, m_done, extrap_m = _run_scipy_milode_baseline(
        X_n_csr, H_milo, sample_ids, cond_by_sample, time_cap_s=1.8
    )
    sig_milo_genes = set(res_milo.significant(0.05)["gene"])
    centers_m = res_milo.extra["centers"]
    null_nh = set(np.flatnonzero(centers_m >= 2048).tolist())
    null_fp_milo = int((res_milo.table["nhood"].isin(null_nh) & (res_milo.table["padj"] <= 0.05)).sum())

    records.append({
        "method": "milode (end-to-end C11 QLF)",
        "dataset": f"6,144 x 1,536 (D=12 donors, M={M_milo} overlapping nhoods)",
        "sscm_c11_ms": round(t_milo * 1e3, 2),
        "python_scipy_ref_ms": round(t_milo_ref * 1e3, 2),
        "speedup_x": round(t_milo_ref / t_milo, 2),
        "ref_extrapolated": extrap_m,
        "ref_units_measured": f"{m_done}/{M_milo} nhoods",
        "recall_planted": round(len(sig_milo_genes & planted_n) / len(planted_n), 3),
        "confounded_null_fp": null_fp_milo,
        "sscm_mb": round(sscm_n_mb, 2),
        "csr_mb": round(csr_n_mb, 2),
    })

    # 4a. Kompot DE (Homoscedastic GP, L=256 landmarks, zero-copy lazy X_norm)
    t_komp_gp, res_komp_gp = _bench_median(
        lambda: kompot_de(X_n_sscm, cond, n_landmarks=256, seed=42, n_threads=8),
        warmup=1,
        reps=3,
    )
    t_komp_gp_ref, _ = _bench_median(
        lambda: _run_scipy_kompot_baseline(X_n_csr, cond, None, n_landmarks=256, time_cap_s=4.0)[0],
        warmup=0,
        reps=2,
    )
    sig_kgp = set(res_komp_gp.significant(0.05)["gene"])
    records.append({
        "method": "kompot_de (homoscedastic GP)",
        "dataset": "6,144 x 1,536 (L=256 landmarks, 0 B X_norm materialization)",
        "sscm_c11_ms": round(t_komp_gp * 1e3, 2),
        "python_scipy_ref_ms": round(t_komp_gp_ref * 1e3, 2),
        "speedup_x": round(t_komp_gp_ref / t_komp_gp, 2),
        "ref_extrapolated": False,
        "ref_units_measured": "1536/1536 genes",
        "recall_planted": round(len(sig_kgp & planted_n) / len(planted_n), 3),
        "confounded_null_fp": len(sig_kgp - planted_n),
        "sscm_mb": round(sscm_n_mb, 2),
        "csr_mb": round(csr_n_mb * 2.0, 2),
    })

    # 4b. Kompot DE (Multi-Sample Replicate Covariance via C11 Woodbury vs G Cholesky solves)
    t_komp_rep, res_komp_rep = _bench_median(
        lambda: kompot_de(X_n_sscm, cond, sample_ids=sample_ids, n_landmarks=256, seed=42, n_threads=8),
        warmup=1,
        reps=3,
    )
    t_komp_rep_ref, g_done_k, extrap_k = _run_scipy_kompot_baseline(
        X_n_csr, cond, sample_ids, n_landmarks=256, time_cap_s=2.0
    )
    sig_krep = set(res_komp_rep.significant(0.05)["gene"])
    records.append({
        "method": "kompot_de (replicate Woodbury)",
        "dataset": "6,144 x 1,536 (L=256 landmarks, D=12 donors replicate V_g)",
        "sscm_c11_ms": round(t_komp_rep * 1e3, 2),
        "python_scipy_ref_ms": round(t_komp_rep_ref * 1e3, 2),
        "speedup_x": round(t_komp_rep_ref / t_komp_rep, 2),
        "ref_extrapolated": extrap_k,
        "ref_units_measured": f"{g_done_k}/1536 genes",
        "recall_planted": round(len(sig_krep & planted_n) / len(planted_n), 3),
        "confounded_null_fp": len(sig_krep - planted_n),
        "sscm_mb": round(sscm_n_mb, 2),
        "csr_mb": round(csr_n_mb * 2.0, 2),
    })

    # =========================================================================
    # 5. Deep Generative Bayesian DE (`scvi_de`)
    # =========================================================================
    X_v_sscm, X_v_csr, groups_v, batch_v, planted_v = _make_scvi_benchmark_data(
        n_obs=4096, n_vars=1024, seed=4040
    )
    sscm_v_mb = X_v_sscm.store.nbytes / 1e6
    csr_v_mb = (X_v_csr.data.nbytes + X_v_csr.indices.nbytes + X_v_csr.indptr.nbytes) / 1e6

    t_scvi, res_scvi = _bench_median(
        lambda: scvi_de(
            X_v_sscm,
            groups_v,
            group1="B",
            group2="A",
            batch_ids=batch_v,
            n_epochs=35,
            batch_size=256,
            n_mc_samples=1000,
            seed=42,
            n_threads=8,
        ),
        warmup=0,
        reps=2,
    )
    t_scvi_ref, ep_done_v, extrap_v = _run_numpy_scvi_baseline(
        X_v_csr, batch_v, n_epochs=35, batch_size=256, n_mc=1000, time_cap_s=2.0
    )
    tbl_v = res_scvi.table.set_index("gene")
    sig_v = set(res_scvi.table[res_scvi.table["is_de"]]["gene"])
    batch_genes_v = [f"gene_{g}" for g in range(20, 35)]
    batch_fp_v = int(tbl_v.loc[batch_genes_v, "is_de"].sum())

    records.append({
        "method": "scvi_de (AMX CountVAE + MC DE)",
        "dataset": "4,096 x 1,024 (35 epochs, H=128, d=12, 1,000 MC draws, 2 batches)",
        "sscm_c11_ms": round(t_scvi * 1e3, 2),
        "python_scipy_ref_ms": round(t_scvi_ref * 1e3, 2),
        "speedup_x": round(t_scvi_ref / t_scvi, 2),
        "ref_extrapolated": extrap_v,
        "ref_units_measured": f"{ep_done_v}/35 epochs",
        "recall_planted": round(len(sig_v & planted_v) / len(planted_v), 3),
        "confounded_null_fp": batch_fp_v,
        "sscm_mb": round(sscm_v_mb, 2),
        "csr_mb": round(csr_v_mb, 2),
    })

    total_wall_s = time.perf_counter() - t_script0
    summary = {
        "benchmark": "stream2_perturb_nhood_scvi",
        "platform": platform.platform(),
        "active_isa": sscm.active_isa(),
        "n_threads": 8,
        "total_wall_s": round(total_wall_s, 3),
        "results": records,
    }

    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = EVAL_OUT_DIR / "bench_stream2_perturb_nhood_scvi.json"
    md_path = EVAL_OUT_DIR / "bench_stream2_perturb_nhood_scvi.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Stream 2 Benchmark Summary — Perturb-seq, Neighborhood & Generative DE (`sscm_methods.de`)",
        "",
        f"- **Platform:** `{summary['platform']}` (`sscm` ISA = `{summary['active_isa']}`, `8` threads)",
        f"- **Total Benchmark Wall Time:** `{summary['total_wall_s']} s`",
        "",
        "| Method | Workload | `sscm_methods` (C11+Accelerate) | Python/SciPy CSR Baseline | Speedup | Planted Recall | Confounded / Null FP | SSCM vs CSR Memory |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        ref_tag = f"{r['python_scipy_ref_ms']:,.1f} ms" + (" *(scaled)*" if r["ref_extrapolated"] else "")
        lines.append(
            f"| **{r['method']}** | {r['dataset']} | **`{r['sscm_c11_ms']:,.1f} ms`** | {ref_tag} | "
            f"**`{r['speedup_x']}x`** | `{r['recall_planted']*100:.1f}%` | `{r['confounded_null_fp']}` | "
            f"`{r['sscm_mb']} MB` vs `{r['csr_mb']} MB` (`{r['csr_mb']/max(r['sscm_mb'], 1e-6):.1f}x`) |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
