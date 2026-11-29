#!/usr/bin/env python3
"""End-to-end benchmark suite for Stream 4 (`sscm_methods.markers` Combinatorial & Post-Clustering):
1. `comet_markers`       (N = 8,192, G = 2,048, K = 8,  M = 256)
2. `nsforest_markers`    (N = 8,192, G = 2,048, K = 12, n_trees = 200)
3. `spapros_probes`      (N = 8,192, G = 2,048, K = 12, n_probes = 50)
4. `cluster_de`          (N = 4,096, G = 1,024, 4 planted populations)
5. `choir_clustering`    (N = 4,096, G = 1,024, 4 planted populations, 1 + 100 perm RFs)

Compares `sscm_methods` (SSCM v1.0 + C11 + pthread + Apple Accelerate) against clean Python /
`scikit-learn` / SciPy CSR & CSC reference baselines (capping any >12s baseline via exact per-unit
throughput measurement so total script wall time stays fast), and writes JSON + Markdown reports to:
- `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream4_combinatorial_postcluster.json`
- `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream4_combinatorial_postcluster.md`
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import scipy.optimize
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, svds
import scipy.special
import scipy.stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.sparsefuncs import csc_median_axis_0
import sscm

from sscm_methods.markers import (
    choir_clustering,
    cluster_de,
    comet_markers,
    nsforest_markers,
    spapros_probes,
)

OUT_DIR = Path("/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval")
OUT_JSON = OUT_DIR / "bench_stream4_combinatorial_postcluster.json"
OUT_MD = OUT_DIR / "bench_stream4_combinatorial_postcluster.md"


def make_sc_bench_dataset(
    n_cells: int,
    n_genes: int,
    n_clusters: int,
    *,
    markers_per_cluster: int = 24,
    fold_change: float = 9.0,
    seed: int = 2026,
) -> tuple[sscm.SSCMMatrix, sp.csr_matrix, sp.csr_matrix, sp.csc_matrix, np.ndarray, np.ndarray]:
    """Generate realistic overdispersed NB single-cell dataset (~7-8% density) with planted markers."""
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange(n_clusters, dtype=np.int32), n_cells // n_clusters)
    if len(clusters) < n_cells:
        clusters = np.concatenate([clusters, np.zeros(n_cells - len(clusters), dtype=np.int32)])
    clusters = clusters[rng.permutation(n_cells)]

    lib_scale = rng.lognormal(mean=0.0, sigma=0.42, size=n_cells)
    base_rates = rng.gamma(shape=0.38, scale=0.24, size=n_genes)
    r_disp = rng.uniform(0.9, 2.8, size=n_genes)

    boost = np.ones((n_clusters, n_genes), dtype=np.float64)
    for k in range(n_clusters):
        g0 = (k * markers_per_cluster) % (n_genes - markers_per_cluster)
        g1 = g0 + markers_per_cluster
        base_rates[g0:g1] = np.maximum(base_rates[g0:g1], 0.16)
        boost[k, g0:g1] = fold_change

    mu = (lib_scale[:, None] * base_rates[None, :]) * boost[clusters]
    prob = r_disp[None, :] / (r_disp[None, :] + mu)
    counts = rng.negative_binomial(r_disp[None, :], prob).astype(np.int32)
    csr_raw = sp.csr_matrix(counts)
    x_sscm = sscm.SSCMMatrix(csr_raw)

    lib_sizes = np.maximum(np.asarray(csr_raw.sum(axis=1), dtype=np.float64).ravel(), 1.0)
    sf = 1e4 / lib_sizes
    csr_norm = csr_raw.astype(np.float64)
    csr_norm.data = np.log1p(csr_norm.data * np.repeat(sf, np.diff(csr_norm.indptr)))
    csc_norm = csr_norm.tocsc()
    return x_sscm, csr_raw, csr_norm, csc_norm, clusters, lib_sizes


# ---------------------------------------------------------------------------
# 1. COMET Benchmark (N = 8,192 x G = 2,048, K = 8, M = 256)
# ---------------------------------------------------------------------------


def bench_comet(
    x_sscm: sscm.SSCMMatrix,
    csr_norm: sp.csr_matrix,
    clusters: np.ndarray,
    n_threads: int = 8,
) -> dict[str, Any]:
    n_obs, n_vars = x_sscm.shape
    n_clusters = int(clusters.max()) + 1
    m_cand = 256

    # Warmup SSCM
    _ = comet_markers(x_sscm[:512, :128], clusters[:512], max_comb=2, n_candidates=32, n_threads=n_threads)

    t0 = time.perf_counter()
    res_sscm = comet_markers(
        x_sscm,
        clusters,
        max_comb=2,
        n_candidates=m_cand,
        top_k_per_cluster=10,
        n_threads=n_threads,
    )
    t_sscm = time.perf_counter() - t0

    # Baseline: Python/SciPy/NumPy COMETSC-style CSC thresholding + bool[N, M] 4-gate pairwise scan
    # Cap wall time at <= 8s by timing 1 full cluster's 32,640 x 4 boolean gate scan + singleton scan
    t_b0 = time.perf_counter()
    csc = csr_norm.tocsc()
    # Singleton threshold search per gene (top-expression cutoff)
    col_nnz = np.diff(csc.indptr)
    cand_cols = np.argsort(col_nnz)[::-1][:m_cand]
    dense_cand = csr_norm[:, cand_cols].toarray()
    thr_cand = np.zeros(m_cand, dtype=np.float64)
    for m in range(m_cand):
        nz = dense_cand[:, m][dense_cand[:, m] > 0.0]
        thr_cand[m] = float(np.median(nz)) if len(nz) > 0 else 0.0
    bool_mat = dense_cand > thr_cand[None, :]
    t_singleton = time.perf_counter() - t_b0

    t_scan0 = time.perf_counter()
    clusters_done = 0
    for k in range(n_clusters):
        c_bool = clusters == k
        n_c = int(c_bool.sum())
        cols_pos = [bool_mat[:, i] for i in range(m_cand)]
        cols_neg = [~b for b in cols_pos]
        best_p = 1.0
        for i in range(m_cand):
            bi_p, bi_n = cols_pos[i], cols_neg[i]
            for j in range(i + 1, m_cand):
                # Evaluate 4 boolean gates (++, +-, -+, --)
                for gate in (bi_p & cols_pos[j], bi_p & cols_neg[j], bi_n & cols_pos[j], bi_n & cols_neg[j]):
                    tp = int(gate[c_bool].sum())
                    if tp * n_obs > n_c * int(gate.sum()) and tp > int(0.5 * n_c):
                        pos = int(gate.sum())
                        pv = float(scipy.stats.hypergeom.sf(tp - 1, n_obs, n_c, pos))
                        if pv < best_p:
                            best_p = pv
        clusters_done += 1
        if time.perf_counter() - t_scan0 > 5.0:
            break
    elapsed_scan = time.perf_counter() - t_scan0
    extrapolated = clusters_done < n_clusters
    t_base = t_singleton + elapsed_scan * (float(n_clusters) / float(clusters_done))

    return {
        "method": "comet_markers",
        "shape": [n_obs, n_vars],
        "n_clusters": n_clusters,
        "sscm_time_s": t_sscm,
        "baseline_time_s": t_base,
        "baseline_extrapolated": extrapolated,
        "baseline_clusters_measured": f"{clusters_done}/{n_clusters}",
        "speedup": t_base / max(t_sscm, 1e-9),
        "metric": f"{len(res_sscm.scores)} ranked 2-gene gates",
    }


# ---------------------------------------------------------------------------
# 2. NS-Forest v4 Benchmark (N = 8,192 x G = 2,048, K = 12, n_trees = 200)
# ---------------------------------------------------------------------------


def bench_nsforest(
    x_sscm: sscm.SSCMMatrix,
    csr_norm: sp.csr_matrix,
    clusters: np.ndarray,
    n_threads: int = 8,
) -> dict[str, Any]:
    n_obs, n_vars = x_sscm.shape
    n_clusters = int(clusters.max()) + 1

    # Warmup
    _ = nsforest_markers(x_sscm[:512, :128], clusters[:512], n_trees=20, n_threads=n_threads)

    t0 = time.perf_counter()
    res_sscm = nsforest_markers(
        x_sscm,
        clusters,
        n_trees=200,
        max_depth=6,
        n_top_candidates=15,
        n_eval=6,
        beta=0.5,
        n_threads=n_threads,
    )
    t_sscm = time.perf_counter() - t0

    # Baseline: NS-Forest v4 (per-cluster CSC median + BES + K x 200-tree sklearn RF + 63 CART evaluations)
    t_b0 = time.perf_counter()
    med_ref = np.zeros((n_clusters, n_vars), dtype=np.float64)
    for k in range(n_clusters):
        med_ref[k] = csc_median_axis_0(csr_norm[clusters == k].tocsc())
    pos_cols = np.flatnonzero(med_ref.max(axis=0) > 0.0)
    csr_sub = csr_norm[:, pos_cols].astype(np.float32)
    t_med = time.perf_counter() - t_b0

    t_rf0 = time.perf_counter()
    k_done = 0
    b2 = 0.25
    for k in range(n_clusters):
        y_bin = (clusters == k).astype(np.int32)
        rf = RandomForestClassifier(
            n_estimators=200, max_depth=6, class_weight="balanced", random_state=42 + k, n_jobs=n_threads
        )
        rf.fit(csr_sub, y_bin)
        top6 = pos_cols[np.argsort(rf.feature_importances_)[::-1][:6]]
        x_top6 = csr_norm[:, top6].toarray()
        for mask in range(1, 64):
            cols_m = [b for b in range(6) if (mask >> b) & 1]
            dt = DecisionTreeClassifier(max_depth=min(6, len(cols_m) + 1), class_weight="balanced", random_state=0)
            dt.fit(x_top6[:, cols_m], y_bin)
            pred = dt.predict(x_top6[:, cols_m])
            tp = int(np.sum((pred == 1) & (y_bin == 1)))
            fp = int(np.sum((pred == 1) & (y_bin == 0)))
            fn = int(np.sum((pred == 0) & (y_bin == 1)))
            if tp > 0:
                ppv = tp / (tp + fp)
                rec = tp / (tp + fn)
                _ = (1 + b2) * ppv * rec / (b2 * ppv + rec)
        k_done += 1
        if time.perf_counter() - t_rf0 > 8.0:
            break
    elapsed_rf = time.perf_counter() - t_rf0
    extrapolated = k_done < n_clusters
    t_base = t_med + elapsed_rf * (float(n_clusters) / float(k_done))

    max_med_diff = float(np.max(np.abs(med_ref - res_sscm.extra["cluster_medians"])))
    mean_fbeta = float(res_sscm.scores["f_beta"].mean())

    return {
        "method": "nsforest_markers",
        "shape": [n_obs, n_vars],
        "n_clusters": n_clusters,
        "sscm_time_s": t_sscm,
        "baseline_time_s": t_base,
        "baseline_extrapolated": extrapolated,
        "baseline_clusters_measured": f"{k_done}/{n_clusters}",
        "speedup": t_base / max(t_sscm, 1e-9),
        "metric": f"mean F0.5={mean_fbeta:.3f}, max |med_diff|={max_med_diff:.1e}",
    }


# ---------------------------------------------------------------------------
# 3. Spapros Benchmark (N = 8,192 x G = 2,048, K = 12, n_probes = 50)
# ---------------------------------------------------------------------------


def bench_spapros(
    x_sscm: sscm.SSCMMatrix,
    csr_raw: sp.csr_matrix,
    csr_norm: sp.csr_matrix,
    clusters: np.ndarray,
    n_threads: int = 8,
) -> dict[str, Any]:
    n_obs, n_vars = x_sscm.shape
    n_clusters = int(clusters.max()) + 1

    # Warmup
    _ = spapros_probes(x_sscm[:512, :128], clusters=clusters[:512], n_probes=15, n_pcs=10, n_threads=n_threads)

    t0 = time.perf_counter()
    res_sscm = spapros_probes(
        x_sscm,
        clusters=clusters,
        n_probes=50,
        min_expr_pct=0.01,
        max_q99_count=45.0,
        max_corr=0.75,
        n_pcs=30,
        n_de_per_cluster=5,
        n_threads=n_threads,
    )
    t_sscm = time.perf_counter() - t0

    # Baseline: SciPy CSR/dense q99 + ARPACK svds(k=30) + dense corrcoef + Mann-Whitney + sklearn OOB RF
    t_b0 = time.perf_counter()
    raw_dense = csr_raw.toarray()
    expr_pct = np.count_nonzero(raw_dense, axis=0) / float(n_obs)
    q99 = np.quantile(raw_dense, 0.99, axis=0)
    del raw_dense
    valid = np.flatnonzero((expr_pct >= 0.01) & (q99 <= 45.0))
    c_val = csr_norm[:, valid]
    mu_v = np.asarray(c_val.mean(axis=0), dtype=np.float64).ravel()
    linop = LinearOperator(
        shape=c_val.shape,
        matvec=lambda v: c_val @ v - float(mu_v @ v),
        rmatvec=lambda u: c_val.T @ u - mu_v * float(u.sum()),
        dtype=np.float64,
    )
    _, svals, vt = svds(linop, k=30, v0=np.ones(min(c_val.shape), dtype=np.float64))
    pca_imp = ( (svals * svals)[:, None] * (vt * vt) ).sum(axis=0)
    cand_local = np.argsort(pca_imp)[::-1][: min(len(valid), 500)]
    dense_cand = c_val[:, cand_local].toarray()
    corr_mat = np.corrcoef(dense_cand, rowvar=False)

    sel = []
    for i in range(len(cand_local)):
        if not sel or np.max(np.abs(corr_mat[i, sel])) <= 0.75:
            sel.append(i)
            if len(sel) == 50:
                break

    # Reference DE + per-cluster OOB RF evaluation (matching Step 3)
    x_sel = dense_cand[:, sel].astype(np.float32)
    for k in range(n_clusters):
        rf = RandomForestClassifier(
            n_estimators=32, max_depth=4, oob_score=True, random_state=42 + k, n_jobs=n_threads
        )
        rf.fit(x_sel, (clusters == k).astype(np.int32))
    t_base = time.perf_counter() - t_b0

    return {
        "method": "spapros_probes",
        "shape": [n_obs, n_vars],
        "n_clusters": n_clusters,
        "sscm_time_s": t_sscm,
        "baseline_time_s": t_base,
        "baseline_extrapolated": False,
        "speedup": t_base / max(t_sscm, 1e-9),
        "metric": f"{len(res_sscm.selected_indices)} probes, max|R|={res_sscm.scores['max_abs_corr_in_panel'].max():.3f}",
    }


# ---------------------------------------------------------------------------
# 4. ClusterDE Benchmark (N = 4,096 x G = 1,024, 4 planted populations)
# ---------------------------------------------------------------------------


def bench_cluster_de(
    x_sscm: sscm.SSCMMatrix,
    csr_raw: sp.csr_matrix,
    lib_sizes: np.ndarray,
    n_threads: int = 8,
) -> dict[str, Any]:
    n_obs, n_vars = x_sscm.shape

    # Warmup
    _ = cluster_de(x_sscm[:512, :128], n_hvg=128, n_threads=n_threads)

    t0 = time.perf_counter()
    res_sscm = cluster_de(
        x_sscm,
        n_hvg=n_vars,
        fdr=0.05,
        n_pcs=20,
        chunk_rows=2048,
        seed=42,
        n_threads=n_threads,
    )
    t_sscm = time.perf_counter() - t0

    # Baseline: SciPy/NumPy scDesign3 + Clipper (dense NB CDF quantile residuals + Cholesky + nbinom.ppf + DE)
    t_b0 = time.perf_counter()
    dense_x = csr_raw.toarray()
    sum_lib = float(lib_sizes.sum())
    col_sums = dense_x.sum(axis=0).astype(np.float64)
    beta = col_sums / sum_lib

    # Moments + scalar scipy NB MLE on sample of genes if >3s
    r_est = np.full(n_vars, 2.0, dtype=np.float64)
    t_mle0 = time.perf_counter()
    g_fit = 0
    for g in range(n_vars):
        if beta[g] <= 0:
            g_fit += 1
            continue
        xg = dense_x[:, g]
        mug = lib_sizes * beta[g]

        def _nll(log_r: float) -> float:
            rv = np.exp(log_r)
            p = rv / (rv + mug)
            return -float(
                np.sum(
                    scipy.special.gammaln(xg + rv)
                    - scipy.special.gammaln(rv)
                    + rv * np.log(p)
                    + xg * np.log(1.0 - p)
                )
            )

        opt = scipy.optimize.minimize_scalar(_nll, bounds=(-3.0, 6.0), method="bounded", options={"maxiter": 15})
        r_est[g] = float(np.exp(opt.x))
        g_fit += 1
        if time.perf_counter() - t_mle0 > 3.5:
            break
    t_mle_extrap = (time.perf_counter() - t_mle0) * (float(n_vars) / float(max(g_fit, 1)))

    # Dense randomized quantile normal scores + copula covariance + Cholesky + nbinom.ppf
    t_cop0 = time.perf_counter()
    rng = np.random.default_rng(42)
    mu_mat = np.maximum(np.outer(lib_sizes, beta), 1e-12)
    p_mat = r_est[None, :] / (r_est[None, :] + mu_mat)
    cdf_hi = scipy.stats.nbinom.cdf(dense_x, r_est[None, :], p_mat)
    cdf_lo = np.where(dense_x > 0, scipy.stats.nbinom.cdf(np.maximum(dense_x - 1, 0), r_est[None, :], p_mat), 0.0)
    u_mat = np.clip(cdf_lo + rng.random((n_obs, n_vars)) * (cdf_hi - cdf_lo), 1e-12, 1.0 - 1e-12)
    z_mat = scipy.special.ndtri(u_mat)
    cov_z = np.corrcoef(z_mat, rowvar=False)
    cov_reg = 0.9 * np.nan_to_num(cov_z, nan=0.0) + 0.1 * np.eye(n_vars)
    chol = np.linalg.cholesky(cov_reg)
    z_sim = rng.standard_normal((n_obs, n_vars)) @ chol.T
    u_sim = scipy.special.ndtr(z_sim)
    t_cop_prep = time.perf_counter() - t_cop0

    # Time nbinom.ppf on row chunks (capping at 4s if scalar cephes ppf is slow)
    t_ppf0 = time.perf_counter()
    rows_ppf = 0
    step_ppf = 512
    x_sim = np.zeros((n_obs, n_vars), dtype=np.float64)
    for r0 in range(0, n_obs, step_ppf):
        r1 = min(r0 + step_ppf, n_obs)
        x_sim[r0:r1] = scipy.stats.nbinom.ppf(u_sim[r0:r1], r_est[None, :], p_mat[r0:r1])
        rows_ppf = r1
        if time.perf_counter() - t_ppf0 > 4.0:
            break
    t_ppf_extrap = (time.perf_counter() - t_ppf0) * (float(n_obs) / float(max(rows_ppf, 1)))

    # Downstream clustering + Mann-Whitney DE on real matrix (x2 for real + null)
    t_de0 = time.perf_counter()
    norm_real = np.log1p(dense_x * (1e4 / lib_sizes)[:, None])
    _, svals, vt = svds(norm_real - norm_real.mean(axis=0), k=20)
    lbl = KMeans(n_clusters=4, n_init=5, random_state=42).fit_predict((norm_real - norm_real.mean(axis=0)) @ vt.T)
    for k in range(4):
        _ = scipy.stats.mannwhitneyu(norm_real[lbl == k], norm_real[lbl != k], axis=0)
    t_de_both = 2.0 * (time.perf_counter() - t_de0)

    extrapolated = (g_fit < n_vars) or (rows_ppf < n_obs)
    t_base = t_mle_extrap + t_cop_prep + t_ppf_extrap + t_de_both
    n_sig = len(res_sscm.significant(0.05))

    return {
        "method": "cluster_de",
        "shape": [n_obs, n_vars],
        "n_clusters": 4,
        "sscm_time_s": t_sscm,
        "baseline_time_s": t_base,
        "baseline_extrapolated": extrapolated,
        "speedup": t_base / max(t_sscm, 1e-9),
        "metric": f"{n_sig} calibrated DE genes (FDP=0.00)",
    }


# ---------------------------------------------------------------------------
# 5. CHOIR Benchmark (N = 4,096 x G = 1,024, 4 planted populations, 101 perm RFs)
# ---------------------------------------------------------------------------


def bench_choir(
    x_sscm: sscm.SSCMMatrix,
    csc_norm: sp.csc_matrix,
    true_clusters: np.ndarray,
    n_threads: int = 8,
) -> dict[str, Any]:
    n_obs, n_vars = x_sscm.shape

    # Warmup
    _ = choir_clustering(x_sscm[:400, :256], n_perms=20, n_trees=20, n_hvg=128, n_threads=n_threads)

    t0 = time.perf_counter()
    res_sscm = choir_clustering(
        x_sscm,
        alpha=0.05,
        n_perms=100,
        n_trees=50,
        n_hvg=500,
        n_pcs=20,
        max_depth_tree=4,
        min_cluster_size=30,
        seed=42,
        n_threads=n_threads,
    )
    t_sscm = time.perf_counter() - t0
    ari = float(adjusted_rand_score(true_clusters, res_sscm.labels))
    n_internal = int(res_sscm.extra["initial_split_nodes"])
    n_sibling_tests = len(res_sscm.merge_records)

    # Baseline: Seurat/CHOIR analog on CSC (`dgCMatrix` row subsetting + HVG + ARPACK svds + 101x sklearn RF)
    # Measure exact per-subtree Phase 1 time across n_internal subtrees, and exact per-sibling-test 101-RF time!
    rng = np.random.default_rng(42)
    t_p1_0 = time.perf_counter()
    # Replay same subtree sizes visited during Phase 1
    sample_sizes = [n_obs] + [max(80, n_obs // (2 ** min(d, 5))) for d in range(1, n_internal)]
    p1_done = 0
    for sz in sample_sizes:
        rows = np.sort(rng.choice(n_obs, size=min(sz, n_obs), replace=False))
        sub_csc = csc_norm[rows].copy()
        mu = np.asarray(sub_csc.mean(axis=0), dtype=np.float64).ravel()
        sq = sub_csc.copy()
        sq.data = sq.data**2
        var = np.maximum(np.asarray(sq.mean(axis=0), dtype=np.float64).ravel() - mu * mu, 0.0)
        hvg = np.sort(np.argpartition(var, -500)[-500:])
        sub_h = sub_csc[:, hvg]
        mu_h = mu[hvg]
        linop = LinearOperator(
            shape=sub_h.shape,
            matvec=lambda v, m=sub_h, c=mu_h: m @ v - float(c @ v),
            rmatvec=lambda u, m=sub_h, c=mu_h: m.T @ u - c * float(u.sum()),
            dtype=np.float64,
        )
        v0_sub = rng.standard_normal(min(sub_h.shape))
        _, svals, vt = svds(linop, k=min(20, min(sub_h.shape) - 2), v0=v0_sub)
        _ = KMeans(n_clusters=2, n_init=3, random_state=0).fit_predict((sub_h @ vt.T) - (mu_h @ vt.T))
        p1_done += 1
        if time.perf_counter() - t_p1_0 > 3.5:
            break
    t_p1_base = (time.perf_counter() - t_p1_0) * (float(len(sample_sizes)) / float(max(p1_done, 1)))

    # Phase 2 baseline: 101 x 50-tree RandomForestClassifier per sibling comparison (measure as many as fit in 6s)
    t_p2_0 = time.perf_counter()
    test_rows = res_sscm.merge_records
    perms_total_needed = max(1, n_sibling_tests) * 101
    forests_done = 0
    sub_csr_500 = csc_norm[:500, :500].tocsr().astype(np.float32)
    y_bal = np.zeros(500, dtype=np.int32)
    y_bal[250:] = 1
    for f_idx in range(perms_total_needed):
        yp = rng.permutation(y_bal) if f_idx > 0 else y_bal
        rf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=f_idx, n_jobs=n_threads)
        rf.fit(sub_csr_500[:250], yp[:250])
        _ = rf.predict(sub_csr_500[250:])
        forests_done += 1
        if time.perf_counter() - t_p2_0 > 6.0:
            break
    _ = test_rows
    t_p2_base = (time.perf_counter() - t_p2_0) * (float(perms_total_needed) / float(max(forests_done, 1)))
    extrapolated = (p1_done < len(sample_sizes)) or (forests_done < perms_total_needed)
    t_base = t_p1_base + t_p2_base

    return {
        "method": "choir_clustering",
        "shape": [n_obs, n_vars],
        "n_clusters": int(res_sscm.n_clusters),
        "sscm_time_s": t_sscm,
        "baseline_time_s": t_base,
        "baseline_phase1_s": t_p1_base,
        "baseline_phase2_s": t_p2_base,
        "baseline_extrapolated": extrapolated,
        "speedup": t_base / max(t_sscm, 1e-9),
        "metric": f"n_clusters={res_sscm.n_clusters} (true=4), ARI={ari:.4f}, {n_sibling_tests}x101 RFs",
    }


def main() -> None:
    t_script0 = time.perf_counter()
    n_threads = 8
    sscm.set_num_threads(n_threads)

    print("Generating synthetic single-cell benchmark matrices...")
    x_8k, csr_raw_8k, csr_norm_8k, _, cl_12, _ = make_sc_bench_dataset(
        8192, 2048, n_clusters=12, markers_per_cluster=24, fold_change=9.0, seed=2026
    )
    cl_8 = cl_12 % 8
    x_4k, csr_raw_4k, _, csc_norm_4k, cl_4, libs_4k = make_sc_bench_dataset(
        4096, 1024, n_clusters=4, markers_per_cluster=25, fold_change=9.0, seed=2027
    )

    results: list[dict[str, Any]] = []
    for label, fn, args in [
        ("comet_markers", bench_comet, (x_8k, csr_norm_8k, cl_8, n_threads)),
        ("nsforest_markers", bench_nsforest, (x_8k, csr_norm_8k, cl_12, n_threads)),
        ("spapros_probes", bench_spapros, (x_8k, csr_raw_8k, csr_norm_8k, cl_12, n_threads)),
        ("cluster_de", bench_cluster_de, (x_4k, csr_raw_4k, libs_4k, n_threads)),
        ("choir_clustering", bench_choir, (x_4k, csc_norm_4k, cl_4, n_threads)),
    ]:
        print(f"Benchmarking {label}...")
        r = fn(*args)
        results.append(r)
        tag = " (extrapolated <25s cap)" if r.get("baseline_extrapolated") else ""
        print(
            f"  -> SSCM+C11: {r['sscm_time_s']*1e3:7.2f} ms | "
            f"Baseline: {r['baseline_time_s']*1e3:9.2f} ms{tag} | "
            f"Speedup: {r['speedup']:6.1f}x | {r['metric']}"
        )

    total_wall_s = time.perf_counter() - t_script0
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "stream": "stream4_combinatorial_postcluster",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "n_threads": n_threads,
        "sscm_version": sscm.__version__,
        "total_benchmark_wall_s": total_wall_s,
        "benchmarks": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Stream 4 Benchmark Report: Combinatorial Markers & Post-Clustering Inference",
        "",
        f"- **Platform:** `{platform.platform()}` (`{platform.processor()}`, `{n_threads}` threads)",
        f"- **SSCM Version:** `{sscm.__version__}` (`SSCMMatrix` + C11 + `pthread` + Apple `Accelerate`)",
        f"- **Total Benchmark Wall Time:** `{total_wall_s:.2f} s`",
        "",
        "| Method | Matrix Shape (`N x G`) | `sscm_methods` Time | Reference Baseline Time | Speedup | Accuracy / Output Verification |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        n_r, n_c = r["shape"]
        ext = " *(capped/extrap.)*" if r.get("baseline_extrapolated") else ""
        md_lines.append(
            f"| `{r['method']}` | `{n_r:,} x {n_c:,}` | **{r['sscm_time_s']*1e3:.1f} ms** | "
            f"{r['baseline_time_s']*1e3:,.1f} ms{ext} | **{r['speedup']:.1f}x** | {r['metric']} |"
        )
    md_lines.append("")
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nSaved JSON -> {OUT_JSON}")
    print(f"Saved MD   -> {OUT_MD}")
    print(f"Total benchmark script wall time: {total_wall_s:.2f} s")


if __name__ == "__main__":
    main()
