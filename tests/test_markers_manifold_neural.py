r"""Unit tests for `sscm_methods.markers.manifold` (`geneBasis`, `SCMER`) and
`sscm_methods.markers.neural_panel` (`PERSIST`).
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.linalg
import scipy.sparse as sp
import sscm

from sscm_methods.markers import genebasis_panel, persist_panel, scmer_panel
from sscm_methods.markers.manifold import (
    _C,
    _TileSlabStore,
    _build_scmer_reference_edges,
    _c11_knn_euclidean,
    _sample_random_knn_graph,
    _scmer_pseudo_grad,
    _solve_scmer_global_kkt,
    minkowski_graph_discrepancy,
    scmer_laplacian_gradient,
)
from sscm_methods.markers.neural_panel import _extract_distinct_panel_from_theta


# ------------------------------------------------------------------------------------------------
# Helpers & Brute-Force Dense Reference Oracles
# ------------------------------------------------------------------------------------------------


def _make_sscm_from_counts(counts: np.ndarray) -> sscm.SSCMMatrix:
    csr = sp.csr_matrix(np.asarray(counts, dtype=np.int32))
    return sscm.SSCMMatrix(sscm.Store.from_csr(csr), dtype=np.int32)


def _dense_log1p_norm(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    c64 = np.asarray(counts, dtype=np.float64)
    lib = c64.sum(axis=1)
    scale = np.divide(target_sum, lib, out=np.ones_like(lib), where=lib > 0.0)
    return np.log1p(c64 * scale[:, None])


def _dense_exact_knn(X_emb: np.ndarray, k: int) -> np.ndarray:
    """Brute-force float64 Euclidean kNN matching deterministic `(dist2, j)` tie-breaking."""
    X64 = np.asarray(X_emb, dtype=np.float64)
    N = X64.shape[0]
    diff = X64[:, None, :] - X64[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    np.fill_diagonal(d2, np.inf)
    # mergesort / lexsort preserves smaller j on exact ties
    knn = np.empty((N, k), dtype=np.int32)
    j_idx = np.arange(N, dtype=np.int32)
    for i in range(N):
        order = np.lexsort((j_idx, d2[i]))
        knn[i] = order[:k]
    return knn


def _dense_minkowski_oracle(X_dense: np.ndarray, knn_idx: np.ndarray, p: int) -> np.ndarray:
    """Brute-force dense float64 Minkowski L_p graph-lag discrepancy."""
    X64 = np.asarray(X_dense, dtype=np.float64)
    # Neighbor mean: [N, k, G] -> [N, G]
    lag = X64[knn_idx].mean(axis=1)
    ad = np.abs(X64 - lag)
    return np.sum(ad ** p, axis=0) ** (1.0 / float(p))


def _dense_genebasis_oracle(
    counts: np.ndarray,
    n_genes: int,
    *,
    k: int = 5,
    p_minkowski: int = 3,
    n_pcs: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure dense NumPy `geneBasis` (`gene_search`, `stat_type='idle'`) reference implementation."""
    X64 = _dense_log1p_norm(counts)
    X32 = X64.astype(np.float32)
    N, G = X64.shape
    n_pcs_eff = max(1, min(n_pcs, N - 1, G))

    # Exact covariance PCA on X64
    centered = X64 - X64.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(N - 1)
    cov = 0.5 * (cov + cov.T)
    _, evecs = scipy.linalg.eigh(cov, subset_by_index=(G - n_pcs_eff, G - 1))
    X_pca = (centered @ evecs[:, ::-1]).astype(np.float32)

    knn_true = _dense_exact_knn(X_pca, k)
    d_true = _dense_minkowski_oracle(X32, knn_true, p_minkowski)

    knn_rand = _sample_random_knn_graph(N, k, seed)
    selected: list[int] = []
    pick_scores: list[float] = []

    for step in range(n_genes):
        if step == 0:
            knn_sel = knn_rand
        else:
            sub = X32[:, selected]
            if sub.shape[1] > n_pcs:
                s64 = sub.astype(np.float64)
                sc = s64 - s64.mean(axis=0, keepdims=True)
                scov = sc.T @ sc
                scov = 0.5 * (scov + scov.T)
                _, sev = scipy.linalg.eigh(scov, subset_by_index=(sub.shape[1] - n_pcs, sub.shape[1] - 1))
                emb = (sc @ sev[:, ::-1]).astype(np.float32)
            else:
                emb = sub
            knn_sel = _dense_exact_knn(emb, k)

        d_sel = _dense_minkowski_oracle(X32, knn_sel, p_minkowski)
        diff = d_sel - d_true
        diff[selected] = -np.inf
        g_best = int(np.argmax(diff))
        selected.append(g_best)
        pick_scores.append(float(diff[g_best]))

    return np.asarray(selected, dtype=np.int64), np.asarray(pick_scores, dtype=np.float64), d_true


def _make_planted_manifold_counts(
    n_obs: int = 240,
    n_manifold_genes: int = 16,
    n_noise_genes: int = 64,
    seed: int = 123,
) -> tuple[sscm.SSCMMatrix, np.ndarray]:
    """Continuous ring + cluster manifold where genes `0..n_manifold_genes-1` vary smoothly along theta."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.0, 2.0 * np.pi, n_obs, endpoint=False)
    G = n_manifold_genes + n_noise_genes
    rates = np.zeros((n_obs, G), dtype=np.float64)

    for g in range(n_manifold_genes):
        phase = 2.0 * np.pi * (g / float(n_manifold_genes))
        tuning = np.exp(2.4 * np.cos(theta - phase))  # sharp localized bump on manifold
        rates[:, g] = 0.8 * tuning

    # High-variance uninformative i.i.d. noise genes independent of cell position theta
    for g in range(n_manifold_genes, G):
        mask = rng.random(n_obs) < 0.30
        rates[:, g] = mask * rng.gamma(shape=2.0, scale=3.5, size=n_obs)

    counts = rng.poisson(rates).astype(np.int32)
    # Ensure every cell has non-zero library size
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    return _make_sscm_from_counts(counts), counts


# ------------------------------------------------------------------------------------------------
# 1. geneBasis Tests: Minkowski L_p Oracle Agreement & Greedy Trajectory Exactness
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p_minkowski", [1, 2, 3, 4, 5])
def test_genebasis_minkowski_c11_vs_dense_oracle(p_minkowski: int) -> None:
    """C11 slabbed Minkowski L_p (cached & streaming) agrees with brute-force float64 oracle (< 1e-6)."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=180, n_manifold_genes=12, n_noise_genes=58, seed=17)
    X_dense32 = _dense_log1p_norm(counts).astype(np.float32)
    X_norm_f32 = np.log1p(
        X_sscm.astype(np.float64) * (1e4 / np.asarray(X_sscm.sum(axis=1), dtype=np.float64))[:, None]
    ).astype(np.float32)

    knn_idx = _sample_random_knn_graph(180, k=5, seed=99)
    oracle = _dense_minkowski_oracle(X_dense32, knn_idx, p_minkowski)

    c11_cached = minkowski_graph_discrepancy(X_norm_f32, knn_idx, p_minkowski=p_minkowski, slab_cols=32, n_threads=4)
    c11_stream = minkowski_graph_discrepancy(
        X_norm_f32, knn_idx, p_minkowski=p_minkowski, slab_cols=32, n_threads=4, stream_only=True
    )

    np.testing.assert_allclose(c11_cached, oracle, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(c11_stream, oracle, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("p_minkowski", [1, 2, 3])
def test_genebasis_panel_exact_greedy_order_and_scores_vs_oracle(p_minkowski: int) -> None:
    """`genebasis_panel` greedy selection order and Minkowski scores match dense NumPy oracle (< 1e-6)."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=160, n_manifold_genes=15, n_noise_genes=45, seed=42)
    n_pick = 12
    res = genebasis_panel(
        X_sscm,
        n_genes=n_pick,
        k=5,
        p_minkowski=p_minkowski,
        n_pcs=25,
        stat_type="idle",
        seed=42,
        n_threads=4,
    )
    ref_idx, ref_scores, ref_d_true = _dense_genebasis_oracle(
        counts, n_pick, k=5, p_minkowski=p_minkowski, n_pcs=25, seed=42
    )

    np.testing.assert_array_equal(res.selected_indices, ref_idx)
    np.testing.assert_allclose(res.scores["score"].to_numpy(), ref_scores, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res.extra["minkowski_true_all"], ref_d_true, rtol=1e-6, atol=1e-6)
    assert res.extra["final_manifold_score"] > res.extra["step_manifold_scores"][0]


def test_genebasis_panel_pc_projection_and_stat_variants() -> None:
    """Verify `t > n_pcs` panel projection (`n_genes > n_pcs`), `candidate_genes`, and `stat_type` modes."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=150, n_manifold_genes=14, n_noise_genes=36, seed=7)
    # n_genes=12 > n_pcs=6 exercises _project_panel_pcs on steps 7..12 and matches oracle!
    res = genebasis_panel(X_sscm, n_genes=12, k=5, p_minkowski=3, n_pcs=6, seed=7, n_threads=4)
    ref_idx, ref_scores, _ = _dense_genebasis_oracle(counts, 12, k=5, p_minkowski=3, n_pcs=6, seed=7)
    np.testing.assert_array_equal(res.selected_indices, ref_idx)
    np.testing.assert_allclose(res.scores["score"].to_numpy(), ref_scores, rtol=1e-6, atol=1e-6)

    # Candidate subsetting & standardized variants
    cand = np.arange(5, 40)
    res_sd = genebasis_panel(
        X_sscm, n_genes=8, k=5, candidate_genes=cand, stat_type="sd", seed=7, n_threads=2
    )
    assert len(res_sd.selected_indices) == 8
    assert set(res_sd.selected_indices).issubset(set(cand))
    assert len(set(res_sd.selected_indices)) == 8


# ------------------------------------------------------------------------------------------------
# 2. SCMER Tests: Exact Laplacian Gradient vs Pairwise & Finite-Diff, Plus Manifold Recovery
# ------------------------------------------------------------------------------------------------


def test_scmer_laplacian_gradient_matches_explicit_pairwise_signed_graph() -> None:
    """C11 slabbed Laplacian gradient matches explicit `sum_{i,j} A_{ij} (X_i - X_j)^2` (< 1e-10 f64, < 1e-6 f32)."""
    rng = np.random.default_rng(2026)
    X_sscm, counts = _make_planted_manifold_counts(n_obs=140, n_manifold_genes=10, n_noise_genes=60, seed=9)
    X64_dense = _dense_log1p_norm(counts)
    N, G = X64_dense.shape

    X_norm_64 = np.log1p(
        X_sscm.astype(np.float64) * (1e4 / np.asarray(X_sscm.sum(axis=1), dtype=np.float64))[:, None]
    )

    # Build a signed sparse edge matrix whose total weight sum is EXACTLY zero (attractive + repulsive!)
    n_edges = 900
    rows = rng.integers(0, N, size=n_edges, dtype=np.int32)
    cols = (rows + rng.integers(1, N, size=n_edges, dtype=np.int32)) % N
    vals = rng.normal(0.0, 1.0, size=n_edges)
    vals -= vals.mean()  # sum(A) == 0.0!
    A_csr = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))

    coo = A_csr.tocoo()
    diff = X64_dense[coo.row] - X64_dense[coo.col]
    explicit_grad = coo.data @ (diff * diff)
    assert explicit_grad.shape == (G,)

    X32_dense = X64_dense.astype(np.float32)
    diff32 = X32_dense[coo.row].astype(np.float64) - X32_dense[coo.col].astype(np.float64)
    explicit_grad_f32 = coo.data @ (diff32 * diff32)

    grad_c11_f64 = scmer_laplacian_gradient(X_norm_64, A_csr, slab_cols=24, n_threads=4, force_f64=True)
    grad_c11_f32 = scmer_laplacian_gradient(X_norm_64.astype(np.float32), A_csr, slab_cols=24, n_threads=4)

    np.testing.assert_allclose(grad_c11_f64, explicit_grad, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(grad_c11_f32, explicit_grad_f32, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(grad_c11_f32, explicit_grad, rtol=5e-5, atol=1e-4)


def test_scmer_kl_gradient_matches_central_finite_differences() -> None:
    """C11 `scmer_forward_kl_f32` + `scmer_laplacian_gradient` matches central finite differences (< 1e-6)."""
    rng = np.random.default_rng(55)
    X_sscm, counts = _make_planted_manifold_counts(n_obs=90, n_manifold_genes=8, n_noise_genes=22, seed=55)
    N, G = counts.shape
    X_norm_f32 = np.log1p(
        X_sscm.astype(np.float64) * (1e4 / np.asarray(X_sscm.sum(axis=1), dtype=np.float64))[:, None]
    ).astype(np.float32)
    X_dense32 = X_norm_f32.toarray()

    # Random sorted upper-triangular edge graph with positive + negative edges
    iu, iv = np.triu_indices(N, k=1)
    sel = np.sort(rng.choice(len(iu), size=400, replace=False))
    edge_u = np.ascontiguousarray(iu[sel], dtype=np.int32)
    edge_v = np.ascontiguousarray(iv[sel], dtype=np.int32)
    p_raw = np.where(rng.random(400) < 0.25, rng.uniform(0.2, 1.0, size=400), 0.0)
    p_tilde = np.ascontiguousarray(p_raw / p_raw.sum(), dtype=np.float64)
    gamma = np.ascontiguousarray(np.where(p_raw > 0.0, 1.0, 3.0), dtype=np.float64)

    # Sparse weight vector (half active, half zero)
    w = np.zeros(G, dtype=np.float64)
    active_init = rng.choice(G, size=10, replace=False)
    w[active_init] = rng.uniform(0.05, 0.8, size=10)

    alpha = np.empty(len(edge_u), dtype=np.float64)

    def loss_fn(w_vec: np.ndarray) -> float:
        act = np.flatnonzero(w_vec > 0.0)
        x_act = np.ascontiguousarray(X_dense32[:, act], dtype=np.float32)
        w_act = np.ascontiguousarray(w_vec[act], dtype=np.float64)
        return float(
            _C.scmer_forward_kl_f32(
                x_act, w_act, edge_u, edge_v, p_tilde, gamma, alpha,
                N, len(act), len(edge_u), 1, 2,
            )
        )

    _ = loss_fn(w)
    A_csr = sp.csr_matrix((alpha, (edge_u, edge_v)), shape=(N, N))
    analytic_grad = scmer_laplacian_gradient(X_norm_f32, A_csr, slab_cols=16, n_threads=2)

    # Also check explicit pairwise formula
    diff_pairs = X_dense32[edge_u].astype(np.float64) - X_dense32[edge_v].astype(np.float64)
    explicit_grad = alpha @ (diff_pairs * diff_pairs)
    np.testing.assert_allclose(analytic_grad, explicit_grad, rtol=1e-7, atol=1e-7)

    # Central finite differences across ALL G coordinates (perturb around w + eps > 0 where needed)
    eps = 1e-6
    w_int = w.copy()
    w_int[w_int == 0.0] = 1e-3  # interior point so two-sided FD is smooth
    _ = loss_fn(w_int)
    A_int = sp.csr_matrix((alpha.copy(), (edge_u, edge_v)), shape=(N, N))
    grad_int = scmer_laplacian_gradient(X_norm_f32, A_int, slab_cols=16, n_threads=2)

    fd_grad = np.empty(G, dtype=np.float64)
    for g in range(G):
        wp = w_int.copy()
        wm = w_int.copy()
        wp[g] += eps
        wm[g] -= eps
        fd_grad[g] = (loss_fn(wp) - loss_fn(wm)) / (2.0 * eps)

    np.testing.assert_allclose(grad_int, fd_grad, rtol=1e-6, atol=1e-6)


def test_scmer_panel_recovers_planted_manifold_genes() -> None:
    """`scmer_panel` recovers planted smooth manifold genes amidst high-variance uninformative noise."""
    X_sscm, _ = _make_planted_manifold_counts(n_obs=260, n_manifold_genes=16, n_noise_genes=84, seed=314)
    res = scmer_panel(X_sscm, n_genes=16, k=12, seed=42, n_threads=4)

    assert res.method == "SCMER"
    assert len(res.selected_indices) == 16
    assert len(set(res.selected_indices)) == 16
    planted = set(range(16))
    recovered = len(set(res.selected_indices) & planted)
    assert recovered >= 12, f"Expected >= 12/16 planted manifold genes, got {recovered}"
    assert np.all(res.scores["weight"].to_numpy() >= 0.0)


def test_scmer_panel_explicit_l1_kkt_optimality() -> None:
    """With explicit `l1_penalty`, OWL-QN solution satisfies non-negative orthant KKT stationarity."""
    X_sscm, _ = _make_planted_manifold_counts(n_obs=150, n_manifold_genes=10, n_noise_genes=40, seed=88)
    res = scmer_panel(X_sscm, n_genes=10, k=10, l1_penalty=0.02, max_iter=150, seed=88, n_threads=4)
    w = res.extra["weights_all"]
    grad = res.extra["grad_smooth_all"]
    l1 = res.extra["l1_penalty"]
    pg = np.where(w > 0.0, grad + l1, np.minimum(0.0, grad + l1))
    assert float(np.max(np.abs(pg))) < 5e-4


# ------------------------------------------------------------------------------------------------
# 3. PERSIST Tests: Supervised Classification & Unsupervised Two-Head Hurdle Reconstruction
# ------------------------------------------------------------------------------------------------


def test_persist_panel_supervised_classification_accuracy_and_markers() -> None:
    """Supervised `persist_panel` achieves high classification accuracy from binarized `X > 0` probes."""
    rng = np.random.default_rng(101)
    n_obs, n_classes, n_vars = 640, 6, 120
    labels = rng.integers(0, n_classes, size=n_obs)
    counts = np.zeros((n_obs, n_vars), dtype=np.int32)

    # Plant 2 binary marker genes per class (genes 0..11) + 108 uninformative high-dropout noise genes
    for c in range(n_classes):
        rows = np.flatnonzero(labels == c)
        counts[np.ix_(rows, [2 * c, 2 * c + 1])] = rng.integers(3, 14, size=(len(rows), 2))
        leak = rng.random((n_obs, 2)) < 0.03
        counts[:, 2 * c : 2 * c + 2] = np.maximum(counts[:, 2 * c : 2 * c + 2], leak.astype(np.int32) * 2)

    noise_on = rng.random((n_obs, n_vars - 12)) < 0.25
    counts[:, 12:] = noise_on * rng.poisson(5.0, size=(n_obs, n_vars - 12))

    X_sscm = _make_sscm_from_counts(counts)
    res = persist_panel(
        X_sscm,
        n_genes=12,
        labels=labels,
        n_hidden=64,
        eliminate_epochs=35,
        select_epochs=50,
        batch_size=128,
        seed=42,
        n_threads=4,
    )

    assert res.method == "PERSIST-classification"
    assert len(res.selected_indices) == 12
    assert len(set(res.selected_indices)) == 12
    assert res.extra["accuracy"] >= 0.93
    planted_hits = len(set(res.selected_indices) & set(range(12)))
    assert planted_hits >= 9, f"Expected >= 9/12 planted class markers, got {planted_hits}"


def test_persist_panel_unsupervised_hurdle_loss_and_factor_recovery() -> None:
    """Unsupervised Hurdle `persist_panel` decreases Hurdle loss monotonically and recovers latent factors."""
    rng = np.random.default_rng(11)
    n_obs, n_factors, n_vars = 750, 6, 140
    factors = rng.integers(0, n_factors, size=n_obs)
    counts = np.zeros((n_obs, n_vars), dtype=np.int32)

    # Genes 0..95: structured latent-factor module genes (2 clean drivers + 14 noisy downstream targets per factor)
    for f in range(n_factors):
        mask = factors == f
        counts[np.ix_(mask, [2 * f, 2 * f + 1])] = rng.integers(4, 12, size=(int(mask.sum()), 2))
        prob = np.where(mask[:, None], 0.60, 0.12)
        active = rng.random((n_obs, 14)) < prob
        counts[:, 12 + f * 14 : 12 + (f + 1) * 14] = active * rng.poisson(4.5, size=(n_obs, 14))

    # Genes 96..139: uninformative high-variance random Poisson noise genes
    counts[:, 96:] = (rng.random((n_obs, n_vars - 96)) < 0.25) * rng.poisson(4.5, size=(n_obs, n_vars - 96))
    X_sscm = _make_sscm_from_counts(counts)

    res = persist_panel(
        X_sscm,
        n_genes=12,
        labels=None,
        n_hidden=96,
        eliminate_epochs=35,
        select_epochs=55,
        batch_size=128,
        seed=7,
        n_threads=4,
    )

    assert res.method == "PERSIST-unsupervised"
    assert len(res.selected_indices) == 12
    # Strictly distinct non-duplicate probes
    assert len(set(res.selected_indices)) == 12

    # Overall training reduces Hurdle loss strongly, and discrete-panel Hurdle calibration is strictly monotonic
    assert res.extra["select_loss_history"][-1] < res.extra["select_loss_history"][0] * 0.5
    ft_hist = res.extra["finetune_loss_history"]
    assert len(ft_hist) >= 5
    assert bool(np.all(np.diff(ft_hist) <= 1e-6)), f"Expected monotonic Hurdle decrease, got {ft_hist}"
    assert res.extra["final_loss"] <= ft_hist[0]

    # Strong recovery of latent-factor genes vs uninformative noise genes (96..139)
    factor_hits = len(set(res.selected_indices) & set(range(96)))
    assert factor_hits >= 10, f"Expected >= 10/12 latent-factor genes, got {factor_hits}"


# ------------------------------------------------------------------------------------------------
# 4. SSCM-Backed Input Container Support (`SSCMMatrix`, `Store`, Lazy SSCM, `AnnData`) & Type Guard
# ------------------------------------------------------------------------------------------------


def test_sscm_backed_containers_and_anndata_support() -> None:
    """All three methods accept `SSCMMatrix`, `Store`, lazy SSCM views, and SSCM-backed `AnnData`."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=120, n_manifold_genes=8, n_noise_genes=24, seed=21)
    store = X_sscm._store
    lazy_view = X_sscm * 1.0

    var_names = [f"G_{i:03d}" for i in range(counts.shape[1])]
    obs_df = pd.DataFrame(
        {"cell_type": [f"ct_{i % 4}" for i in range(counts.shape[0])]},
        index=[f"c_{i}" for i in range(counts.shape[0])],
    )
    adata = ad.AnnData(X=X_sscm, obs=obs_df, var=pd.DataFrame(index=var_names))

    r_store = genebasis_panel(store, n_genes=6, k=5, n_pcs=10, seed=1, n_threads=2)
    r_lazy = genebasis_panel(lazy_view, n_genes=6, k=5, n_pcs=10, seed=1, n_threads=2)
    r_adata = genebasis_panel(adata, n_genes=6, k=5, n_pcs=10, seed=1, n_threads=2)

    np.testing.assert_array_equal(r_store.selected_indices, r_lazy.selected_indices)
    np.testing.assert_array_equal(r_store.selected_indices, r_adata.selected_indices)
    assert r_adata.selected_genes == [var_names[i] for i in r_adata.selected_indices]

    r_scmer = scmer_panel(adata, n_genes=6, k=8, n_pcs=10, max_iter=50, seed=1, n_threads=2)
    assert len(r_scmer.selected_genes) == 6
    assert all(g.startswith("G_") for g in r_scmer.selected_genes)

    r_persist = persist_panel(
        adata,
        n_genes=6,
        labels="cell_type",
        n_hidden=32,
        eliminate_epochs=10,
        select_epochs=15,
        batch_size=64,
        seed=1,
        n_threads=2,
    )
    assert r_persist.method == "PERSIST-classification"
    assert len(r_persist.selected_genes) == 6
    assert all(g.startswith("G_") for g in r_persist.selected_genes)


def test_genebasis_streaming_under_strict_decode_limit() -> None:
    """Under tight `sscm.decode_limit`, `genebasis_panel` streams single `[N, B]` slabs with bit-identical results."""
    X_sscm, _ = _make_planted_manifold_counts(n_obs=160, n_manifold_genes=12, n_noise_genes=52, seed=77)
    res_cached = genebasis_panel(X_sscm, n_genes=10, k=5, p_minkowski=3, n_pcs=15, seed=77, n_threads=4)
    # 160 * 64 * 4 = 40,960 B; setting decode_limit to 64 KB forces streaming slab path (`lim // 2 < 40 KB`)
    with sscm.decode_limit(65_536):
        res_stream = genebasis_panel(X_sscm, n_genes=10, k=5, p_minkowski=3, n_pcs=15, seed=77, n_threads=4)

    np.testing.assert_array_equal(res_stream.selected_indices, res_cached.selected_indices)
    np.testing.assert_allclose(res_stream.scores["score"].to_numpy(), res_cached.scores["score"].to_numpy(), rtol=1e-12, atol=1e-12)


def test_persist_unsupervised_hurdle_loss_decreases_with_larger_panel_size() -> None:
    """Unsupervised Hurdle reconstruction loss monotonically improves as panel size `n_genes` grows."""
    rng = np.random.default_rng(33)
    n_obs, n_factors, n_vars = 512, 8, 96
    factors = rng.integers(0, n_factors, size=n_obs)
    counts = np.zeros((n_obs, n_vars), dtype=np.int32)
    for f in range(n_factors):
        mask = factors == f
        counts[np.ix_(mask, range(f * 10, (f + 1) * 10))] = rng.poisson(5.0, size=(int(mask.sum()), 10))
    counts[:, 80:] = (rng.random((n_obs, 16)) < 0.20) * rng.poisson(3.0, size=(n_obs, 16))
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_sscm = _make_sscm_from_counts(counts)

    losses = []
    for k_probes in (2, 6, 14):
        r = persist_panel(
            X_sscm,
            n_genes=k_probes,
            labels=None,
            n_candidates=88,
            n_targets=80,
            n_hidden=64,
            eliminate_epochs=25,
            select_epochs=45,
            batch_size=128,
            seed=12,
            n_threads=4,
        )
        assert len(set(r.selected_indices)) == k_probes
        losses.append(r.extra["final_loss"])

    assert losses[2] < losses[1] < losses[0], f"Expected strictly decreasing Hurdle loss vs k, got {losses}"


def test_non_sscm_inputs_rejected_with_type_error() -> None:
    """Non-SSCM inputs (`csr_matrix`, `ndarray`, CSR-backed `AnnData`) raise `TypeError`."""
    csr = sp.eye(30, format="csr", dtype=np.int32)
    dense = np.ones((30, 15), dtype=np.int32)
    adata_csr = ad.AnnData(X=csr.astype(np.float32))

    for fn in (genebasis_panel, scmer_panel, persist_panel):
        with pytest.raises(TypeError, match="SSCM-backed"):
            fn(csr, n_genes=4)
        with pytest.raises(TypeError, match="SSCM-backed"):
            fn(dense, n_genes=4)
        with pytest.raises(TypeError, match="SSCM-backed"):
            fn(adata_csr, n_genes=4)


# ------------------------------------------------------------------------------------------------
# 5. Adversarial Audit Tests: C11 Numerical Gradients, KKT & Monotonicity, Streaming, Views, Edge Cases
# ------------------------------------------------------------------------------------------------


def test_c11_knn_exact_under_high_norm_tight_clusters_and_massive_ties() -> None:
    """`knn_euclidean_f32` matches float64 brute-force kNN exactly on tight high-norm clusters and >50 ties."""
    rng = np.random.default_rng(2027)
    X = np.empty((180, 16), dtype=np.float32)
    X[:90] = rng.uniform(4.0, 9.0, size=16).astype(np.float32)
    X[90:] = rng.uniform(0.5, 3.0, size=16).astype(np.float32)
    # Tight 1e-4 perturbation around high-norm cluster centers (would cancel completely in float32 sgemm!)
    X_tight = np.ascontiguousarray((X + rng.normal(0.0, 1e-4, size=X.shape).astype(np.float32))[rng.permutation(180)])
    # Also force 60 exact duplicate rows (> k + 24) to stress tie-breaking
    X_ties = X_tight.copy()
    X_ties[10:70] = X_ties[10]

    for mat in (X_tight, X_ties):
        idx_1, _ = _c11_knn_euclidean(mat, 6, 1)
        idx_8, _ = _c11_knn_euclidean(mat, 6, 8)
        ref = _dense_exact_knn(mat, 6)
        np.testing.assert_array_equal(idx_1, ref)
        np.testing.assert_array_equal(idx_8, ref)


def test_tile_slab_store_tiny_cache_budget_streaming_equivalence() -> None:
    """`_TileSlabStore` with tiny cache budget streams on-the-fly with 0-ULP / <1e-6 parity vs RAM cache."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=140, n_manifold_genes=10, n_noise_genes=54, seed=61)
    # Inject unexpressed zero columns to test zero-column slab handling in both cached & streaming modes
    counts[:, [0, 19, 63]] = 0
    counts[:, 1] = np.maximum(counts[:, 1], 1)
    X_sscm = _make_sscm_from_counts(counts)
    lib = np.asarray(X_sscm.sum(axis=1), dtype=np.float64)
    X_f32 = np.log1p(X_sscm.astype(np.float64) * (1e4 / lib)[:, None]).astype(np.float32)

    store_cached = _TileSlabStore(X_f32, slab_cols=16, n_threads=4, cache_budget_bytes=128 << 20)
    store_stream = _TileSlabStore(X_f32, slab_cols=16, n_threads=4, cache_budget_bytes=128)
    assert store_cached.cached_slabs is not None
    assert store_stream.cached_slabs is None

    knn = _sample_random_knn_graph(140, k=5, seed=13)
    for p in (1, 2, 3, 4, 5):
        m_c = store_cached.minkowski_lag(knn, p)
        m_s = store_stream.minkowski_lag(knn, p)
        np.testing.assert_allclose(m_s, m_c, rtol=0.0, atol=1e-13)
        assert np.all(m_c[[0, 19, 63]] == 0.0)

    rng = np.random.default_rng(61)
    iu, iv = np.triu_indices(140, k=1)
    sel = np.sort(rng.choice(len(iu), size=350, replace=False))
    eu, ev = iu[sel].astype(np.int32), iv[sel].astype(np.int32)
    alpha = rng.normal(0.0, 1.0, size=350)
    ip = np.ascontiguousarray(np.searchsorted(eu, np.arange(141)), dtype=np.int64)
    r_vec = np.ascontiguousarray(np.bincount(eu, weights=alpha, minlength=140) + np.bincount(ev, weights=alpha, minlength=140))
    g_c = store_cached.laplacian_quadform(ip, ev, alpha, r_vec)
    g_s = store_stream.laplacian_quadform(ip, ev, alpha, r_vec)
    np.testing.assert_allclose(g_s, g_c, rtol=0.0, atol=1e-13)
    assert np.all(g_c[[0, 19, 63]] == 0.0)

    cols = np.array([63, 1, 19, 12, 0, 35], dtype=np.int64)
    np.testing.assert_array_equal(store_stream.extract_cols(cols), store_cached.extract_cols(cols))
    b1, b2 = np.empty(140, dtype=np.float32), np.empty(140, dtype=np.float32)
    for col in (0, 1, 19, 42):
        store_cached.extract_single_col_into(col, b1)
        store_stream.extract_single_col_into(col, b2)
        np.testing.assert_array_equal(b2, b1)

    # End-to-end streaming equivalence under tight decode_limit for both geneBasis and SCMER
    gb_c = genebasis_panel(X_sscm, n_genes=8, k=5, seed=61, n_threads=4)
    sc_c = scmer_panel(X_sscm, n_genes=8, k=8, seed=61, n_threads=4)
    with sscm.decode_limit(32_768):
        gb_s = genebasis_panel(X_sscm, n_genes=8, k=5, seed=61, n_threads=4)
        sc_s = scmer_panel(X_sscm, n_genes=8, k=8, seed=61, n_threads=4)
    np.testing.assert_array_equal(gb_s.selected_indices, gb_c.selected_indices)
    np.testing.assert_allclose(gb_s.scores["score"].to_numpy(), gb_c.scores["score"].to_numpy(), atol=1e-6)
    np.testing.assert_array_equal(sc_s.selected_indices, sc_c.selected_indices)
    np.testing.assert_allclose(sc_s.scores["score"].to_numpy(), sc_c.scores["score"].to_numpy(), atol=1e-6)


def test_genebasis_stat_types_candidate_formats_and_n_genes_extremes() -> None:
    """Test `stat_type` variants (`idle`, `sd`, `zscore`, `norm_rand`), `candidate_genes` types, and `n_genes` bounds."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=120, n_manifold_genes=10, n_noise_genes=30, seed=19)
    var_names = [f"gene_{i:03d}" for i in range(counts.shape[1])]
    adata = ad.AnnData(X=X_sscm, var=pd.DataFrame(index=var_names))

    for st in ("idle", "sd", "zscore", "norm_rand"):
        r = genebasis_panel(adata, n_genes=6, k=5, stat_type=st, seed=19, n_threads=2)
        assert len(r.selected_indices) == 6
        assert len(set(r.selected_indices)) == 6
        assert np.all(np.isfinite(r.scores["score"].to_numpy()))

    # Arbitrary-order string gene names, integer indices, and boolean mask
    sub_idx = np.array([25, 3, 14, 0, 31, 7, 19, 2], dtype=np.int64)
    sub_names = [var_names[i] for i in sub_idx]
    bool_mask = np.zeros(counts.shape[1], dtype=bool)
    bool_mask[sub_idx] = True

    r_int = genebasis_panel(adata, n_genes=5, k=4, candidate_genes=sub_idx, seed=5, n_threads=2)
    r_str = genebasis_panel(adata, n_genes=5, k=4, candidate_genes=sub_names, seed=5, n_threads=2)
    r_bool = genebasis_panel(adata, n_genes=5, k=4, candidate_genes=bool_mask, seed=5, n_threads=2)
    np.testing.assert_array_equal(r_int.selected_indices, r_str.selected_indices)
    np.testing.assert_array_equal(np.sort(r_int.selected_indices), np.sort(r_bool.selected_indices))

    # Edge cases: n_genes = 1 and n_genes == len(candidate_genes)
    r_one = genebasis_panel(adata, n_genes=1, k=4, candidate_genes=sub_names[:1], seed=5, n_threads=2)
    assert len(r_one.selected_indices) == 1 and r_one.selected_indices[0] == sub_idx[0]

    r_all = genebasis_panel(adata, n_genes=len(sub_idx), k=4, candidate_genes=sub_names, seed=5, n_threads=2)
    assert len(r_all.selected_indices) == len(sub_idx)
    assert set(r_all.selected_indices) == set(sub_idx)


def test_scmer_active_set_reentry_kkt_and_strict_objective_monotonicity() -> None:
    """Verify inactive KKT-violating genes re-enter the active set, global KKT holds, and objective is monotonic."""
    X_sscm, counts = _make_planted_manifold_counts(n_obs=120, n_manifold_genes=8, n_noise_genes=42, seed=202)
    N, G = counts.shape
    lib = np.asarray(X_sscm.sum(axis=1), dtype=np.float64)
    X_norm = np.log1p(X_sscm.astype(np.float64) * (1e4 / lib)[:, None]).astype(np.float32)
    slab_store = _TileSlabStore(X_norm, slab_cols=32, n_threads=4)

    X_pca = X_norm.toarray()[:, :12]
    eu, ev, p_tilde, gamma, ip_A, idx_A = _build_scmer_reference_edges(X_pca, k=8, seed=202, n_threads=4)

    # Adversarially initialize active support ONLY on noise genes (8..15), leaving planted manifold genes (0..7) at 0!
    w_bad_init = np.zeros(G, dtype=np.float64)
    w_bad_init[8:16] = 0.5
    l1, l2 = 0.015, 1e-3

    w_opt, grad_all, obj_final, obj_hist = _solve_scmer_global_kkt(
        slab_store, w_bad_init, eu, ev, p_tilde, gamma, ip_A, idx_A,
        l1=l1, l2=l2, target_k=8, max_iter=150, n_threads=4,
    )
    # Objective must be strictly non-increasing at every OWL-QN step across outer working-set updates!
    assert len(obj_hist) >= 3
    assert bool(np.all(np.diff(obj_hist) <= 1e-12)), f"Non-monotonic SCMER objective: {obj_hist}"
    assert abs(obj_final - obj_hist[-1]) < 1e-12

    # Global KKT optimality across ALL G genes (active w_g > 0 AND inactive w_g == 0)
    pg_all = _scmer_pseudo_grad(w_opt, grad_all, l1)
    assert float(np.max(np.abs(pg_all))) < 1e-5
    assert bool(np.all(grad_all[w_opt == 0.0] + l1 >= -1e-5))
    # True manifold genes dropped at init must have re-entered with positive weights!
    assert int(np.sum(w_opt[:8] > 1e-4)) >= 4

    # Check l1_penalty extremes (huge l1 -> 0 nonzeros; l1=0 -> many nonzeros; n_genes=1 and n_genes=G_cand)
    sub_cands = list(range(18))
    for k_req, l1_arg in [(1, None), (18, None), (7, 1e4), (7, 0.0)]:
        r = scmer_panel(X_sscm, n_genes=k_req, k=6, l1_penalty=l1_arg, candidate_genes=sub_cands, max_iter=60, seed=9, n_threads=2)
        assert len(r.selected_indices) == k_req
        assert len(set(r.selected_indices)) == k_req
        assert set(r.selected_indices).issubset(set(sub_cands))
        assert bool(np.all(np.diff(r.extra["objective_history"]) <= 1e-12))


@pytest.mark.parametrize("is_supervised", [1, 0])
def test_persist_c11_stage1_and_stage2_finite_difference_gradients(is_supervised: int) -> None:
    """Finite-difference gradient verification (< 1e-4) for C11 PERSIST Stage 1 & Stage 2 (CE & Hurdle)."""
    rng = np.random.default_rng(31415 + is_supervised)
    B, G_c, K, H = 14, 8, 3, 6
    # Use G_t = 7 (O_dim = 14, not divisible by 4) for Hurdle so both ARM NEON float32x4 and scalar tail run!
    O_dim = 4 if is_supervised else 14
    X_bin = (rng.random((B, G_c)) > 0.35).astype(np.float32)
    y_arg = (
        rng.integers(0, O_dim, size=B, dtype=np.int32)
        if is_supervised
        else np.where(rng.random((B, O_dim // 2)) > 0.35, rng.uniform(0.4, 2.8, size=(B, O_dim // 2)), 0.0).astype(np.float32)
    )
    eps = np.float32(4e-3)  # Optimal central-FD step for float32 (~eps_f32^(1/3))

    # --- Stage 1 (`persist_eliminate_step_f32`): alpha, W1, b1, W2, b2, Wh, bh ---
    n_p1 = G_c + G_c * H + H + H * H + H + H * O_dim + O_dim
    p1 = rng.normal(0.0, 0.25, size=n_p1).astype(np.float32)
    off_b1 = G_c + G_c * H
    off_b2 = off_b1 + H + H * H
    # Keep pre-activations strictly away from ReLU 0-kink so objective is C^infty around p1
    p1[off_b1 : off_b1 + H] = 1.6
    p1[off_b2 : off_b2 + H] = 1.6
    m1 = np.zeros(n_p1, dtype=np.float32)
    v1 = np.zeros(n_p1, dtype=np.float32)
    sc1 = np.zeros(n_p1 + G_c + G_c * H + 5 * B * H + B * O_dim, dtype=np.float32)
    p1_orig = p1.copy()

    _C.persist_eliminate_step_f32(
        X_bin, y_arg, p1, m1, v1, sc1, B, G_c, H, O_dim, is_supervised, 1,
        0.75, 0.25, 0.0, 0.0, 0.0, 77777, 2,
    )
    g1_analytic = sc1[:n_p1].copy().astype(np.float64)
    g1_fd = np.empty(n_p1, dtype=np.float64)
    for idx in range(n_p1):
        pp = p1_orig.copy(); pp[idx] += eps
        pm = p1_orig.copy(); pm[idx] -= eps
        tl_p, pl_p = _C.persist_eliminate_step_f32(
            X_bin, y_arg, pp, m1, v1, sc1, B, G_c, H, O_dim, is_supervised, 1,
            0.75, 0.25, 0.0, 0.0, 0.0, 77777, 2,
        )
        tl_m, pl_m = _C.persist_eliminate_step_f32(
            X_bin, y_arg, pm, m1, v1, sc1, B, G_c, H, O_dim, is_supervised, 1,
            0.75, 0.25, 0.0, 0.0, 0.0, 77777, 2,
        )
        g1_fd[idx] = ((tl_p + pl_p) - (tl_m + pl_m)) / (float(pp[idx]) - float(pm[idx]))

    rel_err1 = np.max(np.abs(g1_analytic - g1_fd)) / max(np.max(np.abs(g1_fd)), 1e-8)
    assert rel_err1 < 1e-4, f"Stage 1 (sup={is_supervised}) FD rel_err={rel_err1:.3e}"

    # --- Stage 2 (`persist_select_step_f32`): Theta (with dup_lambda > 0), W1, b1, W2, b2, Wh, bh ---
    n_p2 = K * G_c + K * H + H + H * H + H + H * O_dim + O_dim
    p2 = rng.normal(0.0, 0.25, size=n_p2).astype(np.float32)
    off2_b1 = K * G_c + K * H
    off2_b2 = off2_b1 + H + H * H
    p2[off2_b1 : off2_b1 + H] = 1.6
    p2[off2_b2 : off2_b2 + H] = 1.6
    # Boost column 0 in Theta so col_p[0] > 1.0 strictly away from the max(0, col_p - 1) kink!
    p2[: K * G_c].reshape(K, G_c)[:, 0] = 1.8
    m2 = np.zeros(n_p2, dtype=np.float32)
    v2 = np.zeros(n_p2, dtype=np.float32)
    sc2 = np.zeros(n_p2 + 3 * K * G_c + G_c + 2 * B * K + 5 * B * H + B * O_dim, dtype=np.float32)
    dummy = np.zeros(1, dtype=np.float32)
    p2_orig = p2.copy()

    _C.persist_select_step_f32(
        X_bin, y_arg, dummy, p2, m2, v2, sc2, B, G_c, K, H, O_dim, is_supervised,
        0, 0, 1, 0.70, 0.35, 0.0, 0.0, 0.0, 88888, 2,
    )
    g2_analytic = sc2[:n_p2].copy().astype(np.float64)
    g2_fd = np.empty(n_p2, dtype=np.float64)
    for idx in range(n_p2):
        pp = p2_orig.copy(); pp[idx] += eps
        pm = p2_orig.copy(); pm[idx] -= eps
        tl_p, dl_p = _C.persist_select_step_f32(
            X_bin, y_arg, dummy, pp, m2, v2, sc2, B, G_c, K, H, O_dim, is_supervised,
            0, 0, 1, 0.70, 0.35, 0.0, 0.0, 0.0, 88888, 2,
        )
        tl_m, dl_m = _C.persist_select_step_f32(
            X_bin, y_arg, dummy, pm, m2, v2, sc2, B, G_c, K, H, O_dim, is_supervised,
            0, 0, 1, 0.70, 0.35, 0.0, 0.0, 0.0, 88888, 2,
        )
        g2_fd[idx] = ((tl_p + dl_p) - (tl_m + dl_m)) / (float(pp[idx]) - float(pm[idx]))

    rel_err2 = np.max(np.abs(g2_analytic - g2_fd)) / max(np.max(np.abs(g2_fd)), 1e-8)
    assert rel_err2 < 1e-4, f"Stage 2 (sup={is_supervised}) FD rel_err={rel_err2:.3e}"


def test_persist_stage2_deduplication_slot_alignment_and_k_near_gsub() -> None:
    """Verify Stage 2 deduplication preserves slot alignment under extreme collapse and when k == G_sub."""
    # All 4 slots collapse onto gene 2 at tiny temperature where exp() underflows runner-up probs to 0.0!
    theta = np.full((4, 6), -50.0, dtype=np.float32)
    theta[0, 2] = 10.0; theta[0, 4] = -5.0   # runner-up 4
    theta[1, 2] = 25.0; theta[1, 1] = -2.0   # highest confidence -> wins gene 2!
    theta[2, 2] = 15.0; theta[2, 5] = -3.0   # 2nd confidence -> must pick runner-up 5 (not index 0!)
    theta[3, 2] = 12.0; theta[3, 3] = -4.0   # 3rd confidence -> must pick runner-up 3!

    chosen, probs, M_hard = _extract_distinct_panel_from_theta(theta, 4, tau_final=1e-3)
    assert len(set(chosen)) == 4
    # Slot 1 won gene 2; slot 2 won 5; slot 3 won 3; slot 0 won 4 — each kept in its own slot index!
    np.testing.assert_array_equal(chosen, np.array([4, 2, 5, 3], dtype=np.int64))
    for s in range(4):
        assert M_hard[s, chosen[s]] == 1.0 and M_hard[s].sum() == 1.0
    assert probs[1] > 0.99

    # End-to-end persist_panel when k == G_sub - 1 and k == G_sub
    X_sscm, counts = _make_planted_manifold_counts(n_obs=80, n_manifold_genes=6, n_noise_genes=8, seed=108)
    labels = np.arange(80) % 3
    for k_req in (13, 14):
        for y in (labels, None):
            r = persist_panel(
                X_sscm, n_genes=k_req, labels=y, n_hidden=32,
                eliminate_epochs=6, select_epochs=10, batch_size=64, seed=108, n_threads=2,
            )
            assert len(r.selected_indices) == k_req
            assert len(set(r.selected_indices)) == k_req
            assert set(r.selected_indices).issubset(set(range(counts.shape[1])))


def test_sscm_views_transposed_log1p_anndata_layers_and_thread_determinism() -> None:
    """Verify permuted 2D views, `X.T`, lazy `log1p`, `AnnData` `.layers['counts']`, and `n_threads` determinism."""
    rng = np.random.default_rng(404)
    _, counts = _make_planted_manifold_counts(n_obs=120, n_manifold_genes=10, n_noise_genes=35, seed=404)
    counts[:, [1, 22, 44]] = 0  # include all-zero columns
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_full = _make_sscm_from_counts(counts)

    row_idx = rng.choice(120, size=90, replace=False)
    col_idx = rng.choice(45, size=32, replace=False)
    sub_counts = counts[np.ix_(row_idx, col_idx)]

    X_fresh = _make_sscm_from_counts(sub_counts)
    X_view = X_full[row_idx[:, None], col_idx]
    X_trans = _make_sscm_from_counts(sub_counts.T).T
    lib_sub = np.asarray(X_fresh.sum(axis=1), dtype=np.float64)
    X_log1p = np.log1p(X_view.astype(np.float64) * (1e4 / lib_sub)[:, None])

    var_names = [f"V_{j:02d}" for j in range(45)]
    obs_df = pd.DataFrame({"grp": [f"g_{i % 3}" for i in range(120)]}, index=[f"c_{i}" for i in range(120)])
    adata_layers = ad.AnnData(
        X=sp.csr_matrix(counts, dtype=np.float32),
        layers={"counts": X_full},
        obs=obs_df,
        var=pd.DataFrame(index=var_names),
    )[row_idx, col_idx]

    cand_local = [28, 3, 17, 0, 24, 11, 8, 19, 5, 14, 21, 2]
    labels_sub = np.asarray(adata_layers.obs["grp"])

    for fn, kw in [
        (genebasis_panel, dict(n_genes=6, k=5, candidate_genes=cand_local, seed=42)),
        (scmer_panel, dict(n_genes=6, k=6, candidate_genes=cand_local, max_iter=60, seed=42)),
        (persist_panel, dict(n_genes=6, labels=labels_sub, candidate_genes=cand_local, n_hidden=32, eliminate_epochs=8, select_epochs=12, batch_size=64, seed=42)),
        (persist_panel, dict(n_genes=6, labels=None, candidate_genes=cand_local, n_hidden=32, eliminate_epochs=8, select_epochs=12, batch_size=64, seed=42)),
    ]:
        r_fresh_1 = fn(X_fresh, n_threads=1, **kw)
        r_fresh_8 = fn(X_fresh, n_threads=8, **kw)
        r_view = fn(X_view, n_threads=4, **kw)
        r_trans = fn(X_trans, n_threads=4, **kw)
        r_log1p = fn(X_log1p, n_threads=4, **kw)

        kw_ad = dict(kw)
        if kw_ad.get("labels") is not None:
            kw_ad["labels"] = "grp"
        r_adata = fn(adata_layers, n_threads=4, **kw_ad)

        for other in (r_fresh_8, r_view, r_trans, r_log1p, r_adata):
            np.testing.assert_array_equal(other.selected_indices, r_fresh_1.selected_indices)
            np.testing.assert_allclose(
                other.scores["score"].to_numpy(), r_fresh_1.scores["score"].to_numpy(), rtol=1e-6, atol=1e-6
            )
        # Strict 0-ULP / 1e-13 thread determinism (n_threads=1 vs n_threads=8)
        np.testing.assert_allclose(
            r_fresh_8.scores["score"].to_numpy(), r_fresh_1.scores["score"].to_numpy(), rtol=0.0, atol=1e-13
        )
        assert r_adata.selected_genes == [var_names[col_idx[i]] for i in r_fresh_1.selected_indices]


def test_degenerate_all_zero_constant_and_large_counts_inputs() -> None:
    """Verify graceful finite behavior on all-zero matrices, constant columns, and large counts >= 500."""
    rng = np.random.default_rng(909)
    X_all_zero = _make_sscm_from_counts(np.zeros((45, 20), dtype=np.int32))
    X_const_700 = _make_sscm_from_counts(np.full((45, 20), 700, dtype=np.int32))

    c_large = rng.integers(0, 1500, size=(60, 28), dtype=np.int32)
    c_large[:, :4] = 0
    c_large[:, 4:8] = 650
    X_large = _make_sscm_from_counts(c_large)

    for X_deg in (X_all_zero, X_const_700, X_large):
        y_deg = np.arange(X_deg.shape[0]) % 3
        for fn, kw in [
            (genebasis_panel, dict(n_genes=5, k=4, seed=42, n_threads=4)),
            (scmer_panel, dict(n_genes=5, k=4, max_iter=40, seed=42, n_threads=4)),
            (persist_panel, dict(n_genes=5, labels=y_deg, n_hidden=24, eliminate_epochs=4, select_epochs=6, seed=42, n_threads=4)),
            (persist_panel, dict(n_genes=5, labels=None, n_hidden=24, eliminate_epochs=4, select_epochs=6, seed=42, n_threads=4)),
        ]:
            res = fn(X_deg, **kw)
            assert len(res.selected_indices) == 5
            assert len(set(res.selected_indices)) == 5
            assert bool(np.all(np.isfinite(res.scores["score"].to_numpy())))
