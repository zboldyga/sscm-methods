"""Comprehensive unit & statistical validation tests for Stream 4 (`sscm_methods.markers`):
- `comet_markers` & `nsforest_markers` (`combinatorial.py`)
- `spapros_probes` (`spatial_probes.py`)
- `cluster_de` & `choir_clustering` (`post_clustering.py`)

All `sscm_methods` inputs strictly use `sscm.SSCMMatrix`, `sscm.Store`, lazy SSCM expressions, or
SSCM-backed `anndata.AnnData`.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.stats
from sklearn.metrics import adjusted_rand_score
import sscm

import sscm_methods.markers as sm_markers
from sscm_methods._input import ClusteringResult, DEResult, PanelResult, bh_adjust, prepare_matrix
from sscm_methods.markers.combinatorial import (
    comet_markers,
    comet_pairwise_contingency,
    nsforest_markers,
    pack_bool_bitmasks_u64,
)
from sscm_methods.markers.post_clustering import _spectral_cluster_k, choir_clustering, cluster_de
from sscm_methods.markers.spatial_probes import spapros_probes


# ---------------------------------------------------------------------------
# Synthetic SSCM Dataset Fixtures
# ---------------------------------------------------------------------------


def _make_homogeneous_nb_sscm(
    n_cells: int = 900,
    n_genes: int = 600,
    seed: int = 42,
) -> sscm.SSCMMatrix:
    """Generate a pure 1-population homogeneous Negative Binomial count `SSCMMatrix`."""
    rng = np.random.default_rng(seed)
    lib_scale = rng.lognormal(mean=0.0, sigma=0.40, size=n_cells)
    base_rates = rng.gamma(shape=0.45, scale=0.30, size=n_genes)
    r_disp = rng.uniform(0.9, 3.0, size=n_genes)
    mu = lib_scale[:, None] * base_rates[None, :]
    prob = r_disp[None, :] / (r_disp[None, :] + mu)
    counts = rng.negative_binomial(r_disp[None, :], prob).astype(np.int32)
    return sscm.SSCMMatrix(sp.csr_matrix(counts))


def _make_multipop_nb_sscm(
    n_per_pop: int = 280,
    n_pops: int = 4,
    n_genes: int = 600,
    n_markers_per_pop: int = 20,
    fold_change: float = 8.5,
    seed: int = 123,
) -> tuple[sscm.SSCMMatrix, np.ndarray, set[str]]:
    """Generate a planted `K`-population NB count `SSCMMatrix` with non-overlapping DE marker blocks."""
    rng = np.random.default_rng(seed)
    n_cells = n_per_pop * n_pops
    labels = np.repeat(np.arange(n_pops, dtype=np.int32), n_per_pop)
    perm = rng.permutation(n_cells)
    labels = labels[perm]

    lib_scale = rng.lognormal(mean=0.0, sigma=0.38, size=n_cells)
    base_rates = rng.gamma(shape=0.45, scale=0.30, size=n_genes)
    r_disp = rng.uniform(1.0, 3.0, size=n_genes)

    boost = np.ones((n_pops, n_genes), dtype=np.float64)
    planted_de: set[str] = set()
    for k in range(n_pops):
        g0 = k * n_markers_per_pop
        g1 = g0 + n_markers_per_pop
        base_rates[g0:g1] = np.maximum(base_rates[g0:g1], 0.18)
        boost[k, g0:g1] = fold_change
        for g in range(g0, g1):
            planted_de.add(f"gene_{g}")

    mu = (lib_scale[:, None] * base_rates[None, :]) * boost[labels]
    prob = r_disp[None, :] / (r_disp[None, :] + mu)
    counts = rng.negative_binomial(r_disp[None, :], prob).astype(np.int32)
    return sscm.SSCMMatrix(sp.csr_matrix(counts)), labels, planted_de


# ---------------------------------------------------------------------------
# 1. Module Exports & SSCM Container Handling
# ---------------------------------------------------------------------------


def test_lazy_exports_and_sscm_containers() -> None:
    for fn_name in ("comet_markers", "nsforest_markers", "spapros_probes", "cluster_de", "choir_clustering"):
        assert hasattr(sm_markers, fn_name)
        assert callable(getattr(sm_markers, fn_name))

    x_mat, labels, _ = _make_multipop_nb_sscm(n_per_pop=60, n_pops=3, n_genes=80, n_markers_per_pop=6, seed=7)
    # 1) sscm.Store input
    r_store = comet_markers(x_mat.store, labels, max_comb=2, top_k_per_cluster=3, n_threads=4)
    assert isinstance(r_store, PanelResult) and len(r_store.scores) > 0

    # 2) Lazy transformed SSCM expression input
    pm = prepare_matrix(x_mat)
    r_lazy = spapros_probes(pm.X_norm, n_probes=10, n_pcs=8, n_threads=4)
    assert isinstance(r_lazy, PanelResult) and len(r_lazy.selected_indices) == 10

    # 3) SSCM-backed AnnData with obs column name & counts layer
    obs_df = pd.DataFrame(
        {"cell_type": pd.Categorical([f"ct_{c}" for c in labels])},
        index=pd.Index([f"cell_{i}" for i in range(len(labels))]),
    )
    adata = ad.AnnData(X=x_mat, obs=obs_df, layers={"counts": x_mat})
    r_ad = nsforest_markers(adata, "cell_type", n_trees=40, layer="counts", n_threads=4)
    assert isinstance(r_ad, PanelResult) and len(r_ad.scores) == 3


# ---------------------------------------------------------------------------
# 2. COMET Boolean Gate & Bitmask Contingency Tests
# ---------------------------------------------------------------------------


def test_comet_pairwise_bitmask_counts_match_numpy_truth_tables() -> None:
    """Verify exact match of all 4 boolean gates (++, +-, -+, --) including non-64-aligned N=213."""
    rng = np.random.default_rng(2026)
    n_obs, m_cand = 213, 37  # non-multiple of 64 to exercise tail bitmasking!
    bool_mat = rng.random((n_obs, m_cand)) < 0.28
    c_bool = rng.random(n_obs) < 0.22

    masks_u64 = pack_bool_bitmasks_u64(bool_mat)
    c_mask_u64 = pack_bool_bitmasks_u64(c_bool)
    res = comet_pairwise_contingency(masks_u64, c_mask_u64, n_obs, n_threads=4)

    idx = 0
    for i in range(m_cand):
        bi = bool_mat[:, i]
        ni = ~bi
        for j in range(i + 1, m_cand):
            bj = bool_mat[:, j]
            nj = ~bj
            for gate_key, expr in (
                ("pp", bi & bj),
                ("pm", bi & nj),
                ("mp", ni & bj),
                ("mm", ni & nj),
            ):
                assert res[f"pos_{gate_key}"][idx] == int(expr.sum()), f"pos_{gate_key} mismatch at ({i},{j})"
                assert res[f"tp_{gate_key}"][idx] == int(expr[c_bool].sum()), f"tp_{gate_key} mismatch at ({i},{j})"
            idx += 1


def test_comet_markers_contingency_and_hypergeom_pvals_exact() -> None:
    """Verify returned COMET TP/FP/FN/TN/TPR/TNR and exact hypergeometric upper-tail p-values."""
    x_mat, labels, _ = _make_multipop_nb_sscm(n_per_pop=50, n_pops=3, n_genes=40, n_markers_per_pop=4, seed=11)
    res = comet_markers(x_mat, labels, max_comb=2, n_candidates=40, top_k_per_cluster=8, n_threads=4)
    pm = prepare_matrix(x_mat)
    x_dense = pm.X_norm.toarray()
    thr_mat = res.extra["singleton_thresholds"]  # [K, G]
    n_obs = pm.n_obs

    assert len(res.scores) == 3 * 8
    for row in res.scores.itertuples(index=False):
        k = int(row.cluster)
        c_mask = labels == k
        n_c = int(c_mask.sum())
        n_bg = n_obs - n_c

        # Reconstruct exact boolean gate expression in NumPy
        # Parse signs from gate string e.g. "gene_4+ & gene_9-"
        parts = [p.strip() for p in row.gate.split("&")]
        gate_eval = np.ones(n_obs, dtype=bool)
        for p_str, g_idx in zip(parts, row.gene_indices, strict=True):
            sign_pos = p_str.endswith("+")
            # Find threshold used (own cluster if informative, else best sister cluster)
            lp_k = res.extra["singleton_log_pvals"][k, g_idx]
            thr = thr_mat[k, g_idx]
            if thr == 0.0 and lp_k == 0.0:
                best_sis = int(np.argmin(res.extra["singleton_log_pvals"][:, g_idx]))
                thr = thr_mat[best_sis, g_idx]
            expr_g = x_dense[:, g_idx] > thr
            gate_eval &= expr_g if sign_pos else (~expr_g)

        tp_np = int(gate_eval[c_mask].sum())
        fp_np = int(gate_eval[~c_mask].sum())
        assert row.TP == tp_np
        assert row.FP == fp_np
        assert row.FN == n_c - tp_np
        assert row.TN == n_bg - fp_np
        assert np.isclose(row.TPR, tp_np / n_c, atol=1e-12)
        assert np.isclose(row.TNR, (n_bg - fp_np) / n_bg, atol=1e-12)

        ref_pval = float(scipy.stats.hypergeom.sf(tp_np - 1, n_obs, n_c, tp_np + fp_np))
        if ref_pval > 1e-250:
            assert np.isclose(row.hypergeom_pval, ref_pval, rtol=1e-6, atol=1e-15)


def test_comet_recovers_planted_xor_and_negation_gate() -> None:
    """Plant Cluster 0 = A+ & B-, Cluster 1 = A+ & B+, Cluster 2 = A- & B+, Cluster 3 = A- & B-.
    Neither gene A nor gene B alone separates any cluster (each is expressed in 50% of cells across 2 clusters),
    but 2-gene boolean gates achieve ~100% TPR & TNR!
    """
    rng = np.random.default_rng(314)
    n_per = 120
    n_obs = 4 * n_per
    n_genes = 120
    clusters = np.repeat(np.arange(4, dtype=np.int32), n_per)

    # Background Poisson noise across all genes
    counts = rng.poisson(0.15, size=(n_obs, n_genes)).astype(np.int32)
    counts[:, 20:30] += rng.poisson(3.0, size=(n_obs, 10)).astype(np.int32)  # housekeeping for stable lib_sizes

    # Gene 4 (A): expressed in Clusters 0 and 1, zero in Clusters 2 and 3
    counts[clusters == 0, 4] = rng.poisson(12.0, size=n_per) + 2
    counts[clusters == 1, 4] = rng.poisson(12.0, size=n_per) + 2
    counts[(clusters == 2) | (clusters == 3), 4] = 0

    # Gene 9 (B): expressed in Clusters 1 and 2, zero in Clusters 0 and 3
    counts[clusters == 1, 9] = rng.poisson(12.0, size=n_per) + 2
    counts[clusters == 2, 9] = rng.poisson(12.0, size=n_per) + 2
    counts[(clusters == 0) | (clusters == 3), 9] = 0

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))

    # Verify 1-gene gates CANNOT achieve high specificity (TNR <= ~0.68 for TPR >= 0.9)
    res_1 = comet_markers(x_sscm, clusters, max_comb=1, top_k_per_cluster=3, n_threads=4)
    c0_best1 = res_1.scores[res_1.scores["cluster"] == 0].iloc[0]
    assert c0_best1["TNR"] < 0.75

    # Verify 2-gene COMET recovers exact boolean gates (Cluster 0 -> gene_4+ & gene_9-) with ~100% TPR & TNR!
    res_2 = comet_markers(x_sscm, clusters, max_comb=2, top_k_per_cluster=5, n_threads=4)
    expected_terms = {
        0: {"gene_4+", "gene_9-"},
        1: {"gene_4+", "gene_9+"},
        2: {"gene_4-", "gene_9+"},
        3: {"gene_4-", "gene_9-"},
    }
    for k, want_terms in expected_terms.items():
        top_row = res_2.scores[res_2.scores["cluster"] == k].iloc[0]
        got_terms = {t.strip() for t in top_row["gate"].split("&")}
        assert got_terms == want_terms, f"Cluster {k}: expected {want_terms}, got {top_row['gate']}"
        assert top_row["TPR"] >= 0.98
        assert top_row["TNR"] >= 0.98


def test_comet_max_comb_3_recovers_triplet_gate() -> None:
    """Verify 3-gene triplet scan (max_comb=3) recovers an 8-cluster 3-bit boolean cube (A+ & B+ & C-)."""
    rng = np.random.default_rng(999)
    n_per = 50
    n_obs = 8 * n_per
    n_genes = 60
    clusters = np.repeat(np.arange(8, dtype=np.int32), n_per)
    counts = rng.poisson(0.12, size=(n_obs, n_genes)).astype(np.int32)
    counts[:, 10:20] += rng.poisson(4.0, size=(n_obs, 10)).astype(np.int32)

    # Plant 3 binary cube genes at indices (1, 3, 5); Cluster 3 = (bit0=1, bit1=1, bit2=0) -> gene_1+ & gene_3+ & gene_5-
    cube_genes = [1, 3, 5]
    for bit_pos, g in enumerate(cube_genes):
        on_mask = ((clusters >> bit_pos) & 1) == 1
        counts[on_mask, g] = rng.poisson(14.0, size=int(on_mask.sum())) + 3
        counts[~on_mask, g] = 0

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))
    res_3 = comet_markers(x_sscm, clusters, max_comb=3, n_candidates=48, top_k_per_cluster=3, n_threads=4)
    c3_top = res_3.scores[res_3.scores["cluster"] == 3].iloc[0]
    assert c3_top["comb_size"] == 3
    assert {t.strip() for t in c3_top["gate"].split("&")} == {"gene_1+", "gene_3+", "gene_5-"}
    assert c3_top["TPR"] >= 0.98 and c3_top["TNR"] >= 0.98


def test_comet_validation_errors() -> None:
    x_sscm = _make_homogeneous_nb_sscm(n_cells=64, n_genes=32, seed=1)
    lbl = np.zeros(64, dtype=np.int32)
    lbl[32:] = 1
    with pytest.raises(ValueError, match="max_comb"):
        comet_markers(x_sscm, lbl, max_comb=4)
    with pytest.raises(ValueError, match="clusters"):
        comet_markers(x_sscm, np.zeros(10, dtype=np.int32))


# ---------------------------------------------------------------------------
# 3. NS-Forest v4 Medians, BES, & Minimal Barcode Tests
# ---------------------------------------------------------------------------


def test_nsforest_exact_cluster_medians_and_bes_bounds() -> None:
    """Verify exact cluster medians match np.median across odd & even cluster sizes and BES in [0, 1]."""
    rng = np.random.default_rng(77)
    # Deliberately mix odd (45, 53) and even (48, 54) cluster sizes
    sizes = [45, 48, 53, 54]
    clusters = np.concatenate([np.full(sz, k, dtype=np.int32) for k, sz in enumerate(sizes)])
    n_obs = len(clusters)
    n_genes = 150
    counts = rng.negative_binomial(1.5, 0.45, size=(n_obs, n_genes)).astype(np.int32)
    # Zero out varying fractions to hit exact 50% median boundaries
    mask_zero = rng.random((n_obs, n_genes)) < 0.55
    counts[mask_zero] = 0

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))
    res = nsforest_markers(x_sscm, clusters, n_trees=60, seed=42, n_threads=4)

    pm = prepare_matrix(x_sscm)
    x_dense = pm.X_norm.toarray()
    med_got = res.extra["cluster_medians"]
    bes_got = res.extra["bes"]

    med_ref = np.zeros((4, n_genes), dtype=np.float64)
    for k in range(4):
        med_ref[k] = np.median(x_dense[clusters == k], axis=0)

    assert np.max(np.abs(med_got - med_ref)) < 1e-12
    assert np.all(bes_got >= 0.0) and np.all(bes_got <= 1.0)
    # Wherever cluster median is 0, BES must be strictly 0
    assert np.all(bes_got[med_ref == 0.0] == 0.0)

    # Verify exact BES formula on positive medians
    for k in range(4):
        pos = med_ref[k] > 0.0
        if np.any(pos):
            expected = np.maximum(0.0, 1.0 - med_ref[:, pos] / med_ref[k, pos][None, :]).sum(axis=0) / 3.0
            assert np.allclose(bes_got[k, pos], expected, atol=1e-12)


def test_nsforest_recovers_minimal_combinatorial_barcodes_and_parsimony() -> None:
    """Plant:
    - Cluster 0: minimal 2-gene positive barcode (gene_2 shared with C1, gene_5 shared with C2) -> {gene_2, gene_5}
    - Cluster 3: exclusive 1-gene marker (gene_8) -> parsimoniously selects n_markers == 1 ({gene_8})!
    """
    rng = np.random.default_rng(515)
    n_per = 100
    n_obs = 4 * n_per
    n_genes = 100
    clusters = np.repeat(np.arange(4, dtype=np.int32), n_per)

    counts = rng.poisson(0.2, size=(n_obs, n_genes)).astype(np.int32)
    counts[:, 30:45] += rng.poisson(4.0, size=(n_obs, 15)).astype(np.int32)

    # Cluster 0 requires BOTH gene_2 AND gene_5
    counts[(clusters == 0) | (clusters == 1), 2] = rng.poisson(14.0, size=2 * n_per) + 4
    counts[(clusters == 2) | (clusters == 3), 2] = 0

    counts[(clusters == 0) | (clusters == 2), 5] = rng.poisson(14.0, size=2 * n_per) + 4
    counts[(clusters == 1) | (clusters == 3), 5] = 0

    # Cluster 1 & 2 get one extra helper gene so all clusters are distinct
    counts[clusters == 1, 6] = rng.poisson(14.0, size=n_per) + 4
    counts[clusters != 1, 6] = 0
    counts[clusters == 2, 7] = rng.poisson(14.0, size=n_per) + 4
    counts[clusters != 2, 7] = 0

    # Cluster 3 has a single exclusive marker gene_8 (plus a weaker redundant marker gene_9)
    counts[clusters == 3, 8] = rng.poisson(16.0, size=n_per) + 5
    counts[clusters != 3, 8] = 0

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))
    res = nsforest_markers(x_sscm, clusters, n_trees=150, max_depth=6, beta=0.5, seed=42, n_threads=4)

    df = res.scores.set_index("cluster")
    assert set(df.loc[0, "barcode_genes"]) == {"gene_2", "gene_5"}
    assert df.loc[0, "f_beta"] >= 0.92

    # Parsimony check on Cluster 3: single marker gene_8 suffices!
    assert df.loc[3, "barcode_genes"] == ("gene_8",)
    assert df.loc[3, "n_markers"] == 1
    assert df.loc[3, "f_beta"] >= 0.95
    assert np.isclose(df.loc[3, "on_target_fraction"], 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Spapros Optical-Crowding, Correlation, & Tree Refinement Tests
# ---------------------------------------------------------------------------


def test_spapros_q99_exact_and_optical_crowding_strictly_enforced() -> None:
    """Verify C11 q99 matches np.quantile(..., 0.99) and max_q99_count + min_expr_pct strictly exclude violators."""
    rng = np.random.default_rng(808)
    n_obs, n_genes = 400, 120
    counts = rng.negative_binomial(1.8, 0.4, size=(n_obs, n_genes)).astype(np.int32)
    counts[rng.random((n_obs, n_genes)) < 0.6] = 0

    # Plant 10 hyper-variable but optically saturating genes (counts ~ 200 >> max_q99_count=25)
    for g in range(10):
        hi_cells = rng.choice(n_obs, size=100, replace=False)
        counts[hi_cells, g] = rng.integers(120, 250, size=100, dtype=np.int32)

    # Plant 5 ultra-rare genes (< 2% detection < min_expr_pct=0.05)
    for g in range(10, 15):
        counts[:, g] = 0
        counts[:3, g] = 15

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))
    res = spapros_probes(
        x_sscm,
        n_probes=25,
        min_expr_pct=0.05,
        max_q99_count=25.0,
        max_corr=0.80,
        seed=42,
        n_threads=4,
    )

    q99_ref = np.quantile(counts.astype(np.float64), 0.99, axis=0)
    assert np.max(np.abs(res.extra["q99_counts"] - q99_ref)) < 1e-11

    assert len(res.selected_indices) == 25
    assert np.all(res.scores["q99_count"] <= 25.0)
    assert np.all(res.scores["expr_pct"] >= 0.05)
    # None of the saturating genes 0..9 or ultra-rare genes 10..14 may be selected
    assert len(set(res.selected_indices.tolist()) & set(range(15))) == 0


def test_spapros_strictly_respects_max_corr_threshold() -> None:
    """Plant 6 collinear duplicate blocks of 8 genes each; verify at most 1 gene per block is picked under max_corr."""
    rng = np.random.default_rng(909)
    n_obs = 500
    n_blocks = 6
    block_sz = 8
    n_extra = 60
    n_genes = n_blocks * block_sz + n_extra

    counts = np.zeros((n_obs, n_genes), dtype=np.int32)
    for b in range(n_blocks):
        latent = rng.poisson(6.0, size=n_obs) * (rng.random(n_obs) < 0.4)
        for j in range(block_sz):
            # Nearly identical copies (r > 0.92)
            noise = rng.binomial(1, 0.05, size=n_obs)
            counts[:, b * block_sz + j] = np.maximum(0, latent + noise).astype(np.int32)

    counts[:, n_blocks * block_sz :] = rng.poisson(1.8, size=(n_obs, n_extra)).astype(np.int32)
    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))

    max_c = 0.55
    res = spapros_probes(x_sscm, n_probes=20, max_corr=max_c, n_pcs=15, seed=42, n_threads=4)
    assert len(res.selected_indices) == 20

    # Verify exact Pearson correlation on dense X_norm of selected probes is strictly <= max_c
    pm = prepare_matrix(x_sscm)
    sel_dense = pm.X_norm[:, res.selected_indices].toarray()
    corr_np = np.corrcoef(sel_dense, rowvar=False)
    np.fill_diagonal(corr_np, 0.0)
    assert float(np.max(np.abs(corr_np))) <= max_c + 1e-6
    assert np.allclose(np.abs(res.extra["corr_matrix"]) - np.eye(20), np.abs(corr_np), atol=1e-6)


def test_spapros_supervised_de_tree_refinement_rescues_rare_cluster() -> None:
    """Plant a rare cluster (3% of cells) separated by 2 low-global-variance markers that global PCA misses;
    verify supervised Spapros swaps in DE markers and improves the rare cluster's OOB F1 while obeying constraints.
    """
    rng = np.random.default_rng(1010)
    n_obs, n_genes = 600, 120
    clusters = np.zeros(n_obs, dtype=np.int32)
    clusters[280:575] = 1
    clusters[575:] = 2  # Rare cluster (25 cells = 4.1%)

    counts = rng.poisson(0.4, size=(n_obs, n_genes)).astype(np.int32)
    # 30 high-variance continuous genes dominating global PCA across Clusters 0 & 1
    z_cont = rng.random((n_obs, 5))
    for j in range(30):
        counts[:, j] = rng.poisson(10.0 * z_cont[:, j % 5]).astype(np.int32)

    # Rare cluster 2 specific markers at genes 100, 101 (moderate count <= 15 so low global variance, q99 <= 20)
    counts[clusters == 2, 100] = rng.poisson(9.0, size=25) + 3
    counts[clusters != 2, 100] = 0
    counts[clusters == 2, 101] = rng.poisson(9.0, size=25) + 3
    counts[clusters != 2, 101] = 0

    x_sscm = sscm.SSCMMatrix(sp.csr_matrix(counts))
    res_unsup = spapros_probes(x_sscm, clusters=None, n_probes=12, max_q99_count=35.0, max_corr=0.65, seed=42)
    res_sup = spapros_probes(x_sscm, clusters=clusters, n_probes=12, max_q99_count=35.0, max_corr=0.65, seed=42)

    assert len({100, 101} & set(res_unsup.selected_indices.tolist())) == 0
    assert len({100, 101} & set(res_sup.selected_indices.tolist())) >= 1
    assert "de_refinement" in set(res_sup.scores["source"])
    assert res_sup.extra["cluster_f1_after"][2] > res_sup.extra["cluster_f1_before"][2] + 0.25
    assert np.all(res_sup.scores["q99_count"] <= 35.0)
    assert np.all(res_sup.scores["max_abs_corr_in_panel"] <= 0.65 + 1e-6)


# ---------------------------------------------------------------------------
# 5. ClusterDE & CHOIR Critical Statistical Validation Tests
# ---------------------------------------------------------------------------


def test_cluster_de_controls_fdr_on_homogeneous_nb_where_naive_wilcoxon_fails() -> None:
    """CRITICAL VALIDATION: On a pure 1-population homogeneous NB dataset:
    - Naive k-means + Wilcoxon double-dips and calls ~100+ false DE genes at p < 1e-10!
    - ClusterDE controls empirical FDR with ~0 false discoveries!
    """
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(42)
    n_cells, n_genes = 2600, 350
    lib = rng.lognormal(0.0, 0.55, size=n_cells)
    rates = rng.gamma(0.85, 0.60, size=n_genes)
    r_disp = rng.uniform(0.8, 2.5, size=n_genes)
    mu = lib[:, None] * rates[None, :]
    counts = rng.negative_binomial(r_disp[None, :], r_disp[None, :] / (r_disp[None, :] + mu)).astype(np.int32)
    x_null = sscm.SSCMMatrix(sp.csr_matrix(counts))
    pm = prepare_matrix(x_null)

    # Naive post-clustering k-means + Wilcoxon double-dipping baseline
    pca_res = sscm.linalg.pca(pm.X_norm, n_components=20, random_state=42)
    naive_labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(pca_res.X_pca).astype(np.int32)
    z_naive = np.abs(pm.X_norm.wilcoxon(naive_labels, 2)[0])
    p_naive = scipy.special.erfc(z_naive / np.sqrt(2.0))
    padj_naive = bh_adjust(p_naive)
    n_naive_extreme = int(np.sum(p_naive < 1e-10))
    n_naive_fdr05 = int(np.sum(padj_naive <= 0.05))
    assert n_naive_extreme >= 100, f"Expected severe double-dipping inflation (p < 1e-10), got {n_naive_extreme}"
    assert n_naive_fdr05 >= 250

    # ClusterDE on the EXACT SAME homogeneous SSCMMatrix
    res_cde = cluster_de(x_null, n_hvg=350, fdr=0.05, n_pcs=20, seed=42, n_threads=8)
    assert isinstance(res_cde, DEResult)
    sig_cde = res_cde.significant(0.05)
    assert len(sig_cde) == 0, f"Expected 0 false discoveries on pure 1-pop NB null, got {len(sig_cde)}"


def test_cluster_de_controls_fdr_on_correlated_unimodal_copula_null() -> None:
    """Verify ClusterDE copula covariance also prevents false positives on a 1-population dataset with
    strong continuous gene-gene correlation (shared unimodal Gaussian latent factor across 120 genes).
    """
    rng = np.random.default_rng(2027)
    n_cells, n_genes = 900, 400
    lib_scale = rng.lognormal(0.0, 0.35, size=n_cells)
    base_rates = rng.gamma(0.5, 0.35, size=n_genes)
    # Continuous unimodal factor z ~ N(0, 1) (NOT bimodal clusters!) correlating genes 0..120
    z_factor = rng.standard_normal(n_cells)
    loadings = np.zeros(n_genes)
    loadings[:120] = 0.55
    mu = lib_scale[:, None] * base_rates[None, :] * np.exp(np.outer(z_factor, loadings) - 0.5 * loadings**2)
    r_disp = np.full(n_genes, 2.0)
    counts = rng.negative_binomial(r_disp[None, :], r_disp[None, :] / (r_disp[None, :] + mu)).astype(np.int32)
    x_corr_null = sscm.SSCMMatrix(sp.csr_matrix(counts))

    res = cluster_de(x_corr_null, n_hvg=400, fdr=0.05, seed=42, n_threads=8)
    assert len(res.significant(0.05)) <= 2  # ~0 false discoveries across 400 correlated genes


def test_cluster_de_recovers_planted_de_genes_on_4_population_dataset() -> None:
    """CRITICAL VALIDATION: On a planted 4-population NB dataset (80 planted DE genes), verify ClusterDE
    recovers the planted DE genes with high power (>90% recall) and empirical FDP <= 5%!
    """
    x_4, _, planted_de = _make_multipop_nb_sscm(
        n_per_pop=280, n_pops=4, n_genes=600, n_markers_per_pop=20, fold_change=8.5, seed=123
    )
    res = cluster_de(x_4, n_hvg=500, fdr=0.05, seed=42, n_threads=8)
    sig_df = res.significant(0.05)
    called = set(sig_df["gene"].tolist())

    tp = len(called & planted_de)
    fp = len(called - planted_de)
    recall = tp / len(planted_de)
    fdp = fp / max(len(called), 1)

    assert recall >= 0.90, f"Expected recall >= 0.90 on planted 4-pop DE genes, got {recall:.3f} ({tp}/80)"
    assert fdp <= 0.05, f"Expected empirical FDP <= 0.05, got {fdp:.3f} ({fp}/{len(called)})"


def test_choir_prunes_homogeneous_nb_back_to_single_cluster() -> None:
    """CRITICAL VALIDATION: On a pure 1-population homogeneous NB dataset, verify CHOIR over-splits in
    Phase 1 and prunes the entire hierarchy back to `n_clusters == 1` in Phase 2!
    """
    x_null = _make_homogeneous_nb_sscm(n_cells=900, n_genes=600, seed=42)
    res = choir_clustering(
        x_null,
        alpha=0.05,
        n_perms=100,
        n_trees=50,
        n_hvg=400,
        min_cluster_size=30,
        seed=42,
        n_threads=8,
    )
    assert isinstance(res, ClusteringResult)
    assert res.extra["initial_split_nodes"] >= 5
    assert res.n_clusters == 1
    assert np.all(res.labels == 0)
    assert len(res.merge_records) >= 5
    assert bool(res.merge_records["merged"].all())


def test_choir_recovers_exact_3_populations_with_high_ari() -> None:
    """CRITICAL VALIDATION: On a planted 3-population dataset, verify CHOIR recovers n_clusters == 3 and ARI > 0.95."""
    x_3, true_labels, _ = _make_multipop_nb_sscm(
        n_per_pop=300, n_pops=3, n_genes=600, n_markers_per_pop=20, fold_change=8.5, seed=303
    )
    res = choir_clustering(x_3, alpha=0.05, n_perms=100, n_trees=50, n_hvg=400, seed=42, n_threads=8)
    ari = float(adjusted_rand_score(true_labels, res.labels))
    assert res.n_clusters == 3, f"Expected n_clusters == 3, got {res.n_clusters}"
    assert ari > 0.95, f"Expected ARI > 0.95, got {ari:.4f}"


def test_choir_recovers_exact_4_populations_with_high_ari_on_anndata() -> None:
    """CRITICAL VALIDATION: On a planted 4-population SSCM-backed AnnData, verify n_clusters == 4 and ARI > 0.95."""
    x_4, true_labels, _ = _make_multipop_nb_sscm(
        n_per_pop=280, n_pops=4, n_genes=600, n_markers_per_pop=20, fold_change=8.5, seed=123
    )
    adata = ad.AnnData(
        X=x_4,
        obs=pd.DataFrame(index=pd.Index([f"cell_{i}" for i in range(x_4.shape[0])])),
    )
    res = choir_clustering(adata, alpha=0.05, n_perms=100, n_trees=50, n_hvg=400, seed=42, n_threads=8)
    ari = float(adjusted_rand_score(true_labels, res.labels))
    assert res.n_clusters == 4, f"Expected n_clusters == 4, got {res.n_clusters}"
    assert ari > 0.95, f"Expected ARI > 0.95, got {ari:.4f}"


def test_post_clustering_edge_cases_and_validation() -> None:
    x_small = _make_homogeneous_nb_sscm(n_cells=40, n_genes=50, seed=5)
    # Below 2 * min_cluster_size -> immediately returns 1 cluster
    r_small = choir_clustering(x_small, min_cluster_size=30)
    assert r_small.n_clusters == 1 and len(r_small.labels) == 40

    with pytest.raises(ValueError, match="fdr"):
        cluster_de(x_small, fdr=1.5)
    with pytest.raises(ValueError, match="resolution_k"):
        cluster_de(x_small, resolution_k=1)
    with pytest.raises(ValueError, match="alpha"):
        choir_clustering(x_small, alpha=0.0)
