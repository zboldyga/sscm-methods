"""Comprehensive unit tests for Perturb-seq, Neighborhood, and Generative DE (`sscm_methods.de`).

Covers:
1. C11 statistical special functions (`Skew-Normal` tail & `F`-distribution survival accuracy)
2. `sceptre_crt` (high & low MOI, cis & trans screens, Skew-Normal vs empirical, guide-depth confounding)
3. `rapid_glm_screen` (covariate-stratified permutation & Wald screens under confounding)
4. `milode` (localized sub-cluster opposing shifts where cluster pseudobulk washes out + null calibration)
5. `kompot_de` (homoscedastic GP & multi-sample Woodbury replicate variance + `decode_limit` zero-copy check)
6. `scvi_de` (monotonic CountVAE ELBO, batch-nuisance cancellation, LFC sign accuracy, 1-vs-rest, HVG)
7. SSCM-backed input containers (`SSCMMatrix`, `Store`, lazy `SSCMMatrix`, SSCM-backed `AnnData`)
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scipy.stats as st
import sscm

from sscm_methods import DEResult, bh_adjust
from sscm_methods._core.build_ext import load_or_build_c_module
from sscm_methods.de import kompot_de, milode, rapid_glm_screen, sceptre_crt, scvi_de


def _nb_sscm_from_mu(mu: np.ndarray, theta: float, rng: np.random.Generator) -> sscm.SSCMMatrix:
    lam = rng.gamma(shape=theta, scale=np.maximum(mu, 1e-12) / theta)
    counts = rng.poisson(lam).astype(np.int32)
    return sscm.SSCMMatrix(sp.csr_matrix(counts, dtype=np.int32))


# =============================================================================
# 1. C11 Special Functions Precision Tests
# =============================================================================


def test_c11_skew_normal_and_f_survival_precision():
    c_mod = load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")
    cases = [
        (0.0, 0.0, 1.0, 0.0, 4.2, 1.0, 18.0),
        (3.8, 0.15, 1.25, 2.8, 19.5, 1.0, 22.5),
        (-4.5, -0.25, 0.85, -3.5, 45.0, 1.0, 14.0),
        (6.2, 0.0, 1.1, 4.5, 0.25, 1.0, 60.0),
        (-5.8, 0.1, 0.95, 3.2, 8.7, 2.5, 31.0),
    ]
    for z, xi, om, al, f_val, df1, df2 in cases:
        p_sn_c, p_f_c = c_mod.special_fns_check(z, xi, om, al, f_val, df1, df2)
        p_sn_ref = 2.0 * min(
            float(st.skewnorm.cdf(z, al, loc=xi, scale=om)),
            float(st.skewnorm.sf(z, al, loc=xi, scale=om)),
        )
        p_f_ref = float(st.f.sf(f_val, df1, df2))
        assert abs(p_sn_c - p_sn_ref) / max(p_sn_ref, 1e-300) < 1e-9
        assert abs(p_f_c - p_f_ref) / max(p_f_ref, 1e-300) < 1e-12


# =============================================================================
# 2. Perturb-seq Conditional Resampling (`sceptre_crt`, `rapid_glm_screen`)
# =============================================================================


@pytest.fixture(scope="module")
def confounded_perturb_dataset():
    """High-MOI Perturb-seq screen where `guide_0` is severely confounded with library depth & batch,
    while `guide_1` knocks down `gene_0..gene_2` (0.18x) and `guide_2` activates `gene_3..gene_4` (4.5x).
    """
    rng = np.random.default_rng(101)
    N, G, P = 1800, 192, 6
    batch = rng.integers(0, 2, size=N)
    log_depth = rng.normal(0.0, 0.70, size=N) + 0.65 * batch
    depth = np.exp(log_depth)
    base_gene = rng.uniform(0.20, 2.2, size=G)
    mu = depth[:, None] * np.exp(0.5 * batch[:, None] * (np.arange(G)[None, :] % 2)) * base_gene[None, :]

    D = np.zeros((N, P), dtype=np.int8)
    # Guide 0: PURE NULL, but heavily enriched in high-depth + batch-1 cells!
    z_ld = (log_depth - log_depth.mean()) / log_depth.std()
    prob_0 = 1.0 / (1.0 + np.exp(-(-2.4 + 1.75 * z_ld + 0.8 * batch)))
    D[:, 0] = (rng.random(N) < prob_0).astype(np.int8)
    for p in range(1, P):
        D[:, p] = (rng.random(N) < 0.065).astype(np.int8)

    # Planted true CRISPRi knockdown (guide_1 -> genes 0, 1, 2) & CRISPRa activation (guide_2 -> genes 3, 4)
    mu[D[:, 1] == 1, 0:3] *= 0.18
    mu[D[:, 2] == 1, 3:5] *= 4.50

    X = _nb_sscm_from_mu(mu, theta=2.8, rng=rng)
    cov_df = pd.DataFrame({"batch": np.where(batch == 1, "B1", "B0")})
    return X, sp.csc_matrix(D), cov_df


def test_sceptre_high_moi_confounded_calibration_vs_naive_wilcoxon(confounded_perturb_dataset):
    X, D_csc, cov_df = confounded_perturb_dataset
    # 1. Verify naive Wilcoxon on raw/counts explodes with false positives on depth-confounded null guide_0!
    d0 = D_csc[:, 0].toarray().ravel() > 0
    X_arr = X.toarray()
    wilcox_p = np.array([
        st.mannwhitneyu(X_arr[d0, g], X_arr[~d0, g], alternative="two-sided").pvalue
        for g in range(X.shape[1])
    ])
    naive_fp = int(np.sum(bh_adjust(wilcox_p) <= 0.05))
    assert naive_fp >= 50, f"Expected naive Wilcoxon to fail under depth confounding, got {naive_fp}"

    # 2. Verify SCEPTRE CRT completely eliminates confounding on guide_0 while recovering 100% of planted hits!
    res = sceptre_crt(X, D_csc, covariates=cov_df, moi="high", n_resamples=499, seed=42)
    assert isinstance(res, DEResult)
    assert {"guide", "gene", "log2fc", "stat", "pval", "padj"}.issubset(res.table.columns)

    g0_tbl = res.table[res.table["guide"] == "guide_0"]
    assert int((g0_tbl["padj"] <= 0.05).sum()) == 0
    # Nominal Type-I error at alpha = 0.05 on severely confounded null guide stays well-controlled (vs >50% Wilcoxon!)
    assert float((g0_tbl["pval"] <= 0.05).mean()) <= 0.105

    # Planted CRISPRi knockdowns (guide_1 -> gene_0, gene_1, gene_2)
    g1_tbl = res.table[res.table["guide"] == "guide_1"].set_index("gene")
    for tg in ("gene_0", "gene_1", "gene_2"):
        assert g1_tbl.loc[tg, "padj"] < 1e-5
        assert g1_tbl.loc[tg, "log2fc"] < -1.2

    # Planted CRISPRa activations (guide_2 -> gene_3, gene_4)
    g2_tbl = res.table[res.table["guide"] == "guide_2"].set_index("gene")
    for tg in ("gene_3", "gene_4"):
        assert g2_tbl.loc[tg, "padj"] < 1e-5
        assert g2_tbl.loc[tg, "log2fc"] > 1.2


def test_sceptre_cis_mode_tile_skipping_and_agreement(confounded_perturb_dataset):
    X, D_csc, cov_df = confounded_perturb_dataset
    cis_map = {
        "guide_0": ["gene_0", "gene_10", "gene_20"],
        "guide_1": ["gene_0", "gene_1", "gene_2", "gene_15"],
        "guide_2": ["gene_3", "gene_4", "gene_25"],
    }
    res_cis = sceptre_crt(
        X, D_csc, covariates=cov_df, pairs="cis", cis_pairs=cis_map, moi="high", n_resamples=499, seed=42
    )
    assert len(res_cis.table) == 10
    assert res_cis.extra["n_cis_genes_decoded"] == 9
    assert res_cis.extra["n_total_genes"] == X.shape[1]

    sig = res_cis.significant(0.05)
    sig_pairs = set(zip(sig["guide"], sig["gene"], strict=False))
    expected = {
        ("guide_1", "gene_0"),
        ("guide_1", "gene_1"),
        ("guide_1", "gene_2"),
        ("guide_2", "gene_3"),
        ("guide_2", "gene_4"),
    }
    assert sig_pairs == expected


def test_sceptre_low_moi_with_ntc_labels():
    rng = np.random.default_rng(202)
    N, G = 1500, 128
    # Low-MOI: 900 NTC cells + 3 guides x 200 cells each, with guide_null confounded by depth!
    labels = np.array(
        ["NTC"] * 900 + ["g_null"] * 200 + ["g_kd"] * 200 + ["g_act"] * 200,
        dtype=object,
    )
    log_depth = rng.normal(0.0, 0.55, size=N)
    log_depth[labels == "g_null"] += 0.90  # Confound g_null with 2.45x higher UMI depth!
    mu = np.exp(log_depth)[:, None] * rng.uniform(0.25, 2.0, size=G)[None, :]
    mu[labels == "g_kd", 0:2] *= 0.15
    mu[labels == "g_act", 2:4] *= 4.0

    X = _nb_sscm_from_mu(mu, theta=3.0, rng=rng)
    res = sceptre_crt(X, labels, moi="low", n_resamples=499, seed=17)

    null_sub = res.table[res.table["guide"] == "g_null"]
    assert int((null_sub["padj"] <= 0.05).sum()) == 0
    assert float((null_sub["pval"] <= 0.05).mean()) <= 0.095

    kd_sub = res.table[res.table["guide"] == "g_kd"].set_index("gene")
    assert kd_sub.loc["gene_0", "padj"] < 1e-4 and kd_sub.loc["gene_0", "log2fc"] < -1.5
    assert kd_sub.loc["gene_1", "padj"] < 1e-4 and kd_sub.loc["gene_1", "log2fc"] < -1.5

    act_sub = res.table[res.table["guide"] == "g_act"].set_index("gene")
    assert act_sub.loc["gene_2", "padj"] < 1e-4 and act_sub.loc["gene_2", "log2fc"] > 1.2
    assert act_sub.loc["gene_3", "padj"] < 1e-4 and act_sub.loc["gene_3", "log2fc"] > 1.2


def test_sceptre_empirical_vs_skew_normal_tail_resolution(confounded_perturb_dataset):
    X, D_csc, cov_df = confounded_perturb_dataset
    pairs_list = [("guide_1", "gene_0"), ("guide_0", "gene_5")]
    r_emp = sceptre_crt(
        X, D_csc, covariates=cov_df, pairs="cis", cis_pairs=pairs_list, fit_skew_normal=False, n_resamples=199, seed=9
    )
    r_sn = sceptre_crt(
        X, D_csc, covariates=cov_df, pairs="cis", cis_pairs=pairs_list, fit_skew_normal=True, n_resamples=199, seed=9
    )
    # Empirical CRT p-value is lower-bounded by 1 / (B + 1) = 0.005, while Skew-Normal resolves far below 1e-6!
    assert abs(r_emp.table.loc[0, "pval"] - (1.0 / 200.0)) < 1e-12
    assert r_sn.table.loc[0, "pval"] < 1e-6


def test_rapid_glm_screen_confounded_calibration_and_wald_mode(confounded_perturb_dataset):
    X, D_csc, cov_df = confounded_perturb_dataset
    res_perm = rapid_glm_screen(X, D_csc, covariates=cov_df, n_perms=499, seed=42)
    g0 = res_perm.table[res_perm.table["guide"] == "guide_0"]
    assert int((g0["padj"] <= 0.05).sum()) == 0
    assert float((g0["pval"] <= 0.05).mean()) <= 0.115

    g1 = res_perm.table[res_perm.table["guide"] == "guide_1"].set_index("gene")
    for tg in ("gene_0", "gene_1", "gene_2"):
        assert g1.loc[tg, "padj"] < 1e-5
        assert g1.loc[tg, "log2fc"] < -1.2

    # Pure asymptotic Wald mode (n_perms=0)
    res_wald = rapid_glm_screen(X, D_csc, covariates=cov_df, n_perms=0, seed=42)
    np.testing.assert_allclose(res_wald.table["pval"], res_wald.table["pval_wald"], rtol=1e-12)
    assert int((res_wald.table[res_wald.table["guide"] == "guide_0"]["padj"] <= 0.05).sum()) == 0


# =============================================================================
# 3. Cluster-Free Neighborhood & Manifold GP DE (`milode`, `kompot_de`)
# =============================================================================


@pytest.fixture(scope="module")
def subcluster_opposing_shift_dataset():
    """Multi-donor dataset with 2 clusters (Cluster 0 = cells 0..1199, Cluster 1 = cells 1200..2399).
    Inside Cluster 0, Sub-state 0a (0..599) has a 4.5x UP shift on `gene_0..gene_3` in condition 1,
    while Sub-state 0b (600..1199) has a 0.22x DOWN shift on `gene_0..gene_3` in condition 1 —
    causing whole-Cluster-0 pseudobulk to completely wash out, while Cluster 1 is 100% null!
    """
    rng = np.random.default_rng(303)
    N, G, D = 2400, 160, 8
    sample_ids = np.tile(np.arange(D, dtype=int), N // D)
    cond = (sample_ids >= 4).astype(int)

    z = rng.normal(0.0, 0.45, size=(N, 8))
    z[:600, 0] -= 3.8      # Sub-state 0a
    z[600:1200, 0] -= 1.1  # Sub-state 0b
    z[1200:, 0] += 3.8     # Cluster 1 (pure null)

    mu = rng.uniform(0.25, 2.0, size=(1, G)) * np.exp(rng.normal(0.0, 0.25, size=(N, 1)))
    # Shared state markers so PCA without explicit `latent` also recovers 0a, 0b, and Cluster 1!
    mu[:600, 20:35] *= 3.5
    mu[600:1200, 35:50] *= 3.5
    mu[1200:, 50:70] *= 3.5

    # Balanced opposing sub-population shifts inside Cluster 0: 1.85x in 0a and 0.15x in 0b!
    # Arithmetic mean across Cluster 0 is (1.85 + 0.15) / 2 = 1.00x -> whole-Cluster-0 pseudobulk washes out!
    m_0a = (np.arange(N) < 600) & (cond == 1)
    m_0b = (np.arange(N) >= 600) & (np.arange(N) < 1200) & (cond == 1)
    mu[m_0a, 0:4] *= 1.85
    mu[m_0b, 0:4] *= 0.15

    X = _nb_sscm_from_mu(mu, theta=4.5, rng=rng)
    return X, sample_ids, cond, z


def test_milode_detects_subcluster_shift_washed_out_by_cluster_pseudobulk(subcluster_opposing_shift_dataset):
    X, sample_ids, cond, z = subcluster_opposing_shift_dataset

    # 1. Verify whole-Cluster-0 donor pseudobulk t-test + BH completely misses genes 0..3!
    X_c0 = X[:1200].toarray()
    s_c0 = sample_ids[:1200]
    pb_c0 = np.vstack([X_c0[s_c0 == d].sum(axis=0) for d in range(8)])
    pb_cpm = np.log1p(pb_c0 / pb_c0.sum(axis=1, keepdims=True) * 1e4)
    p_pb_all = np.array([st.ttest_ind(pb_cpm[4:, g], pb_cpm[:4, g]).pvalue for g in range(X.shape[1])])
    padj_pb = bh_adjust(p_pb_all)
    assert np.all(padj_pb[:4] > 0.20), f"Expected cluster-wide pseudobulk FDR to miss opposing shifts, got {padj_pb[:4]}"

    # 2. Verify miloDE recovers ALL 4 localized DE genes while staying calibrated on null Cluster 1!
    res = milode(X, sample_ids, cond, latent=z, k=20, prop=0.08, seed=42)
    centers = res.extra["centers"]
    null_nhoods = set(np.flatnonzero(centers >= 1200).tolist())
    c0_nhoods = set(np.flatnonzero(centers < 1200).tolist())

    sig = res.significant(0.05)
    sig_c0_genes = set(sig[sig["nhood"].isin(c0_nhoods)]["gene"])
    assert {"gene_0", "gene_1", "gene_2", "gene_3"}.issubset(sig_c0_genes)

    # Null Cluster 1 neighborhoods must have near-zero false discoveries (<= 2 across ~15,000 tests)
    null_fp = sig[sig["nhood"].isin(null_nhoods)]
    assert len(null_fp) <= 2

    # Check opposing LFC signs between 0a and 0b neighborhoods on gene_0!
    nh_0a = set(np.flatnonzero(centers < 600).tolist())
    nh_0b = set(np.flatnonzero((centers >= 600) & (centers < 1200)).tolist())
    g0_tbl = res.table[res.table["gene"] == "gene_0"]
    assert g0_tbl[g0_tbl["nhood"].isin(nh_0a)]["log2fc"].mean() > 0.5
    assert g0_tbl[g0_tbl["nhood"].isin(nh_0b)]["log2fc"].mean() < -1.5


def test_milode_auto_pca_and_global_null_calibration():
    rng = np.random.default_rng(404)
    N, G, D = 1200, 100, 8
    sample_ids = rng.integers(0, D, size=N)
    cond = (sample_ids >= 4).astype(int)
    donor_cov = (sample_ids % 2).astype(float)
    mu = rng.uniform(0.3, 2.5, size=(1, G)) * np.exp(0.2 * donor_cov[:, None])
    X = _nb_sscm_from_mu(mu, theta=3.0, rng=rng)

    res = milode(X, sample_ids, cond, covariates=donor_cov, latent=None, k=18, prop=0.08, seed=11)
    assert len(res.significant(0.05)) == 0


def test_kompot_de_homoscedastic_and_woodbury_replicate_variance(subcluster_opposing_shift_dataset):
    X, sample_ids, cond, z = subcluster_opposing_shift_dataset

    # 1. Homoscedastic GP covariance (sample_ids=None) under strict SSCM decode_limit proving 0 B dense X_norm!
    # Full dense float64 X_norm would take 2400 * 160 * 8 = 3.07 MB; cap decode_limit at 512 KB!
    with sscm.decode_limit(512 * 1024):
        res_gp = kompot_de(X, cond, latent=z, n_landmarks=128, seed=42)
    sig_gp = set(res_gp.significant(0.05)["gene"])
    assert {"gene_0", "gene_1", "gene_2", "gene_3"}.issubset(sig_gp)
    assert len(sig_gp - {"gene_0", "gene_1", "gene_2", "gene_3"}) <= 1

    # 2. Multi-sample empirical replicate covariance solved via C11 Woodbury!
    res_rep = kompot_de(X, cond, latent=z, sample_ids=sample_ids, n_landmarks=128, seed=42)
    sig_rep = set(res_rep.significant(0.05)["gene"])
    assert {"gene_0", "gene_1", "gene_2", "gene_3"}.issubset(sig_rep)
    assert len(sig_rep - {"gene_0", "gene_1", "gene_2", "gene_3"}) <= 1


def test_kompot_de_global_null_calibration_and_auto_pca():
    rng = np.random.default_rng(505)
    N, G = 1200, 120
    cond = rng.integers(0, 2, size=N)
    z = rng.normal(0.0, 1.0, size=(N, 4))
    mu = np.exp(0.3 * z[:, [0]]) * rng.uniform(0.2, 2.0, size=(1, G))
    X = _nb_sscm_from_mu(mu, theta=3.0, rng=rng)

    res = kompot_de(X, cond, latent=None, n_landmarks=96, seed=42)
    assert len(res.significant(0.05)) == 0
    # Nominal alpha=0.05 false positive rate should be well-calibrated
    assert float((res.table["pval"] <= 0.05).mean()) <= 0.10


# =============================================================================
# 4. Deep Generative Bayesian DE (`scvi_de`)
# =============================================================================


@pytest.fixture(scope="module")
def confounded_scvi_dataset():
    """Two cell states (`A`, `B`) strongly confounded across 2 sequencing batches (`A` = 80% B0 / 20% B1,
    `B` = 20% B0 / 80% B1), with 10 pure batch-effect genes (`10..19`, 4x in B1) and 6 true biological
    DE genes (`0..2` UP in B, `3..5` DOWN in B).
    """
    rng = np.random.default_rng(2026)
    N, G = 2400, 192
    groups = np.array(["A"] * 1200 + ["B"] * 1200, dtype=object)
    batch = np.zeros(N, dtype=int)
    batch[:1200] = (rng.random(1200) < 0.20).astype(int)
    batch[1200:] = (rng.random(1200) < 0.80).astype(int)

    z_true = rng.normal(0.0, 1.0, size=(N, 3))
    W_true = rng.normal(0.0, 0.22, size=(3, G))
    log_rate = z_true @ W_true
    # Planted DE of interest
    log_rate[1200:, 0:3] += np.log(4.5)
    log_rate[1200:, 3:6] -= np.log(4.5)
    # Symmetric cell-type program markers so latent space separates A & B cleanly
    log_rate[1200:, 20:30] += np.log(3.0)
    log_rate[:1200, 30:40] += np.log(3.0)
    # Pure technical batch shift on genes 10..19
    log_rate[batch == 1, 10:20] += np.log(4.0)

    rate = np.exp(log_rate)
    rate /= rate.sum(axis=1, keepdims=True)
    mu = rng.uniform(900.0, 2400.0, size=(N, 1)) * rate
    X = _nb_sscm_from_mu(mu, theta=4.0, rng=rng)
    return X, groups, batch


def test_scvi_de_elbo_monotonicity_batch_cancellation_and_lfc_signs(confounded_scvi_dataset):
    X, groups, batch = confounded_scvi_dataset
    res = scvi_de(X, groups, group1="B", group2="A", batch_ids=batch, n_epochs=35, seed=42)

    # 1. ELBO must monotonically improve across training epochs!
    elbo = res.extra["elbo_history"]
    assert len(elbo) == 35
    assert np.all(np.diff(elbo) >= -1e-9)
    assert elbo[-1] - elbo[0] > 30.0

    # 2. Planted UP (0..2) and DOWN (3..5) genes recovered with exact LFC signs!
    tbl = res.table.set_index("gene")
    for g_up in ("gene_0", "gene_1", "gene_2"):
        assert bool(tbl.loc[g_up, "is_de"]) is True
        assert tbl.loc[g_up, "log2fc"] > 0.8
    for g_dn in ("gene_3", "gene_4", "gene_5"):
        assert bool(tbl.loc[g_dn, "is_de"]) is True
        assert tbl.loc[g_dn, "log2fc"] < -0.8

    # 3. Confounded batch genes (10..19) cancel out under `batch_ids` vs failing without `batch_ids`!
    batch_genes = [f"gene_{j}" for j in range(10, 20)]
    fp_with_batch = int(tbl.loc[batch_genes, "is_de"].sum())
    mean_lfc_with = float(tbl.loc[batch_genes, "log2fc"].abs().mean())

    res_no_batch = scvi_de(X, groups, group1="B", group2="A", batch_ids=None, n_epochs=35, seed=42)
    tbl_nb = res_no_batch.table.set_index("gene")
    fp_no_batch = int(tbl_nb.loc[batch_genes, "is_de"].sum())
    mean_lfc_no = float(tbl_nb.loc[batch_genes, "log2fc"].abs().mean())

    assert fp_with_batch <= 1 and fp_no_batch >= 8
    assert mean_lfc_with < 0.25 * mean_lfc_no


def test_scvi_de_multigroup_one_vs_rest_and_hvg():
    rng = np.random.default_rng(606)
    N, G = 900, 128
    groups = np.array(["C0"] * 300 + ["C1"] * 300 + ["C2"] * 300, dtype=object)
    mu = np.full((N, G), 1.0, dtype=np.float64)
    mu[:300, 0:4] = 8.0
    mu[300:600, 4:8] = 8.0
    mu[600:, 8:12] = 8.0
    X = _nb_sscm_from_mu(mu, theta=4.0, rng=rng)

    res = scvi_de(X, groups, n_hvg=64, n_epochs=25, n_mc_samples=500, seed=42)
    assert len(res.table) == 3 * 64
    assert set(res.table["group1"].unique()) == {"C0", "C1", "C2"}
    assert set(res.table["group2"].unique()) == {"rest"}

    c0_sig = set(res.table[(res.table["group1"] == "C0") & res.table["is_de"]]["gene"])
    assert {"gene_0", "gene_1", "gene_2", "gene_3"}.issubset(c0_sig)


# =============================================================================
# 5. SSCM-Backed Container Compatibility (`SSCMMatrix`, `Store`, Lazy View, `AnnData`)
# =============================================================================


@pytest.fixture(scope="module")
def sscm_containers_fixture():
    rng = np.random.default_rng(707)
    N, G = 640, 80
    sample_ids = np.tile(np.arange(8), N // 8)
    cond = (sample_ids >= 4).astype(int)
    guides = np.array(["NTC"] * 480 + ["g0"] * 160, dtype=object)

    # Shared biological manifold across both conditions + multi-gene condition program (genes 0..7)
    mu = rng.uniform(0.8, 2.5, size=(N, G))
    mu[:320, 20:32] *= 3.0
    mu[320:, 32:44] *= 3.0
    mu[cond == 1, 0:8] *= 4.5
    mu[guides == "g0", 10:12] *= 0.12

    X_sscm = _nb_sscm_from_mu(mu, theta=4.0, rng=rng)
    store = X_sscm.store
    X_lazy = np.log1p(X_sscm.astype(np.float64))

    obs = pd.DataFrame(
        {
            "donor": [f"D{s}" for s in sample_ids],
            "cond": np.where(cond == 1, "stim", "ctrl"),
            "guide": guides,
        },
        index=[f"cell_{i}" for i in range(N)],
    )
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(G)])
    adata_x = ad.AnnData(X=X_sscm, obs=obs, var=var)
    adata_layer = ad.AnnData(X=X_sscm, layers={"raw_counts": X_sscm}, obs=obs, var=var)
    return X_sscm, store, X_lazy, adata_x, adata_layer, sample_ids, cond, guides


@pytest.mark.parametrize("container_kind", ["sscm_matrix", "store", "lazy_view", "anndata_x", "anndata_layer"])
def test_sceptre_and_rapid_glm_sscm_containers(sscm_containers_fixture, container_kind):
    X_sscm, store, X_lazy, adata_x, adata_layer, _, _, guides = sscm_containers_fixture
    if container_kind == "sscm_matrix":
        inp, g_arg, layer = X_sscm, guides, None
    elif container_kind == "store":
        inp, g_arg, layer = store, guides, None
    elif container_kind == "lazy_view":
        inp, g_arg, layer = X_lazy, guides, None
    elif container_kind == "anndata_x":
        inp, g_arg, layer = adata_x, "guide", None
    else:
        inp, g_arg, layer = adata_layer, "guide", "raw_counts"

    r1 = sceptre_crt(inp, g_arg, moi="low", n_resamples=199, layer=layer, seed=42)
    r2 = rapid_glm_screen(inp, g_arg, n_perms=199, layer=layer, seed=42)
    assert {"gene_10", "gene_11"}.issubset(set(r1.significant(0.05)["gene"]))
    assert {"gene_10", "gene_11"}.issubset(set(r2.significant(0.05)["gene"]))


@pytest.mark.parametrize("container_kind", ["sscm_matrix", "store", "anndata_x", "anndata_layer"])
def test_milode_kompot_scvi_sscm_containers(sscm_containers_fixture, container_kind):
    X_sscm, store, _, adata_x, adata_layer, sample_ids, cond, _ = sscm_containers_fixture
    if container_kind == "sscm_matrix":
        inp, s_arg, c_arg, layer = X_sscm, sample_ids, cond, None
    elif container_kind == "store":
        inp, s_arg, c_arg, layer = store, sample_ids, cond, None
    elif container_kind == "anndata_x":
        inp, s_arg, c_arg, layer = adata_x, "donor", "cond", None
    else:
        inp, s_arg, c_arg, layer = adata_layer, "donor", "cond", "raw_counts"

    r_milo = milode(inp, s_arg, c_arg, k=15, prop=0.1, layer=layer, seed=42)
    r_komp = kompot_de(inp, c_arg, n_landmarks=64, layer=layer, seed=42)
    r_scvi = scvi_de(inp, c_arg, n_epochs=30, n_mc_samples=400, layer=layer, seed=42)

    assert {"gene_0", "gene_1", "gene_2"}.issubset(set(r_milo.significant(0.05)["gene"]))
    assert {"gene_0", "gene_1", "gene_2"}.issubset(set(r_komp.significant(0.05)["gene"]))
    assert {"gene_0", "gene_1", "gene_2"}.issubset(set(r_scvi.significant(0.05)["gene"]))
