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
    # Default exact mode (approx=False): two-sided empirical floor on B1=199 (B3=0 in CRT) is 2 / (B1 + 1) = 0.01
    r_emp = sceptre_crt(
        X, D_csc, covariates=cov_df, pairs="cis", cis_pairs=pairs_list, fit_skew_normal=False, n_resamples=199, seed=9
    )
    r_sn = sceptre_crt(
        X, D_csc, covariates=cov_df, pairs="cis", cis_pairs=pairs_list, fit_skew_normal=True, n_resamples=199, seed=9
    )
    assert abs(r_emp.table.loc[0, "pval"] - (2.0 / 200.0)) < 1e-12
    assert r_sn.table.loc[0, "pval"] < 1e-6

    # Fast approximate mode (approx=True): two-sided |z| empirical floor is 1 / (B + 1) = 0.005
    r_emp_ap = sceptre_crt(
        X,
        D_csc,
        covariates=cov_df,
        pairs="cis",
        cis_pairs=pairs_list,
        fit_skew_normal=False,
        approx=True,
        n_resamples=199,
        seed=9,
    )
    r_sn_ap = sceptre_crt(
        X,
        D_csc,
        covariates=cov_df,
        pairs="cis",
        cis_pairs=pairs_list,
        fit_skew_normal=True,
        approx=True,
        n_resamples=199,
        seed=9,
    )
    assert abs(r_emp_ap.table.loc[0, "pval"] - (1.0 / 200.0)) < 1e-12
    assert r_sn_ap.table.loc[0, "pval"] < 1e-6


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


@pytest.mark.parametrize("container_kind", ["sscm_matrix", "store", "lazy_view", "anndata_x", "anndata_layer"])
def test_milode_kompot_scvi_sscm_containers(sscm_containers_fixture, container_kind):
    X_sscm, store, X_lazy, adata_x, adata_layer, sample_ids, cond, _ = sscm_containers_fixture
    if container_kind == "sscm_matrix":
        inp, s_arg, c_arg, layer = X_sscm, sample_ids, cond, None
    elif container_kind == "store":
        inp, s_arg, c_arg, layer = store, sample_ids, cond, None
    elif container_kind == "lazy_view":
        inp, s_arg, c_arg, layer = X_lazy, sample_ids, cond, None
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


# =============================================================================
# 6. Adversarial Mathematical, Statistical, Gradient & View-Indexing Audits
# =============================================================================


def test_scvi_countvae_c11_finite_difference_gradients_and_high_counts():
    """Gold-standard central finite-difference check of C11 `CountVAE` backprop across all parameter
    blocks (`W1..W4`, `b1..b4`, `ln1_g`, `ln1_b`, `ln2_g`, `ln2_b`, `log_theta`) with `K_batch > 0`
    and high counts `>= 64` (`100..2000+` exercising double-precision `lgamma`/`digamma` fallback).
    """
    from sscm_methods.de.generative import _init_scvi_params

    c_mod = load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")
    rng = np.random.default_rng(777)
    B_mb, G_v, H_v, d_v, K_b = 12, 7, 10, 4, 3

    mu_v = rng.uniform(1.0, 15.0, size=(B_mb, G_v))
    mu_v[:, 0] = rng.uniform(90.0, 240.0, size=B_mb)
    mu_v[:, 1] = rng.uniform(600.0, 1850.0, size=B_mb)
    X_v = _nb_sscm_from_mu(mu_v, theta=6.0, rng=rng)
    assert int(X_v.toarray().max()) >= 500

    ip_raw, idx_raw, dat_raw = X_v._tocsr_raw(indptr_int64=True)
    indptr = np.ascontiguousarray(ip_raw, dtype=np.int64)
    indices = np.ascontiguousarray(idx_raw, dtype=np.int32)
    vals = np.ascontiguousarray(dat_raw, dtype=np.int32)
    lib_f32 = np.ascontiguousarray(X_v.sum(axis=1), dtype=np.float32).reshape(-1)
    batch_i32 = np.ascontiguousarray(np.arange(B_mb, dtype=np.int32) % K_b, dtype=np.int32)
    mb_rows = np.ascontiguousarray(np.arange(B_mb, dtype=np.int32), dtype=np.int32)
    eps_f32 = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(B_mb, d_v)), dtype=np.float32)

    params = _init_scvi_params(G_v, H_v, d_v, K_b, np.asarray(X_v.sum(axis=0)).ravel(), rng)
    params = np.ascontiguousarray(params + rng.normal(0.0, 0.25, size=len(params)).astype(np.float32), dtype=np.float32)
    D_enc, D_dec1, D_dec2 = G_v + K_b, d_v + K_b, H_v + K_b
    # Keep LayerNorm bias away from 0 so ReLU kink is not straddled by +-h
    params[D_enc * H_v + 2 * H_v : D_enc * H_v + 3 * H_v] = 0.65
    ln2_b_off = D_enc * H_v + 3 * H_v + H_v * 2 * d_v + 2 * d_v + D_dec1 * H_v + 2 * H_v
    params[ln2_b_off : ln2_b_off + H_v] = 0.65

    grad_analytic = np.zeros_like(params)
    grad_tmp = np.zeros_like(params)
    loss0 = c_mod.scvi_loss_and_grad(
        B_mb, G_v, H_v, d_v, K_b,
        mb_rows.ctypes.data, indptr.ctypes.data, indices.ctypes.data, vals.ctypes.data,
        lib_f32.ctypes.data, batch_i32.ctypes.data, params.ctypes.data, eps_f32.ctypes.data,
        grad_analytic.ctypes.data,
    )
    assert np.isfinite(loss0)

    h = np.float32(2e-3)
    grad_fd = np.zeros(len(params), dtype=np.float64)
    for j in range(len(params)):
        orig = params[j]
        p_hi = np.float32(orig + h)
        p_lo = np.float32(orig - h)
        params[j] = p_hi
        l_hi = c_mod.scvi_loss_and_grad(
            B_mb, G_v, H_v, d_v, K_b,
            mb_rows.ctypes.data, indptr.ctypes.data, indices.ctypes.data, vals.ctypes.data,
            lib_f32.ctypes.data, batch_i32.ctypes.data, params.ctypes.data, eps_f32.ctypes.data,
            grad_tmp.ctypes.data,
        )
        params[j] = p_lo
        l_lo = c_mod.scvi_loss_and_grad(
            B_mb, G_v, H_v, d_v, K_b,
            mb_rows.ctypes.data, indptr.ctypes.data, indices.ctypes.data, vals.ctypes.data,
            lib_f32.ctypes.data, batch_i32.ctypes.data, params.ctypes.data, eps_f32.ctypes.data,
            grad_tmp.ctypes.data,
        )
        params[j] = orig
        grad_fd[j] = (l_hi - l_lo) / (float(p_hi) - float(p_lo))

    overall_rel = np.linalg.norm(grad_analytic.astype(np.float64) - grad_fd) / np.linalg.norm(grad_fd)
    assert overall_rel < 1e-4, f"Expected overall CountVAE gradient rel_err < 1e-4, got {overall_rel:.3e}"

    blocks = [
        ("W1", D_enc * H_v, 5e-4),
        ("b1", H_v, 5e-4),
        ("ln1_g", H_v, 5e-4),
        ("ln1_b", H_v, 5e-4),
        ("W2", H_v * 2 * d_v, 3e-4),
        ("b2", 2 * d_v, 3e-4),
        ("W3", D_dec1 * H_v, 3e-4),
        ("b3", H_v, 5e-4),
        ("ln2_g", H_v, 2e-4),
        ("ln2_b", H_v, 2e-4),
        ("W4", D_dec2 * G_v, 1e-4),
        ("b4", G_v, 1e-4),
        ("log_theta", G_v, 1e-5),
    ]
    cur = 0
    for bname, sz, tol in blocks:
        ga = grad_analytic[cur : cur + sz].astype(np.float64)
        gn = grad_fd[cur : cur + sz]
        assert np.linalg.norm(ga) > 1e-3, f"Gradient block {bname} unexpectedly zero!"
        rel = np.linalg.norm(ga - gn) / max(np.linalg.norm(gn), 1e-8)
        assert rel < tol, f"Gradient block {bname} rel_err={rel:.3e} exceeded {tol:.1e}"
        cur += sz
    assert cur == len(params)


def test_sceptre_low_moi_uncontaminated_by_10_knockdown_guides_and_high_counts():
    """Verify `moi='low'` tests `(guide_p U NTC)` strictly against `NTC` without pooling 10 other
    guides that knockdown `gene_0` (`100..2000` counts), and check exact `2x -> +1.0` & `0.25x -> -2.0` `log2fc`.
    """
    rng = np.random.default_rng(142)
    N_ntc, N_null, N_act, N_kd = 360, 110, 110, 110
    N_other = 10 * 90
    N = N_ntc + N_null + N_act + N_kd + N_other
    G = 80

    labels = np.array(
        ["NTC"] * N_ntc
        + ["guide_null"] * N_null
        + ["guide_act_2x"] * N_act
        + ["guide_kd_4x"] * N_kd
        + [f"other_kd_{k}" for k in range(10) for _ in range(90)],
        dtype=object,
    )
    depth = np.exp(rng.normal(0.0, 0.25, size=(N, 1)))
    mu = depth * np.full((1, G), 180.0, dtype=np.float64)  # High-expression genes with counts 64..1500+
    mu[:, 0] *= 2.0  # gene_0 housekeeping ~360 counts/cell

    # 10 other targeting guides strongly knock down gene_0 (0.04x) while guide_null does NOTHING!
    is_other = np.char.startswith(labels.astype(str), "other_kd_")
    mu[is_other, 0] *= 0.04
    # Plant exact 2.0x activation (+1.0 log2fc) and 0.25x knockdown (-2.0 log2fc) on high-count genes
    mu[labels == "guide_act_2x", 1] *= 2.0
    mu[labels == "guide_kd_4x", 2] *= 0.25

    X = _nb_sscm_from_mu(mu, theta=10.0, rng=rng)
    assert int(X.toarray().max()) >= 800

    res = sceptre_crt(X, labels, moi="low", n_resamples=399, seed=42)
    gn = res.table[res.table["guide"] == "guide_null"].set_index("gene")
    # If other guides were pooled into control, guide_null on gene_0 would appear ~4x UP with z > 10!
    assert abs(float(gn.loc["gene_0", "log2fc"])) < 0.20
    assert abs(float(gn.loc["gene_0", "stat"])) < 2.2
    assert float(gn.loc["gene_0", "pval"]) > 0.05
    assert int((bh_adjust(gn["pval"].to_numpy()) <= 0.05).sum()) == 0

    g_act = res.table[res.table["guide"] == "guide_act_2x"].set_index("gene")
    g_kd = res.table[res.table["guide"] == "guide_kd_4x"].set_index("gene")
    # Exact upstream sceptre fits null Poisson mu_0 on I_p = trt (110) U NTC (360), so expected fold-change
    # ratio y_trt / mu_0 is 2.0 / (1 + 110/470) = 1.621 (+0.697) and 0.25 / (1 - 0.75*110/470) = 0.303 (-1.723)
    expected_act_exact = float(np.log2(2.0 / (1.0 + 110.0 / 470.0)))
    expected_kd_exact = float(np.log2(0.25 / (1.0 - 0.75 * 110.0 / 470.0)))
    assert abs(float(g_act.loc["gene_1", "log2fc"]) - expected_act_exact) < 0.15
    assert abs(float(g_kd.loc["gene_2", "log2fc"]) - expected_kd_exact) < 0.15
    assert float(g_act.loc["gene_1", "padj"]) < 1e-6
    assert float(g_kd.loc["gene_2", "padj"]) < 1e-6

    # Fast approx=True fits baseline NB on NTCs only, yielding de-pooled +1.0 and -2.0 log2fc
    res_ap = sceptre_crt(X, labels, moi="low", approx=True, n_resamples=399, seed=42)
    assert abs(float(res_ap.table[res_ap.table["guide"] == "guide_act_2x"].set_index("gene").loc["gene_1", "log2fc"]) - 1.0) < 0.22
    assert abs(float(res_ap.table[res_ap.table["guide"] == "guide_kd_4x"].set_index("gene").loc["gene_2", "log2fc"]) - (-2.0)) < 0.22


def test_sceptre_degenerate_skew_normal_fallback_and_empirical_floor():
    """Verify degenerate/spike null resamples (`|delta| >= 0.995` or extreme kurtosis) cleanly fall back
    to Phipson-Smyth `(1 + r) / (B + 1)` and never return `pval == 0.0`.
    """
    rng = np.random.default_rng(88)
    N, G = 400, 16
    counts = rng.poisson(2.0, size=(N, G)).astype(np.int32)
    # Gene 0 is ultra-sparse: non-zero in ONLY 2 cells -> discrete spike null distribution!
    counts[:, 0] = 0
    counts[0, 0] = 95
    counts[1, 0] = 80
    X = sscm.SSCMMatrix(sp.csr_matrix(counts, dtype=np.int32))
    D = np.zeros((N, 2), dtype=np.int8)
    D[0, 0] = 1        # 1-cell guide hitting the 1 high-count cell -> maximally spiky null!
    D[10:30, 1] = 1

    B = 199
    # 1. Exact default (approx=False): (guide_1, gene_0) has nnz_trt=0 -> NaN via pairwise QC, while
    #    1-cell spike (guide_0, gene_0) has empty CRT draws -> rejects SN fit and falls back to empirical!
    res_sn = sceptre_crt(
        X, sp.csc_matrix(D), moi="high", n_resamples=B, b2_resamples=B, fit_skew_normal=True, seed=42
    )
    res_emp = sceptre_crt(X, sp.csc_matrix(D), moi="high", n_resamples=B, fit_skew_normal=False, seed=42)
    g1_g0 = res_sn.table[(res_sn.table["guide"] == "guide_1") & (res_sn.table["gene"] == "gene_0")]
    assert np.isnan(float(g1_g0["pval"].iloc[0])) and np.isnan(float(g1_g0["padj"].iloc[0]))
    fin_sn = res_sn.table["pval"].dropna()
    fin_emp = res_emp.table["pval"].dropna()
    expected_fin = int((counts[0, :] > 0).sum() + (counts[10:30, :] > 0).any(axis=0).sum())
    assert len(fin_sn) == expected_fin and np.all((fin_sn > 0.0) & (fin_sn <= 1.0))
    assert np.all(fin_emp >= 2.0 / float(B + 1) - 1e-15)
    # Spike (guide_0, gene_0) rejects Skew-Normal in Stage 2 and falls back to Stage-2 empirical p-value >= 2/(B+1)
    assert float(res_sn.table.loc[0, "pval"]) >= 2.0 / float(B + 1) - 1e-15

    # 2. Fast approx=True: all pairs finite, degenerate spike rejects SN and matches 1/(B+1)
    res_sn_ap = sceptre_crt(
        X, sp.csc_matrix(D), moi="high", approx=True, n_resamples=B, fit_skew_normal=True, seed=42
    )
    res_emp_ap = sceptre_crt(
        X, sp.csc_matrix(D), moi="high", approx=True, n_resamples=B, fit_skew_normal=False, seed=42
    )
    assert np.all(res_sn_ap.table["pval"] > 0.0) and np.all(res_sn_ap.table["pval"] <= 1.0)
    assert np.all(res_emp_ap.table["pval"] >= 1.0 / float(B + 1) - 1e-15)
    assert abs(float(res_sn_ap.table.loc[0, "pval"]) - float(res_emp_ap.table.loc[0, "pval"])) < 1e-12


def test_rapid_glm_screen_matches_statsmodels_nb_and_edge_cases():
    """Cross-check `rapid_glm_screen` test statistics & `log2fc` against `statsmodels.api.GLM(NegativeBinomial)`
    and test edge cases: `0`-cell guide, `1`-cell guide, `nnz=0` gene, and counts `>= 64`.
    """
    import statsmodels.api as sm
    from sscm_methods.de.perturb import _build_perturb_covariates, _prepare_count_matrix

    rng = np.random.default_rng(1234)
    N = 360
    batch = rng.integers(0, 2, size=N)
    depth = np.exp(rng.normal(0.0, 0.35, size=N) + 0.35 * batch)
    base = np.array([3.0, 4.5, 220.0, 480.0, 0.0, 2.0, 2.8, 3.5, 95.0, 160.0, 2.2, 5.0])
    mu = depth[:, None] * np.exp(0.3 * batch[:, None]) * base[None, :]

    D = np.zeros((N, 4), dtype=np.int8)
    D[:, 0] = (rng.random(N) < 0.18).astype(np.int8)  # Active guide
    D[:, 1] = 0                                       # 0-cell guide
    D[7, 2] = 1                                       # 1-cell guide
    D[:, 3] = (rng.random(N) < 0.16).astype(np.int8)  # Null guide
    mu[D[:, 0] == 1, 0] *= 2.6
    mu[D[:, 0] == 1, 2] *= 0.28  # High-count knockdown

    X = _nb_sscm_from_mu(mu, theta=6.0, rng=rng)
    X_arr = X.toarray()
    X_arr[:, 4] = 0  # Guarantee exact nnz = 0 all-zero gene!
    X = sscm.SSCMMatrix(sp.csr_matrix(X_arr, dtype=np.int32))
    assert int(X_arr.max()) >= 400

    cov_df = pd.DataFrame({"batch": np.where(batch == 1, "B1", "B0")})
    res = rapid_glm_screen(X, sp.csc_matrix(D), covariates=cov_df, n_perms=299, seed=42)
    alpha_nb = sceptre_crt(X, sp.csc_matrix(D), covariates=cov_df, n_resamples=49, seed=42).extra["alpha_nb"]

    assert np.all(np.isfinite(res.table["stat"])) and np.all(np.isfinite(res.table["pval"]))
    assert np.all((res.table["pval"] > 0.0) & (res.table["pval"] <= 1.0))

    # Edge cases: 0-cell guide_1 and all-zero gene_4
    g1_rows = res.table[res.table["guide"] == "guide_1"]
    assert np.all(g1_rows["stat"] == 0.0) and np.all(g1_rows["pval"] == 1.0) and np.all(g1_rows["log2fc"] == 0.0)
    z_gene_rows = res.table[res.table["gene"] == "gene_4"]
    assert np.all(z_gene_rows["stat"] == 0.0) and np.all(z_gene_rows["pval"] == 1.0) and np.all(z_gene_rows["log2fc"] == 0.0)
    # 1-cell guide_2 must produce finite statistics and valid p-values >= 1/(B+1)
    g2_rows = res.table[res.table["guide"] == "guide_2"]
    assert np.all(np.isfinite(g2_rows["stat"])) and np.all(g2_rows["pval"] >= 1.0 / 300.0 - 1e-15)

    # Cross-check guide_0 against statsmodels GLM NegativeBinomial
    pm = _prepare_count_matrix(X)
    Z = _build_perturb_covariates(pm, cov_df)
    g0_tbl = res.table[res.table["guide"] == "guide_0"].set_index("gene")
    sm_z, rg_z, sm_lfc, rg_lfc = [], [], [], []
    for g_idx in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11]:
        exog = np.column_stack([Z, D[:, 0].astype(np.float64)])
        fit_sm = sm.GLM(X_arr[:, g_idx], exog, family=sm.families.NegativeBinomial(alpha=float(alpha_nb[g_idx]))).fit()
        sm_z.append(float(fit_sm.tvalues[-1]))
        rg_z.append(float(g0_tbl.loc[f"gene_{g_idx}", "stat"]))
        sm_lfc.append(float(fit_sm.params[-1] / np.log(2.0)))
        rg_lfc.append(float(g0_tbl.loc[f"gene_{g_idx}", "log2fc"]))

    assert float(np.corrcoef(sm_z, rg_z)[0, 1]) > 0.96
    assert float(np.corrcoef(sm_lfc, rg_lfc)[0, 1]) > 0.995
    assert float(np.max(np.abs(np.asarray(sm_lfc) - np.asarray(rg_lfc)))) < 0.20


def test_milode_zero_cell_donors_and_unidentifiable_batch_in_nhood():
    """Verify `milode` cleanly drops `0`-cell and `< min_cells_per_sample` donors per neighborhood AND
    drops unidentifiable batch covariates when an entire batch has `0` cells in that neighborhood,
    matching an exact subsetted QLF fit to machine precision (`< 1e-12`).
    """
    rng = np.random.default_rng(4321)
    N, G, D = 720, 48, 8
    samp = np.repeat(np.arange(D), N // D)
    cond = (samp >= 4).astype(int)
    batch = np.array(["B0", "B0", "B1", "B1", "B0", "B0", "B1", "B1"])[samp]

    mu = rng.uniform(1.5, 5.0, size=(N, G))
    mu[:, 0] = 320.0  # High-count housekeeping gene (>= 64)
    in_b0 = np.isin(samp, [0, 1, 4, 5])
    mu[in_b0 & (cond == 1), 0:3] *= 3.5

    X = _nb_sscm_from_mu(mu, theta=12.0, rng=rng)
    H = np.zeros((N, 2), dtype=np.float64)
    H[in_b0, 0] = 1.0  # Donors 2, 3, 6, 7 (all of batch B1!) have 0 cells in nhood 0
    # Add 1 stray cell from donor 2 (< min_cells_per_sample=3) to also test min_cells_per_sample filtering
    d2_first = int(np.flatnonzero(samp == 2)[0])
    H[d2_first, 0] = 1.0
    H[:, 1] = 1.0

    res = milode(X, samp, cond, covariates=batch, nhood_matrix=sp.csc_matrix(H), min_cells_per_sample=3, seed=42)
    nh0 = res.table[res.table["nhood"] == 0].set_index("gene")
    assert int(nh0["pval"].notna().sum()) == G
    assert float(res.extra["eb_s02"][0]) < 1.0  # Unclamped low-dispersion EB prior works cleanly

    for tg in ("gene_0", "gene_1", "gene_2"):
        assert float(nh0.loc[tg, "padj"]) < 1e-4
        assert abs(float(nh0.loc[tg, "log2fc"]) - np.log2(3.5)) < 0.35

    # Exact subset reference on the 4 active B0 donors without the collinear batch column
    res_ref = milode(
        X[in_b0],
        samp[in_b0],
        cond[in_b0],
        covariates=None,
        nhood_matrix=sp.csc_matrix(np.ones((int(in_b0.sum()), 1), dtype=np.float64)),
        min_cells_per_sample=3,
        seed=42,
    )
    ref_tbl = res_ref.table.set_index("gene")
    np.testing.assert_allclose(nh0["log2fc"], ref_tbl["log2fc"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nh0["stat"], ref_tbl["stat"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nh0["pval"], ref_tbl["pval"], rtol=1e-12, atol=1e-12)


def test_kompot_de_d10_strong_donor_batch_null_calibration_and_bounds():
    """Verify `kompot_de` with `sample_ids` Woodbury replicate covariance prevents false positives when
    condition is randomly assigned across `D=10` donors with strong donor batch effects, while enforcing
    `mahalanobis >= 0` and Satterthwaite `1 <= df <= n_landmarks`.
    """
    rng = np.random.default_rng(909)
    D, n_per_d, G = 10, 120, 90
    N = D * n_per_d
    samp = np.repeat(np.arange(D), n_per_d)
    donor_cond = np.array([0] * 5 + [1] * 5)
    rng.shuffle(donor_cond)
    cond = donor_cond[samp]

    z = rng.normal(0.0, 1.0, size=(N, 4)) + rng.normal(0.0, 0.70, size=(D, 4))[samp]
    donor_fx = np.exp(rng.normal(0.0, 0.85, size=(D, G)))
    mu = np.exp(0.3 * z[:, [0]]) * rng.uniform(0.5, 3.0, size=(1, G)) * donor_fx[samp]
    X_arr = _nb_sscm_from_mu(mu, theta=3.5, rng=rng).toarray()
    X_arr[:, -1] = 0  # Include an all-zero gene to check mahalanobis >= 0 on silent features too
    X = sscm.SSCMMatrix(sp.csr_matrix(X_arr, dtype=np.int32))

    n_lm = 64
    res_naive = kompot_de(X, cond, latent=z, sample_ids=None, n_landmarks=n_lm, seed=42)
    res_wood = kompot_de(X, cond, latent=z, sample_ids=samp, n_landmarks=n_lm, seed=42)

    assert len(res_naive.significant(0.05)) >= 25
    assert len(res_wood.significant(0.05)) == 0
    assert float((res_wood.table["pval"].dropna() <= 0.05).mean()) <= 0.08

    assert np.all(res_wood.table["mahalanobis"].to_numpy() >= 0.0)
    df_s = float(res_wood.extra["df_satterthwaite"])
    assert 1.0 <= df_s <= float(n_lm)
    dfn_vec = res_wood.extra["df_satterthwaite_per_gene"]
    assert np.all((dfn_vec >= 1.0) & (dfn_vec <= float(n_lm)))


def test_all_methods_log2fc_sign_consistency():
    """Assert `log2fc` sign matches identically (`cond=1 / 'stim'` vs `cond=0 / 'ctrl'`) across all 5 methods."""
    rng = np.random.default_rng(616)
    N, G = 480, 48
    samp = np.tile(np.arange(6), N // 6)
    cond_int = (samp >= 3).astype(int)
    guides = np.where(cond_int == 1, "g_stim", "NTC")

    mu = np.full((N, G), 15.0, dtype=np.float64)
    # Shared cell-state manifold across both conditions + balanced condition shift (zero net UMI & cell_nnz shift)
    mu[:240, 20:32] = 45.0
    mu[240:, 32:44] = 45.0
    mu[cond_int == 1, 0:4] = 45.0   # 3.0x UP (+1.585)
    mu[cond_int == 1, 4:16] = 5.0   # 0.333x DOWN (-1.585)
    X = _nb_sscm_from_mu(mu, theta=8.0, rng=rng)

    z_shared = rng.normal(0.0, 1.0, size=(N, 4))
    r_sc = sceptre_crt(X, guides, moi="low", n_resamples=99, seed=42).table.set_index("gene")
    r_rg = rapid_glm_screen(X, guides, n_perms=99, seed=42).table.set_index("gene")
    r_mi = milode(X, samp, cond_int, latent=z_shared, k=20, prop=0.15, seed=42).extra["gene_summary"].set_index("gene")
    r_ko = kompot_de(X, cond_int, latent=z_shared, sample_ids=samp, n_landmarks=32, seed=42).table.set_index("gene")
    r_sv = scvi_de(X, cond_int, n_epochs=28, n_mc_samples=300, seed=42).table.set_index("gene")

    for name, lfc_up, lfc_dn, thresh in [
        # In 50/50 split, exact sceptre pools trt U NTC in null mu_0: log2(45 / 30) = +0.585, log2(5 / 10) = -1.0
        ("sceptre_crt", r_sc.loc["gene_0", "log2fc"], r_sc.loc["gene_4", "log2fc"], 0.40),
        ("rapid_glm_screen", r_rg.loc["gene_0", "log2fc"], r_rg.loc["gene_4", "log2fc"], 0.80),
        ("milode", r_mi.loc["gene_0", "peak_log2fc"], r_mi.loc["gene_4", "peak_log2fc"], 0.80),
        ("kompot_de", r_ko.loc["gene_0", "log2fc"], r_ko.loc["gene_4", "log2fc"], 0.80),
        ("scvi_de", r_sv.loc["gene_0", "log2fc"], r_sv.loc["gene_4", "log2fc"], 0.80),
    ]:
        assert float(lfc_up) > thresh, f"{name} expected positive log2fc on gene_0, got {lfc_up}"
        assert float(lfc_dn) < -thresh, f"{name} expected negative log2fc on gene_4, got {lfc_dn}"


def test_sscm_sliced_transposed_lazy_views_want_mask_and_thread_determinism():
    """Verify non-contiguous row/col views `X[row_idx, :][:, col_idx]` (including `cis` `want_mask` on
    multi-tile column-sliced `SSCMMatrix` and duplicate `cis_pairs`), transposed `X.T`, lazy `log1p` views,
    sliced `AnnData` `.layers['counts']`, and `n_threads=1` vs `n_threads=8` determinism!
    """
    rng = np.random.default_rng(555)
    N_full, G_full = 360, 220
    csr_full = sp.random(N_full, G_full, density=0.20, format="csr", random_state=rng)
    csr_full.data = rng.integers(1, 110, size=csr_full.nnz, dtype=np.int32)
    X_full = sscm.SSCMMatrix(csr_full, dtype=np.int32)

    row_idx = np.array([i for i in range(N_full) if (i % 3 != 1)], dtype=np.int64)[::-1]
    col_idx = np.array([3, 190, 45, 205, 12, 140, 88, 215, 7, 101, 64, 177, 29, 199, 51, 95], dtype=np.int64)

    X_view = X_full[row_idx, :][:, col_idx]
    csr_sub = csr_full[row_idx, :][:, col_idx].tocsr()
    X_compact = sscm.SSCMMatrix(csr_sub, dtype=np.int32)
    X_trans = sscm.SSCMMatrix(csr_sub.T.tocsr(), dtype=np.int32).T
    X_lazy = np.log1p(X_view.astype(np.float64))

    N_sub = len(row_idx)
    samp = np.arange(N_sub) % 6
    cond = (samp >= 3).astype(int)
    guides = np.where(np.arange(N_sub) < 45, "g0", np.where(np.arange(N_sub) < 90, "g1", "NTC"))

    # Duplicate cis pair ("g0", "gene_0") included deliberately to test deduplication!
    cis_list = [("g0", "gene_0"), ("g1", "gene_5"), ("g0", "gene_12"), ("g0", "gene_0")]
    ref_sc = sceptre_crt(X_compact, guides, pairs="cis", cis_pairs=cis_list, moi="low", n_resamples=149, seed=42)
    np.testing.assert_allclose(ref_sc.table.loc[0, ["log2fc", "stat", "pval"]].to_numpy(float),
                               ref_sc.table.loc[3, ["log2fc", "stat", "pval"]].to_numpy(float), rtol=0, atol=1e-14)
    ref_rg = rapid_glm_screen(X_compact, guides, n_perms=149, seed=42)
    ref_mi = milode(X_compact, samp, cond, k=12, prop=0.15, seed=42)
    ref_ko = kompot_de(X_compact, cond, sample_ids=samp, n_landmarks=32, seed=42)
    ref_sv = scvi_de(X_compact, cond, n_epochs=6, n_mc_samples=80, seed=42)

    for mat_v in (X_view, X_trans, X_lazy):
        r_sc = sceptre_crt(mat_v, guides, pairs="cis", cis_pairs=cis_list, moi="low", n_resamples=149, seed=42)
        np.testing.assert_allclose(r_sc.table[["log2fc", "stat", "pval"]], ref_sc.table[["log2fc", "stat", "pval"]], rtol=1e-11, atol=1e-12)

        r_rg = rapid_glm_screen(mat_v, guides, n_perms=149, seed=42)
        np.testing.assert_allclose(r_rg.table[["log2fc", "stat", "pval"]], ref_rg.table[["log2fc", "stat", "pval"]], rtol=1e-11, atol=1e-12)

        r_mi = milode(mat_v, samp, cond, k=12, prop=0.15, seed=42)
        np.testing.assert_allclose(r_mi.table[["log2fc", "stat", "pval"]], ref_mi.table[["log2fc", "stat", "pval"]], rtol=1e-11, atol=1e-12)

        r_ko = kompot_de(mat_v, cond, sample_ids=samp, n_landmarks=32, seed=42)
        np.testing.assert_allclose(r_ko.table[["log2fc", "stat", "pval"]], ref_ko.table[["log2fc", "stat", "pval"]], rtol=1e-11, atol=1e-12)

        r_sv = scvi_de(mat_v, cond, n_epochs=6, n_mc_samples=80, seed=42)
        np.testing.assert_allclose(r_sv.table[["log2fc", "stat", "pval"]], ref_sv.table[["log2fc", "stat", "pval"]], rtol=1e-6, atol=1e-6)

    # Sliced AnnData with lazy .X and raw .layers['counts']
    adata_sub = ad.AnnData(
        X=np.log1p(X_full.astype(np.float64)),
        layers={"counts": X_full},
        obs=pd.DataFrame({"s": np.arange(N_full) % 6}, index=[f"c{i}" for i in range(N_full)]),
        var=pd.DataFrame(index=[f"gene_{j}" for j in range(G_full)]),
    )[row_idx, col_idx]
    cis_ad = [("g0", f"gene_{col_idx[0]}"), ("g1", f"gene_{col_idx[5]}"), ("g0", f"gene_{col_idx[12]}"), ("g0", f"gene_{col_idx[0]}")]
    r_ad = sceptre_crt(adata_sub, guides, pairs="cis", cis_pairs=cis_ad, moi="low", n_resamples=149, seed=42)
    np.testing.assert_allclose(r_ad.table[["log2fc", "stat", "pval"]], ref_sc.table[["log2fc", "stat", "pval"]], rtol=1e-11, atol=1e-12)

    # Thread determinism: n_threads=1 vs n_threads=8
    for fn_call in (
        lambda nt: sceptre_crt(X_compact, guides, pairs="cis", cis_pairs=cis_list, moi="low", n_resamples=149, seed=42, n_threads=nt),
        lambda nt: rapid_glm_screen(X_compact, guides, n_perms=149, seed=42, n_threads=nt),
        lambda nt: milode(X_compact, samp, cond, k=12, prop=0.15, seed=42, n_threads=nt),
        lambda nt: kompot_de(X_compact, cond, sample_ids=samp, n_landmarks=32, seed=42, n_threads=nt),
        lambda nt: scvi_de(X_compact, cond, n_epochs=6, n_mc_samples=80, seed=42, n_threads=nt),
    ):
        np.testing.assert_allclose(
            fn_call(1).table[["log2fc", "stat", "pval"]],
            fn_call(8).table[["log2fc", "stat", "pval"]],
            rtol=1e-12,
            atol=1e-12,
        )


def test_sceptre_exact_cis_trans_parity_sidedness_and_pairwise_qc():
    """Verify exact `approx=False` features:
    1. Bit-for-bit `cis` vs `trans` agreement on `(stat, log2fc, pval)` for both `moi='low'` & `moi='high'`.
    2. Directional `side` (`'left'`, `'right'`, `'both'`) ordering on knockdowns vs activations.
    3. Pairwise QC (`min_nonzero_trt`, `min_nonzero_ctrl`) `NaN` masking & BH `padj` over finite pairs only.
    4. Clean fallback to `complement` when `moi='low'` has 0 NTC cells, and explicit `resampling_mechanism`.
    """
    rng = np.random.default_rng(2026)
    N, G = 600, 32
    labels = np.array(["NTC"] * 300 + ["g_kd"] * 150 + ["g_act"] * 150, dtype=object)
    batch = np.where(rng.integers(0, 2, size=N) == 1, "B1", "B0")
    mu = np.exp(rng.normal(0.0, 0.35, size=(N, 1))) * rng.uniform(0.8, 3.0, size=(1, G))
    mu[labels == "g_kd", 0] *= 0.22
    mu[labels == "g_act", 1] *= 3.80
    counts = rng.poisson(rng.gamma(3.0, mu / 3.0)).astype(np.int32)
    # Make gene_31 sparse: only 2 nonzero cells in g_kd and 3 in NTC (fails min_nonzero_trt=5)
    counts[:, 31] = 0
    counts[300:302, 31] = 3
    counts[0:3, 31] = 2
    X = sscm.SSCMMatrix(sp.csr_matrix(counts, dtype=np.int32))
    cov_df = pd.DataFrame({"batch": batch})

    cis_pairs = [("g_kd", "gene_0"), ("g_act", "gene_1"), ("g_kd", "gene_5"), ("g_kd", "gene_31")]
    for moi_mode in ("low", "high"):
        r_tr = sceptre_crt(
            X,
            labels,
            covariates=cov_df,
            moi=moi_mode,
            min_nonzero_trt=5,
            min_nonzero_ctrl=5,
            n_resamples=199,
            b2_resamples=499,
            b3_resamples=999,
            seed=77,
        )
        r_ci = sceptre_crt(
            X,
            labels,
            covariates=cov_df,
            pairs="cis",
            cis_pairs=cis_pairs,
            moi=moi_mode,
            min_nonzero_trt=5,
            min_nonzero_ctrl=5,
            n_resamples=199,
            b2_resamples=499,
            b3_resamples=999,
            seed=77,
        )
        tr_idx = r_tr.table.set_index(["guide", "gene"])
        for row in r_ci.table.itertuples():
            ref = tr_idx.loc[(row.guide, row.gene)]
            if row.gene == "gene_31":
                assert np.isnan(row.stat) and np.isnan(row.pval) and np.isnan(row.log2fc) and np.isnan(row.padj)
                assert np.isnan(ref["stat"]) and np.isnan(ref["pval"])
            else:
                np.testing.assert_allclose(
                    [row.log2fc, row.stat, row.pval],
                    [ref["log2fc"], ref["stat"], ref["pval"]],
                    rtol=1e-13,
                    atol=1e-13,
                )
        # BH padj must adjust strictly over the finite p-values (matching R stats::p.adjust)
        fin_mask = np.isfinite(r_ci.table["pval"].to_numpy())
        assert int(fin_mask.sum()) == 3
        np.testing.assert_allclose(
            r_ci.table.loc[fin_mask, "padj"].to_numpy(),
            bh_adjust(r_ci.table.loc[fin_mask, "pval"].to_numpy()),
            rtol=1e-14,
            atol=1e-14,
        )

    # Sidedness check: left-sided resolves knockdown & ignores activation; right-sided vice versa
    r_left = sceptre_crt(
        X, labels, covariates=cov_df, pairs="cis", cis_pairs=[("g_kd", "gene_0"), ("g_act", "gene_1")],
        moi="low", side="left", n_resamples=199, b2_resamples=499, seed=77,
    )
    r_right = sceptre_crt(
        X, labels, covariates=cov_df, pairs="cis", cis_pairs=[("g_kd", "gene_0"), ("g_act", "gene_1")],
        moi="low", side="right", n_resamples=199, b2_resamples=499, seed=77,
    )
    assert r_left.table.loc[0, "pval"] < 1e-6 and r_left.table.loc[1, "pval"] > 0.90
    assert r_right.table.loc[1, "pval"] < 1e-6 and r_right.table.loc[0, "pval"] > 0.90

    # Explicit CRT mechanism in low-MOI & fallback when 0 NTC cells exist
    r_low_crt = sceptre_crt(
        X, labels, covariates=cov_df, pairs="cis", cis_pairs=[("g_kd", "gene_0")],
        moi="low", resampling_mechanism="crt", n_resamples=99, b2_resamples=1999, seed=11,
    )
    assert r_low_crt.extra["resampling_mechanism"] == "crt"
    assert r_low_crt.table.loc[0, "pval"] < 1e-5

    no_ntc_labels = np.where(labels == "NTC", "g_other", labels)
    r_fallback = sceptre_crt(
        X, no_ntc_labels, covariates=cov_df, pairs="cis", cis_pairs=[("g_kd", "gene_0")],
        moi="low", n_resamples=99, b2_resamples=299, seed=11,
    )
    assert r_fallback.extra["control_group"] == "complement"
    assert r_fallback.table.loc[0, "pval"] < 1e-5

