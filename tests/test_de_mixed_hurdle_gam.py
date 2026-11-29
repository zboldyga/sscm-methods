"""Comprehensive unit tests for `sscm_methods.de` GLM, NB-GLMM, Hurdle (`MAST`), and Trajectory GAM methods.

Covers (28 tests):
1. Exact numerical match (`< 1e-6`) of `mast_hurdle` Part 1 (`bayesglm`) and Part 2 (OLS + Empirical Bayes)
   against brute-force per-gene `scipy.optimize` / `numpy.linalg.lstsq` oracles.
2. Exact numerical match (`< 1e-8`) of `mast_hurdle` donor random-effects Woodbury REML log-likelihood
   against explicit dense `m_g x m_g` covariance REML log-likelihood at arbitrary `rho` and at optimum.
3. Multi-donor NB-GLMM (`nebula_ln`, `nebula_hl`, `nb_glmm_laplace`) null calibration under strong donor
   random effects (where naive cell-level GLMs suffer severe false-positive inflation) + DE power.
4. `tradeseq_gam` (`association_test`, `start_vs_end_test`, `diff_end_test`, `pattern_test`, plus 2D grid
   quadrature) on flat, monotone, transient-humped, and bifurcating-lineage genes.
5. `pseudotime_de` calibration & power with both fixed pseudotime and callable `pseudotime_fn(X_sub_pcs)`
   (exercising zero-copy 80%-cell SSCM views + `sscm.linalg.pca`).
6. Seamless SSCM-backed input support (`SSCMMatrix`, `Store`, sliced/lazy SSCM views, SSCM-backed `AnnData`),
   multi-thread determinism (`n_threads=1` vs `8`), multi-level contrasts, and zero-count edge cases.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.special as sc
import scipy.stats as st
import sscm
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM

from sscm_methods._core.build_ext import load_or_build_c_module
from sscm_methods.de import (
    TradeSeqGAMResult,
    mast_hurdle,
    nb_glmm_laplace,
    nebula_hl,
    nebula_ln,
    pseudotime_de,
    tradeseq_gam,
)
from sscm_methods.de.hurdle import eval_woodbury_reml_single


# ---------------------------------------------------------------------------
# Synthetic SSCM Dataset Generators
# ---------------------------------------------------------------------------


def _make_sscm_counts(counts_dense: np.ndarray) -> sscm.SSCMMatrix:
    csr = sp.csr_matrix(np.asarray(counts_dense, dtype=np.int32))
    return sscm.SSCMMatrix(csr, dtype=np.int32)


def _simulate_multidonor_nb(
    rng: np.random.Generator,
    n_cells: int = 1280,
    n_genes: int = 240,
    n_donors: int = 16,
    sigma_donor: float = 0.65,
    alpha_nb: float = 0.35,
    n_de: int = 0,
    de_lfc: float = 1.6,
) -> tuple[sscm.SSCMMatrix, pd.DataFrame, np.ndarray]:
    donor_id = np.repeat(np.arange(n_donors, dtype=np.int32), n_cells // n_donors)
    rng.shuffle(donor_id)
    donor_cond = (np.arange(n_donors) % 2).astype(np.int32)  # 8 ctrl, 8 stim donors
    cell_cond = donor_cond[donor_id]
    batch_cov = rng.standard_normal(n_cells)

    lib_factor = rng.lognormal(mean=0.0, sigma=0.35, size=n_cells)
    base_log_rate = rng.uniform(-2.6, -0.4, size=n_genes)

    true_beta = np.zeros(n_genes, dtype=np.float64)
    if n_de > 0:
        # Balanced up/down DE genes so total library size is unbiased across conditions
        signs = np.where(np.arange(n_de) % 2 == 0, 1.0, -1.0)
        true_beta[:n_de] = signs * (de_lfc * np.log(2.0))

    # Strong donor random intercepts u_{d, g} ~ N(0, sigma_donor^2), centered across genes per donor
    u_dg = rng.normal(0.0, sigma_donor, size=(n_donors, n_genes))
    eta = base_log_rate[None, :] + cell_cond[:, None] * true_beta[None, :] + u_dg[donor_id, :]
    mu = lib_factor[:, None] * np.exp(np.clip(eta, -15.0, 8.0))

    shape = 1.0 / alpha_nb
    gamma_cell = rng.gamma(shape=shape, scale=alpha_nb, size=(n_cells, n_genes))
    counts = rng.poisson(mu * gamma_cell).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)

    obs = pd.DataFrame(
        {
            "donor": [f"D{d:02d}" for d in donor_id],
            "condition": np.where(cell_cond == 1, "stim", "ctrl"),
            "age_z": batch_cov,
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    return _make_sscm_counts(counts), obs, true_beta


# ---------------------------------------------------------------------------
# 1. MAST Hurdle Exact Mathematical Oracle Tests (Fixed & Mixed Effects)
# ---------------------------------------------------------------------------


def test_mast_hurdle_part1_matches_scipy_bayesglm_oracle() -> None:
    """Verify MAST Part 1 C11 Cauchy `bayesglm` matches per-gene `scipy.optimize.minimize` (< 1e-6)."""
    rng = np.random.default_rng(101)
    N, G = 420, 45
    counts = rng.poisson(rng.uniform(0.05, 1.4, size=(1, G)) * rng.lognormal(0.0, 0.3, size=(N, 1))).astype(np.int32)
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_sscm = _make_sscm_counts(counts)

    obs = pd.DataFrame({
        "condition": np.where(rng.integers(0, 2, size=N) == 1, "treat", "ctrl"),
        "cov1": rng.standard_normal(N),
    })

    res = mast_hurdle(
        X_sscm,
        obs,
        contrast=("condition", "treat", "ctrl"),
        covariates=["cov1"],
        include_cdr=True,
        prior_scale=2.5,
        n_threads=4,
    )

    Z = res.extra["design_matrix"]
    prior_scales = res.extra["prior_scales"]
    c_idx = res.extra["contrast_index"]
    B_bin = (counts > 0).astype(np.float64)

    for g in range(G):
        y = B_bin[:, g]
        if y.sum() == 0 or y.sum() == N:
            continue

        def neg_log_post(gamma: np.ndarray) -> tuple[float, np.ndarray]:
            eta = Z @ gamma
            loss = np.sum(np.logaddexp(0.0, eta) - y * eta)
            pen = np.sum(np.log1p((gamma / prior_scales) ** 2))
            pi = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
            grad = Z.T @ (pi - y) + (2.0 * gamma) / (prior_scales**2 + gamma**2)
            return float(loss + pen), grad

        opt_full = opt.minimize(neg_log_post, np.zeros(Z.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-11})

        keep = [j for j in range(Z.shape[1]) if j != c_idx]
        Z_null = Z[:, keep]
        ps_null = prior_scales[keep]

        def neg_log_post_null(g_sub: np.ndarray) -> tuple[float, np.ndarray]:
            eta = Z_null @ g_sub
            loss = np.sum(np.logaddexp(0.0, eta) - y * eta)
            pen = np.sum(np.log1p((g_sub / ps_null) ** 2))
            pi = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
            grad = Z_null.T @ (pi - y) + (2.0 * g_sub) / (ps_null**2 + g_sub**2)
            return float(loss + pen), grad

        opt_null = opt.minimize(neg_log_post_null, np.zeros(len(keep)), jac=True, method="BFGS", options={"gtol": 1e-11})

        assert np.allclose(res.extra["gamma_full"][g], opt_full.x, atol=1e-6)
        assert abs(res.table["coef_discrete"].iloc[g] - opt_full.x[c_idx]) < 1e-6
        assert abs(res.extra["ll_discrete_full"][g] - (-opt_full.fun)) < 1e-6
        assert abs(res.extra["ll_discrete_null"][g] - (-opt_null.fun)) < 1e-6


def test_mast_hurdle_part2_matches_numpy_lstsq_and_eb_oracle() -> None:
    """Verify MAST Part 2 C11 `vech` OLS & Empirical Bayes match brute-force `np.linalg.lstsq` (< 1e-10)."""
    rng = np.random.default_rng(102)
    N, G = 500, 60
    # Heterogeneous gene dispersions so finite Empirical Bayes prior d0 is exercised
    gene_disp = rng.uniform(0.15, 2.5, size=G)
    gene_mu = rng.uniform(0.4, 3.5, size=G)
    gamma_noise = rng.gamma(shape=1.0 / gene_disp[None, :], scale=gene_disp[None, :], size=(N, G))
    counts = rng.poisson(gene_mu[None, :] * gamma_noise).astype(np.int32)
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_sscm = _make_sscm_counts(counts)

    obs = pd.DataFrame({
        "group": np.where(rng.integers(0, 2, size=N) == 1, "B", "A"),
        "cov": rng.standard_normal(N),
    })

    res_ols = mast_hurdle(X_sscm, obs, contrast=("group", "B", "A"), covariates=["cov"], eb_shrinkage=False, n_threads=4)
    res_eb = mast_hurdle(X_sscm, obs, contrast=("group", "B", "A"), covariates=["cov"], eb_shrinkage=True, n_threads=4)

    Z = res_ols.extra["design_matrix"]
    c_idx = res_ols.extra["contrast_index"]
    p = Z.shape[1]
    lib = counts.sum(axis=1).astype(np.float64)
    Y_norm = np.log1p(counts * (1e4 / lib[:, None]))

    keep_null = [j for j in range(p) if j != c_idx]
    ref_s2 = np.full(G, np.nan)
    ref_nu = np.zeros(G)

    for g in range(G):
        pos = counts[:, g] > 0
        m_g = int(pos.sum())
        if m_g <= p:
            continue
        Z_pos = Z[pos]
        y_pos = Y_norm[pos, g]
        beta_ref, _, rank, _ = np.linalg.lstsq(Z_pos, y_pos, rcond=None)
        if rank < p:
            continue
        rss_f = float(np.sum((y_pos - Z_pos @ beta_ref) ** 2))
        beta_null, _, _, _ = np.linalg.lstsq(Z_pos[:, keep_null], y_pos, rcond=None)
        rss_n = float(np.sum((y_pos - Z_pos[:, keep_null] @ beta_null) ** 2))

        assert np.allclose(res_ols.extra["beta_full"][g], beta_ref, atol=1e-10)
        assert abs(res_ols.table["coef_continuous"].iloc[g] - beta_ref[c_idx]) < 1e-10
        assert abs(res_ols.extra["rss_full"][g] - rss_f) < 1e-9
        assert abs(res_ols.extra["rss_null"][g] - rss_n) < 1e-9
        ref_nu[g] = m_g - p
        ref_s2[g] = rss_f / (m_g - p)

    d0 = res_eb.extra["df_prior"]
    s0_sq = res_eb.extra["var_prior"]
    assert np.isfinite(d0) and d0 > 0.0 and s0_sq > 0.0
    valid = np.isfinite(ref_s2)
    expected_post = (d0 * s0_sq + ref_nu[valid] * ref_s2[valid]) / (d0 + ref_nu[valid])
    assert np.allclose(res_eb.extra["sigma2_post"][valid], expected_post, atol=1e-10)


def _dense_reml_loglik_oracle(
    Z_pos: np.ndarray, y_pos: np.ndarray, donor_pos: np.ndarray, D: int, rho: float
) -> tuple[float, np.ndarray, float]:
    """Explicit dense `m_g x m_g` covariance profiled REML log-likelihood oracle."""
    m_g, p = Z_pos.shape
    J = np.zeros((m_g, D), dtype=np.float64)
    J[np.arange(m_g), donor_pos] = 1.0
    Omega = np.eye(m_g, dtype=np.float64) + rho * (J @ J.T)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        sign_o, logdet_omega = np.linalg.slogdet(Omega)
        assert sign_o > 0
        Omega_inv_Z = np.linalg.solve(Omega, Z_pos)
        Omega_inv_y = np.linalg.solve(Omega, y_pos)
        A = Z_pos.T @ Omega_inv_Z
        sign_a, logdet_A = np.linalg.slogdet(A)
        assert sign_a > 0
    beta = np.linalg.solve(A, Z_pos.T @ Omega_inv_y)
    resid = y_pos - Z_pos @ beta
    Q = float(resid @ np.linalg.solve(Omega, resid))
    dof = float(m_g - p)
    ll_reml = -0.5 * (dof * (np.log(2.0 * np.pi * np.e) + np.log(Q / dof)) + logdet_omega + logdet_A)
    return float(ll_reml), beta, Q / dof


def test_mast_woodbury_reml_matches_dense_covariance_oracle_arbitrary_rho() -> None:
    """Verify O(D p^2) Woodbury REML matches explicit dense `m_g x m_g` REML log-likelihood to < 1e-8."""
    rng = np.random.default_rng(103)
    N, G, D = 320, 12, 8
    donor_id = rng.integers(0, D, size=N, dtype=np.int32)
    cond = (donor_id % 2).astype(np.float64)
    counts = rng.poisson(0.8, size=(N, G)).astype(np.int32)
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_sscm = _make_sscm_counts(counts)
    obs = pd.DataFrame({"donor": donor_id, "cond": cond, "cov": rng.standard_normal(N)})

    res = mast_hurdle(X_sscm, obs, contrast="cond", covariates=["cov"], random_effect="donor", n_threads=2)
    Z = res.extra["design_matrix"]
    lib = counts.sum(axis=1).astype(np.float64)
    Y_norm = np.log1p(counts * (1e4 / lib[:, None]))

    for g in range(G):
        pos = counts[:, g] > 0
        Z_pos = Z[pos]
        y_pos = Y_norm[pos, g]
        d_pos = donor_id[pos]
        G_mat = Z_pos.T @ Z_pos
        b_vec = Z_pos.T @ y_pos
        q_val = float(y_pos @ y_pos)
        m_d = res.extra["m_gd"][g]
        y_d = res.extra["y_gd"][g]
        c_dp = res.extra["c_gdp"][g]

        for rho in (0.0, 0.05, 0.4, 1.75, 5.0):
            ll_wb, s2_wb, _, _ = eval_woodbury_reml_single(
                G_mat, b_vec, q_val, float(pos.sum()), m_d, y_d, c_dp, rho, contrast_col=1
            )
            ll_dense, _, s2_dense = _dense_reml_loglik_oracle(Z_pos, y_pos, d_pos, D, rho)
            assert abs(ll_wb - ll_dense) < 1e-8
            assert abs(s2_wb - s2_dense) < 1e-9


def test_mast_hurdle_random_effects_reml_optimizer_and_calibration() -> None:
    """Verify `mast_hurdle(..., random_effect='donor')` matches SciPy dense REML optimum & controls donor FPR."""
    rng = np.random.default_rng(104)
    N, G, D = 960, 160, 16
    donor_id = np.repeat(np.arange(D, dtype=np.int32), N // D)
    rng.shuffle(donor_id)
    cell_cond = (donor_id % 2).astype(np.int32)

    # Simulate under two-part Hurdle donor random-effects null (independent discrete & continuous donor intercepts)
    u_disc = rng.normal(0.0, 0.75, size=(D, G))
    u_cont = rng.normal(0.0, 0.65, size=(D, G))
    pi = 1.0 / (1.0 + np.exp(-(0.2 + u_disc[donor_id])))
    detected = rng.binomial(1, pi, size=(N, G))
    pos_rate = np.exp(1.2 + u_cont[donor_id] + rng.normal(0.0, 0.35, size=(N, G)))
    counts = (detected * np.maximum(rng.poisson(pos_rate), 1)).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cell_cond == 1, "stim", "ctrl"),
    })

    res_re = mast_hurdle(
        X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect="donor", eb_shrinkage=False, n_threads=4
    )
    res_fe = mast_hurdle(
        X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect=None, eb_shrinkage=False, n_threads=4
    )

    lib = counts.sum(axis=1).astype(np.float64)
    Y_norm = np.log1p(counts * (1e4 / lib[:, None]))
    Z = res_re.extra["design_matrix"]
    donor_codes, _ = pd.factorize(obs["donor"], sort=True)

    for g in range(8):
        pos = counts[:, g] > 0
        if pos.sum() <= Z.shape[1] + 2:
            continue
        Z_pos, y_pos, d_pos = Z[pos], Y_norm[pos, g], donor_codes[pos]
        ll_0, _, _ = _dense_reml_loglik_oracle(Z_pos, y_pos, d_pos, 16, 0.0)
        opt_res = opt.minimize_scalar(
            lambda lrho: -_dense_reml_loglik_oracle(Z_pos, y_pos, d_pos, 16, float(np.exp(lrho)))[0],
            bounds=(-11.0, 6.0),
            method="bounded",
        )
        best_dense_ll = max(ll_0, -float(opt_res.fun))
        assert abs(res_re.extra["reml_loglik"][g] - best_dense_ll) < 1e-4

    fpr_fe = float(np.mean(res_fe.table["pval"] < 0.05))
    fpr_re = float(np.mean(res_re.table["pval"] < 0.05))
    assert fpr_fe > 0.35
    assert fpr_re <= 0.08
    assert int((res_re.table["padj"] <= 0.05).sum()) <= 2


def test_mast_hurdle_cdr_toggle_and_2d_design_matrix() -> None:
    """Verify `include_cdr=False` and direct 2D numeric design matrix + contrast vector support."""
    rng = np.random.default_rng(105)
    X_sscm, obs, _ = _simulate_multidonor_nb(rng, n_cells=480, n_genes=50, n_donors=8, sigma_donor=0.1, n_de=10, de_lfc=2.0)

    res_no_cdr = mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), include_cdr=False, n_threads=2)
    assert res_no_cdr.extra["design_matrix"].shape == (480, 2)

    Z_manual = np.column_stack([
        np.ones(480),
        (obs["condition"].to_numpy() == "stim").astype(np.float64),
        obs["age_z"].to_numpy(dtype=np.float64),
    ])
    res_mat = mast_hurdle(X_sscm, Z_manual, contrast=np.array([0.0, 1.0, 0.0]), include_cdr=False, n_threads=2)
    assert res_mat.table.shape[0] == 50
    assert int((res_mat.table["padj"].iloc[:10] <= 0.05).sum()) >= 8


# ---------------------------------------------------------------------------
# 2. Multi-Donor NB-GLMMs (`nebula_ln`, `nebula_hl`, `nb_glmm_laplace`)
# ---------------------------------------------------------------------------


def test_nb_glmm_null_calibration_vs_naive_glm_inflation() -> None:
    """Verify `nebula_ln`, `nebula_hl`, and `nb_glmm_laplace` stay calibrated (`FPR <= 0.08`) under donor RE."""
    rng = np.random.default_rng(201)
    X_sscm, obs, _ = _simulate_multidonor_nb(
        rng, n_cells=1280, n_genes=240, n_donors=16, sigma_donor=0.70, alpha_nb=0.35, n_de=0
    )

    res_naive = mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), include_cdr=False, n_threads=4)
    fpr_naive = float(np.mean(res_naive.table["pval"] < 0.05))
    assert fpr_naive > 0.40, f"Expected strong naive FPR inflation under donor RE, got {fpr_naive:.3f}"

    res_ln = nebula_ln(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["age_z"], n_threads=4)
    res_hl = nebula_hl(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["age_z"], n_threads=4)
    res_lap = nb_glmm_laplace(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["age_z"], n_threads=4)

    for name, res in (("nebula_ln", res_ln), ("nebula_hl", res_hl), ("nb_glmm_laplace", res_lap)):
        fpr = float(np.mean(res.table["pval"] < 0.05))
        assert fpr <= 0.085, f"{name} null FPR too high: {fpr:.3f}"
        assert int((res.table["padj"] <= 0.05).sum()) <= 2, f"{name} false discoveries under global null"


def test_nebula_ln_power_and_log2fc_recovery() -> None:
    """Verify `nebula_ln` achieves strong sensitivity and accurate log2FC estimates on multi-donor DE genes."""
    rng = np.random.default_rng(202)
    X_sscm, obs, true_beta = _simulate_multidonor_nb(
        rng, n_cells=1280, n_genes=200, n_donors=16, sigma_donor=0.45, alpha_nb=0.30, n_de=30, de_lfc=2.0
    )

    res = nebula_ln(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)
    tp = int((res.table["padj"].iloc[:30] <= 0.05).sum())
    fp = int((res.table["padj"].iloc[30:] <= 0.05).sum())
    assert tp >= 26, f"Expected >= 26/30 true DE genes detected, got {tp}"
    assert fp <= 4, f"Expected <= 4 false positives on 170 null genes, got {fp}"

    true_lfc = true_beta[:30] / np.log(2.0)
    est_lfc = res.table["log2fc"].iloc[:30].to_numpy()
    assert float(np.corrcoef(true_lfc, est_lfc)[0, 1]) > 0.96


def test_nebula_hl_hybrid_and_full_hlikelihood_agreement() -> None:
    """Verify `nebula_hl` hybrid threshold and `kappa_hl_threshold=inf` full NB-Gamma h-likelihood solver."""
    rng = np.random.default_rng(203)
    X_sscm, obs, _ = _simulate_multidonor_nb(
        rng, n_cells=960, n_genes=120, n_donors=16, sigma_donor=0.45, alpha_nb=0.40, n_de=20, de_lfc=2.1
    )

    res_hyb = nebula_hl(
        X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), kappa_hl_threshold=800.0, n_threads=4
    )
    res_all = nebula_hl(
        X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), kappa_hl_threshold=float("inf"), n_threads=4
    )

    assert bool(np.all(res_all.extra["hl_refined"]))
    assert int(res_hyb.extra["hl_refined"].sum()) > 0
    assert int((res_all.table["padj"].iloc[:20] <= 0.05).sum()) >= 16
    corr = float(np.corrcoef(res_hyb.table["log2fc"], res_all.table["log2fc"])[0, 1])
    assert corr > 0.96


def test_nb_glmm_laplace_matches_reference_laplace_slopes_and_variance() -> None:
    """Verify `nb_glmm_laplace` recovers planted DE genes & random-effect variance without false-positive inflation."""
    rng = np.random.default_rng(204)
    X_sscm, obs, _ = _simulate_multidonor_nb(
        rng, n_cells=1280, n_genes=160, n_donors=16, sigma_donor=0.50, alpha_nb=0.35, n_de=20, de_lfc=2.1
    )

    res = nb_glmm_laplace(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)
    assert int((res.table["padj"].iloc[:20] <= 0.05).sum()) >= 16
    assert int((res.table["padj"].iloc[20:] <= 0.05).sum()) <= 4
    med_tau2 = float(np.median(res.table["sigma2_re"]))
    assert 0.15 <= med_tau2 <= 0.50, f"Unexpected median Laplace tau^2={med_tau2:.3f} (true=0.25)"


# ---------------------------------------------------------------------------
# 3. Trajectory & Pseudotime NB-GAMs (`tradeseq_gam`, `pseudotime_de`)
# ---------------------------------------------------------------------------


def test_tradeseq_single_lineage_linear_humped_and_flat_genes() -> None:
    """Verify `association_test` & `start_vs_end_test` separate flat, monotone, and symmetric humped genes."""
    rng = np.random.default_rng(301)
    N, G = 1000, 200
    t = rng.uniform(0.0, 1.0, size=N)
    lib = rng.lognormal(0.0, 0.25, size=N)

    # Exact rate-complementary pairs so sum_g rate_g(t) is 100% constant across t in [0, 1] (zero closure bias!)
    rates = np.full((N, G), 1.0, dtype=np.float64)
    for g in range(0, 20, 2):
        rates[:, g] = 1.0 + 0.82 * (2.0 * t - 1.0)      # monotone up
        rates[:, g + 1] = 1.0 - 0.82 * (2.0 * t - 1.0)  # monotone down (sum == 2.0 everywhere!)
    for g in range(20, 40, 2):
        hump = np.sin(np.pi * t)                        # symmetric: hump(0.05) == hump(0.95)!
        rates[:, g] = 0.4 + 1.8 * hump                  # transient hump
        rates[:, g + 1] = 2.6 - 1.8 * hump              # transient dip (sum == 3.0 everywhere!)

    alpha = 0.25
    gamma_noise = rng.gamma(shape=1.0 / alpha, scale=alpha, size=(N, G))
    counts = rng.poisson(lib[:, None] * rates * gamma_noise).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    gam = tradeseq_gam(X_sscm, t, n_knots=6, penalty_lambda=1.0, n_threads=4)
    assert isinstance(gam, TradeSeqGAMResult)

    assoc = gam.association_test()
    sve = gam.start_vs_end_test(t_start=0.05, t_end=0.95)

    assert int((assoc.table["padj"].iloc[:20] <= 0.05).sum()) >= 18
    assert int((assoc.table["padj"].iloc[20:40] <= 0.05).sum()) >= 18
    assert float(np.mean(assoc.table["pval"].iloc[40:] < 0.05)) <= 0.075
    assert float(np.mean(sve.table["pval"].iloc[40:] < 0.05)) <= 0.075

    # Monotone genes detected by start_vs_end_test; symmetric humped genes have identical endpoints!
    assert int((sve.table["padj"].iloc[:20] <= 0.05).sum()) >= 18
    assert int((sve.table["padj"].iloc[20:40] <= 0.05).sum()) <= 2


def test_tradeseq_branching_lineages_diff_end_and_pattern_tests() -> None:
    """Verify `diff_end_test` vs `pattern_test` on a bifurcating 2-lineage trajectory."""
    rng = np.random.default_rng(302)
    N, G = 1200, 180
    t = rng.uniform(0.0, 1.0, size=N)
    branch = rng.integers(0, 2, size=N)
    W = np.zeros((N, 2), dtype=np.float64)
    shared = t < 0.25
    W[shared] = 0.5
    W[~shared, branch[~shared]] = 0.95
    W[~shared, 1 - branch[~shared]] = 0.05

    lib = rng.lognormal(0.0, 0.25, size=N)
    eta = np.full((N, G), -0.2, dtype=np.float64)

    # Genes 0..19: divergent terminal fates (balanced across Lin 0 & Lin 1)
    prog = np.maximum(t - 0.25, 0.0) / 0.75
    for g in range(20):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        f0 = -0.2 + sgn * 1.4 * prog
        f1 = -0.2 - sgn * 1.4 * prog
        eta[:, g] = W[:, 0] * f0 + W[:, 1] * f1

    # Genes 20..39: early/mid branch-specific hump peaking at t=0.45 and flat identical for t >= 0.75!
    hump = np.where((t >= 0.15) & (t <= 0.75), np.sin(np.pi * np.clip((t - 0.15) / 0.60, 0.0, 1.0)) ** 2, 0.0)
    for g in range(20, 40):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        f0 = -0.2 + sgn * 1.8 * hump
        f1 = -0.2 - sgn * 1.8 * hump
        eta[:, g] = W[:, 0] * f0 + W[:, 1] * f1

    # Genes 40..59: shared trajectory (identical in both lineages -> NOT divergent!)
    for g in range(40, 60):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        eta[:, g] = -0.2 + sgn * 1.5 * (t - 0.5)

    alpha = 0.25
    counts = rng.poisson(lib[:, None] * np.exp(eta) * rng.gamma(1.0 / alpha, alpha, size=(N, G))).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    gam = tradeseq_gam(X_sscm, t, cell_weights=W, n_knots=6, penalty_lambda=0.5, n_threads=4)
    de_end = gam.diff_end_test()
    de_pat = gam.pattern_test(n_points=50)

    assert int((de_end.table["padj"].iloc[:20] <= 0.05).sum()) >= 17
    assert int((de_pat.table["padj"].iloc[:20] <= 0.05).sum()) >= 17

    assert int((de_pat.table["padj"].iloc[20:40] <= 0.05).sum()) >= 17
    assert int((de_end.table["padj"].iloc[20:40] <= 0.05).sum()) <= 3

    assert int((de_end.table["padj"].iloc[40:] <= 0.05).sum()) <= 3
    assert int((de_pat.table["padj"].iloc[40:] <= 0.05).sum()) <= 4


def test_tradeseq_grid_quadrature_matches_exact_pirls() -> None:
    """Verify 2D `(pseudotime, log_lib)` grid quadrature closely matches exact cell-level NB-PIRLS."""
    rng = np.random.default_rng(303)
    N, G = 1200, 80
    t = rng.uniform(0.0, 1.0, size=N)
    lib = rng.lognormal(0.0, 0.35, size=N)
    slopes = np.concatenate([np.linspace(-2.0, 2.0, 20), np.zeros(60)])
    eta = rng.uniform(-1.5, 0.0, size=(1, G)) + np.outer(t - 0.5, slopes)
    counts = rng.poisson(lib[:, None] * np.exp(eta) * rng.gamma(3.0, 1.0 / 3.0, size=(N, G))).astype(np.int32)
    counts[:, 0] = np.maximum(counts[:, 0], 1)
    X_sscm = _make_sscm_counts(counts)

    gam_exact = tradeseq_gam(X_sscm, t, n_knots=6, use_grid_quadrature=False, n_threads=4)
    gam_quad = tradeseq_gam(X_sscm, t, n_knots=6, use_grid_quadrature=True, n_threads=4)

    assert gam_quad.extra["n_quad_nodes"] < N
    res_exact = gam_exact.association_test()
    res_quad = gam_quad.association_test()
    lfc_corr = float(np.corrcoef(res_exact.table["log2fc"], res_quad.table["log2fc"])[0, 1])
    assert lfc_corr > 0.995


def test_tradeseq_single_lineage_rejects_multilineage_tests() -> None:
    rng = np.random.default_rng(304)
    counts = rng.poisson(1.2, size=(120, 15)).astype(np.int32)
    X_sscm = _make_sscm_counts(counts)
    gam = tradeseq_gam(X_sscm, rng.uniform(0.0, 1.0, size=120), n_knots=5, n_threads=2)
    with pytest.raises(ValueError, match="n_lineages >= 2"):
        gam.diff_end_test()
    with pytest.raises(ValueError, match="n_lineages >= 2"):
        gam.pattern_test()


def test_pseudotime_de_fixed_pseudotime_calibration_and_power() -> None:
    """Verify `pseudotime_de` Gamma-null calibration on flat genes and high power on trajectory genes."""
    rng = np.random.default_rng(305)
    N, G = 800, 200
    t = rng.uniform(0.0, 1.0, size=N)
    lib = rng.lognormal(0.0, 0.3, size=N)
    eta = np.full((N, G), -0.4, dtype=np.float64)
    # Balanced up/down trajectory DE genes so library sizes do not shift compositionally
    for g in range(24):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        eta[:, g] = -0.4 + sgn * 2.0 * (t - 0.5)
    counts = rng.poisson(lib[:, None] * np.exp(eta) * rng.gamma(2.5, 0.4, size=(N, G))).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    res = pseudotime_de(X_sscm, t, n_subsamples=80, subsample_frac=0.8, n_knots=6, seed=17, n_threads=4)
    tp = int((res.table["padj"].iloc[:24] <= 0.05).sum())
    fpr_null = float(np.mean(res.table["pval"].iloc[24:] < 0.05))
    assert tp >= 22, f"Expected >= 22/24 trajectory DE genes recovered, got {tp}"
    assert fpr_null <= 0.08, f"Expected calibrated null FPR <= 0.08, got {fpr_null:.3f}"


def test_pseudotime_de_callable_pca_reinference() -> None:
    """Verify `pseudotime_de` with callable `pseudotime_fn(X_sub_pcs)` using O(1) SSCM views + `sscm.linalg.pca`."""
    rng = np.random.default_rng(306)
    N, G = 500, 140
    t_true = np.linspace(0.0, 1.0, N)
    lib = rng.lognormal(0.0, 0.2, size=N)
    eta = np.full((N, G), -0.4, dtype=np.float64)
    for g in range(12):
        eta[:, g] = -0.4 + 2.4 * (t_true - 0.5)
    for g in range(12, 24):
        eta[:, g] = -0.4 - 2.4 * (t_true - 0.5)

    counts = rng.poisson(lib[:, None] * np.exp(eta) * rng.gamma(3.0, 1.0 / 3.0, size=(N, G))).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    def infer_pc1_pseudotime(pcs: np.ndarray) -> np.ndarray:
        pc1 = pcs[:, 0]
        ranks = np.argsort(np.argsort(pc1)).astype(np.float64)
        return ranks / max(len(pc1) - 1, 1)

    res = pseudotime_de(
        X_sscm,
        infer_pc1_pseudotime,
        n_subsamples=40,
        subsample_frac=0.8,
        n_knots=5,
        seed=99,
        n_threads=4,
    )
    assert abs(np.corrcoef(res.extra["t_obs"], t_true)[0, 1]) > 0.88
    assert int((res.table["padj"].iloc[:24] <= 0.05).sum()) >= 20


# ---------------------------------------------------------------------------
# 4. SSCM Containers, Determinism, Multi-Level Factors & Zero-Count Edge Cases
# ---------------------------------------------------------------------------


def test_sscm_input_containers_matrix_store_views_and_anndata() -> None:
    """Verify exact equivalence across `SSCMMatrix`, `Store`, lazy SSCM expressions, sliced views, and `AnnData`."""
    rng = np.random.default_rng(401)
    X_sscm, obs, _ = _simulate_multidonor_nb(
        rng, n_cells=320, n_genes=50, n_donors=8, sigma_donor=0.4, n_de=10, de_lfc=1.8
    )
    obs["pseudotime"] = rng.uniform(0.0, 1.0, size=320)

    adata_x = ad.AnnData(X=X_sscm, obs=obs.copy())
    adata_x.var_names = [f"G_{i}" for i in range(50)]

    X_norm_lazy = np.log1p(X_sscm.astype(np.float64) * 10.0)
    adata_layer = ad.AnnData(X=X_norm_lazy, obs=obs.copy(), layers={"counts": X_sscm})
    adata_layer.var_names = [f"G_{i}" for i in range(50)]

    r_mat = nebula_ln(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2)
    r_store = nebula_ln(X_sscm.store, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2)
    r_adx = nebula_ln(adata_x, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2)
    r_adl = nebula_ln(adata_layer, group="donor", contrast=("condition", "stim", "ctrl"), layer="counts", n_threads=2)
    r_lazy = nebula_ln(X_norm_lazy, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2)

    assert np.allclose(r_mat.table["stat"], r_store.table["stat"], atol=1e-12)
    assert np.allclose(r_mat.table["stat"], r_adx.table["stat"], atol=1e-12)
    assert np.allclose(r_mat.table["stat"], r_adl.table["stat"], atol=1e-12)
    assert np.allclose(r_mat.table["stat"], r_lazy.table["stat"], atol=1e-12)
    assert list(r_adx.table["gene"][:3]) == ["G_0", "G_1", "G_2"]

    sub_rows = np.arange(0, 240, dtype=np.int64)
    sub_cols = np.arange(5, 35, dtype=np.int64)
    X_view = X_sscm[sub_rows, :][:, sub_cols]
    obs_sub = obs.iloc[sub_rows].reset_index(drop=True)

    h_view = mast_hurdle(X_view, obs_sub, contrast=("condition", "stim", "ctrl"), n_threads=2)
    assert h_view.table.shape[0] == 30
    assert len(h_view.significant(alpha=1.0)) == 30

    g_view = tradeseq_gam(adata_x, "pseudotime", covariates=["age_z"], n_knots=5, n_threads=2).association_test()
    assert g_view.table.shape[0] == 50

    p_view = pseudotime_de(adata_x, "pseudotime", n_subsamples=25, seed=7, n_threads=2)
    assert p_view.table.shape[0] == 50


def test_multithread_determinism_across_all_methods() -> None:
    """Verify `n_threads=1` and `n_threads=8` produce bit-for-bit / <1e-12 identical results."""
    rng = np.random.default_rng(402)
    X_sscm, obs, _ = _simulate_multidonor_nb(
        rng, n_cells=320, n_genes=48, n_donors=8, sigma_donor=0.45, n_de=8, de_lfc=1.5
    )
    pt = rng.uniform(0.0, 1.0, size=320)

    for fn in (nebula_ln, nebula_hl, nb_glmm_laplace):
        r1 = fn(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=1)
        r8 = fn(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=8)
        assert np.allclose(r1.table["stat"], r8.table["stat"], atol=1e-12)
        assert np.allclose(r1.table["pval"], r8.table["pval"], atol=1e-12)

    m1 = mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect="donor", n_threads=1)
    m8 = mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect="donor", n_threads=8)
    assert np.allclose(m1.table["stat"], m8.table["stat"], atol=1e-12)

    g1 = tradeseq_gam(X_sscm, pt, n_threads=1).association_test()
    g8 = tradeseq_gam(X_sscm, pt, n_threads=8).association_test()
    assert np.allclose(g1.table["stat"], g8.table["stat"], atol=1e-12)

    p1 = pseudotime_de(X_sscm, pt, n_subsamples=20, seed=11, n_threads=1)
    p8 = pseudotime_de(X_sscm, pt, n_subsamples=20, seed=11, n_threads=8)
    assert np.allclose(p1.table["stat"], p8.table["stat"], atol=1e-12)


def test_multilevel_categorical_contrast_and_covariates() -> None:
    """Verify 3-level factor contrast + categorical batch covariate in `nebula_ln` and `mast_hurdle`."""
    rng = np.random.default_rng(403)
    N, G, D = 360, 40, 12
    donor_id = np.repeat(np.arange(D), N // D)
    dose_per_donor = np.array(["ctrl", "low", "high"] * 4)
    cell_dose = dose_per_donor[donor_id]
    batch = np.where(rng.integers(0, 2, size=N) == 1, "B2", "B1")

    eta = np.full((N, G), -0.5)
    eta[cell_dose == "high", :8] += 1.4
    counts = rng.poisson(np.exp(eta)).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    obs = pd.DataFrame({"donor": donor_id, "dose": cell_dose, "batch": batch})
    r_ln = nebula_ln(X_sscm, obs, group="donor", contrast=("dose", "high", "ctrl"), covariates=["batch"], n_threads=2)
    r_mh = mast_hurdle(X_sscm, obs, contrast=("dose", "high", "ctrl"), covariates=["batch"], n_threads=2)

    assert int((r_ln.table["padj"].iloc[:8] <= 0.05).sum()) >= 7
    assert int((r_mh.table["padj"].iloc[:8] <= 0.05).sum()) >= 7


def test_all_zero_and_singleton_genes_handled_gracefully() -> None:
    """Verify all-zero and single-UMI genes produce finite `pval=1.0` without NaNs or exceptions."""
    rng = np.random.default_rng(404)
    N, G = 240, 20
    counts = rng.poisson(0.9, size=(N, G)).astype(np.int32)
    counts[:, 0] = 0  # completely unexpressed gene
    counts[:, 1] = 0
    counts[7, 1] = 1  # singleton 1-UMI gene
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    obs = pd.DataFrame({
        "donor": np.repeat(np.arange(8), N // 8),
        "condition": np.tile(["ctrl", "stim"], N // 2),
    })
    pt = rng.uniform(0.0, 1.0, size=N)

    for res in (
        nebula_ln(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2),
        nebula_hl(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2),
        nb_glmm_laplace(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2),
        mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), n_threads=2),
        mast_hurdle(X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect="donor", n_threads=2),
        tradeseq_gam(X_sscm, pt, n_threads=2).association_test(),
        pseudotime_de(X_sscm, pt, n_subsamples=20, n_threads=2),
    ):
        assert bool(np.all(np.isfinite(res.table["pval"])))
        assert bool(np.all(np.isfinite(res.table["padj"])))
        assert float(res.table["pval"].iloc[0]) == 1.0


# ---------------------------------------------------------------------------
# 5. Adversarial Mathematical, Statistical & SSCM-View Audit Suite
# ---------------------------------------------------------------------------


def test_log2fc_scale_slope_and_sign_symmetry_across_all_methods() -> None:
    """Verify `log2fc` has unit slope (~1.0 in log2 units, not ln) and exact sign flip across all methods."""
    rng = np.random.default_rng(501)
    N, D, G = 1200, 16, 200
    donor_id = np.repeat(np.arange(D, dtype=np.int32), N // D)
    cond_bin = (donor_id % 2).astype(np.int32)
    lib = rng.lognormal(0.0, 0.2, size=N)

    # Planted log2FCs in {-2, -1, 0, +1, +2} across first 20 genes + 180 background genes
    planted_lfc = np.tile(np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64), 4)
    true_lfc = np.zeros(G, dtype=np.float64)
    true_lfc[:20] = planted_lfc
    # Compensate background genes slightly so expected library size is identical in ctrl and stim
    mean_mult_stim = float(np.mean(2.0 ** planted_lfc))
    bg_stim_mult = (float(G) - 20.0 * mean_mult_stim) / float(G - 20)

    u_d = rng.normal(0.0, 0.2, size=(D, G))
    eta = np.log(1.5) + cond_bin[:, None] * (true_lfc[None, :] * np.log(2.0)) + u_d[donor_id]
    eta[:, 20:] += cond_bin[:, None] * np.log(bg_stim_mult)
    counts = rng.poisson(lib[:, None] * np.exp(eta) * rng.gamma(5.0, 0.2, size=(N, G))).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cond_bin == 1, "stim", "ctrl"),
        "cond_num": cond_bin.astype(np.float64),
    })

    for fn in (nebula_ln, nebula_hl, nb_glmm_laplace):
        r_fwd = fn(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)
        r_rev = fn(X_sscm, obs, group="donor", contrast=("condition", "ctrl", "stim"), n_threads=4)
        r_num = fn(X_sscm, obs, group="donor", contrast="cond_num", n_threads=4)
        slope = float(np.polyfit(planted_lfc, r_fwd.table["log2fc"].iloc[:20], 1)[0])
        assert 0.90 <= slope <= 1.10, f"{fn.__name__} log2fc slope={slope:.4f}"
        assert np.allclose(r_fwd.table["log2fc"], -r_rev.table["log2fc"], atol=1e-5)
        assert np.allclose(r_fwd.table["log2fc"], r_num.table["log2fc"], atol=1e-10)

    # Verify MAST Hurdle log2fc across both sparse (rate=0.2) and moderate (rate=1.8) expression regimes
    for base_rate in (0.20, 1.80):
        eta_m = np.log(base_rate) + cond_bin[:, None] * (true_lfc[None, :] * np.log(2.0))
        eta_m[:, 20:] += cond_bin[:, None] * np.log(bg_stim_mult)
        c_m = rng.poisson(lib[:, None] * np.exp(eta_m)).astype(np.int32)
        c_m[:, -1] = np.maximum(c_m[:, -1], 1)
        Xm = _make_sscm_counts(c_m)
        rm_fwd = mast_hurdle(Xm, obs, contrast=("condition", "stim", "ctrl"), include_cdr=False, n_threads=4)
        rm_rev = mast_hurdle(Xm, obs, contrast=("condition", "ctrl", "stim"), include_cdr=False, n_threads=4)
        slope_m = float(np.polyfit(planted_lfc, rm_fwd.table["log2fc"].iloc[:20], 1)[0])
        assert 0.88 <= slope_m <= 1.12, f"mast_hurdle (rate={base_rate}) slope={slope_m:.4f}"
        assert np.allclose(rm_fwd.table["log2fc"], -rm_rev.table["log2fc"], atol=1e-2)

    # Verify tradeSeq start_vs_end_test(0, 1) log2fc slope on monotone trajectory
    t = np.linspace(0.0, 1.0, N)
    eta_t = np.zeros((N, G), dtype=np.float64)
    for k in range(10):
        lfc_val = planted_lfc[k]
        # Exact sum-preserving pair: exp(a(t)) + exp(b(t)) == 2 * 2.0 everywhere? Use log-linear on 20 genes + 180 flat!
        eta_t[:, 2 * k] = np.log(2.0) + lfc_val * np.log(2.0) * (t - 0.5)
        eta_t[:, 2 * k + 1] = np.log(2.0) - lfc_val * np.log(2.0) * (t - 0.5)
    eta_t[:, 20:] = np.log(2.0)
    Xt = _make_sscm_counts(rng.poisson(lib[:, None] * np.exp(eta_t)).astype(np.int32))
    sve = tradeseq_gam(Xt, t, n_knots=6, penalty_lambda=0.1, n_threads=4).start_vs_end_test(t_start=0.0, t_end=1.0)
    expected_pair_lfc = np.empty(20, dtype=np.float64)
    expected_pair_lfc[0::2] = planted_lfc[:10]
    expected_pair_lfc[1::2] = -planted_lfc[:10]
    slope_ts = float(np.polyfit(expected_pair_lfc, sve.table["log2fc"].iloc[:20], 1)[0])
    assert 0.90 <= slope_ts <= 1.10, f"tradeseq start_vs_end log2fc slope={slope_ts:.4f}"


def test_library_size_3x_confounding_absorbed_by_offset() -> None:
    """Verify 3x sequencing-depth difference under a pure biological null yields log2fc ~ 0 and 0 FDR discoveries."""
    rng = np.random.default_rng(502)
    N, G, D = 1120, 200, 16
    donor_id = np.repeat(np.arange(D, dtype=np.int32), N // D)
    cond_bin = (donor_id % 2).astype(np.int32)
    depth = np.where(cond_bin == 1, 3.0, 1.0) * rng.lognormal(0.0, 0.2, size=N)
    u_d = rng.normal(0.0, 0.5, size=(D, G))
    base_rate = rng.uniform(0.25, 3.0, size=G)
    counts = rng.poisson(
        depth[:, None] * base_rate[None, :] * np.exp(u_d[donor_id]) * rng.gamma(3.0, 1.0 / 3.0, size=(N, G))
    ).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cond_bin == 1, "stim", "ctrl"),
    })

    for fn in (nebula_ln, nebula_hl, nb_glmm_laplace):
        res = fn(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)
        assert abs(float(res.table["log2fc"].mean())) < 0.06, f"{fn.__name__} depth bias in log2fc"
        assert float((res.table["pval"] < 0.05).mean()) <= 0.08
        assert int((res.table["padj"] <= 0.05).sum()) == 0

    # Trajectory GAM & PseudotimeDE under 3x pseudotime-correlated sequencing depth (pure flat biology!)
    t = np.linspace(0.0, 1.0, N)
    depth_t = (1.0 + 2.0 * t) * rng.lognormal(0.0, 0.2, size=N)
    counts_t = rng.poisson(
        depth_t[:, None] * base_rate[None, :] * rng.gamma(3.0, 1.0 / 3.0, size=(N, G))
    ).astype(np.int32)
    counts_t[:, -1] = np.maximum(counts_t[:, -1], 1)
    Xt = _make_sscm_counts(counts_t)

    gam = tradeseq_gam(Xt, t, n_knots=6, n_threads=4)
    for tr_res in (gam.association_test(), gam.start_vs_end_test()):
        assert abs(float(tr_res.table["log2fc"].mean())) < 0.06
        assert float((tr_res.table["pval"] < 0.05).mean()) <= 0.08
        assert int((tr_res.table["padj"] <= 0.05).sum()) == 0

    pt_res = pseudotime_de(Xt, t, n_subsamples=80, n_knots=6, seed=42, n_threads=4)
    assert abs(float(pt_res.table["log2fc"].mean())) < 0.05
    assert float((pt_res.table["pval"] < 0.05).mean()) <= 0.085
    assert int((pt_res.table["padj"] <= 0.05).sum()) == 0


def test_lut64_high_count_fallback_continuity_and_accuracy() -> None:
    """Verify `< 64` digamma/trigamma LUT smoothly matches `>= 64` fallback (`64, 65, 500, 5000`) to `< 1e-10`."""
    c_mod = load_or_build_c_module("_c_glm_gam", "c_glm_gam.c")
    rng = np.random.default_rng(503)
    N = 120
    s_cell = np.ones(N, dtype=np.float64)

    # 1. Exact dispersion MLE comparison across boundary counts [62, 63, 64, 65, 500, 5000]
    cols = []
    expected_alphas = []
    for base_c in (62, 63, 64, 65, 500, 5000):
        y = np.round(base_c * rng.gamma(4.0, 0.25, size=N)).astype(np.int32)
        y[:4] = [62, 63, 64, max(base_c, 65)]
        cols.append(y)
        mu = float(y.mean())
        yf = y.astype(np.float64)

        def nb_phi_score(log_phi: float, _yf: np.ndarray = yf, _mu: float = mu) -> float:
            phi = float(np.exp(log_phi))
            return float(
                np.sum(
                    sc.digamma(_yf + phi)
                    - sc.digamma(phi)
                    - np.log1p(_mu / phi)
                    + (_mu - _yf) / (phi + _mu)
                )
            )

        root_lphi = opt.brentq(nb_phi_score, np.log(0.02), np.log(500.0), xtol=1e-14, rtol=1e-14)
        expected_alphas.append(1.0 / float(np.exp(root_lphi)))

    mat_high = np.column_stack(cols)
    csc = sp.csc_matrix(mat_high)
    r_null = mat_high.mean(axis=0).astype(np.float64)
    al_out = np.zeros(len(cols), dtype=np.float64)
    c_mod.null_nb_dispersion_slab(
        s_cell,
        r_null,
        np.ascontiguousarray(csc.indptr, dtype=np.int64),
        np.ascontiguousarray(csc.indices, dtype=np.int32),
        np.ascontiguousarray(csc.data, dtype=np.int32),
        al_out,
        1,
    )
    assert np.allclose(al_out, np.asarray(expected_alphas), rtol=1e-10, atol=1e-10)

    # 2. Verify end-to-end NB-GLMM & GAM stability with counts >= 5000
    X_high = _make_sscm_counts(mat_high)
    obs = pd.DataFrame({
        "donor": np.repeat(np.arange(6), N // 6),
        "condition": np.tile(["ctrl", "stim"], N // 2),
    })
    for fn in (nebula_ln, nebula_hl, nb_glmm_laplace):
        r_h = fn(X_high, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=2)
        assert bool(np.all(np.isfinite(r_h.table["pval"])))
        assert bool(np.all(np.isfinite(r_h.table["alpha_nb"])))


def test_nb_glmm_imbalanced_donors_and_scipy_laplace_hessian_oracle() -> None:
    """Verify `nb_glmm_laplace` matches a SciPy Laplace oracle gene-by-gene and all 3 NB-GLMMs stay calibrated at sigma^2=0.8."""
    rng = np.random.default_rng(504)
    donor_sizes = [5, 5, 20, 20, 80, 80, 300, 300] * 2
    donor_id = np.concatenate([np.full(sz, d, dtype=np.int32) for d, sz in enumerate(donor_sizes)])
    N, D = len(donor_id), len(donor_sizes)
    donor_cond = np.array([0, 1] * (D // 2), dtype=np.int32)
    cell_cond = donor_cond[donor_id]
    lib = rng.lognormal(0.0, 0.3, size=N)

    G = 160
    true_beta = np.zeros(G, dtype=np.float64)
    true_beta[:8] = np.tile([1.3, -1.3], 4)
    u_d = rng.normal(0.0, np.sqrt(0.80), size=(D, G))
    counts = rng.poisson(
        lib[:, None] * np.exp(-0.4 + cell_cond[:, None] * true_beta[None, :] + u_d[donor_id])
        * rng.gamma(1.0 / 0.35, 0.35, size=(N, G))
    ).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cell_cond == 1, "stim", "ctrl"),
    })

    res_ln = nebula_ln(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)
    res_hl = nebula_hl(
        X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), kappa_hl_threshold=float("inf"), n_threads=4
    )
    res_lap = nb_glmm_laplace(X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), n_threads=4)

    # Check null calibration and non-exploding random-effect variance on genes 8..159 (true sigma^2 = 0.80)
    for name, res in (("nebula_ln", res_ln), ("nebula_hl", res_hl), ("nb_glmm_laplace", res_lap)):
        fpr = float((res.table["pval"].iloc[8:] < 0.05).mean())
        med_s2 = float(np.median(res.table["sigma2_re"].iloc[8:]))
        assert fpr <= 0.085, f"{name} imbalanced null FPR={fpr:.3f}"
        assert 0.50 <= med_s2 <= 1.25, f"{name} unexpected median sigma2_re={med_s2:.3f} (true=0.80)"

    # Gene-by-gene comparison of nb_glmm_laplace against independent SciPy Laplace + numerical Hessian oracle
    Z = res_lap.extra["design_matrix"]
    raw_lib = counts.sum(axis=1).astype(np.float64)
    s_off = raw_lib / raw_lib.mean()

    for g in range(6):
        y = counts[:, g].astype(np.float64)
        tau2_g = float(res_lap.table["sigma2_re"].iloc[g])
        phi_g = 1.0 / float(res_lap.table["alpha_nb"].iloc[g])

        def neg_laplace_ll_beta(b: np.ndarray, _y: np.ndarray = y, _t2: float = tau2_g, _phi: float = phi_g) -> float:
            mu0 = s_off * np.exp(Z @ b)
            tot = 0.0
            for d in range(D):
                m = donor_id == d
                yd, m0d = _y[m], mu0[m]

                def nh(u: float, _yd: np.ndarray = yd, _m0d: np.ndarray = m0d) -> float:
                    mt = _m0d * np.exp(u)
                    return -float(
                        np.sum(
                            sc.gammaln(_yd + _phi)
                            - sc.gammaln(_phi)
                            - sc.gammaln(_yd + 1.0)
                            + _phi * np.log(_phi / (_phi + mt))
                            + _yd * np.log(np.maximum(mt, 1e-15) / (_phi + mt))
                        )
                        - 0.5 * (u * u) / _t2
                    )

                ru = opt.minimize_scalar(nh, bounds=(-10.0, 10.0), method="bounded", options={"xatol": 1e-11})
                mt = m0d * np.exp(ru.x)
                huu = float(np.sum(_phi * mt * (_phi + yd) / ((_phi + mt) ** 2))) + 1.0 / _t2
                tot += -float(ru.fun) - 0.5 * np.log(_t2) - 0.5 * np.log(huu)
            return -tot

        opt_b = opt.minimize(neg_laplace_ll_beta, res_lap.extra["beta_full"][g], method="BFGS")
        eps = 1e-4
        H_num = np.zeros((2, 2), dtype=np.float64)
        for j in range(2):
            for k in range(2):
                ej = np.zeros(2); ej[j] = eps
                ek = np.zeros(2); ek[k] = eps
                H_num[j, k] = (
                    neg_laplace_ll_beta(opt_b.x + ej + ek)
                    - neg_laplace_ll_beta(opt_b.x + ej - ek)
                    - neg_laplace_ll_beta(opt_b.x - ej + ek)
                    + neg_laplace_ll_beta(opt_b.x - ej - ek)
                ) / (4.0 * eps * eps)
        se_oracle = float(np.sqrt(np.linalg.inv(H_num)[1, 1]))

        # Compute both exact dense Schur-complement SE (lme4::glmer vcov) and numerical Laplace Hessian SE
        mu0_hat = s_off * np.exp(Z @ opt_b.x)
        H_schur = 1e-6 * np.eye(2, dtype=np.float64)
        for d in range(D):
            m = donor_id == d
            yd, m0d, Zd = y[m], mu0_hat[m], Z[m]
            ru = opt.minimize_scalar(
                lambda u, _yd=yd, _m0d=m0d: -float(
                    np.sum(
                        sc.gammaln(_yd + phi_g)
                        - sc.gammaln(phi_g)
                        - sc.gammaln(_yd + 1.0)
                        + phi_g * np.log(phi_g / (phi_g + _m0d * np.exp(u)))
                        + _yd * np.log(np.maximum(_m0d * np.exp(u), 1e-15) / (phi_g + _m0d * np.exp(u)))
                    )
                    - 0.5 * (u * u) / tau2_g
                ),
                bounds=(-10.0, 10.0),
                method="bounded",
                options={"xatol": 1e-11},
            )
            mt = m0d * np.exp(ru.x)
            w_obs = phi_g * mt * (phi_g + yd) / ((phi_g + mt) ** 2)
            huu = float(np.sum(w_obs)) + 1.0 / tau2_g
            cd = Zd.T @ w_obs
            H_schur += (Zd.T * w_obs[None, :]) @ Zd - (1.0 / huu) * np.outer(cd, cd)
        se_schur_oracle = float(np.sqrt(np.linalg.inv(H_schur)[1, 1]))

        assert abs(res_lap.table["log2fc"].iloc[g] - opt_b.x[1] / np.log(2.0)) < 5e-4
        assert abs(float(res_lap.table["se"].iloc[g]) - se_schur_oracle) < 5e-4
        assert np.isclose(res_lap.table["se"].iloc[g], se_oracle, rtol=0.12)
        assert float(res_lap.table["se"].iloc[g]) >= 0.98 * se_oracle


def test_mast_hurdle_matches_statsmodels_glm_mixedlm_and_nnz_equal_n() -> None:
    """Cross-check MAST Part 1 vs `statsmodels.GLM(Binomial)`, Part 2 RE vs `MixedLM(reml=True)`, and `nnz == N` DOF."""
    rng = np.random.default_rng(505)
    N, G, D = 240, 24, 8
    donor_id = np.repeat(np.arange(D, dtype=np.int32), N // D)
    cond = (donor_id % 2).astype(np.int32)
    u_cont = rng.normal(0.0, 0.5, size=(D, G))

    # Background genes with strong interior donor random effects so MixedLM has strictly positive REML variance
    detected = rng.binomial(1, 0.65, size=(N, G))
    pos_counts = np.maximum(rng.poisson(np.exp(2.0 + u_cont[donor_id])), 1)
    counts = (detected * pos_counts).astype(np.int32)

    # Gene 0 & Gene 1: 100% expressed housekeeping pair (nnz == N) with balanced 2x up / 0.5x down shift!
    counts[:, 0] = np.where(cond == 1, rng.poisson(40, size=N) + 10, rng.poisson(20, size=N) + 5)
    counts[:, 1] = np.where(cond == 1, rng.poisson(20, size=N) + 5, rng.poisson(40, size=N) + 10)
    # Gene 2: only 2 positive cells (m_g == 2 <= p -> only discrete Part 1 is estimable, df_hurdle == 1)
    counts[:, 2] = 0
    counts[0, 2] = 3
    counts[N - 1, 2] = 4
    # Gene 3: 0 positive cells (nnz == 0 -> neither part estimable, df_hurdle == 0, pval == 1.0)
    counts[:, 3] = 0

    X_sscm = _make_sscm_counts(counts)
    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cond == 1, "stim", "ctrl"),
    })

    # 1. Cross-check Part 1 (`prior_scale=1e6` -> unpenalized Binomial GLM) against statsmodels.api.GLM
    res_glm = mast_hurdle(
        X_sscm, obs, contrast=("condition", "stim", "ctrl"), prior_scale=1e6, eb_shrinkage=False, n_threads=2
    )
    Z = res_glm.extra["design_matrix"]
    for g in range(4, 9):
        y_bin = (counts[:, g] > 0).astype(np.float64)
        sm_fit = sm.GLM(y_bin, Z, family=sm.families.Binomial()).fit()
        assert np.allclose(res_glm.extra["gamma_full"][g], sm_fit.params, atol=1e-7)
        assert np.allclose(res_glm.extra["se_discrete_full"][g], sm_fit.bse, atol=1e-6)

    # 2. Cross-check Hurdle degrees of freedom and 100% expressed housekeeping gene (`nnz == N`)!
    df_h = res_glm.extra["df_hurdle"]
    assert int(df_h[0]) == 1 and int(df_h[1]) == 1  # nnz == N -> discrete degenerate, continuous active (df=1)!
    assert int(df_h[2]) == 1                         # nnz == 2 -> only discrete active (df=1)!
    assert int(df_h[3]) == 0                         # nnz == 0 -> neither active (df=0)!
    assert bool(np.all(df_h[4:] == 2))               # both parts active (df=2)!

    assert float(res_glm.table["pval_discrete"].iloc[0]) == 1.0
    assert float(res_glm.table["pval"].iloc[0]) == pytest.approx(float(res_glm.table["pval_continuous"].iloc[0]), rel=1e-12)
    assert float(res_glm.table["pval"].iloc[0]) < 1e-20
    assert 0.80 <= float(res_glm.table["log2fc"].iloc[0]) <= 1.20
    assert -1.20 <= float(res_glm.table["log2fc"].iloc[1]) <= -0.80
    assert float(res_glm.table["pval"].iloc[2]) == pytest.approx(float(res_glm.table["pval_discrete"].iloc[2]), rel=1e-12)
    assert float(res_glm.table["pval"].iloc[3]) == 1.0

    # 3. Cross-check Part 2 (`random_effect="donor"`, `eb_shrinkage=False`) against statsmodels MixedLM(reml=True)
    res_re = mast_hurdle(
        X_sscm, obs, contrast=("condition", "stim", "ctrl"), random_effect="donor", eb_shrinkage=False, n_threads=2
    )
    import warnings

    lib = counts.sum(axis=1).astype(np.float64)
    Y_norm = np.log1p(counts * (1e4 / lib[:, None]))
    for g in range(4, 9):
        if res_re.extra["rho_reml"][g] <= 1e-3:
            continue
        pos = counts[:, g] > 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md_fit = MixedLM(Y_norm[pos, g], Z[pos], groups=obs["donor"].to_numpy()[pos]).fit(reml=True, method="lbfgs")
        assert np.allclose(res_re.extra["beta_full"][g], md_fit.fe_params, atol=1e-5)
        assert abs(float(res_re.extra["se_continuous"][g]) - float(md_fit.bse_fe[1])) < 1e-4
        assert abs(float(res_re.extra["reml_loglik"][g]) - float(md_fit.llf)) < 1e-6


def test_tradeseq_lineage_specific_nans_and_zero_weight_exclusion() -> None:
    """Verify `tradeseq_gam` handles lineage-specific NaNs cleanly and excludes unassigned all-NaN / zero-weight cells."""
    rng = np.random.default_rng(506)
    N, G = 560, 60
    t = rng.uniform(0.0, 1.0, size=N)

    # 180 shared progenitor, 140 pure Lineage 0 (pt[:,1]=NaN), 140 pure Lineage 1 (pt[:,0]=NaN), 100 unassigned (both NaN)
    pt = np.full((N, 2), np.nan, dtype=np.float64)
    pt[:180, 0] = 0.3 * t[:180]
    pt[:180, 1] = 0.3 * t[:180]
    pt[180:320, 0] = 0.3 + 0.7 * t[180:320]
    pt[320:460, 1] = 0.3 + 0.7 * t[320:460]

    # Genes 0..9: diverge strictly between Lineage 0 and Lineage 1; Genes 10..59: flat on trajectory,
    # even though off-trajectory cells (460..559) have huge differential counts!
    rates = np.full((N, G), 2.0, dtype=np.float64)
    prog0 = (pt[180:320, 0] - 0.3) / 0.7
    prog1 = (pt[320:460, 1] - 0.3) / 0.7
    for g in range(10):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        rates[180:320, g] = 2.0 * np.exp(sgn * 1.3 * prog0)
        rates[320:460, g] = 2.0 * np.exp(-sgn * 1.3 * prog1)

    # Contaminate unassigned all-NaN cells (460..559) with balanced extreme shifts on flat genes 10..39
    rates[460:, 10:25] = 3.8
    rates[460:, 25:40] = 0.2

    counts = rng.poisson(rates).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    gam = tradeseq_gam(X_sscm, pt, n_knots=6, penalty_lambda=0.5, n_threads=4)
    de_end = gam.diff_end_test()
    de_assoc = gam.association_test()

    assert int((de_end.table["padj"].iloc[:10] <= 0.05).sum()) >= 8
    assert int((de_end.table["padj"].iloc[10:] <= 0.05).sum()) == 0
    assert int((de_assoc.table["padj"].iloc[10:] <= 0.05).sum()) <= 1


def test_pseudotime_de_ks_uniform_null_calibration_and_nan_cells() -> None:
    """Verify `pseudotime_de` p-value uniformity (KS test + alpha=0.05 in [0.01, 0.09]) across 200 pure-null genes."""
    rng = np.random.default_rng(507)
    N, G = 800, 200
    t = rng.uniform(0.0, 1.0, size=N)
    lib = rng.lognormal(0.0, 0.3, size=N)
    base_rate = rng.uniform(0.25, 2.5, size=G)
    counts = rng.poisson(lib[:, None] * base_rate[None, :] * rng.gamma(3.0, 1.0 / 3.0, size=(N, G))).astype(np.int32)
    counts[:, -1] = np.maximum(counts[:, -1], 1)
    X_sscm = _make_sscm_counts(counts)

    res = pseudotime_de(X_sscm, t, n_subsamples=100, n_knots=6, seed=21, n_threads=4)
    pvals = res.table["pval"].to_numpy()
    fpr = float(np.mean(pvals < 0.05))
    ks = st.kstest(pvals, "uniform")
    assert 0.01 <= fpr <= 0.09, f"pseudotime_de empirical Type-I error={fpr:.4f} outside [0.01, 0.09]"
    assert ks.pvalue > 0.05, f"pseudotime_de null p-values failed KS uniformity test: p={ks.pvalue:.4f}"

    # Also verify graceful handling when some cells have NaN pseudotime
    t_with_nan = t.copy()
    t_with_nan[:50] = np.nan
    res_nan = pseudotime_de(X_sscm, t_with_nan, n_subsamples=30, n_knots=5, seed=21, n_threads=2)
    assert bool(np.all(np.isfinite(res_nan.table["pval"])))


def test_noncontiguous_multitile_permuted_and_transposed_sscm_views() -> None:
    """Verify exact (`atol=1e-6`) agreement on permuted/strided multi-tile SSCM views, `.T`, lazy views, and AnnData."""
    rng = np.random.default_rng(508)
    N_full, G_full, D = 480, 620, 8  # Spans >4 SSCM column tiles (`max_tile_cols=128`) & >1 C col slab (`512`)!
    counts = rng.poisson(0.85, size=(N_full, G_full)).astype(np.int32)
    counts[:, -1] = 2

    csr_full = sp.csr_matrix(counts)
    X_full = sscm.SSCMMatrix(csr_full, dtype=np.int32, max_tile_cols=128, tile_rows=64)
    X_full_from_T = sscm.SSCMMatrix(sp.csr_matrix(counts.T), dtype=np.int32, max_tile_cols=128, tile_rows=64).T

    # Non-contiguous permuted rows + permuted/strided columns across multiple SSCM tiles
    row_idx = rng.permutation(N_full)[:280]
    col_idx = np.concatenate([rng.permutation(G_full)[:110], np.arange(520, 610, 3)])

    X_fresh = sscm.SSCMMatrix(sp.csr_matrix(counts[row_idx][:, col_idx]), dtype=np.int32)
    X_view = X_full[row_idx, :][:, col_idx]
    X_view_T = X_full_from_T[row_idx, :][:, col_idx]
    X_lazy_view = np.log1p(X_view.astype(np.float64) * 5.0)

    n_sub = len(row_idx)
    donor = np.tile(np.arange(D), n_sub // D)
    obs = pd.DataFrame(
        {
            "donor": [f"D{d:02d}" for d in donor],
            "condition": np.where(donor % 2 == 1, "stim", "ctrl"),
            "cov_num": rng.standard_normal(n_sub),
        },
        index=[f"cell_{i}" for i in range(n_sub)],
    )
    pt = rng.uniform(0.0, 1.0, size=n_sub)

    adata_lazy_only = ad.AnnData(X=X_lazy_view, obs=obs.copy())
    adata_counts_layer = ad.AnnData(X=X_lazy_view, obs=obs.copy(), layers={"counts": X_view_T})

    runners = [
        ("nebula_ln", lambda M: nebula_ln(M, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)),
        ("nebula_hl", lambda M: nebula_hl(M, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)),
        ("nb_glmm_laplace", lambda M: nb_glmm_laplace(M, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)),
        ("mast_fe", lambda M: mast_hurdle(M, obs, contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)),
        ("mast_re", lambda M: mast_hurdle(M, obs, contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], random_effect="donor", n_threads=4)),
        ("tradeseq", lambda M: tradeseq_gam(M, pt, n_knots=5, n_threads=4).association_test()),
        ("pseudotime_de", lambda M: pseudotime_de(M, pt, n_subsamples=20, seed=13, n_threads=4)),
    ]

    for name, run_fn in runners:
        ref = run_fn(X_fresh)
        for cand in (X_view, X_view_T, X_lazy_view):
            got = run_fn(cand)
            assert np.allclose(ref.table["log2fc"], got.table["log2fc"], atol=1e-6), f"{name} log2fc view mismatch"
            assert np.allclose(ref.table["stat"], got.table["stat"], atol=1e-6), f"{name} stat view mismatch"
            assert np.allclose(ref.table["pval"], got.table["pval"], atol=1e-6), f"{name} pval view mismatch"

    # Also verify AnnData backed solely by lazy `X` or transposed `layers['counts']`
    ref_ln = nebula_ln(X_fresh, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)
    for adata_cand in (adata_lazy_only, adata_counts_layer):
        got_ln = nebula_ln(adata_cand, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["cov_num"], n_threads=4)
        assert np.allclose(ref_ln.table["stat"], got_ln.table["stat"], atol=1e-10)
        assert np.allclose(ref_ln.table["pval"], got_ln.table["pval"], atol=1e-10)


def test_degenerate_donors_after_slicing_and_mixed_covariates() -> None:
    """Verify row-slicing leaving 0-cell and 1-cell Categorical donors + mixed categorical/numeric covariates."""
    rng = np.random.default_rng(509)
    N_orig, G = 200, 30
    counts = rng.poisson(1.4, size=(N_orig, G)).astype(np.int32)
    counts[:, 0] = 0                          # nnz = 0
    counts[:, 1] = 0; counts[5, 1] = 1        # nnz = 1
    counts[:, 2] = rng.poisson(20, size=N_orig) + 5  # nnz = N (100% dense)
    counts[:, 3] = rng.poisson(600, size=N_orig)     # counts >= 500
    X_full = _make_sscm_counts(counts)

    donor_labels = (["D0"] * 50) + (["D1"] * 50) + (["D2"] * 50) + (["D3"] * 25) + (["D4"] * 25)
    obs_full = pd.DataFrame({
        "donor": pd.Categorical(donor_labels, categories=["D0", "D1", "D2", "D3", "D4"]),
        "condition": pd.Categorical(
            (["ctrl"] * 50) + (["stim"] * 50) + (["ctrl"] * 50) + (["stim"] * 25) + (["stim"] * 25),
            categories=["ctrl", "stim"],
        ),
        "batch": pd.Categorical(
            np.where(np.arange(N_orig) % 3 == 0, "B1", np.where(np.arange(N_orig) % 3 == 1, "B2", "B3")),
            categories=["B1", "B2", "B3", "B_unused"],
        ),
        "mito_pct": rng.uniform(0.0, 0.15, size=N_orig),
    })

    # Row-slice so D4 has 0 cells and D3 has exactly 1 cell (`index 150`)!
    keep_rows = np.concatenate([np.arange(0, 150, dtype=np.int64), np.array([150], dtype=np.int64)])
    X_sub = X_full[keep_rows]
    obs_sub = obs_full.iloc[keep_rows].reset_index(drop=True)

    for fn in (nebula_ln, nebula_hl, nb_glmm_laplace):
        res = fn(
            X_sub,
            obs_sub,
            group="donor",
            contrast=("condition", "stim", "ctrl"),
            covariates=["batch", "mito_pct"],
            n_threads=1,
        )
        res8 = fn(
            X_sub,
            obs_sub,
            group="donor",
            contrast=("condition", "stim", "ctrl"),
            covariates=["batch", "mito_pct"],
            n_threads=8,
        )
        assert res.extra["n_donors"] == 4  # D4 (0 cells) cleanly dropped; D3 (1 cell) retained!
        assert bool(np.all(np.isfinite(res.table["pval"])))
        assert np.allclose(res.table["stat"], res8.table["stat"], atol=1e-10)

    for re_arg in (None, "donor"):
        m1 = mast_hurdle(
            X_sub,
            obs_sub,
            contrast=("condition", "stim", "ctrl"),
            covariates=["batch", "mito_pct"],
            random_effect=re_arg,
            n_threads=1,
        )
        m8 = mast_hurdle(
            X_sub,
            obs_sub,
            contrast=("condition", "stim", "ctrl"),
            covariates=["batch", "mito_pct"],
            random_effect=re_arg,
            n_threads=8,
        )
        assert bool(np.all(np.isfinite(m1.table["pval"])))
        assert np.allclose(m1.table["stat"], m8.table["stat"], atol=1e-10)

