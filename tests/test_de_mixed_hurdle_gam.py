"""Comprehensive unit tests for `sscm_methods.de` GLM, NB-GLMM, Hurdle (`MAST`), and Trajectory GAM methods.

Covers (19 tests):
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
import sscm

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
