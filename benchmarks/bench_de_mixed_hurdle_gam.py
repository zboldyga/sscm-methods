"""Benchmark suite for Stream 1 (`sscm_methods.de`: Mixed-Effects NB-GLMM, MAST Hurdle, Trajectory NB-GAMs).

Benchmarks on N = 6,000 cells x G = 2,000 genes (16 donors, 2 bifurcating lineages, B = 100 subsamples, 8 threads):
  1. `nebula_ln` (SSCM + C11) vs per-gene Python/SciPy NB mixed-model baseline
  2. `nebula_hl` (hybrid & full h-likelihood, SSCM + C11) vs per-gene Python/SciPy NB-Gamma h-likelihood baseline
  3. `nb_glmm_laplace` (SSCM + C11) vs per-gene SciPy L-BFGS-B Laplace NB-GLMM (`glmmTMB` model) baseline
  4. `mast_hurdle` fixed-effects (SSCM `vech` + C11 `bayesglm` + Cholesky EB) vs per-gene SciPy BFGS + `lstsq`
  5. `mast_hurdle` mixed-effects (`random_effect="donor"`, Woodbury REML + Laplace) vs per-gene dense REML + Laplace
  6. `tradeseq_gam` (exact & 2D grid quadrature, 2 lineages, all 4 tests) vs per-gene Python/SciPy NB-PIRLS
  7. `pseudotime_de` (`B = 100` 80%-cell subsamples, fixed & PCA-re-inferred) vs CSR-slice + SciPy baseline

Writes structured JSON and Markdown report to:
  `/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval/bench_stream1_glm_gam.{json,md}`
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.special import digamma, gammaln
import sscm

from sscm_methods.de import (
    mast_hurdle,
    nb_glmm_laplace,
    nebula_hl,
    nebula_ln,
    pseudotime_de,
    tradeseq_gam,
)

OUT_DIR = Path("/Users/zbo/Documents/opensource.nosync/sc-file-format-exploration/local-only/de-panel-eval")
JSON_PATH = OUT_DIR / "bench_stream1_glm_gam.json"
MD_PATH = OUT_DIR / "bench_stream1_glm_gam.md"


def _bench_median_s(fn: Callable[[], Any], warmup: int = 1, reps: int = 3) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


def _bench_capped_per_gene(
    gene_fn: Callable[[int], float],
    total_genes: int,
    max_wall_s: float = 2.2,
    min_genes: int = 12,
) -> tuple[float, float, int, np.ndarray]:
    """Run un-batched per-gene reference up to `max_wall_s`, extrapolating cleanly to `total_genes`."""
    vals: list[float] = []
    t0 = time.perf_counter()
    for g in range(total_genes):
        vals.append(gene_fn(g))
        elapsed = time.perf_counter() - t0
        if (g + 1) >= min_genes and elapsed >= max_wall_s:
            break
    elapsed = time.perf_counter() - t0
    done = len(vals)
    extrap_s = elapsed * (float(total_genes) / float(done))
    return elapsed, extrap_s, done, np.asarray(vals, dtype=np.float64)


def main() -> None:
    t_total0 = time.perf_counter()
    n_threads = 8
    sscm.set_num_threads(n_threads)
    rng = np.random.default_rng(202611)

    N, G = 6_000, 2_000
    D = 16
    B_sub = 100
    n_knots = 6

    # 1. Construct realistic overdispersed single-cell UMI count matrix (N=6,000, G=2,000, ~7.2% density)
    donor_id = np.repeat(np.arange(D, dtype=np.int32), N // D)
    rng.shuffle(donor_id)
    donor_cond = (np.arange(D) % 2).astype(np.int32)
    cell_cond = donor_cond[donor_id]
    age_cov = rng.standard_normal(N)

    # Bifurcating 2-lineage trajectory
    pseudotime = rng.uniform(0.0, 1.0, size=N)
    branch = rng.integers(0, 2, size=N)
    cell_weights = np.zeros((N, 2), dtype=np.float64)
    shared = pseudotime < 0.25
    cell_weights[shared] = 0.5
    cell_weights[~shared, branch[~shared]] = 0.95
    cell_weights[~shared, 1 - branch[~shared]] = 0.05

    lib_factor = rng.lognormal(mean=0.0, sigma=0.42, size=N)
    base_log_rate = rng.normal(loc=-3.2, scale=1.1, size=G)
    base_log_rate = np.clip(base_log_rate, -5.5, 0.3)

    # Plant both condition DE (genes 0..99) and trajectory variation (genes 100..199), balanced in sign
    cond_beta = np.zeros(G, dtype=np.float64)
    cond_beta[:100] = np.where(np.arange(100) % 2 == 0, 1.1, -1.1)
    u_donor = rng.normal(0.0, 0.45, size=(D, G))

    eta = base_log_rate[None, :] + cell_cond[:, None] * cond_beta[None, :] + u_donor[donor_id, :]
    for g in range(100, 200):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        eta[:, g] += sgn * 1.4 * (pseudotime - 0.5) * (cell_weights[:, 0] - 0.3 * cell_weights[:, 1])

    alpha_true = 0.40
    gamma_noise = rng.gamma(shape=1.0 / alpha_true, scale=alpha_true, size=(N, G))
    counts_dense = rng.poisson(lib_factor[:, None] * np.exp(np.clip(eta, -15.0, 6.0)) * gamma_noise).astype(np.int32)
    counts_dense[:, -1] = np.maximum(counts_dense[:, -1], 1)

    X_csr = sp.csr_matrix(counts_dense)
    X_csc = X_csr.tocsc()
    X_sscm = sscm.SSCMMatrix(X_csr, dtype=np.int32)

    lib_sizes = np.asarray(X_sscm.sum(axis=1), dtype=np.float64).ravel()
    s_off = lib_sizes / np.mean(lib_sizes)
    scale_1e4 = 1e4 / np.maximum(lib_sizes, 1.0)
    X_norm_csc = X_csr.astype(np.float64).multiply(scale_1e4[:, None]).log1p().tocsc()

    obs = pd.DataFrame({
        "donor": [f"D{d:02d}" for d in donor_id],
        "condition": np.where(cell_cond == 1, "stim", "ctrl"),
        "age_z": age_cov,
    })

    nnz = int(X_csr.nnz)
    density_pct = 100.0 * nnz / float(N * G)
    frac_eq1_pct = 100.0 * float(np.mean(X_csr.data == 1))
    frac_lt64_pct = 100.0 * float(np.mean(X_csr.data < 64))
    sscm_mb = X_sscm.store.nbytes / (1024 * 1024)
    scipy_two_state_mb = (
        X_csr.data.nbytes + X_csr.indices.nbytes + X_csr.indptr.nbytes
        + X_norm_csc.data.nbytes + X_norm_csc.indices.nbytes + X_norm_csc.indptr.nbytes
    ) / (1024 * 1024)

    records: list[dict[str, Any]] = []

    # Shared design matrix for reference per-gene baselines
    cdr = np.asarray(X_sscm.getnnz(axis=1), dtype=np.float64) / float(G)
    Z_glmm = np.column_stack([np.ones(N), cell_cond.astype(np.float64), age_cov - age_cov.mean()])
    Z_mast = np.column_stack([np.ones(N), cell_cond.astype(np.float64), age_cov, cdr - cdr.mean()])
    donor_codes = donor_id.copy()

    # -----------------------------------------------------------------------
    # 1. NEBULA-LN
    # -----------------------------------------------------------------------
    t_sscm_ln, res_ln = _bench_median_s(
        lambda: nebula_ln(
            X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["age_z"], n_threads=n_threads
        ),
        warmup=1,
        reps=5,
    )

    def _ref_nebula_ln_gene(g: int) -> float:
        y = X_csc[:, g].toarray().ravel().astype(np.float64)
        beta = np.array([np.log((y.sum() + 0.25) / s_off.sum()), 0.0, 0.0])
        alpha_g = 0.25
        sig2 = 0.25
        for _ in range(5):
            mu0 = s_off * np.exp(np.clip(Z_glmm @ beta, -20.0, 15.0))
            om = np.exp(sig2) - 1.0
            y_til = np.bincount(donor_codes, weights=y / (1.0 + alpha_g * mu0), minlength=D)
            m_til = np.bincount(donor_codes, weights=mu0 / (1.0 + alpha_g * mu0), minlength=D)
            w_hat = np.clip((1.0 + om * y_til) / (1.0 + om * m_til), 0.02, 50.0)
            u_d = np.log(w_hat)
            mt = mu0 * w_hat[donor_codes]
            w = mt / (1.0 + alpha_g * mt)
            grad = Z_glmm.T @ ((y - mt) / (1.0 + alpha_g * mt))
            H = (Z_glmm.T * w) @ Z_glmm + 1e-6 * np.eye(3)
            wd = np.bincount(donor_codes, weights=w, minlength=D)
            for d in range(D):
                cd = Z_glmm[donor_codes == d].T @ w[donor_codes == d]
                H -= (sig2 / (1.0 + sig2 * wd[d])) * np.outer(cd, cd)
            beta += np.linalg.solve(H, grad)
            denom = np.sum(wd / (1.0 + sig2 * wd)) * (D - 2.0) / D
            sig2 = float(np.sqrt(max(np.sum(u_d * u_d) / max(denom, 1e-6), 0.0)))
        return float(beta[1] / np.log(2.0))

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_nebula_ln_gene, G, max_wall_s=1.2)
    records.append({
        "method": "nebula_ln",
        "category": "Multi-Donor NB-GLMM",
        "sscm_c11_ms": round(t_sscm_ln * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_ln, 1),
        "agreement_r": round(float(np.corrcoef(res_ln.table["log2fc"].iloc[:done_g], ref_vals)[0, 1]), 5),
    })

    # -----------------------------------------------------------------------
    # 2. NEBULA-HL (Hybrid & Full H-Likelihood)
    # -----------------------------------------------------------------------
    t_sscm_hl_hyb, res_hl_hyb = _bench_median_s(
        lambda: nebula_hl(
            X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"),
            covariates=["age_z"], kappa_hl_threshold=800.0, n_threads=n_threads,
        ),
        warmup=1,
        reps=5,
    )
    t_sscm_hl_all, res_hl_all = _bench_median_s(
        lambda: nebula_hl(
            X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"),
            covariates=["age_z"], kappa_hl_threshold=float("inf"), n_threads=n_threads,
        ),
        warmup=1,
        reps=3,
    )

    def _ref_nebula_hl_gene(g: int) -> float:
        y = X_csc[:, g].toarray().ravel().astype(np.float64)
        beta = np.array([np.log((y.sum() + 0.25) / s_off.sum()), 0.0, 0.0])
        u_d = np.zeros(D, dtype=np.float64)
        alpha_g = 0.30
        tau2 = 0.25
        for outer in range(6):
            mu0 = s_off * np.exp(np.clip(Z_glmm @ beta, -20.0, 15.0))
            zeta = 1.0 / max(np.exp(tau2) - 1.0, 1e-4)
            for d in range(D):
                mask = donor_codes == d
                yd = y[mask]
                m0d = mu0[mask]
                u = u_d[d]
                for _ in range(4):
                    eu = np.exp(u)
                    mt = m0d * eu
                    inv_d = 1.0 / (1.0 + alpha_g * mt)
                    fu = np.sum((yd - mt) * inv_d) + zeta * (1.0 - eu)
                    hu = np.sum(mt * (1.0 + alpha_g * yd) * inv_d * inv_d) + zeta * eu
                    u += np.clip(fu / hu, -2.0, 2.0)
                u_d[d] = u
            mt_all = mu0 * np.exp(u_d[donor_codes])
            w = mt_all / (1.0 + alpha_g * mt_all)
            grad = Z_glmm.T @ ((y - mt_all) / (1.0 + alpha_g * mt_all))
            H = (Z_glmm.T * w) @ Z_glmm + 1e-6 * np.eye(3)
            for d in range(D):
                mask = donor_codes == d
                cd = Z_glmm[mask].T @ w[mask]
                H -= (1.0 / (w[mask].sum() + zeta * np.exp(u_d[d]))) * np.outer(cd, cd)
            beta += np.linalg.solve(H, grad)
            if outer == 2:
                phi = 1.0 / alpha_g
                g_phi = float(np.sum(digamma(y + phi) - digamma(phi) - np.log1p(alpha_g * mt_all) + (mt_all - y) / (phi + mt_all)))
                alpha_g = float(np.clip(1.0 / np.clip(phi + 0.2 * g_phi / N, 0.1, 200.0), 0.01, 10.0))
        return float(beta[1] / np.log(2.0))

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_nebula_hl_gene, G, max_wall_s=1.3)
    records.append({
        "method": "nebula_hl (hybrid)",
        "category": "Multi-Donor NB-GLMM",
        "sscm_c11_ms": round(t_sscm_hl_hyb * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_hl_hyb, 1),
        "agreement_r": round(float(np.corrcoef(res_hl_hyb.table["log2fc"].iloc[:done_g], ref_vals)[0, 1]), 5),
    })
    records.append({
        "method": "nebula_hl (all-HL)",
        "category": "Multi-Donor NB-GLMM",
        "sscm_c11_ms": round(t_sscm_hl_all * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_hl_all, 1),
        "agreement_r": round(float(np.corrcoef(res_hl_all.table["log2fc"].iloc[:done_g], ref_vals)[0, 1]), 5),
    })

    # -----------------------------------------------------------------------
    # 3. NB-GLMM Laplace (`glmmTMB` / `lme4::glmer.nb` model)
    # -----------------------------------------------------------------------
    t_sscm_lap, res_lap = _bench_median_s(
        lambda: nb_glmm_laplace(
            X_sscm, obs, group="donor", contrast=("condition", "stim", "ctrl"), covariates=["age_z"], n_threads=n_threads
        ),
        warmup=1,
        reps=3,
    )

    def _ref_glmmtmb_laplace_gene(g: int) -> float:
        y = X_csc[:, g].toarray().ravel().astype(np.float64)
        b0 = np.log((y.sum() + 0.25) / s_off.sum())

        def neg_laplace_ll(theta: np.ndarray) -> float:
            beta = theta[:3]
            tau2 = float(np.exp(np.clip(theta[3], -8.0, 3.0)))
            phi = float(np.exp(np.clip(theta[4], -3.0, 5.0)))
            alpha_g = 1.0 / phi
            mu0 = s_off * np.exp(np.clip(Z_glmm @ beta, -20.0, 15.0))
            total_ll = 0.0
            for d in range(D):
                mask = donor_codes == d
                yd = y[mask]
                m0d = mu0[mask]
                u = 0.0
                for _ in range(4):
                    mt = m0d * np.exp(u)
                    inv_d = 1.0 / (1.0 + alpha_g * mt)
                    fu = float(np.sum((yd - mt) * inv_d)) - u / tau2
                    hu = float(np.sum(mt * (1.0 + alpha_g * yd) * inv_d * inv_d)) + 1.0 / tau2
                    u += np.clip(fu / hu, -2.0, 2.0)
                mt = m0d * np.exp(u)
                ll_d = float(np.sum(
                    gammaln(yd + phi) - gammaln(phi) - gammaln(yd + 1.0)
                    + yd * np.log(np.maximum(alpha_g * mt, 1e-30) / (1.0 + alpha_g * mt))
                    - phi * np.log1p(alpha_g * mt)
                ))
                hdd = float(np.sum(mt * (1.0 + alpha_g * yd) / ((1.0 + alpha_g * mt) ** 2)))
                total_ll += ll_d - 0.5 * (u * u) / tau2 - 0.5 * np.log1p(tau2 * hdd)
            return -total_ll

        res_opt = opt.minimize(
            neg_laplace_ll,
            np.array([b0, 0.0, 0.0, -1.2, 1.0]),
            method="L-BFGS-B",
            options={"maxiter": 18},
        )
        return float(res_opt.x[1] / np.log(2.0))

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_glmmtmb_laplace_gene, G, max_wall_s=1.5, min_genes=6)
    records.append({
        "method": "nb_glmm_laplace",
        "category": "Multi-Donor NB-GLMM",
        "sscm_c11_ms": round(t_sscm_lap * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_lap, 1),
        "agreement_r": round(float(np.corrcoef(res_lap.table["log2fc"].iloc[:done_g], ref_vals)[0, 1]), 5),
    })

    # -----------------------------------------------------------------------
    # 4. MAST Hurdle (Fixed-Effects)
    # -----------------------------------------------------------------------
    t_sscm_mast_fe, res_mast_fe = _bench_median_s(
        lambda: mast_hurdle(
            X_sscm, obs, contrast=("condition", "stim", "ctrl"), covariates=["age_z"],
            include_cdr=True, random_effect=None, n_threads=n_threads,
        ),
        warmup=1,
        reps=5,
    )
    ps_vec = np.array([10.0, 2.5, 2.5, 2.5])

    def _ref_mast_fixed_gene(g: int) -> float:
        p0, p1 = X_norm_csc.indptr[g], X_norm_csc.indptr[g + 1]
        rows = X_norm_csc.indices[p0:p1]
        y_pos = X_norm_csc.data[p0:p1]
        y_bin = np.zeros(N, dtype=np.float64)
        y_bin[rows] = 1.0

        def nll(gam: np.ndarray) -> tuple[float, np.ndarray]:
            e = Z_mast @ gam
            loss = float(np.sum(np.logaddexp(0.0, e) - y_bin * e) + np.sum(np.log1p((gam / ps_vec) ** 2)))
            pv = 1.0 / (1.0 + np.exp(-np.clip(e, -30.0, 30.0)))
            gr = Z_mast.T @ (pv - y_bin) + (2.0 * gam) / (ps_vec * ps_vec + gam * gam)
            return loss, gr

        opt_f = opt.minimize(nll, np.zeros(4), jac=True, method="BFGS", options={"gtol": 1e-7})
        Z_n = Z_mast[:, [0, 2, 3]]
        ps_n = ps_vec[[0, 2, 3]]
        opt.minimize(
            lambda gn: (
                float(np.sum(np.logaddexp(0.0, Z_n @ gn) - y_bin * (Z_n @ gn)) + np.sum(np.log1p((gn / ps_n) ** 2))),
                Z_n.T @ (1.0 / (1.0 + np.exp(-np.clip(Z_n @ gn, -30.0, 30.0))) - y_bin) + (2.0 * gn) / (ps_n**2 + gn**2),
            ),
            np.zeros(3),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-7},
        )
        if len(rows) > 4:
            beta_c, _, _, _ = np.linalg.lstsq(Z_mast[rows], y_pos, rcond=None)
            np.linalg.lstsq(Z_n[rows], y_pos, rcond=None)
            return float(beta_c[1])
        return float(opt_f.x[1])

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_mast_fixed_gene, G, max_wall_s=1.2)
    valid_ref = np.isfinite(res_mast_fe.table["coef_continuous"].iloc[:done_g])
    records.append({
        "method": "mast_hurdle (fixed)",
        "category": "Two-Part Hurdle (MAST)",
        "sscm_c11_ms": round(t_sscm_mast_fe * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_mast_fe, 1),
        "agreement_r": round(
            float(np.corrcoef(res_mast_fe.table["coef_continuous"].iloc[:done_g][valid_ref], ref_vals[valid_ref])[0, 1]),
            5,
        ),
    })

    # -----------------------------------------------------------------------
    # 5. MAST Hurdle + Donor Random Effects (`method="glmer"`)
    # -----------------------------------------------------------------------
    t_sscm_mast_re, res_mast_re = _bench_median_s(
        lambda: mast_hurdle(
            X_sscm, obs, contrast=("condition", "stim", "ctrl"), covariates=["age_z"],
            include_cdr=True, random_effect="donor", n_threads=n_threads,
        ),
        warmup=1,
        reps=3,
    )

    def _ref_mast_re_gene(g: int) -> float:
        p0, p1 = X_norm_csc.indptr[g], X_norm_csc.indptr[g + 1]
        rows = X_norm_csc.indices[p0:p1]
        y_pos = X_norm_csc.data[p0:p1]
        m_g = len(rows)
        if m_g <= 6:
            return 0.0
        Z_p = Z_mast[rows]
        d_p = donor_codes[rows]
        J = np.zeros((m_g, D), dtype=np.float64)
        J[np.arange(m_g), d_p] = 1.0
        JJT = J @ J.T

        def neg_reml(lrho: float) -> float:
            rho = float(np.exp(lrho))
            Om = np.eye(m_g) + rho * JJT
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                _, ld_o = np.linalg.slogdet(Om)
                OmZ = np.linalg.solve(Om, Z_p)
                Omy = np.linalg.solve(Om, y_pos)
                A = Z_p.T @ OmZ
                _, ld_a = np.linalg.slogdet(A)
            b = np.linalg.solve(A, Z_p.T @ Omy)
            r = y_pos - Z_p @ b
            Q = max(float(r @ np.linalg.solve(Om, r)), 1e-15)
            dof = float(m_g - 4)
            return 0.5 * (dof * np.log(Q / dof) + ld_o + ld_a)

        opt_r = opt.minimize_scalar(neg_reml, bounds=(-9.0, 5.0), method="bounded")
        rho_hat = float(np.exp(opt_r.x))
        Om = np.eye(m_g) + rho_hat * JJT
        OmZ = np.linalg.solve(Om, Z_p)
        b_hat = np.linalg.solve(Z_p.T @ OmZ, Z_p.T @ np.linalg.solve(Om, y_pos))
        return float(b_hat[1])

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_mast_re_gene, G, max_wall_s=1.5, min_genes=8)
    valid_re = np.isfinite(res_mast_re.table["coef_continuous"].iloc[:done_g]) & (ref_vals != 0.0)
    records.append({
        "method": "mast_hurdle (mixed RE)",
        "category": "Two-Part Hurdle (MAST)",
        "sscm_c11_ms": round(t_sscm_mast_re * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_mast_re, 1),
        "agreement_r": round(
            float(np.corrcoef(res_mast_re.table["coef_continuous"].iloc[:done_g][valid_re], ref_vals[valid_re])[0, 1]),
            5,
        ),
    })

    # -----------------------------------------------------------------------
    # 6. tradeSeq NB-GAM (Exact Cell-Level PIRLS & 2D Grid Quadrature + All 4 Tests)
    # -----------------------------------------------------------------------
    def _run_tradeseq_all_tests(use_quad: bool):
        gam = tradeseq_gam(
            X_sscm, pseudotime, cell_weights=cell_weights, n_knots=n_knots,
            penalty_lambda=1.0, use_grid_quadrature=use_quad, n_threads=n_threads,
        )
        r_a = gam.association_test()
        _ = gam.start_vs_end_test()
        _ = gam.diff_end_test()
        _ = gam.pattern_test()
        return r_a

    t_sscm_ts_exact, res_ts_exact = _bench_median_s(lambda: _run_tradeseq_all_tests(False), warmup=1, reps=3)
    t_sscm_ts_quad, res_ts_quad = _bench_median_s(lambda: _run_tradeseq_all_tests(True), warmup=1, reps=5)

    gam_ref_obj = tradeseq_gam(
        X_sscm[:, :4], pseudotime, cell_weights=cell_weights, n_knots=n_knots, penalty_lambda=1.0, n_threads=2
    )
    B_ts = gam_ref_obj.extra["B_cell"]
    S_ts = gam_ref_obj.extra["S_pen"]
    p_ts = B_ts.shape[1]
    u_grid_ts = np.linspace(0.0, 1.0, 32)
    phi_grid0 = gam_ref_obj._eval_lineage_basis(0, u_grid_ts)
    phi_grid1 = gam_ref_obj._eval_lineage_basis(1, u_grid_ts)

    def _ref_tradeseq_gene(g: int) -> float:
        y = X_csc[:, g].toarray().ravel().astype(np.float64)
        r0 = (y.sum() + 0.25) / s_off.sum()
        beta = np.full(p_ts, np.log(r0), dtype=np.float64)

        def _nb_dev(log_phi: float, mu_v: np.ndarray) -> float:
            phi = float(np.exp(log_phi))
            ag = 1.0 / phi
            return -float(np.sum(
                gammaln(y + phi) - gammaln(phi) - gammaln(y + 1.0)
                + y * np.log(np.maximum(ag * mu_v, 1e-30) / (1.0 + ag * mu_v))
                - phi * np.log1p(ag * mu_v)
            ))

        alpha_g = 0.30
        for it in range(6):
            mu = s_off * np.exp(np.clip(B_ts @ beta, -20.0, 15.0))
            if it in (0, 2):
                opt_p = opt.minimize_scalar(_nb_dev, bounds=(-2.5, 5.5), args=(mu,), method="bounded", options={"maxiter": 10})
                alpha_g = 1.0 / float(np.exp(opt_p.x))
            w = mu / (1.0 + alpha_g * mu)
            grad = B_ts.T @ ((y - mu) / (1.0 + alpha_g * mu)) - S_ts @ beta
            F = (B_ts.T * w) @ B_ts
            H = F + S_ts
            beta += np.clip(np.linalg.solve(H, grad), -2.0, 2.0)
        H_inv = np.linalg.inv(H)
        _ = H_inv @ F @ H_inv
        c0_curve = (beta[:n_knots] @ phi_grid0.T)
        c1_curve = (beta[n_knots : 2 * n_knots] @ phi_grid1.T)
        rng0 = float(c0_curve.max() - c0_curve.min())
        rng1 = float(c1_curve.max() - c1_curve.min())
        return max(rng0, rng1) / np.log(2.0)

    meas_s, extrap_s, done_g, ref_vals = _bench_capped_per_gene(_ref_tradeseq_gene, G, max_wall_s=1.4)
    records.append({
        "method": "tradeseq_gam (exact PIRLS + 4 tests)",
        "category": "Trajectory NB-GAM",
        "sscm_c11_ms": round(t_sscm_ts_exact * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_ts_exact, 1),
        "agreement_r": round(float(np.corrcoef(np.abs(res_ts_exact.table["log2fc"].iloc[:done_g]), ref_vals)[0, 1]), 5),
    })
    records.append({
        "method": "tradeseq_gam (2D grid quad + 4 tests)",
        "category": "Trajectory NB-GAM",
        "sscm_c11_ms": round(t_sscm_ts_quad * 1e3, 2),
        "baseline_extrap_s": round(extrap_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_s / t_sscm_ts_quad, 1),
        "agreement_r": round(float(np.corrcoef(np.abs(res_ts_quad.table["log2fc"].iloc[:done_g]), ref_vals)[0, 1]), 5),
    })

    # -----------------------------------------------------------------------
    # 7. PseudotimeDE (`B = 100` 80%-cell subsamples: Fixed & PCA Re-Inferred)
    # -----------------------------------------------------------------------
    t_sscm_ptde_fixed, res_ptde_fixed = _bench_median_s(
        lambda: pseudotime_de(
            X_sscm, pseudotime, n_subsamples=B_sub, subsample_frac=0.8, n_knots=n_knots, seed=42, n_threads=n_threads
        ),
        warmup=1,
        reps=3,
    )

    def _pc1_pt_fn(pcs: np.ndarray) -> np.ndarray:
        pc1 = pcs[:, 0]
        return np.argsort(np.argsort(pc1)).astype(np.float64) / max(len(pc1) - 1, 1)

    t_sscm_ptde_pca, res_ptde_pca = _bench_median_s(
        lambda: pseudotime_de(
            X_sscm, _pc1_pt_fn, n_subsamples=B_sub, subsample_frac=0.8, n_knots=n_knots, seed=42, n_threads=n_threads
        ),
        warmup=0,
        reps=1,
    )

    # Baseline for PseudotimeDE: per-subsample CSR row slice + ARPACK PCA (capped) + per-gene B=100 NB-GAM fits
    X_norm_csr = X_norm_csc.tocsr()
    rng_b = np.random.default_rng(42)
    n_sub = int(0.8 * N)
    t_pca0 = time.perf_counter()
    n_pca_done = 0
    for _ in range(B_sub):
        rows_b = np.sort(rng_b.choice(N, size=n_sub, replace=False))
        sub_csr = X_norm_csr[rows_b]
        svds(sub_csr, k=6)
        n_pca_done += 1
        if time.perf_counter() - t_pca0 >= 1.2:
            break
    extrap_csr_pca_s = (time.perf_counter() - t_pca0) * (float(B_sub + 1) / float(n_pca_done))

    # Per-gene (B + 1 = 101) spline score / IRLS fits in Python
    gam_1lin = tradeseq_gam(X_sscm[:, :4], pseudotime, n_knots=n_knots, n_threads=2)
    B_1lin = gam_1lin.extra["B_cell"]
    S_1lin = gam_1lin.extra["S_pen"][1:n_knots, 1:n_knots] / 1.0
    sub_rows_list = [np.sort(rng_b.choice(N, size=n_sub, replace=False)) for _ in range(B_sub)]
    sub_B_list = [B_1lin[sub_rows_list[b], 1:n_knots].copy() for b in range(B_sub)]
    for b in range(B_sub):
        rng_b.shuffle(sub_B_list[b])

    def _ref_ptde_gene(g: int) -> float:
        y = X_csc[:, g].toarray().ravel().astype(np.float64)
        rg = (y.sum() + 0.1) / s_off.sum()
        ag = float(res_ptde_fixed.extra["alpha_null"][g])
        B0 = B_1lin[:, 1:n_knots] - (s_off @ B_1lin[:, 1:n_knots]) / s_off.sum()
        u0 = B0.T @ y
        M0 = (B0.T * (rg * s_off + ag * (rg * s_off) ** 2)) @ B0 + 0.05 * S_1lin
        t_obs_g = float(u0 @ np.linalg.solve(M0, u0))
        for b in range(B_sub):
            rb = sub_rows_list[b]
            sb = s_off[rb]
            Bb = sub_B_list[b] - (sb @ sub_B_list[b]) / sb.sum()
            ub = Bb.T @ y[rb]
            Mb = (Bb.T * (rg * sb + ag * (rg * sb) ** 2)) @ Bb + 0.04 * S_1lin
            _ = float(ub @ np.linalg.solve(Mb, ub))
        return t_obs_g

    meas_s, extrap_gam_s, done_g, ref_vals = _bench_capped_per_gene(_ref_ptde_gene, G, max_wall_s=1.2, min_genes=8)
    records.append({
        "method": "pseudotime_de (B=100, fixed pt)",
        "category": "Trajectory NB-GAM",
        "sscm_c11_ms": round(t_sscm_ptde_fixed * 1e3, 2),
        "baseline_extrap_s": round(extrap_gam_s, 3),
        "baseline_measured_s": round(meas_s, 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_gam_s / t_sscm_ptde_fixed, 1),
        "agreement_r": round(float(np.corrcoef(res_ptde_fixed.table["stat"].iloc[:done_g], ref_vals)[0, 1]), 5),
    })

    # Verify agreement of SSCM PCA-reinferred PseudotimeDE against reference score evaluated on inferred t_obs
    t_pca_obs = res_ptde_pca.extra["t_obs"]
    gam_pca_ref = tradeseq_gam(X_sscm[:, :4], t_pca_obs, n_knots=n_knots, n_threads=2)
    B_pca0 = gam_pca_ref.extra["B_cell"][:, 1:n_knots]
    B_pca0 = B_pca0 - (s_off @ B_pca0) / s_off.sum()
    ref_pca_stats = np.array([
        float(
            (B_pca0.T @ X_csc[:, g].toarray().ravel())
            @ np.linalg.solve(
                (B_pca0.T * (((X_csc[:, g].sum() + 0.1) / s_off.sum()) * s_off + 0.3 * (((X_csc[:, g].sum() + 0.1) / s_off.sum()) * s_off) ** 2)) @ B_pca0
                + 0.05 * np.eye(n_knots - 1),
                B_pca0.T @ X_csc[:, g].toarray().ravel(),
            )
        )
        for g in range(done_g)
    ])
    extrap_ptde_pca_total_s = extrap_csr_pca_s + extrap_gam_s
    records.append({
        "method": "pseudotime_de (B=100, SSCM PCA re-inference)",
        "category": "Trajectory NB-GAM",
        "sscm_c11_ms": round(t_sscm_ptde_pca * 1e3, 2),
        "baseline_extrap_s": round(extrap_ptde_pca_total_s, 3),
        "baseline_measured_s": round(meas_s + (extrap_csr_pca_s * n_pca_done / (B_sub + 1)), 3),
        "baseline_genes_run": done_g,
        "speedup_x": round(extrap_ptde_pca_total_s / t_sscm_ptde_pca, 1),
        "agreement_r": round(float(np.corrcoef(res_ptde_pca.table["stat"].iloc[:done_g], ref_pca_stats)[0, 1]), 5),
    })

    total_wall_s = time.perf_counter() - t_total0
    payload = {
        "benchmark": "Stream 1 — Cell-Level NB-GLMM, Hurdle (MAST), and Trajectory NB-GAM DE",
        "platform": f"{platform.system()} {platform.machine()} ({platform.processor() or 'arm64'})",
        "n_threads": n_threads,
        "dataset": {
            "n_obs": N,
            "n_vars": G,
            "nnz": nnz,
            "density_pct": round(density_pct, 2),
            "frac_nz_eq1_pct": round(frac_eq1_pct, 2),
            "frac_nz_lt64_pct": round(frac_lt64_pct, 3),
            "n_donors": D,
            "n_lineages": 2,
            "n_subsamples": B_sub,
            "sscm_store_mb": round(sscm_mb, 3),
            "csr_plus_norm_csc_mb": round(scipy_two_state_mb, 3),
            "memory_compression_x": round(scipy_two_state_mb / sscm_mb, 2),
        },
        "total_benchmark_wall_s": round(total_wall_s, 2),
        "results": records,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Stream 1 Benchmark Report: Multi-Donor NB-GLMM, Two-Part Hurdle (`MAST`), & Trajectory NB-GAMs",
        "",
        f"- **Dataset:** `N = {N:,}` cells $\\times$ `G = {G:,}` genes (`{nnz:,}` nnz, `{density_pct:.2f}%` density, "
        f"`{frac_eq1_pct:.1f}%` `count == 1`, `{frac_lt64_pct:.2f}%` `< 64`)",
        f"- **Design:** `{D}` donors (`375` cells/donor), `2` bifurcating lineages (`K = {n_knots}` B-splines), "
        f"`B = {B_sub}` `80%`-cell subsamples, `{n_threads}` CPU threads (`Accelerate` BLAS + C11 `pthread`)",
        f"- **Two-State Memory Footprint (`raw` + `log1p` normalized + `I(X > 0)`):** **`{sscm_mb:.3f} MB`** (`1` SSCM `Store`) "
        f"vs **`{scipy_two_state_mb:.3f} MB`** (`CSR + normalized CSC`) — **`{scipy_two_state_mb / sscm_mb:.1f}x` smaller**",
        f"- **Total Benchmark Suite Wall Time:** `{total_wall_s:.2f} s`",
        "",
        "## End-to-End Runtime & Speedup Summary",
        "",
        "| Method | Category | SSCM + C11 (`2,000` genes) | Per-Gene SciPy/Python Baseline (Extrapolated) | Baseline Genes Timed | Speedup | Numerical Agreement (`r`) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        sscm_str = (
            f"**`{r['sscm_c11_ms']:.1f} ms`**"
            if r["sscm_c11_ms"] < 1000.0
            else f"**`{r['sscm_c11_ms'] / 1000.0:.3f} s`**"
        )
        md_lines.append(
            f"| `{r['method']}` | {r['category']} | {sscm_str} | `{r['baseline_extrap_s']:.2f} s` "
            f"(`{r['baseline_measured_s']:.2f} s`) | `{r['baseline_genes_run']}/{G}` | "
            f"**`{r['speedup_x']:.1f}x`** | `{r['agreement_r']:.4f}` |"
        )
    md_lines.append("")
    MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
