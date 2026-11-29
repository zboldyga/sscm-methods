"""Two-part Hurdle regression (`MAST`, Finak et al. 2015) with Cellular Detection Rate & donor random effects.

Implements `mast_hurdle`:
- Fixed-effects mode (`random_effect=None`):
  1. Single-pass SSCM `vech(Z Z^T)` binary `rmatmul` producing $m_g$, Part 1's $S_g$, AND Part 2's exact
     $p \times p$ Gram matrices $G_g$ simultaneously (`0` re-reads of $X$!).
  2. Part 1 (`bayesglm`): Multi-threaded C11 batched Cauchy/Student-$t_1$-penalized logistic IRLS + Newton polish.
  3. Part 2 (Continuous $X > 0$ + Empirical Bayes Variance Shrinkage): Batched exact $p \times p$ Cholesky OLS +
     Smyth/Finak Inverse-Gamma Empirical Bayes residual variance moderation.
- Random-effects mode (`random_effect=<donor_col>`, `MAST` `method="glmer"`):
  Donor sufficient statistics via SSCM `group_reduce` + C11 Laplace binomial GLMM (Part 1) +
  exact Woodbury-collapsed REML linear mixed model (Part 2, $O(D p^2)$ per step with `0` re-reads of $X$!).
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import chdtrc, digamma, ndtri, polygamma, stdtr
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, bh_adjust
from .mixed_effects import _build_design_and_contrast, _prepare_sscm_count_input, _resolve_donor_codes


def _get_c_mod():
    return load_or_build_c_module("_c_glm_gam", "c_glm_gam.c")


def _fit_empirical_bayes_prior(sigma2_hat: np.ndarray, df_resid: np.ndarray) -> tuple[float, float]:
    """Estimate Finak et al. (2015) / Smyth (2004) Inverse-Gamma prior `(d0, s0_sq)` on `{sigma2_hat}`."""
    ok = np.isfinite(sigma2_hat) & (sigma2_hat > 1e-12) & (df_resid >= 1.0)
    if int(ok.sum()) < 5:
        med = float(np.nanmedian(sigma2_hat[ok])) if np.any(ok) else 1.0
        return 0.0, (med if np.isfinite(med) and med > 0.0 else 1.0)

    s2 = sigma2_hat[ok]
    nu = df_resid[ok]
    half_nu = 0.5 * nu
    e_g = np.log(s2) - digamma(half_nu) + np.log(half_nu)
    e_mean = float(np.mean(e_g))
    v_emp = float(np.var(e_g, ddof=1))
    v_exp = float(np.mean(polygamma(1, half_nu)))
    v_excess = v_emp - v_exp

    if v_excess <= 1e-7:
        return float("inf"), float(np.exp(e_mean))

    # Solve trigamma(d0 / 2) = v_excess via exact Newton steps on x = d0 / 2
    x = max(0.05, 0.5 + 1.0 / v_excess)
    for _ in range(8):
        f_val = float(polygamma(1, x)) - v_excess
        fp_val = float(polygamma(2, x))
        if abs(fp_val) < 1e-15:
            break
        dx = f_val / fp_val
        x = max(0.02, min(1e5, x - dx))
        if abs(dx) < 1e-9 * x:
            break

    d0 = 2.0 * x
    s0_sq = float(np.exp(e_mean + float(digamma(x)) - np.log(x)))
    return d0, s0_sq


def _pval_to_chi2_df1(pvals: np.ndarray) -> np.ndarray:
    """Convert two-sided p-values in `(0, 1]` to exact 1-df chi-square statistics without `1 - p` cancellation."""
    p_clipped = np.clip(pvals, 1e-300, 1.0)
    z = -ndtri(0.5 * p_clipped)
    return np.where(pvals >= 1.0, 0.0, z * z)


def eval_woodbury_reml_single(
    G_mat: np.ndarray,
    b_vec: np.ndarray,
    q_val: float,
    m_tot: float,
    m_d: np.ndarray,
    y_d: np.ndarray,
    c_dp: np.ndarray,
    rho: float,
    contrast_col: int = 1,
) -> tuple[float, float, float, float]:
    """Evaluate exact Woodbury-collapsed profiled REML `(loglik, sigma2, inv_cc, df_satt)` at `rho >= 0`."""
    c_mod = _get_c_mod()
    return c_mod.mast_part2_woodbury_reml_eval(
        np.ascontiguousarray(G_mat, dtype=np.float64),
        np.ascontiguousarray(b_vec, dtype=np.float64),
        float(q_val),
        float(m_tot),
        np.ascontiguousarray(m_d, dtype=np.float64),
        np.ascontiguousarray(y_d, dtype=np.float64),
        np.ascontiguousarray(c_dp, dtype=np.float64),
        float(rho),
        int(contrast_col),
    )


def mast_hurdle(
    data: Any,
    design_or_obs: Any = None,
    *,
    contrast: Any,
    covariates: Sequence[str] | None = None,
    include_cdr: bool = True,
    random_effect: str | Sequence[Any] | np.ndarray | None = None,
    eb_shrinkage: bool = True,
    prior_scale: float = 2.5,
    layer: str | None = None,
    n_threads: int = 8,
) -> DEResult:
    """Finak et al. (2015) `MAST` two-part Hurdle model on SSCM (fixed-effects `zlm` & mixed-effects `glmer`)."""
    t0 = time.perf_counter()
    nt = max(1, int(n_threads))
    c_mod = _get_c_mod()

    with sscm.num_threads(nt):
        pm: PreparedMatrix = _prepare_sscm_count_input(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars

        Z_base, c_col = _build_design_and_contrast(
            pm, design_or_obs, contrast, covariates, center_covariates=False
        )
        if include_cdr:
            cdr_centered = pm.cdr - float(np.mean(pm.cdr))
            Z = np.ascontiguousarray(np.column_stack([Z_base, cdr_centered]), dtype=np.float64)
        else:
            Z = np.ascontiguousarray(Z_base, dtype=np.float64)

        p = Z.shape[1]
        if p > 64:
            raise ValueError(f"Design matrix has {p} columns (maximum supported is 64)")

        prior_scales = np.full(p, float(prior_scale), dtype=np.float64)
        prior_scales[0] = 4.0 * float(prior_scale)  # Gelman intercept Cauchy scale (= 10.0 when prior_scale=2.5)

        tri_i, tri_j = np.triu_indices(p)
        U_vech = np.ascontiguousarray(Z[:, tri_i] * Z[:, tri_j], dtype=np.float64)

        # 1-Pass binary vech rmatmul -> m_g, Part 1 S_g (cols 0..p-1), AND Part 2 p x p Gram matrices G_g!
        X_ind = (pm.X_raw > 0).astype(np.float64)
        G_packed = np.ascontiguousarray(np.asarray(X_ind.T @ U_vech, dtype=np.float64))
        S_part1 = np.ascontiguousarray(G_packed[:, :p], dtype=np.float64)
        m_counts = G_packed[:, 0].copy()

        # Pass 2 on lazy TIER_FAST_LUT16 X_norm -> Part 2 RHS & column sum of squares
        B_rhs = np.ascontiguousarray(np.asarray(pm.X_norm.T @ Z, dtype=np.float64))
        q_sumsq = np.ascontiguousarray(pm.X_norm.reduce(col_sumsq=True)["col_sumsq"], dtype=np.float64)

        extra: dict[str, Any] = {
            "design_matrix": Z,
            "contrast_index": c_col,
            "prior_scales": prior_scales,
            "m_pos": m_counts,
            "random_effect": random_effect is not None,
        }

        if random_effect is None:
            # ---------------- Fixed-Effects Mode (`zlm` `bayesglm` + EB Continuous OLS) ----------------
            gamma_full = np.empty((G, p), dtype=np.float64)
            se_disc_full = np.empty((G, p), dtype=np.float64)
            ll_disc_full = np.empty(G, dtype=np.float64)
            ll_disc_null = np.empty(G, dtype=np.float64)

            c_mod.mast_part1_bayesglm_batch(
                Z, U_vech, S_part1, prior_scales,
                gamma_full, se_disc_full, ll_disc_full, ll_disc_null,
                c_col, 16, 1e-11, nt,
            )

            stat_disc = np.maximum(0.0, 2.0 * (ll_disc_full - ll_disc_null))
            # Constant all-0 or all-N genes have zero discrete information
            informative_disc = (m_counts > 0.0) & (m_counts < float(N))
            stat_disc = np.where(informative_disc, stat_disc, 0.0)
            pval_disc = np.where(informative_disc, chdtrc(1.0, stat_disc), 1.0)
            coef_disc = gamma_full[:, c_col].copy()

            beta_full = np.zeros((G, p), dtype=np.float64)
            inv_cc = np.full(G, np.nan, dtype=np.float64)
            rss_full = np.zeros(G, dtype=np.float64)
            rss_null = np.zeros(G, dtype=np.float64)
            valid_i8 = np.zeros(G, dtype=np.int8)

            c_mod.mast_part2_ols_batch(
                G_packed, B_rhs, q_sumsq,
                beta_full, inv_cc, rss_full, rss_null, valid_i8,
                p, c_col, nt,
            )
            valid_c = valid_i8.astype(bool)
            nu_resid = np.where(valid_c, m_counts - float(p), 0.0)
            sigma2_mle = np.full(G, np.nan, dtype=np.float64)
            sigma2_mle[valid_c] = rss_full[valid_c] / nu_resid[valid_c]

            if eb_shrinkage:
                d0, s0_sq = _fit_empirical_bayes_prior(sigma2_mle, nu_resid)
                if np.isinf(d0):
                    sigma2_post = np.where(valid_c, s0_sq, np.nan)
                    nu_post = np.where(valid_c, 1e6, 0.0)
                else:
                    sigma2_post = np.where(
                        valid_c, (d0 * s0_sq + rss_full) / np.maximum(d0 + nu_resid, 1e-12), np.nan
                    )
                    nu_post = np.where(valid_c, d0 + nu_resid, 0.0)
            else:
                d0, s0_sq = 0.0, float("nan")
                sigma2_post = sigma2_mle.copy()
                nu_post = nu_resid.copy()

            # Safeguard exact-zero-residual constant positive expression
            sigma2_eff = np.maximum(sigma2_post, 1e-12)
            se_cont = np.where(valid_c, np.sqrt(sigma2_eff * inv_cc), np.nan)
            coef_cont = np.where(valid_c, beta_full[:, c_col], np.nan)

            pval_cont = np.full(G, np.nan, dtype=np.float64)
            t_cont = np.zeros(G, dtype=np.float64)
            t_cont[valid_c] = coef_cont[valid_c] / se_cont[valid_c]
            pval_cont[valid_c] = np.clip(2.0 * stdtr(nu_post[valid_c], -np.abs(t_cont[valid_c])), 0.0, 1.0)

            stat_cont = np.where(valid_c, _pval_to_chi2_df1(np.where(valid_c, pval_cont, 1.0)), 0.0)

            extra.update({
                "gamma_full": gamma_full,
                "beta_full": beta_full,
                "se_discrete_full": se_disc_full,
                "se_continuous": se_cont,
                "ll_discrete_full": ll_disc_full,
                "ll_discrete_null": ll_disc_null,
                "rss_full": rss_full,
                "rss_null": rss_null,
                "df_prior": d0,
                "var_prior": s0_sq,
                "sigma2_mle": sigma2_mle,
                "sigma2_post": sigma2_post,
            })

        else:
            # ---------------- Random-Effects Mode (`MAST` `method="glmer"`) ----------------
            donor_codes, D = _resolve_donor_codes(pm, design_or_obs, random_effect)
            if D < 2:
                raise ValueError(f"random_effect requires at least 2 donors/groups, got D={D}")

            donor_perm = np.argsort(donor_codes, kind="mergesort").astype(np.int64)
            donor_counts = np.bincount(donor_codes, minlength=D).astype(np.int32)
            donor_cuts = np.zeros(D + 1, dtype=np.int32)
            np.cumsum(donor_counts, dtype=np.int32, out=donor_cuts[1:])
            Z_sorted = np.ascontiguousarray(Z[donor_perm], dtype=np.float64)

            # Collapse donor sufficient stats via SSCM `group_reduce` (`0` re-reads of X in REML/Laplace!)
            m_dg = pm.X_raw.group_reduce(donor_codes, D, nnz=True, sum=False, sumsq=False)["nnz"]  # [D, G]
            y_dg = pm.X_norm.group_reduce(donor_codes, D, nnz=False, sum=True, sumsq=False)["sum"]  # [D, G]
            m_gd = np.ascontiguousarray(m_dg.T, dtype=np.float64)  # [G, D]
            y_gd = np.ascontiguousarray(y_dg.T, dtype=np.float64)  # [G, D]

            c_gdp = np.empty((G, D, p), dtype=np.float64)
            c_gdp[:, :, 0] = m_gd
            for j in range(1, p):
                cj_dg = (X_ind * Z[:, j][:, None]).group_reduce(
                    donor_codes, D, nnz=False, sum=True, sumsq=False
                )["sum"]
                c_gdp[:, :, j] = cj_dg.T
            c_gdp = np.ascontiguousarray(c_gdp, dtype=np.float64)

            # Part 1: C11 Laplace Binomial GLMM
            gamma_full = np.empty((G, p), dtype=np.float64)
            se_disc_full = np.empty((G, p), dtype=np.float64)
            tau2_disc = np.empty(G, dtype=np.float64)
            df_disc = np.empty(G, dtype=np.float64)

            c_mod.mast_part1_glmer_batch(
                Z_sorted, donor_cuts, S_part1, m_gd, prior_scales,
                gamma_full, se_disc_full, tau2_disc, df_disc,
                D, p, c_col, nt,
            )

            informative_disc = (m_counts > 0.0) & (m_counts < float(N)) & (se_disc_full[:, c_col] > 0.0)
            coef_disc = gamma_full[:, c_col].copy()
            t_disc = np.where(informative_disc, coef_disc / np.maximum(se_disc_full[:, c_col], 1e-15), 0.0)
            pval_disc = np.where(informative_disc, np.clip(2.0 * stdtr(df_disc, -np.abs(t_disc)), 0.0, 1.0), 1.0)
            stat_disc = np.where(informative_disc, _pval_to_chi2_df1(pval_disc), 0.0)

            # Part 2: Exact Woodbury-Collapsed REML Linear Mixed Model
            beta_full = np.zeros((G, p), dtype=np.float64)
            sigma2_reml = np.full(G, np.nan, dtype=np.float64)
            rho_reml = np.zeros(G, dtype=np.float64)
            inv_cc = np.full(G, np.nan, dtype=np.float64)
            df_cont = np.full(G, np.nan, dtype=np.float64)
            reml_ll = np.full(G, np.nan, dtype=np.float64)
            valid_i8 = np.zeros(G, dtype=np.int8)

            c_mod.mast_part2_woodbury_reml_batch(
                G_packed, B_rhs, q_sumsq, m_gd, y_gd, c_gdp,
                beta_full, sigma2_reml, rho_reml, inv_cc, df_cont, reml_ll, valid_i8,
                D, p, c_col, nt,
            )
            valid_c = valid_i8.astype(bool) & np.isfinite(inv_cc) & (inv_cc > 0.0)
            nu_resid = np.where(valid_c, m_counts - float(p), 0.0)

            if eb_shrinkage:
                d0, s0_sq = _fit_empirical_bayes_prior(sigma2_reml, nu_resid)
                if np.isinf(d0):
                    sigma2_post = np.where(valid_c, s0_sq, np.nan)
                    df_post = df_cont.copy()
                else:
                    sigma2_post = np.where(
                        valid_c,
                        (d0 * s0_sq + nu_resid * sigma2_reml) / np.maximum(d0 + nu_resid, 1e-12),
                        np.nan,
                    )
                    df_post = np.where(valid_c, df_cont + d0 * (df_cont / np.maximum(nu_resid, 1.0)), np.nan)
            else:
                d0, s0_sq = 0.0, float("nan")
                sigma2_post = sigma2_reml.copy()
                df_post = df_cont.copy()

            se_cont = np.where(valid_c, np.sqrt(np.maximum(sigma2_post, 1e-12) * inv_cc), np.nan)
            coef_cont = np.where(valid_c, beta_full[:, c_col], np.nan)
            pval_cont = np.full(G, np.nan, dtype=np.float64)
            t_cont = np.zeros(G, dtype=np.float64)
            t_cont[valid_c] = coef_cont[valid_c] / se_cont[valid_c]
            pval_cont[valid_c] = np.clip(2.0 * stdtr(df_post[valid_c], -np.abs(t_cont[valid_c])), 0.0, 1.0)
            stat_cont = np.where(valid_c, _pval_to_chi2_df1(np.where(valid_c, pval_cont, 1.0)), 0.0)

            extra.update({
                "n_donors": D,
                "gamma_full": gamma_full,
                "beta_full": beta_full,
                "se_discrete_full": se_disc_full,
                "se_continuous": se_cont,
                "tau2_discrete": tau2_disc,
                "sigma2_reml": sigma2_reml,
                "sigma2_post": sigma2_post,
                "rho_reml": rho_reml,
                "reml_loglik": reml_ll,
                "df_prior": d0,
                "var_prior": s0_sq,
                "m_gd": m_gd,
                "y_gd": y_gd,
                "c_gdp": c_gdp,
            })

        # Combined Hurdle test:
        #   - df = 2 when both discrete & continuous parts are estimable
        #   - df = 1 when only discrete (0 < nnz <= p) OR only continuous (nnz == N) is estimable
        #   - df = 0 (pval = 1.0) when neither part is estimable (e.g. nnz == 0)
        coef_disc = np.where(informative_disc, coef_disc, 0.0)
        both_valid = informative_disc & valid_c
        only_disc = informative_disc & (~valid_c)
        only_cont = (~informative_disc) & valid_c

        df_hurdle = np.zeros(G, dtype=np.int32)
        df_hurdle[both_valid] = 2
        df_hurdle[only_disc | only_cont] = 1

        stat_combined = np.zeros(G, dtype=np.float64)
        stat_combined[both_valid] = stat_disc[both_valid] + stat_cont[both_valid]
        stat_combined[only_disc] = stat_disc[only_disc]
        stat_combined[only_cont] = stat_cont[only_cont]

        pval_combined = np.ones(G, dtype=np.float64)
        if np.any(both_valid):
            pval_combined[both_valid] = chdtrc(2.0, stat_combined[both_valid])
        if np.any(only_disc):
            pval_combined[only_disc] = pval_disc[only_disc]
        if np.any(only_cont):
            pval_combined[only_cont] = pval_cont[only_cont]
        pval_combined = np.clip(pval_combined, 0.0, 1.0)
        padj = bh_adjust(pval_combined)
        extra["df_hurdle"] = df_hurdle

        # Exact Two-Part Hurdle expected log2FC (`log2(E[C | stim] / E[C | ctrl])` at mean of non-contrast covariates):
        # Since `X_norm = ln(1 + C)` (natural log), under `P(C > 0 | z) = pi(z)` and `ln(1 + C) | C > 0 ~ N(mu(z), v_g)`:
        # `E[C | z] = pi(z) * expm1(mu(z) + 0.5 * v_g)`.
        z_ref = Z.mean(axis=0)
        z_ref[0] = 1.0
        z_ref[c_col] = 0.0
        z_alt = z_ref.copy()
        z_alt[c_col] = 1.0

        eta_d0 = np.clip(gamma_full @ z_ref, -30.0, 30.0)
        eta_d1 = np.clip(gamma_full @ z_alt, -30.0, 30.0)
        pi_0 = 1.0 / (1.0 + np.exp(-eta_d0))
        pi_1 = 1.0 / (1.0 + np.exp(-eta_d1))

        if random_effect is None:
            var_pos = np.where(valid_c & np.isfinite(sigma2_mle), np.maximum(sigma2_mle, 0.0), 0.0)
        else:
            var_pos = np.where(
                valid_c & np.isfinite(sigma2_reml),
                np.maximum(sigma2_reml * (1.0 + np.maximum(rho_reml, 0.0)), 0.0),
                0.0,
            )

        mu_0 = beta_full @ z_ref
        mu_1 = beta_full @ z_alt
        c_pos_0 = np.expm1(np.clip(mu_0 + 0.5 * var_pos, 1e-6, 30.0))
        c_pos_1 = np.expm1(np.clip(mu_1 + 0.5 * var_pos, 1e-6, 30.0))

        log2fc = np.zeros(G, dtype=np.float64)
        log2_pi_ratio = (np.log(np.maximum(pi_1, 1e-300)) - np.log(np.maximum(pi_0, 1e-300))) / np.log(2.0)
        if np.any(valid_c):
            # When ~informative_disc (e.g. nnz == N), pi_1 == pi_0 so log2_pi_ratio == 0 cleanly
            pi_term = np.where(informative_disc, log2_pi_ratio, 0.0)
            pos_term = np.log2(np.maximum(c_pos_1, 1e-300) / np.maximum(c_pos_0, 1e-300))
            log2fc[valid_c] = (pi_term + pos_term)[valid_c]
        if np.any(only_disc):
            log2fc[only_disc] = log2_pi_ratio[only_disc]

        extra["hurdle_expected_diff_log2"] = np.where(
            valid_c, (pi_1 * np.maximum(mu_1, 0.0) - pi_0 * np.maximum(mu_0, 0.0)) / np.log(2.0), 0.0
        )

        table = pd.DataFrame({
            "gene": pm.var_names,
            "log2fc": log2fc,
            "coef_discrete": coef_disc,
            "coef_continuous": coef_cont,
            "pval_discrete": pval_disc,
            "pval_continuous": pval_cont,
            "stat": stat_combined,
            "pval": pval_combined,
            "padj": padj,
        })

    runtime_s = time.perf_counter() - t0
    return DEResult(
        method="mast_hurdle",
        table=table,
        runtime_s=runtime_s,
        extra=extra,
    )


__all__ = ["mast_hurdle", "eval_woodbury_reml_single"]
