"""Deep Generative Bayesian Differential Expression (`scVI` / `lvm-DE`).

Implements Lopez et al. (2018) *Nature Methods* + Boyeau et al. (2023) *PNAS* Negative-Binomial
`CountVAE` empirical-Bayes posterior DE natively in C11 + Apple Accelerate `cblas_sgemm` (AMX) +
sparse `<64` `lgamma`/`digamma` + `AdamW` without requiring PyTorch at runtime.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import DEResult, PreparedMatrix, prepare_matrix


def _get_c_mod():
    return load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")


def _unwrap_sscm_to_raw(X: sscm.SSCMMatrix) -> sscm.SSCMMatrix:
    """Recover zero-copy raw `int32` count `SSCMMatrix` view from any lazy/multi/transposed `SSCMMatrix`."""
    if X.is_raw and X.dtype == np.dtype(np.int32):
        return X
    raw_pipe = sscm.SSCMMatrix(X._store, dtype=np.int32)._pipe
    if X._multi is not None:
        m = X._multi
        r_idx = np.empty(len(m.pipe_of_row), dtype=np.int64)
        for st_r, out_r in zip(m.formula_store_rows, m.formula_out_rows, strict=False):
            r_idx[out_r] = st_r
        r_idx.setflags(write=False)
    else:
        r_idx = X._row_idx
    return sscm.SSCMMatrix._from_parts(
        X._store,
        raw_pipe,
        row_idx=r_idx,
        col_idx=X._col_idx,
        transposed=X._T,
    )


def _prepare_count_matrix(data: Any, *, layer: str | None = None) -> PreparedMatrix:
    """Wrap `prepare_matrix` while unwrapping lazy `SSCMMatrix` views and re-orienting transposed views."""
    if isinstance(data, sscm.SSCMMatrix) and (not data.is_raw or data.dtype != np.dtype(np.int32)):
        data = _unwrap_sscm_to_raw(data)
    pm = prepare_matrix(data, layer=layer)
    need_rebuild = False
    X_raw = pm.X_raw
    if not X_raw.is_raw or X_raw.dtype != np.dtype(np.int32):
        X_raw = _unwrap_sscm_to_raw(X_raw)
        need_rebuild = True
    if X_raw._T:
        try:
            X_raw = sscm.SSCMMatrix(X_raw.tocsr(), dtype=np.int32)
            need_rebuild = True
        except sscm.MemoryLimitError:
            pass
    if need_rebuild:
        pm2 = prepare_matrix(X_raw, target_sum=pm.target_sum)
        pm2.obs = pm.obs
        pm2.obs_names = pm.obs_names
        pm2.var_names = pm.var_names
        return pm2
    return pm


def _sort_levels(vals: Any) -> list[Any]:
    try:
        return sorted(vals)
    except TypeError:
        return sorted(vals, key=lambda x: str(x))


def _extract_obs_vec(val: Any, pm: PreparedMatrix, name: str) -> np.ndarray:
    if isinstance(val, str):
        if pm.obs is None or val not in pm.obs.columns:
            raise ValueError(f"{name} column {val!r} not found in data.obs")
        arr = np.asarray(pm.obs[val])
    else:
        arr = np.asarray(val)
    if arr.ndim != 1 or len(arr) != pm.n_obs:
        raise ValueError(f"{name} must be a 1D vector of length n_obs={pm.n_obs}, got shape={arr.shape}")
    return arr


def _init_scvi_params(
    G: int,
    H: int,
    d: int,
    K_batch: int,
    gene_sums: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initialize flat `float32` parameter vector matching `scvi_init_layout` in `c_perturb_nhood.c`."""
    C = _get_c_mod()
    n_params = int(C.scvi_param_count(G, H, d, K_batch))
    params = np.zeros(n_params, dtype=np.float32)

    D_enc = G + K_batch
    D_dec1 = d + K_batch
    D_dec2 = H + K_batch

    cur = 0
    # W1 [D_enc, H]
    sz = D_enc * H
    params[cur : cur + sz] = rng.normal(0.0, np.sqrt(2.0 / max(D_enc, 1)), size=sz).astype(np.float32)
    cur += sz
    # b1 [H] = 0
    cur += H
    # ln1_g [H] = 1, ln1_b [H] = 0
    params[cur : cur + H] = 1.0
    cur += 2 * H
    # W2 [H, 2*d]
    sz = H * (2 * d)
    params[cur : cur + sz] = rng.normal(0.0, 0.25 / np.sqrt(max(H, 1)), size=sz).astype(np.float32)
    cur += sz
    # b2 [2*d]: mu=0, logvar=-2.0
    params[cur + d : cur + 2 * d] = -2.0
    cur += 2 * d
    # W3 [D_dec1, H]
    sz = D_dec1 * H
    params[cur : cur + sz] = rng.normal(0.0, np.sqrt(2.0 / max(D_dec1, 1)), size=sz).astype(np.float32)
    cur += sz
    # b3 [H] = 0
    cur += H
    # ln2_g [H] = 1, ln2_b [H] = 0
    params[cur : cur + H] = 1.0
    cur += 2 * H
    # W4 [D_dec2, G]: hidden -> logits init, batch skip -> 0
    w4 = np.zeros((D_dec2, G), dtype=np.float32)
    w4[:H, :] = rng.normal(0.0, 0.25 / np.sqrt(max(H, 1)), size=(H, G)).astype(np.float32)
    sz = D_dec2 * G
    params[cur : cur + sz] = w4.ravel()
    cur += sz
    # b4 [G]: partial warm-start toward empirical log gene frequencies
    freq = (np.asarray(gene_sums, dtype=np.float64) + 1.0)
    freq /= freq.sum()
    log_freq = np.log(freq)
    log_freq -= log_freq.mean()
    params[cur : cur + G] = (0.5 * log_freq).astype(np.float32)
    cur += G
    # log_theta [G] = 1.0 (theta ~ 2.72)
    params[cur : cur + G] = 1.0
    cur += G
    assert cur == n_params
    return np.ascontiguousarray(params, dtype=np.float32)


def _format_posterior_table(
    var_names: np.ndarray,
    lfc_mean: np.ndarray,
    lfc_sd: np.ndarray,
    prob_de: np.ndarray,
    prob_up: np.ndarray,
    *,
    n_mc_samples: int,
    fdr_target: float,
    group1_label: Any = None,
    group2_label: Any = None,
) -> pd.DataFrame:
    G = len(var_names)
    eps_bf = 0.5 / float(max(n_mc_samples, 1))
    lfdr = np.clip(1.0 - prob_de, 0.0, 1.0)

    # Boyeau et al. (2023) posterior expected False Discovery Proportion (PEFP) q-values,
    # requiring posterior evidence prob_de > 0.5 (Bayes factor > 0) so null genes never piggyback
    # on a pool of certainty-1.0 DE genes!
    order = np.lexsort((-np.abs(lfc_mean), lfdr))
    pefp_sorted = np.cumsum(lfdr[order]) / np.arange(1, G + 1, dtype=np.float64)
    pefp = np.empty(G, dtype=np.float64)
    pefp[order] = np.clip(pefp_sorted, 0.0, 1.0)
    pefp = np.where(prob_de > 0.5, pefp, np.maximum(pefp, lfdr))

    is_de = (pefp <= float(fdr_target)) & (prob_de > 0.5)
    bayes_factor = np.log((prob_de + eps_bf) / (lfdr + eps_bf))
    stat = lfc_mean / np.maximum(lfc_sd, 1e-6)
    pval = np.clip(lfdr, eps_bf, 1.0)

    cols: dict[str, Any] = {}
    if group1_label is not None:
        cols["group1"] = np.full(G, group1_label, dtype=object)
    if group2_label is not None:
        cols["group2"] = np.full(G, group2_label, dtype=object)
    cols.update({
        "gene": var_names,
        "log2fc": lfc_mean,
        "lfc_std": lfc_sd,
        "stat": stat,
        "pval": pval,
        "padj": pefp,
        "prob_de": prob_de,
        "prob_up": prob_up,
        "bayes_factor": bayes_factor,
        "is_de": is_de,
    })
    return pd.DataFrame(cols)


def scvi_de(
    data: Any,
    groups: Any,
    *,
    group1: Any = None,
    group2: Any = None,
    batch_ids: Any = None,
    n_hvg: int | None = None,
    n_latent: int = 12,
    n_hidden: int = 128,
    n_epochs: int = 35,
    batch_size: int = 256,
    lr: float = 3e-3,
    n_mc_samples: int = 1000,
    delta: float = 0.25,
    fdr_target: float = 0.05,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> DEResult:
    """Run Lopez et al. (2018) + Boyeau et al. (2023) `scVI` (`lvm-DE`) Bayesian CountVAE DE.

    Stage 1 trains a Negative-Binomial `CountVAE` (`Linear -> LayerNorm -> ReLU -> (mu_z, logvar_z)`
    encoder + batch-conditioned `Softmax` rate decoder) via Apple Accelerate `cblas_sgemm` + `AdamW`.
    Stage 2 performs counterfactual batch-marginalized Monte Carlo posterior LFC sampling and
    controls posterior expected False Discovery Proportion (`PEFP <= fdr_target`).
    """
    t0 = time.perf_counter()
    if n_epochs < 1:
        raise ValueError(f"n_epochs must be >= 1, got {n_epochs}")
    if n_mc_samples < 10:
        raise ValueError(f"n_mc_samples must be >= 10, got {n_mc_samples}")

    prev_nt = sscm.get_num_threads()
    sscm.set_num_threads(max(1, int(n_threads)))
    try:
        pm = _prepare_count_matrix(data, layer=layer)
        N, G_all = pm.n_obs, pm.n_vars
        groups_arr = _extract_obs_vec(groups, pm, "groups")

        if batch_ids is not None:
            batch_raw = _extract_obs_vec(batch_ids, pm, "batch_ids")
            uniq_batches, batch_codes = np.unique(np.asarray(batch_raw, dtype=object), return_inverse=True)
            batch_i32 = np.ascontiguousarray(batch_codes, dtype=np.int32)
            K_batch = len(uniq_batches)
        else:
            batch_i32 = np.zeros(N, dtype=np.int32)
            K_batch = 0

        # Optional HVG selection directly on lazy SSCM X_norm (0 B dense allocation!)
        if n_hvg is not None and 0 < int(n_hvg) < G_all:
            k_hvg = int(n_hvg)
            _, v_norm = pm.X_norm.mean_var(axis=0, correction=0)
            v_score = np.asarray(v_norm, dtype=np.float64).ravel()
            hvg_idx = np.sort(np.argpartition(-v_score, kth=k_hvg - 1)[:k_hvg]).astype(np.int64)
            X_train = pm.X_raw[:, hvg_idx]
            var_names_train = pm.var_names[hvg_idx]
            lib_train = np.ascontiguousarray(X_train.sum(axis=1), dtype=np.float32).reshape(-1)
        else:
            hvg_idx = None
            X_train = pm.X_raw
            var_names_train = pm.var_names
            lib_train = np.ascontiguousarray(pm.lib_sizes, dtype=np.float32)

        G_tr = int(X_train.shape[1])
        H_eff = max(8, int(n_hidden))
        d_eff = max(2, int(n_latent))
        # Ensure at least ~10 gradient steps per epoch on small datasets while honoring batch_size on large N
        bs_eff = max(16, min(int(batch_size), max(32, N // 10)))

        # Extract canonical CSR arrays via SSCM C multi-threaded decoder
        ip_raw, idx_raw, dat_raw = X_train._tocsr_raw(indptr_i64=True)
        indptr = np.ascontiguousarray(ip_raw, dtype=np.int64)
        indices = np.ascontiguousarray(idx_raw, dtype=np.int32)
        vals = np.ascontiguousarray(dat_raw, dtype=np.int32)

        gene_sums = np.asarray(X_train.sum(axis=0), dtype=np.float64).ravel()
        rng = np.random.default_rng(seed)
        params = _init_scvi_params(G_tr, H_eff, d_eff, K_batch, gene_sums, rng)

        mu_z = np.zeros((N, d_eff), dtype=np.float32)
        logvar_z = np.zeros((N, d_eff), dtype=np.float32)
        elbo_hist = np.zeros(int(n_epochs), dtype=np.float64)

        C = _get_c_mod()
        C.scvi_train_vae(
            N,
            G_tr,
            H_eff,
            d_eff,
            K_batch,
            int(n_epochs),
            bs_eff,
            float(lr),
            1e-4,
            indptr.ctypes.data,
            indices.ctypes.data,
            vals.ctypes.data,
            lib_train.ctypes.data,
            batch_i32.ctypes.data,
            params.ctypes.data,
            mu_z.ctypes.data,
            logvar_z.ctypes.data,
            elbo_hist.ctypes.data,
            int(seed),
        )

        # Stage 2: Counterfactual Empirical-Bayes Monte Carlo Posterior DE
        uniq_groups = _sort_levels(pd.unique(pd.Series(groups_arr)))
        if len(uniq_groups) < 2 and (group1 is None or group2 is None):
            raise ValueError(f"scvi_de requires at least 2 distinct groups, got {uniq_groups!r}")

        comparisons: list[tuple[Any, Any, np.ndarray, np.ndarray, bool]] = []
        if group1 is not None and group2 is not None:
            idx_A = np.flatnonzero(groups_arr == group1).astype(np.int32)
            idx_B = np.flatnonzero(groups_arr == group2).astype(np.int32)
            if len(idx_A) == 0 or len(idx_B) == 0:
                raise ValueError(f"Empty group in scvi_de: len({group1!r})={len(idx_A)}, len({group2!r})={len(idx_B)}")
            comparisons.append((group1, group2, idx_A, idx_B, False))
        elif group1 is not None and group2 is None:
            idx_A = np.flatnonzero(groups_arr == group1).astype(np.int32)
            idx_B = np.flatnonzero(groups_arr != group1).astype(np.int32)
            if len(idx_A) == 0 or len(idx_B) == 0:
                raise ValueError(f"Empty group1 or rest in scvi_de for group1={group1!r}")
            comparisons.append((group1, "rest", idx_A, idx_B, False))
        elif len(uniq_groups) == 2:
            # Standard 2-condition comparison: group1 = uniq_groups[1] vs group2 = uniq_groups[0]
            g0, g1 = uniq_groups[0], uniq_groups[1]
            idx_A = np.flatnonzero(groups_arr == g1).astype(np.int32)
            idx_B = np.flatnonzero(groups_arr == g0).astype(np.int32)
            comparisons.append((g1, g0, idx_A, idx_B, False))
        else:
            # Multi-cluster 1-vs-rest across every group!
            for gc in uniq_groups:
                idx_A = np.flatnonzero(groups_arr == gc).astype(np.int32)
                idx_B = np.flatnonzero(groups_arr != gc).astype(np.int32)
                if len(idx_A) > 0 and len(idx_B) > 0:
                    comparisons.append((gc, "rest", idx_A, idx_B, True))

        tables: list[pd.DataFrame] = []
        for c_idx, (gA_lbl, gB_lbl, idx_A, idx_B, include_grp_cols) in enumerate(comparisons):
            idx_A_c = np.ascontiguousarray(idx_A, dtype=np.int32)
            idx_B_c = np.ascontiguousarray(idx_B, dtype=np.int32)
            lfc_mean = np.zeros(G_tr, dtype=np.float64)
            lfc_sd = np.zeros(G_tr, dtype=np.float64)
            prob_de = np.zeros(G_tr, dtype=np.float64)
            prob_up = np.zeros(G_tr, dtype=np.float64)

            C.scvi_posterior_de(
                len(idx_A_c),
                len(idx_B_c),
                N,
                G_tr,
                H_eff,
                d_eff,
                K_batch,
                int(n_mc_samples),
                float(delta),
                idx_A_c.ctypes.data,
                idx_B_c.ctypes.data,
                batch_i32.ctypes.data,
                mu_z.ctypes.data,
                logvar_z.ctypes.data,
                params.ctypes.data,
                lfc_mean.ctypes.data,
                lfc_sd.ctypes.data,
                prob_de.ctypes.data,
                prob_up.ctypes.data,
                int(seed) + 101 * c_idx,
            )

            sub_df = _format_posterior_table(
                var_names_train,
                lfc_mean,
                lfc_sd,
                prob_de,
                prob_up,
                n_mc_samples=int(n_mc_samples),
                fdr_target=float(fdr_target),
                group1_label=gA_lbl if include_grp_cols else None,
                group2_label=gB_lbl if include_grp_cols else None,
            )
            tables.append(sub_df)

        full_df = tables[0] if len(tables) == 1 else pd.concat(tables, ignore_index=True)
        log_theta_fitted = params[-G_tr:].copy()

        return DEResult(
            method="scvi_de",
            table=full_df,
            runtime_s=time.perf_counter() - t0,
            extra={
                "elbo_history": elbo_hist,
                "latent_mu": mu_z,
                "latent_logvar": logvar_z,
                "theta": np.exp(np.clip(log_theta_fitted, -3.5, 6.0)),
                "n_batches": K_batch,
                "hvg_indices": hvg_idx,
                "comparisons": [(c[0], c[1]) for c in comparisons],
                "delta": float(delta),
                "fdr_target": float(fdr_target),
            },
        )
    finally:
        sscm.set_num_threads(prev_nt)
