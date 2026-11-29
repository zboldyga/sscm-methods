r"""Differentiable Concrete-Gate Spatial & Marker Panel Selection (`PERSIST`, Covert et al. 2023).

Implements `persist_panel` natively in C11 + Apple Accelerate `cblas_sgemm` (`_c_manifold_neural`)
over zero-copy SSCM binarized (`X_raw > 0`) and `log1p`-normalized (`X_norm`) views without full-matrix
densification or any PyTorch dependency:
- `PERSIST-classification` (`labels` provided): Cross-entropy cell-type head.
- `PERSIST-unsupervised` (`labels=None`): Two-head Hurdle reconstruction loss (BCE on presence logits
  + conditional MSE strictly on positive counts `Y_{bg} > 0`).
- Two-stage Concrete optimization:
  1. Stage 1 (`eliminate`): Stochastic Binary Concrete mask with $L_0$-like openness penalty pruning
     candidates down to `min(G, max(4 * n_genes, 128))`.
  2. Stage 2 (`select`): Exact $k = \text{n\_genes}$ Gumbel-Softmax Concrete selector matrix
     $M \in \Delta_{G_{\text{sub}}}^k$ with exponential temperature annealing, analytic backpropagation,
     and AdamW.
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import numpy as np
import pandas as pd
import sscm

from .._core.build_ext import load_or_build_c_module
from .._input import PanelResult, PreparedMatrix
from .manifold import (
    _decode_sscm_into,
    _prepare_sscm_panel_input,
    _resolve_candidate_indices,
    _validate_sscm_input,
)

_C = load_or_build_c_module("_c_manifold_neural", "c_manifold_neural.c")


def _resolve_labels(
    pm: PreparedMatrix,
    labels: Sequence[Any] | np.ndarray | pd.Series | str | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if labels is None:
        return None, None
    if isinstance(labels, str):
        if pm.obs is None or labels not in pm.obs.columns:
            raise ValueError(f"Label column {labels!r} not found in data.obs")
        raw = np.asarray(pm.obs[labels])
    else:
        raw = np.asarray(labels).reshape(-1)
    if raw.shape[0] != pm.n_obs:
        raise ValueError(f"labels length {raw.shape[0]} != n_obs {pm.n_obs}")
    classes, y_int = np.unique(raw, return_inverse=True)
    if len(classes) < 2:
        raise ValueError(f"Supervised PERSIST requires at least 2 distinct classes, got {len(classes)}")
    return np.ascontiguousarray(y_int, dtype=np.int32), classes


def _init_stage1_params(
    G_c: int,
    H: int,
    O_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_params = G_c + G_c * H + H + H * H + H + H * O_dim + O_dim
    params = np.zeros(n_params, dtype=np.float32)

    off = 0
    # alpha initialized at +0.5 (~62% initial gate openness)
    params[off : off + G_c] = 0.5
    off += G_c

    # He normal initialization for ReLU MLP layers
    params[off : off + G_c * H] = rng.normal(0.0, np.sqrt(2.0 / max(G_c * 0.25, 4.0)), size=G_c * H).astype(np.float32)
    off += G_c * H
    off += H  # b1 = 0

    params[off : off + H * H] = rng.normal(0.0, np.sqrt(2.0 / H), size=H * H).astype(np.float32)
    off += H * H
    off += H  # b2 = 0

    params[off : off + H * O_dim] = rng.normal(0.0, np.sqrt(1.0 / H), size=H * O_dim).astype(np.float32)

    m_state = np.zeros(n_params, dtype=np.float32)
    v_state = np.zeros(n_params, dtype=np.float32)
    scratch_len = n_params + G_c + G_c * H + 5 * 1 + 1  # resized for batch_size by caller
    _ = scratch_len
    return params, m_state, v_state, params[:G_c]


def _init_stage2_params(
    G_s: int,
    K: int,
    H: int,
    O_dim: int,
    alpha_sub: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_params = K * G_s + K * H + H + H * H + H + H * O_dim + O_dim
    params = np.zeros(n_params, dtype=np.float32)

    theta = params[: K * G_s].reshape(K, G_s)
    if alpha_sub is not None and len(alpha_sub) == G_s:
        a_std = float(np.std(alpha_sub))
        a_norm = (alpha_sub - float(np.mean(alpha_sub))) / max(a_std, 1e-3)
        theta[:] = 0.35 * a_norm[None, :].astype(np.float32)
    # Break slot symmetry cleanly across top candidates
    theta += rng.normal(0.0, 0.20, size=(K, G_s)).astype(np.float32)
    init_seeds = np.argsort(-(alpha_sub if alpha_sub is not None else np.zeros(G_s)))[:K]
    for s, j_seed in enumerate(init_seeds):
        theta[s, int(j_seed)] += 0.35

    off = K * G_s
    params[off : off + K * H] = rng.normal(0.0, np.sqrt(2.0 / max(K, 2)), size=K * H).astype(np.float32)
    off += K * H
    off += H  # b1 = 0
    params[off : off + H * H] = rng.normal(0.0, np.sqrt(2.0 / H), size=H * H).astype(np.float32)
    off += H * H
    off += H  # b2 = 0
    params[off : off + H * O_dim] = rng.normal(0.0, np.sqrt(1.0 / H), size=H * O_dim).astype(np.float32)

    m_state = np.zeros(n_params, dtype=np.float32)
    v_state = np.zeros(n_params, dtype=np.float32)
    return params, m_state, v_state, theta


def _extract_distinct_panel_from_theta(theta: np.ndarray, K: int, tau_final: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `K` strictly distinct gene indices from selector logits `theta [K, G_s]`, preserving slot alignment."""
    K_slots, G_s = theta.shape
    assert K == K_slots and K <= G_s
    th64 = theta.astype(np.float64)
    scaled = th64 / max(float(tau_final), 1e-3)
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)

    # Assign most confident slots first (breaking p=1.0 saturation ties by top1-top2 logit margin)
    slot_conf = probs.max(axis=1)
    if G_s >= 2:
        part = np.partition(th64, G_s - 2, axis=1)
        slot_margin = part[:, -1] - part[:, -2]
    else:
        slot_margin = th64[:, 0]
    slot_order = np.lexsort((np.arange(K, dtype=np.int64), -slot_margin, -slot_conf))
    used = np.zeros(G_s, dtype=bool)
    chosen_sub = np.empty(K, dtype=np.int64)
    chosen_prob = np.empty(K, dtype=np.float64)

    for s in slot_order:
        row_logits = th64[s].copy()
        row_logits[used] = -np.inf
        j_best = int(np.argmax(row_logits))
        used[j_best] = True
        chosen_sub[s] = j_best
        chosen_prob[s] = float(probs[s, j_best])

    M_hard = np.zeros((K, G_s), dtype=np.float32)
    M_hard[np.arange(K), chosen_sub] = 1.0
    return chosen_sub, chosen_prob, M_hard


def persist_panel(
    data: Any,
    n_genes: int = 32,
    *,
    labels: Sequence[Any] | np.ndarray | pd.Series | str | None = None,
    candidate_genes: Sequence[int | str] | np.ndarray | None = None,
    n_candidates: int | None = None,
    n_targets: int | None = None,
    n_hidden: int = 128,
    eliminate_epochs: int = 40,
    select_epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-3,
    temp_start: float = 5.0,
    temp_end: float = 0.05,
    layer: str | None = None,
    seed: int = 42,
    n_threads: int = 8,
) -> PanelResult:
    """Select `n_genes` probes via differentiable Concrete gates (`PERSIST`, Covert et al. 2023).

    Streams mini-batches directly from zero-copy SSCM binarized (`X_raw > 0`) and `log1p`-normalized
    (`X_norm`) views into a C11 + Apple Accelerate `cblas_sgemm` neural engine with analytic gradients
    and AdamW optimization.
    """
    t0 = time.perf_counter()
    _validate_sscm_input(data, layer=layer)
    nt = max(1, int(n_threads))
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if n_hidden < 4:
        raise ValueError(f"n_hidden must be >= 4, got {n_hidden}")
    if temp_start <= 0.0 or temp_end <= 0.0:
        raise ValueError("temp_start and temp_end must be > 0")

    rng = np.random.default_rng(int(seed))

    with sscm.num_threads(nt):
        pm = _prepare_sscm_panel_input(data, layer=layer)
        N, G = pm.n_obs, pm.n_vars
        K = int(n_genes)
        if N < 2:
            raise ValueError(f"PERSIST requires N >= 2 cells, got N={N}")

        base_cand = _resolve_candidate_indices(pm, candidate_genes)
        if K < 1 or K > len(base_cand):
            raise ValueError(f"n_genes={K} must be in [1, len(candidate_genes)={len(base_cand)}]")

        y_int, classes = _resolve_labels(pm, labels)
        is_supervised = y_int is not None

        # Rank informative candidate/target pools via compressed SSCM variance (0 B densification)
        _, col_vars = pm.X_norm.mean_var(axis=0, correction=1)
        vars_f64 = np.asarray(col_vars, dtype=np.float64).ravel()

        if n_candidates is not None and int(n_candidates) < len(base_cand):
            G_c = max(K, int(n_candidates))
            top_in_base = np.sort(np.argsort(-vars_f64[base_cand], kind="mergesort")[:G_c])
            cand_idx = np.ascontiguousarray(base_cand[top_in_base], dtype=np.int64)
        else:
            cand_idx = base_cand
            G_c = len(cand_idx)

        if is_supervised:
            assert classes is not None
            O_dim = int(len(classes))
            target_idx = np.empty(0, dtype=np.int64)
            G_t = 0
        else:
            if n_targets is not None:
                G_t = max(1, min(G, int(n_targets)))
            else:
                G_t = min(G, 1024)
            if G_t < G:
                target_idx = np.sort(np.argsort(-vars_f64, kind="mergesort")[:G_t]).astype(np.int64)
            else:
                target_idx = np.arange(G, dtype=np.int64)
            O_dim = 2 * G_t

        # Zero-copy SSCM lazy views sharing the single compressed Store
        X_bin_cand = (pm.X_raw[:, cand_idx] > 0).astype(np.float32)
        Y_norm_tgt = None if is_supervised else pm.X_norm[:, target_idx].astype(np.float32)

        B_eff = min(N, int(batch_size))
        H = int(n_hidden)
        lr_base = float(lr)
        wd = 1e-4

        lim = sscm.get_decode_limit()
        sup_budget = min(8 << 20, max(lim // 2, B_eff * max(G_c, G_t, 1) * 4)) if isinstance(lim, int) else (8 << 20)

        # Bounded <= 8 MB super-batch decode buffers (zero full-matrix densification; row slices are C-contiguous!)
        s1_mult = max(1, min((N + B_eff - 1) // B_eff, sup_budget // max(B_eff * max(G_c, G_t, 1) * 4, 1)))
        S1_rows = min(N, s1_mult * B_eff)
        xb_stage1 = np.empty((S1_rows, G_c), dtype=np.float32)
        yb_stage1 = (
            np.empty(S1_rows, dtype=np.int32)
            if is_supervised
            else np.empty((S1_rows, G_t), dtype=np.float32)
        )

        # ---------------- Stage 1: Binary Concrete Candidate Elimination ----------------
        G_sub = min(G_c, max(4 * K, 128))
        elim_ep = max(0, int(eliminate_epochs))
        eliminate_loss_history: list[float] = []
        alpha_learned: np.ndarray | None = None

        if elim_ep > 0:
            p1, m1, v1, alpha_view = _init_stage1_params(G_c, H, O_dim, rng)
            s1_len = len(p1) + G_c + G_c * H + 5 * B_eff * H + B_eff * O_dim
            scratch1 = np.empty(s1_len, dtype=np.float32)
            tau1_start = min(float(temp_start), 2.5)
            tau1_end = 0.25
            l0_lambda = 0.08 if is_supervised else 0.05
            step1 = 0

            for ep in range(elim_ep):
                frac = ep / float(max(elim_ep - 1, 1))
                tau1 = tau1_start * ((tau1_end / tau1_start) ** frac)
                lr_ep = lr_base * (0.3 + 0.7 * 0.5 * (1.0 + np.cos(np.pi * frac)))
                lr_gate1 = lr_ep * 10.0

                perm = rng.permutation(N)
                ep_loss_sum = 0.0
                ep_cells = 0
                for s0 in range(0, N, S1_rows):
                    s_rows = np.ascontiguousarray(perm[s0 : min(s0 + S1_rows, N)], dtype=np.int64)
                    s_len = len(s_rows)
                    xb_sup = xb_stage1 if s_len == S1_rows else xb_stage1[:s_len]
                    _decode_sscm_into(X_bin_cand[s_rows], xb_sup, force_f64=False, nt=nt)
                    if is_supervised:
                        assert y_int is not None
                        yb_sup = np.ascontiguousarray(y_int[s_rows], dtype=np.int32)
                    else:
                        assert Y_norm_tgt is not None
                        yb_sup = yb_stage1 if s_len == S1_rows else yb_stage1[:s_len]
                        _decode_sscm_into(Y_norm_tgt[s_rows], yb_sup, force_f64=False, nt=nt)

                    for j0 in range(0, s_len, B_eff):
                        j1 = min(j0 + B_eff, s_len)
                        b_cur = j1 - j0
                        xb = xb_sup[j0:j1]
                        yb = yb_sup[j0:j1]
                        step1 += 1
                        seed_step = int(rng.integers(1, (1 << 62) - 1))
                        t_loss, _ = _C.persist_eliminate_step_f32(
                            xb, yb, p1, m1, v1, scratch1,
                            b_cur, G_c, H, O_dim, 1 if is_supervised else 0, step1,
                            float(tau1), float(l0_lambda), float(lr_ep), float(lr_gate1), float(wd),
                            seed_step, nt,
                        )
                        ep_loss_sum += float(t_loss) * b_cur
                        ep_cells += b_cur

                eliminate_loss_history.append(ep_loss_sum / max(ep_cells, 1))

            alpha_learned = alpha_view.copy()
            keep_sub = np.sort(np.argsort(-alpha_learned, kind="mergesort")[:G_sub]).astype(np.int64)
            alpha_sub = alpha_learned[keep_sub]
        else:
            keep_sub = np.sort(np.argsort(-vars_f64[cand_idx], kind="mergesort")[:G_sub]).astype(np.int64)
            alpha_sub = None

        sub_cand_idx = cand_idx[keep_sub]
        X_bin_sub = (pm.X_raw[:, sub_cand_idx] > 0).astype(np.float32)

        # ---------------- Stage 2: Exact k-Gene Gumbel-Softmax Concrete Selection ----------------
        sel_ep = max(1, int(select_epochs))
        p2, m2, v2, theta_view = _init_stage2_params(G_sub, K, H, O_dim, alpha_sub, rng)
        s2_len = len(p2) + 3 * K * G_sub + G_sub + 2 * B_eff * K + 5 * B_eff * H + B_eff * O_dim
        scratch2 = np.empty(s2_len, dtype=np.float32)
        dummy_mfix = np.empty(1, dtype=np.float32)

        s2_budget = min(8 << 20, max(lim // 2, B_eff * max(G_sub, G_t, 1) * 4)) if isinstance(lim, int) else (8 << 20)
        s2_mult = max(1, min((N + B_eff - 1) // B_eff, s2_budget // max(B_eff * max(G_sub, G_t, 1) * 4, 1)))
        S2_rows = min(N, s2_mult * B_eff)
        xb_stage2 = np.empty((S2_rows, G_sub), dtype=np.float32)
        yb_stage2 = (
            np.empty(S2_rows, dtype=np.int32)
            if is_supervised
            else np.empty((S2_rows, G_t), dtype=np.float32)
        )
        select_loss_history: list[float] = []
        dup_lambda = 0.25 if is_supervised else 0.15
        step2 = 0

        for ep in range(sel_ep):
            frac = ep / float(max(sel_ep - 1, 1))
            tau2 = float(temp_start) * ((float(temp_end) / float(temp_start)) ** frac)
            lr_ep = lr_base * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            lr_gate2 = lr_ep * 12.0

            perm = rng.permutation(N)
            ep_loss_sum = 0.0
            ep_cells = 0
            for s0 in range(0, N, S2_rows):
                s_rows = np.ascontiguousarray(perm[s0 : min(s0 + S2_rows, N)], dtype=np.int64)
                s_len = len(s_rows)
                xb_sup = xb_stage2 if s_len == S2_rows else xb_stage2[:s_len]
                _decode_sscm_into(X_bin_sub[s_rows], xb_sup, force_f64=False, nt=nt)
                if is_supervised:
                    assert y_int is not None
                    yb_sup = np.ascontiguousarray(y_int[s_rows], dtype=np.int32)
                else:
                    assert Y_norm_tgt is not None
                    yb_sup = yb_stage2 if s_len == S2_rows else yb_stage2[:s_len]
                    _decode_sscm_into(Y_norm_tgt[s_rows], yb_sup, force_f64=False, nt=nt)

                for j0 in range(0, s_len, B_eff):
                    j1 = min(j0 + B_eff, s_len)
                    b_cur = j1 - j0
                    xb = xb_sup[j0:j1]
                    yb = yb_sup[j0:j1]
                    step2 += 1
                    seed_step = int(rng.integers(1, (1 << 62) - 1))
                    t_loss, _ = _C.persist_select_step_f32(
                        xb, yb, dummy_mfix, p2, m2, v2, scratch2,
                        b_cur, G_sub, K, H, O_dim, 1 if is_supervised else 0,
                        0, 0, step2,
                        float(tau2), float(dup_lambda), float(lr_ep), float(lr_gate2), float(wd),
                        seed_step, nt,
                    )
                    ep_loss_sum += float(t_loss) * b_cur
                    ep_cells += b_cur

            select_loss_history.append(ep_loss_sum / max(ep_cells, 1))

        # Extract exact conflict-free discrete k-gene selector M_hard [K, G_sub]
        chosen_sub_local, slot_probs, M_hard = _extract_distinct_panel_from_theta(
            theta_view, K, float(temp_end)
        )

        # Fast discrete-panel decoder calibration (12 epochs on exact chosen binary probes)
        finetune_loss_history: list[float] = []
        ft_epochs = 12
        for ep in range(ft_epochs):
            lr_ft = lr_base * 0.5 * (1.0 - 0.7 * (ep / max(ft_epochs - 1, 1)))
            perm = rng.permutation(N)
            ep_loss_sum = 0.0
            ep_cells = 0
            for s0 in range(0, N, S2_rows):
                s_rows = np.ascontiguousarray(perm[s0 : min(s0 + S2_rows, N)], dtype=np.int64)
                s_len = len(s_rows)
                xb_sup = xb_stage2 if s_len == S2_rows else xb_stage2[:s_len]
                _decode_sscm_into(X_bin_sub[s_rows], xb_sup, force_f64=False, nt=nt)
                if is_supervised:
                    assert y_int is not None
                    yb_sup = np.ascontiguousarray(y_int[s_rows], dtype=np.int32)
                else:
                    assert Y_norm_tgt is not None
                    yb_sup = yb_stage2 if s_len == S2_rows else yb_stage2[:s_len]
                    _decode_sscm_into(Y_norm_tgt[s_rows], yb_sup, force_f64=False, nt=nt)

                for j0 in range(0, s_len, B_eff):
                    j1 = min(j0 + B_eff, s_len)
                    b_cur = j1 - j0
                    xb = xb_sup[j0:j1]
                    yb = yb_sup[j0:j1]
                    step2 += 1
                    t_loss, _ = _C.persist_select_step_f32(
                        xb, yb, M_hard, p2, m2, v2, scratch2,
                        b_cur, G_sub, K, H, O_dim, 1 if is_supervised else 0,
                        1, 1, step2,
                        float(temp_end), 0.0, float(lr_ft), 0.0, float(wd),
                        1, nt,
                    )
                    ep_loss_sum += float(t_loss) * b_cur
                    ep_cells += b_cur
            finetune_loss_history.append(ep_loss_sum / max(ep_cells, 1))

        # Final deterministic evaluation on exact discrete panel M_hard
        eval_loss_sum = 0.0
        eval_aux_sum = 0.0
        for s0 in range(0, N, S2_rows):
            s_rows = np.arange(s0, min(s0 + S2_rows, N), dtype=np.int64)
            s_len = len(s_rows)
            xb_sup = xb_stage2 if s_len == S2_rows else xb_stage2[:s_len]
            _decode_sscm_into(X_bin_sub[s_rows], xb_sup, force_f64=False, nt=nt)
            if is_supervised:
                assert y_int is not None
                yb_sup = np.ascontiguousarray(y_int[s_rows], dtype=np.int32)
            else:
                assert Y_norm_tgt is not None
                yb_sup = yb_stage2 if s_len == S2_rows else yb_stage2[:s_len]
                _decode_sscm_into(Y_norm_tgt[s_rows], yb_sup, force_f64=False, nt=nt)

            b_loss, b_aux = _C.persist_select_step_f32(
                xb_sup, yb_sup, M_hard, p2, m2, v2, scratch2 if s_len <= B_eff else np.empty(
                    len(p2) + 3 * K * G_sub + G_sub + 2 * s_len * K + 5 * s_len * H + s_len * O_dim,
                    dtype=np.float32,
                ),
                s_len, G_sub, K, H, O_dim, 1 if is_supervised else 0,
                2, 1, step2,
                float(temp_end), 0.0, 0.0, 0.0, 0.0,
                1, nt,
            )
            eval_loss_sum += float(b_loss) * s_len
            eval_aux_sum += float(b_aux) * s_len

        final_loss = eval_loss_sum / float(N)
        final_aux = eval_aux_sum / float(N)

        # Rank selected probes by first-layer importance norm ||W1[slot, :]||_2 * gate_prob
        W1_mat = p2[K * G_sub : K * G_sub + K * H].reshape(K, H)
        slot_imp = np.linalg.norm(W1_mat.astype(np.float64), axis=1) * (0.5 + 0.5 * slot_probs)
        rank_order = np.argsort(-slot_imp, kind="mergesort")

        chosen_sub_ranked = chosen_sub_local[rank_order]
        slot_probs_ranked = slot_probs[rank_order]
        slot_imp_ranked = slot_imp[rank_order]
        stage1_alpha_sel = (
            alpha_sub[chosen_sub_ranked].astype(np.float64)
            if alpha_sub is not None
            else np.zeros(K, dtype=np.float64)
        )

    selected_indices = sub_cand_idx[chosen_sub_ranked]
    selected_genes = [str(pm.var_names[i]) for i in selected_indices]
    scores_df = pd.DataFrame(
        {
            "gene": selected_genes,
            "gene_index": selected_indices,
            "rank": np.arange(1, K + 1, dtype=np.int64),
            "score": slot_imp_ranked,
            "gate_prob": slot_probs_ranked,
            "stage1_logit": stage1_alpha_sel,
        }
    )

    mode_name = "PERSIST-classification" if is_supervised else "PERSIST-unsupervised"
    extra: dict[str, Any] = {
        "mode": mode_name,
        "eliminate_loss_history": np.asarray(eliminate_loss_history, dtype=np.float64),
        "select_loss_history": np.asarray(select_loss_history, dtype=np.float64),
        "finetune_loss_history": np.asarray(finetune_loss_history, dtype=np.float64),
        "loss_history": np.asarray(
            eliminate_loss_history + select_loss_history + finetune_loss_history, dtype=np.float64
        ),
        "final_loss": float(final_loss),
        "n_candidates": int(G_c),
        "n_sub_pool": int(G_sub),
        "sub_pool_indices": sub_cand_idx,
    }
    if is_supervised:
        extra["accuracy"] = float(final_aux)
        extra["classes"] = classes
    else:
        extra["conditional_pos_mse"] = float(final_aux)
        extra["n_targets"] = int(G_t)

    runtime_s = time.perf_counter() - t0
    return PanelResult(
        method=mode_name,
        selected_indices=selected_indices,
        selected_genes=selected_genes,
        scores=scores_df,
        runtime_s=runtime_s,
        extra=extra,
    )
