"""Guardrail tests verifying SSCM-only input enforcement and private-repository protections."""

from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import sscm

import sscm_methods as sm


REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_sscm() -> tuple[sscm.SSCMMatrix, sp.csr_matrix]:
    rng = np.random.default_rng(7)
    dense = rng.poisson(0.4, size=(64, 32)).astype(np.int32)
    csr = sp.csr_matrix(dense, dtype=np.int32)
    X_sscm = sscm.SSCMMatrix(csr)
    return X_sscm, csr


def test_rejects_csr_csc_and_dense_arrays() -> None:
    _, csr = _tiny_sscm()
    csc = csr.tocsc()
    dense = csr.toarray()
    adata_csr = ad.AnnData(X=csr)

    for bad in (csr, csc, dense, adata_csr):
        with pytest.raises(TypeError, match="strictly requires an SSCM-backed matrix"):
            sm.prepare_matrix(bad)

    # Also verify representative top-level DE and marker APIs reject non-SSCM inputs immediately
    donors = np.repeat(np.arange(4, dtype=np.int32), 16)
    cond = (donors % 2).astype(np.int32)
    with pytest.raises(TypeError, match="strictly requires an SSCM-backed matrix"):
        sm.de.nebula_ln(csr, group=donors, contrast=cond)
    with pytest.raises(TypeError, match="strictly requires an SSCM-backed matrix"):
        sm.markers.comet_markers(csc, clusters=cond)
    with pytest.raises(TypeError, match="requires an SSCM-backed"):
        sm.markers.genebasis_panel(dense, n_genes=8)
    with pytest.raises(TypeError, match="strictly requires an SSCM-backed matrix"):
        sm.de.sceptre_crt(csr, guides=cond)


def test_accepts_sscm_matrix_store_lazy_view_and_sscm_anndata() -> None:
    X_sscm, _ = _tiny_sscm()
    pm_mat = sm.prepare_matrix(X_sscm)
    pm_store = sm.prepare_matrix(X_sscm._store)
    pm_lazy = sm.prepare_matrix(np.log1p(X_sscm.astype(np.float64))[8:56, 4:28])
    adata_sscm = ad.AnnData(X=X_sscm)
    pm_adata = sm.prepare_matrix(adata_sscm)

    assert pm_mat.n_obs == 64 and pm_mat.n_vars == 32
    assert pm_store.nnz == pm_mat.nnz
    assert pm_lazy.n_obs == 48 and pm_lazy.n_vars == 24
    assert pm_lazy.X_raw.is_identity
    np.testing.assert_allclose(pm_lazy.lib_sizes, np.asarray(X_sscm[8:56, 4:28].sum(axis=1)).ravel())
    assert pm_adata.nnz == pm_mat.nnz
    np.testing.assert_allclose(pm_mat.lib_sizes, pm_adata.lib_sizes)

    pm_t_lazy = sm.prepare_matrix(np.log1p(X_sscm.astype(np.float64)).T)
    assert pm_t_lazy.n_obs == 32 and pm_t_lazy.n_vars == 64
    assert pm_t_lazy.X_raw.is_identity
    np.testing.assert_allclose(pm_t_lazy.lib_sizes, np.asarray(X_sscm.T.sum(axis=1)).ravel())


def test_private_repository_guardrails() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Private :: Do Not Upload" in pyproject

    pre_push = REPO_ROOT / ".git" / "hooks" / "pre-push"
    assert pre_push.is_file(), "Expected .git/hooks/pre-push guardrail hook"
    assert os.access(pre_push, os.X_OK), "Expected .git/hooks/pre-push to be executable"
    hook_src = pre_push.read_text(encoding="utf-8")
    assert "isPrivate" in hook_src
