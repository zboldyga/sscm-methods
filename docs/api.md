# `sscm-methods` API Reference

Complete API reference for `sscm_methods` (`v0.1.0`), providing C-accelerated differential expression (`sscm_methods.de`), spatial statistics (`morans_i`, `spatial_lag`), non-parametric testing (`wilcoxon`), marker and spatial probe panel selection (`sscm_methods.markers`), and calibrated post-clustering inference over [`sscm`](https://github.com/zboldyga/sscm) compressed count stores.

---

## Input Contract

All functions in `sscm_methods` operate directly on SSCM representations (`sscm.SSCMMatrix`, `sscm.Store`, or an `anndata.AnnData` whose `.X` or `.layers[layer]` is an `SSCMMatrix`) without expanding matrices to CSR/CSC or dense arrays. Passing an uncompressed `scipy.sparse` or `numpy.ndarray` matrix raises `TypeError` (wrap raw counts first via `sscm.SSCMMatrix(counts)` or `sscm.read(...)`).

---

## Top-Level Rank, Spatial & Utility Functions (`sscm_methods`)

### `sscm_methods.wilcoxon`

```python
wilcoxon(
    X: SSCMMatrix,
    group_id: np.ndarray | Sequence[int],
    n_groups: int,
    *,
    ref_group: int = -1,
    tie_correct: bool = True,
    rank_dtype: Literal["float64", "view"] = "float64",
) -> np.ndarray
```

Compute exact tie-corrected Mann–Whitney–Wilcoxon $z$-scores (`float64[n_groups, n_cols]`) across compressed `SSCMMatrix` rows (`ref_group=-1` compares each group against the rest; `0 <= ref_group < n_groups` compares against a single reference group; negative `group_id` entries are excluded).

---

### `sscm_methods.morans_i`

```python
morans_i(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    slab_cols: int | None = None,
) -> np.ndarray
```

Compute exact per-feature spatial Moran's *I* (`float64[n_cols]`) across an `(n_obs, n_obs)` sparse spatial adjacency matrix `W` in L3-resident tile-grid column slabs without materializing a dense expression matrix.

---

### `sscm_methods.spatial_lag` & `sscm_methods.prepare_spatial_graph`

```python
prepare_spatial_graph(W, n_obs: int, *, row_normalize: bool = False) -> sp.csr_matrix
spatial_lag(
    X: SSCMMatrix,
    W: sp.spmatrix | sp.sparray,
    *,
    row_normalize: bool = False,
    dense: bool = False,
    dtype: Any = None,
) -> sp.csr_matrix | np.ndarray
```

Canonicalize spatial weights `W` and evaluate spatial lag `W @ X` (`[n_obs, n_cols]`) directly over compressed tiles.

---

### `sscm_methods.prepare_matrix` & `sscm_methods.bh_adjust`

```python
prepare_matrix(
    data: Any,
    *,
    layer: str | None = None,
    target_sum: float = 10000.0,
    size_factors: np.ndarray | None = None,
) -> PreparedMatrix

bh_adjust(pvals: np.ndarray) -> np.ndarray
```

`prepare_matrix` validates an SSCM input (`SSCMMatrix`, `Store`, or `AnnData`) into a zero-copy `PreparedMatrix` exposing both raw integer counts (`X_raw`), a lazy `log1p` normalized view (`X_norm`), library sizes, and cellular detection rate (`cdr`). `bh_adjust` applies vectorized Benjamini–Hochberg FDR adjustment while preserving `NaN` positions.

---

## Differential Expression (`sscm_methods.de`)

All differential expression functions return a `DEResult` (except `tradeseq_gam`, which returns a fitted `TradeSeqGAMResult` supporting multiple downstream trajectory Wald tests).

### Multi-Donor Mixed-Effects Count Models

| Function | Signature Highlights | Description |
|---|---|---|
| `de.nebula_ln` | `nebula_ln(data, design_or_obs=None, *, group, contrast, covariates=None, layer=None, min_cp=800.0, n_threads=8) -> DEResult` | Negative Binomial log-normal mixed model (`NEBULA-LN`) accounting for subject/donor random effects at single-cell resolution. |
| `de.nebula_hl` | `nebula_hl(data, design_or_obs=None, *, group, contrast, covariates=None, layer=None, kappa_hl_threshold=800.0, n_threads=8) -> DEResult` | Hybrid `NEBULA-LN` + exact NB-Gamma hierarchical likelihood (`NEBULA-HL`) for low-count genes and small cluster sizes. |
| `de.nb_glmm_laplace` | `nb_glmm_laplace(data, design_or_obs=None, *, group, contrast, covariates=None, layer=None, n_threads=8) -> DEResult` | Laplace-approximated log-normal Negative Binomial GLMM (`nbinom2`). |

### Two-Part Hurdle Regression

| Function | Signature Highlights | Description |
|---|---|---|
| `de.mast_hurdle` | `mast_hurdle(data, design_or_obs=None, *, contrast, covariates=None, include_cdr=True, random_effect=None, eb_shrinkage=True, prior_scale=2.5, layer=None, n_threads=8) -> DEResult` | Two-part logistic detection + Gaussian continuous expression Hurdle model (`MAST`), supporting cellular detection rate (`include_cdr=True`), empirical-Bayes variance shrinkage, and optional donor `random_effect`. |

### Trajectory & Continuous Pseudotime DE

| Function | Signature Highlights | Description |
|---|---|---|
| `de.tradeseq_gam` | `tradeseq_gam(data, pseudotime, *, cell_weights=None, covariates=None, n_knots=6, penalty_lambda=1.0, use_grid_quadrature=False, layer=None, n_threads=8) -> TradeSeqGAMResult` | Penalized Negative Binomial spline GAM across single or branching lineages (`tradeSeq`), supporting `.association_test()`, `.start_vs_end_test()`, `.diff_end_test()`, and `.pattern_test()`. |
| `de.pseudotime_de` | `pseudotime_de(data, pseudotime_or_fn, *, subsamples=None, n_subsamples=100, subsample_frac=0.8, n_knots=6, layer=None, seed=42, n_threads=8) -> DEResult` | Subsampling-calibrated pseudotime GAM testing (`PseudotimeDE`) accounting for trajectory inference uncertainty. |

### CRISPR Perturb-seq Screens

| Function | Signature Highlights | Description |
|---|---|---|
| `de.sceptre_crt` | `sceptre_crt(data, guides, *, covariates=None, pairs="trans", cis_pairs=None, moi="high", n_resamples=499, fit_skew_normal=True, approx=False, side="both", layer=None, seed=42, n_threads=8) -> DEResult` | Conditional randomization testing (`SCEPTRE`) with skew-normal null calibration for low- or high-MOI `cis` and genome-wide `trans` Perturb-seq screens. |
| `de.rapid_glm_screen` | `rapid_glm_screen(data, guides, *, covariates=None, n_perms=499, layer=None, seed=42, n_threads=8) -> DEResult` | Multi-threaded count-GLM score/Wald + permutation screen across guide × gene pairs. |

### Cluster-Free Neighborhood, Manifold & Generative DE

| Function | Signature Highlights | Description |
|---|---|---|
| `de.milode` | `milode(data, sample_ids, condition, *, covariates=None, latent=None, nhood_matrix=None, k=20, prop=0.1, min_cells_per_sample=3, layer=None, seed=42, n_threads=8) -> DEResult` | Overlapping kNN neighborhood pseudobulk quasi-likelihood testing (`miloDE`). |
| `de.kompot_de` | `kompot_de(data, condition, *, latent=None, sample_ids=None, n_landmarks=256, ls_factor=1.0, sigma_n=0.1, layer=None, seed=42, n_threads=8) -> DEResult` | Landmark Gaussian Process continuous manifold differential expression (`Kompot`). |
| `de.scvi_de` | `scvi_de(data, groups, *, group1=None, group2=None, batch_ids=None, n_hvg=None, n_latent=12, n_hidden=128, n_epochs=35, batch_size=256, lr=0.003, n_mc_samples=1000, delta=0.25, fdr_target=0.05, layer=None, seed=42, n_threads=8) -> DEResult` | CountVAE empirical-Bayes Monte Carlo differential expression (`scVI` / `lvm-DE`) with zero PyTorch runtime dependency. |

---

## Marker Discovery, Spatial Panels & Post-Clustering (`sscm_methods.markers`)

### Unsupervised & Differentiable Gene Panels (`-> PanelResult`)

| Function | Signature Highlights | Description |
|---|---|---|
| `markers.genebasis_panel` | `genebasis_panel(data, n_genes=50, *, k=5, p_minkowski=3, n_pcs=50, candidate_genes=None, stat_type="idle", layer=None, seed=42, n_threads=8) -> PanelResult` | Greedy manifold-graph preservation gene panel (`geneBasis`). |
| `markers.scmer_panel` | `scmer_panel(data, n_genes=50, *, k=15, l1_penalty=None, l2_penalty=1e-4, max_iter=100, n_pcs=50, candidate_genes=None, layer=None, seed=42, n_threads=8) -> PanelResult` | $L_1$-regularized pairwise manifold similarity panel selection (`SCMER`). |
| `markers.persist_panel` | `persist_panel(data, n_genes=32, *, labels=None, candidate_genes=None, n_candidates=None, n_targets=None, n_hidden=128, eliminate_epochs=40, select_epochs=60, batch_size=256, lr=0.003, layer=None, seed=42, n_threads=8) -> PanelResult` | Differentiable Concrete-gate panel optimization (`PERSIST`), supporting supervised (`labels=...`) or unsupervised Hurdle reconstruction (`labels=None`). |

### Combinatorial Gates & Assay-Constrained Spatial Probes (`-> PanelResult`)

| Function | Signature Highlights | Description |
|---|---|---|
| `markers.comet_markers` | `comet_markers(data, clusters, *, max_comb=2, n_candidates=256, xl_min_pct=0.15, xl_max_frac=0.5, top_k_per_cluster=10, layer=None, n_threads=8) -> PanelResult` | Exact XL-mHG 1-, 2-, and 3-gene boolean marker gates per cluster (`COMET`). |
| `markers.nsforest_markers` | `nsforest_markers(data, clusters, *, n_trees=200, max_depth=6, n_top_candidates=15, n_eval=6, beta=0.5, layer=None, seed=42, n_threads=8) -> PanelResult` | Binary expression scoring + random-forest $F_\beta$ minimal decision-tree cluster barcodes (`NS-Forest`). |
| `markers.spapros_probes` | `spapros_probes(data, clusters=None, *, n_probes=50, min_expr_pct=0.01, max_q99_count=None, max_corr=0.75, n_pcs=30, n_de_per_cluster=5, layer=None, seed=42, n_threads=8) -> PanelResult` | Spatial transcriptomics probe selection enforcing optical-crowding (`max_q99_count`) and collinearity (`max_corr`) bounds (`Spapros`). |

### Calibrated Post-Clustering Inference

| Function | Signature Highlights | Description |
|---|---|---|
| `markers.cluster_de` | `cluster_de(data, *, n_hvg=1000, fdr=0.05, n_pcs=20, resolution_k=2, chunk_rows=2048, layer=None, seed=42, n_threads=8) -> DEResult` | Post-clustering differential expression calibrated against synthetic null copulas + `Clipper` FDR control (`ClusterDE`) to eliminate double-dipping inflation. |
| `markers.choir_clustering` | `choir_clustering(data, *, alpha=0.05, n_perms=100, n_trees=50, n_hvg=500, n_pcs=20, max_depth_tree=4, min_cluster_size=30, layer=None, seed=42, n_threads=8) -> ClusteringResult` | Permutation-calibrated hierarchical random-forest cluster pruning (`CHOIR`) preventing over-clustering. |

---

## Result Containers

- **`DEResult(method, table, runtime_s, extra)`**: Standardized DE output (`table` is a `pandas.DataFrame` containing test statistics, log fold changes, `pval`, and `padj`; `.significant(alpha=0.05)` filters by adjusted $p$-value).
- **`TradeSeqGAMResult`**: Fitted multi-lineage Negative Binomial GAM exposing `.association_test()`, `.start_vs_end_test()`, `.diff_end_test()`, and `.pattern_test()` (each returning a `DEResult`).
- **`PanelResult(method, selected_indices, selected_genes, scores, runtime_s, extra)`**: Standardized gene/probe panel selection output.
- **`ClusteringResult(method, labels, n_clusters, merge_records, runtime_s, extra)`**: Standardized calibrated clustering output.
- **`PreparedMatrix`**: Zero-copy count + lazy `log1p` wrapper returned by `prepare_matrix`.
