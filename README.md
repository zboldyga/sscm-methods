# `sscm-methods` (Private Repository)

> **Private Repository Notice:** This repository is strictly private (`Private :: Do Not Upload`, `git config repo.visibility private`). Pushing to any non-private GitHub repository is blocked by `.git/hooks/pre-push`. If creating a GitHub remote, always use `gh repo create <owner>/sscm-methods --private`.

`sscm-methods` provides ultra-fast C11 + Apple Accelerate BLAS + ARM64 NEON implementations of **computationally intensive Differential Expression (`sscm_methods.de`), Marker & Spatial Panel Optimization (`sscm_methods.markers`), and Validated Post-Clustering Inference** methods that fall outside Scanpy (`score_markers`, `COSG`, standard pseudobulk).

## SSCM-Only Input Contract

`sscm-methods` operates **exclusively** on `SSCM` (`v1.0`) inputs—it does **not** accept `scipy.sparse` CSR/CSC or dense `numpy.ndarray` matrices:
- `sscm.SSCMMatrix` (raw counts or lazy transformed views)
- `sscm.Store`
- `anndata.AnnData` whose `.X` or `.layers[layer]` (or `.layers["counts"]`) is an `sscm.SSCMMatrix`

Passing CSR/CSC/dense arrays raises a `TypeError` immediately, ensuring zero-copy single-store execution (raw integer counts + lazy `log1p` normalized views + binary `X > 0` detection masks from a single `SSCM` store).

---

## Use-Case Decision Guide & API Organization

The package is organized into two task-oriented namespaces (`sscm_methods.de` and `sscm_methods.markers`) returning standardized result objects (`DEResult`, `TradeSeqGAMResult`, `PanelResult`, `ClusteringResult`).

### 1. Differential Expression (`sscm_methods.de`)

| Experimental Design / Biological Question | Recommended Method(s) | Submodule |
|---|---|---|
| **Multi-donor cell-level DE** (preserving cell-level covariates without pseudobulk collapse) | `de.nebula_ln`, `de.nebula_hl`, `de.nb_glmm_laplace` | `sscm_methods.de.mixed_effects` |
| **Two-part detection + expression Hurdle DE** with Cellular Detection Rate (CDR) & optional donor random effects | `de.mast_hurdle` (`random_effect=None` or donor column) | `sscm_methods.de.hurdle` |
| **Continuous pseudotime / bifurcating lineage trajectories** | `de.tradeseq_gam` (`association_test`, `start_vs_end_test`, `diff_end_test`, `pattern_test`), `de.pseudotime_de` | `sscm_methods.de.trajectory` |
| **Low- or high-MOI CRISPR Perturb-seq screens** (cis `want_mask` or trans genome-wide) | `de.sceptre_crt`, `de.rapid_glm_screen` | `sscm_methods.de.perturb` |
| **Cluster-free / continuous sub-state multi-condition shifts** | `de.milode` (overlapping kNN `edgeR-QLF`), `de.kompot_de` (landmark Matern-5/2 GP) | `sscm_methods.de.neighborhood` |
| **Nonlinear batch-confounded count generative Bayesian DE** | `de.scvi_de` (AMX `CountVAE` + Boyeau et al. empirical-Bayes MC DE) | `sscm_methods.de.generative` |

### 2. Marker Discovery, Spatial Panels & Post-Clustering (`sscm_methods.markers`)

| Experimental Design / Assay Goal | Recommended Method(s) | Submodule |
|---|---|---|
| **Unsupervised manifold-preserving spatial / targeted gene panels** (no cluster labels needed) | `markers.genebasis_panel` ($L_p$ graph lag), `markers.scmer_panel` (OWL-QN $L_1$ similarity) | `sscm_methods.markers.manifold` |
| **Deep Concrete-gate / Gumbel-Softmax spatial panels** (supervised cell-type or unsupervised Hurdle) | `markers.persist_panel` (`labels=...` or `labels=None`) | `sscm_methods.markers.neural_panel` |
| **Multi-gene boolean FACS / CITE-seq / ISH gates & minimal decision-tree barcodes** | `markers.comet_markers` (2/3-gene XL-mHG), `markers.nsforest_markers` (`BES` + hist RF + $F_\beta$) | `sscm_methods.markers.combinatorial` |
| **Imaging spatial transcriptomics probes** (Xenium / MERFISH / CosMx optical-crowding `q99` & correlation bounds) | `markers.spapros_probes` | `sscm_methods.markers.spatial_probes` |
| **Statistically valid post-clustering inference** (eliminating double-dipping FDR inflation & over-clustering) | `markers.cluster_de` (`scDesign3` copula null + `Clipper`), `markers.choir_clustering` (`1+100` perm hist-RF pruning) | `sscm_methods.markers.post_clustering` |

---

## Quickstart Examples

```python
import sscm
import sscm_methods as sm

adata = sscm.read_h5ad("atlas.sscm.h5ad")  # adata.X is an sscm.SSCMMatrix

# 1. Multi-donor cell-level Negative Binomial mixed model (NEBULA-HL)
res_nebula = sm.de.nebula_hl(
    adata, group="donor_id", contrast="condition", covariates=["age", "sex"]
)
sig_df = res_nebula.significant(alpha=0.05)

# 2. Two-part MAST Hurdle regression with CDR + Woodbury donor random effects
res_mast = sm.de.mast_hurdle(
    adata, contrast="condition", include_cdr=True, random_effect="donor_id"
)

# 3. Perturb-seq conditional resampling (SCEPTRE cis or trans)
res_sceptre = sm.de.sceptre_crt(
    adata, guides=guide_matrix, covariates=["batch"], pairs="trans", n_resamples=499
)

# 4. Cluster-free overlapping neighborhood DE (miloDE)
res_milo = sm.de.milode(adata, sample_ids="donor_id", condition="condition", k=20)

# 5. Assay-constrained spatial transcriptomics probe panel (Spapros)
panel = sm.markers.spapros_probes(
    adata, clusters="cell_type", n_probes=50, max_q99_count=35.0, max_corr=0.75
)

# 6. Double-dipping-calibrated post-clustering DE & hierarchical pruning
res_cde = sm.markers.cluster_de(adata, n_hvg=1000, fdr=0.05)
choir = sm.markers.choir_clustering(adata, alpha=0.05, n_perms=100)
```

---

## Head-to-Head Runtimes vs. Actual Upstream Packages (Apple M4 Max, 8 Threads)

All upstream packages were executed natively in memory using each tool's preferred representation (`Matrix::dgCMatrix`, `SingleCellExperiment`, `SingleCellAssay`, `Seurat`, `sceptre_object` in R 4.4.3 / Bioconductor 3.20; `AnnData(X=csr_matrix)`, `csc_matrix`, `ndarray`, `ExpressionDataset` in Python / C++17), with file I/O and format conversion strictly outside timers and zero synthetic extrapolation.

| Namespace & Method | Upstream Package (Version & Native Format) | Shared Workload (`8` Threads) | `sscm-methods` | Actual Upstream | Speedup | Concordance / Accuracy |
|---|---|---|---:|---:|---:|---|
| `de.nebula_ln` | `nebula` `1.5.9` (`dgCMatrix`, C++) | `3,000 × 1,000` (`12` donors) | **`51.2 ms`** | `4.75 s` | **`92.7×`** | LFC $r = 0.9998$, $p$ $\rho = 0.996$ |
| `de.nebula_hl` | `nebula` `1.5.9` (`dgCMatrix`, C++) | `3,000 × 1,000` (`12` donors) | **`109.7 ms`** | `5.60 s` | **`51.1×`** | LFC $r = 0.9999$, $p$ $\rho = 0.997$ |
| `de.nb_glmm_laplace` | `glmmTMB` `1.1.14` (`TMB` C++ Laplace) | `3,000 × 128` (`12` donors) | **`18.8 ms`** *(1k: `117.6 ms`)* | `5.14 s` | **`273.8×`** | LFC $r = 0.9998$, $p$ $\rho = 0.992$ |
| `de.mast_hurdle` (fixed) | `MAST` `1.32.0` (`SingleCellAssay` `bayesglm`) | `3,000 × 256` (CDR + covariates) | **`9.8 ms`** *(1k: `17.2 ms`)* | `2.12 s` | **`215.8×`** | Hurdle $p$ $\rho = 0.944$ |
| `de.mast_hurdle` (mixed RE) | `MAST` `1.32.0` + `lme4` `2.0.6` (`glmer`) | `3,000 × 64` (`12` donors + CDR) | **`5.6 ms`** *(1k: `52.1 ms`)* | `3.33 s` | **`592.1×`** | Hurdle $p$ $\rho = 0.911$ |
| `de.tradeseq_gam` (PIRLS / quad) | `tradeSeq` `1.20.0` (`dgCMatrix`, `fitGAM` + 4 tests) | `3,000 × 256` (`2` lineages, `K=6`) | **`22.4 ms` / `15.4 ms`** *(1k: `75.6 ms`)* | `4.52 s` | **`201.2×` / `293.3×`** | AUROC `1.000` vs `0.873` |
| `de.pseudotime_de` | `PseudotimeDE` `0.99.0` (`SCE(dgCMatrix)`, `B=100`) | `3,000 × 64` (`100 × 80%` subsamples) | **`47.7 ms`** *(1k: `60.1 ms`)* | `28.13 s` | **`590.1×`** | AUROC `0.920` vs `0.997` ($\rho = 0.651$) |
| `de.sceptre_crt` (trans / cis) | `sceptre` `0.99.1` (`sceptre_object`, C++) | `4,096 × 1,024` (`P=24`, `24.6k` / `96` pairs) | **`364.5 ms` / `27.5 ms`** | `12.48 s` / `480.0 ms` | **`34.2×` / `17.5×`** | `14` vs `13` hits (`0` conf. FP); **`91.0×`** vs `RapidGLM` `sceptre_grid` (`33.18 s`) |
| `de.rapid_glm_screen` | `RapidGLM` `1.7.0` (`csc_matrix`, C++17 OpenMP) | `4,096 × 1,024` (`P=24`, `B=499` perms) | **`357.6 ms`** | `10.07 s` | **`28.2×`** | `87.5%` vs `81.2%` recall (`0` conf. FP) |
| `de.milode` | `miloDE` `0.1.0` (`SCE(dgCMatrix)` + `edgeR`) | `4,096 × 1,024` (`12` donors, `k=20`) | **`429.4 ms`** *(e2e: `517.8 ms`)* | `2.81 s` | **`6.6×`** | Localized nhood shift recovery |
| `de.kompot_de` (homo / rep) | `kompot` `0.8.0` (`AnnData(CSR)`, JAX) | `4,096 × 1,024` (`L=256` landmarks) | **`49.5 ms` / `150.1 ms`** | `2.75 s` / `4.52 s` | **`55.5×` / `30.1×`** | Mahalanobis $r = 0.829$ |
| `de.scvi_de` | `scvi-tools` `1.4.2` (`AnnData(CSR)`, PyTorch 2.15) | `4,096 × 1,024` (`35` epochs, `2` batches) | **`1.926 s`** | `4.14 s` | **`2.15×`** | `90%` planted DE recall (0 PyTorch dep) |
| `markers.genebasis_panel` | `geneBasisR` `0.0.0.9000` (`SCE(dgCMatrix)`) | `2,048 × 512` (`50` genes, $p=3, k=5$) | **`107.6 ms`** *(4k×1k: `334.0 ms`)* | `5.69 s` | **`52.8×`** | `29/50` (`58%`) exact panel overlap |
| `markers.scmer_panel` | `scmer` `0.1.3` (`float32 ndarray`, PyTorch OWL-QN) | `3,000 × 1,024` (`50` genes, $k=30$) | **`1.922 s`** | `10.13 s` | **`5.27×`** | `35/50` (`70%`) exact panel overlap |
| `markers.persist_panel` (sup / Hurdle) | `persist` `0.0.1` (`ExpressionDataset`, PyTorch) | `4,096 × 1,024` (`32` genes) | **`697.3 ms` / `1.696 s`** | `12.56 s` / `47.49 s` | **`18.0×` / `28.0×`** | `100%` cell-type marker block coverage |
| `markers.comet_markers` | `COMETSC` `0.1.13` (`DataFrame` + Cython `xlmhg`) | `2,048 × 192` (`K=8`, 2-gene gates) | **`5.6 ms`** *(4k×1k: `34.4 ms`)* | `683.0 ms` | **`122.3×`** | Both recover C0 marker + `gene_161` gate |
| `markers.nsforest_markers` | `NSForest` `4.1` (`AnnData(CSR)`, scikit-learn) | `4,096 × 1,024` (`K=8`, `200` trees) | **`167.7 ms`** | `3.55 s` | **`21.1×`** | **`8/8` (`100%`)** exact marker match |
| `markers.spapros_probes` | `spapros` `0.1.6` (`AnnData(CSR)`, XGBoost) | `4,096 × 1,024` (`K=8`, `50` probes) | **`117.2 ms`** | `98.13 s` | **`836.9×`** | **`38/50` (`76%`)** exact probe overlap |
| `markers.cluster_de` | `ClusterDE` `0.99.4` + `scDesign3` `1.7.6` (`SCE`) | `1,024 × 256` (`4` true pops) | **`81.0 ms`** *(2k×512: `263.1 ms`)* | `3.48 s` | **`42.9×`** | `41` vs `64` DE (`0` FP on corr. 1-pop null) |
| `markers.choir_clustering` | `CHOIR` `0.3.0` (`Seurat(dgCMatrix)`, `100` perms) | `2,048 × 512` (`4` true pops) | **`1.745 s`** | `19.42 s` | **`11.1×`** | `K=4`, `ARI=0.957` (vs `K=5`, `ARI=0.906`) |

---

## Testing & Benchmarks

```bash
# Run full unit & adversarial test suite (115 tests; auto-compiles C11 .abi3.so extensions on first import)
PYTHONPATH=src:../sscm/src ../.venv-sscm/bin/python -m pytest tests
```
