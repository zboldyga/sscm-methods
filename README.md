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

## Achieved Runtimes & Speedups (Apple Silicon M-Series, 8 Threads)

| Namespace & Method | Benchmark Workload | `sscm-methods` Runtime | Reference Baseline | Speedup |
|---|---|---:|---:|---:|
| `de.nebula_ln` | `6,000 × 2,000` (`16` donors) | **`139.1 ms`** | `4.03 s` | **`28.9×`** |
| `de.nebula_hl` (hybrid / full HL) | `6,000 × 2,000` (`16` donors) | **`226.0 ms` / `231.3 ms`** | `11.78 s` | **`52.1×` / `50.9×`** |
| `de.nb_glmm_laplace` (`glmmTMB` class) | `6,000 × 2,000` (`16` donors) | **`244.4 ms`** | `205.48 s` *(extrap.)* | **`840.8×`** |
| `de.mast_hurdle` (fixed `zlm`) | `6,000 × 2,000` (CDR + condition) | **`84.2 ms`** | `14.35 s` | **`170.5×`** |
| `de.mast_hurdle` (mixed `glmer` REML) | `6,000 × 2,000` (`16` donors + CDR) | **`185.9 ms`** | `703.31 s` *(extrap.)* | **`3,784.1×`** |
| `de.tradeseq_gam` (exact PIRLS / 2D quad, 4 tests) | `6,000 × 2,000` (`2` lineages, `K=6`) | **`283.5 ms` / `105.2 ms`** | `6.57 s` | **`23.2×` / `62.4×`** |
| `de.pseudotime_de` (`B=100`, fixed / PCA re-inf) | `6,000 × 2,000` (`100` × `80%` subsamples) | **`117.2 ms` / `1.071 s`** | `22.92 s` / `29.99 s` | **`195.7×` / `28.0×`** |
| `de.sceptre_crt` (trans / cis `want_mask`) | `6,144 × 1,536` (`P=32`, `B=499`, `49k` / `128` pairs) | **`1.323 s` / `40.3 ms`** | `73.35 s` / `2.65 s` | **`55.5×` / `65.6×`** |
| `de.rapid_glm_screen` | `6,144 × 1,536` (`P=32`, `B=499` perms) | **`1.425 s`** | `12.19 s` *(extrap.)* | **`8.6×`** |
| `de.milode` (end-to-end C11 `edgeR-QLF`) | `6,144 × 1,536` (`12` donors, `172` nhoods) | **`708.6 ms`** | `3.14 s` *(vec-NumPy)* | **`4.4×`** *(>150× vs serial R)* |
| `de.kompot_de` (homoscedastic / Woodbury rep) | `6,144 × 1,536` (`L=256` landmarks) | **`273.0 ms` / `388.2 ms`** | `1.91 s` / `2.57 s` | **`7.0×` / `6.6×`** |
| `de.scvi_de` (AMX `CountVAE` + `1,000` MC) | `4,096 × 1,024` (`35` epochs, `2` batches) | **`1.426 s`** | `8.37 s` *(extrap.)* | **`5.9×`** |
| `markers.genebasis_panel` ($p=3, k=5$) | `4,096 × 2,048` (`50` genes) | **`801.0 ms`** | `24.81 s` | **`31.0×`** |
| `markers.scmer_panel` (OWL-QN $L_1$, $k=15$) | `4,096 × 2,048` (`50` genes) | **`2.623 s`** | `61.97 s` *(extrap.)* | **`23.6×`** |
| `markers.persist_panel` (Supervised / Hurdle) | `4,096 × 2,048` (`32` genes, `40+60` ep) | **`754.0 ms` / `1.884 s`** | `1.33 s` / `6.07 s` | **`1.8×` / `3.2×`** (`90.2×` less RAM) |
| `markers.comet_markers` (2-gene XL-mHG) | `8,192 × 2,048` (`K=8` clusters) | **`107.6 ms`** | `19.71 s` *(extrap.)* | **`183.1×`** |
| `markers.nsforest_markers` (`200` trees + $F_{0.5}$) | `8,192 × 2,048` (`K=8` clusters) | **`591.9 ms`** | `4.62 s` | **`7.8×`** |
| `markers.spapros_probes` (`50` probes) | `8,192 × 2,048` (`q99` + PCA + `gram_matrix` + RF) | **`254.7 ms`** | `1.19 s` | **`4.7×`** |
| `markers.cluster_de` (`scDesign3` + `Clipper`) | `4,096 × 1,024` (`500` HVGs) | **`379.8 ms`** | `2.52 s` | **`6.6×`** |
| `markers.choir_clustering` (`100` perms, `3,333` RFs) | `4,096 × 1,024` (`4` true pops) | **`2.188 s`** | `144.85 s` *(extrap.)* | **`66.2×`** |

---

## Testing & Benchmarks

```bash
# Run full unit test suite (80 tests; auto-compiles C11 .abi3.so extensions on first import)
PYTHONPATH=src:../sscm/src ../.venv-sscm/bin/python -m pytest tests

# Run all 4 time-capped benchmark suites
PYTHONPATH=src:../sscm/src ../.venv-sscm/bin/python benchmarks/run_all_benchmarks.py
```
