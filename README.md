# `sscm-methods`

Accelerated differential expression (`sscm_methods.de`), spatial autocorrelation (`morans_i`, `spatial_lag`), rank testing (`wilcoxon`), marker and spatial probe panel selection (`sscm_methods.markers`), and calibrated post-clustering inference operating directly on [`sscm`](https://github.com/zboldyga/sscm) compressed count stores. See the main [`sscm` repository](https://github.com/zboldyga/sscm) for an overview of the SSCM format and compute engine.

## Installation & Usage

```bash
pip install "sscm[io]" sscm-methods
```

```python
import sscm
import sscm_methods as sm

adata = sscm.read("atlas_sscm.h5ad")  # adata.X must be an sscm.SSCMMatrix

# Multi-donor Negative Binomial mixed model (NEBULA-HL)
de_res = sm.de.nebula_hl(
    adata, group="donor_id", contrast="condition", covariates=["age", "sex"]
)
sig_genes = de_res.significant(alpha=0.05)

# Assay-constrained spatial transcriptomics probe panel (Spapros)
panel = sm.markers.spapros_probes(
    adata, clusters="cell_type", n_probes=50, max_q99_count=35.0, max_corr=0.75
)
```

## API Documentation

See the [`sscm-methods` API Reference](https://github.com/zboldyga/sscm-methods/blob/main/docs/api.md) for all methods and signatures across `sscm_methods` (`wilcoxon`, `morans_i`, `spatial_lag`, `prepare_matrix`, `bh_adjust`), `sscm_methods.de` (`nebula_ln`, `nebula_hl`, `nb_glmm_laplace`, `mast_hurdle`, `tradeseq_gam`, `pseudotime_de`, `sceptre_crt`, `rapid_glm_screen`, `milode`, `kompot_de`, `scvi_de`), `sscm_methods.markers` (`genebasis_panel`, `scmer_panel`, `persist_panel`, `comet_markers`, `nsforest_markers`, `spapros_probes`, `cluster_de`, `choir_clustering`), and standardized result containers.

## Contributions and Feedback

This project does not accept external code contributions or pull requests. Feedback, questions, bug reports, and critique from the scientific community are nonetheless deeply valued and appreciated; opening a [GitHub Issue](https://github.com/zboldyga/sscm-methods/issues) is the best way to ask questions or start a conversation.

## License

Distributed under the [BSD 3-Clause License](https://github.com/zboldyga/sscm-methods/blob/main/LICENSE).
