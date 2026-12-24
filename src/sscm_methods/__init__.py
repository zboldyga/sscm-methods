"""`sscm_methods`: High-performance single-cell Differential Expression, Marker Panel Selection,
and Post-Clustering Inference powered by SSCM (`v1.0`).

Organized into two task-oriented namespaces so users can immediately pick the right method for their
experimental design:

1. `sscm_methods.de` — Cell-level, trajectory, perturbation, neighborhood, and generative DE:
   - Multi-donor cell-level mixed models (`nebula_ln`, `nebula_hl`, `nb_glmm_laplace`)
   - Covariate / CDR two-part hurdle regression (`mast_hurdle`)
   - Continuous pseudotime & lineage GAMs (`tradeseq_gam`, `pseudotime_de`)
   - High/low-MOI CRISPR Perturb-seq conditional resampling (`sceptre_crt`, `rapid_glm_screen`)
   - Cluster-free overlapping neighborhood & manifold GP DE (`milode`, `kompot_de`)
   - Deep generative CountVAE empirical-Bayes DE (`scvi_de`)

2. `sscm_methods.markers` — Combinatorial markers, spatial probe panels, and valid post-clustering inference:
   - Unsupervised manifold-preserving gene panels (`genebasis_panel`, `scmer_panel`)
   - Differentiable Concrete-gate probe selection (`persist_panel`)
   - Multi-gene boolean FACS gates & minimal tree barcodes (`comet_markers`, `nsforest_markers`)
   - Assay-constrained spatial transcriptomics probes (`spapros_probes`)
   - Double-dipping-free post-clustering DE & hierarchical pruning (`cluster_de`, `choir_clustering`)
"""

from __future__ import annotations

from . import de, markers
from ._input import ClusteringResult, DEResult, PanelResult, PreparedMatrix, bh_adjust, prepare_matrix
from ._spatial import morans_i, prepare_spatial_graph, spatial_lag
from ._wilcoxon import wilcoxon

__version__ = "0.1.0"

__all__ = [
    "ClusteringResult",
    "DEResult",
    "PanelResult",
    "PreparedMatrix",
    "bh_adjust",
    "de",
    "markers",
    "morans_i",
    "prepare_matrix",
    "prepare_spatial_graph",
    "spatial_lag",
    "wilcoxon",
]
