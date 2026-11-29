"""Differential Expression (`sscm_methods.de`) organized by experimental design.

Submodules & Use Cases:
- `mixed_effects`: Multi-donor cell-level Negative Binomial GLMMs (`nebula_ln`, `nebula_hl`, `nb_glmm_laplace`)
- `hurdle`: Two-part detection + positive-expression Hurdle regression with CDR & random effects (`mast_hurdle`)
- `trajectory`: Nonlinear pseudotime & multi-lineage NB-GAMs (`tradeseq_gam`, `pseudotime_de`)
- `perturb`: CRISPR Perturb-seq conditional resampling & score screens (`sceptre_crt`, `rapid_glm_screen`)
- `neighborhood`: Cluster-free overlapping kNN neighborhood & continuous GP DE (`milode`, `kompot_de`)
- `generative`: Deep generative CountVAE Bayesian posterior DE (`scvi_de`)
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Multi-donor NB-GLMMs
    "nebula_ln": ("mixed_effects", "nebula_ln"),
    "nebula_hl": ("mixed_effects", "nebula_hl"),
    "nb_glmm_laplace": ("mixed_effects", "nb_glmm_laplace"),
    # Hurdle DE
    "mast_hurdle": ("hurdle", "mast_hurdle"),
    # Trajectory / Pseudotime GAMs
    "tradeseq_gam": ("trajectory", "tradeseq_gam"),
    "TradeSeqGAMResult": ("trajectory", "TradeSeqGAMResult"),
    "pseudotime_de": ("trajectory", "pseudotime_de"),
    # Perturb-seq screens
    "sceptre_crt": ("perturb", "sceptre_crt"),
    "rapid_glm_screen": ("perturb", "rapid_glm_screen"),
    # Cluster-free neighborhood & manifold DE
    "milode": ("neighborhood", "milode"),
    "kompot_de": ("neighborhood", "kompot_de"),
    # Generative Bayesian DE
    "scvi_de": ("generative", "scvi_de"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        submod, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{submod}", __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
