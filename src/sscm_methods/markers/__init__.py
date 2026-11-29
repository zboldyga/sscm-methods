"""Marker Gene Discovery, Spatial Panel Optimization, & Valid Post-Clustering Inference (`sscm_methods.markers`).

Submodules & Use Cases:
- `manifold`: Unsupervised manifold-preserving gene panels (`genebasis_panel`, `scmer_panel`)
- `neural_panel`: Differentiable Concrete-gate / Gumbel-Softmax spatial probe selection (`persist_panel`)
- `combinatorial`: Multi-gene boolean FACS gates & minimal tree barcodes (`comet_markers`, `nsforest_markers`)
- `spatial_probes`: Optical-crowding-constrained spatial probe sets (`spapros_probes`)
- `post_clustering`: Double-dipping-calibrated DE & permutation-pruned hierarchies (`cluster_de`, `choir_clustering`)
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "genebasis_panel": ("manifold", "genebasis_panel"),
    "scmer_panel": ("manifold", "scmer_panel"),
    "persist_panel": ("neural_panel", "persist_panel"),
    "comet_markers": ("combinatorial", "comet_markers"),
    "nsforest_markers": ("combinatorial", "nsforest_markers"),
    "spapros_probes": ("spatial_probes", "spapros_probes"),
    "cluster_de": ("post_clustering", "cluster_de"),
    "choir_clustering": ("post_clustering", "choir_clustering"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        submod, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{submod}", __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
