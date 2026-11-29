"""Unified fast benchmark runner for all 16 methods in `sscm-methods` (`de` + `markers`).

Runs each of the four benchmark suites sequentially on small realistic datasets (~seconds per method,
with slow reference baselines capped at <= 25-30s and extrapolated) and prints a consolidated table.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


BENCH_DIR = Path(__file__).resolve().parent
SUITES = [
    ("Stream 1: Multi-Donor NB-GLMM, Hurdle (MAST), & Trajectory GAMs", BENCH_DIR / "bench_de_mixed_hurdle_gam.py"),
    ("Stream 2: Perturb-seq CRT, Neighborhood DE, & Generative scVI DE", BENCH_DIR / "bench_de_perturb_nhood_scvi.py"),
    ("Stream 3: Manifold (geneBasis, SCMER) & Neural (PERSIST) Panels", BENCH_DIR / "bench_markers_manifold_neural.py"),
    ("Stream 4: Combinatorial Markers & Post-Clustering Inference", BENCH_DIR / "bench_markers_combinatorial_postcluster.py"),
]


def main() -> None:
    t0 = time.perf_counter()
    for title, script in SUITES:
        print(f"\n{'=' * 88}\n{title}\n{'=' * 88}", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)
    elapsed = time.perf_counter() - t0
    print(f"\nAll 4 benchmark suites completed in {elapsed:.2f} s.")


if __name__ == "__main__":
    main()
