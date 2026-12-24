#!/usr/bin/env python3
"""Standalone Two-Pass CBMC + Bitwuzla & Concrete ASan/UBSan Proof Runner for `sscm-methods`."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

CBMC_DIR = Path(__file__).resolve().parent
PROOF_FILE = CBMC_DIR / "proof_methods_sorts_and_kernels.c"


@dataclass(frozen=True)
class HarnessSpec:
    name: str
    unwind: int
    defines: tuple[str, ...] = ()
    unwindset: tuple[str, ...] = ()


_SORT_MEM_UNWIND = (
    "methods_cbmc_memcpy_bytes.0:65",
    "methods_cbmc_memset_bytes.0:65",
)

_WCX_UNWIND = (
    "sscm_wilcoxon_slab_core.0:4",
    "sscm_wilcoxon_slab_core.1:2",
    "sscm_wilcoxon_slab_core.2:3",
    "sscm_wilcoxon_slab_core.3:2",
    "mock_parallel_for.0:3",
    "mock_decode_row_f64.0:3",
    "collect_slot_err.0:4",
    "wcx_pass0_item.0:4",
    "wcx_pass0_item.1:3",
    "wcx_pass1_item.0:3",
    "wcx_pass1_item.1:3",
    "wcx_pass1_item.2:4",
    "wcx_sort_insertion.0:3",
    "wcx_sort_insertion.1:3",
    "wcx_pass2_item.0:3",
    "wcx_pass2_item.1:4",
    "wcx_pass2_item.2:4",
    "wcx_pass2_item.3:3",
    "wcx_pass2_item.4:4",
    "wcx_pass2_item.5:3",
    "wcx_pass2_item.14:4",
    "wcx_pass2_item.15:3",
    "wcx_pass2_item.16:4",
    "wcx_pass2_item.17:3",
    "wcx_pass2_item.18:4",
    "wcx_pass2_item.19:3",
    "wcx_pass2_item.20:4",
    "wcx_pass2_item.21:3",
    "wcx_pass2_item.22:4",
    "wcx_pass2_item.23:3",
    "wcx_pass2_item.24:4",
    "ref_dense_wilcoxon.0:3",
    "ref_dense_wilcoxon.1:3",
    "ref_dense_wilcoxon.9:4",
    "ref_dense_wilcoxon.10:3",
    "ref_dense_wilcoxon.11:3",
    "ref_dense_wilcoxon.12:3",
    "ref_dense_wilcoxon.13:4",
    "ref_dense_wilcoxon.14:4",
    "ref_dense_wilcoxon.15:3",
    "ref_dense_wilcoxon.16:3",
    "harness_methods_wilcoxon.0:4",
    "harness_methods_wilcoxon.1:5",
)

HARNESSES: tuple[HarnessSpec, ...] = (
    HarnessSpec(
        "harness_methods_morans_i",
        unwind=6,
        defines=("SSCM_MORAN_PART=1",),
        unwindset=("sscm_morans_i_sparse_core.1:8", "sscm_morans_i_sparse_core.2:17"),
    ),
    HarnessSpec(
        "harness_methods_morans_i",
        unwind=6,
        defines=("SSCM_MORAN_PART=2",),
        unwindset=("sscm_csr_morans_slab_core.1:8", "sscm_csr_morans_slab_core.2:17"),
    ),
    HarnessSpec("harness_wcx_sort_u32", unwind=6, unwindset=_SORT_MEM_UNWIND),
    HarnessSpec("harness_wcx_sort_sz", unwind=6, unwindset=_SORT_MEM_UNWIND),
    HarnessSpec("harness_wcx_f64_order_key", unwind=4),
    HarnessSpec(
        "harness_methods_wilcoxon",
        unwind=6,
        defines=("SSCM_WCX_REF=-1",),
    ),
    *(
        HarnessSpec(
            "harness_methods_wilcoxon",
            unwind=6,
            defines=(f"SSCM_WCX_REF={wr}", f"SSCM_WCX_TIE={tc}"),
            unwindset=_WCX_UNWIND,
        )
        for wr in (0, 1)
        for tc in (0, 1)
    ),
)


def run_concrete() -> int:
    cc = shutil.which("clang") or "cc"
    out_bin = Path("/tmp") / f"sscm_methods_cbmc_concrete_{os.getpid()}"
    cmd = [
        cc,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=all",
        str(PROOF_FILE),
        "-o",
        str(out_bin),
        "-lm",
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(out_bin)], capture_output=True, text=True, check=False)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def _run_one(cbmc: str, h: HarnessSpec, timeout_sec: int) -> tuple[bool, str]:
    base_args = [
        cbmc,
        "--bitwuzla",
        "--object-bits",
        "16",
        "--max-field-sensitivity-array-size",
        "64",
        "--malloc-fail-assert",
        "--no-malloc-may-fail",
        "--drop-unused-functions",
        "--slice-formula",
        "--unwind",
        str(h.unwind),
        *(["--unwindset", ",".join(h.unwindset)] if h.unwindset else []),
        "--function",
        h.name,
        *(f"-D{d}" for d in h.defines),
        str(PROOF_FILE),
    ]
    pass_a = [
        *base_args,
        "--bounds-check",
        "--pointer-check",
        "--memory-leak-check",
        "--div-by-zero-check",
        "--signed-overflow-check",
        "--undefined-shift-check",
        "--pointer-overflow-check",
        "--unwinding-assertions",
    ]
    t0 = time.perf_counter()
    try:
        ra = subprocess.run(pass_a, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired:
        return False, f"[TIMEOUT_PASS_A] {h.name} {list(h.defines)} (>{timeout_sec}s)"
    if ra.returncode != 0 or "VERIFICATION SUCCESSFUL" not in (ra.stdout + ra.stderr):
        return False, f"[FAIL_PASS_A] {h.name} {list(h.defines)}: {(ra.stdout + ra.stderr)[-450:]}"
    pass_b = [*base_args, "-DSSCM_CBMC_COVER_PASS=1", "--cover", "cover"]
    try:
        rb = subprocess.run(pass_b, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired:
        return False, f"[TIMEOUT_PASS_B] {h.name} {list(h.defines)} (>{timeout_sec}s)"
    m = re.search(r"\*\*\s*(\d+)\s+of\s+(\d+)\s+covered", rb.stdout + rb.stderr)
    dt = time.perf_counter() - t0
    if not m or int(m.group(1)) != int(m.group(2)) or int(m.group(2)) == 0:
        return False, f"[FAIL_PASS_B] {h.name} {list(h.defines)}: cover={m.groups() if m else None}"
    return True, f"[PASS] {h.name} {list(h.defines)} covers={m.group(1)}/{m.group(2)} time={dt:.2f}s"


def run_formal(timeout_sec: int, jobs: int, flt: str | None = None) -> int:
    cbmc = shutil.which("cbmc") or "/opt/homebrew/bin/cbmc"
    failures = 0
    sel = [h for h in HARNESSES if not flt or flt in f"{h.name} {' '.join(h.defines)}"]
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [pool.submit(_run_one, cbmc, h, timeout_sec) for h in sel]
        for fut in as_completed(futs):
            ok, msg = fut.result()
            print(msg, flush=True)
            if not ok:
                failures += 1
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concrete", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--filter", type=str, default=None)
    args = ap.parse_args()
    if args.concrete:
        return run_concrete()
    return run_formal(args.timeout, args.jobs, args.filter)


if __name__ == "__main__":
    raise SystemExit(main())
