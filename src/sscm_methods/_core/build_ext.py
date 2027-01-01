"""Prebuilt extension loader with on-demand source-checkout compiler fallback for `sscm_methods._core`.

In installed wheels (`pip install sscm-methods`), imports precompiled `cp311-abi3` C extensions directly
without invoking a compiler or writing to `site-packages`. In unbuilt git checkouts (`PYTHONPATH=src`),
compiles C extensions on demand when `.c`/`.h` sources are present and newer than any local `.so`.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tempfile
from types import ModuleType

CORE_DIR = Path(__file__).resolve().parent


def _source_max_mtime(c_path: Path) -> float:
    hdr_paths = (CORE_DIR / "common.h", CORE_DIR / "methods_core.h", CORE_DIR / "sscm_c_api.h")
    mtimes = [c_path.stat().st_mtime]
    for hp in hdr_paths:
        if hp.is_file():
            mtimes.append(hp.stat().st_mtime)
    return max(mtimes)


def load_or_build_c_module(mod_stem: str, c_filename: str) -> ModuleType:
    """Import prebuilt `sscm_methods` C extension, falling back to local compilation in unbuilt source trees."""
    fullname = "sscm_methods._ext" if mod_stem == "_ext" else f"sscm_methods._core.{mod_stem}"
    if fullname in sys.modules:
        return sys.modules[fullname]

    c_path = CORE_DIR / c_filename
    spec = importlib.util.find_spec(fullname)
    if spec is not None and spec.origin is not None:
        origin_p = Path(spec.origin)
        if not c_path.is_file():
            return importlib.import_module(fullname)
        if origin_p.is_file() and origin_p.stat().st_mtime >= _source_max_mtime(c_path):
            return importlib.import_module(fullname)

    if not c_path.is_file():
        return importlib.import_module(fullname)

    so_path = CORE_DIR / f"{mod_stem}.abi3.so"
    if not so_path.is_file() or so_path.stat().st_mtime < _source_max_mtime(c_path):
        so_path = build_c_module(mod_stem, c_filename)

    loader = importlib.machinery.ExtensionFileLoader(fullname, str(so_path))
    mod_spec = importlib.util.spec_from_loader(fullname, loader)
    if mod_spec is None:
        raise ImportError(f"Could not create ModuleSpec for {so_path}")
    module = importlib.util.module_from_spec(mod_spec)
    loader.exec_module(module)
    sys.modules[fullname] = module
    return module


def build_c_module(mod_stem: str, c_filename: str) -> Path:
    c_path = CORE_DIR / c_filename
    out_dir = CORE_DIR
    if not os.access(CORE_DIR, os.W_OK):
        uid = getattr(os, "getuid", lambda: 0)()
        out_dir = Path(tempfile.gettempdir()) / f"sscm_methods_ext_{uid}"
        out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"{mod_stem}.abi3.so"
    inc_dir = sysconfig.get_path("include")
    cc = "clang" if platform.system() == "Darwin" else "cc"

    cmd = [
        cc,
        "-O3",
        "-std=gnu11",
        "-pthread",
        "-fvisibility=hidden",
        "-ffp-contract=off",
        "-DPy_LIMITED_API=0x030B0000",
        "-Wall",
        "-Wextra",
        f"-I{inc_dir}",
        f"-I{CORE_DIR}",
    ]
    if platform.system() == "Darwin":
        cmd.extend([
            "-DACCELERATE_NEW_LAPACK",
            "-bundle",
            "-undefined",
            "dynamic_lookup",
            "-framework",
            "Accelerate",
        ])
    else:
        cmd.extend(["-shared", "-fPIC", "-fno-math-errno"])
        for inc_cblas in ("/usr/include/x86_64-linux-gnu", "/usr/include/openblas", "/usr/include"):
            if (Path(inc_cblas) / "cblas.h").exists():
                cmd.extend([f"-I{inc_cblas}", "-DSM_USE_OPENBLAS=1"])
                break

    extra_libs = ["-lm"]
    if any(arg == "-DSM_USE_OPENBLAS=1" for arg in cmd):
        extra_libs.insert(0, "-lopenblas")
    cmd.extend([str(c_path), *extra_libs, "-o", str(so_path)])
    subprocess.run(cmd, check=True)
    if platform.system() == "Darwin":
        subprocess.run(["codesign", "-s", "-", "-f", str(so_path)], check=True)
    return so_path
