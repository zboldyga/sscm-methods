"""On-demand / build-time C11 (`Py_LIMITED_API=0x030B0000`) compiler helper for `sscm_methods._core`.

Compiles individual C11 modules (`c_glm_gam.c`, `c_perturb_nhood.c`, `c_manifold_neural.c`,
`c_combinatorial.c`) cleanly with `clang -O3 -std=gnu11 -pthread` (+ Apple `Accelerate` on macOS)
without requiring `setuptools` at runtime.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import ModuleType

CORE_DIR = Path(__file__).resolve().parent


def load_or_build_c_module(mod_stem: str, c_filename: str) -> ModuleType:
    """Import `sscm_methods._core.<mod_stem>` from `<mod_stem>.abi3.so`, compiling if missing or stale."""
    c_path = CORE_DIR / c_filename
    so_path = CORE_DIR / f"{mod_stem}.abi3.so"
    hdr_paths = (CORE_DIR / "common.h", CORE_DIR / "methods_core.h", CORE_DIR / "sscm_c_api.h")

    need_build = not so_path.is_file()
    if not need_build and c_path.is_file():
        so_mtime = so_path.stat().st_mtime
        if c_path.stat().st_mtime > so_mtime or any(hp.is_file() and hp.stat().st_mtime > so_mtime for hp in hdr_paths):
            need_build = True

    if need_build:
        build_c_module(mod_stem, c_filename)

    fullname = f"sscm_methods._core.{mod_stem}"
    if fullname in sys.modules:
        return sys.modules[fullname]
    loader = importlib.machinery.ExtensionFileLoader(fullname, str(so_path))
    spec = importlib.util.spec_from_loader(fullname, loader)
    if spec is None:
        raise ImportError(f"Could not create ModuleSpec for {so_path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    sys.modules[fullname] = module
    return module


def build_c_module(mod_stem: str, c_filename: str) -> Path:
    c_path = CORE_DIR / c_filename
    so_path = CORE_DIR / f"{mod_stem}.abi3.so"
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
        cmd.extend(["-shared", "-fPIC", "-march=native", "-fno-math-errno"])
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
