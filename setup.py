"""Build configuration for `sscm-methods` C extension modules (`Py_LIMITED_API = 0x030B0000`).

Compiles prebuilt `cp311-abi3` binary wheels across Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`),
and Windows (`x86_64`) so end users never require a C compiler or Python headers at runtime.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
CORE_DIR = Path(__file__).resolve().parent / "src" / "sscm_methods" / "_core"
CORE_HEADERS = [f"src/sscm_methods/_core/{p.name}" for p in sorted(CORE_DIR.glob("*.h"))]

unix_args = ["-O3", "-std=gnu11", "-pthread", "-fvisibility=hidden", "-ffp-contract=off"]
msvc_args = ["/O2", "/std:c17", "/fp:precise", "/W3", "/wd4146", "/wd4244", "/wd4267"]
clang_cl_args = ["/O2", "/std:c17", "/clang:-ffp-contract=off", "-Wno-unused-function"]


class BuildExt(build_ext):
    """Cross-platform compiler flags across GCC, Clang, Apple Accelerate, MSVC, and clang-cl."""

    def build_extensions(self) -> None:
        msvc = self.compiler.compiler_type == "msvc"
        clang_cl = False
        if msvc:
            if not self.compiler.initialized:
                self.compiler.initialize()
            cc = os.environ.get("SSCM_METHODS_CC")
            if cc:
                self.compiler.cc = shutil.which(cc) or cc
            clang_cl = "clang" in os.path.basename(self.compiler.cc).lower()
        extra = os.environ.get("SSCM_METHODS_CFLAGS", "").split()

        for ext in self.extensions:
            if clang_cl:
                ext.extra_compile_args = clang_cl_args + extra
            elif msvc:
                ext.extra_compile_args = msvc_args + extra
            elif sys.platform == "darwin":
                ext.extra_compile_args = [
                    *unix_args,
                    "-DACCELERATE_NEW_LAPACK",
                    "-Wno-unguarded-availability-new",
                    *extra,
                ]
                ext.extra_link_args = ["-framework", "Accelerate"]
            else:
                ext.extra_compile_args = [*unix_args, "-fno-math-errno", *extra]
                ext.extra_link_args = ["-pthread"]
                ext.libraries = ["m"]
        super().build_extensions()


def make_ext(mod_qualname: str, c_file: str) -> Extension:
    macros: list[tuple[str, str]] = []
    if not FREE_THREADED:
        macros.append(("Py_LIMITED_API", "0x030B0000"))
    return Extension(
        mod_qualname,
        sources=[f"src/sscm_methods/_core/{c_file}"],
        depends=CORE_HEADERS,
        include_dirs=["src/sscm_methods/_core"],
        define_macros=macros,
        py_limited_api=not FREE_THREADED,
    )


ext_modules = [
    make_ext("sscm_methods._ext", "methods_ext.c"),
    make_ext("sscm_methods._core._c_glm_gam", "c_glm_gam.c"),
    make_ext("sscm_methods._core._c_perturb_nhood", "c_perturb_nhood.c"),
    make_ext("sscm_methods._core._c_manifold_neural", "c_manifold_neural.c"),
    make_ext("sscm_methods._core._c_combinatorial", "c_combinatorial.c"),
]

options = {} if FREE_THREADED else {"bdist_wheel": {"py_limited_api": "cp311"}}
setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExt}, options=options)
