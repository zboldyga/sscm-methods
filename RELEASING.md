# Versioning & Release Process (`sscm-methods`)

Internal release checklist for `sscm-methods`.

## 1. Version Locations

Update both locations together on every release `<X.Y.Z>`:

- `pyproject.toml` → `version = "<X.Y.Z>"` (and check `sscm>=...` dependency floor if a newer `sscm` release is required)
- `src/sscm_methods/__init__.py` → `__version__ = "<X.Y.Z>"`
- `tests/test_sscm_only_and_repo_guardrails.py` → version assertion in `test_public_release_metadata_guardrails`

## 2. Precompiled Wheel Architecture (`cp311-abi3`)

`setup.py` compiles all five C extensions (`sscm_methods._ext`, `_c_glm_gam`, `_c_perturb_nhood`, `_c_manifold_neural`, `_c_combinatorial`) using Python's Stable ABI (`Py_LIMITED_API = 0x030B0000`), producing one prebuilt wheel per OS/CPU architecture across Python 3.11+:

- Linux `x86_64` (`manylinux`) & Linux `aarch64` (`manylinux`)
- macOS `arm64` (Apple Silicon) & macOS `x86_64` (Intel)
- Windows `x86_64` (`win_amd64`)
- Source distribution (`.tar.gz` sdist)

## 3. Publishing to PyPI & GitHub

1. **Publish `sscm` first:** Ensure the required `sscm` version (e.g., `sscm==0.1.0`) is already live on [pypi.org](https://pypi.org) before running `sscm-methods` CI or wheel builds.
2. **Configure Trusted Publishing on PyPI** (<https://pypi.org/manage/account/publishing/>):
   - PyPI Project Name: `sscm-methods`
   - Owner: `zboldyga`
   - Repository: `sscm-methods`
   - Workflow filename: `release.yml`
   - Environment name: `pypi`
3. **Dry-run before tagging:** Trigger `.github/workflows/release.yml` manually via **Actions → Run workflow** (`workflow_dispatch`) to verify all five platform wheels and the sdist build and pass tests cleanly.
4. **Tag and publish the GitHub Release** (automatically triggers `publish_pypi` in `release.yml`):
   ```bash
   git tag -a v0.1.0 -m "sscm-methods v0.1.0"
   git push origin v0.1.0
   ```
