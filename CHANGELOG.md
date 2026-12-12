# Changelog

## Unreleased

### Changed
- **One solar mass everywhere.** New `grav::constants` module (`C`, `G`,
  `GM_SUN`, `MSUN`, `MTSUN`, `MSUN_LEGACY`) is the single source of truth.
  `MSUN` is now the IAU 2015 Resolution B3 nominal GM☉ divided by the
  CODATA 2018 G, 1.9884098706980507e30 kg: bit-for-bit LALSuite's
  `LAL_MSUN_SI`, and astropy's `M_sun` to one ulp.  It replaces
  1.988416e30 kg in the CLI, the C header, C++/Fortran/Go, Julia, R, WASM,
  the docs and examples (3.1×10⁻⁶ relative change).  `transform_precessing_spins`
  already used the LAL value; now everything does.
- The old value stays available as `MSUN_LEGACY` in every binding
  (`GRAV_MSUN_LEGACY` in C), and the CLI takes `--legacy-msun`.
- Python exposes `libgrav.MSUN`, `libgrav.MSUN_LEGACY` and `libgrav.constants`,
  read from the compiled Rust core.
- CI runs `scripts/check_constants.py`, which fails if any binding's literal
  copy of a constant differs from `crates/grav/src/constants.rs`.
- New docs page `docs/theory/constants.md` explains the choice.

### Fixed
- **`chi_p` secondary-spin weight.** It was q(3+4q)/(4(1+q)) and is now
  Hannam et al. (2014)'s B2 m2²/(B1 m1²) = q(4q+3)/(4+3q).  The old weight was
  7/8 at q = 1, so χ_p from an in-plane secondary spin was too small by up to
  12.5%.  **χ_p values change** wherever the secondary term wins.  The fix is
  in the Rust core (and so every binding), the JAX VJP and the theory docs.
- **JAX gradient of `masses_from_chirp_mass_q`.** ∂m2/∂Mc had a spurious
  M/(1+q) term (dimensionally a mass, where the derivative is dimensionless),
  so gradients through this transform were wrong.
- **Python units.** `to_dimensionless` now converts quantities (e.g. percent)
  and raises if they are not dimensionless.  Previously the bare magnitude was
  passed through, so `0.5 * u.kg` was accepted as a spin.
- **Python array lengths.** Every Rust kernel raises `ValueError` on input
  arrays of different lengths.  Previously some truncated silently to the
  shortest array and others panicked.
- `G_SI` doc comment: the value is CODATA 2018, not 2014.

### Physical-consistency tests
- New `crates/grav/tests/physics.rs`: mass-scaling homogeneity (dimensional
  analysis in G = c = 1), an independent geometric-units check of
  `orbital_angular_momentum`, label-exchange symmetry (including χ_p at
  q = 1), equal-mass and test-mass limits, agreement with Hannam et al.'s
  B1/B2 form of χ_p, Kerr bounds, rotation invariants and 2π-periodicity of
  `transform_precessing_spins`, the (Mc, q) → (m1, m2) Jacobian m1²/Mc, and
  agreement between the two inverse mass transforms.
- Unit test that G, M_sun and T_sun = G M_sun / c³ are mutually consistent
  with the IAU 2015 nominal G M_sun.
- Python: `tests/test_jax_grads.py` checks every hand-written JAX VJP against
  central finite differences of the Rust kernels; `tests/test_units.py`
  covers unit conversion, wrong-dimension rejection and length checks.

### Release pipeline fixes (found by the `v0.1.0-rc.1` dry run)
- macOS x86_64 C library and CLI are cross-compiled from `macos-latest`; the
  `macos-13` runner image no longer exists, so those jobs queued forever.
- Python wheels use the stable ABI (`abi3-py310`): one wheel per platform covers
  Python >= 3.10.  This fixes the manylinux build ("couldn't find any python
  interpreters") and means macOS/Windows wheels are no longer tied to the single
  interpreter on the runner.
- Removed the `docker`-in-container QEMU step that broke the aarch64 wheel; it
  is cross-compiled by the manylinux cross image instead.
- The npm package now includes the compiled TypeScript wrappers
  (`grav-wasm/libgrav`, `grav-wasm/binary`) with subpath exports
  (`scripts/finish_wasm_pkg.py`); previously wasm-pack's `files` list omitted them.

### R package
- Now self-contained: the Rust sources are vendored into `bindings/r/src/rust`
  (`scripts/vendor_r.py`) and compiled and statically linked at install time, so
  `R CMD build` tarballs install anywhere with a Rust toolchain (r-universe
  ready).  `GRAV_LIB` still links a prebuilt shared library.
- `grav-capi` also builds as a `staticlib`.

### CI
- R job builds and installs from a source tarball and checks the vendored sources are in sync.
- R job installs testthat from the default (binary) repository and fails loudly if it is missing.

### Release pipeline
- Fixed the PyPI publish action (`pypa/gh-action-pypi-publish`).
- The git tag is the single source of truth for the version: every release job
  stamps it into all manifests with `scripts/set_version.py` (so there is no
  need to bump five files by hand), after a pre-flight job checks the tag and
  runs the core tests.
- A single job creates the GitHub Release; wheels, sdist, C libraries and CLI
  binaries are attached to it. Nothing is published until every build succeeds.
- Added crates.io publishing of the `grav` crate.
- C library and CLI archives now also built for Linux aarch64 and macOS x86_64.
- Added `LICENSE-MIT` / `LICENSE-APACHE` and crate metadata.
