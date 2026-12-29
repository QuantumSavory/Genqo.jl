# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-12-28

Genqo 2.0 adds a general framework for photon-number-resolved projections of Gaussian states, built on [Gabs.jl](https://github.com/QuantumSavory/Gabs.jl). The v1 source modules (`tmsv`, `spdc`, `zalm`, `sigsag`) are still available, and are now implemented on top of it.

### Breaking

- The Wick evaluator moved from `tools` to the top-level module: `tools.W`, `tools.wick_out`, `tools.extract_W_terms` and `tools.WTerms` are now `Genqo.W`, `Genqo.wick_out`, `Genqo.extract_W_terms` and `Genqo.WTerms`, and `tools.WBucket` and `tools.wick_partitions` are gone. Moment polynomials now have an α and a β variable per mode instead of q and p, so polynomials and inverse A-matrices built for 1.2.0 do not carry over, and `wick_out(moment, invA)` no longer takes a `coef` argument.
- Removed the v1 A-matrix machinery that the legacy modules no longer use: `tools.k_function_matrix`, `tmsv.loss_matrix_pgen`, `{spdc,zalm,sigsag}.loss_bsm_matrix_fid`, `{zalm,sigsag}.loss_bsm_matrix_pgen`, `spdc.loss_bsm_matrix_trace`, `{spdc,zalm}.dmijZ`, and the per-module `moment_vector`/`moment_terms` caches. The corresponding Python wrapper methods and `genqo.k_function_matrix` are gone as well.
- `tools.reorder` accepts only a `Matrix{Float64}`, no longer a `BlockDiagonal`.
- `spdc.fidelity` returns larger values than 1.2.0 did whenever ηᵗηᵈ < 1 (see Fixed).
- `spdc.spin_density_matrix` and `zalm.spin_density_matrix` return smaller values than 1.2.0 did when a loaded mode's `nvec` entry is 2 or more (see Fixed).

### Added

- A framework for photon-number-resolved projections of pure Gabs `GaussianState`s. Results are computed in closed form as hafnians, evaluated by [TheEggman.jl](https://github.com/QuantumSavory/TheEggman.jl), without truncated Fock-space density matrices.
  - `ClickProjector` describes a detection outcome, built from a pattern of photon numbers with `:` marking modes left unmeasured, such as `ClickProjector([1, 0, :])`. Projectors with the same unmeasured modes can be summed with `+`.
  - `project(state, Π; η)` applies a projector, with per-mode loss `η` (a vector, or one number for every mode), and returns a `ProjectedPureGaussianState`: an unnormalized density matrix on the unmeasured modes.
  - On a projected state, `tr` gives the success probability, `dot(bra, ρ, ket)` a density-matrix element, `fidelity` the fidelity to a target state, and `to_fock` the density matrix as a QuantumOpticsBase `Operator` in a truncated Fock basis.
  - `clicks` builds target states (`ClickStateKet`, and `ClickStateBra` via `'`), which can be superposed with `+` and scalar `*` and support `dot` and `norm`.
  - `duankimble` and `emissiveload` model Duan-Kimble and emissive loading of quantum memories, and return the memories' spin density matrix.
  - `LazyDensityMatrix` backs the operators that `duankimble` and `emissiveload` return: each entry costs a contraction, so it is computed only when first read (`ncomputed` counts them). Scalar multiples and sums of them stay lazy.
  - `HybridProjectionEngine` caches compiled moment polynomials and can be shared across threads. `get_default_engine` returns a shared engine for a given number of modes.
  - Gaussian unitaries `modeswap` and `greenmachine`, for both `QuadPairBasis` and `QuadBlockBasis`.
- API documentation for the framework. The reference pages for the v1 modules moved under "Legacy".
- All-Julia test suite validating the framework (projection, Wick kernels, click-state algebra, unitaries, `duankimble`) for ZALM, SPDC, TMSV, and SIGSAG against ground truth precomputed with the v1 legacy code. Ground truth lives in `test/data/ground_truth.jld2`, generated deterministically (fixed `StableRNG` seed) by `test/generate_ground_truth.jl` (`just ground-truth`). `duankimble` is also checked against the reference Python implementation (`just test-py`). The suite also runs Aqua.jl's package checks.
- `benchmark/benchmarks.jl`: lean regression benchmark suite (Wick contractions, v2 probability/fidelity/density-matrix calculations, legacy per-source headliners) with fixed parameters; used by `just bench` and `just asv`.

### Changed

- The legacy source modules (`tmsv`, `spdc`, `zalm`, `sigsag`) are now thin wrappers over the v2 framework: each builds its source as a Gabs `GaussianState` and computes its metrics through `project`/`tr`/`dot`/`fidelity`/`duankimble` instead of hand-rolled A-matrix construction and Wick bookkeeping. The public entry points (`covariance_matrix`, `probability_success`, `fidelity`, `spin_density_matrix`) keep their signatures and, except where noted under Fixed, return the same values to within floating-point round-off, verified against both `test/data/ground_truth.jld2` and the reference Python implementation.
- Reformulated the A matrix and the associated Wick contractions to operate directly in the [α β* α* β] basis instead of [qα pα qβ pβ]. This is an exponential speedup: it reduces the number of terms in the expanded moment polynomial from 2^N to 1.
- When the C polynomials contain only monomials in α and β*, only the upper-left 2N×2N block of A⁻¹ is computed, rather than building the entire 4N×4N A matrix and inverting it. This speeds up the A-matrix computation by 2.9-3.4× for N = 8, 12, 16.
- New dependencies on Gabs.jl, QuantumOpticsBase.jl and TheEggman.jl; the Nemo compat lower bound is now 0.56. BlockDiagonals.jl is no longer a dependency.
- Renamed justfile commands: `just test`/`just bench` now run the Julia test suite and the Julia benchmark suite; the Python comparison workflows moved to `just test-py`/`just bench-py` (the Julia half of the comparison benchmarks now lives in `test/python/bench.jl`).
- `just ground-truth` now regenerates `test/data/ground_truth.jld2` from `test/ground_truth/GenqoV1.jl`, the original v1 implementation frozen at commit 8d75cae.
- Various CI tweaks.

### Removed

- The `Publish to PyPI` workflow. Python wrapper support is being discontinued, so the wrapper under `python/` is no longer published to PyPI on tag pushes.

### Fixed

- `spdc.fidelity` was too small by a factor of (ηᵗηᵈ)² whenever ηᵗηᵈ < 1: it normalized by (ηᵗηᵈ)⁴ instead of (ηᵗηᵈ)². The reference Python implementation used by the comparison suite had the same error and was corrected to match.
- `spdc.spin_density_matrix` and `zalm.spin_density_matrix` were too large by a factor of ∏ nᵢ! over the loaded modes' `nvec` entries (all four for SPDC; 1, 2, 7 and 8 for ZALM) whenever one of them was 2 or more: projecting onto the Fock state |nᵢ⟩ lacked its 1/√nᵢ! on each side of ρ.
- The Python wrapper failed to import with recent juliacall releases: `juliacall.Pkg` was removed after 0.9.31 (now activated via Julia's own `Pkg`), and newer juliacall/PythonCall versions force Julia ≤ 1.11, incompatible with Genqo's Julia 1.12 requirement (juliacall is now pinned to 0.9.31).
- The `Release` workflow mangled release notes that contained text in backticks, and, once `CHANGELOG.md` had three versioned sections, would have appended every other older section to them as well. It now also refuses to run unless the first versioned section matches the version in `Project.toml`.

## [1.2.0] - 2026-04-30

### Added

- `tools.WTerms` and `tools.WBucket` types for more stable dispatch on precomputed moment polynomial terms by the fast `tools.W()` Wick evaluator. The goal of this is to improve `tools.W()` performance by avoiding heap memory where possible in storing the moment term list. It also allows for dispatch on n, the number of separate q-p variables appearing in a moment polynomial term, which avoids `tools.wick_partitions[n]` Dict lookup on every call to `tools.wick_out()`.

### Changed

- `sigsag` functions now rely on pre-computed terms of moment polynomials for improved speed.
- Wick partitions are now stored in an `Array{Int, 3}` instead of clunky `Vector{Vector{Tuple{Int,Int}}}` for better memory continuity.
- Benchmarking now saves .json files and plots under `.benchmarks/<ISO-timestamp>_<short-commit-hash>/` instead of overwriting `.benchmarks/py-bench.json`, `.benchmarks/jl-bench.json`, and `.benchmarks/benchmark_comparison.svg`.
- `just test` now calculates and reports absolute and relative error figures for each function and combination of parameters.

### Fixed

- `justfile` now updated to reflect Julia workspaces under `docs/` and `test/`.

## [1.1.0] - 2026-04-06

### Added

- Julia implementations of TMSV, SPDC, ZALM, and SIGSAG entangled photon sources
- Python wrapper using juliacall with attrs-based dataclasses
- Comparison test suite validating Julia against reference Python implementation
- Benchmark suite for Julia and Python performance comparison
- CI/CD workflows for testing, releasing, and publishing
- API documentation
