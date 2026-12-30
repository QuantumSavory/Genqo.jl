# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Genqo.jl models hybrid Gaussian / non-Gaussian CV quantum optics. It is useful for problems such as modeling entangled photon sources, general GBS-based multimode state preparation, and photonic quantum computing.

Genqo provides an interface for working with non-Gaussian projections of Gaussian states in a computationally efficient manner. When a Gaussian state is projected onto a specific measurement outcome, an intermediate object is created that looks and feels like a density matrix. Methods on this intermediate type implement a closed form involving a matrix Hafnian, which is handed off to [TheEggman.jl](https://github.com/QuantumSavory/TheEggman.jl) for fast evaluation. This approach sidesteps any computations involving truncated infinite-dimensional density operators, which are slow, memory-intensive, and inexact. 

Requires Julia 1.12. The repo uses Julia workspaces: the root `Project.toml` declares `test/`, `docs/`, and `benchmark/` as workspace projects.

## Commands

Common tasks are in the `justfile`:

- `just install` — instantiate root/test/docs/benchmark Julia projects and set up the Python venv (`python/.venv`) with the wrapper and reference package
- `just test` — Julia test suite (what CI's Julia job runs via `Pkg.test()`): TestItemRunner `@testitem`s in `test/test_*.jl` validating the v2 framework against v1 ground truth in `test/data/ground_truth.jld2`
- `just ground-truth` — regenerate that JLD2 from `test/ground_truth/` (deterministic, fixed `StableRNG` seed in `test/gt_common.jl`); rerun and commit only when the parameter sets change
- `just bench [func]` — Julia regression benchmarks (`benchmark/benchmarks.jl`), e.g. `just bench project.tr`; `func` is a substring filter
- `just asv <rev>` — AirspeedVelocity.jl regression benchmarks against previous commits (same suite)
- `just test-py` — pytest comparison suite validating the v1 legacy code against the reference Python implementation, plus a precision report (writes to `.benchmarks/`)
- `just bench-py [func]` — Julia vs Python benchmarks (`test/python/bench.jl`), e.g. `just bench-py spdc.spin_density_matrix`
- `just build-docs` — build Documenter docs
- `just bump patch|minor|major` — version bump via bump-my-version

To run a subset of test items without the full suite, use a filter with TestItemRunner in the test project, e.g.:

```sh
julia --project=test -e 'using TestItemRunner; TestItemRunner.run_tests("."; filter=ti->occursin("ZALM", ti.name))'
```

CI (`.github/workflows/ci.yml`) runs the Julia tests on PRs to main. The Python comparison tests (`.github/workflows/python-comparison.yml`) run only when legacy/Python-reference code is touched (`src/legacy/`, `test/python/`, `test/genqo_old_pkg/`, `python/`) or when dispatched manually from the Actions tab (`gh workflow run python-comparison.yml`).

## Architecture

`src/Genqo.jl` contains two generations of code:

### v2 generalized framework (top-level `Genqo`, under active development)

Built on [Gabs.jl](https://github.com/QuantumSavory/Gabs.jl) `GaussianState`/`GaussianUnitary` types (note: Gabs uses the ħ=2 convention; covariance matrices are rescaled by `st.ħ` before use). Four files:

- `src/wick.jl` — the computational core: evaluates Gaussian moments by Wick contraction. Symbolic moment polynomials (Nemo `MPoly` over `ComplexField`) are precompiled by `extract_W_terms` into `WTerms`, a heterogeneous tuple of buckets grouped by the number of distinct variables in a monomial, so the evaluator `W(::WTerms, invA)` is type-stable. `WBucketSM{N}` holds multilinear monomials and `WBucketRM{N}` monomials with a repeated variable (their powers in `rpt`); each stores one monomial per row of an `indices` matrix. Each monomial's contraction is a hafnian of the matching submatrix of `invA` (`hafnian`/`hafnian_repeated` from TheEggman.jl), far cheaper than the `wick_partitions` enumeration that `wick_out` and `W(::MPoly, invA)` still use.
- `src/projectors.jl` — `project(state, ::ClickProjector; η)` implements photon-number-resolved detection with per-mode loss on a pure Gaussian state, returning a `ProjectedPureGaussianState`. `ClickProjector` (built from a pattern vector such as `ClickProjector([1, :])`, `Colon` = traced-out mode) is a sum of click-pattern projectors: only `+` is allowed (idempotence-preserving; no scalar multiples), traceout placement must agree across summed patterns, and `tr`/`dot` are additive over patterns. `ClickStateKet`/`ClickStateBra` (built with `clicks`, non-negative patterns only) are superpositions with a bra-ket algebra (`dot`, `adjoint`, `+`, scalar `*`, `norm`) used as targets for matrix elements. `tr` gives success probability, `dot(bra, projected_state, ket)` gives density-matrix elements, `fidelity` their ratio, `to_fock` builds a QuantumOpticsBase `Operator` on the unmeasured modes, and `duankimble`/`emissiveload` give the spin density matrix of quantum memories loaded from the unmeasured modes. These evaluation functions take an `engine::HybridProjectionEngine` keyword (default: `get_default_engine(nmodes)`). `_invA`/`_invA_UL` build the inverse of the Gaussian contraction kernel from the covariance matrix, folding detector loss (η) and traced-out modes into it. Compiled moment polynomials are memoized in the engine's `C_poly_cache`/`C_poly_cache_ext` behind `ReentrantLock`s.
- `src/lazy.jl` — `LazyDensityMatrix`, the matrix behind the `Operator`s returned by `duankimble`/`emissiveload`: entries are computed on first access and memoized (`ncomputed` counts them), so reading a few elements contracts only those. Arithmetic with scalars and other `LazyDensityMatrix`es stays lazy; `tr`, `diag`, `dot`, `entropy_vn`, `entropy_renyi` and `exp` are overloaded to touch only the entries they need or to materialize once.
- `src/unitaries.jl` — extra Gaussian unitaries (`modeswap`, `greenmachine`) in the Gabs style, each implemented for both `QuadPairBasis` (qpqp ordering) and `QuadBlockBasis` (qqpp ordering).

### v1 legacy code (`src/legacy/`, submodules `tools`, `tmsv`, `spdc`, `zalm`, `sigsag`)

Each source model is a self-contained submodule with a parameter struct (e.g. `zalm.ZALM`) and functions like `covariance_matrix`, `spin_density_matrix`, `probability_success`, `fidelity`. These are now thin wrappers over the v2 framework: a private `_state(μ)` builds the source as a Gabs `GaussianState` (tutorial style — `eprstate`/`modeswap`/`beamsplitter`/`vacuumstate` in `QuadBlockBasis`, squeezing phase θ=π to match the legacy sign convention), and each metric is read off a `project`ion of it via `tr`/`dot`/`fidelity`/`duankimble`. ZALM's dark-count model has no v2 equivalent and is expressed as a weighted sum of `tr` over the heralding patterns a real photon can be missing from.

Two legacy conventions survive: `tmsv` and `spdc` report covariance matrices in qpqp ordering (`tools.reorder` converts to qqpp, `tools._unreorder` back), `zalm` and `sigsag` in qqpp; and all four use ħ=1, so a reported matrix is `st.covar ./ st.ħ`. Wrap one with `legacy_state` from `test/gt_common.jl` to feed it back to v2 `project`.

This is the code path the Python wrapper and the comparison suites exercise, and it is validated numerically against `test/genqo_old_pkg`.

### The ground-truth oracle (`test/ground_truth/`)

`test/ground_truth/GenqoV1.jl` holds the original v1 implementation of all five legacy submodules, frozen at commit 8d75cae — the last revision before `src/legacy/` became a v2 wrapper. It is the independent oracle behind `test/data/ground_truth.jld2`: it builds covariance matrices by hand, assembles `A = k_function_matrix(cov) + loss_matrix` and inverts it whole, and contracts hand-written moment polynomials, sharing nothing with v2 but the Wick evaluator in `src/wick.jl`. Only `test/generate_ground_truth.jl` should reference it, always qualified as `GenqoV1.<source>` so it cannot be confused with the identically-named `Genqo.<source>` submodules. Treat it as frozen: if v2 disagrees with it, v2 is what changed.

### Performance conventions

Hot paths avoid heap allocation and dynamic dispatch: degree-typed buckets, recursive tuple iteration instead of `for` over heterogeneous tuples, `view`s instead of submatrix copies, `@inbounds` in inner loops, and caching of Wick partitions and compiled polynomials. When touching `wick.jl` or moment-polynomial code, preserve type stability and check for regressions with `just asv <rev>` or `just bench`.

## Conventions

- Docs are built with `checkdocs = :exports` — every exported symbol needs a docstring or the docs build fails. New modules must be added to `modules` in `docs/make.jl`.
- `CHANGELOG.md` follows Keep a Changelog; concisely record notable changes under `[Unreleased]`. If a particular change only affects a part of the code that has not yet made it to a versioned release, don't bother including it — the changelog is only for recording changes to released code.
- Version lives in `Project.toml` and `python/pyproject.toml`, kept in sync by bump-my-version (`just bump`).
- Tutorials in `docs/tutorial/` are plain Julia scripts and notebooks used as working examples during development.
