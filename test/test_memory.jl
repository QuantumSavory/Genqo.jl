# Normalization of the memory-loading density matrices. Each test checks an absolute value
# against an independent physical argument, since a wrong constant leaves every normalized
# quantity (fidelities, entropies) unchanged.

@testitem "emissiveload reduces to single-photon density-matrix elements" begin
    using Gabs
    using QuantumOpticsBase: dense
    using LinearAlgebra: dot

    # A memory emits exactly one photon, and the herald accepts exactly one photon in each of its
    # two (+) ports and none in its (−) ports, so its loaded pair must hold exactly one source
    # photon: in the pair's first mode when the memory's spin bit is 0 (photon emitted into the
    # second emission mode), in its second mode when the bit is 1. Each spin-spin entry is then a
    # single photon-photon element of the source, times 1/2 per memory for its spin-photon state
    # and 1/4 per memory for its beamsplitter amplitudes.
    pattern(r, n_mem) = reduce(vcat, [iszero((r >> (a - 1)) & 1) ? [1, 0] : [0, 1] for a in 1:n_mem])
    expected(ps, n_mem) = [dot(clicks(pattern(r, n_mem))', ps, clicks(pattern(s, n_mem)))
                           for r in 0:2^n_mem-1, s in 0:2^n_mem-1] ./ 8^n_mem

    # One memory, loaded with a heralded photon split unevenly across modes 2 and 3
    st1 = eprstate(QuadBlockBasis(2), asinh(√0.2), 0.3) ⊗ vacuumstate(QuadBlockBasis(1))
    apply!(st1, [2, 3], beamsplitter(QuadBlockBasis(2), 0.3))
    ps1 = project(st1, ClickProjector([1, :, :]); η = [0.9, 0.8, 0.7])
    @test dense(emissiveload(ps1)).data ≈ expected(ps1, 1)

    # Two memories, loaded from an SPDC-style source
    st2 = eprstate(QuadBlockBasis(4), asinh(√0.1), Float64(π))
    apply!(st2, [2, 4], modeswap(QuadBlockBasis(2)))
    ps2 = project(st2, ClickProjector([:, :, :, :]); η = [0.9, 0.8, 0.7, 0.95])
    @test dense(emissiveload(ps2)).data ≈ expected(ps2, 2)
end

@testitem "emissiveload of independent sources factorizes" begin
    using Gabs
    using QuantumOpticsBase: dense

    stA = eprstate(QuadBlockBasis(2), asinh(√0.05), 0.0)
    stB = eprstate(QuadBlockBasis(2), asinh(√0.2), 0.0)
    ηA, ηB = [0.9, 0.7], [0.6, 0.8]
    ρA = emissiveload(project(stA, ClickProjector([:, :]); η = ηA))
    ρB = emissiveload(project(stB, ClickProjector([:, :]); η = ηB))
    ρAB = emissiveload(project(stA ⊗ stB, ClickProjector([:, :, :, :]); η = vcat(ηA, ηB)))

    # Loading two memories from two independent sources is loading each memory separately
    # (memory 1 is the first tensor factor), success probabilities included
    @test dense(ρAB).data ≈ (dense(ρA) ⊗ dense(ρB)).data
end

@testitem "duankimble of independent sources factorizes" begin
    using Gabs
    using QuantumOpticsBase: dense

    stA = eprstate(QuadBlockBasis(2), asinh(√0.05), 0.0)
    stB = eprstate(QuadBlockBasis(2), asinh(√0.2), 0.0)
    ηA, ηB = [0.9, 0.7], [0.6, 0.8]
    psA = project(stA, ClickProjector([:, :]); η = ηA)
    psB = project(stB, ClickProjector([:, :]); η = ηB)
    psAB = project(stA ⊗ stB, ClickProjector([:, :, :, :]); η = vcat(ηA, ηB))

    # Loading two memories from two independent sources is loading each memory separately
    # (memory 1 is the first tensor factor), success probabilities included
    for (dA, dB) in (([1, 0], [1, 0]), ([0, 1], [1, 0]), ([1, 1], [0, 1]), ([2, 0], [0, 3]))
        ρAB = duankimble(psAB, vcat(dA, dB))
        @test dense(ρAB).data ≈ (dense(duankimble(psA, dA)) ⊗ dense(duankimble(psB, dB))).data
    end
end

@testitem "duankimble with one memory and one photon" begin
    using Gabs
    using QuantumOpticsBase: dense
    using LinearAlgebra: dot

    st = eprstate(QuadBlockBasis(2), asinh(√0.2), 0.3) ⊗ vacuumstate(QuadBlockBasis(1))
    apply!(st, [2, 3], beamsplitter(QuadBlockBasis(2), 0.3))
    ps = project(st, ClickProjector([1, :, :]); η = [0.9, 0.8, 0.7])

    # In spin branch 0 the outcome d counts photons in the loaded pair's (−) and (+) combinations,
    # in branch 1 in its (+) and (−) combinations, and each branch has weight 1/2 because the spin
    # starts in an equal superposition
    minus = (clicks([1, 0]) - clicks([0, 1])) / √2
    plus = (clicks([1, 0]) + clicks([0, 1])) / √2
    for (d, φ) in (([1, 0], [minus, plus]), ([0, 1], [plus, minus]))
        @test dense(duankimble(ps, d)).data ≈ [dot(φ[r]', ps, φ[s]) / 2 for r in 1:2, s in 1:2]
    end
end

@testitem "duankimble outcomes sum to the loaded photon-number distribution" begin
    using Gabs
    using LinearAlgebra: dot

    st = eprstate(QuadBlockBasis(2), asinh(√0.3), 0.0)
    ps = project(st, ClickProjector([:, :]); η = [0.9, 0.7])

    # The memory's beamsplitter conserves photon number and its two spin branches have weight 1/2
    # each, so the outcomes d with n photons in total have probabilities summing to that of n
    # photons in the loaded pair. Ports holding 2+ photons need the 1/dᵢ! of the Fock state |dᵢ⟩.
    for n in 1:3
        outcomes = [[k, n - k] for k in 0:n]
        Pn = sum(real(dot(clicks(u)', ps, clicks(u))) for u in outcomes)
        @test sum(real(tr(duankimble(ps, d))) for d in outcomes) ≈ Pn
    end
end
