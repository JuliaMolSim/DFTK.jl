@testitem "Freysoldt finite-temperature minimization" tags=[:minimal] setup=[TestCases] begin
    using DFTK
    using LinearAlgebra

    (; lattice, atoms, positions) = TestCases.aluminium_primitive
    for smearing in (Smearing.Gaussian(), Smearing.FermiDirac())
        @testset "$(typeof(smearing))" begin
            model = model_DFT(lattice, atoms, positions; functionals=LDA(),
                              temperature=0.01, smearing=smearing)
            basis = PlaneWaveBasis(model; Ecut=5, kgrid=(4, 4, 4))
            bands = FixedBands(; n_bands_converge=5, n_bands_compute=7,
                                occupation_threshold=1e-12)
            scf = self_consistent_field(basis; seed=17, tol=1e-8, callback=identity,
                                       nbandsalg=bands)

            stages = Symbol[]
            result = direct_minimization(basis; seed=17, tol=1e-9, nbandsalg=bands,
                                         callback=r -> push!(stages, r.stage))
            @test scf.converged
            @test result.converged
            @test result.stage == :finalize
            @test stages == [fill(:iterate, result.n_iter); :finalize]
            @test result.n_matvec > 0
            @test result.energies.total ≈ scf.energies.total atol=2e-9 rtol=0
            @test norm(result.ρ - scf.ρ) * sqrt(basis.dvol) < 1e-4
            @test sum(result.ρ) * basis.dvol ≈ model.n_electrons atol=1e-6
            @test all(ψ -> ψ' * ψ ≈ I, result.ψ)

            one_step = direct_minimization_freysoldt(basis; seed=17, maxiter=1,
                                                     callback=identity)
            @test !one_step.converged
            @test one_step.status == :iteration_limit
            @test one_step.n_iter == 1
        end
    end
end

@testitem "Freysoldt direct minimization of a gapped system" tags=[:minimal] setup=[TestCases] begin
    using DFTK
    using LinearAlgebra

    (; lattice, atoms, positions, kgrid) = TestCases.silicon
    model = model_DFT(lattice, atoms, positions; functionals=LDA())
    basis = PlaneWaveBasis(model; Ecut=3, kgrid=kgrid, fft_size=(12, 12, 12))
    scf = self_consistent_field(basis; seed=17, tol=1e-8, callback=identity)
    ψ = DFTK.select_occupied_orbitals(basis, scf.ψ, scf.occupation).ψ
    result = direct_minimization(basis; ψ=ψ, seed=17, tol=1e-7, callback=identity)

    @test scf.converged
    @test result.converged
    @test result.algorithm == "Freysoldt"
    @test result.ritz_gap > 0
    @test result.max_tail_occupation == 0
    @test result.energies.total ≈ scf.energies.total atol=1e-9 rtol=0
    @test norm(result.ρ - scf.ρ) * sqrt(basis.dvol) < 1e-6

    if mpi_nprocs(basis.comm_kpts) == 1
        legacy = direct_minimization(basis; seed=17, tol=1e-7, callback=identity,
                                     optim_method=DFTK.Optim.LBFGS)
        @test legacy.converged
        @test legacy.algorithm == "DM"
    end
end
