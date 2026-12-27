@testitem "Comparison of VanillaExx to AceExx" tags=[:exx,:minimal] setup=[TestCases] begin
    using DFTK
    using LinearAlgebra
    using Random
    using .TestCases: silicon

    function test_acexx_consistency(; kgrid=[1, 2, 3], kshift=[0, 1, 0]/2, Ecut=10,
                                      n_empty=3, atol=1e-8, spin_polarization=:none,
                                      kernel=ProbeCharge(BareCoulomb()))
        Si = ElementPsp(14, load_psp(silicon.psp_upf))
        model = Model(silicon.lattice, [Si, Si], silicon.positions;
                      spin_polarization, symmetries=true, terms=[ExactExchange(; kernel)])
        basis = PlaneWaveBasis(model; Ecut, kgrid=MonkhorstPack(kgrid; kshift),
                               use_symmetries_for_kpoint_reduction=false)

        n_bands = div(silicon.n_electrons, 2, RoundUp)
        filled_occ = DFTK.filled_occupation(model)
        ψ = Matrix{ComplexF64}[]
        occupation = Vector{Float64}[]
        for kpt in basis.kpoints
            # With more MPI ranks than k-points, k-points are duplicated across ranks.
            # Seeding by k-point makes sure duplicates get identical orbitals and occupations.
            rng = Xoshiro(hash((kpt.coordinate, kpt.spin)))
            push!(ψ, DFTK.random_orbitals(rng, basis, kpt, n_bands + n_empty))
            push!(occupation, filled_occ * append!(rand(rng, n_bands), zeros(n_empty)))
        end
        occ_scaling = length(basis.kpoints) * silicon.n_electrons / sum(sum(occupation))
        occupation  = [occ * occ_scaling for occ in occupation]

        (; energies, ham) = energy_hamiltonian(basis, ψ, occupation; exxalg=VanillaExx())
        energies_only = DFTK.energy(basis, ψ, occupation).energies
        res_ace       = energy_hamiltonian(basis, ψ, occupation; exxalg=AceExx())
        energies_ace  = res_ace.energies
        ham_ace       = res_ace.ham

        @test abs(energies.total - energies_only.total) < atol
        @test abs(energies.total - energies_ace.total)  < atol

        # ACE compresses the exchange operator using all orbitals in ψ,
        # so on these orbitals it has to act like the full operator
        for ik = 1:length(basis.kpoints)
            @test ham_ace.blocks[ik] * ψ[ik] ≈ ham.blocks[ik] * ψ[ik] rtol=1e-8
        end
    end

    for kernel in (ProbeCharge(BareCoulomb()), ShortRangeCoulomb(),
                   SphericallyTruncatedCoulomb(), 
                   # Negative G=0 component, which makes the exchange operator indefinite.
                   # ACE has to handle this as well.
                   ReplaceSingularity(BareCoulomb(), -100.0))
        test_acexx_consistency(; kgrid=(1, 1, 1), kshift=(0, 0, 0), kernel)
        test_acexx_consistency(; kgrid=(1, 1, 1), kshift=(0, 0, 0), kernel, spin_polarization=:collinear)
        test_acexx_consistency(; kgrid=(2, 1, 1), kshift=(0, 0, 0), kernel)
        test_acexx_consistency(; kgrid=(2, 1, 2), kshift=(1/2, 1/2, 1/2), kernel)
    end
end

@testitem "Unfolding of gathered orbitals" tags=[:exx] setup=[TestCases] begin
    using DFTK
    using LinearAlgebra
    using .TestCases: silicon

    model = model_DFT(silicon.lattice, silicon.atoms, silicon.positions;
                      functionals=LDA())
    # A single k-point is duplicated if there is more than one MPI rank
    for (kgrid, use_symmetries) in (([1, 1, 1], false), ([2, 1, 1], false), ([2, 2, 2], true))
        basis = PlaneWaveBasis(model; Ecut=5, kgrid,
                               use_symmetries_for_kpoint_reduction=use_symmetries)
        ψ = DFTK.random_orbitals(basis, 2)
        occupation = [fill(2.0, 2) for _ in basis.kpoints]
        gathered = DFTK.gather_orbitals(basis, ψ, occupation)
        unfolded = DFTK.unfold_orbitals(basis, gathered.kpoints, gathered.kweights,
                                        gathered.ψ, gathered.occupation)

        # Each k-point of the full grid occurs once
        @test length(unfolded.kpoints) == length(basis.kgrid)
        @test allunique(kpt.coordinate for kpt in unfolded.kpoints)
        @test sum(unfolded.kweights) ≈ 1
        for (ψk, ik_irred) in zip(unfolded.ψ, unfolded.ik_irreds)
            @test ψk' * ψk ≈ I
            use_symmetries || @test ψk == gathered.ψ[ik_irred]
        end
    end
end

@testitem "Exact exchange energy of a k-point grid against its supercell" #=
        =# tags=[:exx, :dont_test_mpi] setup=[TestCases] begin
    using DFTK
    using FastGaussQuadrature
    using LinearAlgebra
    using .TestCases: silicon

    # For fixed orbitals the exchange energy per unit cell of a k-point grid has to agree
    # with the energy of the same orbitals in the supercell at Γ. This holds for all
    # kernels defined through the supercell corresponding to the k-point grid.
    Si = ElementPsp(silicon.atnum, load_psp(silicon.psp_upf))
    kgrid   = [2, 1, 2]
    n_bands = 4
    for kernel in (ProbeCharge(BareCoulomb()), VoxelAverage(BareCoulomb()),
                   SphericallyTruncatedCoulomb(), WignerSeitzTruncatedCoulomb())
        model = Model(silicon.lattice, [Si, Si], silicon.positions;
                      terms=[ExactExchange(; kernel)])
        basis = PlaneWaveBasis(model; Ecut=5, kgrid, use_symmetries_for_kpoint_reduction=false)
        basis_supercell = cell_to_supercell(basis)

        ψ = [Matrix(qr(randn(ComplexF64, length(G_vectors(basis, kpt)), n_bands)).Q)
             for kpt in basis.kpoints]
        occupation = [[2.0, 2.0, 1.5, 0.5] for _ in basis.kpoints]
        ψ_supercell   = [cell_to_supercell(ψ, basis, basis_supercell)]
        occ_supercell = [reduce(vcat, occupation)]

        E = DFTK.energy(basis, ψ, occupation; exxalg=VanillaExx()).energies.total
        E_supercell = DFTK.energy(basis_supercell, ψ_supercell, occ_supercell;
                                  exxalg=VanillaExx()).energies.total
        @test prod(kgrid) * E ≈ E_supercell rtol=1e-9
    end
end

@testitem "Exact exchange with symmetry-reduced k-points" tags=[:exx] setup=[TestCases] begin
    using DFTK
    using .TestCases: silicon

    # Running Hartree-Fock from the default (random) orbitals can break physical symmetries
    # if we only have the irreducible k-point grid. This is handled by symmetrize_density_matrix
    # in the code. The full-grid reference starts from PBE to converge reliably.
    Si = ElementPsp(silicon.atnum, load_psp(silicon.psp_upf))
    model_pbe = model_DFT(silicon.lattice, [Si, Si], silicon.positions; functionals=PBE())
    model_hf  = model_HF(silicon.lattice, [Si, Si], silicon.positions;
                         exx_kernel=ProbeCharge(BareCoulomb()),
                         temperature=1e-3, smearing=DFTK.Smearing.Gaussian())
    Ecut  = 5
    kgrid = [2, 2, 2]
    scf_kwargs = (; is_converged=ScfConvergenceDensity(1e-8), callback=identity,
                  solver=ScfDampingSolver(), damping=0.4)

    basis_irred = PlaneWaveBasis(model_hf; Ecut, kgrid)
    @test basis_irred.n_irreducible_kpoints < prod(kgrid)
    scfres_irred = self_consistent_field(basis_irred; scf_kwargs...)

    use_symmetries_for_kpoint_reduction = false
    basis_pbe  = PlaneWaveBasis(model_pbe; Ecut, kgrid, use_symmetries_for_kpoint_reduction)
    basis_full = PlaneWaveBasis(model_hf;  Ecut, kgrid, use_symmetries_for_kpoint_reduction)
    scfres_pbe  = self_consistent_field(basis_pbe; tol=1e-8, callback=identity)
    scfres_full = self_consistent_field(basis_full; scfres_pbe.ρ, scfres_pbe.ψ,
                                        scfres_pbe.eigenvalues, scfres_pbe.occupation,
                                        scf_kwargs...)
    @test maximum(abs, scfres_irred.ρ - scfres_full.ρ) < 1e-7
    @test scfres_irred.energies.total ≈ scfres_full.energies.total atol=1e-10
end
