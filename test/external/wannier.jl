@testitem "Test Wannierization" skip=(VERSION < v"1.12") #=
    =# tags=[:wannier, :dont_test_mpi, :dont_test_windows] setup=[TestCases] begin
    using DFTK
    using Wannier
    using wannier90_jll
    using Unitful
    silicon = TestCases.silicon

    model = model_DFT(silicon.lattice, silicon.atoms, silicon.positions; functionals=LDA())
    kgrid = MonkhorstPack([4, 4, 4]; kshift=[1, 1, 1]/2)
    basis = PlaneWaveBasis(model; Ecut=5, kgrid)
    nbandsalg = AdaptiveBands(model; n_bands_converge=12)
    scfres = self_consistent_field(basis; nbandsalg, tol=1e-12)

    # sp3 orbitals on both silicon atoms
    projections = [DFTK.wannier_projectors_sp3(silicon.positions[1]);
                   DFTK.wannier_projectors_sp3(silicon.positions[2])]
    n_wannier = length(projections)

    mktempdir() do tmpdir
        @testset "Using wannier90" begin
                run_wannier90(scfres;
                              projections,
                              fileprefix="$tmpdir/Si",
                              n_bands=10, n_wannier, bands_plot=true,
                              num_print_cycles=50, num_iter=500,
                              dis_win_max=17.185257,
                              dis_froz_max=6.8318033,
                              dis_num_iter=120,
                              dis_mix_ratio=1.0,
                              wannier_plot=true)

                @test  isfile("$tmpdir/Si.amn")
                @test  isfile("$tmpdir/Si.chk")
                @test  isfile("$tmpdir/Si.eig")
                @test  isfile("$tmpdir/Si.mmn")
                @test  isfile("$tmpdir/Si.nnkp")
                @test  isfile("$tmpdir/Si.win")
                @test  isfile("$tmpdir/Si.wout")
                @test !isfile("$tmpdir/Si.werr")
            end

        @testset "Using Wannier.jl agrees with wannier90" begin
            # use_mmn_bvectors=false is needed for shifted k-grids
            model_files  = Wannier.read_w90("$tmpdir/Si"; use_mmn_bvectors=false)
            model_memory = Wannier.Model(scfres;
                                         n_bands=10, n_wannier, projections,
                                         dis_froz_max=6.8318033u"eV")

            # Files store numbers to a limited number of digits
            for field in (:overlaps, :gauges, :eigenvalues)
                @test getfield(model_memory, field) ≈ getfield(model_files, field) atol=1e-5
            end
            for field in (:lattice, :atom_positions)
                @test (   getfield(model_memory.crystal, field)
                        ≈ getfield(model_files.crystal, field)) atol=1e-5
            end
            @test model_memory.crystal.atom_labels == model_files.crystal.atom_labels
            @test Wannier.kpoints(model_memory) ≈ Wannier.kpoints(model_files) atol=1e-5
            @test Wannier.kgrid(model_memory) == Wannier.kgrid(model_files)
            @test Wannier.bweights(model_memory) ≈ Wannier.bweights(model_files) rtol=1e-5
            @test model_memory.kneighbors.kpb_k == model_files.kneighbors.kpb_k
            @test model_memory.kneighbors.kpb_G == model_files.kneighbors.kpb_G
            @test model_memory.frozen_states == model_files.frozen_states
            @test any(model_memory.frozen_states)

            U = localize(model_memory; max_iter=500, show_every=0)
            @test spread(model_memory, U).Ω < spread(model_memory).Ω
        end
    end
end
