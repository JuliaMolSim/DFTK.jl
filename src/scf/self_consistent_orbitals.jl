#method self_consistent_orbitals meant for HF and Hybrids calculations and together with Pcdiis acceleration
#still uses next_density() defined in self_consistent_field.jl

@timing function self_consistent_orbitals(
    basis::PlaneWaveBasis{T};
    ψ=nothing,
    occupation=nothing,
    eigenvalues=nothing,
    tol=1e-10,
    is_converged=ScfConvergenceEnergy(tol),
    miniter=0,
    maxiter=100,
    maxtime=Year(1),
    solver::OrbitalSolver=OrbitalSimpleSolver(),
    eigensolver=lobpcg_hyper,
    diagtolalg=default_diagtolalg(basis; tol=1e-6),
    nbandsalg::NbandsAlgorithm=AdaptiveBands(basis.model),
    fermialg::AbstractFermiAlgorithm=default_fermialg(basis.model),
    exxalg::ExxAlgorithm=AceExx(),
    callback=ScfDefaultCallback(; show_damping=false),
    seed=nothing,
) where {T}
    if !isnothing(ψ)
        @assert length(ψ) == length(basis.kpoints)
    end
    start_ns = time_ns()
    timeout_date = Dates.now() + maxtime
    seed = seed_task_local_rng!(seed, basis.comm_kpts)

    function fixpoint_map(x, info)
        (;ψ, occupation) = x
        (;eigenvalues, εF, n_iter, converged, timedout) = info
        n_iter += 1

        ψin = ψ
        ρin = compute_density(basis,ψin,occupation;nbandsalg.occupation_threshold)
        τin = compute_kinetic_energy_density(basis,ψin,occupation)

        energies, ham = energy_hamiltonian(basis, ψin, occupation;
                                           exxalg, eigenvalues, εF, ρ=ρin, τ=τin, 
                                           nbandsalg.occupation_threshold)

        # Diagonalize `ham` to get the new state
        nextstate = next_density(ham, nbandsalg, fermialg; eigensolver, ψ=ψin, eigenvalues,
                                 occupation, miniter=1,
                                 tol=determine_diagtol(diagtolalg, info))

	    (;ψ, eigenvalues, occupation, εF, ρ, τ) = nextstate

        # Update info with results gathered so far
        info_next = (; ham, basis, converged,stage=:iterate, algorithm="SCF",
                       n_iter, nbandsalg.occupation_threshold,
                       seed, runtime_ns=time_ns() - start_ns, nextstate...,
                       diagonalization=[nextstate.diagonalization])

        # Compute the energy of the new state
        (; energies) = energy(basis, ψ, occupation;
                              exxalg, eigenvalues, εF, ρ, τ,
                              nbandsalg.occupation_threshold)

        #use difference of subspaces rather than the difference of densities here
        Δρ = 0
        for i in length(ψ)
            nspace = round(Int, sum(occupation[i])/2)
            ovlp = ψ[i][:,1:nspace]' * ψin[i][:,1:nspace]
            Δρ += sqrt(abs((nspace-norm(ovlp)^2)/nspace))
        end
        Δρ = Δρ / length(ψ)

        history_Etot = vcat(info.history_Etot, energies.total)
        history_Δρ   = vcat(info.history_Δρ, Δρ)

        info_next = merge(info_next, (; energies, history_Etot, history_Δρ,
                                        n_matvec=info.n_matvec + nextstate.n_matvec))

        converged = mpi_bcast(n_iter ≥ miniter && is_converged(info_next), basis.comm_kpts)
        timedout  = mpi_bcast(Dates.now() ≥ timeout_date,                  basis.comm_kpts)
        info_next = merge(info_next, (; converged, timedout))
        callback(info_next)

        (;ψ, occupation), info_next
    end

    if isnothing(ψ) || isnothing(occupation)
        energies, ham = energy_hamiltonian(basis, ψ, occupation; ρ=guess_density(basis),
                                           exxalg, eigenvalues, 
                                           nbandsalg.occupation_threshold)

        nextstate = next_orbitals(ham, nbandsalg, fermialg; eigensolver, ψ, eigenvalues,
                                  occupation, miniter=1,
                                  tol=determine_diagtol(diagtolalg, info))

	(;ψ, eigenvalues, occupation, εF) = nextstate
    end

    info_init = (;basis, eigenvalues, εF=nothing,
                  n_iter=0, n_matvec=0, timedout=false, converged=false,
                  history_Etot=T[], history_Δρ=T[])

    # Convergence is flagged by is_converged inside the fixpoint_map.
    _, info = solver(fixpoint_map, (;ψ, occupation), info_init; maxiter)

    # We do not use the return value of solver but rather the one that got updated by fixpoint_map
    # ψ is consistent with ρ, so we return that. We also perform a last energy computation
    # to return a correct variational energy and to build a Hamiltonian without any compression
    # applied to the exchange operator.
    (;ψ,occupation,eigenvalues,εF,converged,ρ,τ) = info
    energies, ham = energy_hamiltonian(basis, ψ, occupation; 
                                       exxalg=VanillaExx(),
                                       eigenvalues, εF, ρ, τ, 
                                       nbandsalg.occupation_threshold)

    # Callback is run one last time with final state to allow callback to clean up
    scfres = (; ham, basis, energies, converged, nbandsalg.occupation_threshold,
                ρ, τ, eigenvalues, occupation, εF,
                info.n_bands_converge, info.n_iter, info.n_matvec, ψ, info.diagonalization,
                stage=:finalize, info.history_Δρ, info.history_Etot,
                info.timedout, is_converged, nbandsalg, fermialg, diagtolalg, solver,
                eigensolver, seed, runtime_ns=time_ns() - start_ns, algorithm="SCF")
    callback(scfres)
    scfres
end

