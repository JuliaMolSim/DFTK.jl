"""
    direct_minimization_freysoldt(basis::PlaneWaveBasis; kwargs...)

Minimize the Kohn–Sham free energy at fixed electron number
using the method of Freysoldt, Boeck and Neugebauer
([Phys. Rev. B 79, 241103 (2009)](https://doi.org/10.1103/PhysRevB.79.241103)).
A preconditioned conjugate-gradient iteration updates the orbitals and an
auxiliary Hamiltonian whose eigenvalues determine the occupations.

Supports CPU calculations with k-point MPI, density-dependent LDA and GGA
functionals, and Gaussian or Fermi–Dirac smearing at positive temperature.
The real-space FFT grid must be preserved by the basis symmetries. At
zero temperature the same integer number of bands must be occupied at each
k-point and spin, and the converged state must have a gap.
The initial KS diagonalization uses the supplied `ρ`, optional orbital guess
`ψ`, `eigensolver`,
`diagtolalg`, `fermialg` and `nbandsalg`. The band count then stays fixed.
Increase `nbandsalg`'s band count if the occupation tail is too large.

`tol` controls the energy-change and projected free-energy tests. The latter
checks for energy gain by reoccupying and rotating orbitals at fixed
Hamiltonian. The orbital stationarity tolerance defaults to
`sqrt(2basis.Ecut * tol / basis.model.n_electrons)` at positive temperature and
`tol` at zero temperature. `κ` is the initial
relative step size for the auxiliary Hamiltonian.

Returns an SCF result with the usual density, Hamiltonian, energies and callback
stages. `eigenvalues` are the auxiliary eigenvalues associated with the returned
orbitals and occupations. `n_matvec` counts one-band Hamiltonian applications,
including initialization, and `n_energies` counts direct-minimization trial and
initial-state energies.
"""
@timing function direct_minimization_freysoldt(
    basis::PlaneWaveBasis{T};
    ρ=guess_density(basis),
    ψ=nothing,
    tol=1e-6,
    stationarity_tol=iszero(basis.model.temperature) ? tol :
                     sqrt(2basis.Ecut * tol / basis.model.n_electrons),
    maxiter::Integer=1_000,
    κ=0.1,
    eigensolver=lobpcg_hyper,
    diagtolalg=default_diagtolalg(basis; tol=tol),
    nbandsalg::NbandsAlgorithm=AdaptiveBands(basis.model),
    fermialg::AbstractFermiAlgorithm=default_fermialg(basis.model),
    callback=ScfDefaultCallback(; show_damping=false),
    seed=nothing,
) where {T <: AbstractFloat}
    model = basis.model
    zero_temperature = iszero(model.temperature)
    model.n_electrons > 0 ||
        throw(ArgumentError("Freysoldt minimization requires a positive electron count."))
    isnothing(model.εF) ||
        throw(ArgumentError("Freysoldt minimization requires a fixed electron number."))
    zero_temperature || model.smearing isa Union{Smearing.Gaussian, Smearing.FermiDirac} ||
        throw(ArgumentError("Freysoldt minimization requires Gaussian or Fermi–Dirac smearing."))
    basis.architecture isa CPU ||
        throw(ArgumentError("Freysoldt minimization currently supports CPU calculations."))
    _freysoldt_supported_terms(basis) ||
        throw(ArgumentError("Freysoldt minimization requires semilocal density functionals."))
    _freysoldt_compatible_grid(basis) ||
        throw(ArgumentError("Use a basis with symmetries_respect_rgrid=true for Freysoldt minimization."))
    zero_temperature || count(term -> term isa TermEntropy, basis.terms) == 1 ||
        throw(ArgumentError("Freysoldt minimization requires one entropy term."))
    all(x -> isfinite(x) && x > 0, (tol, stationarity_tol, κ)) && maxiter >= 1 ||
        throw(ArgumentError("Tolerances, κ and maxiter must be positive."))

    start_ns = time_ns()
    comm = basis.comm_kpts
    seed = seed_task_local_rng!(seed, comm)
    κ = T(κ)
    initial_tol = determine_diagtol(diagtolalg, (; n_iter=0))
    ham = Hamiltonian(basis; ρ=ρ)
    occupation_threshold = nbandsalg.occupation_threshold
    n_filled = zero_temperature ? _freysoldt_n_filled(model) : 0
    function occupations(eigenvalues)
        if zero_temperature
            _freysoldt_gapped_occupation(basis, eigenvalues, n_filled)
        else
            occ = compute_occupation(basis, eigenvalues, fermialg;
                                     tol_n_elec=occupation_threshold)
            (; occ..., gap=nothing)
        end
    end
    init = if zero_temperature
        # At an intermediate potential the bands can overlap across k-points.
        # Keep the insulating band count while searching for a gapped solution.
        n_converge, n_compute = determine_n_bands(nbandsalg, nothing, nothing, ψ)
        n_compute = mpi_max(max(n_compute, n_filled+1), comm)
        eig = diagonalize_all_kblocks(eigensolver, ham, n_compute;
                                       ψguess=ψ, n_conv_check=max(n_filled, n_converge),
                                       tol=initial_tol, miniter=1)
        (; ψ=eig.X, eigenvalues=eig.λ, n_bands_converge=n_filled,
           n_matvec=mpi_sum(eig.n_matvec, comm))
    else
        next_density(ham, nbandsalg, fermialg; ψ=ψ, eigensolver=eigensolver,
                     tol=initial_tol, miniter=1)
    end
    state = _freysoldt_state_energy(basis, init.ψ, init.eigenvalues, nothing, occupations)
    reference = _freysoldt_reference(basis, state)
    n_matvec = init.n_matvec
    n_bands_converge = init.n_bands_converge
    nblock = mpi_sum(sum(length, state.eigenvalues), comm)
    ham = nothing
    init = nothing
    preconditioners = [PreconditionerTPA(basis, kpt) for kpt in basis.kpoints]

    old_Dψ = old_Dη = previous_primary_ψ = previous_primary_η = nothing
    κmetric = nothing
    prev_gd, αtrial = zero(T), one(T)
    history_Etot, history_line, history_Δρ = T[], T[], T[]
    previous_ρ = ρ
    previous_energy_test = false
    restart_iter = 0
    n_iter, n_energies = 1, 1
    info = nothing

    while n_iter <= maxiter
        if old_Dψ !== nothing
            for (X, D) in zip(state.ψ, old_Dψ)
                mul!(D, X, X' * D, -1, 1)
            end
        end
        g = _freysoldt_gradient(basis, state, preconditioners, κ;
                                previous_Dψ=old_Dψ, previous_primary_ψ=previous_primary_ψ)
        n_matvec += nblock
        primary_η_slope = weighted_ksum(basis, real.(dot.(g.gη, g.Dη)))
        gd = g.orbital_slope + primary_η_slope
        scale = one(T)
        if κmetric !== nothing
            scale = T(_freysoldt_update_κ(basis, g, state, κmetric, prev_gd, gd))
            κ *= scale
            foreach(d -> d .*= scale, g.Dη)
            primary_η_slope *= scale
            gd = g.orbital_slope + primary_η_slope
            prev_gd += (scale - 1) * κmetric.primary_η_slope
        end

        if n_iter != restart_iter
            push!(history_Etot, state.energies.total)
            push!(history_Δρ, norm(state.ρ - previous_ρ) * sqrt(basis.dvol))
        end
        push!(history_line, state.line_energy)
        energy_ok = length(history_line) >= 4 &&
                    maximum(abs, diff(history_line[end-3:end])) < tol
        orbital_ok = g.stationarity <= stationarity_tol
        audit = ((zero_temperature || energy_ok) && orbital_ok) || n_iter == maxiter ?
                _freysoldt_projected_defect(basis, state, g.projected, occupations) :
                (; defect=T(NaN), tail=T(NaN), gap=nothing)
        tail = mpi_max(maximum(last, state.occupation), comm)
        equilibrated = (energy_ok || zero_temperature) && orbital_ok && abs(audit.defect) <= tol
        tail_ok = max(tail, audit.tail) <= occupation_threshold
        gap_ok = !zero_temperature || (audit.gap !== nothing && audit.gap > 0)
        converged = equilibrated && tail_ok && gap_ok
        status = if converged
            :converged
        elseif equilibrated && !gap_ok
            :closed_gap
        elseif equilibrated
            :insufficient_bands
        elseif n_iter == maxiter
            :iteration_limit
        else
            :running
        end
        (; ψ, eigenvalues, occupation, εF, ρ, energies) = state
        info = (; basis, g.ham, ψ, eigenvalues, occupation, εF, ρ, energies,
                ρin=previous_ρ, τ=nothing, hubbard_n=nothing, history_Etot, history_Δρ,
                n_iter, n_matvec, n_energies, n_bands_converge, occupation_threshold,
                g.stationarity, subspace_defect_Ha=audit.defect,
                ritz_gap=audit.gap, max_tail_occupation=tail,
                κ, seed, status, converged, runtime_ns=time_ns()-start_ns,
                stage=:iterate, algorithm="Freysoldt")
        n_iter == restart_iter || callback(info)
        status == :running || break

        primary_Dψ, primary_Dη = g.Dψ, g.Dη
        Dψ, Dη, deriv = primary_Dψ, primary_Dη, gd
        # Restart CG at the first energy plateau, even if the stationarity tests
        # still require further steps.
        restart = energy_ok && !previous_energy_test
        previous_energy_test = energy_ok
        restart && (αtrial = one(T))
        if old_Dψ !== nothing && prev_gd < 0 && !restart
            cross = g.primary_cross +
                    scale * weighted_ksum(basis, real.(dot.(g.gη, previous_primary_η)))
            β = max(zero(T), (gd - cross) / prev_gd)
            deriv_old = g.previous_orbital_slope +
                        weighted_ksum(basis, real.(dot.(g.gη, old_Dη)))
            if gd + β * deriv_old < 0
                Dψ = old_Dψ
                for (D, d) in zip(Dψ, primary_Dψ)
                    @. D = d + β * D
                end
                Dη = [d + β * old for (d, old) in zip(primary_Dη, old_Dη)]
                deriv = gd + β * deriv_old
            end
        end
        gη = g.gη
        g = nothing
        if !(deriv < 0)
            info = merge(info, (; status=:stationary_direction))
            break
        end
        step, n = _freysoldt_line_search(basis, state, Dψ, Dη, deriv, αtrial, reference,
                                         occupations)
        n_energies += n
        if step === nothing && Dψ !== primary_Dψ
            Dψ, Dη, deriv = primary_Dψ, primary_Dη, gd
            step, n = _freysoldt_line_search(basis, state, Dψ, Dη, deriv, one(T), reference,
                                             occupations)
            n_energies += n
        end
        if step === nothing && iszero(restart_iter)
            # Rebase the relative energies and discard CG memory after a stall.
            restart_iter = n_iter
            old_Dψ = old_Dη = previous_primary_ψ = previous_primary_η = nothing
            κmetric = nothing
            prev_gd, αtrial = zero(T), one(T)
            previous_energy_test = false
            reference = _freysoldt_reference(basis, state)
            state = merge(state, (; line_energy=zero(T)))
            empty!(history_line)
            info = nothing
            continue
        elseif step === nothing
            info = merge(info, (; status=:line_search_stalled))
            break
        end

        # Transport both components of the search direction to the new gauge.
        old_Dψ = Dψ
        for k in eachindex(Dψ)
            old_Dψ[k] = Dψ[k] * step.U[k]
        end
        old_Dη = [U' * D * U for (D, U) in zip(Dη, step.U)]
        previous_primary_ψ = Dψ === primary_Dψ ? old_Dψ :
                             [d * U for (d, U) in zip(primary_Dψ, step.U)]
        previous_primary_η = Dη === primary_Dη ? old_Dη :
                             [U' * d * U for (d, U) in zip(primary_Dη, step.U)]
        κmetric = if get(step, :reliable, false)
            ds = weighted_ksum(basis, real.(dot.(gη, Dη)))
            (; step.α, Eold=state.line_energy, s=deriv, ds, rotated=old_Dη, primary_η_slope)
        end
        previous_ρ, state = state.ρ, step.state
        prev_gd, αtrial = gd, step.α
        info = nothing
        n_iter += 1
    end

    result = merge(info, (; n_energies, stage=:finalize, runtime_ns=time_ns()-start_ns))
    callback(result)
    result
end
function _freysoldt_supported_terms(basis)
    supported = Union{TermLinear, TermHartree, TermLocalNonlinearity, TermXc, TermEntropy}
    all(term -> term isa supported && !needs_τ(term), basis.terms)
end

function _freysoldt_compatible_grid(basis)
    # The discretized energy and its Hamiltonian must agree under symmetry.
    basis.symmetries_respect_rgrid ||
        length(symmetries_preserving_rgrid(basis.symmetries, basis.fft_size)) ==
        length(basis.symmetries)
end

function _freysoldt_n_filled(model)
    n_filled = model.n_electrons / (model.n_spin_components * filled_occupation(model))
    isinteger(n_filled) ||
        throw(ArgumentError("Zero-temperature minimization requires an integer band filling per spin."))
    Int(n_filled)
end

function _freysoldt_gapped_occupation(basis, eigenvalues, n_filled)
    filled = filled_occupation(basis.model)
    comm = basis.comm_kpts
    occupation = [vcat(fill(filled, n_filled), zeros(eltype(e), length(e)-n_filled))
                  for e in eigenvalues]
    valence = mpi_max(maximum(e -> e[n_filled], eigenvalues), comm)
    conduction = mpi_min(minimum(e -> e[n_filled+1], eigenvalues), comm)
    (; occupation, εF=(valence + conduction)/2, gap=conduction-valence)
end

# Keep absolute energies for the SCF result. On the optimization line use
# differences from the initial state, evaluating the electrostatic terms
# directly in terms of the density increment.
function _freysoldt_reference(basis, state)
    hartree = findall(term -> term isa TermHartree, basis.terms)
    local_ionic = findall(term -> term isa TermAtomicLocal, basis.terms)
    ρg = isempty(hartree) ? nothing : fft(basis, total_density(state.ρ))
    Vg = [basis.terms[i].poisson_green_coeffs .* ρg for i in hartree]
    (; state.ρ, state.energies, hartree, local_ionic, Vg)
end

function _freysoldt_line_energy(basis, ρ, energies, reference)
    δρ = total_density(ρ - reference.ρ)
    differences = values(energies) - values(reference.energies)
    if !isempty(reference.hartree)
        δg = fft(basis, δρ)
        for (i, Vg) in zip(reference.hartree, reference.Vg)
            K = basis.terms[i].poisson_green_coeffs
            differences[i] = real(dot(Vg, δg) + dot(δg, K .* δg)/2)
        end
    end
    for i in reference.local_ionic
        differences[i] = dot(basis.terms[i].potential_values, δρ) * basis.dvol
    end
    mpi_bcast(sum(differences), basis.comm_kpts)
end

function _freysoldt_state_energy(basis, ψ, eigenvalues, reference, occupations)
    (; occupation, εF) = occupations(eigenvalues)
    # Keep every nonzero occupation so the objective and orbital gradient agree.
    ρ = compute_density(basis, ψ, occupation; occupation_threshold=nextfloat(zero(eltype(basis))))
    (; energies) = energy(basis, ψ, occupation; ρ=ρ, eigenvalues=eigenvalues, εF=εF)
    MPI.Bcast!(values(energies), 0, basis.comm_kpts)
    line_energy = isnothing(reference) ? zero(eltype(basis)) :
                  _freysoldt_line_energy(basis, ρ, energies, reference)
    (; ψ, eigenvalues, occupation, εF, ρ, energies, line_energy)
end

# Positive diagonal is essential: a QR sign flip changes the η search direction.
# For horizontal D, (ψ + αD)'(ψ + αD) = I + α²D'D is positive definite.
_freysoldt_retract!(Y) = rdiv!(Y, cholesky!(Hermitian(Y' * Y)).U)

@timing "Freysoldt gradient" function _freysoldt_gradient(
    basis, state, preconditioners, κ; previous_Dψ=nothing, previous_primary_ψ=nothing,
)
    (; ψ, eigenvalues, occupation, εF, ρ) = state
    ham = Hamiltonian(basis; ρ)
    Dψ = similar(ψ)
    projected = Vector{Matrix{eltype(first(ψ))}}(undef, length(ψ))
    local_metrics = zeros(eltype(basis), 5)
    for k in eachindex(ψ)
        X, f, P = ψ[k], occupation[k], preconditioners[k]
        R = ham.blocks[k] * X
        h = Matrix(hermitianpart(X' * R))
        projected[k] = h
        mul!(R, X, h, -1, 1)
        D = copy(R)
        precondprep!(P, X)
        ldiv!(P, D)
        D .*= -1
        mul!(D, X, X' * D, -1, 1)
        Dψ[k] = D
        R .*= transpose(f)
        w = basis.kweights[k]
        local_metrics[1] += w * (2sum(abs2, R) + sum(abs2, h .* (f .- transpose(f))))
        local_metrics[2] += w * sum(abs2, f)
        local_metrics[3] += 2w * real(dot(R, D))
        if previous_Dψ !== nothing
            local_metrics[4] += 2w * real(dot(R, previous_Dψ[k]))
        end
        if previous_primary_ψ !== nothing
            # R is horizontal, so projection of the transported vector is implicit.
            local_metrics[5] += 2w * real(dot(R, previous_primary_ψ[k]))
        end
    end
    comm2, norm2, orbital_slope, previous_orbital_slope, primary_cross =
        mpi_sum(local_metrics, basis.comm_kpts)
    discrepancy = projected .- Diagonal.(eigenvalues)

    # Apply the derivative of f(η − μ), including the single, global constraint on μ.
    model = basis.model
    temperature = model.temperature
    if iszero(temperature)
        # The occupation matrix is a spectral projector of fixed rank.
        # At exact occupied/empty degeneracy the projector is not differentiable.
        # Omit that block of the auxiliary gradient and let the line search
        # test the trial projector. The final Ritz gap must still be positive.
        gη = map(eigenvalues, occupation, discrepancy) do e, f, A
            [f[i] == f[j] || abs(e[i]-e[j]) <= eps(eltype(e))*max(1, abs(e[i]), abs(e[j])) ?
             zero(eltype(A)) : (f[i]-f[j])/(e[i]-e[j]) * A[i,j]
             for i in eachindex(e), j in eachindex(e)]
        end
    else
        gη = _freysoldt_thermal_gradient(basis, eigenvalues, discrepancy, εF)
    end
    Dη = [κ * A for A in discrepancy]
    (; gη, Dψ, Dη, ham, projected, orbital_slope, previous_orbital_slope, primary_cross,
       stationarity=sqrt(comm2 / norm2))
end

function _freysoldt_thermal_gradient(basis, eigenvalues, discrepancy, εF)
    (; temperature, smearing) = basis.model
    filled = filled_occupation(basis.model)
    occupation_slopes = map(eigenvalues) do e
        [filled * Smearing.occupation_derivative(smearing, (x - εF) / temperature) /
         temperature for x in e]
    end
    total_slope = weighted_ksum(basis, sum.(occupation_slopes))
    μshift = if iszero(total_slope)
        zero(temperature)
    else
        weighted_ksum(basis, [dot(df, real.(diag(A))) for
                                    (df, A) in zip(occupation_slopes, discrepancy)]) / total_slope
    end
    map(eigenvalues, occupation_slopes, discrepancy) do e, df, A
        G = similar(A)
        for j in eachindex(e), i in 1:j
            if i == j
                G[i,i] = df[i] * (real(A[i,i]) - μshift)
            else
                dd = filled * Smearing.occupation_divided_difference(
                    smearing, e[i], e[j], εF, temperature)
                G[i,j] = dd * A[i,j]
                G[j,i] = conj(G[i,j])
            end
        end
        G
    end
end

function _freysoldt_trial_orbitals(ψ, Dψ, U, α)
    map(ψ, Dψ, U) do X, D, Uk
        Y = X .+ α .* D
        _freysoldt_retract!(Y) * Uk
    end
end

function _freysoldt_trial_state(basis, state, Dψ, Dη, α, reference, occupations)
    eigs = [eigen(Hermitian(Diagonal(e) + α * D)) for (e, D) in zip(state.eigenvalues, Dη)]
    U = [E.vectors for E in eigs]
    ψ = _freysoldt_trial_orbitals(state.ψ, Dψ, U, α)
    (; state=_freysoldt_state_energy(basis, ψ, [E.values for E in eigs], reference, occupations), U, α)
end

@timing "Freysoldt line search" function _freysoldt_line_search(
    basis, state, Dψ, Dη, deriv, αtrial, reference, occupations,
)
    E = state.line_energy
    trial = _freysoldt_trial_state(basis, state, Dψ, Dη, αtrial, reference, occupations)
    nenergy = 1
    remainder = (trial.state.line_energy - E) - αtrial * deriv
    # Use a trial energy and the initial slope for the quadratic line minimum.
    # Bound extrapolation, and retain the trial if it already did better.
    α = remainder > 0 ? clamp(-deriv * αtrial^2 / (2remainder), αtrial/10, 4αtrial) : 2αtrial
    α = mpi_bcast(α, basis.comm_kpts)
    if abs(α - αtrial) > αtrial/20
        # Keep only the trial's scalar, density and subspace data during the
        # competing energy evaluation. Rebuild its Fourier orbitals only if it wins.
        trial = merge(trial, (; state=merge(trial.state, (; ψ=nothing))))
        fit = _freysoldt_trial_state(basis, state, Dψ, Dη, α, reference, occupations)
        nenergy += 1
        if fit.state.line_energy < trial.state.line_energy && fit.state.line_energy < E
            prediction = α*deriv + remainder*(α/αtrial)^2
            actual = fit.state.line_energy - E
            return (; fit..., reliable=abs(prediction-actual) < 0.03abs(prediction)), nenergy
        end
        fit = nothing
        if trial.state.line_energy < E
            ψ = _freysoldt_trial_orbitals(state.ψ, Dψ, trial.U, αtrial)
            return merge(trial, (; state=merge(trial.state, (; ψ)))), nenergy
        end
    elseif trial.state.line_energy < E
        return trial, nenergy
    end
    trial = nothing
    for _ in 1:16
        α = min(α, αtrial) / 2
        reduced = _freysoldt_trial_state(basis, state, Dψ, Dη, α, reference, occupations)
        nenergy += 1
        reduced.state.line_energy < E && return reduced, nenergy
    end
    nothing, nenergy
end

# Differentiate the predicted quadratic line minimum with respect to log κ,
# using the two endpoint η-gradients (Eqs. 34–36). Change κ only after an
# accurate quadratic fit and progress in both energy and preconditioned slope,
# as in SPHInX CCG. No extra trial or full Hamiltonian application is needed.
function _freysoldt_update_κ(basis, g, state, previous, prev_gd, gd)
    (; α, Eold, s, ds, rotated) = previous
    change = state.line_energy - Eold
    b = change - α * s
    change < -1e-10 && b > 0 && 0 < -gd < 0.9abs(prev_gd) || return 1.0
    dE = α * weighted_ksum(basis, real.(dot.(g.gη, rotated)))
    dq = -(α^2*s/(2b)) * ds + (α*s/(2b))^2 * (dE - α*ds)
    sensitivity = dq / abs(gd)
    magnitude = abs(sensitivity)
    factor = if magnitude > 1
        2.0
    elseif magnitude > 0.5
        1.5
    elseif magnitude > 0.1
        1.1
    else
        1.0
    end
    sensitivity > 0 ? inv(factor) : factor
end

# Minimize the linearized electronic free energy with H fixed, inside the current
# orbital subspace. Its exact minimum tests occupation transfer as well as rotations:
# [H,Γ] can vanish even with the wrong filling. No new H application is needed.
function _freysoldt_projected_defect(basis, state, projected, occupations)
    ritz = [eigen(Hermitian(h)) for h in projected]
    values = [E.values for E in ritz]
    (; occupation, εF, gap) = occupations(values)
    (; temperature, smearing) = basis.model
    filled = filled_occupation(basis.model)
    defect = zero(eltype(basis))
    for k in eachindex(ritz)
        U = ritz[k].vectors
        f = state.occupation[k]
        δf = vec(sum(abs2.(U) .* f; dims=1)) - occupation[k]
        # Include the chemical-potential shift to suppress the effect of small
        # electron-number errors in the occupation solves.
        entropy(e, μ) = sum(x -> Smearing.entropy(smearing, (x - μ)/temperature), e)
        δF = dot(values[k] .- εF, δf)
        if !iszero(temperature)
            δF -= temperature * filled *
                  (entropy(state.eigenvalues[k], state.εF) - entropy(values[k], εF))
        end
        defect += basis.kweights[k] * δF
    end
    (; defect=mpi_sum(defect, basis.comm_kpts),
       tail=mpi_max(maximum(last, occupation), basis.comm_kpts), gap)
end
