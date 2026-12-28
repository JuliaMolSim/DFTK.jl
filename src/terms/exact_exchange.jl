"""Abstract types for different algorithms to evaluate exact exchange"""
abstract type ExxAlgorithm end

@doc raw"""
Term for (possibly screened) Hartree-Fock exact exchange energy of the form
```math
-1/2 ∑_{nm} f_n f_m ∫∫ ψ_n^*(r)ψ_m^*(r') kernel(r, r')  ψ_n(r')ψ_m(r) dr dr'
```
where the `kernel` keyword argument is an [`InteractionKernel`](@ref) , typically
- the untruncated, unscreened [`BareCoulomb`](@ref) kernel `G(r, r') = 1/|r - r'|` for
  Hartree-Fock exact exchange, wrapped in a singularity treatment, by default
  [`ProbeCharge`](@ref).
- [`SphericallyTruncatedCoulomb`](@ref) and
- [`WignerSeitzTruncatedCoulomb`](@ref) for a Coulomb kernels with truncated range,
  that converge faster with the size of the Born-von Karman cell.
- [`ShortRangeCoulomb`](@ref) the `erf`-truncated short-range Coulomb kernel
- [`LongRangeCoulomb`](@ref) the `erf`-truncated long-range Coulomb kernel
"""
@kwdef struct ExactExchange
    scaling_factor::Real = 1.0
    kernel = ProbeCharge(BareCoulomb())
end
(ex::ExactExchange)(basis) = TermExactExchange(basis, ex.scaling_factor, ex.kernel)

struct TermExactExchange{T, Tkernel, Tq} <: Term
    scaling_factor::T             # scaling factor, absorbed into interaction_kernels
    interaction_kernels::Tkernel  # Vector{Array{T,3}}: kernel on the FFT cube, one per q
    q_points::Tq                  # Vector{Vec3{T}}: momentum transfers (reduced coordinates)
end
function TermExactExchange(basis::PlaneWaveBasis{T}, scaling_factor, kernel) where {T}
    if !(basis.kgrid isa MonkhorstPack)
        error("ExactExchange requires a Monkhorst-Pack k-point grid.")
    end
    fac::T = scaling_factor

    # Exchange couples each k to k - q for all q. Every k - q is a k-point of the full
    # Monkhorst-Pack grid (up to a G vector), see gather_orbitals and unfold_orbitals.
    q_points = build_qpoints(basis)
    interaction_kernels = eval_kernel_fourier(kernel, basis, q_points)
    if !all(kernel_fourier -> all(isfinite, kernel_fourier), interaction_kernels)
        error("Interaction kernel $(nameof(typeof(kernel))) is singular at G+q=0. Wrap it " *
              "in a singularity treatment, e.g. ProbeCharge($(nameof(typeof(kernel)))()).")
    end

    TermExactExchange(fac, fac .* interaction_kernels, q_points)
end


@timing "ene_ops: ExactExchange" function ene_ops(term::TermExactExchange, basis::PlaneWaveBasis{T},
                                                  ψ, occupation;
                                                  occupation_threshold=zero(T),
                                                  exxalg::ExxAlgorithm=VanillaExx(),
                                                  kwargs...) where {T}
    if isnothing(ψ) || isnothing(occupation)
        @warn "Exact exchange requires orbitals and occupation, return NoopOperator."
        return (; E=zero(T), ops=NoopOperator.(basis, basis.kpoints))
    end

    exx_operator(exxalg, basis, term.interaction_kernels, term.q_points,
                 ψ, occupation, occupation_threshold)
end

"""
Plain vanilla Fock exchange implementation without any tricks.
"""
struct VanillaExx <: ExxAlgorithm end
function exx_operator(::VanillaExx, basis::PlaneWaveBasis{T}, interaction_kernels, q_points,
                      ψ, occupation, occupation_threshold) where {T}
    γ_red = _gather_reducible_density_matrix(basis, ψ, occupation; occupation_threshold)
    E = sum(1:length(basis.kpoints)) do ik
        basis.kweights[ik] * exx_energy_only(basis, ik, interaction_kernels, q_points, γ_red)
    end
    ops = [ExchangeOperator(basis, kpt, interaction_kernels, q_points, γ_red)
           for kpt in basis.kpoints]
    (; E=mpi_sum(E, basis.comm_kpts), ops)
end

@timing "energy: ExactExchange" function energy(term::TermExactExchange,
                                                basis::PlaneWaveBasis{T}, ψ, occupation;
                                                occupation_threshold=zero(T),
                                                kwargs...) where {T}
    if isnothing(ψ) || isnothing(occupation)
        @warn "Exact exchange requires orbitals and occupation, return zero energy."
        return zero(T)
    end
    γ_red = _gather_reducible_density_matrix(basis, ψ, occupation; occupation_threshold)
    E = sum(1:length(basis.kpoints)) do ik
        basis.kweights[ik] * exx_energy_only(basis, ik, term.interaction_kernels,
                                             term.q_points, γ_red)
    end
    mpi_sum(E, basis.comm_kpts)
end

# Naive algorithm for computing the exact exchange energy only.
@timing function exx_energy_only(basis::PlaneWaveBasis{T}, ik, interaction_kernels, q_points,
                                 γ_red) where {T}
    # get occupied orbitals at k in real space
    kpt = basis.kpoints[ik]
    ik_occ = find_equivalent_kpt(γ_red.kpoints, kpt.coordinate, kpt.spin).index
    occk = γ_red.occupation[ik_occ]
    ψk   = γ_red.ψ[ik_occ]
    ψk_real = similar(ψk, basis.fft_size..., size(ψk, 2))
    parallel_loop_over_range(axes(ψk, 2)) do n
        ifft!(@view(ψk_real[:, :, :, n]), basis, kpt, @view(ψk[:, n]))
    end

    # Energy contribution of each occupied orbital n at k, such that the threads
    # in the loop over n below never write to the same entry
    Ek_n = zeros(T, size(ψk_real, 4))

    allocate_local_storage() = (; ρmn_real=similar(ψk_real, basis.fft_size...),
                                  ρmn_fourier=similar(ψk_real, basis.fft_size...))

    # kernel_q holds the Fourier components of the interaction kernel at G+q
    for (q, kernel_q) in zip(q_points, interaction_kernels)
        # k - q is equivalent to the k-point k' = k - q + ΔG
        ikp, ΔG = find_equivalent_kpt(γ_red.kpoints, kpt.coordinate - q, kpt.spin)
        phase_shift = map(r -> cis2pi(-dot(ΔG, r)), r_vectors(basis))

        # FFT one k' at a time to save memory
        occ_kp = γ_red.occupation[ikp]
        if ikp == ik_occ
            ψkp_real = ψk_real  # e.g. at Γ only: avoid a second FFT
        else
            kpt_kp = γ_red.kpoints[ikp]
            ψkp   = γ_red.ψ[ikp]
            ψkp_real = similar(ψkp, basis.fft_size..., size(ψkp, 2))
            parallel_loop_over_range(axes(ψkp, 2)) do m
                ifft!(@view(ψkp_real[:, :, :, m]), basis, kpt_kp, @view(ψkp[:, m]))
            end
        end

        parallel_loop_over_range(1:size(ψk_real, 4); allocate_local_storage) do n, storage
            ψnk_real = @view ψk_real[:, :, :, n]
            for (m, ψmkp_real) in enumerate(eachslice(ψkp_real, dims=4))
                m > n && ik_occ == ikp && continue

                ρmn_real = storage.ρmn_real .= conj.(ψmkp_real) .* ψnk_real .* phase_shift
                ρmn_fourier = fft!(storage.ρmn_fourier, basis, ρmn_real)

                # Exact exchange is quadratic in occupations but linear in spin,
                # hence we need to undo the fact that in DFTK for non-spin-polarized calcuations
                # orbitals are considered as spin orbitals and thus occupations run from 0 to 2
                # We do this by dividing by the filled_occupation.
                fac_mn = occk[n] * occ_kp[m] / filled_occupation(basis.model)

                fac_mn *= γ_red.kweights[ikp] # k'-weight
                fac_mn *= ((m != n && ik_occ == ikp) ? 2 : 1)  # factor 2 because we skipped m>n

                Ek_n[n] -= 1/T(2) * fac_mn * real(dot(ρmn_fourier .* kernel_q, ρmn_fourier))
            end
        end
    end
    sum(Ek_n)
end

"""
Obtain an approximately symmetrised representation of the one-particle density matrix using
a set of occupations and orbitals. The orbitals are gathered on each processor in Fourier
space. The symmetrisation is approximate, i.e. will only reduce the impact of numerical noise.
An iterative filtering approach is used. Increase `n_iter` if two is not enough.

This function is highly specific to the exact_exchange.jl implementation right now.
"""
function _gather_reducible_density_matrix(basis, ψ, occupation; n_iter=2,
                                          occupation_threshold, tol_symmetry=SYMMETRY_TOLERANCE)
    mask_occ = occupied_empty_masks(occupation, occupation_threshold).mask_occ

    # Symmetrise the density matrix represented by ψ and occupation. This is needed since
    # the eigensolver breaks the symmetry of ψ up to its (adaptive) convergence tolerance
    # and this corrects for such small asymmetries.
    # The exchange operator is built only at the irreducible k-points, which is valid
    # since it only depends on the (symmetric) density matrix of the full Brillouin zone.
    # This requires the occupied space at each irreducible k-point to be symmetric under the
    # little group of k.
    ψ_occ   = [ψk[:, maskk] for (ψk,   maskk) in zip(ψ, mask_occ)]
    occ_occ = [ occk[maskk] for (occk, maskk) in zip(occupation, mask_occ)]
    symmetrized = symmetrize_density_matrix(basis, ψ_occ, occ_occ; n_iter, tol_symmetry)

    # The exchange operator at k couples to the occupied orbitals at all k' = k - q,
    # which may live on other MPI ranks. We therefore collect the occupied orbitals
    # of all k-points on every rank.
    gathered = gather_orbitals(basis, symmetrized.ψ, symmetrized.occupation)

    # With a symmetry-reduced k-point grid, k - q is in general not an irreducible k-point.
    # We therefore unfold the occupied orbitals to the full Monkhorst-Pack grid.
    unfolded = unfold_orbitals(basis, gathered.kpoints, gathered.kweights, gathered.ψ,
                               gathered.occupation)

    # The exchange operator and energy loop over the occupations element by element,
    # so put occupations on the CPU.
    merge(unfolded, (; occupation=to_cpu.(unfolded.occupation)))
end


"""
Adaptively Compressed Exchange (ACE) implementation of the Fock exchange.
Note, that this sketches the exchange operator using the currently available orbitals.
By default (`sketch_with_extra_orbitals=true`) both the occupied and the extra (unconverged)
orbitals are used for sketching. In contrast, with `sketch_with_extra_orbitals=false`
only the occupied orbitals are used for sketching. `sketch_with_extra_orbitals=false`
is the setting of most DFT codes (e.g. QuantumEspresso), since it is slightly less
expensive per SCF step and has a lower memory footprint. However,
`sketch_with_extra_orbitals=true` leads to a more stable SCF, which often converges
in less SCF iterations.

# Reference
JCTC 2016, 12, 5, 2242-2249, doi.org/10.1021/acs.jctc.6b00092
"""
@kwdef struct AceExx <: ExxAlgorithm
    # Sketch using both converged and extra (non-converged and unoccupied) orbitals
    # or using only the occupied orbitals (false).
    sketch_with_extra_orbitals::Bool = true
end
function exx_operator(ace::AceExx, basis::PlaneWaveBasis{T}, interaction_kernels, q_points,
                      ψ, occupation, occupation_threshold) where {T}
    mask_occ = occupied_empty_masks(occupation, occupation_threshold).mask_occ
    mask_sketch = ace.sketch_with_extra_orbitals ? [1:size(ψk, 2) for ψk in ψ] : mask_occ
    γ_red = _gather_reducible_density_matrix(basis, ψ, occupation; occupation_threshold)

    E = zero(T)
    ops = []
    for (ik, kpt) in enumerate(basis.kpoints)
        # Build the ExchangeOperator Vxk acting on orbitals at k
        Vxk = ExchangeOperator(basis, kpt, interaction_kernels, q_points, γ_red)

        # ACE compression using as sketch space all orbitals the user wants for compression
        ψk_sketch = @view ψ[ik][:, mask_sketch[ik]]
        (; opk, Mk) = compress_exchange(Vxk, ψk_sketch)
        push!(ops, opk)

        # Energy computation
        #
        # The compression computes Wnk = Vxk * ψnk  for all passed ψnk.
        # Therefore [Mk]_{nm} is just < ψ_{nk}, Vxk ψmk>, which means that the
        # energy contribution from this k-point can be computed as
        #     1/2 * ∑_n occ_{nk} [Mk]_{nn}
        occk_sketch = @view occupation[ik][mask_sketch[ik]]
        Ek = 1/T(2) * real(tr(Diagonal(Mk) * Diagonal(occk_sketch)))
        E += Ek * basis.kweights[ik]
    end
    (; E=mpi_sum(E, basis.comm_kpts), ops)
end

# Sketch exchange operator of a particular k-point using the passed orbitals
@timing function compress_exchange(Vxk::ExchangeOperator, ψk::AbstractMatrix)
    basis = Vxk.basis
    kpt = Vxk.kpoint
    γ_red = Vxk.γ_red
  
    # Compute Wk = Vxk * ψk. Applying Vxk to each column of ψk separately would transform                                                                                                                       
    # the occupied orbitals at all k' to real space once per column. Instead we loop                                                                                                                            
    # over k' outermost, keep only the orbitals of this k' in real space and accumulate                                                                                                                         
    # Wk in Fourier space. Accumulating Wk (and keeping ψk) in real space across all q                                                                                                                          
    # would save 2 of the 2 + 2 n_occ FFTs per (q, n), but needs 2 * size(ψk, 2) real-space                                                                                                                     
    # orbitals, which is large when sketching with many extra orbitals. Batching over                                                                                                                           
    # sketch orbitals limits the memory, but requires re-transforming the k' orbitals per                                                                                                                       
    # batch, which eats most of the gain, so we keep it simple. 
    Wk = zero(ψk)
    allocate_local_storage() = (; ψnk_real=similar(ψk, basis.fft_size...),
                                  Wnk_real=similar(ψk, basis.fft_size...),
                                  Wnk=similar(ψk, size(ψk, 1)))
    for (q, kernel_q) in zip(Vxk.q_points, Vxk.interaction_kernels)
        ikp, ΔG = find_equivalent_kpt(γ_red.kpoints, kpt.coordinate - q, kpt.spin)
        phase   = map(r -> cis2pi(-dot(ΔG, r)), r_vectors(basis))

        kpt_kp = γ_red.kpoints[ikp]
        ψkp    = γ_red.ψ[ikp]
        ψkp_real = similar(ψkp, basis.fft_size..., size(ψkp, 2))
        parallel_loop_over_range(axes(ψkp, 2)) do m
            ifft!(@view(ψkp_real[:, :, :, m]), basis, kpt_kp, @view(ψkp[:, m]))
        end

        # Threaded over the sketch orbitals
        @views parallel_loop_over_range(1:size(ψk, 2); allocate_local_storage) do n, storage
            ifft!(storage.ψnk_real, basis, kpt, ψk[:, n])
            storage.Wnk_real .= 0
            add_exchange_kp!(storage.Wnk_real, basis, storage.ψnk_real,
                             eachslice(ψkp_real; dims=4), γ_red.occupation[ikp],
                             γ_red.kweights[ikp], kernel_q, phase)
            fft!(storage.Wnk, basis, kpt, storage.Wnk_real)
            Wk[:, n] .+= storage.Wnk
        end
    end

    # The compressed operator is Wk Mk⁺ Wk'. Mk is Hermitian, but depending on the kernel
    # possibly indefinite and nearly singular, so we use its pseudo-inverse. For a Hermitian
    # matrix pinv works via an eigendecomposition and drops eigenvalues below its default
    # tolerance, size(Mk, 1) * eps relative to the largest one.
    Mk = ψk' * Wk
    Mk_pinv = pinv(Hermitian(Mk))
    opk = NonlocalOperator(basis, kpt, Wk, Mk_pinv)
    (; opk, Mk, Mk_pinv, Wk)
end
