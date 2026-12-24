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
    # Monkhorst-Pack grid (up to a G vector), see gather_occupied and unfold_occupied.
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

# The exchange operator at k couples to the occupied orbitals at all k' = k - q,
# which may live on other MPI ranks. We therefore collect the occupied orbitals
# of all k-points on every rank. Collection happens in Fourier space (less memory)
@timing function gather_occupied(basis::PlaneWaveBasis, ψ, occupation, mask_occ)
    kpoints = build_kpoints_global(basis)
    ψ_occ   = [ψk[:, mask] for (ψk, mask) in zip(ψ, mask_occ)]
    occ_occ = [to_cpu(occk[mask]) for (occk, mask) in zip(occupation, mask_occ)]

    # With more MPI ranks than k-points the basis duplicates some k-points and splits
    # their weight (see PlaneWaveBasis). As k' always the first copy is used
    # (see find_equivalent_kpt), which needs the full weight of the k-point.
    kweights = map(basis.kcoords_global) do kcoord
        sum(basis.kweights_global[basis.kcoords_global .== Ref(kcoord)])
    end
    kweights = repeat(kweights, basis.model.n_spin_components)

    if mpi_nprocs(basis.comm_kpts) > 1
        # Each rank in turn broadcasts its data, communication happens on the CPU
        # TODO: For the GPU this is bad, we should avoid this
        n_kpt_global = length(kpoints)
        ψ_occ_global   = Vector{eltype(ψ_occ)}(undef, n_kpt_global)
        occ_occ_global = Vector{eltype(occ_occ)}(undef, n_kpt_global)
        for rank = 1:mpi_nprocs(basis.comm_kpts)
            is_root = MPI.Comm_rank(basis.comm_kpts) == rank - 1
            data = is_root ? (; ψ=to_cpu.(ψ_occ), occupation=occ_occ) : nothing
            data = mpi_bcast(data, basis.comm_kpts; root=rank - 1)

            ik_global = reduce(vcat, basis.krange_allprocs[rank])
            ψ_occ_global[ik_global]   = to_device.(Ref(basis.architecture), data.ψ)
            occ_occ_global[ik_global] = data.occupation
        end
        ψ_occ, occ_occ = ψ_occ_global, occ_occ_global
    end
    (; kpoints, kweights, ψ=ψ_occ, occupation=occ_occ)
end

# With a symmetry-reduced k-point grid, k - q is in general not an irreducible k-point.
# We therefore unfold the occupied orbitals (as returned by gather_occupied) to the full
# Monkhorst-Pack grid: for each k-point S k in the star of an irreducible k-point k, U ψ_k
# is a valid choice of orbitals at S k (see apply_symop) with the same occupations.
# The exchange operator is then built only at the irreducible k-points, which is valid
# since it only depends on the (symmetric) density matrix of the full Brillouin zone.
# This requires the occupied space at each irreducible k-point to be symmetric under the
# little group of k.
@timing function unfold_occupied(basis::PlaneWaveBasis{T}, occupied) where {T}
    basis.n_irreducible_kpoints == length(basis.kgrid) && return occupied  # nothing to do

    kcoords_full = unfold_kcoords(basis.kcoords_global, basis.symmetries)
    @assert length(kcoords_full) == length(basis.kgrid)
    kpoints = build_kpoints(basis.model, basis.fft_size, kcoords_full, basis.Ecut;
                            basis.variational, basis.architecture)
    kweights = fill(one(T) / length(kcoords_full), length(kpoints))

    # apply_symop uses scalar indexing, so it is done on the CPU
    # TODO: Avoid that or at least merge with symmetrize_occupied
    unfolded = map(kpoints) do kpt
        ik, symop = unfold_mapping(occupied.kpoints, basis.symmetries, kpt)
        ψSk = apply_symop(symop, basis, occupied.kpoints[ik], kpt, to_cpu(occupied.ψ[ik]))
        (; ψ=to_device(basis.architecture, ψSk), occupation=occupied.occupation[ik])
    end
    (; kpoints, kweights, ψ=getfield.(unfolded, :ψ), occupation=getfield.(unfolded, :occupation))
end

# Symmetrise the occupied space of all k-points in `occupied` (as returned by
# gather_occupied) over their little groups, see below. Only needed (and done) for
# symmetry-reduced k-point grids, where it prepares the orbitals for unfold_occupied.
@timing function symmetrize_occupied(basis::PlaneWaveBasis, occupied;
                                     occupation_threshold, tol_symmetry=SYMMETRY_TOLERANCE)
    basis.n_irreducible_kpoints == length(basis.kgrid) && return occupied  # nothing to do

    # apply_symop uses scalar indexing, so it is done on the CPU
    # TODO: Avoid that or at least merge with unfold_occupied
    symmetrized = map(occupied.kpoints, occupied.ψ, occupied.occupation) do kpt, ψk, occk
        (; ψ, occupation) = symmetrize_occupied(basis, kpt, to_cpu(ψk), occk;
                                                occupation_threshold, tol_symmetry)
        (; ψ=to_device(basis.architecture, ψ), occupation)
    end
    (; occupied.kpoints, occupied.kweights, ψ=getfield.(symmetrized, :ψ),
       occupation=getfield.(symmetrized, :occupation))
end

# Symmetrise the occupied space γ_k = ∑_n f_n |ψ_nk⟩⟨ψ_nk| at the k-point kpt over its little
# group G_k = {g : S_g k = k + G}, i.e. γ_k ← γ̄_k = 1/|G_k| ∑_g U_g γ_k U_g*, which is the
# analogue of symmetrize_ρ for the density matrix. Returns approximate natural orbitals and
# occupations of γ̄_k, keeping the number of orbitals of ψk.
#
# This is needed even for SCFs started from symmetric orbitals: the eigensolver breaks the
# symmetry of ψ up to its (adaptive) tolerance, and the resulting EXX energy error is
# linear in this asymmetry.
function symmetrize_occupied(basis::PlaneWaveBasis{T}, kpt, ψk, occk;
                             occupation_threshold, tol_symmetry=SYMMETRY_TOLERANCE,
                             n_iter=2) where {T}
    symops_k = little_group(basis.symmetries, kpt.coordinate; tol_symmetry)
    (isempty(occk) || length(symops_k) == 1) && return (; ψ=ψk, occupation=occk)

    # Since ψk is symmetric up to a small asymmetry s, the dominant eigenspace of γ̄_k
    # is well separated (occupations f_n versus O(f_n s²)). We find it by a subspace
    # iteration starting from ψk, where each step squares the remaining asymmetry.
    D = Diagonal(occk) / length(symops_k)
    function apply_γ̄(X)  # γ̄_k X = 1/|G_k| ∑_g (U_g ψk) D (U_g ψk)' X
        sum(symops_k) do symop
            Φ = apply_symop(symop, basis, kpt, kpt, ψk)
            Φ * (D * (Φ' * X))
        end
    end
    X = ψk
    for _ = 1:n_iter
        X = Matrix(qr(apply_γ̄(X)).Q)
    end
    occupation, V = eigen(Hermitian(X' * apply_γ̄(X)))

    # Natural orbitals below the threshold are dropped like unoccupied orbitals. The floor
    # removes the numerically zero occupations, e.g. if no threshold is given (zero).
    keep = occupation .> max(occupation_threshold, 100eps(T))
    (; ψ=X * V[:, keep], occupation=occupation[keep])
end

"""
Plain vanilla Fock exchange implementation without any tricks.
"""
struct VanillaExx <: ExxAlgorithm end
function exx_operator(::VanillaExx, basis::PlaneWaveBasis{T}, interaction_kernels, q_points,
                      ψ, occupation, occupation_threshold) where {T}
    mask_occ = occupied_empty_masks(occupation, occupation_threshold).mask_occ
    # With a symmetry-reduced k-point grid, k - q is not always an irreducible k-point, so
    # we unfold the occupied space here. The exchange operator itself is only built on the
    # irreducible k-points, see unfold_occupied for details.
    occupied_irred = gather_occupied(basis, ψ, occupation, mask_occ)
    occupied_irred = symmetrize_occupied(basis, occupied_irred; occupation_threshold)
    occupied_red   = unfold_occupied(basis, occupied_irred)
    E = sum(1:length(basis.kpoints)) do ik
        basis.kweights[ik] * exx_energy_only(basis, ik, interaction_kernels, q_points, occupied_red)
    end
    ops = [ExchangeOperator(basis, kpt, interaction_kernels, q_points, occupied_red)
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

    # Since the VanillaExx operator is lazy, we just take the energy function implemented
    # over there.
    exx_operator(VanillaExx(), basis, term.interaction_kernels, term.q_points,
                 ψ, occupation, occupation_threshold).E
end

# Naive algorithm for computing the exact exchange energy only.
# `occupied_red` holds the occupied orbitals of the full k-point grid, see unfold_occupied.
@timing function exx_energy_only(basis::PlaneWaveBasis{T}, ik, interaction_kernels, q_points,
                                 occupied_red) where {T}
    # get occupied orbitals at k in real space
    kpt = basis.kpoints[ik]
    ik_occ = find_equivalent_kpt(occupied_red.kpoints, kpt.coordinate, kpt.spin).index
    occk = occupied_red.occupation[ik_occ]
    ψk   = occupied_red.ψ[ik_occ]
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
        ikp, ΔG = find_equivalent_kpt(occupied_red.kpoints, kpt.coordinate - q, kpt.spin)
        phase_shift = map(r -> cis2pi(-dot(ΔG, r)), r_vectors(basis))

        # FFT one k' at a time to save memory
        occ_kp = occupied_red.occupation[ikp]
        if ikp == ik_occ
            ψkp_real = ψk_real  # e.g. at Γ only: avoid a second FFT
        else
            kpt_kp = occupied_red.kpoints[ikp]
            ψkp   = occupied_red.ψ[ikp]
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

                fac_mn *= occupied_red.kweights[ikp] # k'-weight
                fac_mn *= ((m != n && ik_occ == ikp) ? 2 : 1)  # factor 2 because we skipped m>n

                Ek_n[n] -= 1/T(2) * fac_mn * real(dot(ρmn_fourier .* kernel_q, ρmn_fourier))
            end
        end
    end
    sum(Ek_n)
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

    # With a symmetry-reduced k-point grid, k - q is not always an irreducible k-point, so
    # we unfold the occupied space here. The exchange operator itself is only built on the
    # irreducible k-points, see unfold_occupied for details.
    occupied_irred = gather_occupied(basis, ψ, occupation, mask_occ)
    occupied_irred = symmetrize_occupied(basis, occupied_irred; occupation_threshold)
    occupied_red   = unfold_occupied(basis, occupied_irred)

    E = zero(T)
    ops = []
    for (ik, kpt) in enumerate(basis.kpoints)
        # Build the ExchangeOperator Vxk acting on orbitals at k
        Vxk = ExchangeOperator(basis, kpt, interaction_kernels, q_points, occupied_red)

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
    occupied_red = Vxk.occupied_red

    # Compute Wk = Vxk * ψk. Applying Vxk to each column of ψk separately would transform
    # the occupied orbitals at all k' to real space once per column. Instead we loop
    # over k' outermost, keep only the orbitals of this k' in real space and accumulate
    # Wk in Fourier space. This saves memory at the expense of more FFTs
    Wk = zero(ψk)
    allocate_local_storage() = (; ψnk_real=similar(ψk, basis.fft_size...),
                                  Wnk_real=similar(ψk, basis.fft_size...),
                                  Wnk=similar(ψk, size(ψk, 1)))
    for (q, kernel_q) in zip(Vxk.q_points, Vxk.interaction_kernels)
        ikp, ΔG = find_equivalent_kpt(occupied_red.kpoints, kpt.coordinate - q, kpt.spin)
        phase   = map(r -> cis2pi(-dot(ΔG, r)), r_vectors(basis))

        kpt_kp = occupied_red.kpoints[ikp]
        ψkp    = occupied_red.ψ[ikp]
        ψkp_real = similar(ψkp, basis.fft_size..., size(ψkp, 2))
        parallel_loop_over_range(axes(ψkp, 2)) do m
            ifft!(@view(ψkp_real[:, :, :, m]), basis, kpt_kp, @view(ψkp[:, m]))
        end

        # Threaded over the sketch orbitals
        @views parallel_loop_over_range(1:size(ψk, 2); allocate_local_storage) do n, storage
            ifft!(storage.ψnk_real, basis, kpt, ψk[:, n])
            storage.Wnk_real .= 0
            add_exchange_kp!(storage.Wnk_real, basis, storage.ψnk_real,
                             eachslice(ψkp_real; dims=4), occupied_red.occupation[ikp],
                             occupied_red.kweights[ikp], kernel_q, phase)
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
