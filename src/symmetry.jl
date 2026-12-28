# This file contains functions to handle the symetries.
# The type SymOp is defined in Symop.jl

include("external/spglib.jl")

# A symmetry (W, w) (or (S, τ)) induces a symmetry in the Brillouin zone that the
# Hamiltonian at S k is unitary equivalent to that at k, which we exploit to reduce
# computations. The relationship is
#   S = W'
#   τ = -W^-1 w
# (valid both in reduced and Cartesian coordinates). In our notation the rotation matrix
# W and translation w are such that, for each atom of type A at position a, W a + w is also
# an atom of type A.

# The full (reducible) Brillouin zone is implicitly represented by a set of (irreducible)
# kpoints (see explanation in docs). Each irreducible k-point k comes with a list of
# symmetry operations (S, τ) (containing at least the trivial operation (I, 0)), where S is
# a unitary matrix (/!\ in Cartesian but not in reduced coordinates) and τ a translation
# vector. The k-point is then used to represent implicitly the information at all the
# kpoints Sk. The relationship between the Hamiltonians is
#   H_{Sk} = U H_k U*, with
#   (Uu)(x) = u(W x + w)
# or in Fourier space
#   (Uu)(G) = e^{-i G τ} u(S^-1 G)
# In particular, we can choose the eigenvectors at Sk as u_{Sk} = U u_k

# We represent then the BZ as a set of irreducible points `kpoints`, and a set of weights
# `kweights` (summing to 1). The value of observables is given by a weighted sum over the
# irreducible kpoints, plus a symmetrization operation (which depends on the particular way
# the observable transforms under the symmetry).

# There is by decreasing cardinality
# - The group of symmetry operations of the lattice
# - The group of symmetry operations of the crystal (model.symmetries)
# - The group of symmetry operations of the crystal that preserves the BZ mesh (basis.symmetries)

# See https://juliamolsim.github.io/DFTK.jl/stable/developer/symmetries/ for details.

"""
`:none` if no element has a magnetic moment, else `:collinear` or `:full`.
"""
function determine_spin_polarization(magnetic_moments)
    isempty(magnetic_moments) && return :none
    all_magmoms = normalize_magnetic_moment.(magnetic_moments)
    all(iszero, all_magmoms) && return :none
    all(iszero(magmom[1:2]) for magmom in all_magmoms) && return :collinear

    :full
end


"""
Return the Symmetry operations given a `hall_number`.

This function allows to directly access to the space group operations in the
`spglib` database. To specify the space group type with a specific choice,
`hall_number` is used.

The definition of `hall_number` is found at
[Space group type](https://spglib.readthedocs.io/en/latest/dataset.html#dataset-spg-get-dataset-spacegroup-type).
"""
function symmetry_operations(hall_number::Integer)
    Ws, ws = Spglib.get_symmetry_from_database(hall_number)
    [SymOp(W, w) for (W, w) in zip(Ws, ws)]
end

@doc raw"""
Return the symmetries given an atomic structure with optionally designated magnetic moments
on each of the atoms. The symmetries are determined using spglib.
"""
@timing function symmetry_operations(lattice, atoms, positions, magnetic_moments=[];
                                     tol_symmetry=SYMMETRY_TOLERANCE,
                                     check_symmetry=SYMMETRY_CHECK)
    spin_polarization = determine_spin_polarization(magnetic_moments)
    dimension   = count(!iszero, eachcol(lattice))
    if isempty(atoms) || dimension != 3
        # spglib doesn't support these cases, so we default to no symmetries
        return [one(SymOp)]
    end

    if spin_polarization == :full
        @warn("Symmetry detection not yet supported in full spin polarization. " *
              "Returning no symmetries")
        return [one(SymOp)]
    end

    atom_groups = [findall(Ref(pot) .== atoms) for pot in Set(atoms)]
    cell = spglib_cell(lattice, atom_groups, positions, magnetic_moments)
    Ws, ws = try
        if spin_polarization == :none
            Spglib.get_symmetry(cell, tol_symmetry)
        elseif spin_polarization == :collinear
            rotations, translations, spin_flips = Spglib.get_symmetry_with_site_tensors(
                cell, tol_symmetry)
            # Keep only the symmetries that don't flip the spins
            rotations[spin_flips.==1], translations[spin_flips.==1]
            # Taking into account the symmetries that flip spins here would mean detecting 
            # antiferromagnetic order (where the down orbitals are the up orbitals 
            # translated by half a cell) and optimizing by computing only the up channel of 
            # the orbitals and building the density by symmetry. So, the density has two 
            # components, but the orbitals have only one spin channel.
            # This would cut runtime by a factor 2.
        end
    catch e
        if e isa Spglib.SpglibError
            msg = ("spglib failed to get the symmetries. Check your lattice, use a " *
                   "uniform BZ mesh or disable symmetries. Spglib reported : " * e.msg)
            throw(Spglib.SpglibError(msg))
        else
            rethrow()
        end
    end

    symmetries = [SymOp(W, w) for (W, w) in zip(Ws, ws)]
    if check_symmetry
        _check_symmetries(symmetries, lattice, atom_groups, positions; tol_symmetry)
    end
    symmetries
end
function symmetry_operations(system::AbstractSystem; kwargs...)
    pseudopotentials = fill(nothing, length(system))
    parsed = parse_system(system, pseudopotentials)
    symmetry_operations(parsed.lattice, parsed.atoms, parsed.positions,
                        parsed.magnetic_moments; kwargs...)
end

@timing function _check_symmetries(symmetries::AbstractVector{<:SymOp},
                                   lattice, atom_groups, positions;
                                   tol_symmetry=SYMMETRY_TOLERANCE)
    # Check (W, w) maps atoms to equivalent atoms in the lattice
    for symop in symmetries
        W, w = symop.W, symop.w

        # Check (A W A^{-1}) is orthogonal
        Wcart = lattice * W / lattice
        if maximum(abs, Wcart'Wcart - I) > tol_symmetry
            error("Issue in symmetry determination: Non-orthogonal rotation matrix.")
        end

        for group in atom_groups
            group_positions = positions[group]
            for coord in group_positions
                # If all elements of a difference in diffs is integer, then
                # W * coord + w and pos are equivalent lattice positions
                if !any(c -> is_approx_integer(W * coord + w - c; atol=tol_symmetry), group_positions)
                    error("Issue in symmetry determination: Cannot map the atom at position " *
                          "$coord to another atom of the same element under the symmetry " *
                          "operation (W, w):\n($W, $w)")
                end
            end
        end
    end
end

# Approximate in; can be performance-critical, so we optimize in case of rationals
_is_approx_in(x::AbstractArray{<:Rational}, X)  = any(isequal(x), X)
_is_approx_in(x::AbstractArray{T}, X) where {T} = any(y -> isapprox(x, y; atol=sqrt(eps(T))), X)

"""
Filter out the symmetry operations that don't respect the symmetries of the discrete BZ grid
"""
function symmetries_preserving_kgrid(symmetries, kgrid::AbstractKgrid)
    # First apply symmetries as the provided k-points can be arbitrary
    # (e.g. only along a line or similar)
    all_kcoords = unfold_kcoords(reducible_kcoords(kgrid).kcoords, symmetries)
    kcoords_normalized = normalize_kpoint_coordinate.(all_kcoords)
    function preserves_grid(symop)
        all(_is_approx_in(normalize_kpoint_coordinate(symop.S * k), kcoords_normalized)
            for k in kcoords_normalized)
    end
    filter(preserves_grid, symmetries)
end
# Special case for Monkhorst-Pack grids since the generic function above
# is quadratic in the number of k-points.
function symmetries_preserving_kgrid(symmetries, kgrid::MonkhorstPack)
    # Spglib only supports shifts that are 0 or 1//2, so the same holds true
    # for our irreducible_kcoords function. We disable all symmetries in this case.
    are_shifts_supported_by_spglib = all(ks -> ks in (0, 1//2), kgrid.kshift)
    if !are_shifts_supported_by_spglib && length(symmetries) > 1
        return filter(isone, symmetries)
    end

    # we have to check if S * k is in the grid for all k
    # by linearity, it is enough to check the origin and
    # (1/kgrid_size[1], 0, 0), (0, 1/kgrid_size[2], 0), (0, 0, 1/kgrid_size[3]).
    kcoords_normalized = normalize_kpoint_coordinate.(reducible_kcoords(kgrid).kcoords)

    function preserves_kgrid(symop)
        function _check(dx, dy, dz)
            k = (kgrid.kshift .+ Vec3(dx, dy, dz)) .// kgrid.kgrid_size
            normalize_kpoint_coordinate(symop.S * k) ∈ kcoords_normalized
        end
        _check(0, 0, 0) && _check(1, 0, 0) && _check(0, 1, 0) && _check(0, 0, 1)
    end

    filter(preserves_kgrid, symmetries)
end

"""
Filter out the symmetry operations that don't respect the symmetries of the discrete real-space grid
"""
function symmetries_preserving_rgrid(symmetries, fft_size)
    is_in_grid(r) = all(zip(r, fft_size)) do (ri, size)
        abs(ri * size - round(ri * size)) / size ≤ SYMMETRY_TOLERANCE
    end

    onehot3(i) = (x = zeros(Bool, 3); x[i] = true; Vec3(x))
    function preserves_grid(symop)
        all(is_in_grid(symop.W * onehot3(i) .// fft_size[i] + symop.w) for i=1:3)
    end

    filter(preserves_grid, symmetries)
end

@doc raw"""
Apply various standardisations to a lattice and a list of atoms. It uses spglib to detect
symmetries (within `tol_symmetry`), then cleans up the lattice according to the symmetries
(unless `correct_symmetry` is `false`) and returns the resulting standard lattice
and atoms. If `primitive` is `true` (default) the primitive unit cell is returned, else
the conventional unit cell is returned.
"""
function standardize_atoms(lattice, atoms, positions, magnetic_moments=[]; kwargs...)
    @assert length(atoms) == length(positions)
    @assert isempty(magnetic_moments) || (length(atoms) == length(magnetic_moments))
    atom_groups = [findall(Ref(pot) .== atoms) for pot in Set(atoms)]
    ret = spglib_standardize_cell(lattice, atom_groups, positions, magnetic_moments; kwargs...)
    (; ret.lattice, atoms, ret.positions, ret.magnetic_moments)
end


# The little group of the k-point `kcoord` (reduced coordinates): all symmetry operations
# of `symmetries`, which map k onto itself up to a reciprocal lattice vector, S k = k + G.
function little_group(symmetries, kcoord; tol_symmetry=SYMMETRY_TOLERANCE)
    filter(symop -> is_approx_integer(symop.S * kcoord - kcoord; atol=tol_symmetry), symmetries)
end

"""
Apply a symmetry operation to eigenvectors `ψk` at a given `kpoint` to obtain an
equivalent point in [-0.5, 0.5)^3 and associated eigenvectors (expressed in the
basis of the new ``k``-point).
"""
function apply_symop(symop::SymOp, basis, kpoint, ψk::AbstractVecOrMat)
    isone(symop) && return kpoint, ψk

    # Apply S and reduce coordinates to interval [-0.5, 0.5)
    # Doing this reduction is important because
    # of the finite kinetic energy basis cutoff
    @assert all(-0.5 .≤ kpoint.coordinate .< 0.5)
    Sk = normalize_kpoint_coordinate(symop.S * kpoint.coordinate)
    @assert all(-0.5 .≤ Sk .< 0.5)

    # Check whether the resulting k-point is in the basis:
    ikfull = findfirst(1:length(basis.kpoints)) do idx
        all(isinteger, basis.kpoints[idx].coordinate - Sk)
    end
    if isnothing(ikfull)
        # Build new k-point datastructure
        Skpoint = Kpoint(basis, Sk, kpoint.spin)
    else
        Skpoint = basis.kpoints[ikfull]
        @assert Skpoint.coordinate ≈ Sk
    end
    Skpoint, apply_symop(symop, basis, kpoint, Skpoint, ψk)
end

# Transform the eigenvectors `ψk` at `kpoint` to eigenvectors at the given k-point
# `Skpoint`, whose coordinate must agree with S k up to a reciprocal lattice vector.
function apply_symop(symop::SymOp, basis, kpoint, Skpoint, ψk::AbstractVecOrMat)
    S, τ = symop.S, symop.τ
    kshift = round.(Int, Skpoint.coordinate - S * kpoint.coordinate)
    @assert Skpoint.coordinate ≈ S * kpoint.coordinate + kshift

    # Since the eigenfunctions of the Hamiltonian at k and Sk satisfy
    #      u_{Sk}(x) = u_{k}(S^{-1} (x - τ))
    # their Fourier transform is related as
    #      ̂u_{Sk}(G) = e^{-i G \cdot τ} ̂u_k(S^{-1} G)
    invS = Mat3{Int}(inv(S))
    Gs_full = [G + kshift for G in to_cpu(G_vectors(basis, Skpoint))]
    iGs_irred = map(Gs_full) do G_full
        igired = index_G_vectors(basis, kpoint, invS * G_full)
        @assert igired !== nothing
        igired
    end
    phases = [cis2pi(-dot(G_full, τ)) for G_full in Gs_full]
    iGs_irred = to_device(basis.architecture, iGs_irred)
    phases    = to_device(basis.architecture, phases)
    phases .* selectdim(ψk, 1, iGs_irred)
end

"""
Apply a symmetry operation to a density.
"""
function apply_symop(symop::SymOp, basis, ρin; kwargs...)
    isone(symop) && return ρin
    symmetrize_ρ(basis, ρin; symmetries=[symop], kwargs...)
end

# Accumulates the symmetrized versions of the density ρin into ρaccu (in Fourier space).
# No normalization is performed. This function is optimized for CPU and GPU.
function accumulate_over_symmetries!(ρaccu, ρin, basis::PlaneWaveBasis{T}, symmetries) where {T}
    # For each G vector and symmetry S:
    # Transform ρin -> to the partial density at S * k.
    #
    # Since the eigenfunctions of the Hamiltonian at k and Sk satisfy
    #      u_{Sk}(x) = u_{k}(S^{-1} (x - τ))
    # with Fourier transform
    #      ̂u_{Sk}(G) = e^{-i G \cdot τ} ̂u_k(S^{-1} G)
    # equivalently
    #     ρ ̂_{Sk}(G) = e^{-i G \cdot τ} ̂ρ_k(S^{-1} G) 
    if all(isone, symmetries)
        ρaccu .= ρin
        return ρaccu
    end

    Gs = reshape(G_vectors(basis), size(ρaccu))
    fft_size = basis.fft_size

    # Need to transfer  symmetry data to the GPU as isbit data
    symm_invS = to_device(basis.architecture, [Mat3{Int}(inv(symop.S)) for symop in symmetries])
    symm_τ = to_device(basis.architecture, [symop.τ for symop in symmetries])
    n_symm = length(symmetries)

    # Looping over symmetries inside of map! on G vectors allow for a single GPU kernel launch
    map!(ρaccu, Gs) do G
        acc = zero(complex(T))
        # Explicit loop over indices because AMDGPU does not support zip() in map!
        for i_symm in 1:n_symm
            invS = symm_invS[i_symm]
            τ = symm_τ[i_symm]
            idx = index_G_vectors(fft_size, invS * G)
            acc += isnothing(idx) ? zero(complex(T)) :
                        iszero(τ) ? ρin[idx] : cis2pi(-T(dot(G, τ))) * ρin[idx]
        end
        acc
    end
    ρaccu
end

"""
Symmetrize a density by applying all the basis (by default) symmetries and forming the average.
"""
@views @timing function symmetrize_ρ(basis, ρ::AbstractArray{T};
                                     symmetries=basis.symmetries) where {T}
    ρin_fourier  = fft(basis, ρ)
    ρout_fourier = zero(ρin_fourier)
    for σ = 1:size(ρ, 4)
        accumulate_over_symmetries!(ρout_fourier[:, :, :, σ],
                                    ρin_fourier[:, :, :, σ], basis, symmetries)
    end
    inv_fft = T <: Real ? irfft : ifft
    inv_fft(basis, ρout_fourier ./ length(symmetries))
end

"""
Symmetrise the density matrix γ_k = ∑_n f_n |ψ_nk⟩⟨ψ_nk| (with f_n > 0) at the k-point kpt
over its little group G_k = {g : S_g k = k + G}, i.e. γ_k ← γbar_k = 1/|G_k| ∑_g U_g γ_k U_g*.
Returns approximate natural orbitals and occupations of γbar_k, as many as were passed.
This function only does *approximate* symmetrisation, i.e.
it assumes that ``∑_n f_n |ψ_nk⟩⟨ψ_nk|`` is already almost commuting with the symmetry operations.
"""
function symmetrize_density_matrix(basis::PlaneWaveBasis, kpt, ψk, occk; n_iter=2,
                                   tol_symmetry=SYMMETRY_TOLERANCE)
    symops_k = little_group(basis.symmetries, kpt.coordinate; tol_symmetry)
    n_symop  = length(symops_k)
    (isempty(occk) || n_symop == 1) && return (; ψ=ψk, occupation=occk)

    function apply_γbar(X)
        # γbar_k X = 1/|G_k| ∑_g (U_g ψk) Diagonal(occk) (U_g ψk)' X
        sum(symops_k) do symop
            Φ = apply_symop(symop, basis, kpt, kpt, ψk)
            Φ * (occk ./ n_symop .* (Φ' * X))
        end
    end

    # Since ψk is symmetric up to a small asymmetry s, the dominant eigenspace of γbar_k
    # is well separated (occupations f_n versus O(f_n s²)). We find it by a subspace
    # iteration starting from ψk, where each step squares the remaining asymmetry.
    X = ψk
    for _ = 1:n_iter
        X = ortho_qr(apply_γbar(X))
    end
    occupation, V = eigen(Hermitian(X' * apply_γbar(X)))
    (; ψ=X * V, occupation)
end

"""
Symmetrise the density matrix γ_k = ∑_n f_n |ψ_nk⟩⟨ψ_nk| (with f_n > 0) for all k.
Returns approximate natural orbitals and occupations. Note, that this function only does
*approximate* symmetrisation, i.e. it assumes that ``∑_n f_n |ψ_nk⟩⟨ψ_nk|`` is already almost
commuting with the lattice symmetries. It is assumed (but not checked) that only the occupied
orbitals are passed.
"""
@timing function symmetrize_density_matrix(basis::PlaneWaveBasis, ψ, occupation; kwargs...)
    # Only needed for symmetry-reduced k-point grids, where the orbitals at the other k-points
    # are obtained by BZ unfolding (see unfold_orbitals). On a full k-point grid no
    # symmetrisation is needed and can be skipped.
    if basis.n_irreducible_kpoints == length(basis.kgrid)
        return (; ψ, occupation)
    end
    symmetrized = map(basis.kpoints, ψ, occupation) do kpt, ψk, occk
        symmetrize_density_matrix(basis, kpt, ψk, occk; kwargs...)
    end
    (; ψ=getfield.(symmetrized, :ψ), occupation=getfield.(symmetrized, :occupation))
end


"""
Symmetrize the stress tensor, given as a Matrix in Cartesian coordinates
"""
function symmetrize_stresses(model::Model, stresses; symmetries)
    # see (A.28) of https://arxiv.org/pdf/0906.2569.pdf
    stresses_symmetrized = zero(stresses)
    for symop in symmetries
        W_cart = matrix_red_to_cart(model, symop.W)
        stresses_symmetrized += W_cart * stresses / W_cart
    end
    stresses_symmetrized /= length(symmetries)
    stresses_symmetrized
end
function symmetrize_stresses(basis::PlaneWaveBasis, stresses; symmetries=basis.symmetries)
    symmetrize_stresses(basis.model, stresses; symmetries)
end

"""
Find the symmetry preimage of `position`, returning the corresponding index in `positions_group`.
"""
function find_symmetry_preimage(positions_group, position, symop;
                                tol_symmetry=SYMMETRY_TOLERANCE)
    # see (A.27) of https://arxiv.org/pdf/0906.2569.pdf
    # (but careful that our symmetries are r -> Wr+w, not R(r+f))
    other_at = symop.W \ (position - symop.w)

    # Find the index of the atom to which idx is mapped to by the symmetry operation.
    # To avoid issues due to numerical noise we compute the deviations from being
    # an integer shift (thus equivalent by translational symmetry) for all atoms in
    # the group and pick the smallest one.
    smallest_deviation, i_other_at = findmin(positions_group) do at
        δat = at - other_at
        maximum(abs, δat - round.(δat))
    end
    # Note, that without a fudging factor this occasionally fails:
    @assert smallest_deviation < 10tol_symmetry

    i_other_at
end

function symmetrize_forces(positions::AbstractVector, atom_groups::AbstractVector, forces;
                           symmetries, tol_symmetry=SYMMETRY_TOLERANCE)
    symmetrized_forces = zero(forces)
    for group in atom_groups, symop in symmetries
        positions_group = positions[group]
        for (idx, position) in enumerate(positions_group)
            i_other_at = find_symmetry_preimage(positions_group, position, symop; tol_symmetry)

            # (A.27) is in Cartesian coordinates, and since Wcart is orthogonal,
            # Fsymcart = Wcart * Fcart <=> Fsymred = inv(Wred') Fred
            symmetrized_forces[group[idx]] += inv(symop.W') * forces[group[i_other_at]]
        end
    end
    symmetrized_forces / length(symmetries)
end
function symmetrize_forces(model::Model, forces; kwargs...)
    symmetrize_forces(model.positions, model.atom_groups, forces; kwargs...)
end

"""
Symmetrize the forces in *reduced coordinates*, forces given as an array `forces[iel][α,i]`.
"""
function symmetrize_forces(basis::PlaneWaveBasis, forces)
    symmetrize_forces(basis.model, forces; basis.symmetries)
end

"""
Symmetrize the Hubbard occupation matrix according to the l quantum number of the manifold.
"""
function symmetrize_hubbard_n(model, manifold::ResolvedOrbitalManifold,
                              hubbard_n::Array{Matrix{Complex{T}}};
                              symmetries, tol_symmetry=SYMMETRY_TOLERANCE) where {T}
    # For now we apply symmetries only on nII terms, not on cross-atom terms (nIJ)
    # WARNING: To implement +V this will need to be changed!

    positions = model.positions[manifold.iatoms]
    nspins = size(hubbard_n, 1)
    natoms = size(hubbard_n, 2)
    ldim = 2*manifold.l+1

    # Initialize the hubbard_n matrix
    ns = [zeros(Complex{T}, ldim, ldim) for _ in 1:nspins, _ in 1:natoms, _ in 1:natoms]
    for symmetry in symmetries
        Wcart = model.lattice * symmetry.W * model.inv_lattice
        WigD = wigner_d_matrix(manifold.l, Wcart)
        for σ in 1:nspins, iatom in 1:natoms
            sym_atom = find_symmetry_preimage(positions, positions[iatom], symmetry;
                                              tol_symmetry)
            # n_{g·b} = D_g n_b D_gᵀ, with b = g⁻¹·a the preimage of a
            ns[σ, iatom, iatom] .+= WigD * hubbard_n[σ, sym_atom, sym_atom] * WigD'
        end
    end
    ns ./= length(symmetries)
    ns
end

"""
Symmetrize the polarization in *reduced coordinates*.
"""
function symmetrize_polarization(P; symmetries)
    symmetrized_P = zero(P)
    for symop in symmetries
        # Polarization is just a vector
        symmetrized_P += symop.W * P
    end
    symmetrized_P ./ length(symmetries)
end

""""
Convert a `basis` into one that doesn't use BZ symmetry.
This is mainly useful for debug purposes (e.g. in cases we don't want to
bother thinking about symmetries).
"""
function unfold_bz(basis::PlaneWaveBasis)
    if length(basis.symmetries) == 1
        return basis
    else
        # TODO This can be optimized much better by avoiding the recomputation
        #      of the terms wherever possible.
        use_symmetry_for_kpoint_reduction = false
        return PlaneWaveBasis(basis.model, basis.Ecut,
                              basis.fft_size, basis.fft_size_xc,
                              basis.variational, basis.kgrid,
                              basis.symmetries_respect_rgrid,
                              use_symmetry_for_kpoint_reduction,
                              basis.comm_kpts, basis.architecture)
    end
end

# Find the index of the irreducible k-point in `kpoints_irred` and the symmetry operation
# (out of `symmetries`), which maps that irreducible k-point to kpt_red
function unfold_mapping(kpoints_irred, symmetries, kpt_red)
    k_unfolded = normalize_kpoint_coordinate(kpt_red.coordinate)
    for (ik_irred, kpt_irred) in enumerate(kpoints_irred)
        kpt_red.spin == kpt_irred.spin || continue
        for symop in symmetries
            Sk_irred = normalize_kpoint_coordinate(symop.S * kpt_irred.coordinate)
            Sk_irred ≈ k_unfolded && return ik_irred, symop
        end
    end
    error("Invalid unfolding of BZ")
end

function unfold_bz(scfres; skip_hamiltonian=false)
    if !(scfres.basis.comm_kpts == MPI.COMM_WORLD)
        error("Brillouin zone symmetry unfolding not supported with MPI yet")
    end
    if scfres.basis.n_irreducible_kpoints < mpi_nprocs(scfres.basis.comm_kpts)
        # Note: if this routine is ever generalized for MPI,
        # need special care for potentially duplicated KP
        error("Brillouin zone symmetry unfolding not supported with duplicated k-points")
    end
    basis_unfolded = unfold_bz(scfres.basis)
    unfolded = unfold_orbitals(scfres.basis, scfres.basis.kpoints, scfres.basis.kweights,
                               scfres.ψ, scfres.occupation)
    (; kpoints, kweights, ψ, occupation, ik_irreds) = unfolded
    @assert length(kpoints) == length(basis_unfolded.kpoints)
    @assert kweights ≈ basis_unfolded.kweights

    eigenvalues = [scfres.eigenvalues[ik] for ik in ik_irreds]
    if skip_hamiltonian
        energies, ham = nothing, nothing
    else
        energies, ham = energy_hamiltonian(basis_unfolded, ψ, occupation;
                                           scfres.ρ, scfres.τ, scfres.hubbard_n,
                                           eigenvalues, scfres.εF)
        @assert energies.total ≈ scfres.energies.total
    end
    new_scfres = (; basis=basis_unfolded, ψ, ham, eigenvalues, occupation)
    merge(scfres, new_scfres)
end

"""
Unfold orbitals and occupations given at the irreducible k-points `kpoints_irred` of all
MPI ranks (e.g. from [`gather_orbitals`](@ref)) to the full Monkhorst-Pack grid of `basis`.
Each k-point of the full grid occurs once (duplicates over MPI ranks are dropped), with
weights summing to one per spin. `ik_irreds` maps each k-point of the result to the
index of the irreducible k-point (in `kpoints_irred`) it was obtained from.
"""
@timing function unfold_orbitals(basis::PlaneWaveBasis{T}, kpoints_irred, kweights_irred,
                                 ψ, occupation) where {T}
    # For each k-point S k in the star of an irreducible k-point k, U ψ_k is a
    # valid choice of orbitals at S k (see apply_symop) with the same occupations.
    @assert length(ψ) == length(occupation) == length(kpoints_irred) == length(kweights_irred)
    if basis.n_irreducible_kpoints == length(basis.kgrid)
        # Nothing to unfold, but drop the k-points duplicated over MPI ranks (see the
        # PlaneWaveBasis constructor), such that each k-point of the grid occurs once.
        ik_irreds = unique(ik -> (kpoints_irred[ik].spin, kpoints_irred[ik].coordinate),
                           eachindex(kpoints_irred))
        return (; kpoints=kpoints_irred[ik_irreds], kweights=kweights_irred[ik_irreds],
                  ψ=ψ[ik_irreds], occupation=occupation[ik_irreds], ik_irreds)
    end

    # The k-points of all MPI ranks (incl. spin and duplicates) are needed.
    if length(kpoints_irred) != basis.model.n_spin_components * length(basis.kcoords_global)
        error("Length of kpoints/ψ/occupation does not match number of irreducible kpoints. " *
              "Did you call gather_orbitals before calling this function ?")
    end

    kdata = irreducible_kcoords(basis.kgrid, [one(SymOp)])
    kcoords_full  = convert(Vector{Vec3{T}}, kdata.kcoords)
    kpoints_full  = build_kpoints(basis.model, basis.fft_size, kcoords_full, basis.Ecut;
                                  basis.variational, basis.architecture)
    kweights_full = fill(one(T) / length(kcoords_full), length(kpoints_full))
    @assert basis.model.n_spin_components * length(basis.kgrid) == length(kpoints_full)

    unfolded = map(kpoints_full) do kpt
        ik_irred, symop = unfold_mapping(kpoints_irred, basis.symmetries, kpt)
        ψSk = apply_symop(symop, basis, kpoints_irred[ik_irred], kpt, ψ[ik_irred])
        (; ψk=ψSk, occk=occupation[ik_irred], ik_irred)
    end
    (; kpoints=kpoints_full, kweights=kweights_full,
       ψ=getfield.(unfolded, :ψk), occupation=getfield.(unfolded, :occk),
       ik_irreds=getfield.(unfolded, :ik_irred))
end


function unfold_kcoords(kcoords, symmetries)
    # unfold
    all_kcoords = [normalize_kpoint_coordinate(symop.S * kcoord)
                   for kcoord in kcoords, symop in symmetries]
    # uniquify
    digits = ceil(Int, -log10(SYMMETRY_TOLERANCE))
    unique(all_kcoords) do k
        # if x and y are both close to a round value, round(x)===round(y), except at zero
        # where 0.0 and -0.0 are considered different by unique. Add 0.0 to make both
        # -0.0 and 0.0 equal to 0.0
        normalize_kpoint_coordinate(round.(k; digits) .+ 0.0)
    end
end
