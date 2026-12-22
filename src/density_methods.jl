# TODO Refactor and simplify the method zoo a little here.

abstract type DensityConstructionMethod                  end
abstract type AtomicDensity <: DensityConstructionMethod end

struct RandomDensity            <: DensityConstructionMethod end
struct UniformDensity           <: DensityConstructionMethod end
struct CoreDensity              <: AtomicDensity end
struct CoreKineticEnergyDensity <: AtomicDensity end
struct ValenceDensityGaussian   <: AtomicDensity end
struct ValenceDensityPseudo     <: AtomicDensity end
struct ValenceDensityAuto       <: AtomicDensity end

"""
Guess a reasonable kinetic energy density starting from a density `ρ` or
`nothing` if no kinetic energy density is required by the model. For now uses
the von Weizsäcker kinetic energy density; this may change in the future.
"""
function guess_kinetic_energy_density(basis::PlaneWaveBasis, ρ::AbstractArray)
    if any(needs_τ, basis.terms)
        von_weizsaecker_kinetic_energy_density(basis, ρ)
    else
        nothing
    end
end

function guess_density(basis::PlaneWaveBasis, magnetic_moments=[];
                       n_electrons=basis.model.n_electrons)
    if is_orbital_free(basis)
        guess_density(basis, UniformDensity(); n_electrons)
    else
        guess_density(basis, ValenceDensityAuto(), magnetic_moments; n_electrons)
    end
end
function guess_density(basis::PlaneWaveBasis, system::AbstractSystem;
                       n_electrons=basis.model.n_electrons)
    # Using no pseudopotentials is ok, only magnetic moments are read from the system here.
    pseudopotentials = fill(nothing, length(system))
    parsed_system = parse_system(system, pseudopotentials)
    length(parsed_system.positions) == length(basis.model.positions) || error(
        "System and model contain different numbers of positions"
    )
    all(parsed_system.positions .== basis.model.positions) || error(
        "System positions do not match model positions")
    # TODO: assuming here that the model and system atoms are identical. Cannot check this
    # TODO: because we parse the system separately from the parsing done by the Model
    # TODO: constructor, so the pseudopotentials (if present) are not identical in memory
    atomic_density(basis, ValenceDensityAuto(), parsed_system.magnetic_moments, n_electrons)
end

@doc raw"""
Build a random charge density normalized to the provided number of electrons.
"""
function random_density(basis::PlaneWaveBasis; kwargs...)
    guess_density(basis, RandomDensity(); kwargs...)
end

function guess_density(basis::PlaneWaveBasis{T}, ::RandomDensity;
                       n_electrons=basis.model.n_electrons) where {T}
    ρtot  = rand(T, basis.fft_size)
    ρtot  = ρtot .* n_electrons ./ (sum(ρtot) * basis.dvol)  # Integration to n_electrons
    ρspin = nothing
    if basis.model.n_spin_components > 1
        ρspin = rand((-1, 1), basis.fft_size) .* rand(T, basis.fft_size) .* ρtot
        @assert all(abs.(ρspin) .≤ ρtot)
    end
    ρ = ρ_from_total_and_spin(ρtot, ρspin)
    mpi_bcast!(ρ, basis.comm_kpts)  # Enforce numerically identical density across MPI ranks
end

function guess_density(basis::PlaneWaveBasis{T}, ::UniformDensity;
                       n_electrons=basis.model.n_electrons) where {T}
    @assert basis.model.n_spin_components == 1
    ρtot = ones(T, basis.fft_size..., 1)
    ρtot .* n_electrons ./ (sum(ρtot) * basis.dvol)  # Integration to n_electrons
end

@doc raw"""
    guess_density(basis::PlaneWaveBasis, method::DensityConstructionMethod,
                  magnetic_moments=[]; n_electrons=basis.model.n_electrons)

Build a superposition of atomic densities (SAD) guess density or a rarndom guess density.

The guess atomic densities are taken as one of the following depending on the input
`method`:

-`RandomDensity()`: A random density, normalized to the number of electrons
`basis.model.n_electrons`. Does not support magnetic moments.
-`UniformDensity()`: A uniform density, normalized to the number of electrons
`basis.model.n_electrons`. Does not support magnetic moments.
-`ValenceDensityAuto()`: A combination of the `ValenceDensityGaussian` and
`ValenceDensityPseudo` methods where elements whose pseudopotentials provide numeric
valence charge density data use them and elements without use Gaussians.
-`ValenceDensityGaussian()`: Gaussians of length specified by `atom_decay_length`
normalized for the correct number of electrons:
```math
\hat{ρ}(G) = Z_{\mathrm{valence}} \exp\left(-(2π \text{length} |G|)^2\right)
```
- `ValenceDensityPseudo()`: Numerical pseudo-atomic valence charge densities from the
pseudopotentials. Will fail if one or more elements in the system has a pseudopotential
that does not have valence charge density data.

When magnetic moments are provided, construct a symmetry-broken density guess.
The magnetic moments should be specified in units of ``μ_B``.
"""
function guess_density(basis::PlaneWaveBasis, method::AtomicDensity, magnetic_moments=[];
                       n_electrons=basis.model.n_electrons)
    atomic_density(basis, method, magnetic_moments, n_electrons)
end

# Build a charge density from total and spin densities constructed as superpositions of
# atomic densities.
function atomic_density(basis::PlaneWaveBasis, method::AtomicDensity, magnetic_moments,
                        n_electrons)
    ρtot = atomic_total_density(basis, method)
    ρspin = atomic_spin_density(basis, method, magnetic_moments)
    ρ = ρ_from_total_and_spin(ρtot, ρspin)

    N = sum(ρ) * basis.model.unit_cell_volume / prod(basis.fft_size)
    if !isnothing(n_electrons) && (N > 0)
        ρ .*= n_electrons / N  # Renormalize to the correct number of electrons
    end
    ρ
end

# Build a total charge density without spin information from a superposition of atomic
# densities.
function atomic_total_density(basis::PlaneWaveBasis{T}, method::AtomicDensity;
                              coefficients=ones(T, length(basis.model.atoms))) where {T}
    atomic_density_superposition(basis, method; coefficients)
end

# Build a spin density from a superposition of atomic densities and provided magnetic
# moments (with units ``μ_B``).
function atomic_spin_density(basis::PlaneWaveBasis{T}, method::AtomicDensity,
                             magnetic_moments) where {T}
    model = basis.model
    if model.spin_polarization in (:none, :spinless)
        isempty(magnetic_moments) && return nothing
        error("Initial magnetic moments can only be used with collinear models.")
    end

    # If no magnetic moments start with a zero spin density
    magmoms = Vec3{T}[normalize_magnetic_moment(magmom) for magmom in magnetic_moments]
    if all(iszero, magmoms)
        @warn("Returning zero spin density guess, because no initial magnetization has " *
              "been specified in any of the given elements / atoms. Your SCF will likely " *
              "not converge to a spin-broken solution.")
        return zeros(T, basis.fft_size)
    end

    @assert length(magmoms) == length(basis.model.atoms)
    coefficients = map(basis.model.atoms, magmoms) do atom, magmom
        iszero(magmom[1:2]) || error("Non-collinear magnetization not yet implemented")
        magmom[3] ≤ n_elec_valence(atom) || error(
            "Magnetic moment $(magmom[3]) too large for element $(species(atom)) " *
            "with only $(n_elec_valence(atom)) valence electrons."
        )
        magmom[3] / n_elec_valence(atom)
    end::AbstractVector{T}  # Needed to ensure type stability in final guess density

    atomic_density_superposition(basis, method; coefficients)
end

# Perform an atomic density superposition. The density is constructed in reciprocal space
# using the provided atomic form-factors and coefficients and applying an inverse Fourier
# transform to yield the real-space density.
function atomic_density_superposition(basis::PlaneWaveBasis{T},
                                      method::AtomicDensity;
                                      coefficients=ones(T, length(basis.model.atoms))
                                      ) where {T}
    form_factors, iG2ifnorm = atomic_density_form_factors(basis, method)

    # Pre-allocation of large arrays for GPU efficiency
    Gs = G_vectors(basis)
    indices = to_device(basis.architecture, collect(1:length(Gs)))
    ρ = zeros_like(indices, Complex{T})
    ρ_tmp = similar(ρ)

    for (igroup, group) in enumerate(basis.model.atom_groups)
        for iatom in group
            r = basis.model.positions[iatom]
            ff_group = @view form_factors[:, igroup]
            map!(iG -> cis2pi(-dot(Gs[iG], r)) * ff_group[iG2ifnorm[iG]], ρ_tmp, indices)
            ρ .+= ρ_tmp .* (coefficients[iatom] / sqrt(basis.model.unit_cell_volume))
        end
    end

    irfft(basis, reshape(ρ, basis.fft_size))
end

"""
Returns the form factors at unique values of |G + q| (in Cartesian coordinates).
Additionally, returns a mapping from any G index to the corresponding entry in the form_factors array.
"""
function atomic_density_form_factors(basis::PlaneWaveBasis{T}, method::AtomicDensity) where {T<:Real}
    G_cart = vec(G_vectors_cart(basis))

    # For efficiency, get unique norms |G| and the mapping such that norm(G[i]) = unique_ps[iG2ifnorm[i]]
    unique_ps, iG2ifnorm = unique_norms_and_mapping(G_cart)

    form_factors = similar(unique_ps, length(unique_ps), length(basis.model.atom_groups))
    for (igroup, group) in enumerate(basis.model.atom_groups)
        element = basis.model.atoms[first(group)]
        @inbounds form_factors[:, igroup] .= atomic_density(element, unique_ps, method)
    end

    (; form_factors, iG2ifnorm)
end

#
# Check for presence of certain densities in elements
#

"""Check presence of model valence density (as an initial guess)."""
has_valence_density(::Element) = false

"""Check presence of model core charge density (non-linear core correction)."""
has_core_density(::Element) = false

"""Check presence of model core kinetic energy density (non-linear core correction for τ)."""
has_core_kinetic_energy_density(::Element) = false

has_core_density(el::ElementPsp)  = has_core_density(el.psp)
has_core_kinetic_energy_density(el::ElementPsp) = has_core_kinetic_energy_density(el.psp)
has_valence_density(el::ElementPsp) = has_valence_density(el.psp)

#
# Atomic density dispatches for elements
#

function atomic_density(element::Union{Element,<:ElementPsp}, Gnorm::Real, dens::AtomicDensity)
    first(atomic_density(element, [Gnorm], dens))  # Dispatch to vector version
end

"""Gaussian valence charge density using Abinit's coefficient table, in Fourier space."""
function atomic_density(element::Element, Gnorms::AbstractVector, ::ValenceDensityGaussian)
    charge = charge_ionic(element)
    decay_length = atom_decay_length(element)
    map(Gnorms) do Gnorm
        # Note: cannot pass element to GPU kernel, because not isbit
        charge * exp(-(Gnorm * decay_length)^2)
    end
end
function atomic_density(element::Element, Gnorms::AbstractVector, ::ValenceDensityAuto)
    if has_valence_density(element)
        atomic_density(element, Gnorms, ValenceDensityPseudo())
    else
        atomic_density(element, Gnorms, ValenceDensityGaussian())
    end
end

function atomic_density(element::Element, Gnorms::AbstractVector, ::CoreDensity)
    @assert !has_core_density(element)
    zeros_like(Gnorms)
end
function atomic_density(element::Element, Gnorms::AbstractVector, ::CoreKineticEnergyDensity)
    @assert !has_core_kinetic_energy_density(element)
    zeros_like(Gnorms)
end

function atomic_density(element::ElementPsp, Gnorms::AbstractVector, ::ValenceDensityPseudo)
    eval_psp_valence_density_fourier(element.psp, Gnorms)
end
function atomic_density(element::ElementPsp, Gnorms::AbstractVector, ::CoreDensity)
    if has_core_density(element)
        eval_psp_core_density_fourier(element.psp, Gnorms)
    else
        zeros_like(Gnorms)
    end
end
function atomic_density(element::ElementPsp, Gnorms::AbstractVector, ::CoreKineticEnergyDensity)
    if has_core_kinetic_energy_density(element)
        eval_psp_core_kinetic_energy_density_fourier(element.psp, Gnorms)
    else
        zeros_like(Gnorms)
    end
end

#
# Some data we need for the Gaussian densities
#

# Get the lengthscale of the valence density for an atom with `n_elec_core` core
# and `n_elec_valence` valence electrons.
function atom_decay_length(n_elec_core, n_elec_valence)
    # Adapted from ABINIT/src/32_util/m_atomdata.F90,
    # from which also the data has been taken.

    n_elec_valence = round(Int, n_elec_valence)
    if n_elec_valence == 0
        return 0.0
    end

    data = if n_elec_core < 0.5
        # Bare ions: Adjusted on 1H and 2He only
        [0.6, 0.4, 0.3, 0.25, 0.2]
    elseif n_elec_core < 2.5
        # 1s2 core: Adjusted on 3Li, 6C, 7N, and 8O
        [1.8, 1.4, 1.0, 0.7, 0.6, 0.5, 0.4, 0.35, 0.3]
    elseif n_elec_core < 10.5
        # Ne core (1s2 2s2 2p6): Adjusted on 11na, 13al, 14si and 17cl
        [2.0, 1.6, 1.25, 1.1, 1.0, 0.9, 0.8, 0.7 , 0.7, 0.7, 0.6]
    elseif n_elec_core < 12.5
        # Mg core (1s2 2s2 2p6 3s2): Adjusted on 19k, and on n_elec_core==10
        [1.9, 1.5, 1.15, 1.0, 0.9, 0.8, 0.7, 0.6 , 0.6, 0.6, 0.5]
    elseif n_elec_core < 18.5
        # Ar core (Ne + 3s2 3p6): Adjusted on 20ca, 25mn and 30zn
        [2.0, 1.8, 1.5, 1.2, 1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.65, 0.6]
    elseif n_elec_core < 28.5
        # Full 3rd shell core (Ar + 3d10): Adjusted on 31ga, 34se and 38sr
        [1.5, 1.25, 1.15, 1.05, 1.00, 0.95, 0.95, 0.9, 0.9, 0.85, 0.85, 0.80,
         0.8 , 0.75, 0.7]
    elseif n_elec_core < 36.5
        # Krypton core (Ar + 3d10 4s2 4p6): Adjusted on 39y, 42mo and 48cd
        [2.0, 2.00, 1.60, 1.40, 1.25, 1.10, 1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.7]
    else
        # For the remaining elements, consider a function of n_elec_valence only
        [2.0 , 2.00, 1.55, 1.25, 1.15, 1.10, 1.05, 1.0 , 0.95, 0.9, 0.85, 0.85, 0.8]
    end
    data[min(n_elec_valence, length(data))]
end
atom_decay_length(sp::Element) = atom_decay_length(n_elec_core(sp), n_elec_valence(sp))
