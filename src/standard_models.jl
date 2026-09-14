# High-level convenience functions to make standard models
# Note: When adding a function here, also add a method taking an AbstractSystem
#       to external/atomsbase.jl

"""
Convenience constructor around [`Model`](@ref),
which builds a standard atomic (kinetic + atomic potential) model.

## Keyword arguments
- `pseudopotentials`: Set the pseudopotential information for the atoms
   of the passed system. Can be (a) a list of pseudopotential objects
   (one for each atom), where a `nothing` element indicates that the
   Coulomb potential should be used for that atom or (b)
   a `PseudoPotentialData.PseudoFamily` to automatically determine the
   pseudopotential from the specified pseudo family or (c)
   a `Dict{Symbol,String}` mapping an atomic symbol
   to the pseudopotential to be employed.
- `extra_terms`: Specify additional terms to be passed to the
  [`Model`](@ref) constructor.
- `kinetic_blowup`: Specify a blowup function for the kinetic
  energy term, see e.g [`BlowupCHV`](@ref).

# Examples
```julia-repl
julia> model_atomic(system; pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"))
```
Construct an atomic system using the specified pseudo-dojo pseudopotentials for all
atoms of the system.

```julia-repl
julia> model_atomic(system; pseudopotentials=Dict(:Si => "path/to/pseudofile.upf"))
```
same thing, but specify the pseudopotential path explicitly in a dictionary.
"""
function model_atomic(system::AbstractSystem; pseudopotentials, kwargs...)
    # Note: We are enforcing to specify pseudopotentials at this interface
    # (unlike the lower-level Model interface) because the argument is that
    # automatically defaulting to the Coulomb potential will generally trip
    # people over and could too easily lead to garbage results
    #
    parsed = parse_system(system, pseudopotentials)
    model_atomic(parsed.lattice, parsed.atoms, parsed.positions;
                 parsed.magnetic_moments, kwargs...)
end
function model_atomic(lattice::AbstractMatrix,
                      atoms::Vector{<:Element},
                      positions::Vector{<:AbstractVector};
                      extra_terms=[], kinetic_blowup=BlowupIdentity(), kwargs...)
    @assert !(:terms in keys(kwargs))
    terms = [Kinetic(; blowup=kinetic_blowup),
             AtomicLocal(),
             AtomicNonlocal(),
             Ewald(),
             PspCorrection(),
             extra_terms...]
    if :temperature in keys(kwargs) && kwargs[:temperature] != 0
        terms = [terms..., Entropy()]
    end
    Model(lattice, atoms, positions; model_name="atomic", terms, kwargs...)
end


"""
Build an orbital-free DFT model.

`kinetic_functional` specifies the kinetic energy functional as a
[functional symbol from libxc](https://libxc.gitlab.io/functionals/)(e.g. `:gga_k_tfvw`),
a `KineticDensityFunctional` or an object subtyping `DftFunctionals.Functional`.
The keyword `functionals` specifies XC, as in [`model_DFT`](@ref).

# Examples
```julia-repl
julia> model_OFDFT(system; functionals=PBE(), kinetic_functional=:gga_k_tfvw,
                   pseudopotentials=PseudoFamily("dojo.nc.sr.lda.v0_4_1.standard.upf"))

```
builds [`PBE`](@ref) model with the von Weizsäcker kinetic energy functional for
a passed system.
"""
function model_OFDFT(lattice::AbstractMatrix, atoms::Vector{<:Element},
                     positions::Vector{<:AbstractVector};
                     kinetic_functional, functionals, kwargs...)
    @assert !(:terms in keys(kwargs))
   
    kfun = (kinetic_functional isa KineticDensityFunctional ? kinetic_functional
            : KineticDensityFunctional(kinetic_functional))
    (; model_name, dftterms) = _parse_functionals([functionals])
    terms = [kfun,
             AtomicLocal(),
             Ewald(),
             PspCorrection(),
             Hartree(),
             dftterms...]
    Model(lattice, atoms, positions; model_name="$(kfun.functional)+$model_name", terms, kwargs...)
end
function model_OFDFT(system::AbstractSystem; pseudopotentials, kwargs...)
    # Note: We are deliberately enforcing the user to specify pseudopotentials here.
    # See the implementation of model_atomic for a rationale why
    parsed = parse_system(system, pseudopotentials)
    model_OFDFT(parsed.lattice, parsed.atoms, parsed.positions;
                parsed.magnetic_moments, kwargs...)
end

"""
Build a DFT model from the specified atoms with the specified XC functionals.

The `functionals` keyword argument takes either an [`Xc`](@ref) object,
a list of objects subtyping `DftFunctionals.Functional` or a list of
`Symbol`s. For the latter any [functional symbol from libxc](https://libxc.gitlab.io/functionals/)
can be specified, see examples below.
Note, that most DFT models require two symbols in the `functionals` list
(one for the exchange and one for the correlation part).
For the most important standard functionals, convenience wrappers can be
used to directly pass the right set of arguments to the `functionals` keyword.
See for example [`LDA`](@ref), [`PBE`](@ref), [`PBEsol`](@ref), [`SCAN`](@ref),
[`r2SCAN`](@ref), [`PBE0`](@ref).

If `functionals=[]` (empty list), then a reduced Hartree-Fock model is constructed.

All other keyword arguments
but `functional` are passed to [`model_atomic`](@ref) and from
there to [`Model`](@ref).

Note in particular that the `pseudopotential` keyword
argument is mandatory to specify pseudopotential information. This can be easily
achieved for example using the `PseudoFamily` struct from the `PseudoPotentialData`
package as shown below:

!!! warn "Hybrid DFT is experimental"
         The interface for Hybrid DFT models may change at any moment,
         which is not considered a breaking change.
         Note further that at this stage (Feb 2026) there are still
         known performance bottle necks in the code.

# Examples
```julia-repl
julia> model_DFT(system; functionals=LDA(), temperature=0.01,
                 pseudopotentials=PseudoFamily("dojo.nc.sr.lda.v0_4_1.standard.upf"))

```
builds an [`LDA`](@ref) model for a passed system
with specified smearing temperature.

```julia-repl
julia> model_DFT(system; functionals=[:lda_x, :lda_c_pw], temperature=0.01,
                 pseudopotentials=PseudoFamily("dojo.nc.sr.lda.v0_4_1.standard.upf"))
```
Alternative syntax specifying the functionals directly
via their libxc codes.

```julia-repl
julia> model_DFT(system; functionals=HSE(μ=0.2, exx_fraction=0.1),
                 pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_5_1-fix.standard.upf"))
```
Build an HSE06 model with custom range-separation parameter and custom exact exchange fraction.

```julia-repl
julia> using SimpleDFTD3
julia> functionals=PBE()
julia> model_DFT(system; functionals, extra_terms=[DFTD3(functionals; damping="D3(BJ)")],
                 pseudopotentials=PseudoFamily("dojo.nc.sr.pbe.v0_4_1.standard.upf"))
```
Build a PBE-D3(BJ) model.
"""
function model_DFT(system::AbstractSystem; pseudopotentials, functionals, kwargs...)
    # Note: We are deliberately enforcing the user to specify pseudopotentials here.
    # See the implementation of model_atomic for a rationale why
    #
    # TODO Could check consistency between pseudos and passed functionals
    parsed = parse_system(system, pseudopotentials)
    _model_DFT(functionals, parsed.lattice, parsed.atoms, parsed.positions;
               parsed.magnetic_moments, kwargs...)
end
function model_DFT(lattice::AbstractMatrix, atoms::Vector{<:Element},
                   positions::Vector{<:AbstractVector}; functionals, kwargs...)
    _model_DFT(functionals, lattice, atoms, positions; kwargs...)
end
function _model_DFT(functionals::AbstractVector, args...; extra_terms=[], kwargs...)
    (; model_name, dftterms) = _parse_functionals(functionals)
    model_atomic(args...;
                 extra_terms=[Hartree(), dftterms..., extra_terms...], model_name, kwargs...)
end
_model_DFT(xc::Xc, args...; kwargs...) = _model_DFT([xc], args...; kwargs...)

function _parse_functionals(functionals::AbstractVector)
    # The idea is for the functionals keyword argument to be pretty smart in the long run,
    # such that things like
    #  - `model_DFT(system; functionals=B3LYP())`
    #  - `model_DFT(system; functionals=[LibxcFunctional(:lda_x)])`
    #  - `model_DFT(system; functionals=[:lda_x, :lda_c_pw, HubbardU(data)])`
    #  - `model_DFT(system; functionals=[:hyb_gga_xc_pbeh])'
    # will all work.
    # This function does the parsing and returns the terms and model_name to be used
    # with model_atomic

    exx  = nothing
    xc   = nothing
    rest = eltype(functionals)[]
    for fun in functionals
        if fun isa ExactExchange
            exx = fun
        elseif fun isa Xc
            xc = fun
        else
            push!(rest, fun)
        end
    end

    if !isnothing(xc) && !isempty(rest)
        throw(ArgumentError("Cannot provide both xc object and constituent functionals " *
        "to functionals keyword."))
    end
    xc = @something xc Xc(rest)
    if isempty(xc.functionals) && !isnothing(exx)
        throw(ArgumentError("Cannot use model_DFT to construct Hartree-Fock models. " * 
                            "Use model_HF for this purpose."))
    end

    # Add hybrid functional if functional is hybrid, but no EXX given so far.
    hyb_params = hybrid_parameters(xc)
    if isnothing(exx) && !isnothing(hyb_params)
        (; kernel, scaling_factor) = parse_hybrid_parameters_(; hyb_params...)
        exx = ExactExchange(; kernel, scaling_factor)
    end

    if isempty(xc.functionals)
        @assert isnothing(exx)
        model_name = "rHF"
    else
        model_name = join(string.(xc.functionals), "+")
    end
    (; model_name, dftterms=filter(!isnothing, [xc, exx]))
end


"""
Build an Hartree-Fock model from the specified atoms.

!!! warn "Hartree-Fock is experimental"
         The interface may change at any moment, which is not considered a breaking change.
         Note further that at this stage (Feb 2026) there are still known performance bottle
         necks in the code.
"""
function model_HF(system::AbstractSystem; pseudopotentials,
                  exx_kernel::InteractionKernel=ProbeCharge(BareCoulomb()),
                  extra_terms=[], kwargs...)
    # Note: We are deliberately enforcing the user to specify pseudopotentials here.
    # See the implementation of model_atomic for a rationale why
    #
    extra_terms=[Hartree(), ExactExchange(; kernel=exx_kernel), extra_terms...]
    model_atomic(system; pseudopotentials, model_name="HF", extra_terms, kwargs...)
end
function model_HF(lattice::AbstractMatrix, atoms::Vector{<:Element},
                  positions::Vector{<:AbstractVector};
                  exx_kernel::InteractionKernel=ProbeCharge(BareCoulomb()),
                  extra_terms=[], kwargs...)
    extra_terms=[Hartree(), ExactExchange(; kernel=exx_kernel), extra_terms...]
    model_atomic(lattice, atoms, positions; model_name="HF", extra_terms, kwargs...)
end


#
# Convenient shorthands for frequently used functionals
#

"""
Specify an LDA model (Perdew & Wang parametrization) in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1103/PhysRevB.45.13244>.
Possible keyword arguments are those accepted by [`Xc`](@ref).
"""
LDA(; kwargs...) = Xc([:lda_x, :lda_c_pw]; kwargs...)

"""
Specify an PBE GGA model in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1103/PhysRevLett.77.3865>.
Possible keyword arguments are those accepted by [`Xc`](@ref).
"""
PBE(; kwargs...) = Xc([:gga_x_pbe, :gga_c_pbe]; kwargs...)

"""
Specify an PBEsol GGA model in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1103/physrevlett.100.136406>.
Possible keyword arguments are those accepted by [`Xc`](@ref).
"""
PBEsol(; kwargs...) = Xc([:gga_x_pbe_sol, :gga_c_pbe_sol]; kwargs...)

"""
Specify a SCAN meta-GGA model in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1103/PhysRevLett.115.036402>.
Possible keyword arguments are those accepted by [`Xc`](@ref).
"""
SCAN(; kwargs...) = Xc([:mgga_x_scan, :mgga_c_scan]; kwargs...)

"""
Specify a r2SCAN meta-GGA model in conjunction with [`model_DFT`](@ref)
<http://doi.org/10.1021/acs.jpclett.0c02405>.
Possible keyword arguments are those accepted by [`Xc`](@ref).
"""
r2SCAN(; kwargs...) = Xc([:mgga_x_r2scan, :mgga_c_r2scan]; kwargs...)

"""
Specify a PBE0 hybrid functional in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1063/1.478522>
Possible keyword arguments are those accepted by the [`HybridFunctional`](@ref) function.
"""
PBE0(; kwargs...) = HybridFunctional([:hyb_gga_xc_pbeh]; kwargs...)

"""
Specify a HSE06 hybrid functional in conjunction with [`model_DFT`](@ref)
<https://doi.org/10.1063/1.2404663>
Possible keyword arguments are those accepted by the [`HybridFunctional`](@ref) function.
We use the range separation parameter suggested by Libxc (`μ=0.11/bohr`) by default.
Notice, that other codes by default use different values:
- VASP uses `HSE(; μ=0.2/u"Å")` by default
- Quantum Espresso uses `HSE(; μ=0.106)` if `input_dft='hse'`
- Quantum Espresso uses `HSE(; μ=0.11)`  if `input_dft='xc-000i-000i-000i-428l'`
"""
HSE(; kwargs...) = HybridFunctional([:hyb_gga_xc_hse06]; kwargs...)

"""
Helper function to setup a hybrid DFT / range-separated hybrid DFT model
with [`model_DFT`](@ref). Possible keyword arguments are those accepted by the [`Xc`](@ref)
term as well as the following:
- `exx_fraction`: Custom exact exchange / screened Coulomb fraction. If not specified,
  the Libxc default will be used.
- `exx_kernel`: The type of [`InteractionKernel`](@ref) to employ. If not specified,
  the function will query Libxc and employ a [`BareCoulomb`](@ref) (wrapped in
  [`ProbeCharge`](@ref)) or [`ShortRangeCoulomb`](@ref)
  kernel with the range-separation parameter `μ`.
- `μ`: Range-separation parameter. If not specified, Libxc default is used.
  Ignored for global hybrids or if `exx_kernel` is provided.
"""
function HybridFunctional(libxc_symbols::Vector{Symbol}; exx_fraction=nothing,
                          exx_kernel=nothing, μ=nothing, kwargs...)
    xc = Xc(libxc_symbols; kwargs...)
    hyb_params = hybrid_parameters(xc)
    range_separation_parameter = @something μ Some(hyb_params.range_separation_parameter)
    parsed = parse_hybrid_parameters_(; hyb_params..., range_separation_parameter)
    kernel = @something exx_kernel parsed.kernel
    scaling_factor = @something exx_fraction parsed.scaling_factor
    [xc, ExactExchange(; scaling_factor, kernel)]
end

function parse_hybrid_parameters_(; exx_sr=nothing, exx_lr=nothing,
                                    range_separation_kernel=nothing,
                                    range_separation_parameter=nothing)
    if isnothing(range_separation_kernel)
        @assert exx_lr == exx_sr
        return (; scaling_factor=exx_sr, kernel=ProbeCharge(BareCoulomb()))
    elseif range_separation_kernel == :erf
        if exx_lr > 0
            error("Range separation with non-zero long-range exact exchange not yet available.")
        else
            return (; scaling_factor=exx_sr,
                      kernel=ShortRangeCoulomb(range_separation_parameter))
        end
    else
        error("Range separation based on $range_separation_kernel kernels " *
              "not yet implemented.")
    end
end

function is_orbital_free(model::Model)
    all(model.term_types) do term
        term isa Union{KineticDensityFunctional, AtomicLocal, Ewald,
                       PspCorrection, Hartree, Xc}
    end
end
is_orbital_free(basis::PlaneWaveBasis) = is_orbital_free(basis.model)
