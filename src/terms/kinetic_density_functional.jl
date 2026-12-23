"""
Density-dependent kinetic energy from a libxc LDA, GGA, or meta-GGA kinetic functional,
such as `:gga_k_tfvw` for Thomas-Fermi plus von Weizsäcker.
"""
struct KineticDensityFunctional
    functional::Functional

    # Threshold for potential terms: Below this value a potential term is counted as zero.
    potential_threshold::Real

    function KineticDensityFunctional(functional; potential_threshold=0)
        fun = functional isa Functional ? functional : DispatchFunctional(functional)
        @assert kind(fun) == :k
        new(fun, potential_threshold)
    end
end

Base.show(io::IO, kinetic::KineticDensityFunctional) =
    print(io, "KineticDensityFunctional($(kinetic.functional))")

function (kinetic::KineticDensityFunctional)(basis::PlaneWaveBasis{T}) where {T}
    # Hook into the logic of the exchange correlation functional to also evaluate
    # kinetic energy functionals as the structure of both types of functionals
    # is essentially the same
    TermXc(Functional[kinetic.functional], one(T), T(kinetic.potential_threshold),
           nothing, nothing)
end
