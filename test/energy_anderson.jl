@testitem "Energy Anderson potential mixing" tags=[:minimal] setup=[TestCases] begin
    silicon = TestCases.silicon
    model = model_DFT(silicon.lattice, silicon.atoms, silicon.positions;
                      functionals=LDA(), temperature=0.01, smearing=Smearing.Gaussian())
    basis = PlaneWaveBasis(model; Ecut=3, silicon.kgrid, fft_size=(9, 9, 9))
    kwargs = (; mixing=LdosMixing(), tol=1e-7, seed=1234, callback=identity)
    reference = DFTK.scf_potential_mixing(basis; kwargs...)
    result = DFTK.scf_potential_mixing(basis; kwargs...,
                                      acceleration=DFTK.EnergyAndersonAcceleration())
    @test reference.converged
    @test result.converged
    @test result.n_iter > 2  # The first step has no history.
    @test result.ρ ≈ reference.ρ atol=1e-7
    @test result.energies.total ≈ reference.energies.total atol=1e-9 rtol=0
end

@testitem "Energy Anderson negative curvature" tags=[:minimal] begin
    using LinearAlgebra
    # A concave quadratic with zero current slope tests the hard case of
    # the trust-region problem. The extrapolation saturates the potential bound.
    acceleration = DFTK.EnergyAndersonAcceleration()
    current = (; V=[0.0, 0.0], r=[0.0, 1.0], ρ=[0.0, 0.0], R=[0.0, 0.0], E=0.0)
    old = (; V=[1.5, 0.0], r=[1.0, 1.0], ρ=[1.0, 0.0], R=[-1.0, 0.0], E=-0.5)
    α = 0.5
    @test DFTK._energy_anderson_step!(acceleration, old, α, 1.0) ≈ old.V + α * old.r
    proposed = DFTK._energy_anderson_step!(acceleration, current, α, 1.0)
    correction = proposed - (current.V + α * current.r)
    @test norm(correction) ≈ α * norm(current.r)
    @test iszero(correction[2])
end
