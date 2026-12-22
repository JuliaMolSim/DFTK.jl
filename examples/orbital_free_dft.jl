# # Orbital-free DFT
#
# In orbital-free DFT (OF-DFT) the kinetic energy is an explicit functional of the
# electron density instead of being expressed through orbitals. The ground state is
# therefore found by minimising the energy directly over the density, which avoids
# solving Kohn-Sham eigenproblems altogether. This makes OF-DFT an efficient
# approach for systems with nearly-free-electron character such as simple metals.
# In this example we compute bulk aluminium using the Thomas-Fermi plus
# von Weizsäcker kinetic energy functional.

using DFTK
using AtomsBuilder
using Plots
using PseudoPotentialData

## Bulk aluminium (cubic conventional fcc cell)
system = bulk(:Al; cubic=true)

## Local BLPS pseudopotential designed for orbital-free DFT computations
## (no non-local projectors).
pseudopotentials = PseudoFamily("blps.nc.nr.lda.v1_0.canonical.psp8")

## Thomas-Fermi + von Weizsäcker kinetic energy functional and LDA
## exchange-correlation
model = model_OFDFT(system; kinetic_functional=:gga_k_tfvw, functionals=LDA(),
                    pseudopotentials)
basis = PlaneWaveBasis(model; Ecut=15, kgrid=(1, 1, 1))

## Minimise the energy over the density, starting from a uniform density guess
ρ = guess_density(basis, UniformDensity())
result = direct_minimization(basis; ρ, maxiter=500)

#-

result.energies

# The converged electron density (slice through the cell):
heatmap(result.ρ[:, :, 1, 1]; c=:blues)
