module DFTKAMDGPUExt
using AMDGPU
using PrecompileTools
using LinearAlgebra
import DFTK: CPU, GPU, precompilation_workflow
using DFTK

DFTK.synchronize_device(::GPU{<:AMDGPU.ROCArray}) = AMDGPU.synchronize(; stop_hostcalls=true)

function DFTK.memory_usage(::GPU{<:AMDGPU.ROCArray})
    merge(DFTK.memory_usage(CPU()), (; gpu=AMDGPU.memory_stats().live))
end

# rocFFT defines mul! only for out-of-place plans and applies in-place plans with *,
# but DFTK's ifft! and fft! apply the in-place plans with mul!.
function LinearAlgebra.mul!(y::AMDGPU.ROCArray{T, N},
                            p::AMDGPU.rocFFT.cROCFFTPlan{T, K, true, N},
                            x::AMDGPU.ROCArray{T, N}) where {T, K, N}
    y === x || copyto!(y, x)
    p * y
end

# Additional performance-related workarounds and fixes can be found in the file
# ext/LOBPCGEigensolverAMDGPUExt.jl in https://github.com/JuliaMolSim/LOBPCGEigensolver.jl
# As of August 2026 this is mostly for the 5-argument mul! function.

# Ensure precompilation is only performed if an AMD GPU is available
# AMDGPU pre-compiliation is currently broken on Julia 1.11,
# see https://github.com/JuliaMolSim/DFTK.jl/issues/1278
if AMDGPU.functional() && !(v"1.11" <= VERSION < v"1.12")
    # Precompilation block with a basic workflow
    @setup_workload begin
        # very artificial silicon ground state example
        a = 10.26
        lattice = a / 2 * [[0 1 1.];
                        [1 0 1.];
                        [1 1 0.]]
        pseudofile = joinpath(@__DIR__, "..", "test", "pseudos", "gth", "Si.pbe-hgh.upf")
        Si = ElementPsp(:Si, Dict(:Si => pseudofile))
        atoms     = [Si, Si]
        positions = [ones(3)/8, -ones(3)/8]
        magnetic_moments = [2, -2]

        @compile_workload begin
            precompilation_workflow(lattice, atoms, positions, magnetic_moments;
                                    architecture=GPU(ROCArray))
        end
    end
end

end
