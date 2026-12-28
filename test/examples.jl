@testitem "Run examples" tags=[:slow, :example, :dont_test_mpi] begin
    # Wannier.jl is only installed on Julia 1.12 or newer, see runtests.jl
    has_wannier = !isnothing(Base.find_package("Wannier"))
    skipped_examples = has_wannier ? String[] : ["hybrid_bands.jl"]

    function list_examples()
        res = String[]
        for (root, dirs, files) in walkdir(joinpath(@__DIR__, "..", "examples"))
            for file in files
                if endswith(file, ".jl") && !(file in skipped_examples)
                    push!(res, joinpath(root, file))
                end
            end
        end
        res
    end

    for path in list_examples()
        dir, file = splitdir(path)
        @testset "$(file)" begin
            cd(dir) do
                include(path)
            end
        end
    end
end
