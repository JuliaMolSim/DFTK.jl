@testitem "Run examples" tags=[:slow, :example, :dont_test_mpi] begin
    # TODO Re-enable once DFTK supports Wannier.jl 0.4 (Wannier.jl 0.3 is incompatible to Optim 2)
    disabled_examples = ["hybrid_bands.jl"]

    function list_examples()
        res = String[]
        for (root, dirs, files) in walkdir(joinpath(@__DIR__, "..", "examples"))
            for file in files
                if endswith(file, ".jl") && !(file in disabled_examples)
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
