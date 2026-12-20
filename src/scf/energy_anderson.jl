"""
    DFTK.EnergyAndersonAcceleration(; m=20, maxcond=1e6)

Energy-based Anderson acceleration for [`DFTK.scf_potential_mixing`](@ref). It fits
a quadratic free-energy model to the recent densities and raw potential residuals.
The model is regularized using the measured free energies and the asymmetry of
the estimated cross-curvatures.

Use a fresh instance for each SCF run. `m` is the maximum number of past states
(`m=0` disables acceleration). Old states are discarded when the condition number
of the preconditioned residual differences exceeds `maxcond`. The extrapolation
is computed on the CPU of the first k-point rank, including for GPU runs.
"""
struct EnergyAndersonAcceleration
    history::Vector{NamedTuple}
    m::Int
    maxcond::Float64

    function EnergyAndersonAcceleration(; m::Integer=20, maxcond::Real=1e6)
        m ≥ 0 || throw(ArgumentError("m must be nonnegative"))
        maxcond ≥ 1 || throw(ArgumentError("maxcond must be at least one"))
        new(NamedTuple[], m, maxcond)
    end
end

@timing "Energy Anderson acceleration" function _scf_potential_step(
    acceleration::EnergyAndersonAcceleration, info, α
)
    (; Vin, Pinv_δV, basis) = info
    iszero(acceleration.m) && return Vin .+ α .* Pinv_δV

    comm = basis.comm_kpts
    if mpi_master(comm)
        V = vec(to_cpu(Vin))
        r = vec(to_cpu(Pinv_δV))
        ρ = vec(to_cpu(info.ρ))
        R = vec(to_cpu(info.Vout - Vin))
        E = info.energies.total
        Vnext = reshape(_energy_anderson_step!(acceleration, (; V, r, ρ, R, E),
                                               α, basis.dvol), size(Vin))
    else
        Vnext = Array{eltype(Vin)}(undef, size(Vin))
    end
    mpi_nprocs(comm) > 1 && mpi_bcast!(Vnext, comm)
    to_device(basis.architecture, Vnext)
end

function _energy_anderson_step!(acceleration, sample, α, dvol)
    (; history, m, maxcond) = acceleration
    (; V, r, ρ, R, E) = sample
    α = convert(eltype(V), α)
    Vnext = V .+ α .* r
    while !isempty(history)
        Z = _energy_anderson_differences(history, :r, r)
        X = _energy_anderson_differences(history, :V, V)
        @. X += α * Z
        fac = qr!(Z)
        if length(history) > length(r) || iszero(norm(fac.R)) || cond(fac.R) > maxcond
            popfirst!(history)
            continue
        end
        Y = _energy_anderson_differences(history, :ρ, ρ)
        D = _energy_anderson_differences(history, :R, R)
        ΔE = [(old.E - E) / dvol for old in history]
        c = _energy_anderson_coefficients(fac, X, Y, D, r, R, ΔE, abs(α) * norm(r))
        mul!(Vnext, X, c, one(eltype(Vnext)), one(eltype(Vnext)))
        break
    end
    length(history) == m && popfirst!(history)
    push!(history, map(copy, sample))
    Vnext
end

function _energy_anderson_differences(history, key, current)
    differences = similar(current, length(current), length(history))
    for (i, old) in enumerate(history)
        @views differences[:, i] .= getproperty(old, key) .- current
    end
    differences
end

function _energy_anderson_coefficients(fac, X, Y, D, r, R, ΔE, radius)
    # The raw potential residual is the density gradient up to a constant.
    # All energy quantities here are divided by the common FFT volume element.
    g = Y' * R
    A = Y' * D
    H = (A + A') / 2
    # Each chord defect compares its measured energy change with the
    # trapezoidal integral of the free-energy derivative along the chord.
    H += Diagonal(2 .* abs.(ΔE - g - diag(H) / 2))
    # Measure cross-curvature disagreement in orthonormal coordinates for Z = QR.
    # The matrix absolute value of the skew part adds its singular values as curvature.
    Rqr = fac.R
    T = UpperTriangular(Rqr) \ Matrix{eltype(g)}(I, length(g), length(g))
    skew = T' * ((A - A') / 2) * T
    U = svd(skew)
    H += Rqr' * (U.V * Diagonal(U.S) * U.Vt) * Rqr

    Hr = Symmetric(T' * H * T)
    λ, W = eigen(Hr)
    if first(λ) > 0
        # Allow a predicted residual up to √2 times the least-squares minimum.
        c_ls = -(fac \ r)
        center = Rqr * c_ls
        radius_residual = norm(r + fac.Q * center)
        step = _energy_anderson_trust_step(λ, W' * (T' * g + Hr * center), radius_residual)
        return c_ls + T * (W * step)
    end

    # Near a saddle the residual can grow while the energy decreases. Bound
    # the potential correction ‖Xc‖ instead and discard null directions of X.
    U = svd(qr(X).R)
    keep = U.S .> max(1e-10, eps(eltype(U.S))) * first(U.S)
    any(keep) || return zero(g)
    T = U.V[:, keep] * Diagonal(inv.(U.S[keep]))
    λ, W = eigen(Symmetric(T' * H * T))
    T * (W * _energy_anderson_trust_step(λ, W' * (T' * g), radius))
end

# Global minimizer of g⋅s + s'Bs/2 on a ball, in the eigenbasis of B.
function _energy_anderson_trust_step(λ, g, radius)
    iszero(radius) && return zero(g)
    λmin = first(λ)
    if λmin > 0
        newton = -g ./ λ
        norm(newton) ≤ radius && return newton
    end

    gaps = λ .- λmin
    lowest = gaps .≤ 32eps(eltype(λ)) * maximum(abs, λ)
    # With no gradient in the lowest eigenspace the shift can hit -λmin.
    # Add a component in that eigenspace to reach the boundary if λmin < 0.
    if λmin ≤ 0 && norm(g[lowest]) ≤ 32eps(eltype(λ)) * norm(g)
        step = zero(g)
        step[.!lowest] = -g[.!lowest] ./ gaps[.!lowest]
        step_norm = norm(step)
        if step_norm ≤ radius
            if λmin < 0
                step[1] = -copysign(sqrt(max(zero(radius), radius^2 - step_norm^2)), g[1])
            end
            return step
        end
    end

    # Solve the secular equation for the shift relative to -λmin.
    lo, hi = max(zero(λmin), λmin), norm(g) / radius
    for _ = 1:64
        mid = (lo + hi) / 2
        if norm(g ./ (gaps .+ mid)) > radius
            lo = mid
        else
            hi = mid
        end
    end
    -g ./ (gaps .+ hi)
end
