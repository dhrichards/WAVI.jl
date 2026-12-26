export SaturationFracture, saturation_response, saturation_tangent

include("saturation_law.jl")
include("saturation_tangent.jl")

"""
    SaturationFracture(; strength=200e3, beta=1e-6, nu=0.325, anderson_depth=12, solver=:picard, krylov_dim=64, max_newton=50)

Rounded, biaxially initiated, shared-opening rheology for floating ice.
Pass as the `fracture` keyword of `Model`. Strength is the uniaxial
tensile strength in Pa. Both beta and Poisson's ratio nu are dimensionless.
Use solver=:newton for a matrix-free Newton solve with flexible GMRES,
a line search and WAVI's wavelet preconditioner. krylov_dim sets the
restart length and max_newton limits updates per activation pass.
For an assembled CPU Jacobian use solver=:direct (sparse LU) or
solver=:pardiso (requires loading MKL_jll).
With solver=:picard set anderson_depth=0 to disable acceleration.
The model allocates its own state when constructed. See
`model.fracture.state` for H-grid fields including `cover`, `history`,
`opening_rate`, `branch`, `driving_stress`, `Rxx`, `Ryy` and `Rxy`.
"""
struct SaturationFracture{S} <: AbstractFracture
    strength::Float64
    beta::Float64
    nu::Float64
    anderson_depth::Int
    solver::Symbol
    krylov_dim::Int
    max_newton::Int
    state::S
end

function SaturationFracture(; strength=200e3, beta=1e-6, nu=0.325, anderson_depth=12, solver=:picard, krylov_dim=64, max_newton=50)
    isfinite(strength) && strength >= 0 || throw(ArgumentError("strength must be finite and nonnegative in Pa"))
    isfinite(beta) && beta >= 0 || throw(ArgumentError("beta must be finite and nonnegative"))
    0 <= nu < 0.5 || throw(ArgumentError("require 0 <= nu < 0.5"))
    anderson_depth isa Integer && anderson_depth >= 0 || throw(ArgumentError("anderson_depth must be a nonnegative integer"))
    solver in (:picard, :newton, :direct, :pardiso) || throw(ArgumentError("solver must be :picard, :newton, :direct or :pardiso"))
    krylov_dim isa Integer && krylov_dim > 0 || throw(ArgumentError("krylov_dim must be positive"))
    max_newton isa Integer && max_newton > 0 || throw(ArgumentError("max_newton must be positive"))
    return SaturationFracture(Float64(strength), Float64(beta), Float64(nu), Int(anderson_depth), solver, Int(krylov_dim), Int(max_newton), nothing)
end

function reconstruct_on_grid(f::SaturationFracture, grid::Grid)
    dims = (grid.nx, grid.ny)
    if f.state !== nothing
        size(f.state.cover) == dims || throw(DimensionMismatch("fracture state and ice grid differ"))
        return SaturationFracture(f.strength, f.beta, f.nu, f.anderson_depth, f.solver, f.krylov_dim, f.max_newton, map(copy, f.state))
    end
    state = (; cover=ones(dims), history=zeros(dims), opening_rate=zeros(dims),
             branch=zeros(Int8, dims), driving_stress=zeros(dims),
             Rxx=zeros(dims), Ryy=zeros(dims), Rxy=zeros(dims),
             dxx=zeros(dims), dyy=zeros(dims), dxy=zeros(dims),
             next_cover=ones(dims), next_history=zeros(dims), invalid=fill(false, dims))
    return SaturationFracture(f.strength, f.beta, f.nu, f.anderson_depth, f.solver, f.krylov_dim, f.max_newton, state)
end

function on_architecture(arch::AbstractArchitecture, f::SaturationFracture)
    isnothing(f.state) && return f
    return SaturationFracture(f.strength, f.beta, f.nu, f.anderson_depth, f.solver, f.krylov_dim, f.max_newton, map(a -> on_architecture(arch, a), f.state))
end

function reconstruct_on_subdomain(::SaturationFracture, ::Grid, ::NTuple{4,<:Integer})
    throw(ArgumentError("SaturationFracture currently supports single-domain BasicSpec and GPUSpec"))
end

# No scalar viscosity damage. Fracture activation is checked only after
# equilibration. Transport is committed with thickness, never by a diagnostic solve.
update_damage!(::SaturationFracture, model::AbstractModel; kwargs...) = model
update_strain_history!(::SaturationFracture, model::AbstractModel; kwargs...) = model
