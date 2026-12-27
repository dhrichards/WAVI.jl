# Optional GPU preconditioner for ParallelPatchNewton

This experimental backend retains the diagnostic, fixed-mask assumptions in [FREE_FRONT.md](FREE_FRONT.md). It requires CUDA.jl, a CUDA 13 installation, cuDSS 1.x and the usual MKL and MPI dependencies. The implementation was tested on an NVIDIA A2 with Julia 1.11.9, CUDA.jl 6.4.1 and cuDSS 1.0.0.35. Set the environment variable WAVI_CUDSS to the absolute path to libcudss.so.1 before including DeviceLU.jl if it is outside the library search path. The CPU and hybrid modes never load cuDSS.

## Repeated solves

Run the following on the main MPI rank or in a single process. As in the CPU solver, refresh geometry and boundary data before each solve. The GPU mirror retains the grid, bed and parameters from construction. Use the same task and device for the lifetime of the GPU objects.

```julia
using WAVI, MKL_jll, MPI, CUDA
include("dev/PatchNewton.jl")
include("dev/ParallelPatchNewton.jl")
include("dev/DeviceLU.jl")

function solve_sequence!(model, geometries, update_geometry!)
    cache = PatchNewton.Workspace(model)
    lu = nothing
    try
        mirror = ParallelPatchNewton.device_cache(model)
        lu = DeviceLU.workspace(cache)
        reuse = false
        for geometry in geometries
            update_geometry!(model, geometry)
            q = ParallelPatchNewton.velocity!(cache; device=mirror, lu, reuse)
            reuse = lu.ready[] && q.krylov < 25
        end
    finally
        isnothing(lu) || DeviceLU.close!(lu)
        PatchNewton.close!(cache)
    end
end
```

Each call solves momentum at fixed history and cover. The caller controls activation and transport. Pass the previous equilibrium as the reference when using a predictor. MPI workers need the current geometry, cover and activation flags for every pass. They serve patch corrections as usual. Omitting the lu keyword selects CPU PARDISO factors with the CUDA mirror, and omitting both selects CPU execution.

The example rebuilds numerical factors after a pass requiring 25 or more Krylov iterations. This heuristic was tested on one Pine Island benchmark. The solver may also refresh a stale factor within a solve. Use reuse=false for the first solve and any large jump in geometry or boundary conditions. Discard the workspace after free-face numbering or mask changes. A failed solve restores the input velocity. Retry from a fresh factor or with the CPU solver if needed. Time spent in the first symbolic analysis can dominate small jobs.

## Numerical checks

The CPU assembles the full nonsymmetric Jacobian. The optional GPU backend permutes its fixed CSC pattern into CSR once, scales each row by the reciprocal maximum absolute entry and factors the scaled matrix. Only the GPU preconditioner uses Float32 by default. The nonlinear problem, Krylov basis, operator products, direction checks and final force test use Float64. The first direction is corrected using flexible GMRES and checked against the existing linear defect threshold. Later iterations use factors as a preconditioner for the current operator. The final unshifted CPU residual must meet the model's original tolerance. Patches remain on the CPU. The GPU applies the factors to a vector at a time, so transfers are included.

The updated solver also treats a straight, activated, floating face when both principal directions can open. The other normal rate is set by the two tangential velocities. If the trial rate satisfying the hydrostatic trace gives a principal-rate gap at most L times E, the outward velocity follows exactly from the trace in FREE_FRONT.md. Otherwise the original momentum row applies. This calculation requires positive plateau slope and prescribes no new split. Both backends use the same condition. The CPU force test checks every row, including these faces.
