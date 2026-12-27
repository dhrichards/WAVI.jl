# Explicit wavelet preconditioning on CUDA

This opt-in solver targets diagnostic velocities for the PIG configuration with regularised Glen flow, Weertman sliding, and optional saturation opening. It leaves the default WAVI solver unchanged. A model with zero fracture history uses Glen flow. The caller owns activation, transport, geometry and the ice mask.

Load the modules in this order, with WAVI_CUDSS pointing to cuDSS 1.x before starting Julia. Use a CPU BasicSpec model with SaturationFracture and solver=:pardiso. See GPU_FACTORS.md for the cuDSS requirements. The same CUDA device and Julia task must own the workspace for its lifetime.

```julia
using WAVI, MKL_jll, CUDA, MPI
include("dev/PatchNewton.jl")
include("dev/ParallelPatchNewton.jl")
include("dev/DeviceLU.jl")
include("dev/ExplicitWavelet.jl")

function diagnostic(m)
    ws = ExplicitWavelet.workspace(m)
    try
        return ExplicitWavelet.velocity!(ws)
    finally
        ExplicitWavelet.close!(ws)
    end
end
```

For repeated calls, keep the workspace alive. After updating thickness, grounding, cover or history with WAVI, call `ExplicitWavelet.refresh!(ws)` before the next solve. This updates the local shelf model and selects correction boxes again. The wavelet space, shelf footprint, sparsity and symbolic analysis are retained. Each solve performs fresh numerical factorisation. Rebuild after changes to the grid, masks, material parameters, bed or solver settings, when switching between Glen and opening, or if convergence deteriorates. This refresh has been tested over one PIG geometry change.

Optional MPI workers use `ParallelPatchNewton.serve_patches!(m,comm)` with the same geometry, cover and history. Pass `comm` to the rank-zero solve, and call `ParallelPatchNewton.stop_workers!(comm)` on rank zero in a finally block. Synchronise workers before changing state. If the incoming velocity is a predictor, pass the previous equilibrium as the keyword `reference` for rigid motion selection.

## Discretisation and checks

The initial velocity selects masked Haar functions using WAVI's transform. A sparse QR of their Gram matrix removes linear dependencies. A fixed sparse map takes drag and viscosity weights to the entries of the projected frozen-viscosity operator. Assembly, nonsymmetric Float64 cuDSS factors, four-colour smoothing, the packed analytic fine-grid tangent and the large flexible GMRES vectors run on CUDA. The coarse matrix includes the shift used in the Newton direction. The line search and final unshifted force test retain the full velocity space.

The opening default adds identity columns for all free velocities in the interior of a rectangle enclosing the shelf. A four-cell halo supplies prescribed neighbouring values. The corresponding diagonal block uses the local constrained Newton matrix assembled on CPU. Cross-region entries use the projected frozen operator. Pass `enrich=false` to disable this change. Small nonlinear corrections, front conditions, Krylov scalar work and the final force verification still use the host. The thin-margin correction selector for Glen uses floating cells thinner than 40 m. These choices are tuned to PIG at 1 km.

The diagnostic path checks the original CPU residual at the requested tolerance and restores the incoming velocity on failure. The model must have active interior shear corners, positive regularisation, n=3, no thermodynamics or basal hydrology and zero super-implicitness. A large shelf rectangle can make the coarse problem expensive. No long transient or other basin has been validated here.

Run `julia --startup-file=no dev/test_wavelet_assembly.jl` for the standalone sparse assembly test. The accompanying PIG benchmark includes device checks for restriction, prolongation, projected action, smoothing, the analytic Jacobian product, the shelf block and rollback.
