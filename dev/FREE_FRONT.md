# Velocity selection at a free ice front

Both PatchNewton solvers use these rules for CPU, MPI and hybrid CUDA runs. The rules apply to the fixed-mask, diagnostic n = 3 problem supported by `PatchNewton.Workspace`. The same tests for convergence still use every component of the original WAVI momentum residual.

## Zero-strain motion

A zero-strain velocity increment has constant u on each continuous row of ice and constant v on each continuous column. Drop any row or column containing a prescribed face or positive basal resistance. At each active staggered shear point impose

$$
\Delta x\,(\delta u_N-\delta u_S)+\Delta y\,(\delta v_E-\delta v_W)=0.
$$

Weight the run amplitudes by the square root of their number of free faces. In these coordinates orthogonal projection minimises the sum of squared changes in physical velocity. A sparse QR of the transposed shear constraints removes the projection of the velocity change onto the nullspace. The projection runs on the basin after convergence, followed by another check of the original forces. The solver recomputes the constraints when the geometry changes. Rebuild the workspace if the grid or free-face numbering changes.

By default the incoming velocity supplies the reference. When restarting a solve from a predictor or comparing two converged fields, pass the **same previous equilibrium** in free-face order.

```julia
ref = copy(WAVI.Processes.get_start_guess(model))
# Set a predictor here if needed.
stats = ParallelPatchNewton.velocity!(cache; device, comm, reference=ref)
# Or use PatchNewton.velocity!(cache; reference=ref) on a single CPU process.
```

This selects only motion with zero strain and zero drag. A disconnected or poorly supported shelf still needs a scientifically justified geometry and history. The projection cannot supply a missing physical boundary condition.

## Two exposed normal faces

The corner treatment requires one outward u and one outward v, a floating activated cell, zero outward drag, two free ocean faces and the expected hydrostatic load on both. Other boundary conditions retain their original rows. In this stencil neither outward component participates in a staggered shear sample.

Let $T_f=\rho_i gH(1-\rho_i/\rho_w)/4$, $E=A T_f^3$, $z=|\partial_y u+\partial_x v|/E$ and $L$ be `PLATEAU_OPENING`. The two normal tractions require $R_{xx}=R_{yy}=2T_f$. Write $e$ for each of the two normal strain rates.

* For $z\le L$, choose $e=E(L+16/9)/2$. When both principal directions open, equal normal rates select the smallest normal-rate difference at the required trace. This symmetric split is a numerical convention. The isotropic stress does not identify the split.
* For $z>L$, one principal direction opens. Equal normal stresses then require equal normal rates for this rheology. Solve the monotone equation $q(1+16\beta/3+16\beta^3q^2)=z-L$ for the excess opening. The residual creep trace in units of $E$ is $Y=16/9+(16/3)(\beta q)^2$. Set $e=E(L+q+Y)/2$.

The outward velocity equals the inner velocity plus the signed face spacing times $e$. Apply this relation to each trial and differentiate it in the assembled direction matrix, local preconditioners and matrix-free products. The unmodified constitutive function provides the stress in every force check. No extra viscosity, friction, stress cap or velocity penalty enters that function.

## Flotation

WAVI's shared geometry code also handles cells exactly at flotation. The signed slope of the interpolating plane determines the grounded side of a cut through the centre. A level patch at zero has no positive area. Heights above flotation indistinguishable from zero within eight machine epsilons times the larger of thickness and one metre are set to zero in that diagnostic only. This prevents one rounding bit in thickness transport from producing a finite area jump across a level patch. Thickness, cover and transported volume are unchanged by this diagnostic.

## Tests

With WAVI and MKL_jll in the active environment, run `dev/test_free_front.jl`. The existing `dev/test_parallel_patch_newton.jl` also exercises CPU fallback, history activation and rejection of failed solves. `test/test_utils.jl` covers exact flotation and neighbouring slopes. Running the default Picard solver does not enable the two PatchNewton rules.
