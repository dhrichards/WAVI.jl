# Floating-ice saturation and opening

Select the law through the fracture keyword. The implementation targets a single CPU domain or one CUDA device. For CUDA, load CUDA.jl and pass GPUSpec() to Model. The default ConstantDamage() path is unchanged.

```julia
using WAVI
law = SaturationFracture(strength=200e3, beta=1e-6, nu=0.325, solver=:newton)
m = Model(grid, bed, BasicSpec(); fracture=law,
          params=Params(glen_n=3.0, default_damage=0.0),
          solver_params=SolverParams(tol_picard=1e-7, maxiter_picard=2000))
```

The executable example in `example_drivers/MISMIP_PLUS/saturation_ice0.jl` reads a staggered Ice0 checkpoint. Inputs use metres, years and pascals. Use an initially intact Glen state with no pre-existing scalar damage. Use one velocity solve per thickness step and enable shelf evolution.

The Ice0 driver selects `newton` by default. To reproduce the original accelerated iteration, pass `picard` as the last argument. The library constructor still defaults to `solver=:picard`. Set the target relative momentum residual through `tol_picard` for all solvers. The driver uses `1e-7`, two smoother sweeps and up to 32 coarse iterations per wavelet cycle where applicable.

## Newton–Krylov

The Newton path supports the Ice0 configuration with Glen exponent 3, Weertman sliding, fixed temperature and no evolving hydrology. At fixed geometry and fracture history it solves the velocity equation with a matrix-free Jacobian. Each accepted step decreases the norm of the full residual. Failed solves stop before cover and thickness advance.

The tangent differentiates the local opening equation implicitly. It includes changes in principal values and in the orientation of the principal directions. At repeated eigenvalues it uses the isotropic limit. The staggered shear derivative includes both the original corner viscosity and the transpose-interpolated correction. The frozen WAVI operator supplies the remaining terms, including the implicit surface contribution.

To make the residual independent of the order of trial velocities, the solver eliminates the local viscosity and basal speed at each evaluation. With `Q` the squared regularised shelf strain rate, `b` basal speed, `U` depth-averaged speed and `τ = βbed(b)b`, the local equations are

```math
Q\eta_k^3 + (\zeta_k\tau/2)^2\eta_k=(B_k/2)^3,
\qquad b + F_2\tau = U,
\qquad F_2 = H\sum_k w_k\zeta_k^2/\eta_k.
```

Differentiating these equations gives the drag and viscosity contributions to the Jacobian action. Fracture initiation is an outer check after momentum convergence. The derivative thus holds the current flag fixed during every line search, and opening is transported once per time step.

Flexible GMRES uses WAVI's wavelet cycle as a right preconditioner. Its coarse CG solve can vary with the vector, so the algorithm stores the preconditioned directions. Set `krylov_dim` for the restart length (64 by default) and `max_newton` for the per-pass limit (50). Each update permits up to four Krylov cycles and 13 halvings. The basis is on the model backend. The small Hessenberg problem and Givens rotations run on the host. Memory for the two large bases scales as `(2*krylov_dim+1) * n_velocity` floating-point numbers.

## Direct Newton on the CPU

For the same Ice0 physics, pass `direct` or `pardiso` as the last driver argument. Both use double precision and a single CPU domain. The `direct` solver uses Julia's sparse LU (UMFPACK). The `pardiso` solver requires `MKL_jll` in the active project. The command-line driver loads it automatically. For programmatic use on a supported processor, load the extension explicitly.

```julia
using WAVI, MKL_jll
law = SaturationFracture(strength=200e3, beta=1e-6, nu=0.325, solver=:pardiso)
```

The direct methods assemble the full nonsymmetric velocity Jacobian from the local derivatives used by Newton–Krylov. They bypass the wavelet cycle. The sparse pattern, symbolic analysis and last factors stay with the model from one momentum solve to the next. Checkpoints and copies of the model leave them out. `WAVI.Processes.release_direct_workspace!(model)` frees them. Memory use depends on fill during factorisation.

By default each correction gets a new numerical factorisation. With `factor_reuse=20` the last factors precondition GMRES on the current Jacobian action instead, for at most 20 iterations per correction. The matrix is factorised again after a correction that took more than half of these, or at once if GMRES fails. The momentum tolerance is unchanged, so results differ from fresh factorisation only within it. Reuse helps most where the velocity changes slowly.

```julia
law = SaturationFracture(strength=200e3, beta=1e-6, nu=0.325, solver=:pardiso, factor_reuse=20)
```

Ice0 is symmetric about its centreline. `ice0_saturation(...; half=true)` in the driver models one half with a free-slip wall along the centreline, which gives the solution of the full channel from symmetric fields.

The matrix uses the sign convention of `newton_jvp!`. Each correction from fresh factors is checked against that independent matrix-free action with a relative linear residual limit of `1e-6`. If the check fails the symbolic analysis is repeated once. The outer tolerance, line search, activation checks and transport are unchanged. The Krylov count is zero unless factors are reused. Enable debug logging for `newton_direct` to see assembly time, factorisation and solution time, and the linear residual for each update.

## Picard comparison

With `picard` the Ice0 driver starts with an Anderson history of 28 and allows 2,000 Picard iterations per fracture check. If a finite residual exceeds tolerance at the limit, the driver retries once with a history of 56 and a limit of 5,000. This retry retains velocities and converged fracture flags at the same time and thickness. Those settings persist on later steps. No automatic solver switch takes place.

The driver writes synchronised solve and transport times in `timing.csv` and excludes output. The first state includes compilation. The outer count is the number of Newton updates or Picard iterations, summed over passes. The Krylov count is the number of flexible GMRES iterations and excludes coarse CG work.

## Constitutive update

For a converged intact floating cell, let `R₁ ≥ R₂` be the principal values of the resistive membrane stress per unit ice thickness. The driving stress is

```math
S^2 = \langle R_1 \rangle_+^2 +
 \frac{\langle (1-\nu)R_2-\nu R_1 \rangle_+^2}{1-2\nu}.
```

Every intact cell with `S > strength` is flagged, grounded or floating. Repeat the velocity solve and the test until the set no longer grows. The threshold only controls initiation. Grounded and partly grounded cells retain the usual WAVI law without opening, whether flagged or not. The flag moves with the ice, so the saturation law applies once it floats. Material history persists through unloading.

With `Tf = ρᵢ g H (1 − ρᵢ/ρw)/4`, the reference rate is `A Tf³`. The rate factor is the inverse cube of the depth-weighted Glen stiffness. On the rounded branch the dimensionless uniaxial response is

```math
f_0(x) =
\begin{cases}
x & x \le 1-w,\\
1-(1+w-x)^2/(4w) & 1-w < x < 1+w,\\
1 & x \ge 1+w,
\end{cases}
\quad w=0.8131 .
```

The shared opening parameter is `o = x³ − f₀³`. Add `β max(0, o − ((1+w)³ − 1))` to `f₀`. The regularisation leaves the trace of opening equal to `o A Tf³`. For total principal strain rates `a ≥ b` in units of the reference rate, solve for `x` with safeguarded Newton iteration. In the single-opening case set `X = a + b/2 − o` and solve `f³ = X³/(X² + 3b²/4)`. When `o > a − b`, both axes open and `f³ = 9(a+b−o)/16`. Rotation back to the grid retains all three stress components, including shear.

## Coupling and transport

The ordinary WAVI operator with thickness weighted by cover supplies the preconditioner. Each iteration adds the divergence correction for the full tensor and the change in shelf pressure to the right-hand side. The target floating membrane resultant is `c H (R − 2 Tf I)`. The shear correction uses the transpose of the corner-to-cell strain interpolation. The native corner shear discretisation and the existing semi-implicit surface term remain in the operator. Convergence is tested on the corrected momentum residual. In Picard mode Anderson acceleration starts only once ice has fractured. Set `anderson_depth=0` for plain Picard iteration. A failed solve raises an error before transport.

The thickness field stores the local ice thickness `H`. Volume per unit horizontal area is `c H`. The cover equation is `D c/Dt = −c Ω` with `Ω` from the same local stress solve. The face volume flux is WAVI's face thickness times normal velocity times upwind cover. Accumulation and melt act on the covered fraction. Cover is bounded above by one and below by the fraction needed for flotation at fixed volume. Full ice cover can reground. WAVI's minimum-thickness limiter still applies after the volume update and can add mass.

The history field is a first-order upwind material tracer. A value of at least 0.5 selects fractured material. This approximation can smear a moving fracture boundary compared with tracing binary flags along characteristics on the earlier triangular mesh. The transport step rejects nonpositive volume or cover, an incoming Courant number above one or `dt Ω > 0.45`. Reduce the time step on rejection. This implementation transports cover on the fixed grid and does not remove ice at a calving threshold.

## Diagnostics

Read `model.fracture.state` or request the nested fields by name in WAVI output. Evaluate diagnostics after `update_state!` for velocities, stress and cover at the same time. Calling it twice does not advance cover. The driver saves the fields before each transport update and at the final time.

| Field | Interpretation |
|---|---|
| `cover`, `history` | Ice area fraction and transported fracture tracer |
| `driving_stress` | Biaxial stress in Pa computed from the current stress |
| `Rxx`, `Ryy`, `Rxy` | Cell-centred resistive stresses in Pa |
| `opening_rate` | Trace of opening in yr⁻¹ |
| `branch` | Number of opening directions, zero, one or two |

```@docs
WAVI.SaturationFracture
WAVI.saturation_response
WAVI.saturation_tangent
```
