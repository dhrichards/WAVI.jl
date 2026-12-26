# Floating-ice saturation and opening

Select the law through the fracture keyword. The same code runs on a single CPU domain or a single CUDA device. For CUDA, load CUDA.jl and pass GPUSpec() to Model. The default ConstantDamage() path is unchanged.

```julia
using WAVI
law = SaturationFracture(strength=200e3, beta=1e-6, nu=0.325)
m = Model(grid, bed, BasicSpec(); fracture=law,
          params=Params(glen_n=3.0, default_damage=0.0),
          solver_params=SolverParams(tol_picard=1e-7, maxiter_picard=2000))
```

The executable example in `example_drivers/MISMIP_PLUS/saturation_ice0.jl` reads a staggered Ice0 checkpoint. Inputs use metres, years and pascals. Use an initially intact Glen state with no pre-existing scalar damage. Use one velocity solve per thickness step and enable shelf evolution.

The Ice0 driver starts with an Anderson history of 28 and allows 2,000 Picard iterations per fracture check. If a finite residual exceeds tolerance at the limit, the driver retries once with a history of 56 and a limit of 5,000. The retry retains velocities and any converged fracture flags at the same time and thickness. Those settings persist on later steps. The tolerance stays at `1e-7`. The driver writes synchronised solve and transport times in `timing.csv` and excludes output. The first state includes compilation.

## Constitutive update

For a converged intact floating cell, let `R₁ ≥ R₂` be the principal values of the resistive membrane stress per unit ice thickness. The driving stress is

```math
S^2 = \langle R_1 \rangle_+^2 +
 \frac{\langle (1-\nu)R_2-\nu R_1 \rangle_+^2}{1-2\nu}.
```

Every intact cell with zero grounded fraction and `S > strength` is flagged. Repeat the velocity solve and the test until the set no longer grows. The threshold only controls initiation. Grounded and partly grounded cells retain the usual WAVI law. Material history persists through unloading.

With `Tf = ρᵢ g H (1 − ρᵢ/ρw)/4`, the reference rate is `A Tf³`. The rate factor is the inverse cube of the depth-weighted Glen stiffness. On the rounded branch the dimensionless uniaxial response is

```math
f_0(x) =
\begin{cases}
x & x \le 1-w,\\
1-(1+w-x)^2/(4w) & 1-w < x < 1+w,\\
1 & x \ge 1+w,
\end{cases}
\quad w=0.8251978960636008 .
```

The shared opening parameter is `o = x³ − f₀³`. Add `β max(0, o − ((1+w)³ − 1))` to `f₀`. The regularisation leaves the trace of opening equal to `o A Tf³`. For total principal strain rates `a ≥ b` in units of the reference rate, solve for `x` with safeguarded Newton iteration. In the single-opening case set `X = a + b/2 − o` and solve `f³ = X³/(X² + 3b²/4)`. When `o > a − b`, both axes open and `f³ = 9(a+b−o)/16`. Rotation back to the grid retains all three stress components, including shear.

## Coupling and transport

The ordinary WAVI operator with thickness weighted by cover supplies a Picard preconditioner. Each iteration adds the divergence correction for the full tensor and the change in shelf pressure to the right-hand side. The target floating membrane resultant is `c H (R − 2 Tf I)`. The shear correction uses the transpose of the corner-to-cell strain interpolation. The native corner shear discretisation and the existing semi-implicit surface term remain in the operator. Convergence is tested on the corrected momentum residual. Anderson acceleration starts only once ice has fractured. Set `anderson_depth=0` for plain Picard iteration. A failed solve raises an error before transport.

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
```
