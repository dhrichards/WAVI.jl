# MISMIP+ Ice0 with Glen's law on the CPU

The driver uses the CUDA development branch's CPU stencil kernels through
`BasicSpec()`. It never loads the CUDA extension or starts MPI ranks. The
forward solver, sliding law and fracture modules are unchanged.

## Run

Use a fresh checkout of this branch and Julia 1.11.9. Start in the repository
root. The first load compiles WAVI and its dependencies. The commands below
pin Enzyme in the local manifest because DiffEqBase 6.218.0's optional
differentiation extension calls a function removed in EnzymeCore 0.8.27.
The forward solve does not use automatic differentiation.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false); Pkg.pin(Pkg.PackageSpec(name="Enzyme", version=v"0.13.216"))'
julia --project=. -t1 example_drivers/MISMIP_PLUS/glen_ice0_cpu.jl 8
```

For subsequent runs on the same checkout, only the second command is needed.

The first argument gives the horizontal spacing in kilometres. The default
is WAVI's 8 km verification grid. Pass `4` for the finer grid. The optional
second argument sets the output directory, which defaults to
`outputs/ice0_glen_8km` at 8 km. Repeating a run replaces the two output files.

## Configuration

The initial state follows `test/verification_tests/MISMIP_PLUS_Ice0.jl`.
The domain spans 640 by 80 km, with four vertical levels and the analytic
MISMIP+ bed. The ice starts at 100 m thickness. The divide and channel walls
have zero normal velocity. The front stays at 640 km. WAVI uses Weertman
sliding, Glen exponent 3, temperature 265.700709 K, uniform accumulation
of 0.3 m of ice per year, zero basal melt and constant zero damage.

Spin-up runs for 10,000 years by default with one Picard update every
0.5 years. At 8 km, each velocity solve is followed by a single thickness
step as in WAVI's verification example. At 4 km this produced oscillations
near the front and extra grounding-line crossings. The finer grid therefore
uses WAVI's thickness substeps of 0.01 years, holding velocity for 50 steps.
Setting `super_implicitness` to 50 keeps the implicit correction on the
0.5-year velocity interval. Check the reported thickness tendency and
cross-channel symmetry before treating any spin-up as steady.

The 100-year control resets the clock, carries over the fields and solves
momentum at every 0.1-year step with the usual implicitness of 1. The driver
requires the relative momentum residual to fall below 1e-7 in each control
solve, with at most 300 Picard iterations. This check applies to the control
only. For a separate continuation, `spin_stage(model, years, dt, velocity_every)`
returns a simulation that `run_control(spin, outdir; spinup_years=...)`
can use. Both functions advance the supplied model fields in place.

## Interpretation

- `ice0.csv` records annual geometry. The centreline position averages the two
  rows straddling y = 0, interpolating the flotation crossing along each row.
  VAF uses WAVI's own height-above-flotation convention. The mass error is
  the change in total volume minus accumulated snowfall plus front export,
  integrated over the control. The 50 m minimum thickness in WAVI can add
  ice near the walls. This volume remains visible in `mass_error_km3`.
- `ice0.nc` stores the bed and the start and end states. The depth-averaged
  velocities are on cell centres. Each snapshot includes thickness, the
  thickness tendency, grounded fraction and the grounding line in every row.

The [MISMIP+ design and results](https://doi.org/10.5194/tc-14-2283-2020)
give a centreline target of 450 ± 10 km. Compare that position separately
from the drift over the control. A coarse grid can be steady outside the
target interval. No rate-factor tuning is applied here.
