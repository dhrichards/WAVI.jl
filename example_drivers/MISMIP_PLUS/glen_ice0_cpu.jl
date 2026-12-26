# Run from the repository root with julia --project=. -t1 example_drivers/MISMIP_PLUS/glen_ice0_cpu.jl
module GlenIce0CPU

using LinearAlgebra: norm, dot
using NCDatasets
using Printf
using WAVI

"""Use the Ice0 verification geometry and parameters on a uniform CPU grid."""
function make_model(dx_km)
    dx_km in (4, 8) || error("Choose the 4 or 8 km Ice0 grid")
    nx, ny = 640 ÷ dx_km, 80 ÷ dx_km
    u0, v0 = falses(nx + 1, ny), falses(nx, ny + 1)
    u0[1, :] .= true
    v0[:, [1, end]] .= true
    grid = Grid(; nx, ny, nσ=4, x0=0.0, y0=-40000.0, dx=1e3*dx_km, dy=1e3*dx_km,
                u_iszero=u0, v_iszero=v0)
    params = Params(default_thickness=100.0, accumulation_rate=0.3,
                    default_temperature=265.700709, glen_n=3.0, default_damage=0.0)
    Model(grid, WAVI.mismip_plus_bed, BasicSpec(); params,
          shelf_melt_rate=UniformMeltRate(m_floating=0.0),
          sliding_law=WeertmanSlidingLaw(), fracture=ConstantDamage(),
          solver_params=SolverParams(maxiter_picard=1))
end

function geometry(m)
    # timestep! advances h after the velocity solve. Refresh HAF at the new time.
    WAVI.Processes.update_height_above_floatation!(m)
    g, f = m.grid, m.fields.gh
    # A row with several crossings must not silently replace a missing row.
    all(==(1), sum(diff(sign.(f.haf); dims=1) .== -2; dims=1)) ||
        error("Expected one grounding line per row. Check shelf thickness and spin-up stability.")
    gl = WAVI.get_glx(m) ./ 1000
    mid = g.ny ÷ 2
    return (; xgl_km=(gl[mid] + gl[mid+1])/2,
             vaf_km3=sum(x -> max(x, 0.0), f.haf)*g.dx*g.dy / 1e9,
             volume_km3=sum(f.h)*g.dx*g.dy / 1e9,
             symmetry_error_m=1e3*maximum(abs, gl .- reverse(gl)))
end

function check_solve(m)
    # WAVI returns the last iterate even when it reaches its iteration limit.
    s = WAVI.Utilities.stencil_scratch!(m)
    rel = norm(s.picard_resid) / norm(s.rhs)
    rel < m.solver_params.tol_picard || error("Picard residual $(rel) exceeds tolerance")
    all(iszero, m.fields.g3d.Φ) || error("Unexpected damage")
    all(iszero, m.fields.gh.basal_melt) || error("Unexpected basal melt")
    all(isfinite, m.fields.gh.h) && minimum(m.fields.gh.h) > 0 || error("Invalid thickness")
    return rel
end

function snapshot(m)
    f = m.fields.gh
    (; h=copy(f.h), u=copy(f.u), v=copy(f.v), grounded_fraction=copy(f.grounded_fraction),
       dhdt=copy(f.dhdt), xgl=WAVI.get_glx(m))
end

function write_fields(path, m, initial, final, spinup_years)
    g = m.grid
    NCDataset(path, "c") do ds
        ds.attrib["title"] = "WAVI MISMIP+ Ice0, Glen n=3, BasicSpec CPU"
        ds.attrib["spinup_years"] = spinup_years
        ds.attrib["dt_years"] = m.params.dt
        ds.attrib["A_Pa-3_yr-1"] = m.fields.g3d.glen_b[1,1,1]^(-3)
        for (key, vals, unit) in (("x",g.xxh[:,1],"m"), ("y",g.yyh[1,:],"m"),
                                  ("year",[0,100],"yr"))
            defDim(ds, key, length(vals))
            defVar(ds, key, vals, (key,), attrib=Dict("units"=>unit))
        end
        defVar(ds, "bed", m.fields.gh.b, ("x","y"), attrib=Dict("units"=>"m"))
        for (name, unit) in ((:h,"m"), (:u,"m yr-1"), (:v,"m yr-1"),
                             (:grounded_fraction,"1"), (:dhdt,"m yr-1"), (:xgl,"m"))
            dims = name == :xgl ? ("y","year") : ("x","y","year")
            data = cat(initial[name], final[name]; dims=length(dims))
            defVar(ds, string(name), data, dims, attrib=Dict("units"=>unit))
        end
    end
end

"""Advance a spin-up stage with one Picard update per velocity solve."""
function spin_stage(model, years, dt, velocity_every)
    # Keep the semi-implicit correction on the momentum time step while
    # subcycling the centred thickness flux on the shelf.
    solver = SolverParams(maxiter_picard=1, super_implicitness=Float64(velocity_every))
    m = @set model.solver_params = solver
    timing = TimesteppingParams(; dt, end_time=Float64(years), ntimesteps_velocity_update=velocity_every)
    spin = Simulation(m, timing)
    @assert architecture(spin.model) isa CPU && spin.model.spec isa BasicSpec
    @info "Glen spin-up" dx_km=m.grid.dx/1000 years dt velocity_every threads=Threads.nthreads()
    for i in 1:timing.n_iter_total
        timestep!(spin)
        if i % round(Int, 1000/dt) == 0 || i == timing.n_iter_total
            f = spin.model.fields.gh
            # The thickness field already includes the last step.
            tendency = ifelse.(f.h .<= m.params.minimum_thickness, max.(0.0, f.dhdt), f.dhdt)
            @info "Spin-up" year=spin.clock.time max_abs_dhdt=maximum(abs, tendency) max_asymmetry_m=maximum(abs, f.h .- reverse(f.h; dims=2))
            flush(stderr)
        end
    end
    return spin
end

function spinup(; dx_km=8, spinup_years=10000)
    # The 8 km verification step produces oscillations on the 4 km shelf.
    dt, velocity_every = dx_km == 8 ? (0.5, 1) : (0.01, 50)
    return spin_stage(make_model(dx_km), spinup_years, dt, velocity_every)
end

function run_control(spin, outdir; spinup_years=spin.clock.time)
    mkpath(outdir)
    # Keep the spun-up fields. Reset time and solve the momentum equation to tolerance.
    spun = spin.model
    strict = @set spun.solver_params = SolverParams(maxiter_picard=300, tol_picard=1e-7)
    control = Simulation(strict, TimesteppingParams(dt=0.1, end_time=100.0))
    m = control.model
    WAVI.Processes.update_state!(m, control.clock)
    max_resid = check_solve(m)
    start = geometry(m)
    initial = snapshot(m)
    @info "Ice0 start" start
    if abs(start.xgl_km - 450.0) > 10
        @warn "Initial grounding line outside the 450 ± 10 km MISMIP+ target" xgl_km=start.xgl_km
    end
    net_input = 0.0
    open(joinpath(outdir, "ice0.csv"), "w") do io
        println(io, "year,", join(keys(start), ","), ",mass_error_km3")
        println(io, "0,", join(values(start), ","), ",0")
        for i in 1:control.timestepping_params.n_iter_total
            timestep!(control)
            max_resid = max(max_resid, check_solve(m))
            # Fluxes used in this thickness step. Only the seaward face is open.
            gu = m.fields.gu
            export_rate = @views dot(gu.u[end, :], gu.h[end, :]) * m.grid.dy
            input_rate = sum(m.fields.gh.accumulation) * m.grid.dx * m.grid.dy
            net_input += (input_rate - export_rate) * control.timestepping_params.dt / 1e9
            if i % 10 == 0
                state = geometry(m)
                budget_error = state.volume_km3 - start.volume_km3 - net_input
                println(io, i ÷ 10, ",", join(values(state), ","), ",", budget_error)
                flush(io)
            end
        end
    end
    WAVI.Processes.update_state!(m, control.clock)
    max_resid = max(max_resid, check_solve(m))
    finish = geometry(m)
    final = snapshot(m)
    @assert control.clock.time ≈ 100.0
    @info "Ice0 end" finish max_resid
    @printf("Centreline drift %.3f m, VAF change %.6f km^3\n",
            1000*(finish.xgl_km-start.xgl_km), finish.vaf_km3-start.vaf_km3)
    write_fields(joinpath(outdir, "ice0.nc"), m, initial, final, spinup_years)
    return (; start, finish, max_resid)
end

function ice0(; dx_km=8, spinup_years=10000, outdir="outputs/ice0_glen_$(dx_km)km")
    spin = spinup(; dx_km, spinup_years)
    return run_control(spin, outdir; spinup_years)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dx = isempty(ARGS) ? 8 : parse(Int, ARGS[1])
    folder = length(ARGS) >= 2 ? ARGS[2] : "outputs/ice0_glen_$(dx)km"
    @time ice0(; dx_km=dx, outdir=folder)
end

end
