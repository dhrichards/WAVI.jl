# julia --project=driver -t1 saturation_ice0.jl cpu initial/2km.jld2 output/cpu [kPa] [steps] [dt] [newton|picard|direct|pardiso]
using WAVI, JLD2, LinearAlgebra, Logging
using WAVI.Utilities: stencil_scratch!

# Ice0 is symmetric about y = 0. half=true models only y > 0, with the centreline as a free-slip wall like the
# sides, from the mean of the input and its mirror image. Areas and volumes are then half those of the channel.
function ice0_saturation(spec, input; strength_kpa=200., dt=0.1, steps=10, solver=:newton, factor_reuse=0, half=false)
    d = JLD2.load(input)
    nx, ny = size(d["h"])
    dx = 640000. / nx
    @assert dx * ny == 80000 && size(d["eta"]) == (nx, ny, 4)
    if half
        iseven(ny) || error("half=true needs an even number of cells across the channel")
        d = Dict(k => upper_half(d[k], k == "v" ? -1 : 1) for k in ("h", "u", "v", "eta"))
        ny ÷= 2
    end
    zu, zv = falses(nx+1, ny), falses(nx, ny+1)
    zu[1,:] .= true
    zv[:,[1,end]] .= true
    grid = Grid(; nx, ny, nσ=4, x0=0., y0=half ? 0. : -40000., dx, dy=dx, u_iszero=zu, v_iszero=zv)
    ic = InitialConditions(initial_thickness=d["h"], initial_u_veloc=d["u"],
                           initial_v_veloc=d["v"], initial_viscosity=d["eta"])
    params = Params(default_temperature=265.700709, default_damage=0., glen_n=3.,
                    accumulation_rate=0.3, default_thickness=100.)
    fracture = SaturationFracture(; strength=1000 * strength_kpa, beta=1e-6, nu=0.325, anderson_depth=28, solver, factor_reuse)
    m = Model(grid, WAVI.mismip_plus_bed, spec; params, fracture, initial_conditions=ic,
              solver_params=SolverParams(maxiter_picard=2000, tol_picard=1e-7,
                                         nsmooth=2, tol_coarse=1e-4, maxiter_coarse=32),
              shelf_melt_rate=UniformMeltRate(m_floating=0.), sliding_law=WeertmanSlidingLaw())
    WAVI.Wavelets.update_wavelets!(m)
    @assert all(a -> a isa array_type(architecture(m)), m.fracture.state)
    @assert Array(m.fields.gh.h) == d["h"]
    Simulation(m, TimesteppingParams(; dt, n_iter_total=steps))
end

# Part of a field at y > 0 after averaging with its mirror image, and the whole field from that part. sign is -1 for v.
upper_half(a, sign=1) = selectdim((a .+ sign .* reverse(a, dims=2)) ./ 2, 2, size(a, 2)÷2+1:size(a, 2)) |> collect
whole(a) = cat(reverse(a, dims=2), a, dims=2)
whole_v(v) = cat(.-reverse(v[:,2:end], dims=2), v, dims=2)

function save_saturation(sim, folder, io)
    model = sim.model
    st, gh = model.fracture.state, model.fields.gh
    sc = stencil_scratch!(model)
    t, step = sim.clock.time, sim.clock.n_iter
    r = norm(Array(sc.picard_resid))/norm(Array(sc.rhs))
    @assert r < model.solver_params.tol_picard
    h, gf, c, history = map(Array, (gh.h,gh.grounded_fraction,st.cover,st.history))
    rate, branch, stress = map(Array, (st.opening_rate,st.branch,st.driving_stress))
    xx, yy, xy = map(Array, (st.Rxx,st.Ryy,st.Rxy))
    u, v = Array(model.fields.gu.u), Array(model.fields.gv.v)
    @assert all(x -> all(isfinite, x), (h,gf,c,history,rate,stress,xx,yy,xy,u,v))
    @assert minimum(c) > 0 && maximum(c) <= 1 && minimum(rate) >= 0
    flagged = (history .>= 0.5) .& (gf .== 0)
    @assert all(iszero, rate[.!flagged])
    @assert all(x -> x <= model.fracture.strength, stress[(gf .== 0) .& .!flagged])
    volume = sum(c .* h) * model.grid.dx * model.grid.dy / 1e9
    println(io, join((step,t,r,count(flagged),count(>(0),branch),count(==(2),branch),
                      maximum(rate),minimum(c),volume),","))
    flush(io)
    println("year $t    residual $r    fractured $(count(flagged))    min(c) $(minimum(c))")
    flush(stdout)
    JLD2.jldsave(joinpath(folder,"fields$step.jld2"); t, h, u, v, frac=history, c, rate, branch,
                 Rxx=xx, Ryy=yy, Rxy=xy, gf, stress)
end

# Keep the current velocity and flags on the same fixed geometry when
# increasing the iteration budget. No transport or clock update on failure.
function equilibrate_ice0(sim)
    try
        update_state!(sim.model, sim.clock)
    catch e
        if !(e isa WAVI.Processes.SaturationConvergenceError &&
             isfinite(e.residual) && sim.model.fracture.solver === :picard &&
             sim.model.fracture.anderson_depth == 28)
            rethrow()
        end
        log = current_logger()
        if log isa Ice0SolverLog
            log.outer += e.iterations
        end
        @warn "Retrying at the same time with a longer Anderson history" year=sim.clock.time residual=e.residual
        sim = @set sim.model.solver_params.maxiter_picard = 5000
        sim = @set sim.model.fracture.anderson_depth = 56
        update_state!(sim.model, sim.clock)
    end
    return sim
end

# Use existing structured debug records, without GPU counters in the loop.
mutable struct Ice0SolverLog <: AbstractLogger
    parent::AbstractLogger
    passes::Int
    outer::Int
    krylov::Int
    damped::Int
    new_flags::Int
end
Ice0SolverLog() = Ice0SolverLog(current_logger(),0,0,0,0,0)
Logging.min_enabled_level(::Ice0SolverLog) = Logging.Debug
Logging.catch_exceptions(::Ice0SolverLog) = false
function Logging.shouldlog(l::Ice0SolverLog,level,mod,group,id)
    if level == Logging.Debug
        return mod === WAVI.Processes && group in (:saturation,:newton_krylov)
    end
    return level >= Logging.min_enabled_level(l.parent) &&
           Logging.shouldlog(l.parent,level,mod,group,id)
end
function Logging.handle_message(l::Ice0SolverLog,level,msg,mod,group,id,file,line;kwargs...)
    if msg == "Saturation equilibration"
        l.passes += 1
        l.outer += kwargs[:iters]
        l.new_flags += kwargs[:n]
    elseif msg == "Newton end"
        l.krylov += kwargs[:total]
    elseif msg == "Newton iteration"
        l.damped += kwargs[:alpha] < 1
    elseif level >= Logging.min_enabled_level(l.parent)
        Logging.handle_message(l.parent,level,msg,mod,group,id,file,line;kwargs...)
    end
end

function run_saturation(args)
    3 <= length(args) <= 7 || error("Expected cpu|gpu INPUT OUTPUT [strength_kPa] [steps] [dt_years] [newton|picard|direct|pardiso]")
    mode, input, out = args[1:3]
    mode in ("cpu","gpu") || error("Backend must be cpu or gpu")
    ispath(out) && error("Select an unused output directory")
    strength_kpa = length(args) >= 4 ? parse(Float64,args[4]) : 200.
    steps = length(args) >= 5 ? parse(Int,args[5]) : 10
    dt = length(args) >= 6 ? parse(Float64,args[6]) : 0.1
    solver = length(args) >= 7 ? Symbol(args[7]) : :newton
    mode == "gpu" && solver in (:direct, :pardiso) &&
        error("Direct Newton solvers require the CPU backend")
    steps >= 1 || error("Need at least one step")
    isfinite(dt) && dt > 0 || error("Need a finite positive time step")
    BLAS.set_num_threads(1)
    spec = mode == "gpu" ? GPUSpec() : BasicSpec()
    sim = ice0_saturation(spec, input; strength_kpa, dt, steps, solver)
    println("Ice0 solver ",solver,", backend ",mode,", strength ",strength_kpa," kPa")
    mkpath(out)
    open(joinpath(out,"summary.csv"),"w") do io
        println(io,"step,year,relative_residual,fractured_cells,opening_cells,two_axes,max_opening_per_year,min_cover,volume_km3")
        open(joinpath(out,"timing.csv"),"w") do timer
            println(timer,"step,year,solve_seconds,transport_seconds,solver,anderson_depth,accepted_passes,outer_iterations,krylov_iterations,damped_steps,new_flags")
            arch = architecture(sim.model)
            # Exclude output. Report the cold start separately as state zero.
            for step in 0:steps
                counts = Ice0SolverLog()
                synchronise(arch)
                start = time_ns()
                sim = with_logger(counts) do
                    equilibrate_ice0(sim)
                end
                synchronise(arch)
                solve = (time_ns() - start) * 1e-9
                year = sim.clock.time
                save_saturation(sim, out, io)
                transport = 0.0
                if step < steps
                    synchronise(arch)
                    start = time_ns()
                    update_thickness!(sim.model, sim.timestepping_params)
                    update_clock!(sim)
                    synchronise(arch)
                    transport = (time_ns() - start) * 1e-9
                end
                depth = solver === :picard ? sim.model.fracture.anderson_depth : 0
                println(timer, join((step,year,solve,transport,solver,depth,counts.passes,
                        counts.outer,counts.krylov,counts.damped,counts.new_flags),","))
                flush(timer)
            end
        end
    end
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && ARGS[1] == "gpu"
        import CUDA
        CUDA.functional() || error("CUDA device unavailable")
        CUDA.allowscalar(false)
        println("CUDA ", Base.pkgversion(CUDA), " on ", CUDA.name(CUDA.device()))
    elseif length(ARGS) == 7 && ARGS[7] == "pardiso"
        import MKL_jll
    end
    run_saturation(ARGS)
end
