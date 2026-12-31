using Test, LinearAlgebra, WAVI
using WAVI.Utilities: stencil_scratch!

@testset "Saturation tangent" begin
    @test_throws ArgumentError SaturationFracture(solver=:unknown)
    @test_throws ArgumentError SaturationFracture(krylov_dim=0)
    @test_throws ArgumentError SaturationFracture(max_newton=-1)
    @test_throws ArgumentError SaturationFracture(factor_reuse=-1)
    tf,A = 1.e5,2.e-17
    stress(x) = collect(saturation_response(x...,tf,A)[1:3])
    for e in ([-.02,.005,.002],[.01,.02,.008],[.012,-.005,.02],[.20,0.,0.],
              [.05,.05,0.],[.2,.15,.04],[-.015,-.015,0.],[.11,-.023,.08])
        C = reshape(collect(saturation_tangent(e...,tf,A)),3,3)'
        delta = 2.e-6*norm(e)
        dirs = Matrix{Float64}(I,3,3)
        D = hcat([(stress(e+delta*v)-stress(e-delta*v))/(2delta) for v in eachcol(dirs)]...)
        @test norm(C-D) <= 1.e-6*norm(C)
        @test all(isfinite,C)
    end
    # On the uniaxial regularised plateau, o = strain/(A Tf^3) - f^3.
    ef = A*tf^3
    f = saturation_response(1.,0.,0.,tf,A)[1]/(2tf)
    @test saturation_tangent(1.,0.,0.,tf,A)[1] ≈ 2tf*1.e-6/(ef*(1+3f^2*1.e-6)) rtol=1.e-8
end

function test_saturation_jacobian(spec)
    P = WAVI.Processes
    nx,ny = 16,8
    zu,zv = falses(nx+1,ny),falses(nx,ny+1)
    zu[1,:] .= true
    zv[:,[1,end]] .= true
    g = Grid(;nx,ny,nσ=4,dx=1000.,dy=1300.,u_iszero=zu,v_iszero=zv)
    ic = InitialConditions(initial_thickness=fill(200.,nx,ny),
          initial_u_veloc=[7.1*(i-1)+0.03*j*i for i=1:nx+1,j=1:ny],
          initial_v_veloc=[3*sin(π*(j-1)/ny)*cos(0.1*i) for i=1:nx,j=1:ny+1])
    bed = [i<=5 ? -100. : -350. for i=1:nx,j=1:ny]
    m = Model(g,bed,spec;params=Params(default_temperature=265.700709,accumulation_rate=0.),
        fracture=SaturationFracture(solver=:newton),initial_conditions=ic)
    m = Simulation(m,TimesteppingParams(dt=.1,n_iter_total=1)).model
    P.update_surface_elevation!(m)
    P.update_geometry_on_uv_grids!(m)
    P.update_height_above_floatation!(m)
    P.update_grounded_fraction_on_huv_grids!(m)
    P.update_dsdh!(m)
    st = m.fracture.state
    copyto!(st.history,[i>=9 ? 1. : 0. for i=1:nx,j=1:ny])
    @. st.cover = 1 - 0.21*st.history
    w = P.newton_workspace(m)
    x = copy(P.get_start_guess(m))
    d = on_architecture(architecture(m),sin.(0.7 .* collect(eachindex(x))))
    y,r,plus,minus = map(_ -> similar(x),1:4)
    P.newton_residual!(r,x,m,w)
    @test any(>(0),Array(st.opening_rate))
    @test any(>(0),Array(m.fields.gh.τbed))
    P.prepare_tangent!(w,m)
    P.newton_jvp!(y,d,m,w)
    if spec isa BasicSpec
        t=@set m.fracture.solver=:direct
        wd=P.direct_workspace(t)
        P.newton_residual!(r,x,t,wd)
        P.prepare_tangent!(wd,t)
        mat=P.assemble_newton!(wd,t)
        @test norm(mat*d-y) <= 1.e-11*norm(y)
        for iter in 1:2
            _,ratio=P.direct_direction!(wd,t,r)
            @test ratio < 1.e-8
        end
    end
    h=1.e-5
    P.newton_residual!(plus,x+h*d,m,w)
    P.newton_residual!(minus,x-h*d,m,w)
    @test norm(y+(plus-minus)/(2h)) < 2.e-7*norm(y)
    P.newton_residual!(minus,x,m,w)
    @test norm(minus-r) <= 1.e-13*norm(r)
    @test Array(st.history)==[i>=9 ? 1. : 0. for i=1:nx,j=1:ny]
    return Array(y)
end

function test_newton_shelf(spec)
    m = saturation_shelf_model(spec,SaturationFracture(solver=:newton,strength=50e3))
    s = stencil_scratch!(m)
    @test norm(s.picard_resid)/norm(s.rhs) < 1.e-8
    @test all(==(1.),Array(m.fracture.state.history))
    @test all(<(1.),Array(m.fracture.state.cover))
    return Array(m.fields.gu.u),Array(m.fracture.state.cover)
end

@testset "Coupled Newton and wavelet preconditioning" begin
    cpu=test_saturation_jacobian(BasicSpec())
    pic=saturation_shelf_model(BasicSpec(),SaturationFracture(strength=50e3))
    a,c=test_newton_shelf(BasicSpec())
    direct=saturation_shelf_model(BasicSpec(),SaturationFracture(solver=:direct,strength=50e3))
    @test a ≈ Array(direct.fields.gu.u) rtol=1.e-5
    @test c ≈ Array(direct.fracture.state.cover) rtol=1.e-7
    @test a ≈ Array(pic.fields.gu.u) rtol=1.e-5
    @test c ≈ Array(pic.fracture.state.cover) rtol=1.e-7
    if Base.get_extension(WAVI,:WAVICUDAExt) !== nothing && gpu_device() isa GPU
        @test cpu ≈ test_saturation_jacobian(GPUSpec()) rtol=1.e-10
        v,cc=test_newton_shelf(GPUSpec())
        @test a ≈ v rtol=5.e-5
        @test c ≈ cc rtol=1.e-7
    end
end

# A shelf fed from a grounded slope, symmetric about the centreline. half keeps the part above it.
function reuse_channel(;solver=:direct,factor_reuse=0,half=false)
    nx,ny=24,12
    rows=half ? (7:12) : (1:12)
    y=(collect(1:ny) .- 6.5)[rows]
    n=length(rows)
    zu,zv=falses(nx+1,n),falses(nx,n+1)
    zu[1,:] .= true
    zv[:,[1,end]] .= true
    g=Grid(;nx,ny=n,nσ=4,dx=1000.,dy=1000.,u_iszero=zu,v_iszero=zv)
    h=[300. - 4i - 1.5abs(b) for i=1:nx,b in y]
    bed=[-140. - 14i + 3b^2 for i=1:nx,b in y]
    ic=InitialConditions(initial_thickness=h,initial_u_veloc=[4.0*(i-1) for i=1:nx+1,b in y],initial_v_veloc=zeros(nx,n+1))
    m=Model(g,bed,BasicSpec();initial_conditions=ic,params=Params(default_temperature=265.700709,accumulation_rate=0.3),
        fracture=SaturationFracture(;solver,factor_reuse,strength=60e3),solver_params=SolverParams(tol_picard=1e-9))
    WAVI.Wavelets.update_wavelets!(m)
    return Simulation(m,TimesteppingParams(dt=0.02,n_iter_total=5))
end
channel_fields(m)=(m.fields.gh.h,m.fields.gu.u,m.fields.gv.v,m.fracture.state.cover,m.fracture.state.history)
function run_channel(sim;fresh=false,steps=5)
    for _ in 1:steps
        fresh && WAVI.Processes.release_direct_workspace!(sim.model)
        timestep!(sim)
    end
    return map(copy,channel_fields(sim.model))
end
agree(a,b,tol)=all(norm(x-y) <= tol*norm(x) for (x,y) in zip(a,b))

function test_reuse(solver)
    P=WAVI.Processes
    fresh=run_channel(reuse_channel(;solver);fresh=true)
    @test any(==(1.),fresh[5]) && any(<(1.),fresh[4])

    # The analysis outlives a solve and does not change the result.
    sim=reuse_channel(;solver)
    timestep!(sim)
    cache=stencil_scratch!(sim.model).direct_newton
    @test agree(fresh,run_channel(sim;steps=4),1.e-10)
    @test stencil_scratch!(sim.model).direct_newton === cache

    # Kept factors agree to the momentum tolerance and are used.
    sim=reuse_channel(;solver,factor_reuse=20)
    @test agree(fresh,run_channel(sim),1.e-7)
    m=sim.model
    ws=P.direct_workspace!(m)
    r=similar(ws.x)
    x=copy(P.get_start_guess(m))
    P.newton_residual!(r,x+[1.e-3sin(k) for k in eachindex(x)],m,ws)
    P.prepare_tangent!(ws,m)
    ws.direct.kept.usable=true
    its,lin=P.direct_direction!(ws,m,r;forcing=1.e-3)
    @test 0 < its <= 20 && lin <= 2.e-3

    # Factors of an unrelated matrix are replaced. The direction then passes the direct check.
    values=nonzeros(ws.direct.A)
    values .= [1.0 + 0.9sin(3k) for k in eachindex(values)]
    values[ws.direct.diagonal] .= 40.
    P.solve_direct!(ws.direct.solver,ws.step,ws.direct.A,r)
    ws.direct.kept.usable=true
    its,lin=P.direct_direction!(ws,m,r;forcing=1.e-3)
    @test its == 0
    @test lin < 1.e-6
    P.newton_jvp!(ws.w,ws.step,m,ws)
    @test norm(ws.w-r) < 1.e-6*norm(r)

    # Other settings and copies of a model get their own workspace. Checkpoints leave it out.
    other=@set m.fracture.factor_reuse=0
    @test P.direct_workspace!(other) !== ws
    ws=P.direct_workspace!(m)
    twin=deepcopy(m)
    @test isnothing(stencil_scratch!(twin).direct_newton.work)
    @test P.direct_workspace!(twin) !== ws
    WAVI.Outputs.with_cleared_stencil_scratch(m) do
        @test isnothing(m.fields.stencil_scratch[])
    end
    @test P.direct_workspace!(m) === ws
    P.release_direct_workspace!(m)
    @test isnothing(stencil_scratch!(m).direct_newton)
    return fresh
end

@testset "Reused analysis and factors" begin
    full=test_reuse(:direct)
    if Base.get_extension(WAVI,:WAVIMKLExt) !== nothing
        @test agree(full,test_reuse(:pardiso),1.e-7)
    end
    # Half of a symmetric channel, with the centreline as a free-slip wall
    half=run_channel(reuse_channel(half=true))
    h,u,v,c,F=full
    @test agree((h[:,7:12],u[:,7:12],v[:,7:13],c[:,7:12],F[:,7:12]),half,1.e-7)
end
