using Test, WAVI, LinearAlgebra
using WAVI.Fracture: tensile_stress, ROUNDING_WIDTH
using WAVI.Processes: update_shelf_strain_rate!, update_rheological_operators!,
                      update_geometry_on_uv_grids!, update_dhdt!, add_membrane_rhs!
using WAVI.Utilities: stencil_scratch!

@testset "Rounded saturation and biaxial initiation" begin
    @test_throws ArgumentError SaturationFracture(anderson_depth=-1)
    @test_throws ArgumentError SaturationFracture(nu=0.5)
    @test_throws ArgumentError SaturationFracture(beta=-1.)
    @test_throws ArgumentError SaturationFracture(strength=-1.)
    @test tensile_stress(-1.,0.,0.325) == 0
    @test tensile_stress(1.,1.,0.325) == 2
    @test tensile_stress(2.,0.,0.325) ≈ 2sqrt(1.35)
    tf, A = 1e5, 2e-17
    ef = A * tf^3
    for x in (-1., 0., .1, .5, 1., 1.5, 2., 5.)
        w = ROUNDING_WIDTH
        f = x <= 1-w ? x : 1 - max(1+w-x,0.)^2/(4w)
        xx,yy,xy,op,b = saturation_response(x^3*ef,0.,0.,tf,A,0.)
        @test xx ≈ 2tf*f atol=1e-7
        @test yy ≈ tf*f atol=1e-7
        @test xy == 0
        @test op ≈ ef*(x^3-f^3) atol=1e-12
        @test b == (x <= 1-w ? 0 : 1)
    end
    # The regularisation tail and shared normal rate. Reference from f = 1 + beta (q - f^3 - (1+w)^3 + 1).
    xx,yy,xy,op,b = saturation_response(1.,0.,0.,tf,A)
    @test xx ≈ 200008.80792138664
    @test op ≈ 0.9799973647142604
    @test xx/(2tf) ≈ 1 + 1e-6 * (op/ef - ((1+ROUNDING_WIDTH)^3 - 1))
    for (a,b) in ((0.02,-0.01), (0.2,0.01), (0.05,0.05), (0.01,0.003))
        xx,yy,xy,rate,mode = saturation_response(a,b,0.,tf,A)
        @test rate >= 0
        if a == b
            @test mode == 2 && xx == yy && xy == 0
        end
        mean = (xx + yy)/2
        dev = (xx - yy)/2
        @test rate ≈ a+b - (2/3)*A*mean*(mean^2/3 + dev^2) atol=1e-12
        x,y,z,rotated,j = saturation_response((a+b)/2,(a+b)/2,a-b,tf,A)
        @test x ≈ mean
        @test y ≈ mean
        @test z ≈ dev atol=1e-7
        @test rate ≈ rotated atol=1e-12
        @test mode == j
    end
end

function saturation_grid_test(spec)
    nx, ny, dx = 8, 8, 1000.
    grid = Grid(; nx,ny,dx,dy=dx,nσ=4)
    params = Params(default_thickness=200.,default_temperature=265.700709, accumulation_rate=0.)
    m = Model(grid,fill(-1000.,nx,ny),spec;params,fracture=SaturationFracture())
    sim = Simulation(m,TimesteppingParams(dt=0.1,n_iter_total=2))
    m = sim.model
    st = m.fracture.state
    @test all(a -> a isa array_type(architecture(m)), st)
    gh, gu, gv = m.fields.gh,m.fields.gu,m.fields.gv
    s = stencil_scratch!(m)
    gh.h .= 200.
    gh.grounded_fraction .= 0.
    gh.ηav .= 1.4e6
    gh.accumulation .= 0.
    gh.basal_melt .= 0.
    # A general affine velocity with nonzero shear exercises the transpose.
    gu.u .= on_architecture(architecture(m), [40i+2j for i=1:nx+1,j=1:ny] .* 1.0)
    gv.v .= on_architecture(architecture(m), [6i-3j for i=1:nx,j=1:ny+1] .* 1.0)
    update_shelf_strain_rate!(m)
    update_rheological_operators!(m)
    @test all(iszero, Array(st.dxx))
    @test all(iszero, Array(st.opening_rate))
    st.history .= 1.
    gf = zeros(nx,ny)
    gf[1,:] .= 1.
    gf[2,:] .= 0.25
    copyto!(gh.grounded_fraction, gf)
    update_rheological_operators!(m)
    @test all(iszero, Array(st.opening_rate)[1:2,:])
    @test all(>(0), Array(st.opening_rate)[3:end,:])
    @test all(iszero, Array(st.dxy)[1:2,:])
    @test maximum(abs,Array(st.dxy)) > 0
    rhs = similar(s.rhs)
    fill!(rhs,0.)
    add_membrane_rhs!(rhs,m,m.fracture)
    work = sum(Array(rhs) .* Array(WAVI.Processes.get_start_guess(m)))
    @test work ≈ sum(Array(st.dxx).*Array(s.dudx) + Array(st.dyy).*Array(s.dvdy) +
                      Array(st.dxy).*Array(s.shear_h)) rtol=1e-12
    # A translating discontinuity in cover must move both volume and
    # history. Internal fluxes cancel, leaving only the end-face fluxes.
    gh.grounded_fraction .= 0.
    st.opening_rate .= 0.
    gu.u .= 1000.
    gv.v .= 0.
    initial_c = ones(nx,ny)
    initial_c[1:4,:] .= 0.8
    copyto!(st.cover, initial_c)
    copyto!(st.history, Float64.(initial_c .< 1))
    update_geometry_on_uv_grids!(m)
    update_dhdt!(m)
    @test all(isapprox.(Array(st.next_cover)[5,:],0.98))
    @test all(isapprox.(Array(st.next_history)[5,:],0.1))
    @test maximum(abs,Array(gh.dhdt)) < 1e-10
    @test sum(Array(st.next_cover) .- initial_c) ≈ -0.02 * ny
    st.history .= 1.
    st.cover .= 1.
    # Uniform opening at zero velocity conserves cH. A shallow bed limits
    # loss of coverage while allowing normal regrounding.
    gu.u .= 0.
    gv.v .= 0.
    gh.grounded_fraction .= 0.
    st.opening_rate .= 0.2
    update_geometry_on_uv_grids!(m)
    update_dhdt!(m)
    @test all(==(1.),Array(st.cover))
    @test all(isapprox.(Array(st.next_cover),0.98))
    update_thickness!(m,sim.timestepping_params)
    @test all(isapprox.(Array(st.cover).*Array(gh.h),200.))
    gh.b .= -180.
    update_dhdt!(m)
    @test all(isapprox.(Array(st.next_cover), 200*params.density_ice/(180*params.density_ocean)))
    st.opening_rate .= 10.
    update_dhdt!(m)
    @test_throws ErrorException update_thickness!(m,sim.timestepping_params)
    @test all(isapprox.(Array(st.cover).*Array(gh.h),200.))
    return (;Rxx=Array(st.Rxx),Ryy=Array(st.Ryy),Rxy=Array(st.Rxy),rhs=Array(rhs),h=Array(gh.h))
end

@testset "WAVI shared-opening kernels" begin
    cpu = saturation_grid_test(BasicSpec())
    if Base.get_extension(WAVI,:WAVICUDAExt) !== nothing && gpu_device() isa GPU
        gpu = saturation_grid_test(GPUSpec())
        for k in keys(cpu)
            @test cpu[k] ≈ gpu[k] rtol=1e-10
        end
    end
end

function saturation_shelf_model(spec,fracture)
    nx,ny=16,8
    zu,zv=falses(nx+1,ny),falses(nx,ny+1)
    zu[1,:] .= true
    zv[:,[1,end]] .= true
    g=Grid(;nx,ny,nσ=4,dx=1000.,dy=1000.,u_iszero=zu,v_iszero=zv)
    p=Params(default_thickness=200.,default_temperature=265.700709,accumulation_rate=0.)
    ic=InitialConditions(initial_thickness=fill(200.,nx,ny),initial_u_veloc=[2.2*(i-1) for i=1:nx+1,j=1:ny],initial_v_veloc=zeros(nx,ny+1))
    m=Model(g,fill(-900.,nx,ny),spec;params=p,fracture,initial_conditions=ic,
       solver_params=SolverParams(maxiter_picard=800,tol_picard=1e-8))
    WAVI.Wavelets.update_wavelets!(m)
    sim=Simulation(m,TimesteppingParams(dt=0.1,n_iter_total=1))
    timestep!(sim)
    return sim.model
end

function check_saturation_shelf(spec)
    glen=saturation_shelf_model(spec,ConstantDamage())
    intact=saturation_shelf_model(spec,SaturationFracture(strength=1e8))
    @test all(iszero,Array(intact.fracture.state.history))
    @test Array(glen.fields.gu.u) ≈ Array(intact.fields.gu.u)
    @test Array(glen.fields.gh.h) ≈ Array(intact.fields.gh.h)
    active=saturation_shelf_model(spec,SaturationFracture(strength=50e3))
    st=active.fracture.state
    @test all(==(1.),Array(st.history))
    @test all(>(0),Array(st.opening_rate))
    @test all(<(1),Array(st.cover))
    @test maximum(Array(active.fields.gu.u)) > maximum(Array(glen.fields.gu.u))
    @test maximum(Array(st.cover).*Array(active.fields.gh.h)) < 200
    return Array(active.fields.gu.u),Array(st.cover)
end
@testset "Floating shelf with a free front" begin
    cpu=check_saturation_shelf(BasicSpec())
    if Base.get_extension(WAVI,:WAVICUDAExt) !== nothing && gpu_device() isa GPU
        gpu=check_saturation_shelf(GPUSpec())
        @test cpu[1] ≈ gpu[1] rtol=5e-5
        @test cpu[2] ≈ gpu[2] rtol=1e-7
    end
end

# Ice on a shallow bed upstream of a floating shelf. Both exceed a low strength.
@testset "Fracture of grounded ice" begin
    nx,ny=16,8
    zu,zv=falses(nx+1,ny),falses(nx,ny+1)
    zu[1,:] .= true
    zv[:,[1,end]] .= true
    g=Grid(;nx,ny,nσ=4,dx=1000.,dy=1000.,u_iszero=zu,v_iszero=zv)
    p=Params(default_thickness=200.,default_temperature=265.700709,accumulation_rate=0.)
    ic=InitialConditions(initial_thickness=fill(200.,nx,ny),initial_u_veloc=[2.2*(i-1) for i=1:nx+1,j=1:ny],initial_v_veloc=zeros(nx,ny+1))
    bed=[i <= 6 ? -150. : -900. for i=1:nx,j=1:ny]
    m=Model(g,bed,BasicSpec();params=p,fracture=SaturationFracture(strength=20e3,solver=:direct),
       initial_conditions=ic,solver_params=SolverParams(tol_picard=1e-8))
    WAVI.Wavelets.update_wavelets!(m)
    sim=Simulation(m,TimesteppingParams(dt=0.1,n_iter_total=2))
    m=sim.model
    update_state!(m,sim.clock)
    st,gf=m.fracture.state,m.fields.gh.grounded_fraction
    grounded=gf .> 0
    @test all(gf[1:5,:] .== 1) && all(gf[8:end,:] .== 0)
    @test any(st.history[grounded] .== 1)
    @test all(st.history[st.driving_stress .> 20e3] .== 1)
    # Flagged grounded ice stays on Glen's law and does not open.
    @test all(iszero,st.opening_rate[grounded]) && all(iszero,st.branch[grounded])
    @test all(iszero,st.dxx[grounded]) && all(>(0),st.opening_rate[.!grounded])
    update_thickness!(m,sim.timestepping_params)
    @test all(==(1),st.cover[grounded]) && all(<(1),st.cover[.!grounded])
    # The same flagged ice opens as soon as it floats.
    flagged=grounded .& (st.history .>= 0.5)
    m.fields.gh.b .= -900.
    update_state!(m,sim.clock)
    @test all(iszero,gf) && all(>(0),st.opening_rate[flagged])
end

include("test_newton.jl")
