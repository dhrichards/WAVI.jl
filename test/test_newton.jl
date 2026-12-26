using Test, LinearAlgebra, WAVI
using WAVI.Utilities: stencil_scratch!

@testset "Saturation tangent" begin
    @test_throws ArgumentError SaturationFracture(solver=:unknown)
    @test_throws ArgumentError SaturationFracture(krylov_dim=0)
    @test_throws ArgumentError SaturationFracture(max_newton=-1)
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
