using WAVI, MKL_jll, Test, LinearAlgebra
if !isdefined(Main,:PatchNewton)
    include("PatchNewton.jl")
end
# Based on WAVI's saturation shelf test, with the diagnostic geometry held fixed.
function shelf_fixture(tol=1.e-8)
    nx,ny=16,8
    zu,zv=falses(nx+1,ny),falses(nx,ny+1)
    zu[1,:].=true
    zv[:,[1,end]].=true
    g=Grid(;nx,ny,nσ=4,dx=1000.,dy=1000.,u_iszero=zu,v_iszero=zv)
    p=Params(default_thickness=200.,default_temperature=265.700709,accumulation_rate=0.)
    ic=InitialConditions(initial_thickness=fill(200.,nx,ny),
        initial_u_veloc=[2.2*(i-1) for i=1:nx+1,j=1:ny],initial_v_veloc=zeros(nx,ny+1))
    m=Model(g,fill(-900.,nx,ny),BasicSpec();params=p,
        fracture=SaturationFracture(strength=50e3,solver=:pardiso,max_newton=50),
        initial_conditions=ic,solver_params=SolverParams(super_implicitness=0.,tol_picard=tol))
    api=WAVI.Processes
    api.update_surface_elevation!(m)
    api.update_geometry_on_uv_grids!(m)
    api.update_height_above_floatation!(m)
    api.update_grounded_fraction_on_huv_grids!(m)
    api.update_dsdh!(m)
    m
end
@testset "Fixed history and activation on the WAVI floating shelf" begin
    m=shelf_fixture()
    old=copy(m.fracture.state.history)
    cache=PatchNewton.Workspace(m)
    try
        @test PatchNewton.velocity!(cache).relative<1.e-8
        @test m.fracture.state.history == old
        @test PatchNewton.momentum!(cache) === m
        @test all(==(1.),m.fracture.state.history)
        @test all(>(0.),m.fracture.state.opening_rate)
        @test last(cache.stats).relative<1.e-8
        ref=shelf_fixture()
        WAVI.Processes.solve_momentum!(ref,ref.fracture)
        @test m.fields.gu.u ≈ ref.fields.gu.u rtol=2.e-5
        @test m.fracture.state.opening_rate ≈ ref.fracture.state.opening_rate rtol=2.e-5
    finally
        PatchNewton.close!(cache)
    end
    @test_throws ErrorException PatchNewton.velocity!(cache)
    @test_throws ErrorException PatchNewton.Workspace(m;boxes=((1:3,1:6),))
end
@testset "Tighter accuracy on the shelf stress plateau" begin
    m=shelf_fixture(1.e-11)
    ref=shelf_fixture(1.e-11)
    cache=PatchNewton.Workspace(m)
    try
        PatchNewton.velocity!(cache)
        PatchNewton.momentum!(cache)
        WAVI.Processes.solve_momentum!(ref,ref.fracture)
        u=m.fields.gu.u
        ref_u=ref.fields.gu.u
        o=m.fracture.state.opening_rate
        ref_o=ref.fracture.state.opening_rate
        println("Shelf check ",(norm(u-ref_u)/norm(ref_u),norm(o-ref_o)/norm(ref_o)))
        @test last(cache.stats).relative<1.e-11
        @test u ≈ ref_u rtol=1.e-6
        @test o ≈ ref_o rtol=1.e-6
    finally
        PatchNewton.close!(cache)
    end
end
