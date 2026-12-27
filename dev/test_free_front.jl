using Test, LinearAlgebra, WAVI, MKL_jll
isdefined(@__MODULE__, :PatchNewton) || include("PatchNewton.jl")

@testset "Ocean traction across the one- and two-direction transition" begin
    L = WAVI.Fracture.PLATEAU_OPENING
    for beta in (0.,1e-6,.01), ef in (.001,.1), z in (-25.,-6.,0.,L-1e-4,L,L+1e-4,10.,100.)
        gamma = z*ef
        rate,slope = PatchNewton.corner_rate(ef,gamma,beta)
        a,b,_,op,_ = WAVI.Fracture.saturation_response(rate,rate,gamma,1.,ef,beta)
        @test max(abs(a-2),abs(b-2)) < 1e-11
        @test op >= 0
        abs(z)==L && continue
        h = 1e-5*ef
        f(t) = first(PatchNewton.corner_rate(ef,t,beta))
        @test (f(gamma+h)-f(gamma-h))/(2h) ≈ slope atol=1e-7
    end
end

# A floating 2 x 2 block joined to the main shelf through just one cell.
# Only the bottom row and right column can translate. Test an anisotropic
# mesh, nonzero reference, and disappearance of the mode on grounding.
@testset "Zero-strain motion and changes to the front" begin
    H = Bool[0 1 1; 1 1 1; 1 1 0]
    U = falses(4,3)
    V = falses(3,4)
    U[2:4,1] .= true
    V[3,1:3] .= true
    gu = (;mask_inner=U,βeff=zeros(size(U)))
    gv = (;mask_inner=V,βeff=zeros(size(V)))
    gh = (;mask=H)
    gc = (;mask=H[1:2,1:2].&H[2:3,1:2].&H[1:2,2:3].&H[2:3,2:3])
    m = (;fields=(;gh,gu,gv,gc),grid=(;dx=2000.,dy=1000.))
    ref = collect(10.:15.)
    mode = [1.,1.,1.,2.,2.,2.]
    x = ref .+ 41 .*mode
    n,drift = PatchNewton.anchor_motion!(x,ref,m)
    @test n==1 && drift≈82
    @test x≈ref
    x = ref .+ [1.,1.,1.,-.5,-.5,-.5]
    orig = copy(x)
    PatchNewton.anchor_motion!(x,ref,m)
    @test x≈orig
    gu.βeff[3,1]=.1
    x .= ref .+ mode
    @test PatchNewton.anchor_motion!(x,ref,m)==(0,0.)
    @test x==ref.+mode
    gu.βeff[3,1]=0.
    U[3,1]=false
    @test PatchNewton.anchor_motion!(x[2:end],ref[2:end],m)==(0,0.)
end

function corner_fixture(a,b)
    nx,ny = 16,8
    i,j = a>0 ? nx : 1,b>0 ? ny : 1
    uf,vf = trues(nx+1,ny),trues(nx,ny+1)
    uf[i+(a>0),j] = false
    vf[i,j+(b>0)] = false
    g = Grid(;nx,ny,nσ=4,dx=1000.,dy=750.,u_isfixed=uf,v_isfixed=vf)
    p = Params(default_thickness=200.,default_temperature=265.700709,accumulation_rate=0.)
    ic = InitialConditions(initial_thickness=fill(200.,nx,ny),
        initial_u_veloc=zeros(nx+1,ny),initial_v_veloc=zeros(nx,ny+1))
    m = Model(g,fill(-900.,nx,ny),BasicSpec();params=p,
        fracture=SaturationFracture(solver=:pardiso),initial_conditions=ic,
        solver_params=SolverParams(super_implicitness=0.,tol_picard=1e-8))
    api = WAVI.Processes
    api.update_surface_elevation!(m)
    api.update_geometry_on_uv_grids!(m)
    api.update_height_above_floatation!(m)
    api.update_grounded_fraction_on_huv_grids!(m)
    api.update_dsdh!(m)
    m.fracture.state.history[i,j]=.5
    m.fracture.state.cover[i,j]=.8
    m
end

@testset "Both signs of each free normal, frozen history, fixed opposite faces" begin
    api = WAVI.Processes
    for a in (-1,1), b in (-1,1)
        m = corner_fixture(a,b)
        c = PatchNewton.Workspace(m)
        try
            x = copy(api.get_start_guess(m))
            @test length(x)==2
            r = similar(x)
            api.newton_residual!(r,x,m,c.work)
            j = only(PatchNewton.opening_corners(m,r))
            L = WAVI.Fracture.PLATEAU_OPENING
            rate = j.ef*(L+16/9)/2
            s = .25*L*j.ef
            x .= [a*m.grid.dx*(rate+s),b*m.grid.dy*(rate-s)]
            nr,nb = api.newton_residual!(r,x,m,c.work)
            @test nr<nb*1e-8
            history = copy(m.fracture.state.history)
            @test_throws DimensionMismatch PatchNewton.velocity!(c;reference=[0.])
            result = PatchNewton.velocity!(c)
            @test result.front.corners==1
            @test result.relative<1e-8
            @test m.fracture.state.history==history
            @test api.get_start_guess(m)≈[a*m.grid.dx*rate,b*m.grid.dy*rate]
            m.fracture.state.history .= 0.
            api.newton_residual!(r,x,m,c.work)
            @test isempty(PatchNewton.opening_corners(m,r))
        finally
            PatchNewton.close!(c)
        end
    end
end

@testset "Straight edges, all directions and two-direction validity" begin
    api = WAVI.Processes
    pn = PatchNewton
    for (a,b) in ((1,0),(-1,0),(0,1),(0,-1))
        nx,ny = 16,8
        i,j = (a==1 ? nx : a==-1 ? 1 : 8),(b==1 ? ny : b==-1 ? 1 : 4)
        uf,vf = trues(nx+1,ny),trues(nx,ny+1)
        uf[i:i+1,j] .= false
        vf[i,j:j+1] .= false
        g = Grid(;nx,ny,nσ=4,dx=1000.,dy=750.,u_isfixed=uf,v_isfixed=vf)
        p = Params(default_thickness=200.,default_temperature=265.700709,accumulation_rate=0.)
        ic = InitialConditions(initial_thickness=fill(200.,nx,ny),
            initial_u_veloc=zeros(nx+1,ny),initial_v_veloc=zeros(nx,ny+1))
        m = Model(g,fill(-900.,nx,ny),BasicSpec();params=p,
            fracture=SaturationFracture(solver=:pardiso),initial_conditions=ic,
            solver_params=SolverParams(super_implicitness=0.,tol_picard=1e-8))
        for update! in (api.update_surface_elevation!,api.update_geometry_on_uv_grids!,
                        api.update_height_above_floatation!,api.update_grounded_fraction_on_huv_grids!,
                        api.update_dsdh!)
            update!(m)
        end
        m.fracture.state.history[i,j] = 1.
        m.fracture.state.cover[i,j] = .7
        c = pn.Workspace(m)
        try
            x = copy(api.get_start_guess(m))
            r = similar(x)
            api.newton_residual!(r,x,m,c.work)
            @test isempty(pn.opening_corners(m,r))
            plan = pn.opening_corners(m,r;include_straight=true)
            face = only(plan)
            @test (face.a,face.b)==(a,b)
            # With zero tangential strain, assuming two opening directions
            # would be inconsistent. Leave the original normal row alone.
            @test isnothing(pn.straight_row(m,face))
            pn.project_trial!(m,x,plan)
            @test all(iszero,x)
            E = face.ef
            tr = E*(16/9+WAVI.Fracture.PLATEAU_OPENING)
            x .= [0.,g.dx*tr/2,0.,g.dy*tr/2]
            k = a!=0 ? face.u : face.v
            target = x[k]
            x[k] += .03
            pn.project_trial!(m,x,plan)
            @test x[k]≈target atol=1.e-11
            api.newton_residual!(r,x,m,c.work)
            @test abs(r[k])<1e-6
            @test m.fracture.state.branch[i,j]==2
            z = [.7,-.2,.3,.6]
            out = similar(x)
            scale = ones(length(x))
            A = pn.assemble!(c.work,m)
            pn.constrain_step!(A,nothing,scale,plan,m)
            pn.constrain_product!(out,z,scale,plan,m)
            @test (A*z)[k]≈out[k] atol=1.e-12
            xp,xm = x .+ 1.e-6.*z,x .- 1.e-6.*z
            pn.project_trial!(m,xp,plan)
            pn.project_trial!(m,xm,plan)
            @test (xp[k]-xm[k])/2.e-6-z[k]≈out[k] atol=1.e-7
        finally
            pn.close!(c)
        end
    end
end
