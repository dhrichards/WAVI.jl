"""
An opt-in fixed-geometry CPU velocity solver for the SaturationFracture
branch of WAVI. Use the same workspace only with the model that created it.
The grid, free masks, Julia task and MKL thread setting must remain fixed.
Refresh geometry and material fields using WAVI before each solve.
"""
module PatchNewton

using WAVI, MKL_jll, LinearAlgebra, SparseArrays
const P = WAVI.Processes
const MK = Base.get_extension(WAVI, :WAVIMKLExt)
const restrict_field = WAVI.Grids.reconstruct_on_subdomain
export Workspace, velocity!, momentum!, close!

include("free_front.jl")

mutable struct Workspace{M,W,B}
    model::M
    work::W
    boxes::B
    closed::Bool
    stats::Vector{NamedTuple}
end

function setup_direct(m)
    w = P.direct_workspace(m)
    # Numeric matching and iterative refinement are expensive when a
    # factor serves mainly as a preconditioner. Verify actual residuals.
    w.direct.solver.opts[8] = 0
    w.direct.solver.opts[13] = 0
    w
end

"""Each box is an (I,J) pair of one-based cell ranges including a four-cell halo."""
function Workspace(m; boxes=())
    MK === nothing && error("Load MKL_jll and the WAVI MKL extension first")
    m.spec isa BasicSpec || error("Only CPU BasicSpec is supported")
    m.fracture isa SaturationFracture && m.fracture.solver === :pardiso ||
        error("Use SaturationFracture with solver=:pardiso")
    m.sliding_law isa WeertmanSlidingLaw || error("Weertman sliding required")
    m.basal_hydrology isa P.NoHydrology && m.thermo_dynamics isa P.NoThermoDynamics ||
        error("Thermodynamics and basal hydrology must be disabled")
    m.params.glen_n == 3 && m.params.glen_reg_strain_rate > 0 &&
        m.sliding_law.reg_speed > 0 || error("Need n=3 and positive regularisations")
    m.solver_params.super_implicitness == 0 || error("Diagnostic velocity only")
    for (I,J) in boxes
        I isa UnitRange{Int} && J isa UnitRange{Int} && min(length(I),length(J))>8 &&
            checkbounds(Bool,m.fields.gh.mask,I,J) || error("Invalid patch or missing halo")
    end
    w = setup_direct(m)
    n = length(w.x)
    k = min(12,n)
    wk = (;w..., V=zeros(n,k+1), Z=zeros(n,k), dots=zeros(k), H=zeros(k+1,k),
          cs=zeros(k), sn=zeros(k), rhs=zeros(k+1), hostdot=zeros(k))
    Workspace(m,wk,boxes,false,NamedTuple[])
end

function close!(s::Workspace)
    if !s.closed
        P.release_direct!(s.work.direct.solver)
        s.closed = true
    end
    nothing
end

# Restrict the current model. Boundary faces outside the active subproblem
# are prescribed only for this correction. Preserve natural ocean tractions.
function make_patch(m,box)
    I,J = box
    U = first(I):last(I)+1
    V = first(J):last(J)+1
    g = m.grid
    gh,gu,gv = m.fields.gh,m.fields.gu,m.fields.gv
    f = m.fracture
    bounds = (first(I),last(I),first(J),last(J))
    function fixed(mask,zero,old)
        halo = trues(size(mask))
        halo[5:end-4,5:end-4] .= false
        (old .| halo) .& mask .& .!zero
    end
    zu,zv = g.u_iszero[U,J],g.v_iszero[I,V]
    grid = Grid(nx=length(I),ny=length(J),dx=g.dx,dy=g.dy,
        x0=g.x0+(first(I)-1)*g.dx,y0=g.y0+(first(J)-1)*g.dy,
        nσ=g.nσ,σ=copy(g.σ),quadrature_weights=copy(g.quadrature_weights),
        h_mask=gh.mask[I,J],u_iszero=zu,v_iszero=zv,
        u_isfixed=fixed(gu.mask[U,J],zu,g.u_isfixed[U,J]),
        v_isfixed=fixed(gv.mask[I,V],zv,g.v_isfixed[I,V]))
    ic = InitialConditions(initial_thickness=gh.h[I,J],
        initial_u_veloc=zeros(size(zu)),initial_v_veloc=zeros(size(zv)))
    sf = SaturationFracture(strength=f.strength,beta=f.beta,nu=f.nu,solver=:pardiso)
    sub = Model(grid,gh.b[I,J],BasicSpec(); initial_conditions=ic,
        params=restrict_field(m.params,g,bounds),solver_params=m.solver_params,
        sliding_law=restrict_field(m.sliding_law,g,bounds), fracture=sf)
    sub.fields.g3d.glen_b .= view(m.fields.g3d.glen_b,I,J,:)
    sub.fracture.state.cover .= view(f.state.cover,I,J)
    sub.fracture.state.history .= view(f.state.history,I,J)
    P.update_surface_elevation!(sub)
    P.update_geometry_on_uv_grids!(sub)
    P.update_height_above_floatation!(sub)
    P.update_grounded_fraction_on_huv_grids!(sub)
    P.update_dsdh!(sub)
    s = WAVI.Utilities.stencil_scratch!(m)
    uind = s.gu_inner_index_map[U,J][sub.fields.gu.mask_inner]
    vind = s.gv_inner_index_map[I,V][sub.fields.gv.mask_inner]
    all(>(0),uind) && all(>(0),vind) || error("Invalid free-face restriction")
    ind = vcat(uind,gu.ni .+ vind)
    isempty(ind) && error("Empty correction patch")
    (;sub,w=setup_direct(sub),ind,U,J,I,V)
end

function sync_patch!(m,p,x,r,nb)
    (;sub,w,ind,U,J,I,V) = p
    sync_values!(p,view(m.fields.gu.u,U,J),view(m.fields.gv.v,I,V),view(x,ind),view(r,ind),nb)
end

function sync_values!(p,u,v,y,restricted,nb)
    (;sub,w) = p
    copyto!(sub.fields.gu.u,u)
    copyto!(sub.fields.gv.v,v)
    P.newton_residual!(w.w,y,sub,w)
    norm(w.w.-restricted)/nb < 1.e-10 || error("Inconsistent local momentum residual")
end

# Keep the physical residual intact. Shift just the direction matrix.
function assemble!(w,m)
    P.prepare_tangent!(w,m)
    P.assemble_newton!(w,m)
end
function shift_matrix!(w,scale,amount)
    a = nonzeros(w.direct.A)
    dg = w.direct.diagonal
    @. a[dg] -= amount*scale
end
function seed_patch!(m,p,x,r,nb,diag,shift)
    sync_patch!(m,p,x,r,nb)
    w = p.w
    A = assemble!(w,p.sub)
    shift_matrix!(w,view(diag,p.ind),shift)
    # Match the global tangent on any free corners in the local preconditioner.
    plan = opening_corners(p.sub,w.w;include_straight=true)
    constrain_step!(A,nothing,view(diag,p.ind),plan,p.sub)
    P.solve_direct!(w.direct.solver,w.step,A,w.w)
end

# Reuse the most recent numerical factors only as a right preconditioner.
# A local solve corrects the residual left by the basin preconditioner.
function patchsolve!(z,w,p,r)
    loc,ind = p.w,p.ind
    @. loc.trial = r[ind]-w.w[ind]
    MK.run_phase!(loc.direct.solver,33,loc.direct.A.nzval,loc.trial,loc.step)
    @. z[ind] += loc.step
end
function shifted!(w,z,m,shift,diag)
    P.newton_jvp!(w.w,z,m,w)
    @. w.w -= shift*diag*z
    hasproperty(w,:corners) && constrain_product!(w.w,z,diag,w.corners,m)
end
function basin_solve!(w,z,y)
    MK.run_phase!(w.direct.solver,33,w.direct.A.nzval,y,z)
end

function block_step!(w,m,r,shift,diag,target,patches,action! = shifted!,solve! = basin_solve!)
    n = norm(r)
    fill!(w.rhs,0.)
    w.rhs[1] = n
    view(w.V,:,1) .= r./n
    k,rel = 0,1.
    for j in axes(w.Z,2)
        z,y = view(w.Z,:,j),view(w.V,:,j)
        solve!(w,z,y)
        action!(w,z,m,shift,diag)
        if !isempty(patches)
            for p in patches
                patchsolve!(z,w,p,y)
            end
            action!(w,z,m,shift,diag)
        end
        beta = P.arnoldi_column!(w,j)
        rel = P.rotate_column!(w,j)/n
        k = j
        (rel<=target || iszero(beta)) && break
    end
    coeff = view(w.rhs,1:k)
    ldiv!(UpperTriangular(view(w.H,1:k,1:k)),coeff)
    mul!(w.step,view(w.Z,:,1:k),coeff)
    # Re-evaluate the actual linear defect using WAVI's Jacobian action.
    action!(w,w.step,m,shift,diag)
    w.w .-= r
    k,norm(w.w)/n
end

# Apply several local Newton corrections with prescribed halo velocities.
# Accept directions by a bracketed line search on the directional residual.
# Every subsequent outer test is on the original full-domain equations.
function correct!(m,p,x,r,nb,limit,target)
    sync_patch!(m,p,x,r,nb)
    y = x[p.ind]
    info = local_solve!(p,y,nb,limit,target)
    x[p.ind] .= y
    return info
end

# After sync_values!, solve with local storage only. A worker never needs
# to mutate or allocate a basin-sized velocity or residual vector.
function local_solve!(p,y,nb,limit,target)
    (;sub,w) = p
    f = copy(w.w)
    corners = opening_corners(sub,f;include_straight=true)
    if !isempty(corners)
        project_trial!(sub,y,corners)
        P.newton_residual!(f,y,sub,w)
    end
    nr = norm(f)
    d,z = w.step,w.trial
    shift = 1.e-6
    updates,factors,probes = 0,0,0
    for j=1:limit
        nr<target*nb && break
        A = assemble!(w,sub)
        scale = abs.(WAVI.Wavelets.get_op_diag(sub,P.get_op(sub))) .+ 1.e-4
        old = 0.
        done = false
        for attempt=1:15
            shift_matrix!(w,scale,shift-old)
            old = shift
            constrain_step!(A,f,scale,corners,sub)
            P.solve_direct!(w.direct.solver,d,A,f)
            factors += 1
            mul!(w.w,A,d)
            w.w .-= f
            slope = dot(f,d)
            if norm(w.w)<1.e-6*nr && isfinite(slope) && slope<0. && maximum(abs,d)<2.e6
                lo,hi = 0.,1.
                for q=0:9
                    alpha = q==0 ? 1. : .5*(lo+hi)
                    @. z = y+alpha*d
                    project_trial!(sub,z,corners)
                    tn,_ = P.newton_residual!(w.w,z,sub,w)
                    s = dot(w.w,d)
                    probes += 1
                    if isfinite(tn) && (tn<target*nb || abs(s)<-.55*slope || (q==0 && s<0))
                        f .= w.w
                        y .= z
                        nr = tn
                        updates += 1
                        shift = max(shift*.15,1.e-6)
                        done = true
                        break
                    end
                    if !isfinite(s) || s>0
                        hi = alpha
                    else
                        lo = alpha
                    end
                end
            end
            done && break
            if !isempty(corners)
                # Restore the linearisation at y after failed trial evaluations.
                nr,_ = P.newton_residual!(f,y,sub,w)
            end
            shift *= 10.
        end
        done || break
    end
    return updates+Int(!isempty(corners)),factors,probes
end

function patches!(patches,m,boxes)
    isempty(patches) || return
    for box in boxes
        p = make_patch(m,box)
        push!(patches,p)
    end
    # Independent patches may share fixed halo data, not coupled unknowns.
    touched = falses(size(m.fields.gh.mask))
    for (I,J) in boxes
        i,j = I[5:end-4],J[5:end-4]
        any(view(touched,i,j)) && error("Overlapping active patches")
        touched[max(1,first(i)-2):min(size(touched,1),last(i)+2),
                max(1,first(j)-2):min(size(touched,2),last(j)+2)] .= true
    end
end

function global_step!(m,w,r,nb,x,diag,shift,patches,refresh,forcing)
    if refresh
        A = P.assemble_newton!(w,m)
        shift_matrix!(w,diag,shift)
        constrain_step!(A,nothing,diag,w.corners,m)
        P.solve_direct!(w.direct.solver,w.step,A,r)
        shifted!(w,w.step,m,shift,diag)
        w.w .-= r
        return 0,norm(w.w)/norm(r)
    end
    for p in patches
        seed_patch!(m,p,x,r,nb,diag,shift)
    end
    block_step!(w,m,r,shift,diag,forcing,patches)
end

function P.newton_solve!(m,cache::Workspace; reference=nothing)
    cache.closed && error("Workspace has been closed")
    m === cache.model || error("Use a separate workspace for each WAVI model")
    w = cache.work
    tol = m.solver_params.tol_picard
    z = w.trial
    x = copy(P.get_start_guess(m))
    initial = copy(x)
    ref = isnothing(reference) ? initial : checked_reference(reference,x)
    r = similar(x)
    patches = Any[]
    try
        nr,nb = P.newton_residual!(r,x,m,w)
        initial_relative = nr/nb
        opening = any(>=(0.5),m.fracture.state.history)
        corners = opening ? opening_corners(m,r;include_straight=true) : OpeningCorner[]
        w = (;w...,corners)
        if !isempty(corners)
            project_trial!(m,x,corners)
            nr,nb = P.newton_residual!(r,x,m,w)
        end
        shift = opening ? 1.e-5 : 1.e-8
        used,ng,nk,nf,nl,na = 0,0,0,0,0,0
        local_time = 0.
        built = false
        history = Float64[initial_relative]
        for i=1:m.fracture.max_newton
            nr<tol*nb && break
            isfinite(nr) && isfinite(nb) && nb>0 || error("Invalid momentum residual")
            late = nr/nb<2.e-6
            # On an unpatched shelf a large shift can dominate the small
            # plateau derivative. Rebuild the nearly unshifted tangent there.
            opening && late && (shift = isempty(cache.boxes) ? 1.e-12 : 1.e-6)
            P.prepare_tangent!(w,m)
            diag = abs.(WAVI.Wavelets.get_op_diag(m,P.get_op(m)))
            if opening && i>=2 && !built
                patches!(patches,m,cache.boxes)
                built = true
            end
            # Rebuild on the target geometry. Only symbolic analysis is
            # carried over a geometry change. Refresh poorly fitting factors.
            refresh = i==1 || (opening && ((i-1)%3==0 || (late && isempty(cache.boxes))))
            force = opening ? .018 : max(.01,.25*tol*nb/nr)
            accepted = false
            for attempt in 1:5
                full = refresh || attempt>1
                k,lin = global_step!(m,w,r,nb,x,diag,shift,patches,full,force)
                nk += k
                nf += Int(full)
                if lin < (full ? 1.e-6 : .25) && maximum(abs,w.step)<400.
                    alpha = 1.
                    for j in 0:12
                        @. z = x + alpha*w.step
                        project_trial!(m,z,corners)
                        tr,tb = P.newton_residual!(w.w,z,m,w)
                        # Allow the subsequent shelf solve to remove a
                        # temporarily increased residual at the free front.
                        if isfinite(tr) && isfinite(tb) && tb>0 &&
                            (tr<nr || tr<tol*tb || (!isempty(patches) && tr<.15*tb))
                            x .= z
                            r .= w.w
                            nr,nb = tr,tb
                            ng += 1
                            accepted = true
                            break
                        end
                        alpha *= .5
                    end
                    accepted && break
                    nr,nb = P.newton_residual!(r,x,m,w)
                    P.prepare_tangent!(w,m)
                end
                full && (shift *= 10.)
            end
            accepted || break
            opening && (shift=max(1.e-7,.1*shift))
            if !isempty(patches) && nr>=tol*nb
                start = time_ns()
                changed = false
                for p in patches
                    norm(view(r,p.ind)) < .2*tol*nb && continue
                    n,f,a = correct!(m,p,x,r,nb,i==2 ? 18 : 44,.2*tol)
                    used += n
                    nl += f
                    na += a
                    changed |= n>0
                end
                if changed
                    project_trial!(m,x,corners)
                    nr,nb = P.newton_residual!(r,x,m,w)
                end
                local_time += (time_ns()-start)*1.e-9
            end
            push!(history,nr/nb)
        end
        nr,nb,front = finish_front!(m,w,x,ref,r,nr,nb)
        ok = isfinite(nr) && isfinite(nb) && nr<tol*nb
        push!(cache.stats,(;initial_relative,relative=nr/nb,ok,updates=ng,factors=nf,
            krylov=nk,patch_updates=used,patch_factors=nl,patch_trials=na,
            front,local_time,history,patch_sizes=map(p->length(p.ind),patches)))
        if ok
            P.set_residual!(m,r)
        else
            P.newton_residual!(r,initial,m,w)
        end
        return ok,nr/nb,ng
    catch
        P.newton_residual!(r,initial,m,w)
        rethrow()
    finally
        for p in patches
            P.release_direct!(p.w.direct.solver)
        end
    end
end

"""
    velocity!(cache; reference=nothing)

Solve once at fixed cover and history. The velocity lives in the WAVI
model. Pass the previous equilibrium in free-face order as `reference`
when starting from a different initial guess. Otherwise the incoming
velocity is the reference for unconstrained, zero-strain motion.
"""
function velocity!(cache::Workspace; reference=nothing)
    ok,residual,iters = P.newton_solve!(cache.model,cache;reference)
    ok || throw(P.SaturationConvergenceError(1,iters,residual))
    last(cache.stats)
end

"""Call WAVI's original loop over activation passes. This can change history."""
momentum!(cache::Workspace) = P.saturation_passes!(cache.model,cache.model.fracture,cache)

end
