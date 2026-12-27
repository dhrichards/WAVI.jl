"""
Experimental, fixed-history, fixed-mask acceleration of PatchNewton.
Include PatchNewton.jl before this file. Use MPI ranks on the same model
geometry and a CUDA mirror on rank zero, or omit either acceleration.
"""
module ParallelPatchNewton
using WAVI, LinearAlgebra, MPI
import ..PatchNewton
const PN = PatchNewton
const P = WAVI.Processes
include("parallel/fronts.jl")
include("parallel/workers.jl")
include("parallel/device.jl")

gpu_solve!(w,z,y) = w.lu.solve!(w.lu,z,y)

function direction!(m,w,r,nb,x,diag,shift,patches,refresh,forcing)
    if refresh
        refresh_cpu!(m,w,x)
        A = P.assemble_newton!(w,m)
        PN.shift_matrix!(w,diag,shift)
        PN.constrain_step!(A,nothing,diag,w.corners,m)
        if !isnothing(w.lu)
            # Only the preconditioner can use Float32. Correct its action
            # against the actual Float64 Jacobian, including the free front.
            w.lu.factor!(w.lu,A)
            return PN.block_step!(w,m,r,shift,diag,5.e-7,(),shifted!,gpu_solve!)
        end
        P.solve_direct!(w.direct.solver,w.step,A,r)
        shifted!(w,w.step,m,shift,diag)
        w.w .-= r
        return 0,norm(w.w)/norm(r)
    end
    for p in patches
        PN.seed_patch!(m,p,x,r,nb,diag,shift)
    end
    solve! = isnothing(w.lu) ? PN.basin_solve! : gpu_solve!
    PN.block_step!(w,m,r,shift,diag,forcing,patches,shifted!,solve!)
end

"""
    velocity!(cache; device=nothing, lu=nothing, comm=nothing, boxes=nothing, reuse=false, reference=nothing)

Solve on rank zero after updating geometry on all ranks. Other ranks call
serve_patches!(model,comm) until rank zero calls stop_workers!(comm).
Use a dedicated communicator. Pass a DeviceLU.workspace as lu to run
the basin factorisation and solves on the GPU. With reuse=true the
previous numerical factors precondition the current Jacobian. A stalled
or rejected step triggers a fresh factor. Every accepted solve passes the original
unshifted CPU residual, even with a device mirror. On failure restore the
input velocity. The free-front rules run on the host for every backend.
If the initial guess differs from the previous equilibrium, pass the
latter as `reference` in free-face order. The default is the incoming
velocity. This entry point never activates cells or advects ice.
"""
function velocity!(cache; device=nothing,lu=nothing,comm=nothing,boxes=nothing,reuse=false,
                   max_steps=cache.model.fracture.max_newton,reference=nothing)
    m = cache.model
    cache.closed && error("Workspace has been closed")
    isnothing(comm) || MPI.Comm_rank(comm)==0 || error("Run the solver on rank zero")
    if !isnothing(lu)
        isnothing(device) && error("GPU factors require a CUDA mirror")
        lu.cache === cache || error("Use a separate GPU factor per workspace")
        lu.handle[] != C_NULL || error("GPU factor is closed")
        lu.bind!(lu)
    end
    w = (;cache.work...,device,lu)
    tol = m.solver_params.tol_picard
    z = w.trial
    source = copy(P.get_start_guess(m))
    ref = isnothing(reference) ? source : PN.checked_reference(reference,source)
    x,r = copy(source),similar(source)
    opening = any(>=(0.5),m.fracture.state.history)
    if reuse
        ready = isnothing(lu) ? w.direct.solver.started : lu.ready[]
        ready || error("Reuse requires a previous numerical factorisation")
    end
    boxes = isnothing(boxes) ? (opening ? auto_boxes(m) : []) : boxes
    shift = opening ? 1.e-5 : 1.e-8
    patches = Any[]
    used,ng,nk,nf,nl,na = 0,0,0,0,0,0
    local_time,factor_time = 0.,0.
    try
        isnothing(device) || sync_device!(m,device)
        # A fresh first column guess prevents state leaking across repeats.
        fill!((isnothing(device) ? m : device.m).fields.gh.bed_speed,0.)
        corners = PN.OpeningCorner[]
        if opening
            if isnothing(device)
                initial_n,initial_b = P.newton_residual!(r,x,m,w)
            else
                # The boundary test needs only the two stress and face-drag
                # fields in addition to the residual already returned.
                initial_n,initial_b = evaluate!(r,x,m,w)
                copy_drag!(m,device)
                copyto!(m.fracture.state.Rxx,device.m.fracture.state.Rxx)
                copyto!(m.fracture.state.Ryy,device.m.fracture.state.Ryy)
            end
            corners = PN.opening_corners(m,r;include_straight=true)
            PN.project_trial!(m,x,corners)
        end
        w = (;w...,corners)
        nr,nb = evaluate!(r,x,m,w)
        initial_relative = opening ? initial_n/initial_b : nr/nb
        history = Float64[initial_relative]
        for i=1:min(max_steps,m.fracture.max_newton)
            nr<tol*nb && break
            isfinite(nr) && isfinite(nb) && nb>0 || error("Invalid momentum residual")
            late = nr/nb<2.e-6
            opening && late && (shift = isempty(boxes) ? 1.e-12 : 1.e-7)
            diag = tangent!(m,w)
            i==1 && opening && PN.patches!(patches,m,boxes)
            # A stale factor may remain useful as a preconditioner. Reset
            # it after slow progress or a rejected Krylov direction.
            stalled = i>2 && history[end]>.8*history[end-2]
            refresh = (i==1 && !reuse) || stalled || (opening && late && isempty(boxes))
            force = opening ? (nr/nb<8.e-6 ? .08 : .018) : max(.01,.25*tol*nb/nr)
            accepted = false
            for attempt in 1:5
                full = refresh || attempt>1
                start = time_ns()
                k,lin = direction!(m,w,r,nb,x,diag,shift,patches,full,force)
                full && (factor_time += (time_ns()-start)*1.e-9)
                nk += k
                nf += Int(full)
                if lin < (full ? 1.e-6 : .25) && maximum(abs,w.step)<400.
                    alpha = 1.
                    for j in 0:12
                        @. z = x + alpha*w.step
                        PN.project_trial!(m,z,corners)
                        tr,tb = evaluate!(w.w,z,m,w)
                        # Permit the subsequent local corrections to remove
                        # a temporary residual increase at the free front.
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
                    nr,nb = evaluate!(r,x,m,w)
                    diag = tangent!(m,w)
                end
                full && (shift *= 10.)
            end
            accepted || break
            opening && (shift=max(1.e-7,.1*shift))
            if !isempty(patches) && nr>=tol*nb
                start = time_ns()
                # Avoid oversolving local problems with inaccurate halos.
                limit = i==1 ? 22 : (i==2 ? 20 : 40)
                goal = i==1 ? 1.e-6 : (i==2 ? 1.e-7 : .2*tol)
                n,f,a = corrections!(patches,comm,m,x,r,nb,limit,goal)
                used += n
                nl += f
                na += a
                if n>0
                    PN.project_trial!(m,x,corners)
                    nr,nb = evaluate!(r,x,m,w)
                end
                local_time += (time_ns()-start)*1.e-9
            end
            push!(history,nr/nb)
        end
        # Select the zero-strain motion before one independent, unshifted
        # CPU check. A rigid shift changes neither strain nor basal drag.
        isnothing(device) || copy_drag!(m,device)
        nm,drift = nr<tol*nb ? PN.anchor_motion!(x,ref,m) : (0,0.)
        nr,nb = P.newton_residual!(r,x,m,w)
        front = PN.front_stats(corners,m,nm,drift)
        ok = isfinite(nr) && isfinite(nb) && nb>0 && nr<tol*nb
        push!(cache.stats,(;initial_relative,relative=nr/nb,ok,updates=ng,factors=nf,
            krylov=nk,patch_updates=used,patch_factors=nl,patch_trials=na,
            front,local_time,factor_time,history,boxes,patch_sizes=map(p->length(p.ind),patches)))
        ok || throw(P.SaturationConvergenceError(1,ng,nr/nb))
        P.set_residual!(m,r)
        last(cache.stats)
    catch
        P.newton_residual!(r,source,m,w)
        rethrow()
    finally
        for p in patches
            P.release_direct!(p.w.direct.solver)
        end
        reset_workers!(comm,patches)
    end
end
end
