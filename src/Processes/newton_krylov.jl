# Flexible right-preconditioned GMRES. The wavelet coarse CG has a variable
# action. Store its actual images Z instead of reapplying it at the end.
function newton_workspace(model)
    v = stencil_scratch!(model).rhs
    return (;tangent_workspace(model)..., x=similar(v),trial=similar(v),step=similar(v),
            w=similar(v),krylov_basis(v,model.fracture.krylov_dim)...)
end

function krylov_basis(v,dim)
    n = length(v)
    k = min(n,dim)
    return (;V=similar(v,n,k+1),Z=similar(v,n,k),dots=similar(v,k),
            H=zeros(k+1,k),cs=zeros(k),sn=zeros(k),rhs=zeros(k+1),hostdot=zeros(k))
end

function newton_precondition!(out,p,r)
    fill!(out,0.)
    fill!(p.correction_coarse,0.)
    apply_preconditioning!(out,p,r)
end

# Two classical Gram-Schmidt passes. Only the small Hessenberg problem
# lives on the host. The large basis vectors stay on the chosen device.
function arnoldi_column!(ws,j)
    block = view(ws.V,:,1:j)
    g = view(ws.dots,1:j)
    h = view(ws.H,1:j,j)
    copyhost = view(ws.hostdot,1:j)
    fill!(h,0.)
    for _ in 1:2
        mul!(g,transpose(block),ws.w)
        mul!(ws.w,block,g,-1.,1.)
        # Use dense buffers and an explicit length for CUDA bulk transfers.
        # Copying to or from a host view can fall back to scalar indexing.
        copyto!(ws.hostdot,1,ws.dots,1,j)
        h .+= copyhost
    end
    beta = norm(ws.w)
    ws.H[j+1,j] = beta
    if beta > 0
        view(ws.V,:,j+1) .= ws.w ./ beta
    end
    return beta
end

function rotate_column!(ws,j)
    H,cs,sn,b = ws.H,ws.cs,ws.sn,ws.rhs
    for i in 1:j-1
        a,d = H[i,j], H[i+1,j]
        H[i,j] = cs[i]*a + sn[i]*d
        H[i+1,j] = cs[i]*d - sn[i]*a
    end
    r = hypot(H[j,j],H[j+1,j])
    isfinite(r) && r>0 || error("Newton–Krylov breakdown in the linear solve")
    cs[j], sn[j] = H[j,j]/r, H[j+1,j]/r
    H[j,j], H[j+1,j] = r, 0.
    b[j+1], b[j] = -sn[j]*b[j],cs[j]*b[j]
    return abs(b[j+1])
end

function newton_direction!(ws,model,p,residual,forcing;cycles=4)
    target = forcing*norm(residual)
    n = size(ws.Z,2)
    fill!(ws.step,0.)
    nr = norm(residual)
    copyto!(ws.w,residual)
    count = 0
    for cycle in 1:cycles
        fill!(ws.rhs,0.)
        ws.rhs[1] = nr
        view(ws.V,:,1) .= ws.w ./ nr
        k = 0
        for j in 1:n
            k = j
            count += 1
            z = view(ws.Z,:,j)
            newton_precondition!(z,p,view(ws.V,:,j))
            newton_jvp!(ws.w,z,model,ws)
            beta = arnoldi_column!(ws,j)
            est = rotate_column!(ws,j)
            (est <= target || iszero(beta)) && break
        end
        coeff = view(ws.rhs,1:k)
        ldiv!(UpperTriangular(view(ws.H,1:k,1:k)), coeff)
        weights = view(ws.dots,1:k)
        copyto!(ws.dots,1,ws.rhs,1,k)
        mul!(ws.step,view(ws.Z,:,1:k),weights,1.,1.)
        newton_jvp!(ws.w,ws.step,model,ws)
        @. ws.w = residual - ws.w
        nr = norm(ws.w)
        nr <= target && break
    end
    return count, nr/norm(residual)
end

function newton_solve!(model,ws)
    tol = model.solver_params.tol_picard
    r = stencil_scratch!(model).picard_resid
    x = ws.x
    copyto!(x,get_start_guess(model))
    rn,bn = newton_residual!(r,x,model,ws)
    steps = 0
    total = 0
    @debug "Newton start" relative=rn/bn
    while isfinite(rn) && rn >= tol*bn && rn > 0 && steps < model.fracture.max_newton
        steps += 1
        prepare_tangent!(ws,model)
        if hasproperty(ws,:direct)
            it,lin = direct_direction!(ws,model,r;forcing=clamp(0.3*tol*bn/rn,1.e-3,0.1))
        else
            p = get_preconditioner(model,get_op(model))
            forcing = clamp(0.4*tol*bn/rn,0.12,0.45)
            it,lin = newton_direction!(ws,model,p,r,forcing)
        end
        total += it
        # The momentum balance minimises an energy with gradient r. On the plateau the
        # residual norm can rise along a good step, so judge steps by the energy's slope.
        slope = -dot(ws.step,r)
        alpha, lo, hi = 1., 0., 1.
        accepted = false
        for ls in 0:27
            @. ws.trial = x + alpha*ws.step
            nr,nb = newton_residual!(r,ws.trial,model,ws)
            trial_slope = -dot(ws.step,r)
            good = slope > 0 ? abs(trial_slope) <= 0.6*slope || (ls == 0 && trial_slope > 0) :
                               nr < (1-1.e-4*alpha)*rn
            if isfinite(nr) && (good || nr < tol*nb)
                copyto!(x,ws.trial)
                rn,bn = nr,nb
                accepted = true
                break
            end
            slope > 0 && trial_slope > 0 ? (lo = alpha) : (hi = alpha)
            alpha = 0.5*(lo+hi)
        end
        @debug "Newton iteration" steps it lin alpha relative=rn/bn
        if !accepted
            newton_residual!(r,x,model,ws)
            break
        end
    end
    set_residual!(model,r)
    @debug "Newton end" steps total relative=rn/bn
    return rn < tol*bn, rn/bn, steps
end
