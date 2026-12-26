# Anderson acceleration of the preconditioned Picard fixed point. Keep the
# large history matrices on the model's backend. Only the small Gram matrix
# and the mixing coefficients cross the device boundary.
function saturation_workspace(model, depth)
    depth == 0 && return nothing
    v = stencil_scratch!(model).start_guess
    n = length(v)
    return (delta=similar(v,n,depth+1), images=similar(v,n,depth),
            last_delta=similar(v), last_image=similar(v),
            gram=similar(v,depth+1,depth+1), weights=similar(v,depth))
end

function reset_saturation_mixing!(work)
    work === nothing && return
    fill!(work.delta,0)
    fill!(work.images,0)
end

function accelerate_saturation!(model, work, iteration)
    s = stencil_scratch!(model)
    x, delta = s.start_guess, s.picard_correction
    depth = length(work.weights)
    # precondition! leaves x = F(x_old) and delta = F(x_old) - x_old.
    if iteration > 1
        j = mod1(iteration-1, depth)
        view(work.delta,:,j) .= delta .- work.last_delta
        view(work.images,:,j) .= x .- work.last_image
    end
    copyto!(work.last_delta, delta)
    copyto!(work.last_image, x)
    iteration == 1 && return
    view(work.delta,:,depth+1) .= delta
    mul!(work.gram, transpose(work.delta), work.delta)
    g = Array(work.gram)
    scale = maximum(abs,g)
    (isfinite(scale) && scale > 0) || return
    # Small ridge regularisation limits extrapolation for nearly dependent
    # histories. Discard extreme extrapolations and take the WAVI update.
    d = g[1:depth,1:depth]
    d[diagind(d)] .+= 1e-12 * scale
    fac = cholesky(Symmetric(d);check=false)
    issuccess(fac) || return
    w = fac \ g[1:depth,end]
    norm(w,Inf) < 50 || return
    copyto!(work.weights,w)
    mul!(x,work.images,work.weights,-1.0,1.0)
    set_velocities!(model,x)
    return nothing
end
