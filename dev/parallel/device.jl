"""
Allocate a CUDA mirror for an existing PatchNewton CPU model. Load CUDA
before this call. The CPU model, grid, masks and material parameters must
stay the same. Refresh geometry and prescribed velocities on the CPU.
"""
function device_cache(m)
    n = WAVI.Models.Model(m.grid,m.fields,m.params,m.solver_params,GPUSpec(),
        m.shelf_melt_rate,m.surface_mass_balance,m.fracture,m.sliding_law,
        m.basal_hydrology,m.thermo_dynamics,m.verbose)
    g = WAVI.Models.restore_pickup_architecture!(n)
    w = P.tangent_workspace(g)
    x = P.get_start_guess(g)
    (; host=m,m=g,w=(;w...,x=similar(x),step=similar(x),w=similar(x)))
end

function sync_device!(m,d)
    d.host === m || error("Use one device mirror per CPU model")
    g = d.m
    for name in (:gh,:gu,:gv)
        src,dst = getproperty(m.fields,name),getproperty(g.fields,name)
        for a in (:h,:s,:grounded_fraction)
            copyto!(getproperty(dst,a),getproperty(src,a))
        end
    end
    copyto!(g.fields.gh.dsdh,m.fields.gh.dsdh)
    copyto!(g.fields.gu.u,m.fields.gu.u)
    copyto!(g.fields.gv.v,m.fields.gv.v)
    copyto!(g.fields.g3d.glen_b,m.fields.g3d.glen_b)
    copyto!(g.sliding_law.drag_coefficient,m.sliding_law.drag_coefficient)
    copyto!(g.fracture.state.cover,m.fracture.state.cover)
    copyto!(g.fracture.state.history,m.fracture.state.history)
end

function evaluate!(r,x,m,w)
    d = w.device
    isnothing(d) && return P.newton_residual!(r,x,m,w; warm_start=true)
    g = d.w
    copyto!(g.x,x)
    result = P.newton_residual!(g.w,g.x,d.m,g; warm_start=true)
    copyto!(r,g.w)
    P.set_velocities!(m,x)
    result
end

function tangent!(m,w)
    d = w.device
    n = isnothing(d) ? m : d.m
    P.prepare_tangent!(isnothing(d) ? w : d.w,n)
    abs.(Array(WAVI.Wavelets.get_op_diag(n,P.get_op(n))))
end

function shifted!(w,z,m,shift,diag)
    d = w.device
    isnothing(d) && return PN.shifted!(w,z,m,shift,diag)
    copyto!(w.x,z)
    copyto!(d.w.step,w.x)
    P.newton_jvp!(d.w.w,d.w.step,d.m,d.w)
    copyto!(w.w,d.w.w)
    @. w.w -= shift*diag*z
    hasproperty(w,:corners) && PN.constrain_product!(w.w,z,diag,w.corners,m)
end
# Bring only the fields consumed by WAVI's CPU sparse assembly across PCIe.
function refresh_cpu!(m,w,x)
    isnothing(w.device) && return
    g=w.device.m
    sw=w.device.w
    s=WAVI.Utilities.stencil_scratch!(m)
    t=WAVI.Utilities.stencil_scratch!(g)
    for a in (:dudx,:dvdy,:shear_h,:u_h,:v_h,:ipolgfu,:ipolgfv,:denu,:denv)
        copyto!(getproperty(s,a),getproperty(t,a))
    end
    for a in (:partials,:tangent,:corner_strain)
        copyto!(getproperty(w,a),getproperty(sw,a))
    end
    for a in (:gh,:gc,:gu,:gv)
        src=getproperty(g.fields,a)
        dst=getproperty(m.fields,a)
        op=a in (:gh,:gc) ? :dneghηav : :dnegβeff
        copyto!(getproperty(dst,op)[].diag,getproperty(src,op)[].diag)
    end
    copyto!(m.fields.gh.dimplicit[].diag,g.fields.gh.dimplicit[].diag)
    copyto!(m.fields.gh.av_speed,g.fields.gh.av_speed)
end

function copy_drag!(m,d)
    copyto!(m.fields.gu.βeff,d.m.fields.gu.βeff)
    copyto!(m.fields.gv.βeff,d.m.fields.gv.βeff)
    nothing
end
