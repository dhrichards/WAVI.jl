# Shared local CPU and GPU path. WAVI's scalar-viscosity wavelet operator
# preconditions the iteration. The residual uses the full membrane tensor.
using WAVI.Fracture: tensile_stress, saturation_response

include("saturation_mixing.jl")
include("newton_columns.jl")
include("newton_operator.jl")
include("newton_direct.jl")
include("newton_krylov.jl")

update_membrane!(hη, model, ::AbstractFracture) = nothing
add_membrane_rhs!(rhs, model, ::AbstractFracture) = nothing

struct SaturationConvergenceError <: Exception
    pass::Int
    iterations::Int
    residual::Float64
end

function Base.showerror(io::IO, e::SaturationConvergenceError)
    print(io, "Unconverged saturation solve on pass ", e.pass, " after ",
          e.iterations, " iterations, residual ", e.residual)
end

function solve_momentum!(model, f::SaturationFracture)
    model.params.glen_n == 3 || throw(ArgumentError("SaturationFracture requires glen_n = 3"))
    direct = f.solver in (:direct, :pardiso)
    newton = f.solver === :newton || direct
    if newton
        model.sliding_law isa WeertmanSlidingLaw || throw(ArgumentError("Newton requires Weertman sliding"))
        model.basal_hydrology isa NoHydrology || throw(ArgumentError("Newton requires NoHydrology"))
        model.thermo_dynamics isa NoThermoDynamics || throw(ArgumentError("Newton requires NoThermoDynamics"))
        model.sliding_law.reg_speed > 0 && model.params.glen_reg_strain_rate > 0 ||
            throw(ArgumentError("Newton requires positive Glen and sliding regularisations"))
        direct || update_preconditioner!(model)
    end
    work = direct ? direct_workspace(model) : newton ? newton_workspace(model) : nothing
    try
        return saturation_passes!(model,f,work)
    finally
        direct && release_direct!(work.direct.solver)
    end
end

function saturation_passes!(model,f,work)
    st = f.state
    gh = model.fields.gh
    newton = !isnothing(work)
    mixing = nothing
    # Only promote intact cells after convergence. Never activate on a
    # transient high stress in a Picard iteration. Each pass adds >= 1 cell.
    for pass in 1:(length(gh.h) + 1)
        if !newton && mixing === nothing && f.anderson_depth > 0 && maximum(st.history) >= 0.5
            mixing = saturation_workspace(model, f.anderson_depth)
        end
        converged, residual, iters = newton ? newton_solve!(model,work) : picard_solve!(model,mixing)
        if !converged || !isfinite(residual)
            throw(SaturationConvergenceError(pass, iters, residual))
        end
        strength = f.strength
        # Grounded ice fractures by the same criterion but stays on Glen's law
        # without opening. The flag travels with the ice, so the saturation law
        # applies once it floats.
        @. st.invalid = gh.mask & (st.history < 0.5) & (st.driving_stress > strength)
        n = count(st.invalid)
        @debug "Saturation equilibration" pass iters residual n
        n == 0 && return model
        @. st.history = ifelse(st.invalid, 1.0, st.history)
    end
    error("Fracture activation failed to terminate")
end

@kernel function _membrane_response!(hη, Rxx, Ryy, Rxy, opening, branch, tension,
                                     dxx, dyy, dxy, history, cover, h, mask, gf, η,
                                     exx, eyy, gamma, glen_b, weights, scale, beta, nu)
    i, j = @index(Global, NTuple)
    @inbounds begin
        ice = mask[i,j]
        shelf = ice && gf[i,j] == 0
        x, y, g = exx[i,j], eyy[i,j], gamma[i,j]
        viscosity = ice ? η[i,j] : 0.0
        gx = 2 * viscosity * (2x + y)
        gy = 2 * viscosity * (x + 2y)
        gs = viscosity * g
        xx, yy, xy = gx, gy, gs
        rate, mode = 0.0, 0
        H = ice ? h[i,j] : 0.0
        tf = H * scale
        c = shelf ? cover[i,j] : 1.0
        if shelf && history[i,j] >= 0.5
            # Floating Glen ice has depth-independent membrane strain.
            # Average B over sigma before recovering A = B^-3.
            B = 0.0
            for k in 1:size(glen_b, 3)
                B += weights[k] * glen_b[i,j,k]
            end
            xx, yy, xy, rate, mode = saturation_response(x, y, g, tf, 1 / B^3, beta)
        end
        Rxx[i,j], Ryy[i,j], Rxy[i,j] = xx, yy, xy
        opening[i,j] = rate
        branch[i,j] = mode
        radius = sqrt((0.5 * (xx - yy))^2 + xy^2)
        tension[i,j] = tensile_stress(0.5 * (xx + yy), radius, nu)

        # Baseline operator contains c H R_Glen. Subtract the change in
        # free-shelf pressure too, so the traction is c H (R - 2 Tf I).
        hη[i,j] = ice ? c * hη[i,j] : 0.0
        pressure = 2 * tf * (c - 1)
        dxx[i,j] = H * (c * (xx - gx) - pressure)
        dyy[i,j] = H * (c * (yy - gy) - pressure)
        dxy[i,j] = H * c * (xy - gs)
    end
end

function update_membrane!(hη, model, f::SaturationFracture)
    st = f.state
    gh, g3d = model.fields.gh, model.fields.g3d
    s = stencil_scratch!(model)
    p = model.params
    scale = p.density_ice * p.g * (1 - p.density_ice / p.density_ocean) / 4
    launch!(_membrane_response!, hη, st.Rxx, st.Ryy, st.Rxy, st.opening_rate, st.branch,
            st.driving_stress, st.dxx, st.dyy, st.dxy, st.history, st.cover, gh.h,
            gh.mask, gh.grounded_fraction, gh.ηav, s.dudx, s.dvdy, s.shear_h,
            g3d.glen_b, g3d.quadrature_weights, scale, f.beta, f.nu; ndrange=size(gh.h))
    return nothing
end

function add_membrane_rhs!(rhs, model, f::SaturationFracture)
    s, st = stencil_scratch!(model), f.state
    gu, gv, gc = model.fields.gu, model.fields.gv, model.fields.gc
    # D^T maps a stress correction to minus its divergence, including the
    # traction at free edges. Shear interpolation is the transpose of the
    # one in update_shelf_strain_rate!, so discrete work is preserved.
    launch!(_avg_xy!, s.shear_c, st.dxy; ndrange=size(s.shear_c))
    launch!(_apply_mask!, s.shear_c, gc.mask; ndrange=size(s.shear_c))
    launch!(_diff_xT!, s.tmpu, st.dxx, s.dx_inv; ndrange=size(gu.u))
    launch!(_diff_yT!, s.tmpv, st.dyy, s.dy_inv; ndrange=size(gv.v))
    launch!(_diff_yT_staggered!, s.u_crop, s.shear_c, s.dy_inv; ndrange=size(gu.u))
    launch!(_diff_xT_staggered!, s.v_crop, s.shear_c, s.dx_inv; ndrange=size(gv.v))
    s.tmpu .+= s.u_crop
    s.tmpv .+= s.v_crop
    launch!(_gather!, s.tmpui, s.tmpu, s.gu_inner_indices; ndrange=gu.ni)
    launch!(_gather!, s.tmpvi, s.tmpv, s.gv_inner_indices; ndrange=gv.ni)
    view(rhs, 1:gu.ni) .+= s.tmpui
    view(rhs, gu.ni+1:gu.ni+gv.ni) .+= s.tmpvi
    return nothing
end

include("saturation_transport.jl")
