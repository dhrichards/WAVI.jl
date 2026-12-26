# Conservative transport of cH with native WAVI face thickness and upwind
# cover. In the material equation for c the discrete c div(u) cancels the
# uniform-cover contribution exactly. Use the same upwind stencil for a
# bounded fracture-history tracer. Only its threshold enters momentum.
@kernel function _cover_tendency!(dhdt, next_cover, next_history, invalid,
                                 cover, history, opening, h, bed, mask, fixed, gf,
                                 accumulation, melt, u, v, hu, hv, umask, vmask,
                                 dx_inv, dy_inv, dt, density_ratio, sea)
    i, j = @index(Global, NTuple)
    @inbounds begin
        c = cover[i,j]
        m = history[i,j]
        next_cover[i,j] = c
        next_history[i,j] = m
        invalid[i,j] = false
        if mask[i,j] && !fixed[i,j]
            nx, ny = size(h)
            il = i > 1 && mask[i-1,j] ? i-1 : i
            ir = i < nx && mask[i+1,j] ? i+1 : i
            jb = j > 1 && mask[i,j-1] ? j-1 : j
            jt = j < ny && mask[i,j+1] ? j+1 : j
            ul = umask[i,j]   ? u[i,j]   : 0.0
            ur = umask[i+1,j] ? u[i+1,j] : 0.0
            vb = vmask[i,j]   ? v[i,j]   : 0.0
            vt = vmask[i,j+1] ? v[i,j+1] : 0.0
            wl = max(ul, 0.0) * dx_inv
            wr = max(-ur, 0.0) * dx_inv
            wb = max(vb, 0.0) * dy_inv
            wt = max(-vt, 0.0) * dy_inv
            adv_c = wl * (cover[il,j] - c) + wr * (cover[ir,j] - c) +
                    wb * (cover[i,jb] - c) + wt * (cover[i,jt] - c)
            adv_m = wl * (history[il,j] - m) + wr * (history[ir,j] - m) +
                    wb * (history[i,jb] - m) + wt * (history[i,jt] - m)
            ql = hu[i,j] * ul * (ul > 0 ? cover[il,j] : c)
            qr = hu[i+1,j] * ur * (ur < 0 ? cover[ir,j] : c)
            qb = hv[i,j] * vb * (vb > 0 ? cover[i,jb] : c)
            qt = hv[i,j+1] * vt * (vt < 0 ? cover[i,jt] : c)
            dvol = c * (accumulation[i,j] - melt[i,j]) -
                   (qr - ql) * dx_inv - (qt - qb) * dy_inv
            vol = c * h[i,j] + dt * dvol
            raw = min(1.0, c + dt * (adv_c - c * opening[i,j]))
            # Spreading closes gaps at fixed volume before artificial
            # grounding. A full cell may subsequently reground as usual.
            depth = max(sea - bed[i,j], 1e-8)
            floor_c = min(1.0, density_ratio * vol / depth)
            cn = gf[i,j] > 0 ? 1.0 : max(raw, floor_c)
            cn = cn > 1 - 1e-13 ? 1.0 : cn
            invalid[i,j] = !(raw > 0 && vol > 0 && isfinite(vol) &&
                             dt * opening[i,j] <= 0.45 &&
                             dt * (wl + wr + wb + wt) <= 1.0)
            next_cover[i,j] = cn
            next_history[i,j] = clamp(m + dt * adv_m, 0.0, 1.0)
            # Rearranged from H' = (cH + dt*dvol)/c' to retain the
            # original full-cover thickness tendency without cancellation.
            dhdt[i,j] = (dvol - h[i,j] * ((cn - c)/dt)) / cn
        elseif mask[i,j]
            dhdt[i,j] = 0.0
        end
    end
end

function update_dhdt!(model::AbstractModel, f::SaturationFracture)
    gh, gu, gv = model.fields.gh, model.fields.gu, model.fields.gv
    p, grid, st = model.params, model.grid, f.state
    launch!(_cover_tendency!, gh.dhdt, st.next_cover, st.next_history, st.invalid,
            st.cover, st.history, st.opening_rate, gh.h, gh.b, gh.mask, gh.h_isfixed,
            gh.grounded_fraction, gh.accumulation, gh.basal_melt,
            gu.u, gv.v, gu.h, gv.h, gu.mask, gv.mask, inv(grid.dx), inv(grid.dy),
            p.dt, p.density_ice / p.density_ocean, p.sea_level_wrt_geoid;
            ndrange=size(gh.h))
    return model
end
