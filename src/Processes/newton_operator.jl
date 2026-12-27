using WAVI.Fracture: saturation_tangent

function tangent_workspace(model)
    s = stencil_scratch!(model)
    h = s.dudx
    (; partials=similar(h,size(h)...,4), tangent=similar(h,size(h)...,9),
       corner_strain=similar(s.shear_c), dg=similar(h), dxy=similar(h),
       dxx=similar(h), dyy=similar(h), dHeta=similar(h), ddrag=similar(h))
end

@kernel function _fracture_tangent!(C, mask, gf, history, ex, ey, gamma, B, weights, H, scale, beta)
    i,j = @index(Global,NTuple)
    @inbounds if mask[i,j] && gf[i,j] == 0 && history[i,j] >= 0.5
        avg = 0.
        for k in 1:size(B,3)
            avg += weights[k]*B[i,j,k]
        end
        d = saturation_tangent(ex[i,j],ey[i,j],gamma[i,j],scale*H[i,j],1/avg^3,beta)
        for k in 1:9
            C[i,j,k] = d[k]
        end
    end
end

function prepare_tangent!(w,model)
    s, f, p = stencil_scratch!(model), model.fracture, model.params
    gh, g = model.fields.gh, model.fields.g3d
    scale = p.density_ice*p.g*(1-p.density_ice/p.density_ocean)/4
    launch!(_fracture_tangent!, w.tangent,gh.mask,gh.grounded_fraction,f.state.history,
            s.dudx,s.dvdy,s.shear_h,g.glen_b,g.quadrature_weights,gh.h,scale,f.beta;
            ndrange=size(gh.h))
end

# Add the derivative missing from the frozen-coefficient WAVI operator.
# At fractured cells the full tangent replaces the centred Glen term.
# Corner shear uses the derivative of the original corner viscosity plus
# the transpose-interpolated derivative of the centred stress correction.
@kernel function _tangent_cells!(dxx,dyy,dxy,dHeta,ddrag,du,dv,dg,ex,ey,g,uh,vh,speed,
        mask,H,gf,cover,history,eta,partials,C,dxi,dyi)
    i,j = @index(Global,NTuple)
    @inbounds begin
        xx,yy,xy,coeff,drag = 0.,0.,0.,0.,0.
        if mask[i,j]
            a = (du[i+1,j]-du[i,j])*dxi
            b = (dv[i,j+1]-dv[i,j])*dyi
            c = dg[i,j]
            x,y,z = ex[i,j],ey[i,j],g[i,j]
            q = (2x+y)*a + (x+2y)*b + 0.5z*c
            U = speed[i,j]
            dU = U == 0 ? 0. : 0.5*((du[i+1,j]+du[i,j])*uh[i,j]+
                                     (dv[i,j+1]+dv[i,j])*vh[i,j])/U
            drag = partials[i,j,3]*q + partials[i,j,4]*dU
            floating = gf[i,j] == 0
            h = H[i,j]*(floating ? cover[i,j] : 1.)
            coeff = h*(partials[i,j,1]*q + partials[i,j,2]*dU)
            if floating && history[i,j] >= 0.5
                e = eta[i,j]
                xx = h*(C[i,j,1]*a+C[i,j,2]*b+C[i,j,3]*c-2e*(2a+b))
                yy = h*(C[i,j,4]*a+C[i,j,5]*b+C[i,j,6]*c-2e*(a+2b))
                xy = h*(C[i,j,7]*a+C[i,j,8]*b+C[i,j,9]*c-e*c) - coeff*z
            else
                xx = 2coeff*(2x+y)
                yy = 2coeff*(x+2y)
            end
        end
        dxx[i,j],dyy[i,j],dxy[i,j],dHeta[i,j],ddrag[i,j] = xx,yy,xy,coeff,drag
    end
end

@kernel function _tangent_corner!(corner, base, dxy, dHeta, mask)
    i,j = @index(Global,NTuple)
    @inbounds begin
        a = dxy[i,j]+dxy[i+1,j]+dxy[i,j+1]+dxy[i+1,j+1]
        b = dHeta[i,j]+dHeta[i+1,j]+dHeta[i,j+1]+dHeta[i+1,j+1]
        corner[i,j] = mask[i,j] ? 0.25*(a+b*base[i,j]) : 0.
    end
end

@kernel function _tangent_force!(out, indices, normal, corner, ddrag, face, frac,
                                averaged_frac, den, dxi, dyi, along_x)
    i,j = @index(Global,NTuple)
    @inbounds begin
        k = indices[i,j]
        if k != 0
            a, b = along_x ? (i-1,j) : (i,j-1)
            nx,ny = size(normal)
            left, right = a > 0 && b > 0, i <= nx && j <= ny
            d = (right ? normal[i,j] : 0.) - (left ? normal[a,b] : 0.)
            fr = 0.5*((right ? ddrag[i,j] : 0.) + (left ? ddrag[a,b] : 0.))/den[i,j]
            if averaged_frac[i,j] > 0
                fr *= frac[i,j]/averaged_frac[i,j]
            end
            l = i>1 && j>1 && i<=nx && j<=ny ? corner[i-1,j-1] : 0.
            r = a>0 && b>0 && a<nx && b<ny ? corner[a,b] : 0.
            out[k] += (along_x ? d*dxi+(r-l)*dyi : d*dyi+(r-l)*dxi) - fr*face[i,j]
        end
    end
end

function newton_jvp!(out,dir,model,w)
    s, st = stencil_scratch!(model), model.fracture.state
    gh,gu,gv,gc = model.fields.gh,model.fields.gu,model.fields.gv,model.fields.gc
    apply_momentum_op!(out,dir,s,gh,gu,gv,gc)
    u,v = s.u_crop,s.v_crop
    fill!(u,0.)
    fill!(v,0.)
    iu,iv = 1:gu.ni,gu.ni+1:gu.ni+gv.ni
    launch!(_scatter!,u,view(dir,iu),s.gu_inner_indices;ndrange=gu.ni)
    launch!(_scatter!,v,view(dir,iv),s.gv_inner_indices;ndrange=gv.ni)
    launch!(_diff_y_staggered!,s.dudy_c,u,s.dy_inv;ndrange=size(s.dudy_c))
    launch!(_diff_x_staggered!,s.dvdx_c,v,s.dx_inv;ndrange=size(s.dvdx_c))
    @. s.shear_c = ifelse(gc.mask,s.dudy_c+s.dvdx_c,0.)
    launch!(_avg_xyT!,w.dg,s.shear_c;ndrange=size(gh.h))
    launch!(_tangent_cells!,w.dxx,w.dyy,w.dxy,w.dHeta,w.ddrag,u,v,w.dg,s.dudx,
            s.dvdy,s.shear_h,s.u_h,s.v_h,gh.av_speed,gh.mask,gh.h,gh.grounded_fraction,
            st.cover,st.history,gh.ηav,w.partials,w.tangent,s.dx_inv,s.dy_inv;ndrange=size(gh.h))
    launch!(_tangent_corner!,s.shear_c,w.corner_strain,w.dxy,w.dHeta,gc.mask;ndrange=size(gc.mask))
    launch!(_tangent_force!,view(out,iu),s.gu_inner_index_map,w.dxx,s.shear_c,w.ddrag,
            gu.u,gu.grounded_fraction,s.ipolgfu,s.denu,s.dx_inv,s.dy_inv,true;ndrange=size(gu.u))
    launch!(_tangent_force!,view(out,iv),s.gv_inner_index_map,w.dyy,s.shear_c,w.ddrag,
            gv.v,gv.grounded_fraction,s.ipolgfv,s.denv,s.dx_inv,s.dy_inv,false;ndrange=size(gv.v))
    return out
end

function newton_residual!(r,x,model,w; warm_start=false)
    set_velocities!(model,x)
    newton_fields!(model,w; warm_start)
    rhs = get_rhs(model)
    get_resid!(r,x,get_op(model),rhs)
    return norm(r),norm(rhs)
end
