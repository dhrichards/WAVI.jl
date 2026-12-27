# Eliminate WAVI's local n=3 column equations at fixed velocity. Lagging
# eta or beta across trial steps would make the residual path dependent.
# Q = shelf strain invariant squared plus its regularisation.
@inline function _column_viscosity(Q, tau, zeta, B)
    c = (B/2)^3
    a = (zeta*tau/2)^2
    # Newton from an upper bound on Q*eta^3 + a*eta = c.
    eta = min(cbrt(c/Q), a == 0 ? Inf : c/a)
    for _ in 1:7
        u = Q*eta^2
        step = ((u+a)*eta-c)/(3u+a)
        eta -= step
        abs(step) < 2.e-15*eta && break
    end
    invder = -eta/(3Q*eta^2+a)
    return eta, invder*eta^2, invder*(zeta^2*tau/2)
end

# At the bed solve b + F2(tau,Q)*tau = U for b, tau = beta(b)*b.
# Return derivatives of averaged viscosity and effective drag with
# respect to Q and depth-averaged speed U, with bed speed eliminated.
@kernel function _equilibrate_columns!(partials, eta, etaav, bed, drag, beta, stress,
        B, zeta, weight, H, speed, strain, coeff, gf, mask, reg, exponent, epsb, warm_start)
    i,j = @index(Global,NTuple)
    @inbounds if mask[i,j]
        C = coeff[i,j]*gf[i,j]
        U = speed[i,j]
        Q = strain[i,j]^2 + reg^2
        h = H[i,j]
        # A warm start changes only the initial guess. Keep the bracket,
        # convergence test and derivatives of the original column solve.
        b = U
        if warm_start && C != 0
            prior = bed[i,j]
            if isfinite(prior) && 0 < prior < U
                b = prior
            end
        end
        lo, hi = 0., U
        ok = false
        for _ in 1:40
            w = b*b + epsb^2
            mu = C*w^(exponent/2)
            mu_b = mu*exponent*b/w
            tau = mu*b
            tau_b = mu + b*mu_b
            f, fq, ft, avg, eq, et = 0., 0., 0., 0., 0., 0.
            for k in 1:size(B,3)
                e, deq, det = _column_viscosity(Q,tau,zeta[k],B[i,j,k])
                eta[i,j,k] = e
                wk = weight[k]
                avg += wk*e
                eq += wk*deq
                et += wk*det
                fpart = wk*h*zeta[k]^2/e
                f += fpart
                fq -= fpart*(deq/e)
                ft -= fpart*(det/e)
            end
            r = b + f*tau - U
            slope = 1 + (f+tau*ft)*tau_b
            if abs(r) <= 8e-14*max(U,epsb)
                bU, bQ = 1/slope, -tau*fq/slope
                # beta_eff = mu/(1+mu*f)
                denom = (1+mu*f)^2
                mb = (mu_b - mu^2*ft*tau_b)/denom
                partials[i,j,1] = eq + et*tau_b*bQ
                partials[i,j,2] = et*tau_b*bU
                partials[i,j,3] = mb*bQ - mu^2*fq/denom
                partials[i,j,4] = mb*bU
                bed[i,j], beta[i,j], stress[i,j] = b, mu, tau
                drag[i,j], etaav[i,j] = C, avg
                ok = true
                break
            end
            if r > 0
                hi = b
            else
                lo = b
            end
            next = b - r/slope
            b = lo < next < hi ? next : 0.5*(lo+hi)
        end
        if !ok
            etaav[i,j] = NaN
        end
    end
end

function newton_fields!(model,work; warm_start=false)
    gh, g = model.fields.gh, model.fields.g3d
    sl = model.sliding_law
    update_shelf_strain_rate!(model)
    copyto!(work.corner_strain,stencil_scratch!(model).shear_c)
    update_av_speed!(model)
    launch!(_equilibrate_columns!,work.partials,g.η,gh.ηav,gh.bed_speed,gh.drag_coefficient,
        gh.β,gh.τbed,g.glen_b,g.ζ,g.quadrature_weights,gh.h,gh.av_speed,gh.shelf_strain_rate,
        sl.drag_coefficient,gh.grounded_fraction,gh.mask,model.params.glen_reg_strain_rate,
        1/sl.weertman_m-1,sl.reg_speed,warm_start; ndrange=size(gh.h))
    update_quadrature_falpha!(model)
    update_βeff!(model)
    update_βeff_on_uv_grids!(model)
    update_rheological_operators!(model)
    return nothing
end
