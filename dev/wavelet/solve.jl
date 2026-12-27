function solve_velocity!(m,w,c,s;comm=nothing,it,omega=1.2,host=false,goal,limit=72,
                   update,max_steps=20,nonmono=false,patchfactor=1.,patchlimit=40,verbose=false,boxes=nothing,
                   reference=nothing,initialshift=nothing)
    g=w.d.m
    d=w.d
    m===d.host || error("Workspace and model do not match")
    m.solver_params.super_implicitness==0 || error("Diagnostic velocity only")
    ref=copy(P.get_start_guess(m))
    x=copy(ref)
    r=similar(x)
    z=similar(x)
    step=similar(x)
    trial=similar(x)
    source=isnothing(reference) ? ref : PN.checked_reference(reference,ref)
    opening=any(>=(.5),m.fracture.state.history)
    tol=m.solver_params.tol_picard
    shift=isnothing(initialshift) ? (opening ? 1.e-5 : 1.e-8) : initialshift
    boxes=isnothing(boxes) ? (opening ? AP.auto_boxes(m) : []) : boxes
    h=(;device=d)
    patches=Any[]
    count=0;nk=0;nf=0;local_n=0;linear_s=0.;build_s=0.;patch_s=0.;tests=0
    history=Float64[]
    try
        AP.sync_device!(m,d)
        fill!(g.fields.gh.bed_speed,0.)
        nr,nb=AP.evaluate!(r,x,m,h)
        corners=PN.OpeningCorner[]
        if opening
            AP.copy_drag!(m,d)
            copyto!(m.fracture.state.Rxx,g.fracture.state.Rxx)
            copyto!(m.fracture.state.Ryy,g.fracture.state.Ryy)
            corners=PN.opening_corners(m,r;include_straight=true)
            PN.project_trial!(m,x,corners)
            nr,nb=AP.evaluate!(r,x,m,h)
        end
        push!(history,nr/nb)
        PN.patches!(patches,m,boxes)
        for i=1:max_steps
            nr<tol*nb && break
            isfinite(nr) && isfinite(nb) && nb>0 || error("Invalid residual")
            accepted=false
            for attempt=1:4
                t=time_ns()
                P.prepare_tangent!(d.w,g)
                op=P.get_op(g)
                w.diag.=abs.(W.get_op_diag(g,op))
                prepare_faces!(w.geo,d,w.diag,shift)
                fr=front_rows(m,corners)
                # The direction always uses the current Newton tangent. Only the
                # preconditioner is lagged within a single solve.
                if (i-1)%update==0 || attempt>1
                    assemble!(c,g,w.diag,shift)
                    if hasproperty(c,:target)
                        host && error("Enriched system requires nonsymmetric cuDSS")
                        put_shelf!(c,m,x,r,nb,Array(w.diag),shift)
                    end
                    factor!(c,host)
                    update_smoother!(s,op,shift)
                    nf+=1
                end
                CUDA.synchronize()
                build_s+=(time_ns()-t)*1.e-9
                t=time_ns()
                eta=max(goal,min(.30,.4*tol*nb/nr))
                k,lin=direction!(w,c,s,fr,r,eta,it,omega,host,limit)
                nk+=k
                copyto!(step,w.step)
                linear_s+=(time_ns()-t)*1.e-9
                if verbose
                    println("step ",i," trial ",attempt," rel ",nr/nb," k ",k," lin ",lin," max ",maximum(abs,step)," shift ",shift," linear ",linear_s);flush(stdout)
                end
                if isfinite(lin) && lin<.98 && maximum(abs,step)<400.
                    alpha=1.
                    for ls in 0:10
                        @. z=x+alpha*step
                        PN.project_trial!(m,z,corners)
                        tr,tb=AP.evaluate!(trial,z,m,h)
                        tests+=1
                        if isfinite(tr) && isfinite(tb) && tb>0 &&
                            (tr<nr || tr<tol*tb || ((nonmono || !isempty(patches)) && tr<.15*tb))
                            x.=z
                            r.=trial
                            nr,nb=tr,tb
                            count+=1
                            accepted=true
                            break
                        end
                        alpha*=.5
                    end
                    accepted && break
                    nr,nb=AP.evaluate!(r,x,m,h)
                end
                shift*=10.
            end
            accepted || break
            opening && (shift=max(1.e-7,.1*shift))
            if !isempty(patches) && nr>=tol*nb
                t=time_ns()
                n,_,_=AP.corrections!(patches,comm,m,x,r,nb,min(patchlimit,i==1 ? 22 : (i==2 ? 20 : 40)),
                    patchfactor*(i==1 ? 1.e-6 : (i==2 ? 1.e-7 : .2*tol)))
                local_n+=n
                if n>0
                    PN.project_trial!(m,x,corners)
                    nr,nb=AP.evaluate!(r,x,m,h)
                end
                patch_s+=(time_ns()-t)*1.e-9
            end
            push!(history,nr/nb)
        end
        AP.copy_drag!(m,d)
        nm,drift=nr<tol*nb ? PN.anchor_motion!(x,source,m) : (0,0.)
        nr,nb=P.newton_residual!(r,x,m,w.cpu)
        stats=PN.front_stats(corners,m,nm,drift)
        ok=isfinite(nr) && isfinite(nb) && nb>0 && nr<tol*nb
        if !ok
            verbose && println("nonconvergence ",nr/nb," ",history)
            throw(P.SaturationConvergenceError(1,count,nr/nb))
        end
        P.set_residual!(m,r)
        (;ok,relative=nr/nb,updates=count,factors=nf,krylov=nk,linear_s,build_s,patch_s,local_n,tests,front=stats,history)
    catch
        P.newton_residual!(r,ref,m,w.cpu)
        rethrow()
    finally
        for p in patches
            P.release_direct!(p.w.direct.solver)
        end
        AP.reset_workers!(comm,patches)
    end
end
