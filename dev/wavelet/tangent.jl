# Matrix-free tangent on packed free faces, cells and active shear corners.
# Cache connectivity only. No basin Jacobian and no derivative approximation.
function geometry(m)
    f=m.fields
    u=Int32.(U.stencil_scratch!(m).gu_inner_index_map)
    v=Int32.(U.stencil_scratch!(m).gv_inner_index_map)
    v[v.>0].+=Int32(f.gu.ni)
    hi=findall(f.gh.mask);ci=findall(f.gc.mask)
    h=zeros(Int32,size(f.gh.mask));h[hi].=1:length(hi)
    c=zeros(Int32,size(f.gc.mask));c[ci].=1:length(ci)
    at(A,i,j)=checkbounds(Bool,A,i,j) ? A[i,j] : Int32(0)
    hh=zeros(Int32,length(hi),8)
    for (l,q) in enumerate(hi)
        i,j=Tuple(q)
        hh[l,:].=(u[i,j],u[i+1,j],v[i,j],v[i,j+1],at(c,i-1,j-1),at(c,i,j-1),at(c,i-1,j),at(c,i,j))
    end
    cc=zeros(Int32,length(ci),8)
    for (l,q) in enumerate(ci)
        i,j=Tuple(q)
        cc[l,:].=(u[i+1,j],u[i+1,j+1],v[i,j+1],v[i+1,j+1],h[i,j],h[i+1,j],h[i,j+1],h[i+1,j+1])
    end
    !isempty(ci) && minimum(view(cc,:,5:8))>0 || error("Expected active interior shear corners")
    face=zeros(Int32,f.gu.ni+f.gv.ni,5)
    for (isx,A) in ((true,u),(false,v))
        for q in CartesianIndices(A)
            i,j=Tuple(q)
            k=A[q]
            iszero(k) && continue
            a,b=isx ? (i-1,j) : (i,j-1)
            face[k,:].=(at(h,a,b),at(h,i,j),at(c,i-1,j-1),at(c,a,b),LinearIndices(A)[q])
        end
    end
    nh,nc,n=size(hh,1),size(cc,1),size(face,1)
    (;hh=CuArray(hh),cc=CuArray(cc),face=CuArray(face),nu=Int32(f.gu.ni),
     hi=CuArray(Int32.(findall(vec(f.gh.mask)))),ci=CuArray(Int32.(findall(vec(f.gc.mask)))),
     strain=CUDA.zeros(Float64,nc),shear=CUDA.zeros(Float64,nc),a=CUDA.zeros(Float64,nh,5),
     drag=CUDA.zeros(Float64,n,2),dx=1/m.grid.dx,dy=1/m.grid.dy)
end
@inline val(x,i)=i==0 ? 0. : (@inbounds x[i])
@inline val(x,i,j)=i==0 ? 0. : (@inbounds x[i,j])

function shear_rate!(r,x,cc,dx,dy)
    l=tid()
    @inbounds if l<=length(r)
        r[l]=(val(x,cc[l,2])-val(x,cc[l,1]))*dy+(val(x,cc[l,4])-val(x,cc[l,3]))*dx
    end
    return
end

function cell_response!(a,x,r,hh,hi,dx,dy,ex,ey,g,uh,vh,speed,H,gf,cover,history,eta,partials,C)
    l=tid()
    @inbounds if l<=length(hi)
        k=hi[l]
        u0,u1=val(x,hh[l,1]),val(x,hh[l,2])
        v0,v1=val(x,hh[l,3]),val(x,hh[l,4])
        sx,sy=(u1-u0)*dx,(v1-v0)*dy
        sg=.25*(val(r,hh[l,5])+val(r,hh[l,6])+val(r,hh[l,7])+val(r,hh[l,8]))
        tx=2ex[k]+ey[k]
        ty=ex[k]+2ey[k]
        q=tx*sx+ty*sy+.5*g[k]*sg
        du=speed[k]==0 ? 0. : .5*((u1+u0)*uh[k]+(v1+v0)*vh[k])/speed[k]
        h=H[k]*(gf[k]==0 ? cover[k] : 1.)
        e=h*eta[k]
        dh=h*(partials[k,1]*q+partials[k,2]*du)
        a[l,4]=dh
        a[l,5]=partials[k,3]*q+partials[k,4]*du
        if gf[k]==0 && history[k]>=.5
            a[l,1]=h*(C[k,1]*sx+C[k,2]*sy+C[k,3]*sg)
            a[l,2]=h*(C[k,4]*sx+C[k,5]*sy+C[k,6]*sg)
            a[l,3]=h*(C[k,7]*sx+C[k,8]*sy+C[k,9]*sg)-e*sg-dh*g[k]
        else
            a[l,1]=2*(e*(2sx+sy)+dh*tx)
            a[l,2]=2*(e*(sx+2sy)+dh*ty)
            a[l,3]=0.
        end
    end
    return
end

function shear_stress!(out,a,r,cc,ci,Dc,base)
    l=tid()
    @inbounds if l<=length(ci)
        k=ci[l]
        i,j,p,q=cc[l,5],cc[l,6],cc[l,7],cc[l,8]
        out[l]=-Dc[k]*r[l]+.25*(a[i,3]+a[j,3]+a[p,3]+a[q,3]+base[k]*(a[i,4]+a[j,4]+a[p,4]+a[q,4]))
    end
    return
end

function face_coeffs!(drag,face,diag,shift,off,db,u,gf,avg,den,n)
    l=tid()
    @inbounds if l<=n
        j=off+l
        k=face[j,5]
        drag[j,1]=db[k]-shift*diag[j]
        drag[j,2]=-.5*u[k]/den[k]*(avg[k]>0 ? gf[k]/avg[k] : 1.)
    end
    return
end

function face_product!(out,x,a,shear,face,drag,dx,dy,nu)
    l=tid()
    @inbounds if l<=length(out)
        i,j=face[l,1],face[l,2]
        z=l<=nu ? 1 : 2
        dn=val(a,j,z)-val(a,i,z)
        ds=val(shear,face[l,4])-val(shear,face[l,3])
        db=(val(a,i,5)+val(a,j,5))*drag[l,2]
        out[l]=(l<=nu ? dx*dn+dy*ds : dy*dn+dx*ds)+db+drag[l,1]*x[l]
    end
    return
end

function prepare_faces!(t,d,diag,shift)
    m=d.m
    s=U.stencil_scratch!(m)
    for (f,off,u,avg,den) in ((m.fields.gu,0,m.fields.gu.u,s.ipolgfu,s.denu),
                             (m.fields.gv,t.nu,m.fields.gv.v,s.ipolgfv,s.denv))
        @cuda threads=256 blocks=cld(f.ni,256) face_coeffs!(t.drag,t.face,diag,shift,Int32(off),f.dnegβeff[].diag,u,f.grounded_fraction,avg,den,Int32(f.ni))
    end
    nothing
end
function fused!(out,x,t,d)
    m=d.m
    h=m.fields.gh
    s=U.stencil_scratch!(m)
    st=m.fracture.state
    nc,nh=length(t.ci),length(t.hi)
    @cuda threads=256 blocks=cld(nc,256) shear_rate!(t.strain,x,t.cc,t.dx,t.dy)
    @cuda threads=256 blocks=cld(nh,256) cell_response!(t.a,x,t.strain,t.hh,t.hi,t.dx,t.dy,
        s.dudx,s.dvdy,s.shear_h,s.u_h,s.v_h,h.av_speed,h.h,h.grounded_fraction,st.cover,st.history,
        h.ηav,reshape(d.w.partials,:,4),reshape(d.w.tangent,:,9))
    @cuda threads=256 blocks=cld(nc,256) shear_stress!(t.shear,t.a,t.strain,t.cc,t.ci,
        m.fields.gc.dneghηav[].diag,d.w.corner_strain)
    @cuda threads=256 blocks=cld(length(x),256) face_product!(out,x,t.a,t.shear,t.face,t.drag,t.dx,t.dy,t.nu)
    out
end
