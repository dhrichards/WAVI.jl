# Selection of a reproducible solution on a diagnostic, staggered ice mesh.
# Select the rigid motion only on the complete grid. Each local Newton
# solve also imposes the same corner kinematics on its free faces.
# All convergence tests below are on the original, unshifted WAVI equations.

# Zero normal strain requires a constant u increment along each continuous
# row of ice, and similarly v along a column. Discard any run with a fixed
# face or basal resistance. A face belongs to at most one such run.
function free_runs(H,free,drag,lengths)
    ids = zeros(Int,size(free))
    for j in axes(H,2)
        i = 1
        while i<=size(H,1)
            if !H[i,j]
                i += 1
                continue
            end
            lo = i
            while i<=size(H,1) && H[i,j]
                i += 1
            end
            if all(view(free,lo:i,j)) && all(iszero,view(drag,lo:i,j))
                push!(lengths,i-lo+1)
                ids[lo:i,j] .= length(lengths)
            end
        end
    end
    ids
end

# The sparse matrix maps shear constraints to orthonormal run coordinates.
# Applying its QR reflectors avoids a dense basin-sized nullspace basis.
function strain_projection(cm,u,v,lengths,dx,dy,change)
    n = length(lengths)
    rows,cols,values = Int[],Int[],Float64[]
    nc = 0
    for j in axes(cm,2), i in axes(cm,1)
        cm[i,j] || continue
        top,bot,left,right = u[i+1,j+1],u[i+1,j],v[i,j+1],v[i+1,j+1]
        (top|bot|left|right)==0 && continue
        nc += 1
        for (r,a) in ((top,dx),(bot,-dx),(right,dy),(left,-dy))
            r==0 && continue
            push!(rows,r)
            push!(cols,nc)
            push!(values,a/sqrt(lengths[r]))
        end
    end
    nc==0 && return n,change
    F = qr(sparse(rows,cols,values,n,nc))
    k = rank(F)
    k==n && return 0,zeros(n)
    z = F.Q' * change[F.prow]
    z[1:k] .= 0.
    drift = similar(change)
    drift[F.prow] = F.Q * z
    return n-k,drift
end

# Select the closest solution to the previous step in Euclidean velocity.
# Rebuild the small constraints after a grounding or mask change. A new
# full-domain workspace is required if free-face numbering changes.
function anchor_motion!(x,ref,m)
    gh,gu,gv,gc = m.fields.gh,m.fields.gu,m.fields.gv,m.fields.gc
    H = gh.mask
    lengths = Int[]
    u = free_runs(H,gu.mask_inner,gu.βeff,lengths)
    v = transpose(free_runs(transpose(H),transpose(gv.mask_inner),transpose(gv.βeff),lengths))
    isempty(lengths) && return 0,0.
    ids = vcat(u[gu.mask_inner],v[gv.mask_inner])
    change = zeros(length(lengths))
    for k in eachindex(ids)
        r = ids[k]
        r==0 || (change[r] += x[k]-ref[k])
    end
    scale = sqrt.(lengths)
    change ./= scale
    count,drift = strain_projection(gc.mask,u,v,lengths,m.grid.dx,m.grid.dy,change)
    count==0 && return 0,0.
    drift ./= scale
    for k in eachindex(ids)
        r = ids[k]
        r==0 || (x[k] -= drift[r])
    end
    count,maximum(abs,drift)
end

# An exposed corner has two free normals. A straight segment has only
# one, with zero sign and index for the absent normal. Opposite faces
# may be prescribed. There is no staggered shear point on the ocean side.
struct OpeningCorner
    i::Int
    j::Int
    u::Int
    v::Int
    iu::Int
    iv::Int
    a::Int
    b::Int
    ef::Float64
end

function opening_corners(m,r; include_straight=false)
    gh,gu,gv,g = m.fields.gh,m.fields.gu,m.fields.gv,m.fields.g3d
    st,s = m.fracture.state,WAVI.Utilities.stencil_scratch!(m)
    H,p = gh.mask,m.params
    dx,dy = m.grid.dx,m.grid.dy
    scale = p.density_ice*p.g*(1-p.density_ice/p.density_ocean)/4
    um,vm = s.gu_inner_index_map,s.gv_inner_index_map
    out = OpeningCorner[]
    ice(i,j) = checkbounds(Bool,H,i,j) && H[i,j]
    for j in axes(H,2), i in axes(H,1)
        H[i,j] && gh.grounded_fraction[i,j]==0 && st.history[i,j]>=.5 || continue
        a = Int(ice(i-1,j))-Int(ice(i+1,j))
        b = Int(ice(i,j-1))-Int(ice(i,j+1))
        if a*b==0
            # A straight free face can set the trace when both directions open.
            # Require interior tangential neighbours and a positive plateau slope.
            include_straight && abs(a)+abs(b)==1 && m.fracture.beta>0 || continue
            if a!=0
                ice(i,j-1) && ice(i,j+1) || continue
                u,v=um[i+(a>0),j],0
                u>0 && iszero(gu.βeff[i+(a>0),j]) || continue
                face,stress,ds=u,st.Rxx[i,j],a*dx
            else
                ice(i-1,j) && ice(i+1,j) || continue
                u,v=0,vm[i,j+(b>0)]
                v>0 && iszero(gv.βeff[i,j+(b>0)]) || continue
                v+=gu.ni
                face,stress,ds=v,st.Ryy[i,j],b*dy
            end
            tf=scale*gh.h[i,j]
            h=gh.h[i,j]*st.cover[i,j]
            h>0 && tf>0 || continue
            abs(stress-ds*r[face]/h-2tf)<=1.e-9*tf || continue
        else
            u,v = um[i+(a>0),j],vm[i,j+(b>0)]
            u>0 && v>0 || continue
            iszero(gu.βeff[i+(a>0),j]) && iszero(gv.βeff[i,j+(b>0)]) || continue
            v += gu.ni
            tf = scale*gh.h[i,j]
            h = gh.h[i,j]*st.cover[i,j]
            h>0 && tf>0 || continue
            # Verify ocean pressure on both free faces with the current loads.
            tx = st.Rxx[i,j]-a*r[u]*dx/h
            ty = st.Ryy[i,j]-b*r[v]*dy/h
            max(abs(tx-2tf),abs(ty-2tf)) <= 1.e-9*tf || continue
        end
        B = sum(k->g.quadrature_weights[k]*g.glen_b[i,j,k],axes(g.glen_b,3))
        ef = (tf/B)^3
        isfinite(ef) && ef>0 || error("Invalid floating-front strain scale")
        iu,iv = um[i+(a<0),j],vm[i,j+(b<0)]
        push!(out,OpeningCorner(i,j,u,v,iu,iv>0 ? gu.ni+iv : 0,a,b,ef))
    end
    out
end

# Equal normal rates solve both normal tractions. On the one-direction
# branch equality is compulsory: Rxx-Ryy is proportional to exx-eyy.
# Non-dimensional shear z=abs(gamma)/E, E=A*Tf^3, L=opening at f=1.
# For z>L, q is the additional opening beyond L. The creep trace is
# Y = 16/9 + (16/3)*(beta*q)^2. The remaining shear z-L-q=3Y*beta*q.
# Return one normal rate and its derivative wrt engineering shear.
@inline function corner_rate(ef,gamma,beta)
    L = WAVI.Fracture.PLATEAU_OPENING
    d = abs(gamma)/ef-L
    d<=0 && return .5*ef*(L+16/9),0.
    a = 1+(16/3)*beta
    q = d/a
    if beta>0
        q = min(q,cbrt(d/16)/beta)
        for k in 1:12
            b = 16*beta*(beta*q)^2
            correction = (q*(a+b)-d)/(a+3b)
            q -= correction
            abs(correction)<=4eps(q) && break
        end
    end
    Y = 16/9+(16/3)*(beta*q)^2
    slope = (1+(32/3)*beta^2*q)/(a+48*beta*(beta*q)^2)
    .5*ef*(L+q+Y),.5*sign(gamma)*slope
end

# An exposed corner has at most one active shear sample, diagonally opposite
# its pair of outward faces. Each entry is a derivative of gamma.
function shear_columns(m,c)
    s = WAVI.Utilities.stencil_scratch!(m)
    i,j = c.i-(c.a>0),c.j-(c.b>0)
    C = m.fields.gc.mask
    if !checkbounds(Bool,C,i,j) || !C[i,j]
        return ntuple(_->(0,0.),4)
    end
    U,V = s.gu_inner_index_map,s.gv_inner_index_map
    vi(x) = iszero(x) ? 0 : x+m.fields.gu.ni
    u,v = .25/m.grid.dy,.25/m.grid.dx
    ((Int(U[i+1,j+1]),u),(Int(U[i+1,j]),-u),
     (Int(vi(V[i+1,j+1])),v),(Int(vi(V[i,j+1])),-v))
end

function corner_shear(m,c)
    (;i,j,a,b) = c
    U,V,C = m.fields.gu.u,m.fields.gv.v,m.fields.gc.mask
    l,k = i-(a>0),j-(b>0)
    checkbounds(Bool,C,l,k) && C[l,k] || return 0.
    .25*((U[l+1,k+1]-U[l+1,k])/m.grid.dy+(V[l+1,k+1]-V[l,k+1])/m.grid.dx)
end

# For one exposed normal, only its own value is unknown in the trace.
# If the implied strain has a principal gap <= L*E the isotropic stress
# enforces exactly tr(D) = E*(16/9+L). The other branch uses the original
# row. No shear corner samples the outward face.
function straight_row(m,c)
    (;i,j,a,b) = c
    U,V,C = m.fields.gu.u,m.fields.gv.v,m.fields.gc.mask
    dx,dy=m.grid.dx,m.grid.dy
    gamma=0.
    for t in j-1:j, l in i-1:i
        if checkbounds(Bool,C,l,t) && C[l,t]
            gamma += .25*((U[l+1,t+1]-U[l+1,t])/dy+(V[l+1,t+1]-V[l,t+1])/dx)
        end
    end
    L = WAVI.Fracture.PLATEAU_OPENING
    trace = c.ef*(L+16/9)
    tang = a!=0 ? (V[i,j+1]-V[i,j])/dy : (U[i+1,j]-U[i,j])/dx
    hypot(trace-2tang,gamma)<=L*c.ef || return nothing
    s = WAVI.Utilities.stencil_scratch!(m)
    if a!=0
        t0,t1=s.gv_inner_index_map[i,j],s.gv_inner_index_map[i,j+1]
        vi(q)=q==0 ? 0 : q+m.fields.gu.ni
        return (c.u,c.iu,U[i+(a<0),j]+a*dx*(trace-tang),vi(t0),vi(t1),a*dx/dy)
    else
        t0,t1=s.gu_inner_index_map[i,j],s.gu_inner_index_map[i+1,j]
        return (c.v,c.iv,V[i,j+(b<0)]+b*dy*(trace-tang),Int(t0),Int(t1),b*dy/dx)
    end
end

function project_trial!(m,x,corners)
    isempty(corners) && return
    P.set_velocities!(m,x)
    U,V = m.fields.gu.u,m.fields.gv.v
    for c in corners
        (;i,j,a,b) = c
        if a*b==0
            row=straight_row(m,c)
            isnothing(row) || (x[row[1]]=row[3])
            continue
        end
        rate,_ = corner_rate(c.ef,corner_shear(m,c),m.fracture.beta)
        x[c.u] = U[i+(a<0),j]+a*m.grid.dx*rate
        x[c.v] = V[i,j+(b<0)]+b*m.grid.dy*rate
    end
end

function constrain_product!(out,z,scale,corners,m)
    for c in corners
        if c.a*c.b==0
            row=straight_row(m,c)
            if !isnothing(row)
                i,inner,_,t0,t1,q=row
                out[i]=scale[i]*((inner>0 ? z[inner] : 0.)+q*((t0>0 ? z[t0] : 0.)-(t1>0 ? z[t1] : 0.))-z[i])
            end
            continue
        end
        _,slope = corner_rate(c.ef,corner_shear(m,c),m.fracture.beta)
        dg = 0.
        for (k,g) in shear_columns(m,c)
            k>0 && (dg+=g*z[k])
        end
        for (i,inner,factor) in ((c.u,c.iu,c.a*m.grid.dx),(c.v,c.iv,c.b*m.grid.dy))
            out[i] = scale[i]*((inner>0 ? z[inner] : 0.)+factor*slope*dg-z[i])
        end
    end
end

# Replace only the outward direction rows. The physical residual retains every face.
function constrain_step!(A,f,scale,active,m)
    for c in active
        if c.a*c.b==0
            row=straight_row(m,c)
            if !isnothing(row)
                i,inner,_,t0,t1,q=row
                for k in nzrange(A,i)
                    A[i,rowvals(A)[k]]=0.
                end
                isnothing(f) || (f[i]=0.)
                A[i,i]=-scale[i]
                inner>0 && (A[i,inner]=scale[i])
                t0>0 && (A[i,t0]=scale[i]*q)
                t1>0 && (A[i,t1]=-scale[i]*q)
            end
            continue
        end
        _,slope = corner_rate(c.ef,corner_shear(m,c),m.fracture.beta)
        shear = shear_columns(m,c)
        for (i,inner,factor) in ((c.u,c.iu,c.a*m.grid.dx),(c.v,c.iv,c.b*m.grid.dy))
            # The Newton sparsity pattern stores the full symmetric stencil.
            for k in nzrange(A,i)
                A[i,rowvals(A)[k]]=0.
            end
            isnothing(f) || (f[i]=0.)
            A[i,i]=-scale[i]
            inner>0 && (A[i,inner]=scale[i])
            for (j,w) in shear
                j>0 && (A[i,j]+=scale[i]*slope*factor*w)
            end
        end
    end
end

function front_stats(plan,m,nmodes,drift)
    corners = count(c->c.a*c.b!=0,plan)
    straight = count(c->c.a*c.b==0 && !isnothing(straight_row(m,c)),plan)
    (;corners,straight,modes=nmodes,drift)
end

function finish_front!(m,w,x,ref,r,nr,nb)
    nmodes,drift = 0,0.
    if nr<m.solver_params.tol_picard*nb
        nmodes,drift = anchor_motion!(x,ref,m)
        if nmodes>0
            nr,nb = P.newton_residual!(r,x,m,w)
        end
    end
    return nr,nb,front_stats(w.corners,m,nmodes,drift)
end

function checked_reference(ref,x)
    ref isa AbstractVector && axes(ref)==axes(x) || throw(DimensionMismatch("Need one reference per free velocity"))
    all(isfinite,ref) || throw(ArgumentError("Nonfinite free-front reference"))
    Vector{Float64}(ref)
end
