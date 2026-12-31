# CPU direct Newton. The assembled matrix is -d(residual)/d(velocity), exactly
# the sign used by newton_jvp!. The column and fracture derivatives are local.
using SparseArrays

# Face numbering for an H cell. The x faces form two columns of three
# and the y faces form two rows of three. Only 3,4,8,11 enter divergence.
# The other eight enter the interpolated engineering shear.
@inline function _face_id(map,i,j,offset)
    checkbounds(Bool,map,i,j) || return 0
    k = @inbounds map[i,j]
    return iszero(k) ? 0 : k+offset
end

function _cell_faces!(dofs,u,v,nu)
    nx,ny=size(u,1)-1,size(u,2)
    for j in 1:ny, i in 1:nx
        k=i+nx*(j-1)
        for l in 0:5
            dofs[l+1,k]=_face_id(u,i+l%2,j+l÷2-1,0)
            dofs[l+7,k]=_face_id(v,i+l%3-1,j+l÷3,nu)
        end
    end
end

# Store the compressed matrix and scatter indices once per velocity solve.
# Each face can occur in at most six 12-face stencils.
function direct_pattern(u,v,nu,nv)
    n=nu+nv
    nc=(size(u,1)-1)*size(u,2)
    n <= (typemax(Int32)-1)÷31 && nc <= typemax(Int32)÷12 ||
        throw(ArgumentError("Direct Jacobian exceeds 32-bit sparse index capacity"))
    dofs=zeros(Int32,12,nc)
    _cell_faces!(dofs,u,v,nu)
    touches=zeros(Int32,6,n)
    count=zeros(Int,n)
    for id in eachindex(dofs)
        k=dofs[id]
        k==0 && continue
        count[k]+=1
        touches[count[k],k]=id
    end
    colptr=Vector{Int32}(undef,n+1)
    rowval=Int32[]
    sizehint!(rowval,31n)
    slots=zeros(Int32,12,12nc)
    diagonal=zeros(Int32,n)
    marker=zeros(Int32,n)
    rows=Vector{Int32}(undef,73)
    for k in 1:n
        colptr[k]=length(rowval)+1
        rows[1]=k
        marker[k]=1
        nr=1
        for a in 1:count[k]
            off=12*((touches[a,k]-1)÷12)
            for r in 1:12
                row=dofs[off+r]
                if row>0 && marker[row]==0
                    nr+=1
                    rows[nr]=row
                    marker[row]=1
                end
            end
        end
        sort!(view(rows,1:nr))
        for r in 1:nr
            push!(rowval,rows[r])
            marker[rows[r]]=length(rowval)
        end
        diagonal[k]=marker[k]
        for a in 1:count[k]
            id=touches[a,k]
            off=12*((id-1)÷12)
            for r in 1:12
                row=dofs[off+r]
                row>0 && (slots[r,id]=marker[row])
            end
        end
        for r in 1:nr
            marker[rows[r]]=0
        end
    end
    colptr[end]=length(rowval)+1
    A=SparseMatrixCSC(n,n,colptr,rowval,zeros(length(rowval)))
    return (;A,slots,diagonal)
end

@inline function _scatter_entry!(nz,slots,row,id,value)
    @inbounds q=slots[row,id]
    if q!=0
        @inbounds nz[q]+=value
    end
end

@inline function _drag_weight(face,frac,avg,den)
    return -0.5*face/den*(avg>0 ? frac/avg : 1.)
end

# Each corner row is (u_top-u_bottom)/dy + (v_right-v_left)/dx.
# Scatter all four corners and the cell's normal and basal terms together.
@inline function _assemble_cell!(nz,slots,k,dx,dy,hη,implicit,H,vel,drag,
        weights,bases,Dcorner,ex,ey,g,coeffQ,coeffU,dragQ,dragU,C,broken)
    @inbounds for col in 1:12
        id=12*(k-1)+col
        ax=dx*((col==4)-(col==3))
        ay=dy*((col==11)-(col==8))
        sw=dy*((col==3)-(col==1))+dx*((col==8)-(col==7))
        se=dy*((col==4)-(col==2))+dx*((col==9)-(col==8))
        nw=dy*((col==5)-(col==3))+dx*((col==11)-(col==10))
        ne=dy*((col==6)-(col==4))+dx*((col==12)-(col==11))
        sh=weights[1]*sw+weights[2]*se+weights[3]*nw+weights[4]*ne
        q=(2ex+ey)*ax+(ex+2ey)*ay+0.5g*sh
        sp=vel[1]*((col==3)+(col==4))+vel[2]*((col==8)+(col==11))
        dη=coeffQ*q+coeffU*sp
        db=dragQ*q+dragU*sp
        volume=implicit*(dx*((col==4)*H[2]-(col==3)*H[1])+dy*((col==11)*H[4]-(col==8)*H[3]))
        if broken
            xx=C[1]*ax+C[2]*ay+C[3]*sh
            yy=C[4]*ax+C[5]*ay+C[6]*sh
            xy=C[7]*ax+C[8]*ay+(C[9]-hη)*sh-dη*g
        else
            xx=2*(hη*(2ax+ay)+dη*(2ex+ey))
            yy=2*(hη*(ax+2ay)+dη*(ex+2ey))
            xy=0.
        end
        # Frozen corner viscosity counted once, at the NE corner of each cell.
        a=weights[1]*(xy+dη*bases[1])
        b=weights[2]*(xy+dη*bases[2])
        c=weights[3]*(xy+dη*bases[3])
        d=weights[4]*(xy+dη*bases[4])-Dcorner*ne
        _scatter_entry!(nz,slots,1,id,dy*a)
        _scatter_entry!(nz,slots,2,id,dy*b)
        _scatter_entry!(nz,slots,3,id,dy*(c-a)+dx*(xx-H[1]*volume)+drag[1]*db)
        _scatter_entry!(nz,slots,4,id,dy*(d-b)-dx*(xx-H[2]*volume)+drag[2]*db)
        _scatter_entry!(nz,slots,5,id,-dy*c)
        _scatter_entry!(nz,slots,6,id,-dy*d)
        _scatter_entry!(nz,slots,7,id,dx*a)
        _scatter_entry!(nz,slots,8,id,dx*(b-a)+dy*(yy-H[3]*volume)+drag[3]*db)
        _scatter_entry!(nz,slots,9,id,-dx*b)
        _scatter_entry!(nz,slots,10,id,dx*c)
        _scatter_entry!(nz,slots,11,id,dx*(d-c)-dy*(yy-H[4]*volume)+drag[4]*db)
        _scatter_entry!(nz,slots,12,id,-dx*d)
    end
end

@inline _corner(x,i,j)=checkbounds(Bool,x,i,j) ? (@inbounds x[i,j]) : zero(eltype(x))

function _assemble_rows!(j,nz,slots,nx,dx,dy,h,mask,gf,cover,history,base,
        eta_diag,imp_diag,corner_diag,cmask,u,v,hu,hv,fu,fv,iu,iv,du,dv,
        ex,ey,g,uh,vh,speed,partials,C)
    @inbounds for i in 1:nx
        k=i+(j-1)*nx
        mask[k] || continue
        H=(hu[i,j],hu[i+1,j],hv[i,j],hv[i,j+1])
        floating=gf[k]==0
        thickness=h[k]*(floating ? cover[k] : 1.)
        broken=floating && history[k]>=0.5
        coeff=ntuple(a->broken ? thickness*C[i,j,a] : 0.,Val(9))
        weights=ntuple(a->0.25*_corner(cmask,i-1+(a-1)%2,j-1+(a-1)÷2),Val(4))
        bases=ntuple(a->_corner(base,i-1+(a-1)%2,j-1+(a-1)÷2),Val(4))
        Dcorner=i<nx && j<size(h,2) ? corner_diag[i+(j-1)*(nx-1)] : 0.
        vel=speed[k]==0 ? (0.,0.) : (0.5*uh[k]/speed[k],0.5*vh[k]/speed[k])
        drag=(_drag_weight(u[i,j],fu[i,j],iu[i,j],du[i,j]),
              _drag_weight(u[i+1,j],fu[i+1,j],iu[i+1,j],du[i+1,j]),
              _drag_weight(v[i,j],fv[i,j],iv[i,j],dv[i,j]),
              _drag_weight(v[i,j+1],fv[i,j+1],iv[i,j+1],dv[i,j+1]))
        _assemble_cell!(nz,slots,k,dx,dy,-eta_diag[k],imp_diag[k],H,vel,drag,
            weights,bases,Dcorner,ex[k],ey[k],g[k],thickness*partials[i,j,1],
            thickness*partials[i,j,2],partials[i,j,3],partials[i,j,4],coeff,broken)
    end
end

function _assemble_strips!(ny,args...)
    # Rows three apart have disjoint sets of face unknowns.
    for offset in 1:3
        Threads.@threads for j in offset:3:ny
            _assemble_rows!(j,args...)
        end
    end
end

function assemble_newton!(ws,model)
    s=stencil_scratch!(model)
    gh,gu,gv,gc=model.fields.gh,model.fields.gu,model.fields.gv,model.fields.gc
    st=model.fracture.state
    A=ws.direct.A
    nz=nonzeros(A)
    fill!(nz,0.)
    k=0
    for (grid,inds) in ((gu,s.gu_inner_indices),(gv,s.gv_inner_indices))
        β=grid.dnegβeff[].diag
        for j in inds
            k+=1
            nz[ws.direct.diagonal[k]]=β[j]
        end
    end
    _assemble_strips!(size(gh.h,2),nz,ws.direct.slots,size(gh.h,1),s.dx_inv,s.dy_inv,
        gh.h,gh.mask,gh.grounded_fraction,st.cover,st.history,ws.corner_strain,
        gh.dneghηav[].diag,gh.dimplicit[].diag,gc.dneghηav[].diag,gc.mask,
        gu.u,gv.v,gu.h,gv.h,gu.grounded_fraction,gv.grounded_fraction,
        s.ipolgfu,s.ipolgfv,s.denu,s.denv,s.dudx,s.dvdy,s.shear_h,s.u_h,s.v_h,
        gh.av_speed,ws.partials,ws.tangent)
    return A
end

# LU on the true, generally nonsymmetric matrix. solve_direct! analyses the
# pattern on first use and factorises on every call. backsolve! applies the
# last factors to another vector.
mutable struct SparseDirect
    factor::Any
end
direct_backend(::Val{:direct})=SparseDirect(nothing)
direct_backend(::Val)=throw(ArgumentError("Load MKL_jll for solver=:pardiso or use solver=:direct"))
function solve_direct!(d::SparseDirect,x,A,r)
    d.factor = isnothing(d.factor) ? lu(A) : lu!(d.factor,A)
    ldiv!(x,d.factor,r)
    return x
end
backsolve!(d::SparseDirect,x,A,r)=ldiv!(x,d.factor,r)
release_direct!(d::SparseDirect)=(d.factor=nothing)

# Factors of an earlier Jacobian as the preconditioner in newton_direction!.
mutable struct KeptFactor{D,M}
    solver::D
    A::M
    usable::Bool
end
newton_precondition!(out,k::KeptFactor,r)=backsolve!(k.solver,out,k.A,r)

function direct_workspace(model)
    s=stencil_scratch!(model)
    s.rhs isa Vector{Float64} || throw(ArgumentError("Direct Newton requires Float64 CPU arrays"))
    g=model.fields
    f=model.fracture
    plan=direct_pattern(s.gu_inner_index_map,s.gv_inner_index_map,g.gu.ni,g.gv.ni)
    solver=direct_backend(Val(f.solver))
    direct=(;plan...,solver,kept=KeptFactor(solver,plan.A,false))
    basis=f.factor_reuse>0 ? krylov_basis(s.rhs,f.factor_reuse) : (;)
    return (;tangent_workspace(model)...,x=similar(s.rhs),step=similar(s.rhs),
            trial=similar(s.rhs),w=similar(s.rhs),basis...,direct)
end

# The workspace of a model between solves, with its sparsity pattern, symbolic
# analysis and last factors. It lives in the stencil scratch, which fixes the
# numbering of the unknowns and is left out of checkpoints.
struct DirectNewtonCache
    solver::Symbol
    factor_reuse::Int
    work::Any
end
# The factors live outside Julia's memory, so a copied model starts without them.
Base.deepcopy_internal(c::DirectNewtonCache,::IdDict)=DirectNewtonCache(c.solver,c.factor_reuse,nothing)

function direct_workspace!(model)
    s,f=stencil_scratch!(model),model.fracture
    c=s.direct_newton
    if isnothing(c) || isnothing(c.work) || c.solver!==f.solver || c.factor_reuse!=f.factor_reuse
        release_direct_workspace!(model)
        c=s.direct_newton=DirectNewtonCache(f.solver,f.factor_reuse,direct_workspace(model))
    end
    return c.work
end

"""
    release_direct_workspace!(model)

Free the matrix, factors and workspace that the direct Newton solvers keep
between solves. The next solve builds them again.
"""
function release_direct_workspace!(model)
    s=stencil_scratch!(model)
    c=s.direct_newton
    isnothing(c) || isnothing(c.work) || release_direct!(c.work.direct.solver)
    s.direct_newton=nothing
    return nothing
end

function factor_direction!(ws,model,r)
    t0=time_ns()
    A=assemble_newton!(ws,model)
    t1=time_ns()
    solve_direct!(ws.direct.solver,ws.step,A,r)
    t2=time_ns()
    newton_jvp!(ws.w,ws.step,model,ws)
    ws.w .-= r
    lin=norm(ws.w)/norm(r)
    @debug "Direct Newton solve" assembly=(t1-t0)*1.e-9 factor_solve=(t2-t1)*1.e-9 relative=lin
    return lin
end

# Newton direction for the residual r. Kept factors may solve to the relative
# tolerance forcing. Fresh ones must pass a residual check of 1e-6.
function direct_direction!(ws,model,r;forcing=0.1)
    kept,reuse=ws.direct.kept,model.fracture.factor_reuse
    if reuse>0 && kept.usable
        kept.usable=false
        it,lin=newton_direction!(ws,model,kept,r,forcing;cycles=1)
        if lin<=2forcing
            kept.usable=2it<=reuse
            return it,lin
        end
    end
    kept.usable=false
    lin=factor_direction!(ws,model,r)
    if !(lin<1.e-6)
        # The analysis scales and permutes for the matrix it was made with. Repeat it for this one.
        release_direct!(ws.direct.solver)
        lin=factor_direction!(ws,model,r)
    end
    isfinite(lin) && lin<1.e-6 || error("Direct Newton failed the independent linear residual check: $lin")
    kept.usable=true
    return 0,lin
end
