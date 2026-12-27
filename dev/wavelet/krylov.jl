# Pack the derivative rows selected by the existing free-front rules once
# per linearisation. Every trial is still projected by PatchNewton.
function front_rows(m,corners)
    rows=Int32[]
    cols=NTuple{5,Int32}[]
    vals=NTuple{5,Float64}[]
    for c in corners
        if c.a*c.b==0
            row=PN.straight_row(m,c)
            isnothing(row) && continue
            i,inner,_,t0,t1,q=row
            push!(rows,i)
            push!(cols,(inner,t0,t1,0,0))
            push!(vals,(1.,q,-q,0.,0.))
        else
            _,slope=PN.corner_rate(c.ef,PN.corner_shear(m,c),m.fracture.beta)
            shear=PN.shear_columns(m,c)
            for (i,inner,ds) in ((c.u,c.iu,c.a*m.grid.dx),(c.v,c.iv,c.b*m.grid.dy))
                push!(rows,i)
                push!(cols,(inner,ntuple(j->shear[j][1],4)...))
                push!(vals,(1.,ntuple(j->ds*slope*shear[j][2],4)...))
            end
        end
    end
    (;rows=CuArray(rows),cols=CuArray(cols),vals=CuArray(vals))
end
function boundary!(out,x,diag,rows,cols,vals)
    l=tid()
    @inbounds if l<=length(rows)
        i=rows[l]
        v=-x[i]
        for j in 1:5
            k=cols[l][j]
            if k!=0
                v+=vals[l][j]*x[k]
            end
        end
        out[i]=v*diag[i]
    end
    return
end

function apply_front!(out,x,diag,fr)
    n=length(fr.rows)
    if n>0
        @cuda threads=128 blocks=cld(n,128) boundary!(out,x,diag,fr.rows,fr.cols,fr.vals)
    end
    nothing
end
function krylov(d;restart=64)
    v=d.w.x
    n=length(v)
    k=min(restart,n)
    (;d,V=similar(v,n,k+1),Z=similar(v,n,k),w=similar(v),dots=similar(v,k),
        H=zeros(k+1,k),cs=zeros(k),sn=zeros(k),rhs=zeros(k+1),hostdot=zeros(k),
        step=similar(v),r=similar(v),diag=similar(v),residual=similar(v))
end


function direction!(w,c,s,fr,r,goal,it,omega,host,limit)
    copyto!(w.r,r)
    copyto!(w.residual,w.r)
    n=norm(w.r)
    nr=n
    fill!(w.step,0.)
    k=0
    while k<limit
        fill!(w.rhs,0.)
        w.rhs[1]=nr
        view(w.V,:,1).=w.residual./nr
        used=0
        for j in 1:min(size(w.Z,2),limit-k)
            z,y=view(w.Z,:,j),view(w.V,:,j)
            precond!(z,c,s,y,it,omega,host)
            fast_action!(w.w,z,w,fr)
            beta=ortho!(w,j)
            est=P.rotate_column!(w,j)
            k+=1
            used=j
            (est<=goal*n || iszero(beta)) && break
        end
        h=view(w.rhs,1:used)
        ldiv!(UpperTriangular(view(w.H,1:used,1:used)),h)
        copyto!(w.dots,1,w.rhs,1,used)
        mul!(w.step,view(w.Z,:,1:used),view(w.dots,1:used),1.,1.)
        fast_action!(w.w,w.step,w,fr)
        @. w.residual=w.r-w.w
        nr=norm(w.residual)
        nr<=goal*n && break
    end
    k,nr/n
end

function fast_action!(out,x,w,fr)
    fused!(out,x,w.geo,w.d)
    apply_front!(out,x,w.diag,fr)
end

# One classical Gram-Schmidt pass and an explicit residual check on exit.
function ortho!(w,j)
    block=view(w.V,:,1:j)
    g=view(w.dots,1:j)
    mul!(g,transpose(block),w.w)
    mul!(w.w,block,g,-1.,1.)
    copyto!(w.hostdot,1,w.dots,1,j)
    view(w.H,1:j,j).=view(w.hostdot,1:j)
    beta=norm(w.w)
    w.H[j+1,j]=beta
    if beta>0
        view(w.V,:,j+1).=w.w./beta
    end
    beta
end
