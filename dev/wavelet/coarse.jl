@inline tid()=(blockIdx().x-Int32(1))*blockDim().x+threadIdx().x

function csr_transposed(M)
    (;ptr=CuArray(Int32.(M.colptr)),ind=CuArray(Int32.(rowvals(M))),val=CuArray(nonzeros(M)))
end

function dotrows!(y,x,ptr,ind,val,add)
    i=tid()
    if i<=length(y)
        @inbounds begin
            t=zero(eltype(x))
            for j=ptr[i]:ptr[i+1]-Int32(1)
                t=muladd(val[j],x[ind[j]],t)
            end
            y[i]=add ? y[i]+t : t
        end
    end
    return
end
function apply!(y,m,x,add=false)
    @cuda threads=128 blocks=cld(length(y),128) dotrows!(y,x,m.ptr,m.ind,m.val,add)
    y
end

function coarse_cache(b)
    # A stores the transpose of the operator. Its pattern is symmetric.
    # The enriched numerical values can be nonsymmetric.
    A=copy(b.A)
    @assert copy(transpose(A)).colptr==A.colptr && rowvals(copy(transpose(A)))==rowvals(A)
    n=size(A,1)
    n>0 || error("No active wavelets")
    lu=DL.workspace_matrix(A;precision=Float64)
    B=copy(A)
    return (;b,A,B,lu,prolong=csr_transposed(copy(transpose(b.S))),restrict=csr_transposed(b.S),
        assemble=csr_transposed(b.E),weights=CUDA.zeros(Float64,size(b.E,1)),
        values=similar(lu.values),bh=zeros(n),xh=zeros(n),L=Ref{Any}(nothing))
end
function coefficients!(q,du,dv,dh,dc,ui,vi,cm,diag,shift)
    i=tid()
    @inbounds if i<=length(q)
        n=length(ui)+length(vi)
        if i<=n
            q[i]=(i<=length(ui) ? du[ui[i]] : dv[vi[i-length(ui)]])-shift*diag[i]
        elseif i<=n+3*length(dh)
            q[i]=2*dh[mod(i-n-1,length(dh))+1]
        else
            k=i-n-3*length(dh)
            q[i]=cm[k] ? dc[k] : 0.
        end
    end
    return
end

function assemble!(c,g,diag,shift)
    s=U.stencil_scratch!(g)
    f=g.fields
    q=c.weights
    @cuda threads=256 blocks=cld(length(q),256) coefficients!(q,f.gu.dnegβeff[].diag,
        f.gv.dnegβeff[].diag,f.gh.dneghηav[].diag,f.gc.dneghηav[].diag,
        s.gu_inner_indices,s.gv_inner_indices,f.gc.mask,diag,shift)
    apply!(c.values,c.assemble,q)
    nothing
end

function factor!(c,host)
    s=c.lu
    if host
        copyto!(nonzeros(c.B),c.values)
        nonzeros(c.B) .*= -1.
        if isnothing(c.L[])
            c.L[]=cholesky(Symmetric(c.B))
        else
            cholesky!(c.L[],Symmetric(c.B))
        end
        return
    end
    DL.stream!(s)
    copyto!(s.values,c.values)
    if !s.analysed[]
        DL.run!(s,DL.ANALYSE)
        CUDA.synchronize()
        s.analysed[]=true
    end
    phase=s.ready[] ? DL.REFACTOR : DL.FACTOR
    s.ready[]=false
    DL.run!(s,phase)
    CUDA.synchronize()
    i=DL.info(s)
    iszero(i) || error("Coarse factorisation failed, cuDSS info $i")
    s.ready[]=true
    nothing
end

function solve!(c,host)
    s=c.lu
    if host
        copyto!(c.bh,s.b)
        c.xh .= -(c.L[] \ c.bh)
        copyto!(s.x,c.xh)
    else
        DL.run!(s,DL.SOLVE)
    end
    nothing
end
