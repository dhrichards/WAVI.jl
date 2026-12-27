# Enrich the wavelet space inside one shelf rectangle with all free faces.
# Eliminate wavelets supported exclusively on those faces before QR.
function enriched_columns(w,mask,part)
    M=haar_columns(w,mask)
    raw=findall(vec(mask))[part]
    touched=falses(size(M,1))
    touched[raw].=true
    for k in eachindex(nonzeros(M))
        touched[rowvals(M)[k]] && (nonzeros(M)[k]=0.)
    end
    dropzeros!(M)
    M=M[:,findall(>(0),diff(M.colptr))]
    I=sparse(raw,collect(eachindex(raw)),ones(length(raw)),size(M,1),length(raw))
    hcat(M,I),size(M,2) .+ collect(eachindex(raw))
end
function enriched_strains(m,part)
    gu,gv=m.fields.gu,m.fields.gv
    U,iu0=enriched_columns(m.fields.wu,gu.mask_inner,part[part.<=gu.ni])
    V,iv0=enriched_columns(m.fields.wv,gv.mask_inner,part[part.>gu.ni].-gu.ni)
    (;T,B)=strain_basis(m,U,V)
    (;T,B,unit=vcat(iu0,size(U,2).+iv0))
end

function enlarge(A,E,J,id)
    a=copy(A)
    fill!(nonzeros(a),1.)
    i,j,_=findnz(J)
    graph=sparse(Int32.(id[j]),Int32.(id[i]),ones(length(i)),size(a)...)
    D=graph+a
    slot=copy(D)
    nonzeros(slot).=1:nnz(D)
    target=Int32[slot[id[v],id[u]] for (u,v) in zip(i,j)]
    # The coarse values are in CSR order. The rectangular Newton block
    # has CSC order, so each (i,j) is placed in the transposed slot.
    prev=Int32[slot[r,k] for (r,k) in zip(findnz(a)[1:2]...)]
    @assert all(>(0),target) && issorted(prev) && allunique(target)
    count=zeros(Int32,nnz(D)+1)
    count[1]=1
    count[prev.+1].=diff(E.colptr)
    ptr=cumsum(count)
    @assert ptr[end]==nnz(E)+1
    F=SparseMatrixCSC(size(E,1),nnz(D),Int32.(ptr),rowvals(E),nonzeros(E))
    fill!(nonzeros(D),0.)
    SparseMatrixCSC{Float64,Int32}(D),F,target
end
function enriched_basis(m,box)
    W.update_wavelets!(m)
    p=PN.make_patch(m,box)
    (;T,B,unit)=enriched_strains(m,p.ind)
    F=qr(transpose(T)*T;tol=1.e-9)
    sel=sort!(F.pcol[1:rank(F)])
    S=SparseMatrixCSC{Float64,Int32}(T[:,sel])
    idx=searchsortedfirst.(Ref(sel),unit)
    @assert sel[idx]==unit
    @assert S[p.ind,idx]==I
    mat,op=assembly_map(B[:,sel])
    A,E,target=enlarge(mat,op,p.w.direct.A,idx)
    (;A,E,S,sel,full=size(T,2),u=copy(m.fields.wu.mask),v=copy(m.fields.wv.mask),idx,p,target)
end

function enriched_cache(m,box,s)
    b=enriched_basis(m,box)
    c=coarse_cache(b)
    order=Array(s.order)
    active=falses(length(order))
    active[b.p.ind].=true
    order[active[order]].*=-1
    sm=(;s...,order=CuArray(order))
    (;c...,sm,target=CuArray(b.target),direct=CUDA.zeros(Float64,length(b.target)))
end
function replace_block!(a,tgt,values)
    i=tid()
    if i<=length(tgt)
        @inbounds a[tgt[i]]=values[i]
    end
    return
end
function put_shelf!(c,m,x,r,nb,diag,shift)
    p=c.b.p
    PN.sync_patch!(m,p,x,r,nb)
    J=PN.assemble!(p.w,p.sub)
    dl=diag[p.ind]
    PN.shift_matrix!(p.w,dl,shift)
    fr=PN.opening_corners(p.sub,p.w.w;include_straight=true)
    PN.constrain_step!(J,nothing,dl,fr,p.sub)
    copyto!(c.direct,nonzeros(J))
    @cuda threads=256 blocks=cld(length(c.target),256) replace_block!(c.values,c.target,c.direct)
    nothing
end
