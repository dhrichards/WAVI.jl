# Masked, tensor-product Haar columns in WAVI's packed velocity order.
function haar_columns(w,mask)
    nx,ny=size(mask)
    X=W.wavelet_matrix(nx,w.levels,"reverse")
    Y=W.wavelet_matrix(ny,w.levels,"reverse")
    I=Int[]; V=Float64[]; ptr=Int[1]
    for c in findall(w.mask)
        ix,iy=Tuple(c)
        for b in nzrange(Y,iy), a in nzrange(X,ix)
            i=rowvals(X)[a];j=rowvals(Y)[b]
            mask[i,j] || continue
            push!(I,i+nx*(j-1))
            push!(V,nonzeros(X)[a]*nonzeros(Y)[b])
        end
        push!(ptr,length(I)+1)
    end
    @assert length(ptr)==w.n[]+1
    SparseMatrixCSC(nx*ny,w.n[],ptr,I,V)
end
# Index the nonzeros once for sorted row selections (all masks in this benchmark).
function gather_rows(A,rows)
    @assert issorted(rows) && allunique(rows)
    index=zeros(Int,size(A,1))
    for (i,row) in enumerate(rows)
        index[row]=i
    end
    nn=nnz(A)
    row=Vector{Int}(undef,nn)
    nz=Vector{Float64}(undef,nn)
    ptr=Vector{Int}(undef,size(A,2)+1)
    z=1
    @inbounds for j=1:size(A,2)
        ptr[j]=z
        for k in nzrange(A,j)
            i=index[rowvals(A)[k]]
            if i>0
                row[z]=i
                nz[z]=nonzeros(A)[k]
                z+=1
            end
        end
    end
    ptr[end]=z
    SparseMatrixCSC(length(rows),size(A,2),ptr,resize!(row,z-1),resize!(nz,z-1))
end
function haar_strains(m)
    gu,gv=m.fields.gu,m.fields.gv
    U=haar_columns(m.fields.wu,gu.mask_inner)
    V=haar_columns(m.fields.wv,gv.mask_inner)
    strain_basis(m,U,V)
end

function strain_basis(m,U,V)
    gh,gu,gv=m.fields.gh,m.fields.gu,m.fields.gv
    nx,ny=size(gh.h)
    iu=reshape(1:size(U,1),nx+1,ny)
    iv=reshape(1:size(V,1),nx,ny+1)
    function grad(Q,aa,bb,h)
        dropzeros!((gather_rows(Q,vec(aa))-gather_rows(Q,vec(bb)))*(1/h))
    end
    UX=grad(U,iu[2:end,:],iu[1:end-1,:],m.grid.dx)
    VY=grad(V,iv[:,2:end],iv[:,1:end-1],m.grid.dy)
    UY=grad(U,iu[2:nx,2:end],iu[2:nx,1:end-1],m.grid.dy)
    VX=grad(V,iv[2:end,2:ny],iv[1:end-1,2:ny],m.grid.dx)
    T=blockdiag(gather_rows(U,findall(vec(gu.mask_inner))),gather_rows(V,findall(vec(gv.mask_inner))))
    div=hcat(UX,VY)
    shear=hcat(UY,VX)
    # Stack the four strain components with the velocities. Use one matrix
    # product after scaling the rows by viscosity and drag at each Newton update.
    B=vcat(T,blockdiag(UX,VY),div,shear)
    (;T,B)
end

# For a fixed basis P, make a linear map from the variable drag and
# viscosity coefficients to the entries of P' A P. A = B' diag(d) B in
# the projected coordinates. Duplicate terms share the same coefficient.
function assembly_map(B)
    D=copy(transpose(B))
    H=copy(B)
    fill!(nonzeros(H),1.)
    A=SparseMatrixCSC{Float64,Int32}(transpose(H)*H)
    offsets=zeros(Int32,size(A,1))
    counts=zeros(Int32,nnz(A))
    for j in axes(A,2)
        for k in nzrange(A,j)
            offsets[rowvals(A)[k]]=k
        end
        for r in nzrange(B,j), q in nzrange(D,rowvals(B)[r])
            counts[offsets[rowvals(D)[q]]]+=1
        end
    end
    ptr=cumsum(vcat(Int32(1),counts);dims=1)
    ptr[end]<=typemax(Int32) || error("Coarse assembly exceeds Int32 indexing")
    row=Vector{Int32}(undef,ptr[end]-1)
    val=Vector{Float64}(undef,length(row))
    top=copy(ptr)
    for j in axes(A,2)
        for k in nzrange(A,j)
            offsets[rowvals(A)[k]]=k
        end
        for r in nzrange(B,j), q in nzrange(D,rowvals(B)[r])
            k=offsets[rowvals(D)[q]]
            t=top[k]
            top[k]+=1
            row[t]=rowvals(B)[r]
            val[t]=nonzeros(D)[q]*nonzeros(B)[r]
        end
    end
    @assert top[1:end-1]==ptr[2:end]
    E=SparseMatrixCSC(size(B,1),nnz(A),Int32.(ptr),row,val)
    fill!(nonzeros(A),0.)
    A,E
end

function basis(m;verify=false)
    W.update_wavelets!(m)
    (;T,B)=haar_strains(m)
    G=transpose(T)*T
    F=qr(G;tol=1.e-9)
    sel=sort!(F.pcol[1:rank(F)])
    S=SparseMatrixCSC{Float64,Int32}(T[:,sel])
    if verify
        L=cholesky(Symmetric(G[sel,sel]))
        defect=0.
        for ix in Iterators.partition(setdiff(1:size(T,2),sel),24)
            w=L \ Matrix(G[sel,ix])
            defect=max(defect,norm(T[:,ix]-T[:,sel]*sparse(w)))
        end
        println("omitted projection defect ",defect);flush(stdout)
        @assert defect<1.e-9
    end
    A,E=assembly_map(B[:,sel])
    (;A,E,S,sel,full=size(T,2),u=copy(m.fields.wu.mask),v=copy(m.fields.wv.mask))
end
