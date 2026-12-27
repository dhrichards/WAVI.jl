# Opt-in cuDSS 1.x binding for the WAVI Newton preconditioner.
module DeviceLU
using SparseArrays, LinearAlgebra
import CUDA
const lib=get(ENV,"WAVI_CUDSS","libcudss.so.1")
const PtrT=Ptr{Cvoid}
const RefT=Ref{PtrT}
const ANALYSE=3
const FACTOR=4
const REFACTOR=8
const SOLVE=1008
function check(status)
    status==0 || error("cuDSS error $status")
end
function version()
    v=Ref{Cint}(0)
    check(ccall((:cudssGetProperty,lib),Cint,(Cint,Ref{Cint}),0,v))
    v[]
end
function stream!(s)
    check(ccall((:cudssSetStream,lib),Cint,(PtrT,PtrT),s.handle[],CUDA.stream().handle))
end
function option!(s,key,value)
    check(ccall((:cudssConfigSet,lib),Cint,(PtrT,Cint,Ref{Cint},Csize_t),
                s.config[],key,Ref(Cint(value)),sizeof(Cint)))
end
function run!(s,phase)
    check(ccall((:cudssExecute,lib),Cint,(PtrT,Cint,PtrT,PtrT,PtrT,PtrT,PtrT),
        s.handle[],phase,s.config[],s.data[],s.mat[],s.sol[],s.rhs[]))
end
function info(s)
    i=Ref{Cint}(0)
    check(ccall((:cudssDataGet,lib),Cint,(PtrT,PtrT,Cint,Ref{Cint},Csize_t,Ref{Csize_t}),
        s.handle[],s.data[],0,i,sizeof(Cint),Ref(Csize_t(0))))
    i[]
end
function close!(s)
    CUDA.synchronize()
    for m in (s.mat,s.sol,s.rhs)
        if m[]!=C_NULL
            check(ccall((:cudssMatrixDestroy,lib),Cint,(PtrT,),m[]))
            m[]=C_NULL
        end
    end
    if s.data[]!=C_NULL
        check(ccall((:cudssDataDestroy,lib),Cint,(PtrT,PtrT),s.handle[],s.data[]))
        s.data[]=C_NULL
    end
    if s.config[]!=C_NULL
        check(ccall((:cudssConfigDestroy,lib),Cint,(PtrT,),s.config[]))
        s.config[]=C_NULL
    end
    if s.handle[]!=C_NULL
        check(ccall((:cudssDestroy,lib),Cint,(PtrT,),s.handle[]))
        s.handle[]=C_NULL
    end
    s.ready[]=false
    nothing
end
"""
    workspace(cache; precision=Float32)

Allocate an optional cuDSS preconditioner for a fixed PatchNewton cache.
The first factorisation performs symbolic analysis. Keep the workspace
on the same CUDA device and Julia task. Call close! in a finally block.
Set WAVI_CUDSS before including this module to select libcudss.so.1.
"""
workspace(cache;precision=Float32) = workspace_matrix(cache.work.direct.A,cache;precision)

"""Allocate a cuDSS session for a square matrix with fixed sparsity and Int32 indices."""
function workspace_matrix(A,cache=nothing;precision=Float64)
    version()==1 || error("Requires cuDSS 1.x")
    precision in (Float32,Float64) || error("Unsupported precision")
    size(A,1)==size(A,2) || error("Expected a square matrix")
    n=size(A,1)
    @assert eltype(A.colptr)==Int32 && eltype(rowvals(A))==Int32
    # cuDSS takes CSR. Cache the permutation from the fixed CSC pattern.
    pattern=SparseMatrixCSC(n,n,A.colptr,rowvals(A),collect(Int32(1):Int32(nnz(A))))
    csr=copy(transpose(pattern))
    T=precision
    ptr()=Ref(PtrT(C_NULL))
    s=(;cache,bind! = stream!,solve! = solve!,factor! = factor!,ready=Ref(false),analysed=Ref(false),handle=ptr(),config=ptr(),data=ptr(),
        mat=ptr(),rhs=ptr(),sol=ptr(),valtype=T===Float64 ? 1 : 0,
        offsets=CUDA.CuArray(csr.colptr),indices=CUDA.CuArray(rowvals(csr)),
        values=CUDA.zeros(T,nnz(A)),x=CUDA.zeros(T,n),b=CUDA.zeros(T,n),
        rows=csr.colptr,perm=nonzeros(csr),valhost=zeros(T,nnz(A)),bhost=zeros(T,n),
        xhost=zeros(T,n),scale=ones(n),delta=zeros(n),timings=zeros(3))
    GC.@preserve s begin
        try
            check(ccall((:cudssCreate,lib),Cint,(RefT,),s.handle))
            stream!(s)
            check(ccall((:cudssConfigCreate,lib),Cint,(RefT,),s.config))
            check(ccall((:cudssDataCreate,lib),Cint,(PtrT,RefT),s.handle[],s.data))
            option!(s,5,0) # iterative refinement is external, in Float64
            option!(s,0,4) # nested dissection
            # CUDA_R_32I = 10. General unsymmetric, full matrix, one-based.
            check(ccall((:cudssMatrixCreateCsr,lib),Cint,
                  (RefT,Int64,Int64,Int64,UInt,PtrT,UInt,UInt,Cint,Cint,Cint,Cint,Cint,Cint),
                  s.mat,n,n,nnz(A),UInt(pointer(s.offsets)),C_NULL,
                  UInt(pointer(s.indices)),UInt(pointer(s.values)),10,10,s.valtype,0,0,1))
            for (obj,x) in ((s.rhs,s.b),(s.sol,s.x))
                check(ccall((:cudssMatrixCreateDn,lib),Cint,
                    (RefT,Int64,Int64,Int64,UInt,Cint,Cint),obj,n,1,n,UInt(pointer(x)),s.valtype,0))
            end
        catch
            close!(s)
            rethrow()
        end
    end
    s
end
function pack!(s,nz)
    rows,perm,val,scale=s.rows,s.perm,s.valhost,s.scale
    Threads.@threads for i in eachindex(scale)
        @inbounds begin
            vmax=0.
            for k in rows[i]:rows[i+1]-1
                vmax=max(vmax,abs(nz[perm[k]]))
            end
            f=ifelse(iszero(vmax),1.,inv(vmax))
            scale[i]=f
            for k in rows[i]:rows[i+1]-1
                val[k]=nz[perm[k]]*f
            end
        end
    end
end
function factor!(s,A)
    s.handle[]!=C_NULL || error("cuDSS workspace closed")
    A===s.cache.work.direct.A || error("Use a separate cuDSS workspace per cache")
    stream!(s)
    t=time_ns()
    pack!(s,nonzeros(A))
    copyto!(s.values,s.valhost)
    CUDA.synchronize()
    t1=time_ns()
    if !s.analysed[]
        run!(s,ANALYSE)
        CUDA.synchronize()
        s.analysed[]=true
    end
    t2=time_ns()
    phase = s.ready[] ? REFACTOR : FACTOR
    s.ready[]=false
    run!(s,phase)
    CUDA.synchronize()
    i=info(s)
    i==0 || error("cuDSS numerical failure $i")
    s.ready[]=true
    s.timings .= ((t1-t)*1e-9,(t2-t1)*1e-9,(time_ns()-t2)*1e-9)
    nothing
end
function solve!(s,z,y)
    s.ready[] || error("cuDSS needs a numerical factorisation")
    @. s.bhost=s.scale*y
    copyto!(s.b,s.bhost)
    run!(s,SOLVE)
    copyto!(s.xhost,s.x)
    z.=s.xhost
    nothing
end
end
