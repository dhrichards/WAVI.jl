module WAVIMKLExt

using WAVI, SparseArrays
using MKL_jll: libmkl_rt
import WAVI.Processes: direct_backend, solve_direct!, backsolve!, release_direct!

# Use PARDISO's explicit 64-bit interface independently of Julia's BLAS.
# Each handle holds one symbolic analysis and the last factors until released.
mutable struct PardisoLU
    handle::Vector{Int64}
    opts::Vector{Int64}
    ptr::Vector{Int64}
    idx::Vector{Int64}
    perm::Vector{Int64}
    started::Bool
end

function direct_backend(::Val{:pardiso})
    opts=zeros(Int64,64)
    opts[1]=1    # user settings
    opts[2]=2    # fill-reducing nested dissection
    opts[8]=2    # iterative refinement limit
    opts[10]=13  # pivot perturbation
    opts[11]=1   # scaling
    opts[12]=2   # CSC(A) is CSR(transpose(A)), solve the transpose
    opts[13]=1   # numerical matching
    return finalizer(release_direct!,PardisoLU(zeros(Int64,64),opts,Int64[],Int64[],Int64[],false))
end

function run_phase!(d,phase,values,b,x)
    err=Ref{Int64}(0)
    n=length(d.ptr)-1
    ccall((:pardiso_64,libmkl_rt),Cvoid,
          (Ptr{Int64},Ref{Int64},Ref{Int64},Ref{Int64},Ref{Int64},Ref{Int64},
           Ptr{Float64},Ptr{Int64},Ptr{Int64},Ptr{Int64},Ref{Int64},Ptr{Int64},
           Ref{Int64},Ptr{Float64},Ptr{Float64},Ref{Int64}),
          d.handle,1,1,11,phase,n,values,d.ptr,d.idx,d.perm,1,d.opts,0,b,x,err)
    err[]==0 || error("PARDISO phase $phase failed with code $(err[])")
end

function solve_direct!(d::PardisoLU,x,A,r)
    if !d.started
        d.ptr=Int64.(A.colptr)
        d.idx=Int64.(rowvals(A))
        d.perm=zeros(Int64,length(x))
        d.started=true
        run_phase!(d,11,nonzeros(A),r,x)
    end
    run_phase!(d,23,nonzeros(A),r,x)
    return x
end

# No iterative refinement, since A may have changed since the factorisation.
function backsolve!(d::PardisoLU,x,A,r)
    refine=d.opts[8]
    d.opts[8]=0
    try
        run_phase!(d,33,nonzeros(A),r,x)
    finally
        d.opts[8]=refine
    end
    return x
end

function release_direct!(d::PardisoLU)
    if d.started
        d.started=false
        run_phase!(d,-1,zeros(1),zeros(1),zeros(1))
    end
end
end
