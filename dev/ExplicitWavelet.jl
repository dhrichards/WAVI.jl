"""
Opt-in experimental GPU velocity solve for a fixed diagnostic WAVI state.
Load PatchNewton, ParallelPatchNewton and DeviceLU in the parent module.
Only the preconditioner uses the reduced space. The full fine-grid Newton
product and final unshifted force test retain all free velocities.
"""
module ExplicitWavelet
using WAVI, LinearAlgebra, SparseArrays
import CUDA
using CUDA: @cuda, CuArray, threadIdx, blockIdx, blockDim
import ..PatchNewton as PN
import ..ParallelPatchNewton as AP
import ..DeviceLU as DL
const P=WAVI.Processes
const W=WAVI.Wavelets
const U=WAVI.Utilities
include("wavelet/basis.jl")
include("wavelet/coarse.jl")
include("wavelet/shelf.jl")
include("wavelet/smoother.jl")
include("wavelet/tangent.jl")
include("wavelet/krylov.jl")
include("wavelet/solve.jl")
include("wavelet/refresh.jl")

# One rectangle enclosing the floating shelf. PN.make_patch reserves a
# four-cell halo inside this rectangle for the local Newton operator.
function shelf_box(floating,pad)
    pad>=4 || error("The shelf box needs at least a four-cell halo")
    cells=findall(floating)
    isempty(cells) && error("Cannot enrich an empty shelf")
    ntuple(2) do k
        i,j=extrema(x->x[k],cells)
        (1+4*fld(max(0,i-1-pad),4)):min(size(floating,k),4*cld(j+pad,4))
    end
end

"""
    workspace(m; levels=1, threshold=nothing, enrich=nothing, pad=8, restart=64)

Build the fixed basis from the current velocity of a CPU model. Keep material fields,
masks, device and task fixed. Call refresh! after updating geometry or fracture.
Defaults are tuned for the 1 km PIG case. Supply enrich=false for pure Haar.
Always release cuDSS resources with close! in a finally block.
"""
function workspace(m;levels=1,threshold=nothing,enrich=nothing,pad=8,restart=64)
    PN.MK===nothing && error("Load MKL_jll first")
    m.spec isa BasicSpec && m.fracture isa SaturationFracture && m.fracture.solver===:pardiso ||
        error("Expected a BasicSpec SaturationFracture model with solver=:pardiso")
    m.sliding_law isa WeertmanSlidingLaw && m.params.glen_n==3 &&
        m.params.glen_reg_strain_rate>0 && m.sliding_law.reg_speed>0 ||
        error("Expected regularised Weertman sliding and n=3")
    m.basal_hydrology isa P.NoHydrology && m.thermo_dynamics isa P.NoThermoDynamics ||
        error("Disable hydrology and thermodynamics")
    m.solver_params.super_implicitness==0 || error("Diagnostic velocity only")
    levels>=0 && restart>0 || error("Invalid level count or restart")
    st=m.fracture.state
    gh=m.fields.gh
    opening=any(>=(.5),st.history)
    use_shelf=isnothing(enrich) ? opening : enrich
    thr=isnothing(threshold) ? (opening ? 10. : 3.) : Float64(threshold)
    # Do not modify WAVI's native wavelet masks or solver parameters.
    mt=WAVI.@set m.fields.wu=deepcopy(m.fields.wu)
    mt=WAVI.@set mt.fields.wv=deepcopy(m.fields.wv)
    mt=WAVI.@set mt.fields.wu.levels=levels
    mt=WAVI.@set mt.fields.wv.levels=levels
    mt=WAVI.@set mt.solver_params.wavelet_threshold=thr
    floating=gh.mask .& (gh.grounded_fraction.==0)
    boxes=opening ? AP.auto_boxes(m) : AP.select_boxes(gh.mask,floating .& (gh.h .< 40);
        corner_size=(16,16),straight_size=(16,16))
    d=AP.device_cache(m)
    w=(;krylov(d;restart)...,cpu=P.tangent_workspace(m),geo=geometry(m))
    s=smoother(m)
    saved=(;thickness=copy(gh.h),cover=copy(st.cover),history=copy(st.history))
    c=use_shelf ? enriched_cache(mt,shelf_box(floating,pad),s) : coarse_cache(basis(mt))
    (;model=m,w,c,s=use_shelf ? c.sm : s,boxes,opening,saved,closed=Ref(false))
end

"""
    velocity!(ws; comm=nothing, reference=nothing, kwargs...)

Run on rank zero. MPI patch workers are optional and use ParallelPatchNewton's
worker protocol. If the initial guess differs from the previous equilibrium,
pass that equilibrium as reference. This entry point leaves activation and
transport to the caller. Refresh or rebuild after a geometry update.
"""
function velocity!(ws;comm=nothing,kwargs...)
    (;model,w,c,s,boxes,saved,opening)=ws
    ws.closed[] && error("Wavelet workspace is closed")
    isnothing(comm) || AP.MPI.Comm_rank(comm)==0 || error("Expected rank zero")
    st=model.fracture.state
    saved.thickness==model.fields.gh.h && saved.cover==st.cover && saved.history==st.history ||
        error("Changed geometry, cover or history requires refresh! or a new workspace")
    options=opening ? (;it=4,goal=.022,update=2,patchlimit=16) : (;it=3,goal=.015,update=7,patchlimit=40)
    solve_velocity!(model,w,c,s;comm,boxes,options...,kwargs...)
end

function close!(ws)
    if !ws.closed[]
        DL.close!(ws.c.lu)
        hasproperty(ws.c.b,:p) && P.release_direct!(ws.c.b.p.w.direct.solver)
        ws.closed[]=true
    end
    nothing
end
end
