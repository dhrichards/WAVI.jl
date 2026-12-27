using Test, LinearAlgebra, WAVI, MKL_jll, MPI
isdefined(@__MODULE__,:shelf_fixture) || include("test_patch_newton.jl")
isdefined(@__MODULE__,:ParallelPatchNewton) || include("ParallelPatchNewton.jl")
@testset "Automatic patch topology" begin
    pp = ParallelPatchNewton
    h = falses(144,104)
    h[35:102,35:84] .= true
    h[41:102,34] .= true
    h[46:102,33] .= true
    a = falses(size(h))
    @test isempty(pp.select_boxes(h,a))
    a[35:52,33:36] .= true
    a[95:97,33] .= true
    boxes = pp.select_boxes(h,a)
    @test length(boxes)==2
    offset = (8,12)
    moved = pp.select_boxes(circshift(h,offset),circshift(a,offset))
    @test moved==[(I .+ offset[1],J .+ offset[2]) for (I,J) in boxes]
    @test pp.merge_neighbours!([(5:28,5:28),(17:44,13:44)]) == [(5:44,5:44)]
end
@testset "Fixed history and rejected trial" begin
    m = shelf_fixture()
    old = copy(WAVI.Processes.get_start_guess(m))
    c = PatchNewton.Workspace(m)
    try
        @test_throws WAVI.Processes.SaturationConvergenceError ParallelPatchNewton.velocity!(c;max_steps=0)
        @test old==WAVI.Processes.get_start_guess(m)
        @test_throws ErrorException ParallelPatchNewton.velocity!(c;reuse=true)
        @test ParallelPatchNewton.velocity!(c).relative<1.e-8
        @test all(iszero,m.fracture.state.history)
        m.fracture.state.history .= 1.
        @test ParallelPatchNewton.velocity!(c).relative<1.e-8
        @test all(>(0.),m.fracture.state.opening_rate)
    finally
        PatchNewton.close!(c)
    end
end
