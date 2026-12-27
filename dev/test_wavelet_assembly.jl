# Standalone CPU test of the fixed sparse map used by the GPU assembly.
module TestWaveletAssembly
using SparseArrays, LinearAlgebra, Random, Test
include("wavelet/basis.jl")

@testset "Weighted Galerkin assembly" begin
    rng=MersenneTwister(2015)
    for (n,k) in ((9,4),(33,10),(250,51))
        B=sprandn(rng,n,k,0.18)
        rows=sort!(randperm(rng,n)[1:div(n,2)])
        @test gather_rows(B,rows)==B[rows,:]
        @test_throws AssertionError gather_rows(B,[1,1])
        A,E=assembly_map(B)
        for _=1:3
            d=randn(rng,n)
            mul!(nonzeros(A),transpose(E),d)
            @test A ≈ transpose(B)*Diagonal(d)*B
        end
    end
end
end
