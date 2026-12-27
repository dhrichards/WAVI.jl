using Test, WAVI

@testset "WAVI tests" begin
    @testset "Pos Fraction" begin
        @info "testing pos fraction"
        z=[-1.0 -1.0 -1.0;-1.0 1.0 -1.0;-1.0 -1.0 -1.0]
        pfh,pfu,pfv=WAVI.pos_fraction(z)
        @test pfh == [0.0 0.0 0.0;0.0 0.5 0.0;0.0 0.0 0.0]
        @test pfu == [0.0 0.0 0.0;0.0 0.25 0.0;0.0 0.25 0.0;0.0 0.0 0.0]
        @test pfv == [0.0 0.0 0.0 0.0;0.0 0.25 0.25 0.0;0.0 0.0 0.0 0.0]
    end

    @testset "Pos Fraction Mask Negative Outside" begin
        @info "testing pos fraction mask negative outside"
        z=[-1.0 -1.0 -1.0;-1.0 1.0 -1.0;-1.0 -1.0 -1.0]
        mask=[false false false; false true false; false false false]
        pfh,pfu,pfv=WAVI.pos_fraction(z,mask=mask)
        @test pfh == [0.0 0.0 0.0;0.0 1.0 0.0;0.0 0.0 0.0]
        @test pfu == [0.0 0.0 0.0;0.0 0.5 0.0;0.0 0.5 0.0;0.0 0.0 0.0]
        @test pfv == [0.0 0.0 0.0 0.0;0.0 0.5 0.5 0.0;0.0 0.0 0.0 0.0]
    end

    @testset "Pos Fraction Mask Positive Outside" begin
        @info "testing pos fraction mask positive outside"
        z=[1.0 1.0 1.0;1.0 1.0 1.0;1.0 1.0 1.0]
        mask=[false false false; false true false; false false false]
        pfh,pfu,pfv=WAVI.pos_fraction(z,mask=mask)
        @test pfh == [0.0 0.0 0.0;0.0 1.0 0.0;0.0 0.0 0.0]
        @test pfu == [0.0 0.0 0.0;0.0 0.5 0.0;0.0 0.5 0.0;0.0 0.0 0.0]
        @test pfv == [0.0 0.0 0.0 0.0;0.0 0.5 0.5 0.0;0.0 0.0 0.0 0.0]
    end

    @testset "Exact flotation and zero-contour orientation" begin
        f = WAVI.Utilities._quadrant_positive_area
        for T in (Float32,Float64)
            for z in (zero(T),-zero(T))
                @test f(z,T(0),T(0)) == 0
                @test f(z,T(-2),T(-1)) == 0
                @test f(z,T(1),T(2)) == 1
                @test f(z,T(1),T(0)) == f(z,T(0),T(1)) == 1
                @test f(z,T(-1),T(1)) == f(z,T(1),T(-1)) == T(.5)
                @test f(z,T(-1),T(2)) == f(z,T(2),T(-1)) == T(.75)
                @test f(z,T(-2),T(1)) == f(z,T(1),T(-2)) == T(.25)
            end
            @test f(T(-1),T(-1),T(7)) == T(.75)
            @test f(T(1),T(1),T(-7)) == T(.25)
            hf = T(1500)
            above(h) = WAVI.Processes._flotation_height(h,hf,8eps(T))
            @test above(nextfloat(hf)) == above(prevfloat(hf)) == above(hf) == 0
            @test above(hf+64eps(hf)) == 64eps(hf)
            @test above(hf-64eps(hf)) == -64eps(hf)
        end
        z = [0. -1. 0.; 2. 0. 2.; 0. -1. 0.]
        ph,pu,pv = WAVI.pos_fraction(z)
        @test ph[2,2] == .75
        @test all(q->all(t->0<=t<=1,q),(ph,pu,pv))
    end

    @testset "Height and volume above floatation" begin
        @info "testing height and volume above floatation functions"
        grid = Grid(nx = 20, ny = 25, dx = 1000., dy = 1000.)
        bed = -200.0 * ones(grid.nx, grid.ny)
        initial_conditions = InitialConditions(initial_thickness = 500.0*ones(grid.nx, grid.ny))
        model = Model(grid = grid, bed_elevation = bed, initial_conditions = initial_conditions)
        update_state!(model)
        @test volume_above_floatation(model.fields.gh.h, model.fields.gh.b, Ref(model.params), model.grid) ≈ (500.0 - (1028.0/918.0)*(200.0) ) .* 25 .* 20 .* 1000.0 .^2

    end
end
