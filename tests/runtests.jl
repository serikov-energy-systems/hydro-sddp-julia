using Test, JSON3, Statistics
import SDDP
include(joinpath(@__DIR__, "..", "src", "HydroSDDP.jl"))
using .HydroSDDP
const ROOT = normpath(joinpath(@__DIR__, ".."))

p = load_params(ROOT)

@testset "inputs" begin
    @test length(p.noise) == 52 && all(length(n) >= 29 for n in p.noise)
    @test all(sum(p.P, dims = 2) .≈ 1)
    @test sum(p.hours) ≈ 168
    @test all(p.shape * p.hours ./ 168 .≈ 1)
end

@testset "LP parity with the scipy reference (52 weeks)" begin
    c = JSON3.read(read(joinpath(ROOT, "results", "parity_cases.json"), String))
    for name in (:w52_tv0, :w52_tv60)
        k = c[name]
        prices = reduce(vcat, [permutedims(Float64.(r)) for r in k.prices])
        r = solve_det(p, prices, Float64.(k.inflow), k.L0; terminal_value = k.terminal_value)
        @test r.objective ≈ k.objective rtol = 1e-6
    end
end

@testset "SDDP equals the extensive form on a 3-week tree" begin
    T = 3
    noise = [[quantile(n, 0.25), quantile(n, 0.75)] for n in p.noise]
    L0 = p.level_seasonal[1]
    ef = extensive_form(p, T; regimes = 3, init = p.init, P = p.P, noise = noise, L0 = L0)
    model = build_sddp(p; L0 = L0, cyclic = false, stages = T, noise = noise)
    SDDP.train(model; iteration_limit = 2000, print_level = 0, stopping_rules = [SDDP.BoundStalling(200, 1e-8)])
    @test SDDP.calculate_bound(model) ≈ ef rtol = 1e-4
end

@testset "benchmarks respect the physics" begin
    reg, idx = paths(p, 2, 104; seed = 3)
    infl = [p.noise[mod1(s, 52)][idx[1, s]] for s in 1:104]
    rev, L = rule_curve_run(p, reg[1, :], infl, p.level_seasonal[1])
    @test all(rev .>= 0) && p.emin - 1e-6 <= L <= p.emax + 1e-6
    rev2, L2 = mpc_run(p, reg[1, 1:60], infl[1:60], p.level_seasonal[1]; horizon = 26)
    @test p.emin - 1e-6 <= L2 <= p.emax + 1e-6
    pf, _ = pf_run(p, reg[1, :], infl, p.level_seasonal[1])
    @test sum(pf) >= sum(rev) - 1e-6
end

include(joinpath(@__DIR__, "balancing_tests.jl"))
