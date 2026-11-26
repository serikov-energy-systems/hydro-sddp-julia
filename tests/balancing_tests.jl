using Test, Dates
include(joinpath(@__DIR__, "..", "src", "Balancing.jl"))
using .Balancing
const B = Balancing

sys = default_system()
hours = 0:23
toy = B.Day(Date(2025, 1, 1), 5200 .+ 900 .* sin.(2pi .* (hours .- 8) ./ 24), fill(800.0, 24),
            zeros(24), zeros(24))
req = (up = 500.0, down = 400.0)
wv = 90.0

@testset "balancing: clearing and real time" begin
    c = clear_co(sys, wv, toy, req)
    @test c.shortfall < 1e-6
    @test all(abs.(vec(sum(c.up; dims = 1)) .- req.up) .< 1e-4)          # exactly the requirement
    @test all(abs.(vec(sum(c.p; dims = 1)) .+ c.imports .- B.net(toy)) .< 1e-4)
    r = real_time(sys, wv, toy, c, toy)                                   # no forecast error
    @test r.cost <= c.cost * (1 + 2e-4)                                   # real time can only improve on the plan
    @test r.shed < 1e-6
    free = B.clear_energy(sys, wv, B.net(toy))
    @test free.cost <= c.cost * (1 + 2e-4)                                # a requirement cannot lower the cost
end

@testset "balancing: designs on a day with an error" begin
    e = B.Day(toy.date, toy.load, toy.wind, fill(300.0, 24), fill(-100.0, 24))
    c0 = B.clear_energy(sys, wv, B.net(toy))
    c1 = clear_co(sys, wv, toy, req)
    @test real_time(sys, wv, toy, c0, e).shed >= real_time(sys, wv, toy, c1, e).shed - 1e-6
    @test clear_perfect(sys, wv, toy, e).cost <= real_time(sys, wv, toy, c1, e).cost * (1 + 3e-4)
    c2, awards = clear_reserve_first(sys, wv, toy, req)
    @test all(c2.up .<= awards.up .+ 1e-4) && all(c2.dn .<= awards.down .+ 1e-4)
    @test sum(awards.up[:, 1]) >= req.up - 1e-4
    @test clear_energy_first(sys, wv, toy, req).cost >= c1.cost * (1 - 3e-4)
end

@testset "balancing: bids and prices" begin
    price = fill(100.0, 24)
    cc = sys.units[4]
    @test bid_nonconvex(cc, wv, price, :up) >= 0
    @test bid_nonconvex(cc, wv, fill(10.0, 24), :down) > 0              # must run at a loss to offer downward room
    c = clear_co(sys, wv, toy, req)
    p = prices(sys, wv, B.net(toy), c; req = req)
    @test length(p.energy) == 24 && all(p.up .>= -1e-6)
end
