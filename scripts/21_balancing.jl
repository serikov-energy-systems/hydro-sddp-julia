# Reserve procurement and balancing under different market designs.
#   julia --project=. scripts/21_balancing.jl [days_per_season] [evaluation_scenarios] [wind_fleet_MW]
# Needs data/derived/no_netload.csv (scripts/prep_balancing.py). Writes results/balancing_*.csv.
include(joinpath(@__DIR__, "..", "src", "Balancing.jl"))
using .Balancing, CSV, DataFrames, Dates, Random, Statistics, JSON3
const B = Balancing
const ROOT = normpath(joinpath(@__DIR__, ".."))
const PER_SEASON = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5
const SCEN = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 25
const NSTOCH = 12
const WIND = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 3000.0   # wind fleet, MW
const TAG = WIND == 3000.0 ? "" : "_wind$(round(Int, WIND))"

sys = default_system()
days = load_days(joinpath(ROOT, "data", "derived", "no_netload.csv"); wind_fleet = WIND)
calib = [d for d in days if year(d.date) <= 2024]
test = [d for d in days if year(d.date) == 2025]
week(d) = min(div(dayofyear(d.date) - 1, 7) + 1, 52)

# ---------------- water values ----------------
demand = [mean(mean(B.net(d)) for d in calib if week(d) == k) for k in 1:52]
nz = CSV.read(joinpath(ROOT, "data", "derived", "inflow_noise.csv"), DataFrame)
shares = [Float64.(nz.inflow_gwh[nz.k .== k - 1]) for k in 1:52]
annual = sum(mean.(shares))
target = 0.7 * sum(demand) * 168                        # inflow covers 70% of the net demand
noise = [s .* (target / annual) for s in shares]
t0 = time()
wvm = water_value_model(sys, demand, noise)
import SDDP
Random.seed!(2)
sim = SDDP.simulate(wvm, 200, [:level])
filling = [median(s[k][:level].out for s in sim) / 10.0e3 for k in 1:52]
values = [water_value(wvm, k, k == 1 ? 0.6 : filling[k-1]) for k in 1:52]
CSV.write(joinpath(ROOT, "results", "balancing_water_values$TAG.csv"),
          DataFrame(week = 1:52, net_demand_mw = round.(demand), median_filling = round.(filling, digits = 3),
                    water_value = round.(values, digits = 2)))
sensitivity = DataFrame(week = Int[], filling = Float64[], water_value = Float64[])
for k in (1, 14, 27, 40), f in 0.2:0.15:0.8
    push!(sensitivity, (k, f, round(water_value(wvm, k, f), digits = 2)))
end
CSV.write(joinpath(ROOT, "results", "balancing_water_value_by_filling$TAG.csv"), sensitivity)
println("water values ", round(minimum(values), digits = 1), " to ", round(maximum(values), digits = 1),
        " EUR/MWh in ", round(time() - t0), " s")

# ---------------- test days and error scenarios ----------------
req99 = requirement(calib, 0.99)
println("requirement 99%: ", map(round, req99))
chosen = B.Day[]
for m in (1, 4, 7, 10)
    block = [d for d in test if month(d.date) == m && 8 <= dayofmonth(d.date) < 8 + PER_SEASON]
    append!(chosen, block)
end
season_distance(a, b) = min(abs(dayofyear(a.date) - dayofyear(b.date)), 365 - abs(dayofyear(a.date) - dayofyear(b.date)))
function draw(pool, day, n, seed)
    near = [d for d in pool if season_distance(d, day) <= 45 && d.date != day.date]
    return shuffle(MersenneTwister(seed), near)[1:n]
end

function settle(day, wv, c, req; co = false, pay = zeros(length(sys.units)))
    pr = prices(sys, wv, B.net(day), c; req = co ? req : nothing)
    profit = [pay[i] + sum((pr.energy[t] - B.cost(sys.units[i], wv)) * c.p[i, t] + pr.up[t] * c.up[i, t] * co +
                           pr.down[t] * c.dn[i, t] * co - sys.units[i].noload * c.u[i, t] -
                           sys.units[i].start * max(c.u[i, t] - c.u[i, t == 1 ? 24 : t - 1], 0.0) for t in 1:24)
              for i in eachindex(sys.units)]
    return (price = mean(pr.energy), price_max = maximum(pr.energy), reserve_up = mean(pr.up),
            reserve_down = mean(pr.down), make_whole = sum(max.(-profit, 0.0)))
end

function run_day(index, day)
    wv = values[week(day)]
    evalset = draw(test, day, SCEN, 1000 + index)
    stochset = draw(calib, day, NSTOCH, 2000 + index)
    rows = NamedTuple[]
    function record(design, c; paid = 0.0, pay = zeros(length(sys.units)), co = false, quantile_ = 0.99,
                    req = req99, seconds = 0.0)
        e = evaluate(sys, wv, day, c, evalset)
        r = real_time(sys, wv, day, c, day)                      # the error that happened on that day
        s = settle(day, wv, c, req; co = co, pay = pay)
        push!(rows, (date = day.date, design = design, quantile = quantile_, expected_cost = e.cost,
                     cost_p95 = e.cost_p95, realised_cost = r.cost, lost_load = e.shed, curtailed = e.surplus,
                     balancing_up = e.up, balancing_down = e.down, clearing_shortfall = c.shortfall,
                     energy_price = s.price, price_max = s.price_max, reserve_price_up = s.reserve_up,
                     reserve_price_down = s.reserve_down, make_whole = s.make_whole, reserve_bid_cost = paid,
                     seconds = seconds))
    end
    for q in (0.95, 0.99, 0.997)
        req = requirement(calib, q)
        t = time(); c = clear_co(sys, wv, day, req)
        record("co-optimised", c; co = true, quantile_ = q, req = req, seconds = time() - t)
        t = time(); c, a = clear_reserve_first(sys, wv, day, req)
        record("reserve first, bids with start-up and minimum output", c; paid = a.bid_cost, pay = a.pay, quantile_ = q,
               seconds = time() - t)
    end
    c, a = clear_reserve_first(sys, wv, day, req99; bid = bid_naive)
    record("reserve first, bids from marginal cost only", c; paid = a.bid_cost, pay = a.pay)
    t = time(); record("energy first", clear_energy_first(sys, wv, day, req99); seconds = time() - t)
    record("no reserve", B.clear_energy(sys, wv, B.net(day)); quantile_ = 0.0)
    t = time(); c = clear_stochastic(sys, wv, day, stochset; limit = 60.0)
    record("stochastic (benchmark)", c; quantile_ = 0.0, seconds = time() - t)
    perfect = [clear_perfect(sys, wv, day, e).cost for e in evalset]
    realised = clear_perfect(sys, wv, day, day).cost
    push!(rows, (date = day.date, design = "perfect forecast (bound)", quantile = 0.0, expected_cost = mean(perfect),
                 cost_p95 = quantile(perfect, 0.95), realised_cost = realised, lost_load = 0.0, curtailed = 0.0,
                 balancing_up = 0.0, balancing_down = 0.0, clearing_shortfall = 0.0, energy_price = NaN,
                 price_max = NaN, reserve_price_up = NaN, reserve_price_down = NaN, make_whole = NaN,
                 reserve_bid_cost = 0.0, seconds = 0.0))
    println(day.date, " done, water value ", round(wv, digits = 1)); flush(stdout)
    return rows
end

results = Any[]                                          # one thread: the solver is not safe to call from several
for i in eachindex(chosen)
    t = time()
    push!(results, run_day(i, chosen[i]))
    println("  ", round(time() - t), " s"); flush(stdout)
end
daily = DataFrame(reduce(vcat, results))
CSV.write(joinpath(ROOT, "results", "balancing_daily$TAG.csv"), daily)

# ---------------- timing: reserve bought once a week against every day ----------------
weekly_rows = NamedTuple[]
for m in (1, 4, 7, 10)
    first_day = findfirst(d -> d.date == Date(2025, m, 8), test)
    block = test[first_day:first_day+6]
    before = test[1:end][max(first_day - 7, 1):first_day-1]
    if length(before) < 7
        before = [d for d in calib if d.date >= Date(2024, 12, 25)]
    end
    forecast = mean(price_forecast(sys, values[week(d)], B.net(d)) for d in before)
    wv0 = values[week(block[1])]
    _, awards = clear_reserve_first(sys, wv0, block[1], req99; forecast = forecast)
    for (k, d) in enumerate(block)
        wv = values[week(d)]
        evalset = draw(test, d, SCEN, 3000 + 10m + k)
        for (name, c) in (("bought a week ahead", clear_reserve_first(sys, wv, d, req99; awards = awards)[1]),
                          ("bought day ahead", clear_reserve_first(sys, wv, d, req99)[1]),
                          ("co-optimised", clear_co(sys, wv, d, req99)))
            e = evaluate(sys, wv, d, c, evalset)
            push!(weekly_rows, (date = d.date, design = name, expected_cost = e.cost, lost_load = e.shed,
                                curtailed = e.surplus, clearing_shortfall = c.shortfall))
        end
    end
    println("week in month ", m, " done"); flush(stdout)
end
CSV.write(joinpath(ROOT, "results", "balancing_timing$TAG.csv"), DataFrame(weekly_rows))

# ---------------- summaries ----------------
summary = combine(groupby(daily, [:design, :quantile]),
                  :expected_cost => mean, :cost_p95 => mean, :realised_cost => mean, :lost_load => mean,
                  :curtailed => mean, :balancing_up => mean, :balancing_down => mean, :clearing_shortfall => mean,
                  :energy_price => mean, :reserve_price_up => mean, :reserve_price_down => mean,
                  :make_whole => mean, :reserve_bid_cost => mean, :seconds => mean, nrow => :days)
sort!(summary, :expected_cost_mean)
CSV.write(joinpath(ROOT, "results", "balancing_summary$TAG.csv"), summary)
show(stdout, MIME("text/plain"), summary[:, [:design, :quantile, :expected_cost_mean, :lost_load_mean,
                                             :curtailed_mean, :energy_price_mean, :make_whole_mean]]; allrows = true,
     allcols = true, truncate = 60)
println()
t = combine(groupby(DataFrame(weekly_rows), :design), :expected_cost => mean, :lost_load => mean,
            :curtailed => mean, :clearing_shortfall => mean)
println(t)
JSON3.write(joinpath(ROOT, "results", "balancing_meta$TAG.json"),
            (requirement_99 = req99, test_days = length(chosen), evaluation_scenarios = SCEN,
             stochastic_scenarios = NSTOCH, water_value_range = extrema(values), seconds = round(time() - t0)))
