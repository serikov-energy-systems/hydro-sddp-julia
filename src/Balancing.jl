"""
Balancing: reserve procurement and balancing energy in a stylised hydro-thermal-wind system.

Units: MW, MWh, EUR. One day of 24 hours. Hydro plants are priced at a water value taken from a weekly SDDP model
of an aggregated reservoir; thermal units have start-up costs, no-load costs and minimum output (the non-convex
parts). Load and wind forecast errors are real day-ahead errors of the five Norwegian bidding zones, scaled to the
system.

Market designs, all evaluated with the same real-time (balancing) model on the same error scenarios:
  :co        energy and reserve capacity cleared together
  :reserve_first   reserve capacity auction on daily bids, then the energy market with the awards fixed
  :energy_first    energy market without reserve, then units may be added and re-dispatched to hold the reserve
  :stochastic      two-stage stochastic clearing without a reserve requirement (benchmark)
  perfect forecast: the actual net load is known the day before (bound)
Real time: committed slow units move only within the reserve they were awarded; offline fast units that hold upward
reserve can be started; remaining gaps are lost load or curtailment.
"""
module Balancing

using JuMP, HiGHS, CSV, DataFrames, Dates, Random, Statistics
import SDDP

export Unit, System, default_system, Day, load_days, requirement, water_value_model, water_value,
       clear_co, clear_energy, clear_reserve_first, clear_energy_first, clear_stochastic, clear_perfect,
       real_time, prices, bid_nonconvex, bid_naive, price_forecast, Clearing, evaluate

const T = 24
const VOLL = 3000.0            # lost load
const CURTAIL = 50.0           # cost of curtailing wind or spilling surplus energy
const IMPORT = [(1000.0, 120.0), (1000.0, 180.0)]   # day-ahead only: (capacity, price)

struct Unit
    name::String
    pmax::Float64
    pmin::Float64
    mc::Float64                # marginal cost; for hydro it is replaced by factor * water value
    start::Float64
    noload::Float64            # per committed hour
    reserve::Float64           # largest reserve it can offer in one direction (MW)
    fast::Bool                 # can be started in real time; may hold upward reserve while offline
    hydro::Bool
    factor::Float64
end

struct System
    units::Vector{Unit}
end

function default_system()
    h(name, pmax, pmin, start, factor) = Unit(name, pmax, pmin, 0.0, start, 0.0, 0.4 * pmax, false, true, factor)
    t(name, pmax, pmin, mc, start, noload, res, fast) = Unit(name, pmax, pmin, mc, start, noload, res, fast, false, 1.0)
    return System([
        h("hydro 1", 3000.0, 900.0, 4000.0, 0.95),
        h("hydro 2", 2000.0, 700.0, 3000.0, 1.00),
        h("hydro 3", 1000.0, 400.0, 1500.0, 1.08),
        t("combined cycle 1", 800.0, 400.0, 75.0, 40000.0, 3000.0, 240.0, false),
        t("combined cycle 2", 600.0, 300.0, 85.0, 30000.0, 2500.0, 180.0, false),
        t("combined cycle 3", 400.0, 200.0, 95.0, 20000.0, 1800.0, 120.0, false),
        t("gas turbine 1", 300.0, 90.0, 130.0, 6000.0, 800.0, 300.0, true),
        t("gas turbine 2", 300.0, 90.0, 150.0, 6000.0, 800.0, 300.0, true),
        t("peaker", 200.0, 40.0, 220.0, 3000.0, 500.0, 200.0, true),
    ])
end

cost(u::Unit, wv::Float64) = u.hydro ? u.factor * wv : u.mc

# ------------------------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------------------------
struct Day
    date::Date
    load::Vector{Float64}      # day-ahead forecast (scaled)
    wind::Vector{Float64}
    load_error::Vector{Float64}   # actual - forecast
    wind_error::Vector{Float64}
end
net(d::Day) = d.load .- d.wind
neterr(d::Day) = d.load_error .- d.wind_error

"Complete days of the Norwegian series, scaled to a peak load of 9,000 MW and a wind fleet of 3,000 MW."
function load_days(path::AbstractString; peak = 9000.0, wind_fleet = 3000.0)
    df = CSV.read(path, DataFrame)
    stamp = DateTime.(first.(string.(df.ts_utc), 19), dateformat"yyyy-mm-dd HH:MM:SS")
    sl = peak / maximum(df.load_forecast)
    sw = wind_fleet / maximum(df.wind_actual)
    df.date = Date.(stamp)
    days = Day[]
    for g in groupby(df, :date)
        nrow(g) == T || continue
        push!(days, Day(g.date[1], sl .* g.load_forecast, sw .* g.wind_forecast,
                        sl .* (g.load_actual .- g.load_forecast), sw .* (g.wind_actual .- g.wind_forecast)))
    end
    return days
end

"Upward and downward reserve requirement: quantiles of the hourly net load error."
function requirement(days::Vector{Day}, q::Float64)
    e = reduce(vcat, neterr.(days))
    return (up = quantile(e, q), down = -quantile(e, 1 - q))
end

# ------------------------------------------------------------------------------------------------------------------
# Water values: weekly stochastic dual dynamic programme of the aggregated reservoir
# ------------------------------------------------------------------------------------------------------------------
"""
    water_value_model(demand, noise; capacity, iterations)

`demand[k]` is the mean net load (MW) of week k = 1..52 and `noise[k]` the equally likely weekly inflows (MWh).
Weekly stage, one state (stored energy), thermal units and imports as a convex supply curve. Two years are modelled
so that the values of the first year are little affected by the end.
"""
function water_value_model(sys::System, demand::Vector{Float64}, noise::Vector{Vector{Float64}};
                           capacity = 10.0e6, iterations = 150, end_value = 60.0, seed = 1)
    hydro_max = sum(u.pmax for u in sys.units if u.hydro) * 168 / 1000
    supply = [(u.pmax, u.mc + u.noload / u.pmax) for u in sys.units if !u.hydro]
    append!(supply, IMPORT)
    push!(supply, (2.0e4, VOLL))
    top = capacity / 1000                                      # the weekly model works in GWh and thousand EUR
    model = SDDP.LinearPolicyGraph(stages = 104, sense = :Min, lower_bound = -top * 500.0,
                                   optimizer = HiGHS.Optimizer) do sp, t
        k = mod1(t, 52)
        @variable(sp, 0 <= level <= top, SDDP.State, initial_value = 0.6 * top)
        @variable(sp, 0 <= g <= hydro_max)
        @variable(sp, spill >= 0)
        @variable(sp, 0 <= th[j = 1:length(supply)] <= supply[j][1] * 168 / 1000)
        @variable(sp, inflow >= 0)
        @constraint(sp, water, level.out == level.in + inflow - g - spill)
        @constraint(sp, g + sum(th) >= demand[k] * 168 / 1000)
        SDDP.parameterize(sp, noise[k] ./ 1000) do w
            fix(inflow, w; force = true)
        end
        terminal = t == 104 ? -end_value * level.out : 0.0
        SDDP.@stageobjective(sp, sum(supply[j][2] * th[j] for j in eachindex(supply)) + terminal)
    end
    Random.seed!(seed)
    SDDP.train(model; iteration_limit = iterations, print_level = 0)
    return model
end

"Water value (EUR/MWh) in week k of the first year at a filling share."
function water_value(model, k::Int, filling::Float64; capacity = 10.0e6)
    V = SDDP.ValueFunction(model; node = k)
    top = capacity / 1000
    h = 0.01 * top
    x = clamp(filling * top, h, top - h)
    lo, _ = SDDP.evaluate(V, Dict(:level => x - h))
    hi, _ = SDDP.evaluate(V, Dict(:level => x + h))
    return -(hi - lo) / (2h)
end

# ------------------------------------------------------------------------------------------------------------------
# Day-ahead clearing
# ------------------------------------------------------------------------------------------------------------------
struct Clearing
    u::Matrix{Float64}         # commitment (units x hours)
    p::Matrix{Float64}
    up::Matrix{Float64}        # awarded upward reserve
    dn::Matrix{Float64}
    imports::Vector{Float64}
    cost::Float64              # objective of the clearing problem
    shortfall::Float64         # unserved energy or reserve in the clearing (MWh)
end

new_model(gap = 1e-4, limit = 60.0) = (m = Model(HiGHS.Optimizer); set_silent(m);
    set_attribute(m, "mip_rel_gap", gap); set_attribute(m, "time_limit", limit); m)

function unit_variables!(m, sys; relax = false)
    n = length(sys.units)
    if relax
        @variable(m, 0 <= u[1:n, 1:T] <= 1)
    else
        @variable(m, u[1:n, 1:T], Bin)
    end
    @variable(m, 0 <= v[1:n, 1:T] <= 1)            # start-ups
    @variable(m, p[1:n, 1:T] >= 0)
    @constraint(m, [i = 1:n, t = 1:T], v[i, t] >= u[i, t] - (t == 1 ? u[i, T] : u[i, t-1]))   # cyclic day
    @constraint(m, [i = 1:n, t = 1:T], p[i, t] <= sys.units[i].pmax * u[i, t])
    @constraint(m, [i = 1:n, t = 1:T], p[i, t] >= sys.units[i].pmin * u[i, t])
    return u, v, p
end

generation_cost(sys, wv, u, v, p) = sum(cost(sys.units[i], wv) * p[i, t] + sys.units[i].start * v[i, t] +
                                        sys.units[i].noload * u[i, t] for i in eachindex(sys.units), t in 1:T)

"Reserve constraints: a unit holds upward reserve above its output (offline fast units up to their offer) and
downward reserve above its minimum output."
function reserve_constraints!(m, sys, u, p, up, dn)
    for (i, unit) in enumerate(sys.units), t in 1:T
        @constraint(m, up[i, t] <= unit.reserve)
        @constraint(m, dn[i, t] <= unit.reserve * u[i, t])
        @constraint(m, p[i, t] - dn[i, t] >= unit.pmin * u[i, t])
        if unit.fast
            @constraint(m, p[i, t] + up[i, t] <= unit.pmax)
        else
            @constraint(m, p[i, t] + up[i, t] <= unit.pmax * u[i, t])
        end
    end
end

"""
Energy market, with the reserve co-optimised (`req`), fixed (`fixed = (up, dn)`) or absent, optionally with a lower
bound on the commitment. `relax` solves the linear relaxation; `commit` fixes the commitment (used for prices).
"""
function clear_energy(sys, wv, demand::Vector{Float64}; req = nothing, fixed = nothing, floor_u = nothing,
                      commit = nothing, relax = false, return_model = false)
    n = length(sys.units)
    m = new_model()
    u, v, p = unit_variables!(m, sys; relax = relax || commit !== nothing)
    @variable(m, 0 <= imp[j = 1:2, t = 1:T] <= IMPORT[j][1])
    @variable(m, shed[1:T] >= 0)
    @variable(m, surplus[1:T] >= 0)
    @constraint(m, balance[t = 1:T], sum(p[:, t]) + sum(imp[:, t]) + shed[t] - surplus[t] == demand[t])
    @variable(m, up[1:n, 1:T] >= 0)
    @variable(m, dn[1:n, 1:T] >= 0)
    @variable(m, miss_up[1:T] >= 0)
    @variable(m, miss_dn[1:T] >= 0)
    if req !== nothing || fixed !== nothing
        reserve_constraints!(m, sys, u, p, up, dn)
    else
        fix.(up, 0.0; force = true)
        fix.(dn, 0.0; force = true)
    end
    if req !== nothing
        # exactly the requirement is bought: capacity beyond it is not available in real time
        @constraint(m, res_up[t = 1:T], sum(up[:, t]) + miss_up[t] == req.up)
        @constraint(m, res_dn[t = 1:T], sum(dn[:, t]) + miss_dn[t] == req.down)
    end
    if fixed !== nothing
        # awards are binding; the shortfall variable keeps the market feasible if they cannot all be honoured
        @variable(m, broken_up[1:n, 1:T] >= 0)
        @variable(m, broken_dn[1:n, 1:T] >= 0)
        @constraint(m, [i = 1:n, t = 1:T], up[i, t] + broken_up[i, t] == fixed.up[i, t])
        @constraint(m, [i = 1:n, t = 1:T], dn[i, t] + broken_dn[i, t] == fixed.down[i, t])
    end
    floor_u !== nothing && @constraint(m, [i = 1:n, t = 1:T], u[i, t] >= floor_u[i, t])
    commit !== nothing && fix.(u, commit; force = true)
    penalty = VOLL * sum(shed) + CURTAIL * sum(surplus) + VOLL * (sum(miss_up) + sum(miss_dn))
    if fixed !== nothing
        penalty += VOLL * (sum(m[:broken_up]) + sum(m[:broken_dn]))
    end
    @objective(m, Min, generation_cost(sys, wv, u, v, p) + sum(IMPORT[j][2] * imp[j, t] for j in 1:2, t in 1:T) + penalty)
    optimize!(m)
    @assert has_values(m) "no solution: $(termination_status(m))"
    return_model && return m
    short = sum(value.(shed)) + sum(value.(miss_up)) + sum(value.(miss_dn))
    if fixed !== nothing
        short += sum(value.(m[:broken_up])) + sum(value.(m[:broken_dn]))
    end
    return Clearing(round.(Array(value.(u))), Array(value.(p)), Array(value.(up)), Array(value.(dn)),
                    vec(sum(Array(value.(imp)); dims = 1)), objective_value(m), short)
end

clear_co(sys, wv, day::Day, req) = clear_energy(sys, wv, net(day); req = req)
clear_perfect(sys, wv, day::Day, e::Day) = clear_energy(sys, wv, net(day) .+ neterr(e))

"Marginal prices of energy and reserve with the commitment fixed at the clearing solution."
function prices(sys, wv, demand, c::Clearing; req = nothing)
    m = clear_energy(sys, wv, demand; req = req, commit = c.u, return_model = true)
    energy = [dual(m[:balance][t]) for t in 1:T]
    up = req === nothing ? zeros(T) : [dual(m[:res_up][t]) for t in 1:T]
    dn = req === nothing ? zeros(T) : [dual(m[:res_dn][t]) for t in 1:T]
    return (energy = energy, up = up, down = dn)
end

"Price forecast used to build bids: marginal prices of the relaxed energy-only market on the forecast."
function price_forecast(sys, wv, demand)
    m = clear_energy(sys, wv, demand; relax = true, return_model = true)
    return [dual(m[:balance][t]) for t in 1:T]
end

# ------------------------------------------------------------------------------------------------------------------
# Reserve bids from the unit's own problem
# ------------------------------------------------------------------------------------------------------------------
"Largest profit of one unit selling at the price forecast while holding `q` MW of one reserve product all day."
function self_schedule(unit::Unit, c::Float64, price, q, direction::Symbol)
    m = new_model(1e-6)
    @variable(m, u[1:T], Bin)
    @variable(m, 0 <= v[1:T] <= 1)
    @variable(m, p[1:T] >= 0)
    @constraint(m, [t = 1:T], v[t] >= u[t] - (t == 1 ? u[T] : u[t-1]))
    @constraint(m, [t = 1:T], p[t] <= unit.pmax * u[t])
    @constraint(m, [t = 1:T], p[t] >= unit.pmin * u[t])
    if direction == :down
        @constraint(m, [t = 1:T], u[t] >= (q > 0 ? 1 : 0))
        @constraint(m, [t = 1:T], p[t] - q >= unit.pmin * u[t])
    elseif unit.fast
        @constraint(m, [t = 1:T], p[t] + q <= unit.pmax)
    else
        @constraint(m, [t = 1:T], u[t] >= (q > 0 ? 1 : 0))
        @constraint(m, [t = 1:T], p[t] + q <= unit.pmax * u[t])
    end
    @objective(m, Max, sum((price[t] - c) * p[t] - unit.start * v[t] - unit.noload * u[t] for t in 1:T))
    optimize!(m)
    return objective_value(m)
end

"Daily capacity bid (EUR per MW and day): profit lost by holding the unit's full reserve offer, per MW."
function bid_nonconvex(unit::Unit, wv, price, direction::Symbol)
    c = cost(unit, wv)
    q = min(unit.reserve, unit.pmax - unit.pmin)
    q = unit.fast && direction == :up ? unit.reserve : q
    return max(self_schedule(unit, c, price, 0.0, direction) - self_schedule(unit, c, price, q, direction), 0.0) / q
end

"Hourly opportunity cost from the marginal cost alone: no start-up cost, no commitment decision."
function bid_naive(unit::Unit, wv, price, direction::Symbol)
    c = cost(unit, wv) + unit.noload / unit.pmax
    q = min(unit.reserve, unit.pmax - unit.pmin)
    if direction == :up
        unit.fast && return 0.0                                   # offline capacity has no forgone margin
        return sum(price[t] > c ? price[t] - c : (c - price[t]) * unit.pmin / q for t in 1:T)
    end
    return sum(price[t] > c ? 0.0 : (c - price[t]) * (unit.pmin + q) / q for t in 1:T)
end

"""
Reserve auction on daily blocks: each unit offers its reserve as one divisible block per direction at its bid; the
cheapest blocks that cover the requirement are accepted (a unit cannot sell more range than it has).
"""
function auction(sys, req, bids_up, bids_dn)
    n = length(sys.units)
    m = new_model()
    @variable(m, 0 <= a[1:n] <= 1)
    @variable(m, 0 <= b[1:n] <= 1)
    @variable(m, miss[1:2] >= 0)
    offer_up = [u.fast ? u.reserve : min(u.reserve, u.pmax - u.pmin) for u in sys.units]
    offer_dn = [min(u.reserve, u.pmax - u.pmin) for u in sys.units]
    @constraint(m, [i = 1:n], a[i] * offer_up[i] + b[i] * offer_dn[i] <=
                (sys.units[i].fast ? sys.units[i].pmax : sys.units[i].pmax - sys.units[i].pmin))
    @constraint(m, sum(offer_up[i] * a[i] for i in 1:n) + miss[1] >= req.up)
    @constraint(m, sum(offer_dn[i] * b[i] for i in 1:n) + miss[2] >= req.down)
    @objective(m, Min, sum(bids_up[i] * offer_up[i] * a[i] + bids_dn[i] * offer_dn[i] * b[i] for i in 1:n) +
               24 * VOLL * sum(miss))
    optimize!(m)
    up = [offer_up[i] * value(a[i]) for i in 1:n]
    dn = [offer_dn[i] * value(b[i]) for i in 1:n]
    pay = [bids_up[i] * up[i] + bids_dn[i] * dn[i] for i in 1:n]         # paid as bid, per unit and day
    return (up = repeat(up, 1, T), down = repeat(dn, 1, T), bid_cost = sum(pay), pay = pay)
end

"Reserve first: daily auction on bids from a price forecast, then the energy market with the awards fixed."
function clear_reserve_first(sys, wv, day::Day, req; bid = bid_nonconvex, forecast = nothing, awards = nothing)
    if awards === nothing
        price = forecast === nothing ? price_forecast(sys, wv, net(day)) : forecast
        awards = auction(sys, req, [bid(u, wv, price, :up) for u in sys.units],
                         [bid(u, wv, price, :down) for u in sys.units])
    end
    return clear_energy(sys, wv, net(day); fixed = awards), awards
end

"Energy first: the energy market alone, then the reserve with the committed units kept on."
function clear_energy_first(sys, wv, day::Day, req)
    first = clear_energy(sys, wv, net(day))
    return clear_energy(sys, wv, net(day); req = req, floor_u = first.u)
end

"""
Two-stage stochastic clearing: commitment of the slow units, day-ahead output and imports before the error is known,
output of all units and start of fast units after it. Returned reserve awards are the largest moves over the
scenarios, so that the real-time model can use them.
"""
function clear_stochastic(sys, wv, day::Day, scenarios::Vector{Day}; limit = 120.0)
    n, S = length(sys.units), length(scenarios)
    m = new_model(2e-3, limit)
    u, v, p = unit_variables!(m, sys)
    @variable(m, 0 <= imp[j = 1:2, t = 1:T] <= IMPORT[j][1])
    @variable(m, shed0[1:T] >= 0)
    @variable(m, surplus0[1:T] >= 0)
    @constraint(m, [t = 1:T], sum(p[:, t]) + sum(imp[:, t]) + shed0[t] - surplus0[t] == net(day)[t])
    fast = [i for i in 1:n if sys.units[i].fast]
    @variable(m, w[fast, 1:T, 1:S], Bin)
    @variable(m, 0 <= z[fast, 1:T, 1:S] <= 1)
    @variable(m, r[1:n, 1:T, 1:S] >= 0)
    @variable(m, shed[1:T, 1:S] >= 0)
    @variable(m, surplus[1:T, 1:S] >= 0)
    for (i, unit) in enumerate(sys.units), t in 1:T, s in 1:S
        on = unit.fast ? w[i, t, s] : u[i, t]
        @constraint(m, r[i, t, s] <= unit.pmax * on)
        @constraint(m, r[i, t, s] >= unit.pmin * on)
        @constraint(m, r[i, t, s] - p[i, t] <= unit.reserve + (unit.fast ? unit.pmax * (1 - u[i, t]) : 0.0))
        @constraint(m, p[i, t] - r[i, t, s] <= unit.reserve)
        if unit.fast
            @constraint(m, z[i, t, s] >= w[i, t, s] - (t == 1 ? w[i, T, s] : w[i, t-1, s]))
        end
    end
    @constraint(m, [t = 1:T, s = 1:S], sum(r[:, t, s]) + sum(imp[:, t]) + shed[t, s] - surplus[t, s] ==
                net(day)[t] + neterr(scenarios[s])[t])
    slow = [i for i in 1:n if !sys.units[i].fast]
    @objective(m, Min,
        sum(sys.units[i].start * v[i, t] + sys.units[i].noload * u[i, t] for i in slow, t in 1:T) +
        sum(IMPORT[j][2] * imp[j, t] for j in 1:2, t in 1:T) +
        sum(1e-3 * (cost(sys.units[i], wv) * p[i, t]) for i in 1:n, t in 1:T) + VOLL * sum(shed0) +
        (1 / S) * sum(sum(cost(sys.units[i], wv) * r[i, t, s] for i in 1:n, t in 1:T) +
                      sum(sys.units[i].start * z[i, t, s] + sys.units[i].noload * w[i, t, s] for i in fast, t in 1:T) +
                      sum(VOLL * shed[t, s] + CURTAIL * surplus[t, s] for t in 1:T) for s in 1:S))
    optimize!(m)
    @assert has_values(m) "no solution: $(termination_status(m))"
    U, P, R = round.(Array(value.(u))), Array(value.(p)), Array(value.(r))
    up = [max(maximum(R[i, t, :]) - P[i, t], 0.0) for i in 1:n, t in 1:T]
    dn = [max(P[i, t] - minimum(R[i, t, :]), 0.0) for i in 1:n, t in 1:T]
    for i in 1:n, t in 1:T
        if !sys.units[i].fast && U[i, t] > 0           # a committed slow unit may use its whole offer in real time
            up[i, t] = min(sys.units[i].reserve, sys.units[i].pmax - P[i, t])
            dn[i, t] = min(sys.units[i].reserve, P[i, t] - sys.units[i].pmin)
        elseif sys.units[i].fast
            up[i, t] = U[i, t] > 0 ? sys.units[i].pmax - P[i, t] : sys.units[i].reserve
            dn[i, t] = U[i, t] > 0 ? P[i, t] - sys.units[i].pmin : 0.0
        end
    end
    return Clearing(U, P, max.(up, 0.0), max.(dn, 0.0), vec(sum(Array(value.(imp)); dims = 1)), objective_value(m),
                    sum(value.(shed0)))
end

# ------------------------------------------------------------------------------------------------------------------
# Real time
# ------------------------------------------------------------------------------------------------------------------
"""
Balancing of one error scenario. Returns the total cost of the day (fuel and water of the actual output, start-up and
no-load cost of everything that ran, imports bought day ahead, lost load and curtailment) and the energy volumes.
"""
function real_time(sys, wv, day::Day, c::Clearing, e::Day)
    n = length(sys.units)
    m = new_model()
    @variable(m, r[1:n, 1:T] >= 0)
    fast = [i for i in 1:n if sys.units[i].fast]
    @variable(m, w[fast, 1:T], Bin)
    @variable(m, 0 <= z[fast, 1:T] <= 1)
    @variable(m, shed[1:T] >= 0)
    @variable(m, surplus[1:T] >= 0)
    for (i, unit) in enumerate(sys.units), t in 1:T
        if unit.fast
            avail = c.u[i, t] > 0 || c.up[i, t] > 1e-6
            @constraint(m, r[i, t] <= unit.pmax * w[i, t])
            @constraint(m, r[i, t] >= unit.pmin * w[i, t])
            avail || fix(w[i, t], 0.0; force = true)
            c.u[i, t] > 0 && fix(w[i, t], 1.0; force = true)       # committed day ahead: stays on
            @constraint(m, z[i, t] >= w[i, t] - (t == 1 ? w[i, T] : w[i, t-1]))
            # a started offline unit can always reach its minimum output
            room = c.u[i, t] > 0 ? c.p[i, t] + c.up[i, t] : max(c.up[i, t], unit.pmin)
            @constraint(m, r[i, t] <= room + 1e-6)
            @constraint(m, r[i, t] >= (c.p[i, t] - c.dn[i, t] - 1e-6) * w[i, t])
        else
            on = c.u[i, t]
            lo = on > 0 ? max(unit.pmin, c.p[i, t] - c.dn[i, t]) : 0.0
            hi = on > 0 ? min(unit.pmax, c.p[i, t] + c.up[i, t]) : 0.0
            set_lower_bound(r[i, t], min(lo, hi))
            set_upper_bound(r[i, t], max(lo, hi))
        end
    end
    demand = net(day) .+ neterr(e)
    @constraint(m, [t = 1:T], sum(r[:, t]) + c.imports[t] + shed[t] - surplus[t] == demand[t])
    slow_fixed = sum(sys.units[i].noload * c.u[i, t] +
                     sys.units[i].start * max(c.u[i, t] - c.u[i, t == 1 ? T : t - 1], 0.0)
                     for i in 1:n, t in 1:T if !sys.units[i].fast; init = 0.0)
    import_cost = sum(min(c.imports[t], IMPORT[1][1]) * IMPORT[1][2] +
                      max(c.imports[t] - IMPORT[1][1], 0.0) * IMPORT[2][2] for t in 1:T)
    @objective(m, Min, sum(cost(sys.units[i], wv) * r[i, t] for i in 1:n, t in 1:T) +
        sum(sys.units[i].start * z[i, t] + sys.units[i].noload * w[i, t] for i in fast, t in 1:T) +
        sum(VOLL * shed[t] + CURTAIL * surplus[t] for t in 1:T))
    optimize!(m)
    @assert has_values(m) "no real-time solution: $(termination_status(m))"
    R = Array(value.(r))
    return (cost = objective_value(m) + slow_fixed + import_cost, shed = sum(value.(shed)),
            surplus = sum(value.(surplus)), up = sum(max.(R .- c.p, 0.0)), down = sum(max.(c.p .- R, 0.0)))
end

"Mean over error scenarios of the real-time results of one clearing."
function evaluate(sys, wv, day::Day, c::Clearing, scenarios::Vector{Day})
    res = [real_time(sys, wv, day, c, e) for e in scenarios]
    costs = [r.cost for r in res]
    return (cost = mean(costs), cost_p95 = quantile(costs, 0.95), shed = mean(r.shed for r in res),
            surplus = mean(r.surplus for r in res), up = mean(r.up for r in res), down = mean(r.down for r in res))
end

end
