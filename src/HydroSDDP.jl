"""
HydroSDDP: weekly valuation of an aggregated Austrian storage-hydro system (reservoirs plus pumped storage).

Units: energy GWh, power GW, prices EUR/MWh, money million EUR (price x GWh / 1000).
Stage = one week with three load blocks (peak, shoulder, off-peak). State = reservoir level (GWh).
Uncertainty: price regime (Markov chain with three regimes, seasonal base price) and weekly inflow (the weather years
1997-2025 of the river-discharge model, independent of the regime).
"""
module HydroSDDP

using JuMP, HiGHS, JSON3, CSV, DataFrames, Random, Statistics
import SDDP

export Params, load_params, price, solve_det, build_sddp, simulate_policy, paths, mpc_run, rule_curve_run, pf_run,
       water_values, extensive_form, risk_measure

# ------------------------------------------------------------------------------------------------------------------
struct Params
    emin::Float64
    emax::Float64
    pturb::Float64
    ppump::Float64
    eta::Float64
    pump_week::Float64
    hours::Vector{Float64}
    base::Vector{Float64}              # seasonal base price by week of year k = 1..52 (EUR/MWh)
    rho::Vector{Float64}               # regime multipliers
    shape::Matrix{Float64}             # 52 x 3 block price relative to the weekly base
    P::Matrix{Float64}                 # regime transition matrix
    init::Vector{Float64}              # regime start distribution
    noise::Vector{Vector{Float64}}     # inflow support by week of year (GWh)
    level_seasonal::Vector{Float64}    # observed median level by week of year (GWh)
    net_seasonal::Vector{Float64}      # observed median net generation by week of year (GWh)
    discount::Float64                  # per cycle (year), on the edge from week 52 to week 1
end

function load_params(root::AbstractString; prices_file = "prices.json", annual_discount = 0.90,
                     emin = 270.0, emax = 2000.0, pturb = 4.63, ppump = 2.22, eta = 0.75, pump_week = 90.0)
    pj = JSON3.read(read(joinpath(root, "data", "derived", prices_file), String))
    nz = CSV.read(joinpath(root, "data", "derived", "inflow_noise.csv"), DataFrame)
    noise = [Float64.(nz.inflow_gwh[nz.k .== k - 1]) for k in 1:52]
    lv = CSV.read(joinpath(root, "data", "derived", "level_seasonal.csv"), DataFrame)
    nt = CSV.read(joinpath(root, "data", "derived", "net_seasonal.csv"), DataFrame)
    shape = reduce(vcat, [permutedims(Float64.(r)) for r in pj.shape])
    P = reduce(vcat, [permutedims(Float64.(r)) for r in pj.P])
    return Params(emin, emax, pturb, ppump, eta, pump_week, Float64.(pj.hours), Float64.(pj.base_seasonal), Float64.(pj.rho), shape, P,
                  Float64.(pj.init), noise, Float64.(lv.level_gwh), Float64.(nt.net_gwh), annual_discount)
end

"Block price (EUR/MWh) in week of year k (1-based), regime r, block b."
price(p::Params, k, r, b) = p.base[k] * p.rho[r] * p.shape[k, b]

# ------------------------------------------------------------------------------------------------------------------
# Deterministic LP
# ------------------------------------------------------------------------------------------------------------------
"""
    solve_det(p, prices, inflow, L0; terminal_value = 0.0, end_min = nothing)

Deterministic storage LP over T weeks. `prices` is T x 3 (EUR/MWh), `inflow` length T (GWh). Returns a NamedTuple with the
objective (million EUR, includes the terminal term), revenue, turbine g, pumping pump (T x 3), level L (end of week).
"""
function solve_det(p::Params, prices::AbstractMatrix, inflow::AbstractVector, L0::Real;
                   terminal_value::Real = 0.0, end_min = nothing)
    T, B = size(prices)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    @variable(m, 0 <= g[t = 1:T, b = 1:B] <= p.pturb * p.hours[b])
    @variable(m, 0 <= pu[t = 1:T, b = 1:B] <= p.ppump * p.hours[b])
    @variable(m, sp[1:T] >= 0)
    @constraint(m, [t = 1:T], sum(pu[t, :]) <= p.pump_week)
    @variable(m, p.emin <= L[1:T] <= p.emax)
    if end_min !== nothing
        set_lower_bound(L[T], max(p.emin, end_min))
    end
    @constraint(m, [t = 1:T], L[t] == (t == 1 ? L0 : L[t-1]) + inflow[t] - sum(g[t, :]) + p.eta * sum(pu[t, :]) - sp[t])
    @objective(m, Max, sum(prices[t, b] * (g[t, b] - pu[t, b]) for t in 1:T, b in 1:B) / 1000 + terminal_value * L[T] / 1000)
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL
    gv, pv = Array(value.(g)), Array(value.(pu))
    rev = sum(prices .* (gv .- pv)) / 1000
    return (objective = objective_value(m), revenue = rev, g = gv, pump = pv, L = Array(value.(L)))
end

# ------------------------------------------------------------------------------------------------------------------
# SDDP model
# ------------------------------------------------------------------------------------------------------------------
"Weekly policy graph: nodes (t, r), Markov regime chain, wrap-around edge from week 52 to week 1 with the discount factor."
function policy_graph(p::Params; cyclic::Bool = true, stages::Int = 52, regimes::Int = 3,
                      init = p.init, P = p.P)
    graph = SDDP.Graph((0, 0))
    for t in 1:stages, r in 1:regimes
        SDDP.add_node(graph, (t, r))
    end
    for r in 1:regimes
        SDDP.add_edge(graph, (0, 0) => (1, r), init[r])
    end
    for t in 1:stages-1, i in 1:regimes, j in 1:regimes
        SDDP.add_edge(graph, (t, i) => (t + 1, j), P[i, j])
    end
    if cyclic
        for i in 1:regimes, j in 1:regimes
            SDDP.add_edge(graph, (stages, i) => (1, j), p.discount * P[i, j])
        end
    end
    return graph
end

risk_measure(kind::Symbol; lambda = 0.5, beta = 0.1) = kind == :neutral ? SDDP.Expectation() :
    SDDP.EAVaR(lambda = lambda, beta = beta)

"""
    build_sddp(p; L0, risk = :neutral, cyclic = true, upper_bound = 1.0e5)

Builds the SDDP.jl policy graph. Money in million EUR, maximisation. Stage objective is the revenue of the week.
"""
function build_sddp(p::Params; L0 = p.level_seasonal[1], risk = SDDP.Expectation(), cyclic = true,
                    stages = 52, regimes = 3, noise = p.noise, init = p.init, P = p.P, upper_bound = 3.0e4)
    graph = policy_graph(p; cyclic = cyclic, stages = stages, regimes = regimes, init = init, P = P)
    return SDDP.PolicyGraph(graph; sense = :Max, upper_bound = upper_bound, optimizer = HiGHS.Optimizer) do sp, node
        t, r = node
        k = mod1(t, 52)
        @variable(sp, p.emin <= L <= p.emax, SDDP.State, initial_value = L0)
        @variable(sp, 0 <= g[b = 1:3] <= p.pturb * p.hours[b])
        @variable(sp, 0 <= pu[b = 1:3] <= p.ppump * p.hours[b])
        @variable(sp, spill >= 0)
        @constraint(sp, sum(pu) <= p.pump_week)
        @variable(sp, inflow)
        @constraint(sp, L.out == L.in + inflow - sum(g) + p.eta * sum(pu) - spill)
        SDDP.parameterize(sp, noise[k]) do w
            JuMP.fix(inflow, w)
        end
        SDDP.@stageobjective(sp, sum(price(p, k, r, b) * (g[b] - pu[b]) for b in 1:3) / 1000)
    end
end

"Common sample paths: regime chain from the Markov chain, inflow year drawn per week. Returns regimes (n x T) and noise index (n x T)."
function paths(p::Params, n::Int, T::Int; seed = 1, r0 = nothing)
    rng = MersenneTwister(seed)
    reg = zeros(Int, n, T)
    idx = zeros(Int, n, T)
    for i in 1:n
        r = r0 === nothing ? _draw(rng, p.init) : r0
        for s in 1:T
            k = mod1(s, 52)
            if s > 1
                r = _draw(rng, p.P[r, :])
            end
            reg[i, s] = r
            idx[i, s] = rand(rng, 1:length(p.noise[k]))
        end
    end
    return reg, idx
end

function _draw(rng, pr)
    u = rand(rng)
    c = 0.0
    for (i, x) in enumerate(pr)
        c += x
        u <= c && return i
    end
    return length(pr)
end

"Revenue (million EUR) of each stage, for given regime path and inflow path, using blocks prices."
inflow_of(p::Params, idx::AbstractVector{Int}) = [p.noise[mod1(s, 52)][idx[s]] for s in eachindex(idx)]

function prices_of(p::Params, reg::AbstractVector{Int})
    T = length(reg)
    return [price(p, mod1(s, 52), reg[s], b) for s in 1:T, b in 1:3]
end

"""
    simulate_policy(model, p, reg, idx) -> (revenue per path (n x T), final level (n))

Runs the SDDP policy on the given common paths (SDDP.Historical scenarios).
"""
function simulate_policy(model, p::Params, reg::Matrix{Int}, idx::Matrix{Int})
    n, T = size(reg)
    scen = [[((mod1(s, 52), reg[i, s]), p.noise[mod1(s, 52)][idx[i, s]]) for s in 1:T] for i in 1:n]
    sims = SDDP.simulate(model, n, [:L]; sampling_scheme = SDDP.Historical(scen), custom_recorders = Dict{Symbol,Function}())
    rev = zeros(n, T)
    Lend = zeros(n)
    Lpath = zeros(n, T)
    for i in 1:n
        for s in 1:T
            rev[i, s] = sims[i][s][:stage_objective]
            Lpath[i, s] = sims[i][s][:L].out
        end
        Lend[i] = sims[i][T][:L].out
    end
    return rev, Lend, Lpath
end

# ------------------------------------------------------------------------------------------------------------------
# Benchmarks on the same paths
# ------------------------------------------------------------------------------------------------------------------
"Perfect foresight over the whole horizon with terminal water value. Returns revenue per week (T) and final level."
function pf_run(p::Params, reg::AbstractVector{Int}, infl::AbstractVector, L0; terminal_value = 0.0)
    r = solve_det(p, prices_of(p, reg), infl, L0; terminal_value = terminal_value)
    rev = vec(sum((r.g .- r.pump) .* prices_of(p, reg), dims = 2)) ./ 1000
    return rev, r.L[end]
end

"""
Rolling-horizon deterministic planning (MPC): each week solve a `horizon`-week LP with expected inflow (mean by week of year),
the current regime held for the whole horizon, end level >= current level, apply the first week, observe.
"""
function mpc_run(p::Params, reg::AbstractVector{Int}, infl::AbstractVector, L0; horizon = 52, expected_prices = true)
    T = length(reg)
    mean_in = [mean(p.noise[k]) for k in 1:52]
    L = L0
    rev = zeros(T)
    for s in 1:T
        ks = [mod1(s + j - 1, 52) for j in 1:horizon]
        pr = if expected_prices            # expected-value problem: regime distribution propagated with the Markov chain
            dist = zeros(3); dist[reg[s]] = 1.0
            M = zeros(horizon, 3)
            for j in 1:horizon
                for b in 1:3
                    M[j, b] = sum(dist[r] * price(p, ks[j], r, b) for r in 1:3)
                end
                dist = vec(dist' * p.P)
            end
            M
        else                                # the current regime is held for the whole horizon
            [price(p, ks[j], reg[s], b) for j in 1:horizon, b in 1:3]
        end
        sol = solve_det(p, pr, mean_in[ks], L; end_min = min(L, p.emax))
        g, pu = sol.g[1, :], sol.pump[1, :]
        rev[s] = sum(price(p, mod1(s, 52), reg[s], b) * (g[b] - pu[b]) for b in 1:3) / 1000
        L = clamp(L + infl[s] - sum(g) + p.eta * sum(pu), p.emin, p.emax)   # spill when full
    end
    return rev, L
end

"""
Rule curve: release follows the observed seasonal net generation scaled by the level against the seasonal level (as in the
at-power-adequacy simulation); the energy of the week is placed in the highest-price blocks, pumping not used.
"""
function rule_curve_run(p::Params, reg::AbstractVector{Int}, infl::AbstractVector, L0; gamma = 1.0)
    T = length(reg)
    L = L0
    rev = zeros(T)
    for s in 1:T
        k = mod1(s, 52)
        ratio = clamp(L / p.level_seasonal[k], 0.4, 1.6)^gamma
        rel = max(0.0, min(p.net_seasonal[k] * ratio, L + infl[s] - p.emin, p.pturb * sum(p.hours) * 0.9))
        order = sortperm([price(p, k, reg[s], b) for b in 1:3]; rev = true)
        left = rel
        for b in order
            x = min(left, p.pturb * p.hours[b])
            rev[s] += price(p, k, reg[s], b) * x / 1000
            left -= x
        end
        L = clamp(L + infl[s] - (rel - left), p.emin, p.emax)
    end
    return rev, L
end

# ------------------------------------------------------------------------------------------------------------------
# Water values and extensive form
# ------------------------------------------------------------------------------------------------------------------
"Marginal water value (EUR/MWh) at level x in node (t, r): derivative of the value function (million EUR per GWh x 1000)."
function water_values(model, node, levels::AbstractVector)
    V = SDDP.ValueFunction(model; node = node)
    return [begin
                obj, dual = SDDP.evaluate(V, Dict(:L => x))
                dual[:L] * 1000
            end for x in levels]
end

"""
    extensive_form(p, T, regs, init, P, noise_support, noise_prob, L0)

Deterministic equivalent of the T-week acyclic problem on a small tree (regimes x inflow outcomes per stage), solved as one LP
with non-anticipativity by construction (one set of variables per tree node). Returns the optimal expected revenue.
"""
function extensive_form(p::Params, T::Int; regimes::Int, init, P, noise, L0)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    obj = AffExpr(0.0)
    # node = (t, history of (regime, outcome) indices); build recursively
    function build(t, hist, prob, Lprev, rprev)
        k = mod1(t, 52)
        for r in 1:regimes
            pr_r = t == 1 ? init[r] : P[rprev, r]
            pr_r == 0 && continue
            for (j, w) in enumerate(noise[k])
                pw = 1 / length(noise[k])
                g = @variable(m, [1:3], lower_bound = 0, upper_bound = 0)
                for b in 1:3
                    set_upper_bound(g[b], p.pturb * p.hours[b])
                end
                pu = @variable(m, [1:3], lower_bound = 0)
                for b in 1:3
                    set_upper_bound(pu[b], p.ppump * p.hours[b])
                end
                sp = @variable(m, lower_bound = 0)
                @constraint(m, sum(pu) <= p.pump_week)
                L = @variable(m, lower_bound = p.emin, upper_bound = p.emax)
                @constraint(m, L == Lprev + w - sum(g) + p.eta * sum(pu) - sp)
                pn = prob * pr_r * pw
                add_to_expression!(obj, pn * sum(price(p, k, r, b) * (g[b] - pu[b]) for b in 1:3) / 1000)
                t < T && build(t + 1, (hist..., (r, j)), pn, L, r)
            end
        end
    end
    build(1, (), 1.0, L0, 0)
    @objective(m, Max, obj)
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL
    return objective_value(m)
end

end # module
