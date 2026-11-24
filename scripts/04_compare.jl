# 10-year simulations on common paths: SDDP policy, perfect foresight, rolling-horizon MPC, rule curve; EVPI and VSS with paired errors.
include("common.jl")
p = load_params(ROOT)
n = parse(Int, get(ENV, "N_PATHS", "300")); T = 520
model = build_sddp(p)
SDDP.read_cuts_from_file(model, resdir("cuts_neutral.json"))
lam = JSON3.read(read(resdir("lambda_T.json"), String)).lambda_T
L0 = p.level_seasonal[1]
reg, idx = paths(p, n, T; seed = 2026)
rev_s, Lend_s, Lpath = simulate_policy(model, p, reg, idx)
names = ["SDDP", "perfect foresight", "MPC (expected-value, rolling)", "MPC (regime held, rolling)", "rule curve"]
res = Dict(k => Float64[] for k in names)
ann = Dict(k => Float64[] for k in names)
term(Lend) = (Lend - L0) * lam / 1000
vals = Vector{Dict{String,Tuple{Float64,Vector{Float64}}}}(undef, n)
Threads.@threads for i in 1:n
    infl = [p.noise[mod1(s, 52)][idx[i, s]] for s in 1:T]
    r_pf, L_pf = pf_run(p, reg[i, :], infl, L0; terminal_value = lam)
    r_mpc, L_mpc = mpc_run(p, reg[i, :], infl, L0)
    r_mpc2, L_mpc2 = mpc_run(p, reg[i, :], infl, L0; expected_prices = false)
    r_rc, L_rc = rule_curve_run(p, reg[i, :], infl, L0)
    d = Dict{String,Tuple{Float64,Vector{Float64}}}()
    for (k, r, L) in (("SDDP", rev_s[i, :], Lend_s[i]), ("perfect foresight", r_pf, L_pf), ("MPC (expected-value, rolling)", r_mpc, L_mpc), ("MPC (regime held, rolling)", r_mpc2, L_mpc2), ("rule curve", r_rc, L_rc))
        d[k] = ((sum(r) + term(L)) / (T / 52), [sum(r[(y-1)*52+1:y*52]) for y in 1:10])
    end
    vals[i] = d
end
for i in 1:n, k in names
    push!(res[k], vals[i][k][1])
    append!(ann[k], vals[i][k][2])
end
se(x) = std(x) / sqrt(length(x))
rows = DataFrame(strategy = String[], mean_meur_per_year = Float64[], se = Float64[], vs_sddp_meur = Float64[], vs_sddp_se = Float64[], vs_sddp_pct = Float64[])
for k in ["perfect foresight", "SDDP", "MPC (expected-value, rolling)", "MPC (regime held, rolling)", "rule curve"]
    d = res[k] .- res["SDDP"]
    push!(rows, (k, mean(res[k]), se(res[k]), mean(d), se(d), 100 * mean(d) / mean(res["SDDP"])))
end
CSV.write(resdir("compare_strategies.csv"), rows); show(rows; allcols = true); println()
evpi = mean(res["perfect foresight"] .- res["SDDP"]); vss = mean(res["SDDP"] .- res["MPC (expected-value, rolling)"])
JSON3.write(resdir("evpi_vss.json"), Dict("EVPI_meur_per_year" => evpi, "EVPI_se" => se(res["perfect foresight"] .- res["SDDP"]),
            "VSS_meur_per_year" => vss, "VSS_se" => se(res["SDDP"] .- res["MPC (expected-value, rolling)"]), "lambda_T" => lam, "paths" => n, "years" => 10))
CSV.write(resdir("annual_revenue_paths.csv"), DataFrame(Dict(Symbol(k) => v for (k, v) in ann)))
println("EVPI ", evpi, " VSS ", vss)
