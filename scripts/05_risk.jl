# Risk-averse policies (EAVaR) against the risk-neutral policy: distribution of annual revenue on common paths.
include("common.jl")
p = load_params(ROOT)
n = parse(Int, get(ENV, "N_PATHS", "300")); T = 520
tl = parse(Float64, get(ENV, "TRAIN_SECONDS", "900"))
reg, idx = paths(p, n, T; seed = 77)
settings = [("neutral", SDDP.Expectation()), ("EAVaR 0.5/0.1", risk_measure(:eavar; lambda = 0.5, beta = 0.1)), ("EAVaR 0.2/0.1", risk_measure(:eavar; lambda = 0.2, beta = 0.1))]
rows = DataFrame(policy = String[], mean_annual = Float64[], sd_annual = Float64[], p05_annual = Float64[], cvar10_annual = Float64[], mean_level = Float64[])
for (name, rm) in settings
    model = build_sddp(p)
    SDDP.train(model; risk_measure = rm, time_limit = tl, iteration_limit = 100_000, print_level = 0, stopping_rules = [SDDP.BoundStalling(200, 0.05)], cycle_discretization_delta = 0.1, parallel_scheme = SDDP.Threaded(), sampling_scheme = SDDP.InSampleMonteCarlo(max_depth = 156, terminate_on_dummy_leaf = false))
    rev, Lend, Lpath = simulate_policy(model, p, reg, idx)
    ann = vec([sum(rev[i, (y-1)*52+1:y*52]) for i in 1:n, y in 1:10])
    srt = sort(ann); k = max(1, ceil(Int, 0.1 * length(srt)))
    push!(rows, (name, mean(ann), std(ann), quantile(ann, 0.05), mean(srt[1:k]), mean(Lpath)))
    println(rows[end, :])
end
CSV.write(resdir("risk_policies.csv"), rows)
