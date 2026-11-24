# Train the risk-neutral cyclic SDDP policy (weekly stages, 3 regimes, discount 0.90 per year); save convergence and cuts.
include("common.jl")
p = load_params(ROOT)
tl = parse(Float64, get(ENV, "TRAIN_SECONDS", "1500"))
model = build_sddp(p)
if get(ENV, "CONTINUE", "0") == "1" && isfile(resdir("cuts_neutral.json"))
    SDDP.read_cuts_from_file(model, resdir("cuts_neutral.json"))
end
SDDP.train(model; time_limit = tl, iteration_limit = 100_000, print_level = 1, log_file = resdir("train_log.txt"),
           stopping_rules = [SDDP.BoundStalling(200, 0.05)], cycle_discretization_delta = 0.1, parallel_scheme = SDDP.Threaded(),
           sampling_scheme = SDDP.InSampleMonteCarlo(max_depth = 156, terminate_on_dummy_leaf = false))
SDDP.write_cuts_to_file(model, resdir("cuts_neutral.json"))
lg = model.most_recent_training_results.log
CSV.write(resdir("convergence.csv"), DataFrame(iteration = 1:length(lg), bound = [l.bound for l in lg], simulation = [l.simulation_value for l in lg]))
println("bound ", SDDP.calculate_bound(model))
# terminal water value: mean marginal value at the start level in week 1, weighted by the stationary regime distribution
pj = JSON3.read(read(joinpath(ROOT, "data", "derived", "prices.json"), String))
stat = Float64.(pj.stationary)
L0 = p.level_seasonal[1]
wv = [water_values(model, (1, r), [L0])[1] for r in 1:3]
lam = sum(stat .* wv)
JSON3.write(resdir("lambda_T.json"), Dict("lambda_T" => lam, "by_regime" => wv, "L0" => L0))
println("lambda_T = ", lam, " EUR/MWh by regime ", wv)
