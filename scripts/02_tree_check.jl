# SDDP against the extensive form on a small acyclic tree: 4 weeks, 3 price regimes, 2 inflow outcomes per week.
include("common.jl")
p = load_params(ROOT)
T = 4
noise = [[quantile(n, 0.25), quantile(n, 0.75)] for n in p.noise]
L0 = p.level_seasonal[1]
ef = extensive_form(p, T; regimes = 3, init = p.init, P = p.P, noise = noise, L0 = L0)
model = build_sddp(p; L0 = L0, cyclic = false, stages = T, noise = noise)
SDDP.train(model; iteration_limit = 3000, print_level = 0, stopping_rules = [SDDP.BoundStalling(300, 1e-8)])
lb = SDDP.calculate_bound(model)
rel = abs(lb - ef) / abs(ef)
println("extensive form ", ef, "  SDDP bound ", lb, "  rel diff ", rel)
CSV.write(resdir("tree_check.csv"), DataFrame(extensive_form = ef, sddp_bound = lb, rel_diff = rel, stages = T, leaves = 6^T))
@assert rel < 1e-4 "SDDP and extensive form differ"
println("TREE CHECK OK")
