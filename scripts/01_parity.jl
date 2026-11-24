# Parity of the JuMP/HiGHS LP with the scipy/HiGHS reference on the same inputs (objective, revenue, final level).
include("common.jl")
p = load_params(ROOT)
cases = JSON3.read(read(joinpath(ROOT, "results", "parity_cases.json"), String))
rows = DataFrame(case = String[], objective_python = Float64[], objective_julia = Float64[], rel_diff = Float64[], revenue_diff = Float64[], level_end_diff = Float64[])
for (name, c) in pairs(cases)
    prices = reduce(vcat, [permutedims(Float64.(r)) for r in c.prices])
    r = solve_det(p, prices, Float64.(c.inflow), c.L0; terminal_value = c.terminal_value)
    push!(rows, (String(name), c.objective, r.objective, abs(r.objective - c.objective) / abs(c.objective), abs(r.revenue - c.revenue), abs(r.L[end] - c.L_end)))
end
CSV.write(resdir("parity_lp.csv"), rows)
show(rows; allcols = true); println()
@assert all(rows.rel_diff .< 1e-6) "parity failed"
println("PARITY OK")
