# Water value (marginal value of stored energy, EUR/MWh) by week, level and regime from the trained policy.
include("common.jl")
p = load_params(ROOT)
model = build_sddp(p)
SDDP.read_cuts_from_file(model, resdir("cuts_neutral.json"))
levels = collect(range(p.emin, p.emax; length = 40))
rows = DataFrame(week = Int[], regime = Int[], level_gwh = Float64[], water_value = Float64[])
for k in (1, 8, 14, 20, 27, 33, 40, 47), r in 1:3
    for (x, w) in zip(levels, water_values(model, (k, r), levels))
        push!(rows, (k, r, x, w))
    end
end
CSV.write(resdir("water_values.csv"), rows)
println(first(rows, 5))
