using Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
include(joinpath(@__DIR__, "..", "src", "HydroSDDP.jl"))
using .HydroSDDP, Statistics, Random, JSON3, CSV, DataFrames, JuMP
import SDDP
const ROOT = normpath(joinpath(@__DIR__, ".."))
resdir(f) = (mkpath(joinpath(ROOT, "results")); joinpath(ROOT, "results", f))
