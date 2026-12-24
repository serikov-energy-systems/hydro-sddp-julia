# What is the water in Austria's storage hydro worth, and does a multi-stage stochastic policy beat simple planning? SDDP.jl on an aggregated reservoir system (v0.1)

[![tests](https://github.com/serikov-energy-systems/hydro-sddp-julia/actions/workflows/tests.yml/badge.svg)](https://github.com/serikov-energy-systems/hydro-sddp-julia/actions/workflows/tests.yml)

How should the stored energy of Austrian reservoirs and pumped storage be released over the year when neither the price nor the inflow of the coming weeks is known, what is a unit of stored water worth in each week, and how much does a stochastic policy gain over deterministic planning and over a fixed rule? The project solves a weekly storage problem with stochastic dual dynamic programming (SDDP.jl on JuMP and HiGHS), checks the Julia code against a Python/scipy implementation and against the extensive form of a small tree, and compares the policy with perfect foresight, rolling deterministic planning and a rule curve on the same 300 simulated ten-year paths.

This is a stylised study of one aggregated system with a price-taking operator, built on public ENTSO-E data and a river-discharge inflow model of an earlier project ([at-power-adequacy](https://github.com/serikov-energy-systems/at-power-adequacy)). It is not a model of a real operator and not an operating or trading tool.

Version 0.2 adds a study of reserve procurement and balancing under different market designs: [jump to v0.2](#v02-reserve-procurement-and-balancing-energy-under-different-market-designs).

**Main findings**
- **Perfect foresight is worth about 142 million EUR a year (12%), and a deterministic planner with the right expected prices captures all the rest.** On common paths the SDDP policy earns 1,159 million EUR a year (including the value of the change in stored energy at 131 EUR/MWh), perfect foresight 1,302, a rolling 52-week plan on expected prices 1,162 and a rolling plan that holds today's price regime for the whole year 963. The value of the stochastic solution is therefore not positive here: the expected-value planner is 3.0 million EUR a year (standard error 0.7) better than the SDDP policy, 0.3%, which is within what an incompletely converged policy explains. The large difference is to the planner that ignores the mean reversion of price regimes (-197 million EUR, -17%), and to a rule curve fitted to the observed seasonal release (-280 million EUR, -24%).
- **Water value depends on the price regime much more than on the level.** The marginal value of stored energy in week 1 ranges from 59 to 107 EUR/MWh in the low price regime and from 163 to 224 EUR/MWh in the high regime across the whole range of filling levels, and falls with the level inside each regime. It is highest in autumn (week 40; week 47 in the high price regime) and lowest in spring (week 20).
- **Risk aversion costs mean revenue and mostly moves water forward in time.** A policy that maximises a mix of the expectation and the average value at risk (`EAVaR`, weights 0.5 and 0.1) lowers the standard deviation of annual revenue from 375 to 263 million EUR, lifts the 5% quantile from 508 to 606 and the mean of the worst 10% of years from 493 to 579, and gives up 10.7% of mean annual revenue (1,168 to 1,044). It does so by keeping the reservoirs much lower on average (703 against 1,268 GWh). A second setting (weights 0.2 and 0.1) lowers the mean further to 1,003 without improving the worst-10% mean (577).
- **The Julia code reproduces the Python reference exactly and the extensive form closely.** The weekly LP gives the same objective as the scipy implementation to 6e-16 on four cases (52 and 520 weeks, with and without a terminal water value). On a 4-week tree with 3 price regimes and 2 inflows per week (1,296 scenarios) the SDDP upper bound is 174.4025 against 174.3994 for the extensive form, a relative difference of 1.8e-5 (the SDDP bound approaches the optimum from above).

## Results

**Strategies** on 300 common ten-year paths (`results/compare_strategies.csv`), million EUR per year including the terminal water value; standard errors of the paired differences to the SDDP policy in brackets

| Strategy | Mean | Difference to SDDP |
|---|---|---|
| Perfect foresight | 1,302 | +142 (0.9) |
| SDDP policy | 1,159 | 0 |
| Rolling plan, 52 weeks, expected prices | 1,162 | +3.0 (0.7) |
| Rolling plan, 52 weeks, current regime held | 963 | -197 (2.7) |
| Rule curve (observed seasonal release scaled by filling level) | 880 | -280 (2.4) |

![Strategies](figures/fig3_strategies.png)

**Convergence.** The policy was trained in two runs of 15 and 30 minutes (769 iterations in all, forward passes truncated at three years, eight threads). The upper bound from the cuts is 11,733 million EUR, which at a discount of 0.9 per year corresponds to about 1,173 million EUR a year against 1,159 simulated, a gap of 1.2%. The policy is not fully converged. The conversion divides by the sum of the discount factors and is an approximation because the first year and the terminal term differ.

![Convergence](figures/fig1_convergence.png)

**Water values** by week, level and price regime (`results/water_values.csv`)

![Water values](figures/fig2_water_values.png)

**Risk-averse policies** (`results/risk_policies.csv`), annual revenue over 300 ten-year paths, 600 seconds of training each

| Policy | Mean (million EUR) | Standard deviation | 5% quantile | Mean of worst 10% | Mean filling (GWh) |
|---|---|---|---|---|---|
| Risk-neutral | 1,168 | 375 | 508 | 493 | 1,268 |
| EAVaR 0.5 / 0.1 | 1,044 | 263 | 606 | 579 | 703 |
| EAVaR 0.2 / 0.1 | 1,003 | 250 | 599 | 577 | 621 |

![Annual revenue](figures/fig4_annual_revenue.png)

## Model

- **Stage and state.** One week, three load blocks per week (peak, Monday to Friday 08-20 with 60 hours; shoulder with 44 hours; off-peak with 64 hours). State: stored energy in GWh between 270 and 2,000 (the range of the ENTSO-E reservoir filling of 2019 to 2026). Decisions per block: turbine output and pumping, plus spill.
- **Limits from observed data.** Turbine power 4.63 GW (the highest hourly generation of reservoirs and pumped storage together), pumping power 2.22 GW (highest hourly pumping), at most 90 GWh of pumping electricity a week (about the 95th percentile of the weekly values, the maximum is 125), efficiency of pumping 0.75 as in the inflow balance of at-power-adequacy.
- **Inflow.** The weekly natural inflow of the 29 weather years 1997 to 2025 from the river-discharge model of at-power-adequacy (correlation 0.79 on a held-out year, mean 7.15 TWh a year), each year equally likely in every week.
- **Price.** Austrian day-ahead prices 2019 to 2026 (ENTSO-E, 411 complete weeks). The weekly base price follows a smoothed seasonal curve (62 to 118 EUR/MWh), multiplied by one of three regime factors (0.49, 1.03 and 2.27) that are terciles of the ratio of the weekly price to its seasonal value, with block shapes by season. The regime follows a Markov chain between weeks (probability of staying 0.87, 0.79 and 0.89). The correlation between the price anomaly and the observed inflow anomaly is 0.01 in the weeks where both exist, which supports drawing them independently.
- **Policy graph.** 52 weeks x 3 regimes, with an edge from week 52 back to week 1 whose probability carries a discount of 0.9 per year (about ten years of horizon).
- **Benchmarks.** Perfect foresight solves one LP over the ten years with a terminal water value of 131 EUR/MWh (the SDDP value of a unit of water at the start level, averaged over the stationary regime distribution); the other strategies are charged the same terminal value for the change in filling. The rolling plans solve a 52-week LP each week with the mean inflow, an end filling not below the current filling, and either prices propagated with the Markov chain or the current regime held. The rule curve takes the observed median weekly net generation, scales it by the filling against its seasonal value and puts it in the highest-price blocks.

## Limits

- Price-taking operator: no effect of the own dispatch on prices, which overstates the value of arbitrage and of perfect foresight. Aggregated system, no run-of-river generation, no reserve markets, no intraday variation inside the three blocks (which understates arbitrage). Weekly stages cannot represent the daily cycle of pumped storage beyond the three blocks.
- The price regimes are fitted to 2019 to 2026 including the years 2021 and 2022 (the high regime has a factor of 2.27); no sensitivity to a shorter price history has been run, and the discount of 0.9 per year is a modelling choice.
- Not fully converged (gap 1.2%), forward passes truncated at three years, one random path set per comparison. The negative value of the stochastic solution (-3.0, standard error 0.7) is of the same size as the convergence gap and should not be read as a result about SDDP in general.
- The risk-averse policies were trained for 600 seconds each and their convergence was not checked separately.
- The observed revenue of the Austrian plants was not compared with the model. The study is not a valuation of a real reservoir.
- Illustrative economics only; no financial advice.

## v0.2: reserve procurement and balancing energy under different market designs

When should reserve capacity be bought, together with energy or apart from it, and does it help if bids reflect start-up costs and minimum output? A stylised hydro-thermal-wind system is cleared day by day under several designs, and every design faces the same real-time balancing problem on the same real forecast errors. The code is [src/Balancing.jl](src/Balancing.jl).

**System.** Three hydro plants (6,000 MW) priced at a water value from a weekly SDDP model of one aggregated reservoir (10 TWh, inflow covering 70% of net demand, inflow shape from v0.1), three combined cycle units and three fast gas turbines (2,600 MW) with start-up costs, no-load costs and minimum output, and 2,000 MW of day-ahead imports. Load (peak 9,000 MW) and wind (3,000 or 6,000 MW) follow the day-ahead forecasts of the Norwegian bidding zones from ENTSO-E 2023-2025 (load NO1-NO5, wind NO1-NO4); the errors are the observed ones. The reserve requirement is a quantile of the net load error of 2023-2024 (99%: 570 MW upward and 482 MW downward; 1,003 and 789 with 6,000 MW wind).

**Designs.** Energy and reserve co-optimised; reserve first (daily auction of divisible capacity blocks, bids either from each unit's own commitment problem against a price forecast or from marginal cost alone, then the energy market with the awards fixed); energy first (units may then be added and re-dispatched to hold the reserve); two-stage stochastic clearing on 12 error scenarios as a benchmark; perfect forecast as a bound. In real time committed units move only within their awards and offline gas turbines holding upward reserve can start; what remains is lost load (3,000 EUR/MWh) or curtailment (50). 20 days of 2025 (five each in January, April, July and October), 30 error days of 2025 per day.

| Expected cost above the perfect-forecast bound | 3,000 MW wind | 6,000 MW wind |
|---|---|---|
| Stochastic clearing (benchmark) | 0.2% | 1.0% |
| Co-optimised, 99.7% requirement | 0.6% | 3.1% |
| Co-optimised, 99% | 1.0% | 3.8% |
| Reserve first, bids with start-up cost and minimum output, 99% | 1.3% | 5.3% |
| Reserve first, bids from marginal cost only, 99% | 1.3% | 4.9% |
| Energy first, 99% | 1.5% | 4.7% |
| Co-optimised, 95% | 4.0% | 10.1% |
| No reserve | 61% | 151% |

![Market designs](figures/fig_balancing_designs.png)

- **At the same requirement of 99%, co-optimisation is the cheapest design, and for reserve first the gap grows with wind.** Against co-optimisation at 99%, reserve first costs 0.35% more per day (paired t 4.5) and energy first 0.51% (t 7.6); with 6,000 MW wind 1.47% (t 2.8) and 0.84% (t 1.6, not significant).
- **Timing matters, mostly through the order of the markets.** Buying the reserve a week ahead instead of day ahead adds 0.28% (t 3.9; with more wind 0.94%, t 1.4), and day-ahead procurement before the energy market adds 0.39% (t 4.9; 1.27%, t 3.0) to co-optimisation (four weeks, seven days each).
- **The size of the requirement outweighs the design.** Moving from 95% to 99% saves 3 points of cost (6 with more wind), 99.7% saves more still at a lost load value of 3,000 EUR/MWh; a stochastic clearing without any requirement does better than all of them.
- **Richer bids did not help here.** With 3,000 MW wind all accepted blocks are bid at zero (offline gas turbines and hydro that runs anyway), so both bidding rules give the same awards. With 6,000 MW wind the bids that include start-up cost and minimum output cost 0.35% more than the marginal-cost bids: they are opportunity costs against a price forecast from the relaxed market, and a divisible daily block says nothing about which unit the energy market will need.
- **Non-convex costs show up in uplift.** With 6,000 MW wind the payments needed to cover units' losses at marginal prices are about 0.39 million EUR a day under co-optimisation and 0.61 million when reserve is bought first.

Limits of v0.2: one node, no network or cross-border balancing, one reserve product without activation bids or balancing prices, no strategic bidding, no intraday market (the whole day-ahead error reaches real time), the water value is fixed within a day, 20 test days, bids and prices computed for a system that is invented. It does not describe the Nordic balancing market or its rules.

```
python scripts/prep_balancing.py                              # ENTSO-E token in ENTSOE_TOKEN or ~/.entsoe_token
julia --project=. scripts/21_balancing.jl 5 30                # about 16 minutes
julia --project=. scripts/21_balancing.jl 5 30 6000
python scripts/figures_balancing.py
```

## Reproduce

```
python scripts/prep_inputs.py                 # inflow noise sets from at-power-adequacy
python scripts/download_prices.py             # ENTSO-E token in ~/.entsoe_token
python scripts/prep_prices.py
python scripts/00_make_parity_case.py         # Python reference solutions
julia --project=. scripts/01_parity.jl
julia --project=. scripts/02_tree_check.jl
TRAIN_SECONDS=900 julia -t 8 --project=. scripts/03_train.jl      # CONTINUE=1 to add iterations
julia -t 8 --project=. scripts/06_water_values.jl
N_PATHS=300 julia -t 8 --project=. scripts/04_compare.jl
TRAIN_SECONDS=600 julia -t 8 --project=. scripts/05_risk.jl
python scripts/make_figures.py
julia --project=. tests/runtests.jl
```

Code: MIT licence. Data keep the licences of their sources.
