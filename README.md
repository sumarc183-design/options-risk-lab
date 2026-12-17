# Options Risk Lab

Does a stochastic volatility model improve the pricing and hedging of SPX options after trading costs?

This study will compare Black–Scholes with a single daily volatility, Black–Scholes with an SVI volatility smile, and Heston. The key test is whether a better fit to today's quotes also reduces subsequent hedging losses. All three models will face the same contracts, observation times and trading costs.

**Status** — Research design and data quality review. Model implementation and performance results are pending.

## Study design

| Period | Role |
| --- | --- |
| 2017 | Pilot audit of daily option chains before expanding the dataset |
| 2015–2018 | Development, including the pilot year |
| 2019 | Select settings and freeze the evaluation protocol |
| 2020–2023 | One final evaluation with annual breakdowns |

Pricing errors will be measured one and five trading days ahead. The hedging study will track net P&L, rebalancing costs and tail losses on matched positions. A C++ Monte Carlo implementation will provide a numerical check against semi-analytical prices. The risk study will compare full revaluation with Greek-based approximations and assess VaR and Expected Shortfall forecasts.

The protocol will specify the portfolio, transaction costs, risk forecasts and evaluation metrics before the final test. Any changes informed by test results will be labelled exploratory.

## Data and reproducibility

The intended source is [OptionsDX SPX daily option chains](https://www.optionsdx.com/product/spx-option-chain/). Vendor files, derived datasets and internal audit outputs stay local. The first audit checks trading dates, duplicate contracts, quote consistency and static arbitrage bounds. It also examines whether settlement conventions can be distinguished reliably.

See the [research plan in French](docs/plans/PLAN.md) for modelling choices, limitations and milestones.
