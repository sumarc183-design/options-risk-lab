# Options Risk Lab

Does a stochastic volatility model improve the pricing and hedging of SPX options after trading costs?

This study will compare Black–Scholes with a single daily volatility, Black–Scholes with an SVI volatility smile, and Heston. The key test is whether a better fit to today's quotes also reduces subsequent hedging losses. All three models will face the same contracts, observation times and trading costs.

**Status** — Daily chain ingestion is available for development years. Model comparisons are pending.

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

## Run locally

Use Python 3.12 and uv from the repository root. Tests generate their own inputs.

```sh
uv sync --locked
uv run --frozen pytest -q
uv run --frozen python -m options_lab.ingest 2017
```

Supply twelve monthly files under `data/raw/spx_eod_YYYY/spx_eod_YYYYMM.txt`. The loader accepts 2015–2018 only. It checks filenames, column consistency, quote dates, session membership and daily spot consistency. Missing sessions remain visible in the manifest. Each file and the typed Parquet output have a SHA-256 digest in `data/staging/YYYY/manifest.json`.

The reference calendar uses QuantLib's NYSE sessions as a proxy for US market days. Early closes follow the exchange schedules for [2015–2016](https://ir.theice.com/press/news-details/2014/NYSE-Group-2016-Holiday-Calendar-and-Early-Closings/default.aspx), [2017](https://ir.theice.com/press/news-details/2016/NYSE-Group-Announces-2017-Holiday-and-Early-Closings-Calendar/default.aspx) and [2018](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).
