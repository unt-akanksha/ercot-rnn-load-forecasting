# When Do Recurrent Networks Earn Their Keep? Day-Ahead Electricity Demand Forecasting for Texas (ERCOT)

Can recurrent neural networks trained only on **public data** forecast next-day hourly electricity demand on the
Texas grid well enough to compete with standard alternatives, and with the grid operator's own forecast?

This project benchmarks **LSTM, GRU, and LSTM-with-attention** sequence-to-sequence networks against naive
baselines, **SARIMAX**, **LightGBM**, and **ERCOT's published day-ahead forecast**. Every model uses one identical,
leak-free setup: same forecast time, same information, same tuning budget, same 8,448 test hours.

*Graduate final project, ADTA 5560 Recurrent Neural Networks for Sequence Data (Fall 2026). Author: Akanksha Tiwari.*

## Key results

Test year: 1 November 2025 to 24 October 2026, forecasts made at 10:00 local time for every hour of the next day,
using the weather **forecasts** available at that time.

| Model | MAE (MWh) | RMSE (MWh) | MAPE | Error vs best naive |
|---|---:|---:|---:|---:|
| ERCOT day-ahead forecast (operator benchmark) | 1,104.0 | 1,559.3 | 1.93% | −65% |
| **GRU (best RNN, chosen on validation)** | **1,550.9** | **2,137.3** | **2.69%** | **−51%** |
| LSTM + attention | 1,655.9 | 2,220.3 | 2.86% | −48% |
| LSTM | 1,657.3 | 2,224.6 | 2.88% | −48% |
| LightGBM | 2,017.8 | 2,695.2 | 3.50% | −36% |
| SARIMAX | 2,510.5 | 3,407.8 | 4.38% | −21% |
| Naive (latest same hour) | 3,161.3 | 4,485.1 | 5.54% | — |
| Naive (same hour last week) | 4,537.8 | 6,190.9 | 8.04% | +44% |

- **RNNs win among models built from public data.** The GRU's error is 23% below LightGBM's and 38% below SARIMAX's.
  Diebold-Mariano tests (Newey-West variance, small-sample correction, Holm adjustment) confirm the GRU's lead over
  every other model built here.
- **The grid operator still wins.** ERCOT's own forecast is 29% more accurate than the best RNN.
- **Better inputs matter more than a fancier network.** With the weather that actually happened instead of
  forecasts, the GRU's MAE drops to 1,261.8 MWh, so imperfect weather forecasts add about 23% to its error.
  Without any weather input, the LSTM's next-day error is almost 80% higher. Attention added nothing over a plain LSTM.
- **Cold snaps are the weak spot.** In the coldest 5% of hours every model's error is 1.6 to 2 times its average,
  ERCOT's included.
- **Week-ahead (no weather):** LSTM 3,634 MWh and LightGBM 3,644 MWh are effectively tied, both about 14% better
  than the naive forecast (4,242 MWh).
- **Value:** over a year, the GRU makes about 14,100 GWh less absolute forecast error than a naive forecast,
  worth up to about $536 million at 2025 ERCOT real-time prices (an upper bound; see report §5.7).

<p align="center">
  <img src="reports/figures/07_model_mae.png" width="49%" alt="Day-ahead MAE by model">
  <img src="reports/figures/09_peak_week.png" width="49%" alt="Forecasts in the week of the test-year peak">
</p>
<p align="center">
  <img src="reports/figures/06_temp_demand_curve.png" width="49%" alt="Demand vs temperature, 2019, 2022, 2025">
  <img src="reports/figures/10_mae_by_lead.png" width="49%" alt="MAE by lead time">
</p>

## Data

| Source | Content | Period |
|---|---|---|
| U.S. EIA Hourly Electric Grid Monitor (Form EIA-930, API v2) | ERCOT hourly demand (target) and ERCOT's day-ahead forecast (benchmark) | 2019-01 to 2026-10 |
| ERA5 reanalysis via Open-Meteo | Hourly temperature, dew point, relative humidity: Houston, Dallas, San Antonio, Austin | 2019-01 to 2026-10 |
| NOAA GFS archived forecasts via the Open-Meteo Previous Runs API | The same variables as forecast 1 and 2 days ahead (used at test time) | 2021-04 to 2026-10 |

68,660 hours in total. Data files are **not stored in this repository**; see [How to run](#how-to-run) to download them.

## Method in brief

- **Setup.** Forecast origin 15:00 UTC on day D-1 (10:00 Texas daylight time); score the next day's 24 hours
  (15 to 38 hours ahead). Train 2019 to Oct 2024 (50,897 hourly windows), validate on the next year (all tuning,
  early stopping, and model choice), test on the final year, untouched until every choice was fixed.
- **Level normalization.** Demand grew about 27% from 2019 to 2025, so all models work with demand divided by the
  mean of the previous 168 hours.
- **RNNs.** Encoder reads the previous week (168 hours of demand, weather, and calendar); decoder runs over the
  forecast horizon with weather forecasts and calendar. LSTM, GRU, and Luong attention variants; L1 loss, Adam,
  early stopping. 8 random hyperparameter trials per architecture, then 3 seeds of the best configuration averaged.
- **Benchmarks.** LightGBM (direct multi-horizon, 8 trials), regression with ARIMA(2,1,2) errors on log demand
  with Fourier and degree-hour terms, two naive forecasts, and ERCOT's own forecast.
- **Evaluation.** MAE, RMSE, MAPE, bias, overall and in the hottest/coldest 5% of hours, by month and lead time;
  Diebold-Mariano tests with Holm correction; Ljung-Box and residual diagnostics; economic value of the error volume.

Full details are in the [final report](report/Tiwari_ERCOT_Final_Report.pdf).

## How the project evolved (iterations)

Every iteration's code and saved results are in this repository. The full log of decisions, with dates and
evidence, is in [`docs/decisions.md`](docs/decisions.md), and the step-by-step tracker is [`work.html`](work.html)
(open it in a browser).

| # | Iteration | Code → results | What it showed |
|---|---|---|---|
| 1 | Data pull, quality checks, first EDA | `analysis/00`–`03` → `reports/data_report.json`, `eda.json` | Hourly series from 2019; strong 24 h and 168 h autocorrelation; 27% growth means models need level normalization |
| 2 | Does weather help? (LightGBM with vs without weather) | `analysis/04`, `05` → `reports/exog_check.json` | Weather cut day-ahead MAE by 45% overall and 57% in the coldest hours (upper bound, actual weather). Decision: weather goes into every model |
| 3 | RNN feasibility prototype | `analysis/06` → `reports/rnn/` | LSTM + weather reached MAE 1,082 vs ERCOT's 1,104, but with an easy setup: origin at local midnight (short lead) and actual weather. Promising, not yet fair |
| 4 | Realistic day-ahead RNN | `analysis/07`, `08` → `reports/rnn_da/` | Origin moved to 10:00 on D-1, real archived weather forecasts, 3 seeds: LSTM MAE 1,751 ± 18, 59% worse than ERCOT. The prototype's near-tie came mostly from its short lead time. This setup became the standard for every model |
| 5 | Final shared harness and benchmarks | `analysis/harness.py`, `09`, `10` → `reports/final/` | Naive, ERCOT, LightGBM (8 trials), SARIMAX (3 specifications) on identical hours |
| 6 | Final RNNs | `analysis/12` → `reports/final/rnn_tuning_*.json`, `preds/` | LSTM, GRU, attention: 8 trials each, best configuration × 3 seeds; GRU best on validation |
| 7 | EDA statistics, week-ahead horizon, evaluation, diagnostics | `analysis/11`, `13`–`15` → `reports/final/results.json`, figures | Significance tests, error by month, lead time and temperature, SARIMAX residual checks |
| 8 | End-to-end notebook | `notebooks/` | One notebook reproduces every final table and figure; a full retrain from scratch reproduced every result exactly |

## Repository layout

| Path | Contents |
|---|---|
| [`notebooks/Tiwari_ERCOT_RNN_Final.ipynb`](notebooks/Tiwari_ERCOT_RNN_Final.ipynb) | **The final analysis**, executed, with all outputs (source: `ercot_rnn_forecast.py`) |
| [`analysis/`](analysis/) | Development scripts for every iteration, numbered in the order they were written |
| [`reports/final/`](reports/final/) | Final tuning logs, hourly test predictions of every model (`preds/*.parquet`), `results.json` |
| [`reports/rnn/`](reports/rnn/), [`reports/rnn_da/`](reports/rnn_da/) | Results of the two exploratory RNN iterations |
| [`reports/figures/`](reports/figures/) | All figures |
| [`report/`](report/) | Final report (PDF and Word) |
| [`docs/`](docs/) | Proposal, report source (Markdown), and the decisions / AI-use log |
| [`tools/`](tools/) | Build scripts: notebook conversion, Word report, slides, submission package |

## How to run

1. Python 3.11, then the pinned packages:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Get the data. The data files are not in this repository. Create a free EIA API key at
   <https://www.eia.gov/opendata/>, put it in a `.env` file in the project root as `EIA_API_KEY=...`, then set
   `PULL_DATA = True` in the notebook's first code cell (or run `analysis/01_pull_eia.py`, `04_pull_weather.py`,
   and `07_pull_weather_forecasts.py`). Raw files are saved to `data/raw/`.
   The results here use data frozen on 31 October 2026; a fresh download covers different dates, so numbers will differ.
3. Open `notebooks/Tiwari_ERCOT_RNN_Final.ipynb` and run all cells. With `RETRAIN = False` (default) it loads the
   saved tuning logs and predictions and recomputes every table and figure in seconds. `RETRAIN = True` reruns all
   tuning and training (about 3 hours on an Apple M-series GPU).

## Tech stack

Python, PyTorch (Apple MPS), LightGBM, statsmodels, pandas, scikit-learn, matplotlib, Jupyter.

## Acknowledgements

Data: U.S. Energy Information Administration (public domain); ERA5 (Copernicus Climate Change Service) and NOAA GFS
via Open-Meteo (CC BY 4.0). Generative AI (Claude Code) was used as a coding and writing assistant; where and how
is logged in [`docs/decisions.md`](docs/decisions.md) and the report's Appendix B.
