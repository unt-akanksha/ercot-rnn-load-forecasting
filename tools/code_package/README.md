# Forecasting ERCOT Hourly Electricity Demand with RNNs: Code, Outputs, and Data

Akanksha Tiwari · ADTA 5560 Section 410, Recurrent Neural Networks for Sequence Data (Fall 2026 8W2)

The notebook `Tiwari_ERCOT_RNN_Final.ipynb` holds the full analysis behind the final report and has been run, so
every output is saved in it:
- data loading and quality checks
- exploratory data analysis
- all models: naive baselines, ERCOT's own forecast, LightGBM, SARIMAX, LSTM, GRU, and LSTM with attention
- statistical tests and evaluation

## How to run

1. Install Python 3.11, then the pinned packages:
   ```
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Open `Tiwari_ERCOT_RNN_Final.ipynb` in Jupyter or VS Code from **this folder**, and run all cells.
   With the default settings it finishes in about 10–20 seconds.

### Run switches (first code cell)

| Switch | Default | Effect |
|---|---|---|
| `RETRAIN` | `False` | Loads the saved tuning logs and test predictions in `reports/final/`, which this same code produced, and recomputes every table, statistical test, and figure from them. `True` reruns all hyperparameter searches and model training: about 3 hours on an Apple M-series GPU, and much longer on a CPU. Verified on 2026-12-05: a `True` run started with `reports/` emptied regenerated every saved output, and `results.json` and all figures came out byte-identical. |
| `PULL_DATA` | `False` | Uses the data frozen on 2026-10-31 in `data/raw/`. `True` downloads fresh data and needs a free EIA API key in a `.env` file (`EIA_API_KEY=...`). Fresh data changes the results. |
| `LGBM_JOBS` | `1` | LightGBM threads. On macOS, PyTorch and LightGBM bundle different OpenMP runtimes, and the kernel crashes if both start worker threads in one process. So with `RETRAIN = True` LightGBM runs single-threaded, and on macOS the notebook also keeps PyTorch's CPU work on one thread (section 10). The networks still train on the GPU. |

## Folder contents

| Path | Contents |
|---|---|
| `Tiwari_ERCOT_RNN_Final.ipynb` | The analysis notebook, executed, with all outputs |
| `requirements.txt` | Exact package versions used |
| `data/raw/` | **The data set the code reads**: the raw files exactly as downloaded on 2026-10-31 (see below) |
| `data/ercot_hourly_dataset.csv` | The same data merged into one table (68,660 hours × 30 columns), for inspection; the notebook rebuilds this table itself from `data/raw/` |
| `data/DATA_DICTIONARY.md` | Sources, licenses, and a description of every column |
| `reports/final/` | Saved outputs of the training runs: tuning logs (`*_tuning.json`, `sarimax_fit.json`), hourly test predictions of every model (`preds/*.parquet`), and all evaluation results (`results.json`) |
| `reports/figures/` | The 10 figures the notebook saves |
| `analysis/15_sarimax_diagnostics.py` | Standalone check that refits the chosen SARIMAX model, confirms its coefficients match the saved fit, and writes the residual diagnostics shown in notebook section 8.1 (`python analysis/15_sarimax_diagnostics.py`, about 30 s). It uses `analysis/harness.py`. |

## Data set (`data/raw/`)

| File | Source | Content |
|---|---|---|
| `eia930_erco_D_DF_hourly_20261031.csv` | U.S. EIA Hourly Electric Grid Monitor (Form EIA-930), API v2 | ERCOT hourly demand (`D`, the target) and ERCOT's day-ahead forecast (`DF`, the benchmark), MWh, UTC, 2019-01-01 to 2026-10-31 |
| `weather/openmeteo_era5_<city>_*.json` | Open-Meteo, ERA5 reanalysis | Hourly temperature, dew point, and humidity for Houston, Dallas, San Antonio, and Austin |
| `weather_forecast/openmeteo_gfs_prevruns_<city>_*.json` | Open-Meteo Previous Runs API, NOAA GFS | The same variables as forecast about 1 and 2 days ahead, from 2021-04-01 |

The raw files are never modified. Open-Meteo data is licensed CC BY 4.0.

## Notebook outline

0. How to run
1. Setup
2. Data acquisition
3. Data preparation and quality checks
4. Exploratory data analysis: central tendency and dispersion, cycles, weather, stationarity
5. Forecasting setup
6. Baselines
7. LightGBM
8. SARIMAX and its residual diagnostics
9. Week-ahead benchmarks
10. Recurrent neural networks (LSTM, GRU, attention)
11. Evaluation: accuracy tables, seed stability, Diebold-Mariano tests, Ljung-Box tests, errors by month and lead time, week-ahead results, economic value
12. Conclusions
