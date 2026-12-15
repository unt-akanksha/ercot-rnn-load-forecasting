# Project Proposal: When Do Recurrent Networks Earn Their Keep? Short-Term Electricity Demand Forecasting for the Texas Grid (ERCOT)

**Course:** ADTA 5560 Section 410 - Recurrent Neural Networks for Sequence Data (Fall 2026 8W2) · **Author:** Akanksha Tiwari (individual project) · **Date:** October 31, 2026

---

## 1. Data set essentials

**Data set at a glance.**

| Item | Value |
|---|---|
| Subject | Hourly electricity demand of the ERCOT grid (most of Texas) |
| Time span | 2019-01-01 00:00 to 2026-10-31 19:00 UTC (about 7.8 years) |
| Frequency | Hourly (a regularly spaced time series) |
| Observations | **68,660 hours** |
| Variables | **30** (1 target, 1 benchmark forecast, 21 weather, 5 calendar, 2 timestamps), about 2.06 million values |
| Target variable | `demand_mwh`: ERCOT hourly electricity demand in megawatthours (MWh) |
| Sources | (1) U.S. EIA Hourly Electric Grid Monitor, Form EIA-930 [7]; (2) ERA5 reanalysis weather [8] and (3) NOAA GFS archived weather forecasts, both via Open-Meteo [9] |
| Raw records | 137,185 EIA rows (demand and ERCOT forecast); 4 × 68,664 hourly ERA5 records; 4 × 48,960 hourly GFS forecast records |
| Submitted files | `Tiwari_ERCOT_dataset.zip`: the merged hourly CSV, a data dictionary (`README.md`), and all raw source files, unmodified |

**Why this data set.**
- **Official and reliable.** Demand comes from the U.S. Energy Information Administration's Form EIA-930, which grid
  operators submit to EIA every day [7]. It is a public government portal, not Kaggle or data.world, and the data was
  pulled directly through EIA's API on 2026-10-31.
- **Long, fine-grained, and nearly complete.** Nearly eight years of hourly data with only one missing demand hour
  gives enough history to train recurrent networks and to hold out a full year for testing.
- **A built-in professional benchmark.** The same source publishes ERCOT's own day-ahead demand forecast, so any model
  can be compared with the forecast the grid operator actually uses.
- **Rich enough to explain demand.** Joining hourly weather (actual and forecast) for four major Texas cities, plus
  calendar information, lets the project test what drives demand and when forecasts fail.
- **High stakes.** ERCOT serves about 90 percent of Texas's electric load on a grid with limited external
  connections [10], and it has faced extreme weather such as Winter Storm Uri in February 2021 [11, 12].

**Target variable.** `demand_mwh`, hourly ERCOT electricity demand (EIA type `D`, MWh), forecast at day-ahead
(next 24 hours) and week-ahead (next 168 hours) horizons.

| Quality check | Demand (`D`), target | ERCOT day-ahead forecast (`DF`), benchmark |
|---|---|---|
| Hours present / expected | 68,659 / 68,660 | 68,516 / 68,660 |
| Missing hours | 1 (0.001%) | 144 (0.21%), in 5 gaps of 24 to 48 h, between Dec 2025 and Oct 2026 |
| Duplicates, zero or negative values | none | none |
| Min / mean / max (MWh) | 27,449 / 49,838.1 / 91,075 | 27,872 / 50,050.7 / 92,091 |

The one missing demand hour is the first 1 AM hour of the 2021-11-07 daylight-saving fall-back night. During Winter
Storm Uri, recorded demand understates true demand because customers lost power (Section 2).

**Variables.** All 30 columns of the submitted data set are listed below; "Used" marks the variables the project
will use.

| # | Variable | Unit | Description | Source | Used |
|---|---|---|---|---|---|
| 1 | `timestamp_utc` | UTC | Hour of observation | EIA | Index |
| 2 | `timestamp_local` | Texas time | Same hour in `America/Chicago` time | Derived | Index |
| 3 | `demand_mwh` | MWh | Hourly ERCOT electricity demand | EIA (type `D`) | **Target** |
| 4 | `ercot_dayahead_forecast_mwh` | MWh | ERCOT's own day-ahead demand forecast | EIA (type `DF`) | Benchmark |
| 5–16 | `temp_c_<city>`, `dewpoint_c_<city>`, `rh_pct_<city>` | °C, °C, % | 2 m temperature, dew point, relative humidity for Houston, Dallas, San Antonio, Austin (12 columns) | ERA5 | Yes |
| 17–19 | `temp_c_mean`, `dewpoint_c_mean`, `rh_pct_mean` | °C, °C, % | Equal-weight mean of the four cities | ERA5, derived | Yes |
| 20–21 | `temp_c_gfs_fc_day1_mean`, `temp_c_gfs_fc_day2_mean` | °C | Temperature forecast made about 24 h / 48 h before the hour, four-city mean | GFS | Yes |
| 22–23 | `dewpoint_c_gfs_fc_day1_mean`, `dewpoint_c_gfs_fc_day2_mean` | °C | Dew point forecast, 24 h / 48 h ahead | GFS | Yes |
| 24–25 | `rh_pct_gfs_fc_day1_mean`, `rh_pct_gfs_fc_day2_mean` | % | Relative humidity forecast, 24 h / 48 h ahead | GFS | Yes |
| 26 | `local_hour` | 0–23 | Hour of day, Texas time | Derived | Yes |
| 27 | `day_of_week` | 0–6 | Day of week (0 = Monday) | Derived | Yes |
| 28 | `month` | 1–12 | Month | Derived | Yes |
| 29 | `is_weekend` | 0/1 | Saturday or Sunday | Derived | Yes |
| 30 | `is_us_federal_holiday` | 0/1 | U.S. federal holiday | Derived | Yes |

**Available at the source but not used:** EIA also reports ERCOT net generation (`NG`) and total interchange (`TI`),
and the raw EIA rows carry constant metadata fields (`respondent`, `respondent-name`, `type-name`, `value-units`).
Open-Meteo offers further variables (wind, solar radiation, precipitation) that may be added later if they prove useful.

**Weather data.** Hourly ERA5 reanalysis [8] and NOAA GFS archived forecasts, both retrieved from Open-Meteo [9], for
Houston, Dallas, San Antonio, and Austin, all inside the ERCOT region [10]. ERA5 is model reanalysis that assimilates
observations, not raw station readings. It covers 2019-01-01 to 2026-10-25 UTC; the last few days are missing because
of ERA5's publication delay. The GFS forecasts are the values predicted about one and two days before each hour, which
is the information a forecaster would really have. The archive starts in April 2021 for temperature and January 2024
for dew point and humidity. Open-Meteo data is free for academic use and licensed CC BY 4.0, and contains modified
Copernicus Climate Change Service information.

## 2. Why it matters and to whom

ERCOT manages the flow of electric power to more than 27 million Texas customers, about 90 percent of the
state's electric load, on a grid with limited external connections to the rest of North America [10]. Because
Texas cannot lean heavily on its neighbors, a demand forecast that is too low leaves the grid short of
generation, and one that is too high wastes money on reserves that are not needed.

The stakes are highest in extreme weather. During the February 2021 cold weather event (Winter Storm Uri), large
generation outages in Texas and the South Central U.S. led to widespread loss of power [11, 12]. Our data shows
the gap this left. On 15 February 2021, ERCOT's day-ahead forecast averaged 69,750.9 MWh per hour, but recorded
demand averaged only 50,151.8 MWh, consistent with load that could not be served. Demand keeps rising: in
our data, mean hourly demand grew from 43,797.6 MWh in 2019 to 55,713.4 MWh in 2025 (about 27%), and the highest
hour in our data (91,075 MWh) occurred in July 2026.

**Who uses these forecasts:** the grid operator (scheduling generation and reserves), market participants
(day-ahead bidding), utilities and retail electricity providers (purchasing and hedging), and policymakers and
regulators planning for resilience.

**Why RNNs, and why an honest test.** Demand has a strong daily cycle, a weekly cycle, and weather-driven,
nonlinear swings, which suits sequence models such as LSTMs and GRUs. But RNNs are not guaranteed to beat
simpler methods [6]. ERCOT's own day-ahead forecast is a strong, public benchmark, so this project can show where
RNNs add value and where they do not.

**What is new.** Unlike typical load-forecasting exercises, this project benchmarks RNNs against the grid operator's
own published forecast, feeds them the weather forecasts that would really have been available at forecast time,
and studies where they fail in extreme weather and under rapid demand growth.

## 3. Research questions

1. Do RNN models (LSTM, GRU, seq2seq with attention) beat seasonal-naive, statistical (ETS/SARIMAX),
   gradient-boosting, and zero-shot foundation-model baselines, and ERCOT's own day-ahead forecast,
   at day-ahead and week-ahead horizons?
2. Under what conditions do RNNs win or lose, in particular extreme heat and cold and the hours around peak demand?
3. How do model errors change over time as demand grows and shifts (drift), and does retraining help?
4. How much do weather inputs improve accuracy beyond lagged demand and calendar features?

## 4. Preliminary look at the data

- **Strong daily cycle, weaker weekly cycle.** Autocorrelation is 0.957 at 24 h and 0.864 at 168 h. Demand peaks
  around 18:00 and bottoms out around 04:00 local time. The weekday mean is 50,356.8 MWh vs 48,539.2 MWh on weekends.
- **Summer-driven seasonality.** Monthly mean demand ranges from 42,158.6 MWh (March) to 62,303.5 MWh (August),
  with a smaller winter bump.
- **Upward trend.** The annual mean rose about 27% from 2019 to 2025 (see Section 2), so models must cope with a
  moving demand level.

![Figure 1. ERCOT daily average demand, 2019 to 2026, with a 30-day rolling average.](reports/figures/01_daily_demand.png)

![Figure 2. Average demand by hour of day, weekdays vs weekends (Texas local time).](reports/figures/02_hourly_profile.png)

**Simple benchmarks on the most recent 365 days** (2025-10-31 20:00 to 2026-10-31 19:00 UTC):

| Benchmark | Hours | MAE (MWh) | RMSE (MWh) | MAPE |
|---|---|---|---|---|
| Seasonal naive, 24 h (same hour yesterday) | 8,760 | 2,376.0 | 3,316.6 | 4.21% |
| Seasonal naive, 168 h (same hour last week) | 8,760 | 4,501.0 | 6,148.5 | 7.98% |
| ERCOT day-ahead forecast (`DF`) | 8,616 | 1,098.7 | 1,550.5 | 1.92% |

ERCOT's own forecast has less than half the error of the 24-hour naive forecast. This is the bar a useful RNN
has to clear.

**Do weather inputs help?** We trained the same gradient-boosting model on lagged demand and calendar features,
with and without weather. Test period: 2025-10-31 to 2026-10-25, 8,620 hours. Adding weather reduced day-ahead
MAE from 2,094.8 to 1,143.7 MWh (45.4%) overall, by 18.8% in the hottest 5% of hours, and by 56.6% in the coldest
5%. Actual weather stood in for a perfect forecast, so these gains are an upper bound. Errors in the coldest hours
stayed high (MAE 2,031.8 MWh), which marks extreme cold as a likely failure case to study. We also found that
models working on raw MWh under-forecast recent demand by about 1,900 MWh on average, because demand had grown
beyond the training range. Scaling demand to its recent level removed most of this bias.

**A first RNN.** As a feasibility check, an LSTM encoder-decoder forecast each day at 10:00 Texas time on the previous
day, using real archived weather forecasts. Averaged over three random seeds, its day-ahead MAE was 1,750.6 MWh on the most
recent year: 45% lower than a naive forecast with the same timing (3,161.3 MWh) but 59% higher than ERCOT's own forecast (1,104.0 MWh).
Even with perfect weather, the LSTM's MAE (1,450.3 MWh) stays above ERCOT's, and it over-forecasts in the hottest
hours. ERCOT does not publish when its forecast is issued, so the 10:00 forecast time is a conservative assumption.
Closing this gap, and understanding where RNNs fall short, is the core of the project.

## 5. Brief literature review

**Load forecasting.** Short-term load forecasting is a mature field. Hong and Fan [4] review probabilistic electric
load forecasting, covering its main techniques, methodologies, evaluation metrics, common misunderstandings, and
research directions. Our preliminary check (Section 4) shows that weather is a major driver of ERCOT demand.

**Recurrent networks.** Long short-term memory (LSTM) networks [1] were designed to learn dependencies over long
time lags, which plain RNNs struggle with. The gated recurrent unit and the RNN encoder-decoder [2] map an input
sequence to an output sequence. Attention [3] lets the decoder focus on the most relevant input positions instead
of a single fixed-length summary. Together these give the LSTM, GRU, and seq2seq-with-attention models we will compare.
In load forecasting, Kong et al. [5] showed that an LSTM outperformed competing methods for short-term load
forecasting of individual households. Hewamalage, Bergmeir, and Bandara [6] give a broad empirical review of RNNs
for time series forecasting. They find RNNs are competitive in many situations but "no silver bullets" against
statistical methods such as ETS and ARIMA, and that clear guidance on when RNNs win is still missing.

**Foundation models.** Chronos [13] pretrains transformer language models on time series that have been scaled
and quantized into tokens, and reports strong zero-shot forecasting on unseen datasets. These models are a new,
low-effort baseline that any task-specific RNN should now be compared against.

**Gap.** Hewamalage et al. [6] note that there are no established guidelines for when RNNs outperform simpler
methods. This project addresses that question for one high-stakes system, ERCOT. It uses the same splits and
metrics for every model, baselines tuned with the same effort as the RNNs, and ERCOT's own published day-ahead
forecast as a reference. It focuses on the conditions where RNNs fail (extreme heat and cold, demand growth) as well
as where they succeed.

## References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
   https://doi.org/10.1162/neco.1997.9.8.1735
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014).
   Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings
   of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734).
   https://doi.org/10.3115/v1/D14-1179
3. Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and
   translate. *International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1409.0473
4. Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: A tutorial review. *International Journal
   of Forecasting*, 32(3), 914–938. https://doi.org/10.1016/j.ijforecast.2015.11.011
5. Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load
   forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid*, 10(1), 841–851.
   https://doi.org/10.1109/TSG.2017.2753802
6. Hewamalage, H., Bergmeir, C., & Bandara, K. (2021). Recurrent neural networks for time series forecasting:
   Current status and future directions. *International Journal of Forecasting*, 37(1), 388–427.
   https://doi.org/10.1016/j.ijforecast.2020.06.008
7. U.S. Energy Information Administration. (n.d.). *About the EIA-930 data* (Hourly Electric Grid Monitor).
   https://www.eia.gov/electricity/930-content/about.html. Data via EIA Open Data API v2, route
   `electricity/rto/region-data`, retrieved 2026-10-31.
8. Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the
   Royal Meteorological Society*, 146(730), 1999–2049. https://doi.org/10.1002/qj.3803
9. Zippenfenig, P. (2024). *Open-Meteo.com Weather API* (Version 1.4.0) [Computer software]. Zenodo.
   https://doi.org/10.5281/zenodo.7970649
10. ERCOT. (2025, November). *ERCOT Grid Insights: About ERCOT*.
    https://www.ercot.com/files/docs/2025/11/24/ERCOT-Grid-Insights-About-ERCOT.pdf
11. FERC, NERC, and Regional Entity Staff. (2021, November). *The February 2021 Cold Weather Outages in Texas and
    the South Central United States*. https://www.nerc.com/pa/rrm/ea/Documents/February_2021_Cold_Weather_Report.pdf
12. Busby, J. W., Baker, K., Bazilian, M. D., Gilbert, A. Q., Grubert, E., Rai, V., Rhodes, J. D., Shidore, S.,
    Smith, C. A., & Webber, M. E. (2021). Cascading risks: Understanding the 2021 winter blackout in Texas.
    *Energy Research & Social Science*, 77, 102106. https://doi.org/10.1016/j.erss.2021.102106
13. Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H., Shchur, O., Rangapuram, S. S.,
    Pineda Arango, S., Kapoor, S., Zschiegner, J., Maddix, D. C., Wang, H., Mahoney, M. W., Torkkola, K.,
    Wilson, A. G., Bohlke-Schneider, M., & Wang, Y. (2024). Chronos: Learning the language of time series.
    *Transactions on Machine Learning Research*. https://arxiv.org/abs/2403.07815
