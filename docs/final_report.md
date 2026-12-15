% title: When Do Recurrent Networks Earn Their Keep? Forecasting Next-Day Electricity Demand on the Texas Grid (ERCOT)
% author: Akanksha Tiwari
% course: ADTA 5560 Section 410 - Recurrent Neural Networks for Sequence Data (Fall 2026 8W2)
% date: December 13, 2026

## Abstract

Accurate next-day electricity demand forecasts let grid operators schedule generation and reserves at the lowest
cost. This study asks whether recurrent neural networks (RNNs), trained only on public data, can forecast hourly
demand on the Texas grid (ERCOT) well enough to compete with standard alternatives and with ERCOT's own published
forecast. Using 7.8 years of hourly EIA-930 demand, reanalysis weather for training, and archived GFS weather
forecasts for testing, I compared LSTM, GRU, and attention-based encoder-decoder networks with naive baselines,
SARIMAX, and LightGBM under one identical, leak-free day-ahead setup. On a held-out year (8,448 hours), the GRU,
chosen on validation data, reached a mean absolute error of 1,551 MWh (MAPE 2.69%): 51% below a naive forecast
and 23% below LightGBM. Diebold-Mariano tests confirm its lead over every model built here. ERCOT's operational
forecast remained 29% more accurate. Errors concentrate in cold snaps and at the late-afternoon peak.

<!-- toc -->

## Executive Summary

**The business question.** ERCOT, the operator of the Texas grid, must commit power plants and reserves a day
ahead. Every megawatt-hour (MWh) of forecast error has to be covered later by more expensive balancing energy or
by reserves that may sit idle. This project asks: using only public data, how accurately can recurrent neural
networks forecast next-day hourly ERCOT demand, do they beat strong non-neural methods given the same information,
and how close do they come to ERCOT's own forecast?

**What was done.** I built one forecasting setup and applied it to every model. Each forecast is made at 10:00
Texas time on the day before, with only the data available at that moment, including the weather forecasts that
were really available then (archived GFS forecasts). Demand comes from the U.S. Energy Information
Administration's Form EIA-930 (2019 to October 2026, 68,660 hours). Seven models were compared on the same
8,448 test hours (1 November 2025 to 24 October 2026): two naive baselines, SARIMAX, LightGBM, and three RNN
encoder-decoders (LSTM, GRU, and LSTM with attention). Every tuned model got the same search budget, and the
best RNN was chosen on the validation year only.

**What was found.**

- **RNNs are the most accurate models built from public data.** The GRU's mean absolute error (MAE) is 1,550.9
  MWh (2.69% of demand). That is 51% lower than the best naive forecast, 23% lower than LightGBM, and 38% lower
  than SARIMAX. All three RNNs beat every non-neural model, and the differences are statistically significant
  (Diebold-Mariano p < 0.02 for every comparison).
- **ERCOT's operational forecast is still better.** Its MAE is 1,104.0 MWh, 29% lower than the GRU's, and the
  gap is significant (p = 2.1 × 10⁻¹⁰). ERCOT very likely uses information this study does not have.
- **Weather forecasts matter more than the network.** Feeding the GRU the weather that actually happened lowers
  its MAE to 1,261.8 MWh. About 290 MWh of its error, roughly a fifth, comes from weather-forecast error. Without
  any weather input, the LSTM's error on the same day rises by almost 80% (Section 5.6).
- **Failures are predictable.** Errors are largest in the coldest 5% of hours (MAE 2,851.5 MWh), in January, and
  at the late-afternoon peak of the target day. The RNNs, LightGBM, and ERCOT all over-forecast cold hours, and bad
  days tend to follow bad days.
- **Value.** Over a year, the GRU makes about 14,100 GWh less absolute forecast error than a naive forecast and
  about 4,100 GWh less than LightGBM. At ERCOT's 2025 all-in real-time price of $38 per MWh, that energy is worth
  up to about $536 million and $155 million a year (an upper bound; Section 5.7). Test-year demand was 508.8 TWh.

**Recommendation.** For anyone who must forecast ERCOT demand without access to the operator's internal data
(market participants, retail electricity providers, researchers), a GRU encoder-decoder fed with archived weather
forecasts is the best of the approaches tested and is worth its training cost. The largest remaining gains lie
in better cold-weather inputs and in training on weather forecasts rather than on actual weather.

## 1. Introduction

### 1.1 Problem and analytics questions

ERCOT operates the grid that serves more than 27 million Texas customers and about 90% of the state's electricity
load (ERCOT, 2025), and that grid has only limited connections to the rest of North America. Because Texas
cannot lean heavily on its neighbors, a demand forecast that is too low leaves the grid short of generation, and
one that is too high wastes money on unneeded reserves. This project studies the day-ahead problem: at 10:00 on
day D-1, forecast each of the 24 hourly demand values of day D. It answers three analytics questions:

1. Using only public data and the weather forecasts available at forecast time, how accurately can recurrent
   neural networks forecast next-day hourly ERCOT demand?
2. Do RNNs beat strong non-neural alternatives (gradient boosting and SARIMAX) that get the same information and
   the same tuning effort, and how close do they come to ERCOT's own day-ahead forecast?
3. Where do the models fail (extreme heat and cold, lead time, season), and how much accuracy is lost at a
   week-ahead horizon without weather forecasts?

### 1.2 Why it matters

The stakes are highest in extreme weather. During Winter Storm Uri in February 2021, large generation outages in
Texas and the South Central United States led to widespread loss of power (Busby et al., 2021; FERC, NERC, and Regional
Entity Staff, 2021). Demand is also growing fast: in this data, mean hourly demand rose from 43,798 MWh in
2019 to 55,713 MWh in 2025 (about 27%), and the highest hour on record in the data, 91,075 MWh, came in July 2026.
A forecasting method has to cope with a moving level as well as with weather.

Day-ahead forecasts are used by the grid operator (to schedule generation and reserves), by market participants
(to bid in the day-ahead market), by utilities and retail electricity providers (to buy and hedge power), and by
regulators planning for resilience. Only ERCOT has its internal forecasting inputs. Everyone else needs a method
that works from public data, which is the setting of this study.

### 1.3 Literature review

**Load forecasting.** Short-term load forecasting is a mature field. Hong and Fan (2016) review its main
techniques, evaluation practices, and common pitfalls, and stress that weather is the dominant driver of
electricity demand. Classical approaches include regression with ARIMA errors, in which seasonal and weather
effects enter as regressors (Hyndman & Athanasopoulos, 2021), and gradient-boosted decision trees such as
LightGBM (Ke et al., 2017), which are strong, fast baselines for tabular forecasting features.

**Recurrent networks.** Long short-term memory (LSTM) networks (Hochreiter & Schmidhuber, 1997) add gates and a
cell state so that information can be carried across long time lags, which plain RNNs struggle with. The gated
recurrent unit (GRU) and the RNN encoder-decoder (Cho et al., 2014) map an input sequence to an output sequence;
Sutskever et al. (2014) showed that this sequence-to-sequence design works with deep LSTMs. Attention (Bahdanau et
al., 2015; Luong et al., 2015) lets the decoder look back at all encoder states instead of one fixed summary. In
load forecasting, Kong et al. (2019) found that an LSTM outperformed competing methods for individual households.

**Do RNNs actually win?** Hewamalage et al. (2021) give a broad empirical review of RNNs for time series
forecasting. They find RNNs competitive in many settings but no silver bullet against statistical methods, and
note that clear guidance on when RNNs win is still missing. Newer pretrained time series models such as Chronos
(Ansari et al., 2024) offer zero-shot forecasts and are a further benchmark for future work.

**Comparing forecasts fairly.** A lower error on one test set can be chance. The Diebold-Mariano test (Diebold &
Mariano, 1995), with the small-sample correction of Harvey et al. (1997), tests whether two forecasts have equal
expected loss and is the standard tool for this comparison.

### 1.4 What is new

Typical load-forecasting studies compare models with each other and use actual weather as a stand-in for a
weather forecast. This study differs in four ways: (1) it benchmarks RNNs against the grid operator's own
published forecast on identical hours; (2) it feeds every model the weather forecasts that were really available
at forecast time (archived GFS forecasts), not the weather that later happened; (3) it gives the non-neural
models the same tuning budget and the same information as the RNNs and tests the differences statistically; and
(4) it reports where the models fail, not only their average error.

## 2. Data

### 2.1 Sources

**Table 1.** Data sources.

| Source | Content | Period used |
|---|---|---|
| U.S. EIA Hourly Electric Grid Monitor, Form EIA-930, API v2 (U.S. Energy Information Administration, n.d.) | ERCOT hourly demand (target) and ERCOT's day-ahead demand forecast (benchmark), MWh | 2019-01-01 to 2026-10-31 |
| ERA5 reanalysis (Hersbach et al., 2020) via Open-Meteo (Zippenfenig, 2024) | Hourly temperature, dew point, relative humidity for Houston, Dallas, San Antonio, Austin | 2019-01-01 to 2026-10-25 |
| NOAA GFS archived forecasts via the Open-Meteo Previous Runs API | The same variables as forecast about 1 and 2 days ahead | 2021-04-01 to 2026-10-31 |

All data were downloaded on 31 October 2026 and frozen, so every number in this report comes from the same snapshot.
The four cities are the largest load centers inside the ERCOT region, and the weather inputs are their
equal-weight average. Calendar features (hour, day of week, day of year as sine and cosine pairs, and U.S.
federal holidays) were derived in Texas local time.

### 2.2 Preparation and quality

The EIA data arrives in long format in UTC. It was pivoted onto a complete hourly grid of 68,660 hours. Table 2
summarizes the quality checks.

**Table 2.** Data quality checks.

| Check | Result | Handling |
|---|---|---|
| Missing demand hours | 1 (2021-11-07, daylight-saving fall-back hour) | Interpolated for model inputs only; never scored |
| Zero or negative demand | 0 | None needed |
| Missing ERCOT forecast hours | 144 (five gaps of 24 to 48 h, Dec 2025 to Oct 2026) | All models are scored only on hours where ERCOT's forecast exists |
| ERA5 publication lag | Last 140 hours (from 2026-10-26) missing | Test scoring ends on 24 October 2026 (local time) |
| Daylight-saving days | 8 days with 23 hours, 6 with 25 hours | Work in UTC; calendar features in local time |
| Winter Storm Uri (15 to 19 Feb 2021) | Recorded demand up to 22,050 MWh below ERCOT's forecast (daily average) because load was shed | Kept in training (real history); outside the test year |

## 3. Exploratory Data Analysis

### 3.1 Central tendency and dispersion

**Table 3.** Hourly demand (MWh): central tendency and dispersion.

| Group | n | Mean | Median | SD | IQR | CV % | Skewness | Excess kurtosis |
|---|---|---|---|---|---|---|---|---|
| All hours | 68,659 | 49,838.1 | 47,428.0 | 11,751.6 | 15,635.0 | 23.58 | 0.791 | 0.145 |
| 2019 | 8,760 | 43,797.6 | 41,048.5 | 9,769.2 | 11,974.5 | 22.31 | 0.910 | 0.148 |
| 2022 | 8,760 | 49,156.5 | 46,624.0 | 10,472.7 | 13,339.0 | 21.30 | 0.845 | -0.027 |
| 2025 | 8,760 | 55,713.4 | 53,399.5 | 10,141.6 | 13,887.5 | 18.20 | 0.693 | -0.353 |
| 2026 (to Oct 31) | 7,286 | 59,726.5 | 57,421.0 | 11,944.2 | 16,950.5 | 20.00 | 0.665 | -0.440 |
| Winter (Dec-Feb) | 16,590 | 45,002.9 | 44,078.0 | 7,575.7 | 9,072.8 | 16.83 | 0.965 | 1.574 |
| Spring (Mar-May) | 17,656 | 45,063.2 | 43,961.0 | 8,918.2 | 11,724.2 | 19.79 | 0.678 | 0.289 |
| Summer (Jun-Aug) | 17,664 | 59,863.9 | 59,222.5 | 11,850.4 | 17,681.5 | 19.80 | 0.162 | -0.680 |
| Fall (Sep-Nov) | 16,749 | 49,087.3 | 46,990.0 | 11,116.2 | 15,082.0 | 22.65 | 0.780 | 0.234 |
| Weekday | 49,062 | 50,356.8 | 47,871.0 | 11,742.1 | 15,559.8 | 23.32 | 0.793 | 0.157 |
| Weekend | 19,597 | 48,539.2 | 46,089.0 | 11,674.9 | 15,636.0 | 24.05 | 0.804 | 0.118 |

Note. SD = standard deviation; IQR = interquartile range; CV = coefficient of variation (SD / mean). The notebook
also reports 2020, 2021, 2023, and 2024, which follow the same pattern.

**Center.** The average hour uses 49,838 MWh, but the median (47,428 MWh) is lower. A minority of very high hours
pulls the mean up: the distribution is right-skewed (skewness 0.79). Demand is bounded below by a base load that
never switches off, but it has a long upper tail driven by heat.

**Spread.** The standard deviation is 11,752 MWh and the middle half of all hours spans 15,635 MWh (IQR). The
coefficient of variation is about 24%. Forecast errors of 1,000 to 2,000 MWh are therefore small compared with the
natural swing of demand, which is why naive forecasts and ERCOT's forecast, not the raw variance, are used as
reference points in the evaluation.

**Growth.** The annual mean rose about 27% from 2019 to 2025, and 2026 to date is another 7% higher. A model
trained on raw MWh would under-forecast the test year, because the training data sit at lower levels than the
test year. This is why every model below works with demand divided by its recent level.

**Seasons and week.** Summer has the highest center (mean 59,864 MWh) and the widest spread (IQR 17,682 MWh) but an
almost symmetric shape (skewness 0.16). Winter has a low center and the tightest IQR (9,073 MWh) but the heaviest
tail (skewness 0.97, excess kurtosis 1.57): most winter hours are calm, and rare cold snaps create extreme peaks.
This is exactly where the forecasts struggle later (Section 5.4). Weekdays average 1,818 MWh more than weekends,
a smaller effect than season or hour of day.

![Figure 1. ERCOT daily average demand, 2019 to 2026, with a 30-day rolling average. Each summer peak is higher than the last, and winter cold snaps appear as sharp spikes.](reports/figures/01_daily_demand.png)

### 3.2 Cycles and autocorrelation

Demand peaks at 18:00 and bottoms out at 04:00 local time on both weekdays and weekends. The autocorrelation is
0.957 at a 24-hour lag and 0.864 at a 168-hour lag: the same hour yesterday and last week carry most of the
signal. This motivates the two naive baselines and the RNN design, in which the encoder reads the full previous
week (168 hours).

### 3.3 Weather and demand

**Table 4.** Correlation of hourly demand with weather (ERA5, four-city mean).

| Variable | Pearson | Spearman |
|---|---|---|
| Temperature | 0.576 | 0.653 |
| Dew point | 0.348 | 0.443 |
| Relative humidity | -0.366 | -0.345 |
| Cooling degree-hours (base 18 °C) | 0.780 | 0.700 |
| Heating degree-hours (base 18 °C) | -0.150 | -0.343 |

The relationship between temperature and demand is U-shaped, with its minimum near 17 °C in every year examined
(Figure 2). Above it, air conditioning drives demand up; below it, electric heating does. Raw temperature therefore
understates the link (Pearson 0.58), while cooling degree-hours, which measure the distance above the comfort
point, reach 0.78. The curve also shifts upward every year, so the same temperature produced about 12,000 MWh more
demand in 2025 than in 2019 (10,000 to 15,000 MWh, depending on the temperature). Two modeling consequences follow: weather must enter every model, and models
must handle a moving level.

![Figure 2. Average hourly demand by temperature (four-city mean) for 2019, 2022, and 2025. The U-shape has its minimum near 17 °C, and the whole curve rises each year.](reports/figures/06_temp_demand_curve.png)

### 3.4 Stationarity

Two complementary tests were used: the Augmented Dickey-Fuller (ADF) test, whose null hypothesis is a unit root
(Dickey & Fuller, 1979), and the KPSS test, whose null is stationarity (Kwiatkowski et al., 1992).

**Table 5.** Stationarity tests.

| Series | n | ADF statistic | ADF p | KPSS statistic | KPSS p |
|---|---|---|---|---|---|
| Hourly demand | 68,659 | -8.942 | < 0.001 | 17.772 | ≤ 0.01 |
| Hourly log demand, first difference | 68,657 | -45.965 | < 0.001 | 0.006 | ≥ 0.10 |
| Daily mean demand | 2,862 | -4.287 | 0.0005 | 3.465 | ≤ 0.01 |
| Daily log demand, first difference | 2,861 | -6.346 | < 0.001 | 0.031 | ≥ 0.10 |

Note. KPSS p-values are bounded by the lookup table (0.01 to 0.10).

ADF rejects a unit root for demand levels, yet KPSS rejects stationarity. The series is neither a random walk nor
stationary around a constant, which is consistent with strong seasonality plus a growth trend. Log first
differences pass both tests. Consequently, SARIMAX is fitted to log demand with one regular difference (d = 1),
and the neural and tree models remove the level by normalization (Section 4.1).

## 4. Methodology

### 4.1 Forecasting setup (identical for every model)

**Forecast origin.** Forecasts are issued at 15:00 UTC (10:00 Central Daylight Time; 09:00 Central Standard Time in winter) on day
D-1, using demand up to the previous hour. EIA does not publish when ERCOT issues its forecast, so this is a conservative choice that
cannot leak future data. The scored hours are the same 24 UTC hours every day (05:00 to 04:00 UTC, 15 to 38 hours
after the origin). In summer they are exactly day D from midnight to midnight; in winter, when Texas is on standard
time, they run from 23:00 on D-1 to 22:00 on D.

**Data split.** Training uses every hourly origin from 2019 to 31 October 2024 (50,897 windows for the RNNs).
Validation is the following year (364 daily origins) and is used for all tuning, early stopping, and model
selection. The test year is the last 358 daily origins, scored from 1 November 2025 to 24 October 2026. The test
year was not looked at until all choices were fixed.

**Input variables and why they were chosen.** Every model draws on the same three groups of inputs, each motivated
by the exploratory analysis. *Past demand* (the previous 168 hours for the RNNs; selected lags for LightGBM,
Section 4.3): demand is strongly autocorrelated at 24 and 168 hours (Section 3.2). *Weather* (four-city
temperature, dew point, and relative humidity): temperature has the strongest link to demand and drives both
cooling and heating load through the U-shape (Section 3.3, Table 4), while dew point and humidity add moisture
information that temperature alone does not carry. SARIMAX, which is linear in its terms, receives temperature as
cooling and heating degree-hours instead, because these track demand more closely than raw temperature (Pearson
0.78 against 0.58). *Calendar* (hour, day of week, day of year, and holidays): demand follows a fixed daily
cycle that peaks at 18:00, a weekday-weekend gap of 1,818 MWh, and a seasonal pattern (Sections 3.1 and 3.2).
Slow drivers such as population and economic growth are not separate inputs; level normalization absorbs them
(below and Section 3.1).

**Weather at forecast time.** At each origin, models receive the archived GFS forecast made one day earlier for
steps up to 23 hours and the two-day-ahead forecast beyond. Forecasts were bias-corrected by subtracting their mean
error against ERA5 over the validation year only (for example, the two-day temperature forecast ran 1.31 °C warm).
Models are trained on actual (ERA5) weather, because no forecast archive covers all variables before 2024.

**Level normalization.** Demand inputs and targets are divided by the mean demand of the 168 hours before the
origin, and forecasts are multiplied back:

$$ L_o = (1/168) Σ_{k=1}^{168} y_{o−k},   ỹ_t = y_t / L_o,   ŷ_t = L_o · f(·)_t $$ (1)

### 4.2 Baselines and the operator benchmark

- **Naive (latest same hour):** the most recent observed value at the same clock hour that is known at the origin
  (from D-1 for morning hours, from D-2 for later hours).
- **Naive (same hour last week):** the value 168 hours before the target hour.
- **ERCOT day-ahead forecast:** the operator's published forecast (EIA-930 series DF), used as a reference.

### 4.3 LightGBM (gradient-boosted trees)

One direct model covers all lead times (Ke et al., 2017). For each origin and target hour, its features are the
lead time; the last observed demand, the latest same-hour value known at the origin, the same hour one and two
weeks earlier, and the mean of the last 24 hours (all divided by the level L_o); the calendar; and the weather at
the target hour. The loss is absolute error. Eight random configurations were drawn from learning rate {0.02,
0.03, 0.05}, leaves {31, 63, 127, 255}, minimum child samples {20, 50, 100, 200}, row subsample {0.7, 0.8, 1.0},
and column subsample {0.6, 0.8, 1.0}, with early stopping after 200 rounds without validation improvement. The
best (validation MAE 1,866.0 MWh) used learning rate 0.02, 255 leaves, 200 minimum child samples, subsample 0.7,
column subsample 0.8, and 771 trees.

### 4.4 SARIMAX (statistical benchmark)

SARIMAX is a regression with ARIMA errors on log demand (Hyndman & Athanasopoulos, 2021), fitted with
statsmodels (Seabold & Perktold, 2010):

$$ log y_t = β′x_t + η_t,   (1 − φ_1B − φ_2B²)(1 − B) η_t = (1 + θ_1B + θ_2B²) ε_t $$ (2)

Here B is the backshift operator, and the ARIMA order is (2,1,2); Section 5.5 checks the fitted residuals. The
regressors x_t are six daily and four weekly Fourier pairs; cooling and heating degree-hours (base 18 °C, the
bottom of the U-shape in Figure 2) and their squares; degree-hour by time-of-day interactions, so the temperature
response can differ between afternoon and night; and a holiday flag (31 terms). This "rich" specification beat a
simpler one (validation MAE 2,465.7 vs 4,202.0) and one with an added daily seasonal ARMA term (2,748.7). The
model was fitted on the two years before validation and, at each origin, re-filtered on the previous 30 days.

### 4.5 Recurrent neural networks

All three RNNs share a sequence-to-sequence encoder-decoder design (Cho et al., 2014; Sutskever et al., 2014),
implemented in PyTorch (Paszke et al., 2019).

- **Encoder.** Reads the 168 hours before the origin. Each step has 11 inputs: normalized demand, standardized
  temperature, dew point, and humidity, and seven calendar features.
- **Decoder.** Runs over the 38 future steps with the weather forecast and calendar for each step (10 inputs),
  starting from the encoder's final state. A two-layer feed-forward head maps each decoder output to normalized
  demand. Only steps 14 to 37 (day D) are scored.

**LSTM cell** (Hochreiter & Schmidhuber, 1997). Gates decide what the cell state c_t forgets, stores, and outputs:

$$ f_t = σ(W_f[h_{t−1}, x_t] + b_f),   i_t = σ(W_i[h_{t−1}, x_t] + b_i) $$ (3)

$$ o_t = σ(W_o[h_{t−1}, x_t] + b_o),   c̃_t = tanh(W_c[h_{t−1}, x_t] + b_c) $$ (4)

$$ c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t,   h_t = o_t ⊙ tanh(c_t) $$ (5)

**GRU cell** (Cho et al., 2014). An update gate z_t and a reset gate r_t replace the three LSTM gates, and there is
no separate cell state, so the GRU has about a quarter fewer parameters for the same width:

$$ z_t = σ(W_z[h_{t−1}, x_t]),   r_t = σ(W_r[h_{t−1}, x_t]) $$ (6)

$$ h̃_t = tanh(W[r_t ⊙ h_{t−1}, x_t]),   h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t $$ (7)

**Attention** (Luong et al., 2015), "general" score. At each decoder step t, every encoder output h̄_j is scored,
the scores are turned into weights, and the weighted context c_t is concatenated with h_t before the head:

$$ s_{t,j} = h_t′ W_a h̄_j,   α_{t,j} = softmax_j(s_{t,j}),   c_t = Σ_j α_{t,j} h̄_j $$ (8)

### 4.6 Training and hyperparameter tuning

Every RNN is trained with the L1 (absolute error) loss on normalized demand, which matches the MAE used for
evaluation and is robust to the Uri outliers. Training used the Adam optimizer (Kingma & Ba, 2015), gradient
clipping at norm 1.0, a learning rate halved when validation MAE stalled for 2 epochs, and early stopping after 5
epochs without improvement (at most 25 epochs). Each architecture received the same budget as LightGBM: eight
random configurations, chosen by validation MAE. The best configuration was then retrained with two more random
seeds, and the reported forecast is the average of the three seeds.

**Table 6.** RNN search space and selected configurations.

| Hyperparameter | Search space | LSTM | GRU | LSTM + attention |
|---|---|---|---|---|
| Hidden size | 64, 128, 256 | 256 | 256 | 128 |
| Layers | 1, 2 | 2 | 2 | 1 |
| Dropout | 0, 0.1, 0.2 | 0 | 0 | 0 |
| Learning rate | 0.0005, 0.001, 0.002 | 0.002 | 0.002 | 0.002 |
| Batch size | 256, 512 | 256 | 256 | 512 |
| Parameters | | 1,668,609 | 1,267,969 | 193,281 |
| Validation MAE, best run (MWh) | | 1,185.2 | 1,094.4 | 1,199.5 |
| Validation MAE, 3-seed mean (MWh) | | 1,315.7 | 1,216.3 | 1,221.8 |

**Choosing the best RNN.** The GRU had the lowest validation MAE both for its best run and for the 3-seed mean, so
it is the RNN carried into all comparisons. This choice used only the validation year. Every RNN configuration's
best validation score beat LightGBM's best (1,866.0 MWh).

### 4.7 Evaluation metrics and statistical tests

With actual demand y_t, forecast ŷ_t, and error e_t = y_t − ŷ_t over n scored hours:

$$ MAE = (1/n) Σ|e_t|,   RMSE = √((1/n) Σ e_t²) $$ (9)

$$ MAPE = (100/n) Σ|e_t / y_t|,   Bias = (1/n) Σ e_t $$ (10)

MAE is the primary metric: it is in MWh, easy to read, and robust. RMSE penalizes large misses, and bias shows
direction (positive means under-forecasting). All day-ahead models are scored on the same 8,448 hours. Accuracy is
also reported for the hottest and coldest 5% of test hours (four-city mean at or above 34.12 °C, at or below 6.62
°C), by month, and by lead time.

**Diebold-Mariano test.** To test whether two models differ by more than chance, the absolute-error loss
differential is averaged to one value per forecast day, because the 24 hours within a day are strongly dependent:
d_t = mean|e_{1,t}| − mean|e_{2,t}| over the hours of day t. The statistic uses a Newey-West long-run variance with
7 lags (Newey & West, 1987) and the Harvey et al. (1997) small-sample correction, compared against a t
distribution with n − 1 degrees of freedom:

$$ DM = d̄ / √(σ̂²_{LR} / n),   DM* = DM · √((n − 1)/n) $$ (11)

$$ σ̂²_{LR} = γ̂_0 + 2 Σ_{k=1}^{7} (1 − k/8) γ̂_k $$ (12)

**Conditions checked for inference.**

1. *Covariance stationarity of d_t*, which the DM test requires: an ADF test on every daily loss-differential
   series rejects a unit root (all p ≤ 1.3 × 10⁻⁴; Table 9).
2. *Serial dependence of d_t*: handled by the Newey-West variance. Ljung-Box tests (Ljung & Box, 1978) confirm
   that this dependence is real (Section 5.5), so a naive t-test would have overstated significance.
3. *Sample size*: 357 daily differentials, large enough for the t approximation.
4. *Stationarity and residuals for SARIMAX*: ADF and KPSS on log demand (Table 5) justify one regular difference;
   the fitted model's residuals were tested for autocorrelation, normality, and constant variance (Section 5.5).
5. *No look-ahead*: forecast origin, weather forecasts, the bias correction (validation year only), and model
   selection (validation only) were all fixed before the test year was scored.

### 4.8 Strengths, weaknesses, and alternatives

**Table 7.** Methods compared.

| Method | Strengths | Weaknesses |
|---|---|---|
| Naive forecasts | Free, transparent, hard to beat for very short horizons | Ignore weather and calendar; fail at weather changes |
| SARIMAX | Interpretable coefficients; formal statistical model; explicit weather response | Linear in its terms; slow on long hourly series; needs hand-built features |
| LightGBM | Fast, strong on tabular features, little tuning sensitivity | Treats lead time as a feature, not a sequence; needs hand-built lag features; extrapolates poorly beyond the training range |
| LSTM / GRU encoder-decoder | Learns daily and weekly dynamics directly from the raw sequence; one model forecasts all 38 steps jointly | Needs a GPU and careful tuning; sensitive to random seed; less interpretable |
| LSTM + attention | Can focus on the most relevant past hours | More complexity for no gain here |

Alternatives that were considered but not run are pretrained time series foundation models such as Chronos
(Ansari et al., 2024), dropped for time, and Transformer-based forecasters, left outside this RNN-focused scope.

## 5. Results and Discussion

### 5.1 Day-ahead accuracy

**Table 8.** Test-year day-ahead accuracy on 8,448 identical hours (MWh unless noted).

| Model | MAE | RMSE | MAPE % | Bias | MAE, hottest 5% | MAE, coldest 5% | MAE reduction vs naive |
|---|---|---|---|---|---|---|---|
| ERCOT day-ahead forecast | 1,104.0 | 1,559.3 | 1.93 | -248.4 | 1,217.3 | 2,197.6 | 65% |
| **GRU (best RNN)** | **1,550.9** | **2,137.3** | **2.69** | **-71.1** | **1,791.4** | **2,851.5** | **51%** |
| LSTM + attention | 1,655.9 | 2,220.3 | 2.86 | 300.9 | 1,857.9 | 2,719.3 | 48% |
| LSTM | 1,657.3 | 2,224.6 | 2.88 | 221.6 | 1,645.9 | 2,761.0 | 48% |
| LightGBM | 2,017.8 | 2,695.2 | 3.50 | -111.1 | 1,948.7 | 3,388.2 | 36% |
| SARIMAX | 2,510.5 | 3,407.8 | 4.38 | 170.0 | 2,073.4 | 4,089.8 | 21% |
| Naive (latest same hour) | 3,161.3 | 4,485.1 | 5.54 | 55.3 | 2,278.5 | 5,928.4 | 0% |
| Naive (same hour last week) | 4,537.8 | 6,190.9 | 8.04 | 54.4 | 3,128.5 | 7,572.7 | -44% |

Note. Bias = actual minus forecast; negative values mean over-forecasting.

![Figure 3. Day-ahead MAE on the test year, all models scored on the same 8,448 hours.](reports/figures/07_model_mae.png)

The ranking is clear (Table 8, Figure 3). All three RNNs beat every non-neural model on every overall metric. The
GRU cuts the naive error by 51%, against 36% for LightGBM and 21% for SARIMAX, and its overall bias is close to zero
(−71 MWh). The LSTM and the attention model are almost identical overall. Attention did not help. A likely reason is that the
forecast depends mostly on the last day or two, which the encoder's final state already summarizes, and on the
weather forecast, which the decoder receives directly. ERCOT's forecast remains well ahead, with a 29% lower MAE.
On a daily basis, the GRU beat ERCOT on 92 of 357 forecast days (26%).

### 5.2 Statistical significance

**Table 9.** Diebold-Mariano tests: GRU against every other model (357 days).

| Comparison | Mean daily loss difference (MWh) | DM statistic | p-value | ADF p (loss differential) |
|---|---|---|---|---|
| GRU vs ERCOT | +448.8 | 6.543 | 2.1 × 10⁻¹⁰ | 2.3 × 10⁻²³ |
| GRU vs LSTM | -103.8 | -2.563 | 0.0108 | 2.9 × 10⁻²² |
| GRU vs LSTM + attention | -107.7 | -2.422 | 0.0159 | 6.7 × 10⁻²⁰ |
| GRU vs LightGBM | -464.2 | -5.285 | 2.2 × 10⁻⁷ | 3.4 × 10⁻²⁵ |
| GRU vs SARIMAX | -951.3 | -8.292 | 2.3 × 10⁻¹⁵ | 3.3 × 10⁻¹⁰ |
| GRU vs naive (latest same hour) | -1,605.7 | -9.972 | 8.1 × 10⁻²¹ | 1.5 × 10⁻¹⁰ |
| GRU vs naive (same hour last week) | -2,990.5 | -9.231 | 2.5 × 10⁻¹⁸ | 1.3 × 10⁻⁴ |

Note. Negative values mean the GRU has the smaller loss.

Every difference is significant at the 5% level, and the stationarity condition holds for every loss
differential. The GRU's lead over LightGBM (464 MWh per day) and SARIMAX is decisive. Its lead over the other two
RNNs is smaller (about 105 MWh) but still significant (p ≈ 0.01 to 0.02), so the choice of the GRU made on
validation also holds on the test year. ERCOT's advantage is also highly significant.

Running seven tests at once raises the chance that at least one is a false positive. With Holm's (1979)
step-down correction, which keeps that chance at 5% for the whole set, all seven differences remain significant;
the GRU's leads over the LSTM and the LSTM with attention both have a Holm-adjusted p-value of 0.022. Only the
strictest check, Bonferroni (p < 0.05/7 ≈ 0.007), would not confirm those two, so the GRU's lead over the other
RNNs is the least certain result, while its leads over the non-neural models and ERCOT's lead over the GRU pass
every check.

### 5.3 Seed stability and weather-forecast error

**Table 10.** Test MAE (MWh) of single seeds and of the 3-seed average.

| Model | Seed 42 | Seed 43 | Seed 44 | Single-seed mean ± SD | 3-seed average | Actual weather (3-seed) |
|---|---|---|---|---|---|---|
| LSTM | 1,701.5 | 1,778.0 | 1,838.9 | 1,772.8 ± 68.8 | 1,657.3 | 1,323.5 |
| GRU | 1,570.2 | 1,634.1 | 1,704.5 | 1,636.3 ± 67.2 | 1,550.9 | 1,261.8 |
| LSTM + attention | 1,707.4 | 1,713.5 | 1,652.5 | 1,691.1 ± 33.6 | 1,655.9 | 1,317.9 |

**Random seeds matter.** The same GRU configuration ranges from 1,570.2 to 1,704.5 MWh on the test year depending on
the seed, which is wider than the gap between the GRU and the LSTM. Averaging three seeds beats every single seed
and lowers the GRU's MAE by about 5%. Reporting a single run could have overstated or understated the
result.

**Weather forecasts cost about 290 MWh.** With the weather that actually happened, the GRU's MAE drops from 1,550.9
to 1,261.8 MWh; a similar gap appears for the other RNNs (about 335 MWh) and LightGBM (228 MWh). Validation scores
were computed with actual weather, which is why they (GRU 1,216.3 MWh) are close to the actual-weather test scores
rather than to the real test scores. Even with perfect weather, the GRU's error (1,261.8 MWh) is still 14% higher than ERCOT's, so
better weather forecasts alone would not close the gap.

### 5.4 Where the errors happen

**Extreme temperatures.** In the coldest 5% of hours, the GRU's MAE (2,851.5 MWh) is 1.8 times its overall
average. The weather-driven models over-forecast there: the GRU's bias in those hours is −1,720.6 MWh, LightGBM's
−2,313.0 MWh, and ERCOT's −1,434.4 MWh, while SARIMAX and the naive forecasts under-forecast. Cold snaps were rare in training (Table 3: winter's heavy tail), and the cold-weather response is the least
well learned. The single worst day, 26 January 2026, illustrates this: actual demand averaged 68,468 MWh per hour,
while the GRU forecast 79,768 MWh and ERCOT 76,688 MWh. In the hottest 5% of hours, the LSTM was the best RNN
(1,645.9 MWh), and the GRU also over-forecast (bias −825.4 MWh).

**By month.** The GRU's error peaks in January (2,080.5 MWh) and June (2,064.1 MWh) and is lowest in November and
February (Figure 4). It beat LightGBM in 11 of 12 months and SARIMAX in all 12, and it beat ERCOT only in
November 2025. There is no upward drift in the GRU's error across the year, which suggests that level normalization
handled demand growth.

![Figure 4. Day-ahead MAE by month of the test year for ERCOT, the GRU, LightGBM, and SARIMAX.](reports/figures/08_monthly_mae.png)

**By lead time.** The GRU's error is lowest for hours early in day D (about 1,140 to 1,360 MWh for leads 15 to 26
hours) and peaks at leads 31 to 33 hours (2,155 to 2,265 MWh), which are roughly 16:00 to 18:00 local time, the daily peak.
ERCOT's error rises at the same hours but much less (at most 1,380 MWh). Peak-hour demand is the most weather
sensitive, and the two-day weather forecast used for those steps is less accurate than the one-day forecast.

**At the annual peak.** Figure 5 shows the week of the test year's highest demand hour, 91,075 MWh at 18:00 on 22
July 2026. The GRU follows the daily cycle closely but overshoots the highest peak (94,034 MWh, 2,959 MWh too
high), while ERCOT undershoots it (88,725 MWh) and LightGBM undershoots it by more (84,642 MWh). Over the six
full days from 20 to 25 July, the GRU's MAE was 1,452.7 MWh against ERCOT's 1,152.3 MWh.

![Figure 5. Actual demand, ERCOT's day-ahead forecast, and the GRU forecast for the week around the test-year peak (Texas time).](reports/figures/09_peak_week.png)

### 5.5 Residual diagnostics

If a model captured all predictable structure, its daily mean errors would be white noise. Ljung-Box tests reject
this for every model at lags of 7 and 14 days (all p < 10⁻¹³), including ERCOT's. The lag-1 autocorrelation of
daily mean errors is 0.48 for the GRU, 0.42 for ERCOT, 0.56 for LightGBM, and 0.47 for SARIMAX. A badly forecast
day tends to be followed by another, which is what multi-day weather regimes (heat waves, cold fronts) look like.
This is a remaining opportunity: an error-correction step that uses yesterday's error could recover part of it.

**SARIMAX residuals.** A regression with ARIMA errors assumes white-noise residuals; its coefficient standard errors
and prediction intervals rely on that. The chosen model was refitted on its two-year window (17,520 hours; the
coefficients reproduce the original fit) and its residuals tested. Residual autocorrelation is small at lag 1
(0.09) but large at 24 hours (0.58) and one week (0.54), and Ljung-Box tests at 24 and 168 lags reject white noise
(both p < 10⁻²⁰⁰). The residuals are heavier-tailed than normal (Jarque-Bera p < 10⁻²⁰⁰, kurtosis 4.28), while
their variance is stable over the window (heteroskedasticity test p = 0.51). The ARIMA(2,1,2) errors therefore
leave daily and weekly structure that the Fourier and weather terms do not capture; adding a daily seasonal ARMA
term improved AIC but worsened validation MAE (Section 4.4). For this reason the SARIMAX coefficient p-values are
not interpreted, and the model is judged only on its out-of-sample point forecasts, like every other model. The
misfit is consistent with SARIMAX's weaker accuracy: the RNNs learn these daily and weekly dynamics directly from
the sequence.

### 5.6 Week-ahead horizon

As a lighter second horizon, the same 10:00 origin was used to forecast the next seven days (leads 15 to 182 hours)
without weather, since no weather forecasts beyond two days were collected. The day-ahead LSTM configuration and
LightGBM were retrained for this task.

**Table 11.** Week-ahead MAE (MWh), 358 origins, 60,144 hours, no weather inputs.

| Model | All 7 days | MAPE % | Day 1 | Day 4 | Day 7 |
|---|---|---|---|---|---|
| LSTM | 3,634.3 | 6.36 | 2,944.7 | 3,753.2 | 3,919.9 |
| LightGBM | 3,643.8 | 6.36 | 3,005.9 | 3,729.3 | 3,927.4 |
| Naive (latest same hour) | 4,242.4 | 7.49 | 3,151.8 | 4,537.4 | 4,622.3 |
| Naive (same hour last week) | 4,531.4 | 8.00 | 4,531.3 | 4,511.0 | 4,628.0 |

The LSTM and LightGBM are effectively tied, both about 14% better than the naive forecast. The more important
finding is the role of weather: on day 1, the same day scored in the day-ahead task, the week-ahead LSTM without
weather has an MAE of 2,944.7 MWh, against 1,657.3 MWh for the day-ahead LSTM with weather forecasts. Weather
forecasts cut the error by 44%. Beyond two days, the missing weather forecast matters more than the choice of
model.

### 5.7 Economic value

Every MWh of forecast error must be covered later, by buying or selling energy in the real-time market or by
holding reserves. Value is first expressed as annual absolute error volume, MAE × 8,760 hours, and then priced at
the all-in cost of electricity in ERCOT's real-time market in 2025, which the Independent Market Monitor reports as
$38 per MWh (Potomac Economics, 2026). Pricing every MWh of error at the full price is an upper bound: a forecast
miss usually costs the difference between day-ahead and real-time prices plus reserve costs, a fraction of the
full price.

**Table 12.** Annual absolute forecast error.

| Model | MAE (MWh) | Annual absolute error (GWh) | Share of test-year energy | Value at $38/MWh, upper bound ($ million) |
|---|---|---|---|---|
| ERCOT day-ahead forecast | 1,104.0 | 9,671.0 | 1.90% | 367.5 |
| GRU | 1,550.9 | 13,585.9 | 2.67% | 516.3 |
| LightGBM | 2,017.8 | 17,675.9 | 3.47% | 671.7 |
| SARIMAX | 2,510.5 | 21,992.0 | 4.32% | 835.7 |
| Naive (latest same hour) | 3,161.3 | 27,693.0 | 5.44% | 1,052.3 |

Compared with the naive forecast, the GRU removes about 14,107 GWh of absolute error per year, energy worth up to
about $536 million at the 2025 price; compared with LightGBM, about 4,090 GWh, worth up to about $155 million.
Test-year energy was 508.8 TWh. Because the real cost of a miss is lower than the full price, a market participant
should scale these figures by its own imbalance cost: each $1 per MWh turns the GRU's advantage over LightGBM into
about $4.1 million per year. The remaining gap to ERCOT, about 3,915 GWh per year (up to about $149 million), is the
value still available to a better public-data model.

## 6. Conclusions

### 6.1 Answers to the analytics questions

1. **How accurate?** With only public data, a 10:00 forecast origin, and real (bias-corrected) weather forecasts,
   a GRU encoder-decoder forecasts next-day hourly ERCOT demand with an MAE of 1,550.9 MWh, or 2.69% of demand.
2. **Better than the alternatives?** Yes. All three RNNs beat LightGBM, SARIMAX, and the naive forecasts on
   identical hours with the same tuning budget, and the GRU's lead is statistically significant against every one
   of them. ERCOT's operational forecast is still 29% more accurate, also significantly.
3. **Where do they fail?** In cold snaps (where the RNNs, LightGBM, and ERCOT over-forecast), in January, and at the late-afternoon
   peak of the target day; errors persist across days for every model. At a week-ahead horizon without weather,
   the LSTM and LightGBM tie at about 14% better than naive.

### 6.2 Contributions

- A leak-free, reproducible benchmark of RNNs against the grid operator's own forecast, using the weather
  forecasts available at forecast time rather than actual weather.
- Evidence that, in this setting, RNNs do earn their keep: they beat a tuned gradient-boosting model by 23%, with
  formal significance tests whose assumptions were checked.
- A breakdown of the remaining gap: about a fifth is due to weather-forecast error, and the rest is concentrated
  in cold weather and at the daily peak.
- An end-to-end notebook that rebuilds every table and figure in this report from saved predictions.

### 6.3 Implications for RNN practice

**Reading the data as a sequence pays off.** All three RNNs beat every model that does not process the hours as a
sequence. SARIMAX's residuals show why: they keep strong daily and weekly structure (autocorrelation 0.58 at 24
hours and 0.54 at one week), which the RNNs learn directly from the hourly sequence.

**The choice of cell matters less than expected.** The GRU, LSTM, and LSTM with attention are within 7% of each
other, and changing only the random seed moves the GRU's test MAE by up to 134 MWh, more than its 106 MWh lead over
the LSTM. The simpler GRU, with 24% fewer parameters than the LSTM, did best, and attention added nothing at a one-
to two-day horizon.

**Inputs matter more than architecture.** Without weather inputs, the LSTM's error on the same target day is 78%
higher (2,944.7 versus 1,657.3 MWh), and at the week-ahead horizon it only ties LightGBM. The RNNs' advantage
depends on informative inputs.

**Rare extremes remain hard.** Cold snaps were rare in training, and every model, ERCOT's included, is least
accurate in the coldest hours. A network cannot reliably extrapolate to conditions it has seldom seen.

**How RNNs are evaluated changes the verdict.** Testing with actual weather would have shown the GRU's error as
19% lower than it really is, a single training run could have reported anything from 1,570.2 to 1,704.5 MWh for
the same GRU, and the GRU's lead over the other RNNs holds only under the less strict multiple-testing correction. RNN results should
therefore be reported with real-time inputs, averaged over seeds, and backed by significance tests whose
conditions are checked.

### 6.4 Who benefits and expected impact

Market participants and retail electricity providers can use the approach to forecast demand for bidding and
hedging without operator data. Researchers get a benchmark for honest RNN evaluation. For grid planners, the
failure analysis points to cold-weather forecasting as the priority, the same conditions that made Winter Storm
Uri so damaging. In error-volume terms, the GRU removes about 14,100 GWh per year of absolute error compared with a
naive forecast, energy worth up to about $536 million a year at 2025 real-time prices.

### 6.5 Limitations

The 10:00 forecast origin is an assumption, since ERCOT's issue time is not published. Models were trained and
tuned on actual weather but tested on forecasts, because the forecast archive has dew point and humidity only from
January 2024. This mismatch works against the models rather than flattering them: the test scores are what a
forecaster would really have achieved, every model was treated the same way so the comparison stays fair, and
training on forecasts might make all of them more accurate. Recorded demand during load shedding (Uri) is not
true demand. The test covers a single year, and ERCOT's forecast likely uses inputs this study does not have.

### 6.6 Future research

- Train on archived weather forecasts as more years accumulate, so training matches the test conditions.
- Add probabilistic (quantile) forecasts for reserve planning.
- Add longer-range weather forecasts to the week-ahead models.
- Compare pretrained time series foundation models such as Chronos (Ansari et al., 2024) with the GRU.
- Add an error-correction step for the multi-day error persistence and retrain on a rolling schedule as demand
  grows.

## References

Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H., Shchur, O., Rangapuram, S. S., Pineda
Arango, S., Kapoor, S., Zschiegner, J., Maddix, D. C., Wang, H., Mahoney, M. W., Torkkola, K., Wilson, A. G.,
Bohlke-Schneider, M., & Wang, Y. (2024). Chronos: Learning the language of time series. *Transactions on Machine
Learning Research*. https://arxiv.org/abs/2403.07815

Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate.
*3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1409.0473

Busby, J. W., Baker, K., Bazilian, M. D., Gilbert, A. Q., Grubert, E., Rai, V., Rhodes, J. D., Shidore, S., Smith,
C. A., & Webber, M. E. (2021). Cascading risks: Understanding the 2021 winter blackout in Texas. *Energy Research &
Social Science, 77*, 102106. https://doi.org/10.1016/j.erss.2021.102106

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning
phrase representations using RNN encoder-decoder for statistical machine translation. In *Proceedings of the 2014
Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734).
https://doi.org/10.3115/v1/D14-1179

Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit
root. *Journal of the American Statistical Association, 74*(366a), 427–431.
https://doi.org/10.1080/01621459.1979.10482531

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics,
13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

ERCOT. (2025, November). *ERCOT grid insights: About ERCOT*.
https://www.ercot.com/files/docs/2025/11/24/ERCOT-Grid-Insights-About-ERCOT.pdf

FERC, NERC, and Regional Entity Staff. (2021, November). *The February 2021 cold weather outages in Texas and the
South Central United States*. https://www.nerc.com/pa/rrm/ea/Documents/February_2021_Cold_Weather_Report.pdf

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors.
*International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C.,
Radu, R., Schepers, D., Simmons, A., Soci, C., Abdalla, S., Abellan, X., Balsamo, G., Bechtold, P., Biavati, G.,
Bidlot, J., Bonavita, M., . . . Thépaut, J.-N. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal
Meteorological Society, 146*(730), 1999–2049. https://doi.org/10.1002/qj.3803

Hewamalage, H., Bergmeir, C., & Bandara, K. (2021). Recurrent neural networks for time series forecasting: Current
status and future directions. *International Journal of Forecasting, 37*(1), 388–427.
https://doi.org/10.1016/j.ijforecast.2020.06.008

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
https://doi.org/10.1162/neco.1997.9.8.1735

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics,
6*(2), 65–70.

Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: A tutorial review. *International Journal of
Forecasting, 32*(3), 914–938. https://doi.org/10.1016/j.ijforecast.2015.11.011

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts.
https://otexts.com/fpp3/

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient
gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30 (NIPS 2017)*.
https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on
Learning Representations (ICLR 2015)*. https://doi.org/10.48550/arXiv.1412.6980

Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load forecasting
based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid, 10*(1), 841–851.
https://doi.org/10.1109/TSG.2017.2753802

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity
against the alternative of a unit root. *Journal of Econometrics, 54*(1–3), 159–178.
https://doi.org/10.1016/0304-4076(92)90104-Y

Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika, 65*(2),
297–303. https://doi.org/10.1093/biomet/65.2.297

Luong, T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation.
In *Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing* (pp. 1412–1421).
https://doi.org/10.18653/v1/D15-1166

Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
consistent covariance matrix. *Econometrica, 55*(3), 703–708. https://doi.org/10.2307/1913610

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga,
L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L.,
. . . Chintala, S. (2019). *PyTorch: An imperative style, high-performance deep learning library*. arXiv.
https://doi.org/10.48550/arXiv.1912.01703

Potomac Economics. (2026, May). *2025 state of the market report for the ERCOT electricity markets*. Independent
Market Monitor for ERCOT. https://www.potomaceconomics.com/wp-content/uploads/2026/06/2025-State-of-the-Market-Report-for-ERCOT.pdf

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In *Proceedings
of the 9th Python in Science Conference* (pp. 92–96). https://doi.org/10.25080/Majora-92bf1922-011

Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. In *Advances
in Neural Information Processing Systems 27 (NIPS 2014)*.
https://proceedings.neurips.cc/paper_files/paper/2014/hash/5a18e133cbf9f257297f410bb7eca942-Abstract.html

U.S. Energy Information Administration. (n.d.). *About the EIA-930 data* (Hourly Electric Grid Monitor). Retrieved
October 31, 2026, from https://www.eia.gov/electricity/930-content/about.html

Zippenfenig, P. (2024). *Open-Meteo.com weather API* (Version 1.4.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.7970649

## Appendix A. Reproducibility

All code is in the notebook *Tiwari_ERCOT_RNN_Final.ipynb*, submitted in *Tiwari_ERCOT_Code.zip* together with
the raw data files (unmodified), the saved tuning logs and predictions, and a README with run instructions. With its
default settings the notebook loads the saved logs and predictions and recomputes every table and figure in about
ten seconds; switching *RETRAIN* on reruns all tuning and training (about three hours on an Apple M-series GPU). A full
*RETRAIN* run, started with every saved output deleted, reproduced all tuning logs, test predictions, figures, and
reported numbers exactly.

## Appendix B. Use of generative AI

Claude Code (Anthropic) was used as a coding and writing assistant: to write and debug the analysis scripts and
notebook, run experiments, check reference metadata, and draft text. All results come from the submitted code and
data; the author reviewed the analysis decisions and the text.
