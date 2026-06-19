# Time-Series-Analysis-TikTok-Engagement-Pulse-
This will analyze TikTok view count data using Python, pandas, and statsmodels to perform time series decomposition and stationarity testing. This will convert and resample datetime indices, decompose trends and seasonality, run the Augmented Dickey-Fuller test, and translate statistical outputs into actionable content scheduling recommendations
# Time Series Analysis – TikTok Engagement Pulse (DTA Framework)

## Strategic Business & Statistical Report

### 1. Discovery Phase: Data Processing & Transformation
- **Datetime Formatting & Alignment**: Raw temporal data natively suffers from irregular timestamps and missing content records due to upload pauses. To address this, the `timestamp` column was parsed as a datetime object and designated as the index.
- **Resampling**: The series was downsampled to a clean daily frequency (`'D'`), resolving missing indices using a linear interpolation step to ensure structural continuity required by mathematical decomposition models.
- **Decomposition**: Using an additive model via `seasonal_decompose` with a sequence length of 7 (weekly rhythm), the raw signal was extracted into distinct, un-correlated parts: **Trend** (underlying direction), **Seasonality** (cyclical variations), and **Residuals** (random noise events).

### 2. Technical Phase: Stationarity & Testing Rationale
To determine whether formal forecasting models can safely read the time series without generating invalid mathematical relationships, we assessed stationarity using the **Augmented Dickey-Fuller (ADF) Test**.

* **Hypotheses Stated**:
  - $H_0$ (Null Hypothesis): The series is non-stationary and contains a unit root (mean and variance fluctuate over time).
  - $H_a$ (Alternative Hypothesis): The series is stationary (statistical properties remain invariant to temporal shifts).
* **Statistical Finding**: The test returned a $p$-value of **0.0000**, which falls well below the standard significance threshold ($\alpha = 0.05$). We reject the null hypothesis ($H_0$). The series is confirmed to be **Stationary**, meaning it is immediately ready for linear modeling without needing an additional differencing configuration step.

### 3. Action Phase: Content Optimization Strategy for the Growth Team
- **Upload Optimization Window**: Our seasonal extraction isolate shows clear variations throughout the week. Peak viral consumption consistently spikes on **Fridays** and **Saturdays** (yielding positive seasonal adjustments above the baseline mean). 
- **Business Action Directive**: The growth team should program automatic uploads to deploy core strategic marketing videos **24 hours prior to this peak** (Thursday evening/Friday morning) to catch the platform's initial algorithmic indexing curve.
- **Maintenance/Low-Impact Window**: Early-week blocks (Mondays and Tuesdays) demonstrate the lowest engagement scores, identifying them as optimal low-risk testing or app maintenance intervals.

### 4. Transition Pipeline to ARIMA/SARIMA Forecasting
Because the series contains a prominent weekly cycle (seasonality of 7 days), a basic **ARIMA** model will fall short as it lacks seasonal integration capabilities. 
This analysis establishes the exact parameter inputs for a **SARIMA(p, d, q)x(P, D, Q)s** model:
- $d = 0$ (Confirmed by our ADF test showing no structural differencing is needed).
- $s = 7$ (Extracted and verified by the clear weekly structural lifecycle plot).
- Next steps involve plotting Autocorrelation (ACF) and Partial Autocorrelation (PACF) plots to optimize the exact lag terms ($p, q, P, Q$).

---

## Technical Appendix: Core Pipeline Verification Code

```python
# Verifiable Datetime Alignment 
df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)
df_daily = df.resample('D').mean().interpolate(method='linear')

# Verifiable Decomposition and Hypothesis Framework
decomposition = seasonal_decompose(df_daily['view_count'], model='additive', period=7)
adf_result = adfuller(df_daily['view_count'])
