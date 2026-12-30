# Seoul Bike Rental Demand Forecasting

[Executed notebook](Seoul_Bike_V2.ipynb) · [Metrics](v2_full/benchmark.csv) · [Service audit](service_audit.csv)

How well can operators anticipate hourly citywide rentals at three planning horizons? I compared 12 forecasting methods on 1,344 common hourly targets per horizon. Random Forest recorded the lowest test MAE at all three leads. The validation procedure selected RNN for the shorter leads.

![Model comparison](comparison.png)

|Lead|Validation choice|Test MAE of choice|Lowest test MAE (Random Forest)|Stronger naive baseline MAE|
|---|---|---:|---:|---:|
|1 h|RNN|70.63|62.34|204.22|
|6 h|RNN|183.80|163.82|301.37|
|24 h|Random Forest|248.55|248.55|301.37|

At six hours, yesterday’s same-hour count is a stronger reference than the latest observation (589.12 MAE). Against the stronger reference, the selected RNN reduced MAE by 39.0%. At 24 hours both rules use the same observation.

## Why service status matters

Of 1,344 test hours, 103 were marked non-operating. They accounted for 25.6% of Random Forest’s absolute error at 24 hours. MAE was 200.27 during operations and 830.27 during closures. Evaluate a schedule-aware forecast next, using only shutdowns announced before forecast time. Keep unexpected disruptions in the evaluation.

![Hourly forecasts and errors](v2_full/forecast_errors.png)

## Study design

- Hourly observations from December 2017 through November 2018. Each direct forecast predicts one hour's count. Lagged demand and weather update each hour. Calendar information is assumed known.
- Three expanding validation windows of 28 days with a 24-hour gap. Select by mean validation MAE. The final eight weeks cover October 6 through November 30, 2018.
- Two naive references, six regression or tree methods and four PyTorch networks. Neural predictions average three seeds. Only LightGBM receives Optuna tuning. Different tuning budgets limit comparisons between model families.
- SHAP explains the one-hour LightGBM comparator. The latest observed count (history_0) dominates its plot. Correlated inputs complicate attribution.
- V1 used this same autumn holdout. Treat these results as historical comparisons. They cannot establish year-round performance, station availability or unmet demand.

## Reproduce

Use Python 3.12. From the extracted folder in PowerShell, with the project virtual environment active, run the following. Skip installation if already configured.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python audit.py
```

The audit checks six metrics against the saved CSV files and regenerates the chart and service breakdown without retraining. For a new run select the same environment in VS Code, keep QUICK=False, restart and run all cells. This overwrites v2_full. Run the audit again and update this static README before publishing new results. The original run used an RTX 5070 Laptop GPU. CPU users can install standard torch instead. Results can vary across systems.

## Source

S. V. Easwaramoorthy (2020), [Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R), UCI Machine Learning Repository. Original CSV under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Charts, features and evaluations are derived from the source data.
