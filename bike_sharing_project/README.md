# 🚲 Bike Sharing Demand Prediction

## 📈 Overview & Business Objective

Predicting daily bike rental counts using weather, calendar, and environmental data from the [UCI/Kaggle Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset). This project demonstrates all steps of a modern ML pipeline: EDA, feature engineering, regression modeling, model comparison, and final business insights.

Modern urban mobility solutions like bike-sharing programs require efficient management to be successful. A key challenge is **demand forecasting**: ensuring enough bikes are available where and when people need them, without costly oversupply. This project addresses this challenge by building a regression model to predict daily bike rental demand based on weather and seasonal data. The goal is to provide an accurate forecasting tool that can help operators optimize inventory, schedule maintenance, and make data-driven decisions to improve service and efficiency.

## 📦 Dataset Scope

- **Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset) (also mirrored on [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset))
- **Granularity:** Daily records (`day.csv`), 731 rows covering two full years of rentals.
- **Temporal features:** season, year, month, weekday, holiday, and working-day flags.
- **Weather features:** weather situation (clear / mist / light rain-snow), temperature, feels-like temperature, humidity, wind speed.
- **Target:** `cnt`, the total daily rentals (sum of `casual` + `registered` users).
- Data is **not included** in this repository; download it from the link above and place `day.csv` in the `data/` folder (or point the script anywhere with `--data-path`).
- Citation required if used in publications (see "License & Citation" below).

## 🗂️ Project Structure

```
bike_sharing_project/
├── bike_sharing_demand.py   # end-to-end pipeline (CLI)
├── requirements.txt
├── .gitignore
├── data/                    # place day.csv here (gitignored)
└── outputs/                 # generated figures + model_comparison.csv (gitignored)
```

## 🔍 Exploratory Data Analysis (EDA)

The pipeline generates and saves the following analyses to `outputs/`:

- **Demand distribution:** histogram with KDE of daily rentals, plus IQR-based outlier assessment. Daily demand averages 4,504 rentals (median 4,548, standard deviation 1,937) with no IQR outliers.
- **Seasonal variance:** box plots of demand across the four seasons; demand peaks in summer/fall and drops in spring.
- **Weather situations:** demand under clear skies vs. mist vs. light rain/snow; adverse weather sharply suppresses rentals.
- **Working vs. non-working days:** demand compared across working days, weekends, and holidays.
- **Continuous drivers:** scatter plots of demand vs. temperature (correlation 0.63, the strongest single driver) and vs. humidity (correlation -0.10).
- **Correlation heatmap:** pairwise correlations across all numeric features.
- **User composition:** casual vs. registered contribution to total demand. Registered users account for 81.2% of all rentals.

## 🛠️ Feature Engineering

| Feature group | Transformation |
|---|---|
| `dteday` | Parsed to datetime; expanded into `year`, `month`, `day`, `weekday`, `dayofyear` |
| `season`, `holiday`, `workingday`, `weathersit` | Integer-coded categoricals from the UCI source, used directly |
| `temp`, `atemp`, `hum`, `windspeed` | Continuous variables, standardized with `StandardScaler` **fit on the training split only** (no test-set leakage) |
| `day_type` | Derived Holiday / Working Day / Weekend label (EDA only) |
| `casual`, `registered` | **Excluded from features**, because they sum exactly to the target and would leak it |
| `instant` | Excluded, as it is a row index with no predictive signal |

Data-quality checks run automatically: duplicate rows, `casual + registered == cnt` consistency, and negative-value scans are logged before modeling. The final feature matrix has 13 columns.

## 🤖 Model Benchmarks

Six regression models are trained and compared on an 80/20 train-test split (584 train / 147 test rows, seed 42), evaluated with R², RMSE, and MAE. All figures below are from an actual run against the UCI `day.csv`:

| Model | Test R² | Test RMSE | Test MAE | Train R² |
|------------------------|-----------|--------|--------|--------|
| **Hist Gradient Boosting** | **0.899** | **637.82** | **429.51** | 0.984 |
| Random Forest          | 0.886     | 676.76 | 431.82 | 0.983 |
| Ridge Regression       | 0.830     | 826.27 | 615.74 | 0.786 |
| Lasso Regression       | 0.830     | 826.70 | 615.91 | 0.786 |
| Linear Regression      | 0.828     | 830.32 | 620.55 | 0.789 |
| Decision Tree          | 0.804     | 886.58 | 661.11 | 1.000 |

**Benchmark result: Hist Gradient Boosting leads at R² = 0.899**, explaining roughly 90% of the variance in daily demand with an average absolute error of about 430 bikes. Random Forest follows closely at R² = 0.886.

- **Ensembles beat linear models by a clear margin,** roughly 7 R² points, confirming that demand responds non-linearly to temperature and season rather than following a straight-line relationship.
- **The three linear models are effectively tied** (R² 0.828 to 0.830). Ridge and Lasso regularization changes almost nothing here, which indicates the 13 features are not collinear enough for penalization to help.
- **Decision Tree overfits badly:** a perfect 1.000 training R² collapses to 0.804 on the test set. The ensembles reach comparable training fit (0.983 to 0.984) while generalizing far better, which is precisely the variance reduction bagging and boosting are meant to provide.
- **Small test set, so treat differences of a few points cautiously.** With only 147 test rows, R² carries meaningful sampling noise; the gap between the two ensembles is narrower than it looks.

> **Note on earlier figures:** a previous draft of this README reported R² = 0.917 / RMSE 533 for Random Forest, taken from an earlier run against a differently-sourced CSV (`bike_sharing_data.csv`, day-first dates). Re-running the pipeline on the canonical UCI `day.csv` distributed at the link above produces the table shown here. The numbers above are the ones that reproduce from the documented download, so they are the ones published.

## ▶️ How to Run

1. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

2. Download `day.csv` from the [UCI dataset link](https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset) and place it in the `data/` folder.

3. Run:
    ```
    python bike_sharing_demand.py
    ```
    To use a file stored elsewhere, pass `--data-path path/to/day.csv`.

4. Check figures, per-model diagnostics, and `model_comparison.csv` in `outputs/`.

All progress and metrics are reported through standard Python `logging`; the run is fully reproducible via `--random-state` (default 42).

## 🔁 Environment & Reproducibility

Requires **Python 3.9 or newer**. The only third-party dependencies are the five packages in `requirements.txt`; everything else the script uses (`argparse`, `dataclasses`, `logging`, `pathlib`) is in the standard library.

The published benchmarks were produced with scikit-learn 1.7, pandas 2.3, numpy 1.26, matplotlib 3.10, and seaborn 0.13.2 on Python 3.12.

The pipeline has been verified end to end in a clean virtual environment built from `requirements.txt` alone. That environment resolves to a newer stack than the original one (numpy 2.5.1, pandas 2.3.3, matplotlib 3.10.9), completes with **zero warnings and zero errors**, and reproduces **every number in the benchmark table exactly**.

Two upper bounds in `requirements.txt` are deliberate rather than cosmetic:

- **`scikit-learn<1.8`**: scikit-learn 1.9 changed the internals of the ensemble estimators, which shifts `HistGradientBoostingRegressor` results (R² 0.899 becomes 0.898). Pinning below 1.8 keeps a fresh clone reproducing the published table. Testing confirmed scikit-learn, not numpy, is the source of this drift: the table reproduces exactly under scikit-learn 1.7.2 even with numpy 2.5.1.
- **`matplotlib<3.11`**: seaborn 0.13.2 calls a boxplot API that matplotlib 3.11 deprecates, which would otherwise print ten deprecation warnings on every run.

## 💡 Business Insights

- Rentals peak in summer and on working days.
- Temperature and weather strongly affect demand.
- Registered users form over 80% of rentals (81.2% measured).

## License & Citation

Data source and terms:
Fanaee-T, Hadi, and Gama, Joao, "Event labeling combining ensemble detectors and background knowledge", Progress in Artificial Intelligence (2013): pp. 1-15.
[Springer link](https://doi.org/10.1007/s13748-013-0040-3)

---

## About

Internship project by Rudranshu Paul, July 2025.
See `data/day.csv` for data structure (not distributed in this repo).
