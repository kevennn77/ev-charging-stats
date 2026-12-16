# EV Charging Stats

An end-to-end statistical learning study on an EV-charging dataset: exploratory
data analysis, **SARIMAX** load forecasting, and **Logistic Regression / LDA**
classification of charging preferences, all in a single Jupyter notebook
(`main.ipynb`, outputs saved).

Course project for **Statistical Learning** (Year 3, Semester 1, XMUM). The
assignment specification required at least four models — two prediction and
two classification — evaluated with appropriate metrics and visualisations.

## Dataset

**EV Charging Load Dataset and Optimal Routing** (Kaggle) — 64,945 rows × 28
columns of hourly EV-charging session records with 2017 timestamps: vehicle
state-of-charge, traffic, weather, queue times, station attributes, and the two
targets used here (`Charging_Load_kW`, `Charging_Preferences`).

The 21 MB CSV is not committed to this repository; download it from Kaggle and
place it at `./sl_dataset/ev_charging_dataset.csv` to re-run the notebook.

## What the notebook does

1. **EDA & preprocessing** — label encoding of categorical variables, missing
   value handling, hourly/day-of-week pattern plots, correlation heatmap,
   distribution and categorical-driver analysis.
2. **Prediction task — SARIMAX** — the load series is split chronologically
   (51,956 train / 12,989 test hours, 80/20). An Augmented Dickey-Fuller test
   (statistic −227.69, p ≈ 0) confirms stationarity, then a
   `SARIMAX(1,1,1)×(1,1,1,24)` model — the 24-hour term captures the daily
   charging cycle — is fitted:
   - **Test RMSE: 10.12 kW**
3. **Classification task** — `Charging_Preferences` (0/1) predicted from SOC,
   distance, traffic, temperature, queue time, and weather, with scaled
   features and an 80/20 split:
   - **Logistic Regression — accuracy 0.8077**
   - **LDA (Fisher) — accuracy 0.8077**
   - Both classifiers collapse to the majority class (precision/recall of 0
     for the positive class), reflecting the strong class imbalance in the
     target — the notebook discusses this critical finding.
