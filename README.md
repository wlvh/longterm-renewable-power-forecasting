# Medium-to-Long-Term Wind Power Forecasting

Created at: 2026-06-08 12:11:41 UTC

This repository contains a medium-to-long-term wind power forecasting model that I developed previously. There are quite a few Chinese comments in the code, so AI can be used to help read and understand it. But the more important thing is to understand the modeling logic behind it.

This is not a polished open-source package or a plug-and-play training pipeline. It is best read as a real forecasting-system code sample. The main workflow depends on internal data modules, weather feature configuration files, database configuration names, shared directories, and production data conventions that are not included in this public repository.

## Core Idea

The model does not simply use Optuna to iterate over LightGBM parameters. Instead, it treats Optuna as a broader search engine for time-series modeling strategies.

The search space includes LightGBM parameters such as:

- tree depth
- learning rate
- number of leaves
- regularization
- boosting type
- loss function

It also includes the feature engineering strategy itself:

- whether to use cubic features
- rolling mean and standard deviation windows for wind-speed features
- 1-day, 7-day, and 28-day periodic statistics
- raw wind-speed lags
- rolling-feature lags
- lag windows for historical power mean and standard deviation
- training window length

The core of this model is not any single parameter. The important design choice is that "how to construct features, how much historical data to look back on, and how complex the model should be" are placed into one unified search space.

The strategy is then evaluated through rolling training and validation across multiple historical time cutoffs. This is much closer to a real forecasting scenario than random splitting, and it helps reduce two common risks in time-series forecasting: data leakage and overfitting.

## How to Read This Repository

Do not start by reading the longest file from top to bottom. Start from the runtime intent, then trace the data and modeling decisions.

Recommended reading order:

1. Read the command-line entry point in `longerm_rolling_Lyuhong_0520model.py`.

   The `if __name__ == "__main__"` block defines the external task: `mode`, `query_datetime`, `region`, `d_n`, and `pred_n_end`. These values explain what the run is trying to do before you inspect any model code.

2. Read `LongtermXGBDataloader.get_data()` and `LongtermXGBDataloader.prepare_all_data()`.

   These functions show how weather data, power data, weather configuration, and forecast horizon are merged into a training dataframe. Track four columns carefully: `forecast_date`, `info_date`, `d_n`, and `hour`.

3. Read `LongtermXGBDataloader.prepare_data()`.

   This is where the code decides which rows are visible at a given historical cutoff. Treat this as forecasting logic, not as ordinary dataframe filtering. It is one of the main data-leakage defense points.

4. Read `LongtermAlgorithm.objective()`.

   This is the most important function in the repository. It defines the Optuna search space for both LightGBM and feature engineering. If you only read one modeling function, read this one.

5. Read `timeseries_feature_engineering.py`.

   Focus on how time-based, rolling, lag, and historical power features are generated. The valuable part is not one specific feature. The valuable part is how feature construction becomes tunable.

6. Read `LongtermAlgorithm.fit_train()`.

   This function builds rolling training and testing windows across multiple historical time cutoffs. It explains why the validation strategy is closer to deployment than a random train/test split.

7. Read `LongtermAlgorithm.predict()`.

   This function loads historical Optuna studies, reconstructs the feature strategy from best parameters, retrains models, generates predictions, and writes output files.

8. Read `for_optuna.py`.

   This helper file manages Optuna studies, including historical study lookup, cold-start behavior, and trial seeding from previous best parameters.

## File Map

`longerm_rolling_Lyuhong_0520model.py`

The main orchestration script. It parses runtime parameters, loads data, prepares features, tunes Optuna, trains LightGBM, predicts future power, adjusts outputs, and writes artifacts. The filename keeps its original spelling.

`timeseries_feature_engineering.py`

The feature engineering toolbox. It contains time features, continuity checks, rolling statistics, lag features, historical power features, and utilities for reconstructing features from Optuna best parameters.

`for_optuna.py`

The Optuna study helper. It handles study creation, old-study lookup, incomplete-study reset, and warm-starting a new study from historical best and latest trial parameters.

## Mental Model

```text
CLI parameters
  -> define forecasting task: region, target, horizon, d_n, mode
  -> load weather data and power data
  -> merge into train_df
  -> add time, seasonal, cubic, rolling, lag, and historical power features
  -> check time continuity and data visibility
  -> use Optuna to search model parameters and feature strategy together
  -> evaluate by rolling historical cutoffs
  -> load best strategy for prediction
  -> retrain on available data
  -> predict future power
  -> adjust and write output files
```

## Important Concepts

`d_n`

This is not just a filter. It controls how the model emphasizes different forecast horizons. Integer `d_n`, `mean`, `overlap`, and `overlap_10` represent different weighting and validation choices.

`forecast_date` vs `info_date`

These two columns must not be confused. `forecast_date` is the forecast task date or sample grouping date. `info_date` is the date associated with weather or actual power observations.

`forecast_target`

The code handles day-ahead power and actual power differently. Their data availability boundaries are different, so their leakage controls are also different.

Optuna as strategy search

The key idea is not "Optuna finds a better LightGBM." The key idea is "Optuna searches the full forecasting strategy": model complexity, feature construction, lag depth, rolling windows, and historical training length.

Rolling validation

The model is evaluated over multiple historical cutoffs. This is closer to production forecasting, where future observations are not available when the forecast is made.

## Runtime Boundary

The public repository does not include the internal runtime needed to execute the full workflow. Missing dependencies include:

- `auto_data`
- `database`
- `lmd_model`
- `calculation_24_jq`
- internal `BASE_DIR` conventions
- weather configuration Excel files
- internal MySQL configuration names such as `mysql_research_test`, `mysql_research_rw`, and `mysql_research_backup`
- internal shared output directories

The public dependencies listed in `requirements.txt` cover only the general Python packages such as pandas, Optuna, LightGBM, scikit-learn, and statsmodels.

## Questions Worth Asking While Reading

- What information is truly available at each `query_datetime`?
- How does the code prevent future power data from leaking into training?
- Which parts of the Optuna search space are model parameters, and which parts are feature-engineering parameters?
- How are 1-day, 7-day, and 28-day periodic patterns represented?
- How does `d_n` change the model's objective and validation behavior?
- Why is rolling validation more appropriate here than random splitting?
- Which generated CSV files are debugging artifacts, and which ones are final prediction outputs?
- If a new region is added, which data configuration, feature, and output assumptions must change?

## Main Takeaway

The most valuable takeaway is the pipeline idea: Optuna is not only used to tune the model, but to tune the entire forecasting strategy.
