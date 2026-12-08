# Predicting Flight Arrival Delays with Machine Learning

## Project Overview

Can a forecast made at departure improve on the assumption that a flight will arrive as late as it left? This project compares that benchmark with Random Forest and XGBoost for flights leaving the New York City area in 2013.

Both models predict the change in delay, measured in minutes. Adding the predicted change to the observed departure delay gives the arrival forecast. A flight departing 30 minutes late with a predicted recovery of 10 minutes is expected to arrive 20 minutes late.

## Data

The [U.S. Bureau of Transportation Statistics](https://www.transtats.bts.gov/) is the original source. The first script loads [nycflights13::flights](https://nycflights13.tidyverse.org/reference/flights.html) directly from the installed R package. No API key or separate download is needed.

The original data contain 336,776 scheduled flights from JFK, LaGuardia and Newark. Excluding 9,430 records with missing required values leaves 327,346 flights. The analysis covers flights with observed departure and arrival delays. It does not predict cancellations.

| Sample | Period in 2013 | Flights | Use |
|---|---|---:|---|
| Training | January–August | 217,727 | Fit candidate models |
| Validation | September–October | 55,628 | Select settings and model by MAE |
| Test | November–December | 53,991 | Evaluate the refitted models and interpret predictions |

## Repository Structure

The tree shows the files included in the repository before replication.

```text
Zhengyang_Ding_AEDS6400_blog10/
├── code/
│   ├── 01_data_preparation.R
│   ├── 02_exploratory_analysis.R
│   ├── 03_model_training.R
│   ├── 04_model_evaluation.R
│   └── 05_interpretability.R
├── data/
│   ├── processed_data/
│   │   ├── flights_clean.rds
│   │   ├── test_data.rds
│   │   ├── train_data.rds
│   │   └── validation_data.rds
│   └── raw_data/
│       └── flights_raw.rds
├── output/
│   ├── figures/
│   │   ├── figure1_departure_arrival_delay.png
│   │   └── figure2_permutation_importance.png
│   ├── models/
│   │   ├── model_selection.rds
│   │   ├── preprocessor.rds
│   │   └── xgboost_final.ubj
│   ├── predictions/
│   │   ├── test_predictions.csv
│   │   └── test_predictions.rds
│   ├── tables/
│   │   ├── benchmark_training.csv
│   │   ├── best_rf_parameters.csv
│   │   ├── best_xgb_parameters.csv
│   │   ├── data_cleaning_summary.csv
│   │   ├── delay_group_summary.csv
│   │   ├── delay_relationship_summary.csv
│   │   ├── descriptive_statistics.csv
│   │   ├── late_departure_summary.csv
│   │   ├── missing_value_summary.csv
│   │   ├── model_selection.csv
│   │   ├── monthly_test_performance.csv
│   │   ├── permutation_importance_raw.csv
│   │   ├── permutation_importance_summary.csv
│   │   ├── rf_tuning_results.csv
│   │   ├── sample_split_summary.csv
│   │   ├── selected_model_test_result.csv
│   │   ├── table1_test_performance.csv
│   │   ├── test_model_comparison.csv
│   │   ├── test_performance_by_delay_group.csv
│   │   ├── test_unseen_categories.csv
│   │   ├── validation_model_comparison.csv
│   │   ├── validation_test_comparison.csv
│   │   └── xgb_tuning_results.csv
│   └── session_info.txt
├── .gitignore
├── README.md
└── Zhengyang_Ding_AEDS6400_blog10.Rproj
```

**Generated locally:** Step 3 also writes `output/models/random_forest_final.rds`. This file is absent from the repository. Run Step 3 before Steps 4 and 5 even if the other saved model files are present.

## Workflow Summary

### 1) Data acquisition and preparation — `code/01_data_preparation.R`

Load the flight records, check missing values and duplicates, compute delay changes and calendar features, and save the chronological samples under `data/processed_data/`.

### 2) Exploratory analysis — `code/02_exploratory_analysis.R`

Use the training sample to summarize time recovery and plot departure and arrival delays against the unchanged-delay benchmark.

### 3) Model training and selection — `code/03_model_training.R`

Compare nine Random Forest settings and twelve XGBoost settings. Choose by validation mean absolute error (MAE), using root mean squared error (RMSE) to break ties. Refit both models on January–October and save the models, preprocessing information and validation results. This is the most computationally intensive step.

### 4) Out-of-sample evaluation — `code/04_model_evaluation.R`

Evaluate all three forecasts on the same test flights. Save individual predictions, summary errors and comparisons by month and departure delay group.

### 5) Model interpretation — `code/05_interpretability.R`

Check the selected machine-learning model against the saved test predictions. Shuffle each feature group ten times while keeping the observed departure delay fixed in the baseline. Save permutation importance, the second figure and R session information.

## Reproduction Instructions

### 1. Clone the repository

```bash
git clone https://github.com/AndreasDing569650/Zhengyang_Ding_AEDS6400_blog10.git
cd Zhengyang_Ding_AEDS6400_blog10
```

Alternatively, download the ZIP from GitHub and extract the entire folder. The extracted folder can retain its `-main` suffix.

### 2. Open the R project

Open `Zhengyang_Ding_AEDS6400_blog10.Rproj` in RStudio. The original analysis used R 4.4.3 on Windows with `ranger` 0.18.0 and `xgboost` 3.2.1.1. See [session information](output/session_info.txt) for the original package versions. Install missing dependencies once in the R console.

```r
packages <- c(
  "nycflights13", "dplyr", "lubridate", "readr", "ggplot2",
  "scales", "ranger", "xgboost", "Matrix", "tidyr"
)
missing_packages <- packages[!vapply(
  packages, requireNamespace, logical(1), quietly = TRUE
)]
if (length(missing_packages)) {
  install.packages(missing_packages, repos = "https://cloud.r-project.org")
}
```

Use a recent R release compatible with the installed packages. The scripts use seed 6400. Package versions and platforms can affect numerical results.

### 3. Run the scripts in order

From the project root, run each line separately in R. Wait for each stage to finish before starting the next.

```r
source("code/01_data_preparation.R")
source("code/02_exploratory_analysis.R")
source("code/03_model_training.R")
source("code/04_model_evaluation.R")
source("code/05_interpretability.R")
```

You can also open each saved script in RStudio and click **Source**. From another working directory, pass the path to the script to `source()` or `Rscript`. For example, from the parent of a cloned repository, run the following command in a terminal.

```bash
Rscript Zhengyang_Ding_AEDS6400_blog10/code/01_data_preparation.R
```

Each script locates the repository using the saved script path or a parent of the working directory. Keep the five files together in `code/`. No `.here` file, `here` package or manual working-directory change is required. Rerunning the analysis replaces the corresponding generated files in this checkout.

### 4. View the output

- [Departure and arrival delays](output/figures/figure1_departure_arrival_delay.png)
- [Validation results](output/tables/validation_model_comparison.csv)
- [Test performance](output/tables/table1_test_performance.csv)
- [Results by departure delay](output/tables/test_performance_by_delay_group.csv)
- [Permutation importance](output/figures/figure2_permutation_importance.png)

## Expected Interpretation

Random Forest had the lowest validation MAE. The original test results were as follows.

| Model | MAE (minutes) | RMSE (minutes) | MAE reduction |
|---|---:|---:|---:|
| Unchanged departure delay | 13.05 | 17.01 | — |
| Random Forest | 12.16 | 16.75 | 6.84% |
| XGBoost | 12.28 | 17.04 | 5.96% |

Random Forest reduced average absolute error by about 54 seconds per flight. For flights leaving more than an hour late, the reduction was about 30 seconds. Airline produced the largest increase in MAE when shuffled. This measures the model’s reliance on airline information when predicting changes in delay and does not establish a causal effect.
