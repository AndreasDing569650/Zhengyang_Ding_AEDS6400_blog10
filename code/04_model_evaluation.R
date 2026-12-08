# ============================================================
# Phase 4: Out-of-Sample Evaluation
# ============================================================

library(dplyr)
library(tidyr)
library(readr)
library(ranger)
library(xgboost)
library(Matrix)

# Locate this checkout from source(), Rscript, or the working directory.
# The repository name may change when GitHub extracts a ZIP archive.
repo_root <- local({
  source_files <- unlist(lapply(sys.frames(), function(frame) frame$ofile))
  args <- commandArgs(trailingOnly = FALSE)
  scripts <- c(rev(source_files), sub("^--file=", "", grep("^--file=", args, value = TRUE)))
  scripts <- scripts[!is.na(scripts) & file.exists(scripts)]
  starts <- c(dirname(scripts), getwd())
  find_root <- function(start) {
    path <- normalizePath(start, winslash = "/", mustWork = TRUE)
    repeat {
      if (file.exists(file.path(path, "code", "01_data_preparation.R")) &&
          file.exists(file.path(path, "code", "05_interpretability.R"))) {
        return(path)
      }
      parent <- dirname(path)
      if (identical(parent, path)) return(NULL)
      path <- parent
    }
  }
  roots <- Filter(Negate(is.null), lapply(unique(starts), find_root))
  if (!length(roots)) {
    stop("Cannot locate the project. Extract the full repository and source the saved script in code/.")
  }
  roots[[1L]]
})

project_path <- function(...) file.path(repo_root, ...)

set.seed(6400)


# ------------------------------------------------------------
# 4.1 Define paths
# ------------------------------------------------------------

processed_dir <- project_path("data", "processed_data")

model_dir <- project_path("output", "models")

table_dir <- project_path("output", "tables")

prediction_dir <- project_path("output", "predictions")

dir.create(
  prediction_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

available_cores <- parallel::detectCores()

n_threads <- if (is.na(available_cores)) {
  2L
} else {
  max(1L, min(4L, available_cores - 1L))
}


# ------------------------------------------------------------
# 4.2 Load test data and final models
# ------------------------------------------------------------

test_data <- readRDS(
  file.path(processed_dir, "test_data.rds")
)

rf_final <- readRDS(
  file.path(model_dir, "random_forest_final.rds")
)

xgb_final <- xgb.load(
  file.path(model_dir, "xgboost_final.ubj")
)

prep_final <- readRDS(
  file.path(model_dir, "preprocessor.rds")
)

model_selection <- readRDS(
  file.path(model_dir, "model_selection.rds")
)

cat("Test observations:", nrow(test_data), "\n")

cat(
  "Previously selected model:",
  model_selection$selected_model,
  "\n"
)


# ------------------------------------------------------------
# 4.3 Check unseen categories
# ------------------------------------------------------------

unseen_categories <- bind_rows(
  
  lapply(prep_final$categorical, function(v) {
    
    values <- as.character(test_data[[v]])
    
    unseen <- !values %in% prep_final$levels[[v]]
    
    data.frame(
      
      variable = v,
      
      unseen_observations = sum(unseen),
      
      unseen_categories = length(
        unique(values[unseen])
      ),
      
      fallback_category = prep_final$fallback[[v]]
      
    )
    
  })
  
)

cat("\nUnseen test categories:\n")

print(unseen_categories)

write_csv(
  unseen_categories,
  file.path(table_dir, "test_unseen_categories.csv")
)


# ------------------------------------------------------------
# 4.4 Preprocessing functions
# ------------------------------------------------------------

apply_preprocessor <- function(data, prep) {
  
  x <- as.data.frame(
    data[, prep$predictors, drop = FALSE]
  )
  
  for (v in prep$categorical) {
    
    values <- as.character(x[[v]])
    
    unseen <- !values %in% prep$levels[[v]]
    
    values[unseen] <- prep$fallback[[v]]
    
    x[[v]] <- factor(
      values,
      levels = prep$levels[[v]]
    )
    
  }
  
  stopifnot(!anyNA(x))
  
  x
  
}


make_xgb_matrix <- function(x) {
  
  factor_names <- names(x)[
    vapply(x, is.factor, logical(1))
  ]
  
  contrast_list <- lapply(
    x[factor_names],
    function(z) contrasts(z, contrasts = FALSE)
  )
  
  Matrix::sparse.model.matrix(
    ~ . - 1,
    data = x,
    contrasts.arg = contrast_list
  )
  
}


# ------------------------------------------------------------
# 4.5 Prepare test predictors
# ------------------------------------------------------------

x_test <- apply_preprocessor(
  test_data,
  prep_final
)

xgb_test_matrix <- make_xgb_matrix(
  x_test
)

stopifnot(
  
  identical(
    colnames(xgb_test_matrix),
    prep_final$xgb_columns
  )
  
)

dtest <- xgb.DMatrix(
  data = xgb_test_matrix
)


# ------------------------------------------------------------
# 4.6 Generate test predictions
# ------------------------------------------------------------

# Naive benchmark

pred_naive <- test_data$dep_delay


# Random Forest

rf_change <- predict(
  
  rf_final,
  
  data = x_test,
  
  num.threads = n_threads
  
)$predictions

pred_rf <- test_data$dep_delay + rf_change


# XGBoost

xgb_change <- predict(
  
  xgb_final,
  
  newdata = dtest
  
)

pred_xgb <- test_data$dep_delay + xgb_change


# Prediction checks

stopifnot(
  
  length(pred_naive) == nrow(test_data),
  
  length(pred_rf) == nrow(test_data),
  
  length(pred_xgb) == nrow(test_data),
  
  all(is.finite(pred_naive)),
  
  all(is.finite(pred_rf)),
  
  all(is.finite(pred_xgb))
  
)


# ------------------------------------------------------------
# 4.7 Save individual predictions
# ------------------------------------------------------------

test_predictions <- test_data |>
  select(
    flight_id,
    flight_date,
    month,
    origin,
    dest,
    carrier,
    distance,
    dep_delay,
    arr_delay,
    delay_change
  ) |>
  mutate(
    
    pred_naive = pred_naive,
    
    pred_rf = pred_rf,
    
    pred_xgb = pred_xgb,
    
    error_naive = arr_delay - pred_naive,
    
    error_rf = arr_delay - pred_rf,
    
    error_xgb = arr_delay - pred_xgb,
    
    abs_error_naive = abs(error_naive),
    
    abs_error_rf = abs(error_rf),
    
    abs_error_xgb = abs(error_xgb)
    
  )

saveRDS(
  test_predictions,
  file.path(
    prediction_dir,
    "test_predictions.rds"
  )
)

write_csv(
  test_predictions,
  file.path(
    prediction_dir,
    "test_predictions.csv"
  )
)


# ------------------------------------------------------------
# 4.8 Define evaluation metrics
# ------------------------------------------------------------

evaluate_model <- function(
    actual,
    predicted,
    model_name
) {
  
  error <- actual - predicted
  
  data.frame(
    
    Model = model_name,
    
    Observations = length(actual),
    
    MAE = mean(abs(error)),
    
    RMSE = sqrt(mean(error^2)),
    
    Mean_Error = mean(error),
    
    Median_Absolute_Error = median(abs(error)),
    
    Within_10_Minutes = mean(abs(error) <= 10),
    
    Within_15_Minutes = mean(abs(error) <= 15)
    
  )
  
}


# ------------------------------------------------------------
# 4.9 Evaluate all models
# ------------------------------------------------------------

test_results <- bind_rows(
  
  evaluate_model(
    
    test_data$arr_delay,
    
    pred_naive,
    
    "Naive Benchmark"
    
  ),
  
  evaluate_model(
    
    test_data$arr_delay,
    
    pred_rf,
    
    "Random Forest"
    
  ),
  
  evaluate_model(
    
    test_data$arr_delay,
    
    pred_xgb,
    
    "XGBoost"
    
  )
  
)

benchmark_mae <- test_results$MAE[
  test_results$Model == "Naive Benchmark"
]

benchmark_rmse <- test_results$RMSE[
  test_results$Model == "Naive Benchmark"
]

test_results <- test_results |>
  mutate(
    
    MAE_Improvement_Minutes =
      benchmark_mae - MAE,
    
    MAE_Improvement_Percent =
      100 * (benchmark_mae - MAE) /
      benchmark_mae,
    
    RMSE_Improvement_Percent =
      100 * (benchmark_rmse - RMSE) /
      benchmark_rmse,
    
    Selected_On_Validation =
      Model == model_selection$selected_model
    
  )

cat("\nComplete test results:\n")

print(as.data.frame(test_results))

write_csv(
  test_results,
  file.path(
    table_dir,
    "test_model_comparison.csv"
  )
)


# ------------------------------------------------------------
# 4.10 Table 1: Main blog results
# ------------------------------------------------------------

table1 <- test_results |>
  transmute(
    
    Model = Model,
    
    `MAE (minutes)` = round(MAE, 2),
    
    `RMSE (minutes)` = round(RMSE, 2),
    
    `MAE Improvement (%)` = round(
      MAE_Improvement_Percent,
      2
    )
    
  )

cat("\n========================================\n")

cat("TABLE 1: OUT-OF-SAMPLE PERFORMANCE\n")

cat("========================================\n")

print(as.data.frame(table1))

write_csv(
  table1,
  file.path(
    table_dir,
    "table1_test_performance.csv"
  )
)


# ------------------------------------------------------------
# 4.11 Compare validation and test performance
# ------------------------------------------------------------

validation_test_comparison <-
  model_selection$validation_comparison |>
  select(
    Model,
    Validation_MAE = MAE,
    Validation_RMSE = RMSE
  ) |>
  left_join(
    
    test_results |>
      select(
        Model,
        Test_MAE = MAE,
        Test_RMSE = RMSE
      ),
    
    by = "Model"
    
  ) |>
  mutate(
    
    MAE_Change = Test_MAE - Validation_MAE,
    
    RMSE_Change = Test_RMSE - Validation_RMSE
    
  )

cat("\nValidation versus test performance:\n")

print(validation_test_comparison)

write_csv(
  validation_test_comparison,
  file.path(
    table_dir,
    "validation_test_comparison.csv"
  )
)


# ------------------------------------------------------------
# 4.12 Performance by departure delay group
# ------------------------------------------------------------

group_performance <- test_predictions |>
  mutate(
    
    delay_group = case_when(
      
      dep_delay <= 0 ~ "Early or on time",
      
      dep_delay <= 15 ~ "1-15 minutes",
      
      dep_delay <= 30 ~ "16-30 minutes",
      
      dep_delay <= 60 ~ "31-60 minutes",
      
      TRUE ~ "More than 60 minutes"
      
    ),
    
    delay_group = factor(
      
      delay_group,
      
      levels = c(
        "Early or on time",
        "1-15 minutes",
        "16-30 minutes",
        "31-60 minutes",
        "More than 60 minutes"
      )
      
    )
    
  ) |>
  group_by(delay_group) |>
  summarise(
    
    Observations = n(),
    
    Naive_MAE = mean(abs_error_naive),
    
    RF_MAE = mean(abs_error_rf),
    
    XGB_MAE = mean(abs_error_xgb),
    
    RF_Improvement_Percent =
      100 * (
        Naive_MAE - RF_MAE
      ) / Naive_MAE,
    
    XGB_Improvement_Percent =
      100 * (
        Naive_MAE - XGB_MAE
      ) / Naive_MAE,
    
    .groups = "drop"
    
  )

cat("\nPerformance by departure delay group:\n")

print(group_performance)

write_csv(
  group_performance,
  file.path(
    table_dir,
    "test_performance_by_delay_group.csv"
  )
)


# ------------------------------------------------------------
# 4.13 Monthly test performance
# ------------------------------------------------------------

monthly_performance <- test_predictions |>
  group_by(month) |>
  summarise(
    
    Observations = n(),
    
    Naive_MAE = mean(abs_error_naive),
    
    RF_MAE = mean(abs_error_rf),
    
    XGB_MAE = mean(abs_error_xgb),
    
    .groups = "drop"
    
  )

cat("\nMonthly test performance:\n")

print(monthly_performance)

write_csv(
  monthly_performance,
  file.path(
    table_dir,
    "monthly_test_performance.csv"
  )
)


# ------------------------------------------------------------
# 4.14 Summarise selected model performance
# ------------------------------------------------------------

selected_test_result <- test_results |>
  filter(Selected_On_Validation)

cat("\nSelected model test performance:\n")

print(as.data.frame(selected_test_result))

write_csv(
  selected_test_result,
  file.path(
    table_dir,
    "selected_model_test_result.csv"
  )
)

cat("\nPhase 4 completed successfully.\n")