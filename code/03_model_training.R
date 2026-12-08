# ============================================================
# Phase 3: Model Training and Hyperparameter Tuning
# ============================================================

library(dplyr)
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
# 3.1 Paths and computational settings
# ------------------------------------------------------------

processed_dir <- project_path("data", "processed_data")

model_dir <- project_path("output", "models")

table_dir <- project_path("output", "tables")

dir.create(
  model_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  table_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

available_cores <- parallel::detectCores()

n_threads <- if (is.na(available_cores)) {
  2L
} else {
  max(1L, min(4L, available_cores - 1L))
}

cat("Number of threads:", n_threads, "\n")


# ------------------------------------------------------------
# 3.2 Load training and validation data
# ------------------------------------------------------------

train_data <- readRDS(
  file.path(processed_dir, "train_data.rds")
)

validation_data <- readRDS(
  file.path(processed_dir, "validation_data.rds")
)

cat("Training observations:", nrow(train_data), "\n")

cat("Validation observations:", nrow(validation_data), "\n")


# ------------------------------------------------------------
# 3.3 Define predictors
# ------------------------------------------------------------

predictor_vars <- c(
  "dep_delay",
  "distance",
  "carrier",
  "origin",
  "dest",
  "hour",
  "weekday",
  "month_sin",
  "month_cos"
)

categorical_vars <- c(
  "carrier",
  "origin",
  "dest",
  "weekday"
)

stopifnot(
  !any(
    c("arr_delay", "delay_change") %in%
      predictor_vars
  )
)


# ------------------------------------------------------------
# 3.4 Define evaluation metrics
# ------------------------------------------------------------

calculate_metrics <- function(actual, predicted) {
  
  stopifnot(
    length(actual) == length(predicted),
    all(is.finite(actual)),
    all(is.finite(predicted))
  )
  
  data.frame(
    
    MAE = mean(
      abs(actual - predicted)
    ),
    
    RMSE = sqrt(
      mean(
        (actual - predicted)^2
      )
    ),
    
    Mean_Error = mean(
      actual - predicted
    )
    
  )
  
}


# ------------------------------------------------------------
# 3.5 Define preprocessing functions
# ------------------------------------------------------------

# Learn categorical levels using training data only.
# Previously unseen categories are mapped to the
# most frequent category in the fitting sample.

fit_preprocessor <- function(data) {
  
  level_list <- list()
  
  fallback_list <- list()
  
  for (v in categorical_vars) {
    
    values <- as.character(data[[v]])
    
    level_list[[v]] <- sort(unique(values))
    
    fallback_list[[v]] <- names(
      sort(
        table(values),
        decreasing = TRUE
      )
    )[1]
    
  }
  
  list(
    predictors = predictor_vars,
    categorical = categorical_vars,
    levels = level_list,
    fallback = fallback_list
  )
  
}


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


# Construct sparse model matrix for XGBoost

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
# 3.6 Prepare model inputs
# ------------------------------------------------------------

prep_train <- fit_preprocessor(train_data)

x_train <- apply_preprocessor(
  train_data,
  prep_train
)

x_validation <- apply_preprocessor(
  validation_data,
  prep_train
)

y_train <- train_data$delay_change

y_validation <- validation_data$delay_change

stopifnot(
  identical(
    names(x_train),
    names(x_validation)
  )
)


# ------------------------------------------------------------
# 3.7 Evaluate naive benchmark
# ------------------------------------------------------------

benchmark_validation <- calculate_metrics(
  
  actual = validation_data$arr_delay,
  
  predicted = validation_data$dep_delay
  
) |>
  mutate(
    Model = "Naive Benchmark",
    .before = 1
  )

cat("\nValidation benchmark:\n")

print(benchmark_validation)


# ============================================================
# PART A: RANDOM FOREST
# ============================================================


# ------------------------------------------------------------
# 3.8 Define Random Forest tuning grid
# ------------------------------------------------------------

rf_grid <- expand.grid(
  
  mtry = c(2L, 4L, 6L),
  
  min.node.size = c(5L, 20L, 50L),
  
  num.trees = 500L,
  
  KEEP.OUT.ATTRS = FALSE
  
)

rf_results_list <- vector(
  "list",
  nrow(rf_grid)
)

cat("\nRandom Forest tuning grid:\n")

print(rf_grid)


# ------------------------------------------------------------
# 3.9 Tune Random Forest
# ------------------------------------------------------------

for (i in seq_len(nrow(rf_grid))) {
  
  cat(
    "\nRandom Forest:",
    i,
    "of",
    nrow(rf_grid),
    "\n"
  )
  
  cat(
    "mtry =", rf_grid$mtry[i],
    "| min.node.size =", rf_grid$min.node.size[i],
    "\n"
  )
  
  rf_fit <- ranger(
    
    x = x_train,
    
    y = y_train,
    
    num.trees = rf_grid$num.trees[i],
    
    mtry = rf_grid$mtry[i],
    
    min.node.size = rf_grid$min.node.size[i],
    
    respect.unordered.factors = "order",
    
    importance = "none",
    
    write.forest = TRUE,
    
    oob.error = FALSE,
    
    num.threads = n_threads,
    
    seed = 6400
    
  )
  
  # Predict the change in delay
  
  rf_change_prediction <- predict(
    
    rf_fit,
    
    data = x_validation,
    
    num.threads = n_threads
    
  )$predictions
  
  # Convert to predicted arrival delay
  
  rf_arrival_prediction <-
    validation_data$dep_delay +
    rf_change_prediction
  
  rf_metrics <- calculate_metrics(
    
    actual = validation_data$arr_delay,
    
    predicted = rf_arrival_prediction
    
  )
  
  rf_results_list[[i]] <- bind_cols(
    
    rf_grid[i, , drop = FALSE],
    
    rf_metrics
    
  )
  
  print(rf_results_list[[i]])
  
  # Save intermediate results
  
  write_csv(
    bind_rows(rf_results_list),
    file.path(
      table_dir,
      "rf_tuning_results.csv"
    )
  )
  
  rm(rf_fit)
  
  invisible(gc())
  
}


# ------------------------------------------------------------
# 3.10 Select best Random Forest
# ------------------------------------------------------------

rf_results <- bind_rows(
  rf_results_list
) |>
  arrange(MAE, RMSE)

best_rf <- rf_results |>
  slice(1)

cat("\nRandom Forest tuning results:\n")

print(rf_results)

cat("\nBest Random Forest parameters:\n")

print(best_rf)

write_csv(
  rf_results,
  file.path(table_dir, "rf_tuning_results.csv")
)

write_csv(
  best_rf,
  file.path(table_dir, "best_rf_parameters.csv")
)


# ============================================================
# PART B: XGBOOST
# ============================================================


# ------------------------------------------------------------
# 3.11 Construct XGBoost matrices
# ------------------------------------------------------------

xgb_train_matrix <- make_xgb_matrix(
  x_train
)

xgb_validation_matrix <- make_xgb_matrix(
  x_validation
)

stopifnot(
  
  identical(
    colnames(xgb_train_matrix),
    colnames(xgb_validation_matrix)
  )
  
)

dtrain <- xgb.DMatrix(
  
  data = xgb_train_matrix,
  
  label = y_train
  
)

dvalidation <- xgb.DMatrix(
  
  data = xgb_validation_matrix
  
)

cat("\nXGBoost training matrix dimensions:\n")

print(dim(xgb_train_matrix))


# ------------------------------------------------------------
# 3.12 Define XGBoost tuning grid
# ------------------------------------------------------------

xgb_grid <- expand.grid(
  
  nrounds = c(100L, 300L, 500L),
  
  max_depth = c(3L, 6L),
  
  eta = c(0.05, 0.10),
  
  KEEP.OUT.ATTRS = FALSE
  
)

xgb_results_list <- vector(
  "list",
  nrow(xgb_grid)
)

cat("\nXGBoost tuning grid:\n")

print(xgb_grid)


# ------------------------------------------------------------
# 3.13 Tune XGBoost
# ------------------------------------------------------------

for (i in seq_len(nrow(xgb_grid))) {
  
  cat(
    "\nXGBoost:",
    i,
    "of",
    nrow(xgb_grid),
    "\n"
  )
  
  cat(
    "nrounds =", xgb_grid$nrounds[i],
    "| max_depth =", xgb_grid$max_depth[i],
    "| eta =", xgb_grid$eta[i],
    "\n"
  )
  
  set.seed(6400)
  
  xgb_params <- list(
    
    objective = "reg:squarederror",
    
    eval_metric = "mae",
    
    max_depth = xgb_grid$max_depth[i],
    
    eta = xgb_grid$eta[i],
    
    subsample = 0.8,
    
    colsample_bytree = 1,
    
    min_child_weight = 1,
    
    tree_method = "hist",
    
    nthread = n_threads
    
  )
  
  xgb_fit <- xgb.train(
    
    params = xgb_params,
    
    data = dtrain,
    
    nrounds = xgb_grid$nrounds[i],
    
    verbose = 0
    
  )
  
  xgb_change_prediction <- predict(
    
    xgb_fit,
    
    newdata = dvalidation
    
  )
  
  xgb_arrival_prediction <-
    validation_data$dep_delay +
    xgb_change_prediction
  
  xgb_metrics <- calculate_metrics(
    
    actual = validation_data$arr_delay,
    
    predicted = xgb_arrival_prediction
    
  )
  
  xgb_results_list[[i]] <- bind_cols(
    
    xgb_grid[i, , drop = FALSE],
    
    xgb_metrics
    
  )
  
  print(xgb_results_list[[i]])
  
  # Save intermediate results
  
  write_csv(
    bind_rows(xgb_results_list),
    file.path(
      table_dir,
      "xgb_tuning_results.csv"
    )
  )
  
  rm(xgb_fit)
  
  invisible(gc())
  
}


# ------------------------------------------------------------
# 3.14 Select best XGBoost
# ------------------------------------------------------------

xgb_results <- bind_rows(
  xgb_results_list
) |>
  arrange(MAE, RMSE)

best_xgb <- xgb_results |>
  slice(1)

cat("\nXGBoost tuning results:\n")

print(xgb_results)

cat("\nBest XGBoost parameters:\n")

print(best_xgb)

write_csv(
  xgb_results,
  file.path(table_dir, "xgb_tuning_results.csv")
)

write_csv(
  best_xgb,
  file.path(table_dir, "best_xgb_parameters.csv")
)


# ============================================================
# PART C: VALIDATION MODEL COMPARISON
# ============================================================


# ------------------------------------------------------------
# 3.15 Compare models on validation data
# ------------------------------------------------------------

rf_validation <- best_rf |>
  select(MAE, RMSE, Mean_Error) |>
  mutate(
    Model = "Random Forest",
    .before = 1
  )

xgb_validation <- best_xgb |>
  select(MAE, RMSE, Mean_Error) |>
  mutate(
    Model = "XGBoost",
    .before = 1
  )

validation_comparison <- bind_rows(
  
  benchmark_validation,
  
  rf_validation,
  
  xgb_validation
  
) |>
  mutate(
    
    MAE_Improvement_Percent =
      100 * (
        benchmark_validation$MAE - MAE
      ) / benchmark_validation$MAE
    
  ) |>
  arrange(MAE, RMSE)

cat("\nValidation model comparison:\n")

print(validation_comparison)

write_csv(
  validation_comparison,
  file.path(
    table_dir,
    "validation_model_comparison.csv"
  )
)


# ------------------------------------------------------------
# 3.16 Select preferred model
# ------------------------------------------------------------

selected_model <- validation_comparison$Model[1]

best_ml_model <- validation_comparison |>
  filter(Model != "Naive Benchmark") |>
  slice(1) |>
  pull(Model)

cat(
  "\nSelected model based on validation MAE:",
  selected_model,
  "\n"
)

cat(
  "Best machine-learning model:",
  best_ml_model,
  "\n"
)

model_selection <- data.frame(
  
  selected_model = selected_model,
  
  best_ml_model = best_ml_model,
  
  selection_metric = "Validation MAE",
  
  secondary_metric = "Validation RMSE"
  
)

write_csv(
  model_selection,
  file.path(table_dir, "model_selection.csv")
)


# ============================================================
# PART D: FINAL MODEL REFITTING
# ============================================================


# ------------------------------------------------------------
# 3.17 Combine training and validation sets
# ------------------------------------------------------------

development_data <- bind_rows(
  
  train_data,
  
  validation_data
  
)

cat(
  "\nDevelopment observations:",
  nrow(development_data),
  "\n"
)

prep_final <- fit_preprocessor(
  development_data
)

x_development <- apply_preprocessor(
  
  development_data,
  
  prep_final
  
)

y_development <- development_data$delay_change


# Free unnecessary memory

rm(
  xgb_train_matrix,
  xgb_validation_matrix,
  dtrain,
  dvalidation,
  x_train,
  x_validation
)

invisible(gc())


# ------------------------------------------------------------
# 3.18 Refit Random Forest
# ------------------------------------------------------------

cat("\nRefitting final Random Forest...\n")

rf_final <- ranger(
  
  x = x_development,
  
  y = y_development,
  
  num.trees = best_rf$num.trees[[1]],
  
  mtry = best_rf$mtry[[1]],
  
  min.node.size = best_rf$min.node.size[[1]],
  
  respect.unordered.factors = "order",
  
  importance = "none",
  
  write.forest = TRUE,
  
  oob.error = FALSE,
  
  num.threads = n_threads,
  
  seed = 6400
  
)

saveRDS(
  
  rf_final,
  
  file.path(model_dir, "random_forest_final.rds"),
  
  compress = FALSE
  
)

rm(rf_final)

invisible(gc())


# ------------------------------------------------------------
# 3.19 Refit XGBoost
# ------------------------------------------------------------

cat("\nRefitting final XGBoost...\n")

xgb_development_matrix <- make_xgb_matrix(
  x_development
)

ddevelopment <- xgb.DMatrix(
  
  data = xgb_development_matrix,
  
  label = y_development
  
)

final_xgb_params <- list(
  
  objective = "reg:squarederror",
  
  eval_metric = "mae",
  
  max_depth = best_xgb$max_depth[[1]],
  
  eta = best_xgb$eta[[1]],
  
  subsample = 0.8,
  
  colsample_bytree = 1,
  
  min_child_weight = 1,
  
  tree_method = "hist",
  
  nthread = n_threads
  
)

set.seed(6400)

xgb_final <- xgb.train(
  
  params = final_xgb_params,
  
  data = ddevelopment,
  
  nrounds = best_xgb$nrounds[[1]],
  
  verbose = 0
  
)

xgb.save(
  
  xgb_final,
  
  file.path(model_dir, "xgboost_final.ubj")
  
)


# ------------------------------------------------------------
# 3.20 Save preprocessing information
# ------------------------------------------------------------

prep_final$xgb_columns <- colnames(
  xgb_development_matrix
)

saveRDS(
  prep_final,
  file.path(model_dir, "preprocessor.rds")
)

saveRDS(
  
  list(
    
    best_rf = best_rf,
    
    best_xgb = best_xgb,
    
    selected_model = selected_model,
    
    best_ml_model = best_ml_model,
    
    validation_comparison = validation_comparison
    
  ),
  
  file.path(model_dir, "model_selection.rds")
  
)


# ------------------------------------------------------------
# 3.21 Final output
# ------------------------------------------------------------

cat("\n====================================\n")

cat("FINAL VALIDATION RESULTS\n")

cat("====================================\n")

print(validation_comparison)

cat("\nBest Random Forest:\n")

print(best_rf)

cat("\nBest XGBoost:\n")

print(best_xgb)

cat("\nSelected model:", selected_model, "\n")

cat("\nPhase 3 completed successfully.\n")