# ============================================================
# Phase 5: Model Interpretability
# Permutation Feature Importance
# ============================================================

library(dplyr)
library(ggplot2)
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
# 5.1 Define paths
# ------------------------------------------------------------

processed_dir <- project_path("data", "processed_data")

model_dir <- project_path("output", "models")

table_dir <- project_path("output", "tables")

figure_dir <- project_path("output", "figures")

prediction_dir <- project_path("output", "predictions")

available_cores <- parallel::detectCores()

n_threads <- if (is.na(available_cores)) {
  2L
} else {
  max(1L, min(4L, available_cores - 1L))
}


# ------------------------------------------------------------
# 5.2 Load test data and model information
# ------------------------------------------------------------

test_data <- readRDS(
  file.path(processed_dir, "test_data.rds")
)

test_predictions <- readRDS(
  file.path(prediction_dir, "test_predictions.rds")
)

prep_final <- readRDS(
  file.path(model_dir, "preprocessor.rds")
)

model_selection <- readRDS(
  file.path(model_dir, "model_selection.rds")
)

interpret_model <- model_selection$best_ml_model

cat(
  "\nModel used for interpretation:",
  interpret_model,
  "\n"
)

cat(
  "Model selected on validation data:",
  model_selection$selected_model,
  "\n"
)

stopifnot(
  identical(
    test_data$flight_id,
    test_predictions$flight_id
  )
)


# ------------------------------------------------------------
# 5.3 Load selected machine-learning model
# ------------------------------------------------------------

if (interpret_model == "Random Forest") {
  
  final_model <- readRDS(
    file.path(
      model_dir,
      "random_forest_final.rds"
    )
  )
  
} else if (interpret_model == "XGBoost") {
  
  final_model <- xgb.load(
    file.path(
      model_dir,
      "xgboost_final.ubj"
    )
  )
  
} else {
  
  stop("Unknown machine-learning model.")
  
}


# ------------------------------------------------------------
# 5.4 Preprocessing functions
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
# 5.5 Prepare test data
# ------------------------------------------------------------

x_test <- apply_preprocessor(
  
  test_data,
  
  prep_final
  
)

actual_arrival <- test_data$arr_delay

# Keep the original baseline fixed

original_departure_delay <- test_data$dep_delay


# ------------------------------------------------------------
# 5.6 Define model prediction function
# ------------------------------------------------------------

predict_delay_change <- function(x) {
  
  if (interpret_model == "Random Forest") {
    
    result <- predict(
      
      final_model,
      
      data = x,
      
      num.threads = n_threads
      
    )$predictions
    
  } else {
    
    x_matrix <- make_xgb_matrix(x)
    
    stopifnot(
      
      identical(
        colnames(x_matrix),
        prep_final$xgb_columns
      )
      
    )
    
    result <- predict(
      
      final_model,
      
      newdata = xgb.DMatrix(x_matrix)
      
    )
    
  }
  
  as.numeric(result)
  
}


# ------------------------------------------------------------
# 5.7 Calculate original model MAE
# ------------------------------------------------------------

original_change_prediction <- predict_delay_change(
  x_test
)

original_arrival_prediction <-
  original_departure_delay +
  original_change_prediction

original_mae <- mean(
  abs(
    actual_arrival -
      original_arrival_prediction
  )
)

cat(
  "\nOriginal model MAE:",
  round(original_mae, 5),
  "\n"
)


# ------------------------------------------------------------
# 5.8 Verify Phase 4 and Phase 5 predictions
# ------------------------------------------------------------

reference_prediction <- if (
  interpret_model == "Random Forest"
) {
  
  test_predictions$pred_rf
  
} else {
  
  test_predictions$pred_xgb
  
}

prediction_difference <- max(
  abs(
    original_arrival_prediction -
      reference_prediction
  )
)

cat(
  "Maximum prediction difference:",
  prediction_difference,
  "\n"
)

stopifnot(
  prediction_difference < 1e-5
)


# ------------------------------------------------------------
# 5.9 Define feature groups
# ------------------------------------------------------------

feature_groups <- list(
  
  "Departure delay" = "dep_delay",
  
  "Flight distance" = "distance",
  
  "Airline" = "carrier",
  
  "Origin airport" = "origin",
  
  "Destination airport" = "dest",
  
  "Scheduled departure hour" = "hour",
  
  "Day of week" = "weekday",
  
  "Month" = c(
    "month_sin",
    "month_cos"
  )
  
)

n_repeats <- 10L


# ------------------------------------------------------------
# 5.10 Permutation feature importance
# ------------------------------------------------------------

importance_list <- vector(
  
  "list",
  
  length(feature_groups) * n_repeats
  
)

counter <- 1L

set.seed(6400)

for (feature_name in names(feature_groups)) {
  
  cat(
    "\nPermuting:",
    feature_name,
    "\n"
  )
  
  feature_columns <- feature_groups[[feature_name]]
  
  for (r in seq_len(n_repeats)) {
    
    # Copy the original predictors
    
    x_permuted <- x_test
    
    # Generate a common permutation for grouped features
    
    permutation_index <- sample.int(
      nrow(x_test)
    )
    
    # Shuffle selected predictor columns
    
    for (column in feature_columns) {
      
      x_permuted[[column]] <-
        x_test[[column]][permutation_index]
      
    }
    
    # Predict using permuted data
    
    permuted_change <- predict_delay_change(
      x_permuted
    )
    
    # Keep the actual departure delay fixed
    
    permuted_arrival <-
      original_departure_delay +
      permuted_change
    
    permuted_mae <- mean(
      
      abs(
        actual_arrival -
          permuted_arrival
      )
      
    )
    
    importance_list[[counter]] <- data.frame(
      
      Model = interpret_model,
      
      Feature = feature_name,
      
      Repetition = r,
      
      Original_MAE = original_mae,
      
      Permuted_MAE = permuted_mae,
      
      Increase_MAE = permuted_mae - original_mae
      
    )
    
    cat(
      
      "Repetition:", r,
      
      "| MAE increase:",
      
      round(
        permuted_mae - original_mae,
        5
      ),
      
      "\n"
      
    )
    
    counter <- counter + 1L
    
  }
  
  # Save intermediate results
  
  write_csv(
    
    bind_rows(importance_list),
    
    file.path(
      table_dir,
      "permutation_importance_raw.csv"
    )
    
  )
  
}


# ------------------------------------------------------------
# 5.11 Summarise importance results
# ------------------------------------------------------------

importance_raw <- bind_rows(
  importance_list
)

importance_summary <- importance_raw |>
  group_by(
    Model,
    Feature
  ) |>
  summarise(
    
    Repetitions = n(),
    
    Original_MAE = first(Original_MAE),
    
    Mean_Permuted_MAE = mean(Permuted_MAE),
    
    Mean_Increase_MAE = mean(Increase_MAE),
    
    SD_Increase_MAE = sd(Increase_MAE),
    
    Min_Increase_MAE = min(Increase_MAE),
    
    Max_Increase_MAE = max(Increase_MAE),
    
    .groups = "drop"
    
  ) |>
  mutate(
    
    Relative_Increase_Percent =
      100 * Mean_Increase_MAE /
      Original_MAE
    
  ) |>
  arrange(
    desc(Mean_Increase_MAE)
  ) |>
  mutate(
    Rank = row_number(),
    .before = 1
  )

cat("\nPermutation feature importance:\n")

print(as.data.frame(importance_summary))

write_csv(
  
  importance_raw,
  
  file.path(
    table_dir,
    "permutation_importance_raw.csv"
  )
  
)

write_csv(
  
  importance_summary,
  
  file.path(
    table_dir,
    "permutation_importance_summary.csv"
  )
  
)


# ------------------------------------------------------------
# 5.12 Prepare Figure 2
# ------------------------------------------------------------

importance_plot_data <- importance_summary |>
  mutate(
    
    Feature = reorder(
      Feature,
      Mean_Increase_MAE
    ),
    
    importance_label = sprintf(
      "%.3f",
      Mean_Increase_MAE
    )
    
  )


# ------------------------------------------------------------
# 5.13 Figure 2: Permutation feature importance
# ------------------------------------------------------------

figure2 <- ggplot(
  
  importance_plot_data,
  
  aes(
    x = Mean_Increase_MAE,
    y = Feature
  )
  
) +
  
  geom_vline(
    
    xintercept = 0,
    
    color = "#777777",
    
    linewidth = 0.4
    
  ) +
  
  geom_col(
    
    aes(fill = Mean_Increase_MAE >= 0),
    
    width = 0.66
    
  ) +
  
  scale_fill_manual(
    
    values = c(
      
      "TRUE" = "#376996",
      
      "FALSE" = "#AAAAAA"
      
    ),
    
    guide = "none"
    
  ) +
  
  geom_text(
    
    aes(
      
      label = importance_label,
      
      hjust = ifelse(
        Mean_Increase_MAE >= 0,
        -0.15,
        1.15
      )
      
    ),
    
    size = 3.6,
    
    color = "#333333"
    
  ) +
  
  scale_x_continuous(
    
    expand = expansion(
      mult = c(0.18, 0.25)
    )
    
  ) +
  
  coord_cartesian(
    clip = "off"
  ) +
  
  labs(
    
    title = "Which Features Improve Arrival Predictions?",
    
    subtitle = paste0(
      "Permutation feature importance for ",
      interpret_model
    ),
    
    x = "Increase in mean absolute error (minutes)",
    
    y = NULL,
    
    caption = paste0(
      
      "Each feature was randomly shuffled 10 times ",
      "in the test sample.\n",
      
      "The observed departure delay was held fixed ",
      "as the baseline prediction.\n",
      
      "Source: U.S. BTS via nycflights13, ",
      "November-December 2013."
      
    )
    
  ) +
  
  theme_minimal(base_size = 12) +
  
  theme(
    
    plot.title = element_text(
      face = "bold",
      size = 17,
      color = "#183153"
    ),
    
    plot.subtitle = element_text(
      size = 11,
      color = "#555555",
      margin = margin(b = 15)
    ),
    
    axis.title.x = element_text(
      face = "bold",
      margin = margin(t = 12)
    ),
    
    axis.text.y = element_text(
      size = 11,
      color = "#333333"
    ),
    
    panel.grid.major.y = element_blank(),
    
    panel.grid.minor = element_blank(),
    
    panel.grid.major.x = element_line(
      color = "#E6E6E6",
      linewidth = 0.35
    ),
    
    plot.caption = element_text(
      size = 8.5,
      color = "#666666",
      hjust = 0,
      margin = margin(t = 15)
    ),
    
    plot.title.position = "plot",
    
    plot.caption.position = "plot",
    
    plot.margin = margin(
      15, 30, 15, 15
    )
    
  )

print(figure2)


# ------------------------------------------------------------
# 5.14 Save Figure 2
# ------------------------------------------------------------

ggsave(
  
  filename = file.path(
    
    figure_dir,
    
    "figure2_permutation_importance.png"
    
  ),
  
  plot = figure2,
  
  width = 9,
  
  height = 5.8,
  
  dpi = 320,
  
  bg = "white"
  
)


# ------------------------------------------------------------
# 5.15 Display the most important features
# ------------------------------------------------------------

top_features <- importance_summary |>
  select(
    Rank,
    Feature,
    Mean_Increase_MAE,
    Relative_Increase_Percent
  ) |>
  slice_head(n = 3)

cat("\nTop three predictive features:\n")

print(top_features)


# ------------------------------------------------------------
# 5.16 Save session information
# ------------------------------------------------------------

capture.output(
  
  sessionInfo(),
  
  file = project_path(
    "output",
    "session_info.txt"
  )
  
)

cat("\nPhase 5 completed successfully.\n")