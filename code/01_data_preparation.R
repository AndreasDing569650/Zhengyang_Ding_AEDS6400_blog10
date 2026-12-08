# ============================================================
# Phase 1: Data Preparation
# Blog Post 10: Applied Machine Learning
# ============================================================

library(nycflights13)
library(dplyr)
library(lubridate)
library(readr)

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
# 1.1 Define project paths
# ------------------------------------------------------------

raw_dir <- project_path("data", "raw_data")

processed_dir <- project_path("data", "processed_data")

table_dir <- project_path("output", "tables")

for (folder in c(raw_dir, processed_dir, table_dir)) {
  
  dir.create(
    folder,
    recursive = TRUE,
    showWarnings = FALSE
  )
  
}

cat("Project root:", project_path(), "\n")


# ------------------------------------------------------------
# 1.2 Load raw data
# ------------------------------------------------------------

flights_raw <- nycflights13::flights

cat("\nRaw data dimensions:\n")

print(dim(flights_raw))

glimpse(flights_raw)

# Save original data

saveRDS(
  flights_raw,
  file.path(raw_dir, "flights_raw.rds")
)


# ------------------------------------------------------------
# 1.3 Inspect missing values
# ------------------------------------------------------------

missing_summary <- data.frame(
  variable = names(flights_raw),
  missing_count = vapply(
    flights_raw,
    function(x) sum(is.na(x)),
    numeric(1)
  )
) |>
  mutate(
    missing_percentage = round(
      100 * missing_count / nrow(flights_raw),
      3
    )
  ) |>
  arrange(desc(missing_count))

cat("\nMissing value summary:\n")

print(missing_summary)

write_csv(
  missing_summary,
  file.path(table_dir, "missing_value_summary.csv")
)


# ------------------------------------------------------------
# 1.4 Check duplicate observations
# ------------------------------------------------------------

duplicate_count <- sum(duplicated(flights_raw))

cat(
  "\nNumber of exact duplicate rows:",
  duplicate_count,
  "\n"
)


# ------------------------------------------------------------
# 1.5 Select relevant variables
# ------------------------------------------------------------

flights_selected <- flights_raw |>
  mutate(
    flight_id = row_number()
  ) |>
  select(
    flight_id,
    year,
    month,
    day,
    carrier,
    origin,
    dest,
    distance,
    hour,
    dep_delay,
    arr_delay
  )


# ------------------------------------------------------------
# 1.6 Remove observations with missing required variables
# ------------------------------------------------------------

flights_clean <- flights_selected |>
  filter(
    !is.na(dep_delay),
    !is.na(arr_delay),
    !is.na(carrier),
    !is.na(origin),
    !is.na(dest),
    !is.na(distance),
    !is.na(hour)
  )

cat(
  "\nObservations before cleaning:",
  nrow(flights_selected),
  "\n"
)

cat(
  "Observations after cleaning:",
  nrow(flights_clean),
  "\n"
)

cat(
  "Observations removed:",
  nrow(flights_selected) - nrow(flights_clean),
  "\n"
)


# ------------------------------------------------------------
# 1.7 Feature engineering
# ------------------------------------------------------------

flights_clean <- flights_clean |>
  mutate(
    
    # Scheduled departure date
    
    flight_date = make_date(
      year,
      month,
      day
    ),
    
    # Day of the week: Monday = 1, Sunday = 7
    
    weekday = wday(
      flight_date,
      week_start = 1
    ),
    
    # Cyclical encoding of month
    
    month_sin = sin(
      2 * pi * (month - 1) / 12
    ),
    
    month_cos = cos(
      2 * pi * (month - 1) / 12
    ),
    
    # Change in delay during the trip
    
    delay_change = arr_delay - dep_delay,
    
    # Chronological sample split
    
    sample = case_when(
      month <= 8 ~ "Training",
      month <= 10 ~ "Validation",
      TRUE ~ "Test"
    )
    
  ) |>
  arrange(
    flight_date,
    hour,
    flight_id
  ) |>
  select(
    flight_id,
    flight_date,
    year,
    month,
    day,
    weekday,
    hour,
    carrier,
    origin,
    dest,
    distance,
    dep_delay,
    month_sin,
    month_cos,
    arr_delay,
    delay_change,
    sample
  )


# ------------------------------------------------------------
# 1.8 Data quality checks
# ------------------------------------------------------------

stopifnot(
  !anyNA(flights_clean),
  all(flights_clean$distance > 0),
  all(flights_clean$weekday %in% 1:7),
  all(flights_clean$month %in% 1:12),
  all(flights_clean$hour %in% 0:24),
  !anyDuplicated(flights_clean$flight_id)
)

stopifnot(
  all(
    flights_clean$arr_delay ==
      flights_clean$dep_delay +
      flights_clean$delay_change
  )
)

cat("\nData quality checks passed.\n")


# ------------------------------------------------------------
# 1.9 Construct train, validation and test samples
# ------------------------------------------------------------

train_data <- flights_clean |>
  filter(sample == "Training")

validation_data <- flights_clean |>
  filter(sample == "Validation")

test_data <- flights_clean |>
  filter(sample == "Test")


# Verify chronological order

stopifnot(
  
  max(train_data$flight_date) <
    min(validation_data$flight_date),
  
  max(validation_data$flight_date) <
    min(test_data$flight_date),
  
  nrow(train_data) +
    nrow(validation_data) +
    nrow(test_data) ==
    nrow(flights_clean)
  
)


# ------------------------------------------------------------
# 1.10 Sample split summary
# ------------------------------------------------------------

sample_summary <- flights_clean |>
  group_by(sample) |>
  summarise(
    observations = n(),
    start_date = min(flight_date),
    end_date = max(flight_date),
    .groups = "drop"
  ) |>
  mutate(
    percentage = round(
      100 * observations /
        sum(observations),
      2
    )
  ) |>
  arrange(start_date)

cat("\nSample split summary:\n")

print(sample_summary)

write_csv(
  sample_summary,
  file.path(table_dir, "sample_split_summary.csv")
)


# ------------------------------------------------------------
# 1.11 Data cleaning summary
# ------------------------------------------------------------

cleaning_summary <- data.frame(
  
  stage = c(
    "Original observations",
    "Exact duplicate rows identified",
    "Observations removed for missing values",
    "Final observations"
  ),
  
  observations = c(
    nrow(flights_raw),
    duplicate_count,
    nrow(flights_selected) - nrow(flights_clean),
    nrow(flights_clean)
  )
  
)

print(cleaning_summary)

write_csv(
  cleaning_summary,
  file.path(table_dir, "data_cleaning_summary.csv")
)


# ------------------------------------------------------------
# 1.12 Save processed datasets
# ------------------------------------------------------------

saveRDS(
  flights_clean,
  file.path(processed_dir, "flights_clean.rds")
)

saveRDS(
  train_data,
  file.path(processed_dir, "train_data.rds")
)

saveRDS(
  validation_data,
  file.path(processed_dir, "validation_data.rds")
)

saveRDS(
  test_data,
  file.path(processed_dir, "test_data.rds")
)


# ------------------------------------------------------------
# 1.13 Final checks
# ------------------------------------------------------------

cat("\nFinal dataset structure:\n")

glimpse(flights_clean)

cat("\nTraining observations:", nrow(train_data))

cat("\nValidation observations:", nrow(validation_data))

cat("\nTest observations:", nrow(test_data))

cat("\n\nPhase 1 completed successfully.\n")