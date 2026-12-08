# ============================================================
# Phase 2: Exploratory Data Analysis
# ============================================================

library(dplyr)
library(ggplot2)
library(readr)
library(scales)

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
# 2.1 Load training data
# ------------------------------------------------------------

train_data <- readRDS(
  project_path(
    "data",
    "processed_data",
    "train_data.rds"
  )
)

table_dir <- project_path("output", "tables")

figure_dir <- project_path("output", "figures")

dir.create(
  figure_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  table_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


# ------------------------------------------------------------
# 2.2 Descriptive statistics
# ------------------------------------------------------------

summary_vars <- c(
  "dep_delay",
  "arr_delay",
  "delay_change",
  "distance"
)

descriptive_stats <- bind_rows(
  
  lapply(summary_vars, function(v) {
    
    x <- train_data[[v]]
    
    data.frame(
      variable = v,
      observations = length(x),
      mean = mean(x),
      sd = sd(x),
      minimum = min(x),
      p25 = unname(quantile(x, 0.25)),
      median = median(x),
      p75 = unname(quantile(x, 0.75)),
      p95 = unname(quantile(x, 0.95)),
      maximum = max(x)
    )
    
  })
  
) |>
  mutate(
    across(
      where(is.numeric),
      ~ round(.x, 2)
    )
  )

cat("\nDescriptive statistics:\n")

print(descriptive_stats)

write_csv(
  descriptive_stats,
  file.path(table_dir, "descriptive_statistics.csv")
)


# ------------------------------------------------------------
# 2.3 Relationship between departure and arrival delays
# ------------------------------------------------------------

delay_correlation <- cor(
  train_data$dep_delay,
  train_data$arr_delay
)

delay_summary <- train_data |>
  summarise(
    
    observations = n(),
    
    correlation = cor(
      dep_delay,
      arr_delay
    ),
    
    mean_departure_delay = mean(dep_delay),
    
    mean_arrival_delay = mean(arr_delay),
    
    mean_delay_change = mean(delay_change),
    
    median_delay_change = median(delay_change),
    
    share_time_recovered = mean(
      delay_change < 0
    ),
    
    share_unchanged = mean(
      delay_change == 0
    ),
    
    share_additional_delay = mean(
      delay_change > 0
    ),
    
    share_departed_late = mean(
      dep_delay > 0
    ),
    
    share_arrived_late = mean(
      arr_delay > 0
    )
    
  )

cat("\nDelay relationship summary:\n")

print(as.data.frame(delay_summary))

write_csv(
  delay_summary,
  file.path(table_dir, "delay_relationship_summary.csv")
)


# ------------------------------------------------------------
# 2.4 Flights that departed late
# ------------------------------------------------------------

late_departure_summary <- train_data |>
  filter(dep_delay > 0) |>
  summarise(
    
    observations = n(),
    
    mean_departure_delay = mean(dep_delay),
    
    mean_arrival_delay = mean(arr_delay),
    
    mean_delay_change = mean(delay_change),
    
    share_recovered_time = mean(
      arr_delay < dep_delay
    ),
    
    share_arrived_on_time = mean(
      arr_delay <= 0
    ),
    
    share_further_delayed = mean(
      arr_delay > dep_delay
    )
    
  )

cat("\nFlights departing late:\n")

print(as.data.frame(late_departure_summary))

write_csv(
  late_departure_summary,
  file.path(table_dir, "late_departure_summary.csv")
)


# ------------------------------------------------------------
# 2.5 Delay recovery by departure delay group
# ------------------------------------------------------------

delay_group_summary <- train_data |>
  mutate(
    
    departure_delay_group = case_when(
      
      dep_delay <= 0 ~ "Early or on time",
      
      dep_delay <= 15 ~ "1-15 minutes",
      
      dep_delay <= 30 ~ "16-30 minutes",
      
      dep_delay <= 60 ~ "31-60 minutes",
      
      dep_delay <= 120 ~ "61-120 minutes",
      
      TRUE ~ "More than 120 minutes"
      
    ),
    
    departure_delay_group = factor(
      departure_delay_group,
      levels = c(
        "Early or on time",
        "1-15 minutes",
        "16-30 minutes",
        "31-60 minutes",
        "61-120 minutes",
        "More than 120 minutes"
      )
    )
    
  ) |>
  group_by(departure_delay_group) |>
  summarise(
    
    observations = n(),
    
    mean_departure_delay = mean(dep_delay),
    
    mean_arrival_delay = mean(arr_delay),
    
    mean_delay_change = mean(delay_change),
    
    share_recovered_time = mean(
      delay_change < 0
    ),
    
    .groups = "drop"
    
  )

cat("\nDelay recovery by group:\n")

print(delay_group_summary)

write_csv(
  delay_group_summary,
  file.path(table_dir, "delay_group_summary.csv")
)


# ------------------------------------------------------------
# 2.6 Benchmark performance on training data
# ------------------------------------------------------------

benchmark_train <- train_data |>
  summarise(
    
    MAE = mean(
      abs(arr_delay - dep_delay)
    ),
    
    RMSE = sqrt(
      mean(
        (arr_delay - dep_delay)^2
      )
    ),
    
    Mean_Error = mean(
      arr_delay - dep_delay
    )
    
  )

cat("\nTraining benchmark performance:\n")

print(benchmark_train)

write_csv(
  benchmark_train,
  file.path(table_dir, "benchmark_training.csv")
)


# ------------------------------------------------------------
# 2.7 Prepare Figure 1
# ------------------------------------------------------------

set.seed(6400)

plot_data <- train_data |>
  slice_sample(
    n = min(15000, nrow(train_data))
  )

# Calculate average arrival delay by departure delay

average_delay <- train_data |>
  group_by(dep_delay) |>
  summarise(
    mean_arrival_delay = mean(arr_delay),
    observations = n(),
    .groups = "drop"
  ) |>
  filter(
    observations >= 50,
    dep_delay >= -30,
    dep_delay <= 120
  ) |>
  arrange(dep_delay)


# ------------------------------------------------------------
# 2.8 Figure 1: Departure vs. arrival delay
# ------------------------------------------------------------

figure1 <- ggplot(
  plot_data,
  aes(
    x = dep_delay,
    y = arr_delay
  )
) +
  
  geom_point(
    color = "#376996",
    alpha = 0.12,
    size = 1.1
  ) +
  
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    linewidth = 0.9,
    color = "#333333"
  ) +
  
  geom_line(
    data = average_delay,
    aes(
      x = dep_delay,
      y = mean_arrival_delay
    ),
    inherit.aes = FALSE,
    linewidth = 1.1,
    color = "#D55E00"
  ) +
  
  scale_x_continuous(
    breaks = seq(-30, 120, 30)
  ) +
  
  scale_y_continuous(
    breaks = seq(-60, 150, 30)
  ) +
  
  coord_fixed(
    ratio = 1,
    xlim = c(-30, 120),
    ylim = c(-60, 150)
  ) +
  
  labs(
    
    title = "Can Flights Make Up Lost Time?",
    
    subtitle = paste0(
      "Departure and arrival delays in the training sample",
      "\nCorrelation = ",
      round(delay_correlation, 3)
    ),
    
    x = "Departure delay (minutes)",
    
    y = "Arrival delay (minutes)",
    
    caption = paste0(
      "Dashed line: unchanged delay. ",
      "Orange line: mean arrival delay.\n",
      "Points show a random sample of 15,000 flights. ",
      "Axes are restricted for readability.\n",
      "Source: U.S. BTS via nycflights13, January-August 2013."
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
      margin = margin(b = 12)
    ),
    
    axis.title = element_text(
      face = "bold",
      size = 11
    ),
    
    panel.grid.minor = element_blank(),
    
    panel.grid.major = element_line(
      color = "#E6E6E6",
      linewidth = 0.35
    ),
    
    plot.caption = element_text(
      size = 8.5,
      color = "#666666",
      hjust = 0,
      margin = margin(t = 12)
    ),
    
    plot.title.position = "plot",
    
    plot.caption.position = "plot",
    
    plot.margin = margin(
      15, 20, 15, 15
    )
    
  )

print(figure1)


# ------------------------------------------------------------
# 2.9 Save Figure 1
# ------------------------------------------------------------

ggsave(
  filename = file.path(
    figure_dir,
    "figure1_departure_arrival_delay.png"
  ),
  plot = figure1,
  width = 8,
  height = 8,
  dpi = 320,
  bg = "white"
)


# ------------------------------------------------------------
# 2.10 Final output
# ------------------------------------------------------------

cat(
  "\nDeparture-arrival delay correlation:",
  round(delay_correlation, 4),
  "\n"
)

cat(
  "Share of late departures recovering time:",
  round(
    late_departure_summary$share_recovered_time * 100,
    2
  ),
  "%\n"
)

cat(
  "Benchmark training MAE:",
  round(benchmark_train$MAE, 3),
  "\n"
)

cat("\nPhase 2 completed successfully.\n")