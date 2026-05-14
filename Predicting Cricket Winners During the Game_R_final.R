# =========================================================
# Cricket Project: Baseline + Partial-State Models
# =========================================================

# 1. Packages ---------------------------------------------------------------

req <- c(
  "tidyverse", "janitor", "lubridate", "zoo",
  "pROC", "scales", "stringr",
  "glmnet", "randomForest", "xgboost", "lmtest"
)

to_install <- setdiff(req, rownames(installed.packages()))
if (length(to_install)) install.packages(to_install, Ncpus = 2)
invisible(lapply(req, library, character.only = TRUE))

set.seed(42)

# 2. Load data ---------------------------------------------------------------

match_path <- "./data/cleaned_match_data.csv"
balls_path <- "./data/cleaned_ball_by_ball_data.csv"

match <- readr::read_csv(match_path, guess_max = 1e6) %>% janitor::clean_names()
balls <- readr::read_csv(balls_path, guess_max = 1e6) %>% janitor::clean_names()

# 3. Helper functions --------------------------------------------------------

has_col <- function(df, nm) nm %in% names(df)

as01 <- function(x) as.integer(x %in% c(1, "1", TRUE))

log_loss <- function(p, y01) {
  p <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  -mean(y01 * log(p) + (1 - y01) * log(1 - p))
}

eval_bin <- function(p, y) {
  y01 <- as01(y)
  tibble(
    AUC = if (length(unique(y01)) == 2) {
      suppressMessages(as.numeric(pROC::auc(y01, p)))
    } else {
      NA_real_
    },
    LogLoss = log_loss(p, y01),
    Brier = mean((p - y01)^2)
  )
}

calib_plot <- function(p, y, bins = 10, title = "Calibration") {
  tibble(p = p, y = as01(y)) %>%
    mutate(bin = ntile(p, bins)) %>%
    group_by(bin) %>%
    summarise(pred = mean(p), obs = mean(y), n = n(), .groups = "drop") %>%
    ggplot(aes(pred, obs, size = n)) +
    geom_point(alpha = 0.85) +
    geom_abline(slope = 1, intercept = 0, linetype = 2) +
    scale_x_continuous(labels = scales::percent) +
    scale_y_continuous(labels = scales::percent) +
    labs(x = "Predicted", y = "Observed", title = title) +
    theme_minimal()
}

make_folds <- function(y, k = 5, seed = 42) {
  set.seed(seed)
  y <- as.integer(y)
  idx1 <- which(y == 1)
  idx0 <- which(y == 0)
  
  fold_id <- integer(length(y))
  fold_id[idx1] <- sample(rep(1:k, length.out = length(idx1)))
  fold_id[idx0] <- sample(rep(1:k, length.out = length(idx0)))
  
  fold_id
}

fix_bad <- function(df) {
  df[] <- lapply(df, function(x) {
    x <- as.numeric(x)
    x[is.infinite(x)] <- NA_real_
    x[is.nan(x)] <- NA_real_
    x
  })
  as.data.frame(df)
}

# 4. Data cleaning -----------------------------------------------------------

if (!has_col(match, "date")) {
  match$date <- as.Date("2000-01-01") + dplyr::row_number()
}

if (!has_col(match, "format")) {
  match$format <- "T20"
}

stopifnot(has_col(match, "match_id"), has_col(balls, "match_id"))

# Total runs
rename_candidates <- c(
  "total_runs", "runs_total", "total", "runs",
  "score", "runs_this_ball", "all_runs"
)

hit <- intersect(rename_candidates, names(balls))

if (length(hit) >= 1 && hit[1] != "total_runs") {
  balls <- balls %>% rename(total_runs = !!rlang::sym(hit[1]))
}

if (!has_col(balls, "total_runs")) {
  if (!has_col(balls, "batsman_runs")) {
    alt_bat <- intersect(
      names(balls),
      c("runs_off_bat", "bat_runs", "batter_runs", "striker_runs")
    )
    
    if (length(alt_bat)) {
      balls <- balls %>% rename(batsman_runs = !!rlang::sym(alt_bat[1]))
    }
  }
  
  extras_cols <- intersect(
    names(balls),
    c("extras", "wides", "wide", "w", "noballs", "no_balls",
      "nb", "byes", "b", "legbyes", "leg_byes", "lb", "penalty")
  )
  
  if (!has_col(balls, "extras") && length(extras_cols) > 0) {
    balls <- balls %>%
      mutate(extras = rowSums(across(all_of(extras_cols)), na.rm = TRUE))
  }
  
  if (all(c("batsman_runs", "extras") %in% names(balls))) {
    balls <- balls %>% mutate(total_runs = batsman_runs + extras)
  } else if (has_col(balls, "batsman_runs")) {
    balls <- balls %>% mutate(total_runs = batsman_runs)
  } else {
    stop("Could not create total_runs.")
  }
}

# Wicket indicator
if (!has_col(balls, "is_wicket")) {
  if (has_col(balls, "player_dismissed")) {
    balls <- balls %>% mutate(is_wicket = as.integer(!is.na(player_dismissed)))
  } else if (has_col(balls, "dismissal_kind")) {
    balls <- balls %>%
      mutate(
        is_wicket = as.integer(
          !is.na(dismissal_kind) &
            !str_detect(tolower(as.character(dismissal_kind)), "retired")
        )
      )
  } else if (has_col(balls, "wicket_kind")) {
    balls <- balls %>%
      mutate(
        is_wicket = as.integer(
          !is.na(wicket_kind) &
            !str_detect(tolower(as.character(wicket_kind)), "retired")
        )
      )
  } else {
    flag_candidates <- intersect(names(balls), c("is_out", "out", "wicket", "was_wicket"))
    
    if (length(flag_candidates)) {
      balls <- balls %>%
        rename(is_wicket = !!rlang::sym(flag_candidates[1])) %>%
        mutate(is_wicket = as.integer(is_wicket))
    } else {
      stop("Could not create is_wicket.")
    }
  }
}

balls <- balls %>%
  mutate(
    is_dot = ifelse(has_col(., "is_dot"), is_dot, as.integer(total_runs == 0)),
    is_boundary = ifelse(has_col(., "is_boundary"), is_boundary, as.integer(total_runs %in% c(4, 6)))
  )

# Remove no-result matches if available
if (has_col(match, "outcome_type")) {
  match <- match %>%
    filter(
      !str_detect(tolower(outcome_type), "draw"),
      !str_detect(tolower(outcome_type), "rain|abandon|no.?result"),
      !str_detect(tolower(outcome_type), "bowl")
    )
}

# First innings totals
if (!all(c("first_innings_runs", "first_innings_wkts") %in% names(match))) {
  first_innings <- balls %>%
    filter(innings == 1) %>%
    group_by(match_id) %>%
    summarise(
      first_innings_runs = sum(total_runs, na.rm = TRUE),
      first_innings_wkts = sum(is_wicket, na.rm = TRUE),
      .groups = "drop"
    )
  
  match <- match %>% left_join(first_innings, by = "match_id")
}

# Home win outcome
match <- match %>%
  mutate(home_win = as.integer(winner == home_team))

# 5. Time-aware split --------------------------------------------------------

match$date <- as.Date(match$date)

split_num <- quantile(as.numeric(match$date), probs = 0.80, na.rm = TRUE)
split_date <- as.Date(split_num, origin = "1970-01-01")

train_df <- match %>%
  filter(date <= split_date) %>%
  drop_na(home_win, first_innings_runs, first_innings_wkts)

test_df <- match %>%
  filter(date > split_date) %>%
  drop_na(home_win, first_innings_runs, first_innings_wkts)

wk_breaks <- c(-1, 2, 5, 7, 10)
wk_labels <- c("0-2", "3-5", "6-7", "8-10")

train_df <- train_df %>%
  mutate(wickets_cat = cut(first_innings_wkts, breaks = wk_breaks, labels = wk_labels))

test_df <- test_df %>%
  mutate(wickets_cat = cut(first_innings_wkts, breaks = wk_breaks, labels = wk_labels))

# 6. EDA --------------------------------------------------------------------

print(
  match %>%
    summarise(
      n = n(),
      runs_mean = mean(first_innings_runs, na.rm = TRUE),
      runs_sd = sd(first_innings_runs, na.rm = TRUE),
      wkts_mean = mean(first_innings_wkts, na.rm = TRUE),
      wkts_sd = sd(first_innings_wkts, na.rm = TRUE)
    )
)

ggplot(match, aes(first_innings_runs)) +
  geom_histogram(bins = 60, fill = "steelblue", color = "white") +
  theme_minimal() +
  labs(
    title = "Distribution of First Innings Runs",
    x = "First Innings Runs",
    y = "Count"
  )

# 7. Build over-level features ----------------------------------------------

balls <- balls %>% mutate(over = as.integer(floor(as.numeric(over))))

over_summ <- balls %>%
  group_by(match_id, innings, over) %>%
  summarise(
    runs_over = sum(total_runs, na.rm = TRUE),
    wkts_over = sum(is_wicket, na.rm = TRUE),
    boundaries_over = sum(is_boundary, na.rm = TRUE),
    dots_over = sum(is_dot, na.rm = TRUE),
    balls_over = n(),
    .groups = "drop"
  ) %>%
  arrange(match_id, innings, over) %>%
  group_by(match_id, innings) %>%
  mutate(
    runs_cum = cumsum(runs_over),
    wkts_cum = cumsum(wkts_over),
    overs_faced = row_number(),
    crr = runs_cum / overs_faced,
    momentum3 = zoo::rollapply(runs_over, 3, mean, align = "right", fill = NA),
    boundary_rate = cumsum(boundaries_over) / cumsum(balls_over),
    dot_rate = cumsum(dots_over) / cumsum(balls_over)
  ) %>%
  ungroup()

# 8. Baseline models ---------------------------------------------------------

m_a <- glm(home_win ~ first_innings_runs, data = train_df, family = binomial())
pa <- predict(m_a, test_df, type = "response")
ra <- eval_bin(pa, test_df$home_win) %>% mutate(Model = "(a) Runs")

m_b <- glm(home_win ~ first_innings_runs + first_innings_wkts, data = train_df, family = binomial())
pb <- predict(m_b, test_df, type = "response")
rb <- eval_bin(pb, test_df$home_win) %>% mutate(Model = "(b) Runs + Wickets")

m_c <- glm(home_win ~ first_innings_runs + wickets_cat, data = train_df, family = binomial())
pc <- predict(m_c, test_df, type = "response")
rc <- eval_bin(pc, test_df$home_win) %>% mutate(Model = "(c) Runs + Wicket Bands")

m_d <- glm(home_win ~ log1p(first_innings_runs) + first_innings_wkts, data = train_df, family = binomial())
pd <- predict(m_d, test_df, type = "response")
rd <- eval_bin(pd, test_df$home_win) %>% mutate(Model = "(d) log(Runs) + Wickets")

# Baseline model (e): match-state variables at over 20
baseline_e_df <- over_summ %>%
  filter(innings == 1, overs_faced == 20) %>%
  left_join(
    match %>%
      filter(format == "T20") %>%
      select(match_id, date, home_win),
    by = "match_id"
  ) %>%
  mutate(momentum3 = ifelse(is.na(momentum3), runs_over, momentum3)) %>%
  select(
    match_id, date, home_win,
    runs_cum, wkts_cum, crr,
    boundary_rate, dot_rate, momentum3
  ) %>%
  drop_na()

train_e <- baseline_e_df %>% filter(date <= split_date)
test_e <- baseline_e_df %>% filter(date > split_date)

m_e <- glm(
  home_win ~ log1p(runs_cum) + wkts_cum + crr +
    boundary_rate + dot_rate + momentum3,
  data = train_e,
  family = binomial()
)

pe <- predict(m_e, test_e, type = "response")
re <- eval_bin(pe, test_e$home_win) %>% mutate(Model = "(e) Match-state variables")

baseline_tbl <- bind_rows(ra, rb, rc, rd, re) %>%
  arrange(desc(AUC))

print(baseline_tbl)

# Safe calibration plot for best baseline
best_base <- baseline_tbl$Model[which.max(baseline_tbl$AUC)]

if (best_base == "(e) Match-state variables") {
  print(calib_plot(pe, test_e$home_win, title = paste("Calibration —", best_base)))
} else {
  best_p_b <- list(
    "(a) Runs" = pa,
    "(b) Runs + Wickets" = pb,
    "(c) Runs + Wicket Bands" = pc,
    "(d) log(Runs) + Wickets" = pd
  )[[best_base]]
  
  print(calib_plot(best_p_b, test_df$home_win, title = paste("Calibration —", best_base)))
}

# 9. T20 checkpoint dataset --------------------------------------------------

ctx_t20 <- match %>%
  filter(format == "T20") %>%
  transmute(match_id, date, format, home_win)

snap_t20 <- over_summ %>%
  filter(innings == 1) %>%
  left_join(ctx_t20, by = "match_id") %>%
  mutate(momentum3 = ifelse(is.na(momentum3), runs_over, momentum3)) %>%
  filter(overs_faced %in% c(6, 10, 15, 20)) %>%
  select(
    match_id, date, overs_faced, home_win,
    runs_cum, wkts_cum, crr,
    boundary_rate, dot_rate, momentum3
  ) %>%
  drop_na()

print(snap_t20 %>% count(overs_faced))

feat_cols <- c(
  "runs_cum", "wkts_cum", "crr",
  "boundary_rate", "dot_rate", "momentum3"
)

checkpoints <- c(6, 10, 15, 20)

# 10. Logistic CV models -----------------------------------------------------

cv_glm_binomial <- function(data, formula, k = 5, seed = 42) {
  data <- data %>% drop_na()
  y <- data$home_win
  fold_id <- make_folds(y, k, seed)
  pred <- rep(NA_real_, nrow(data))
  
  for (fold in 1:k) {
    train_idx <- which(fold_id != fold)
    test_idx <- which(fold_id == fold)
    
    fit <- glm(formula, data = data[train_idx, ], family = binomial())
    pred[test_idx] <- predict(fit, newdata = data[test_idx, ], type = "response")
  }
  
  tibble(
    AUC = suppressMessages(as.numeric(pROC::auc(y, pred))),
    LogLoss = log_loss(pred, y),
    Brier = mean((pred - y)^2)
  )
}

model_list <- list(
  M1 = home_win ~ runs_cum,
  M2 = home_win ~ runs_cum + wkts_cum,
  M3 = home_win ~ log1p(runs_cum) + wkts_cum,
  M4 = home_win ~ log1p(runs_cum) + wkts_cum +
    crr + boundary_rate + dot_rate + momentum3
)

results_16 <- map_dfr(checkpoints, function(cp) {
  data_cp <- snap_t20 %>% filter(overs_faced == cp)
  
  imap_dfr(model_list, function(fml, model_name) {
    cv_glm_binomial(data_cp, fml) %>%
      mutate(
        Checkpoint = cp,
        Model = model_name,
        Formula = paste(deparse(fml), collapse = " ")
      ) %>%
      select(Checkpoint, Model, Formula, AUC, LogLoss, Brier)
  })
})

results_logit_all <- results_16 %>%
  mutate(
    Model = case_when(
      Model == "M1" ~ "Logistic M1: runs",
      Model == "M2" ~ "Logistic M2: runs + wickets",
      Model == "M3" ~ "Logistic M3: log(runs) + wickets",
      Model == "M4" ~ "Logistic M4: extended",
      TRUE ~ Model
    )
  ) %>%
  select(Checkpoint, Model, AUC, LogLoss, Brier)

results_logit_best <- results_logit_all %>%
  group_by(Checkpoint) %>%
  slice_max(AUC, n = 1, with_ties = FALSE) %>%
  ungroup()

# 11. Elastic Net ------------------------------------------------------------

cv_elastic_net <- function(data, feat_cols, k = 5, seed = 42, alpha = 0.5) {
  data <- data %>% select(home_win, all_of(feat_cols)) %>% drop_na()
  
  y <- as.integer(data$home_win)
  X <- fix_bad(data %>% select(all_of(feat_cols)))
  
  fold_id <- make_folds(y, k, seed)
  pred <- rep(NA_real_, nrow(X))
  
  for (fold in 1:k) {
    train_idx <- which(fold_id != fold)
    test_idx <- which(fold_id == fold)
    
    Xtr <- X[train_idx, , drop = FALSE]
    Xte <- X[test_idx, , drop = FALSE]
    ytr <- y[train_idx]
    
    meds <- sapply(Xtr, median, na.rm = TRUE)
    
    for (nm in names(meds)) {
      Xtr[[nm]][is.na(Xtr[[nm]])] <- meds[[nm]]
      Xte[[nm]][is.na(Xte[[nm]])] <- meds[[nm]]
    }
    
    means <- sapply(Xtr, mean)
    sds <- sapply(Xtr, sd)
    sds[sds == 0 | is.na(sds)] <- 1
    
    Xtr_s <- as.data.frame(scale(Xtr, center = means, scale = sds))
    Xte_s <- as.data.frame(scale(Xte, center = means, scale = sds))
    
    fit <- glmnet::cv.glmnet(
      x = as.matrix(Xtr_s),
      y = ytr,
      family = "binomial",
      alpha = alpha,
      nfolds = 5,
      type.measure = "deviance"
    )
    
    pred[test_idx] <- as.numeric(
      predict(fit, newx = as.matrix(Xte_s), s = "lambda.min", type = "response")
    )
  }
  
  tibble(
    AUC = suppressMessages(as.numeric(pROC::auc(y, pred))),
    LogLoss = log_loss(pred, y),
    Brier = mean((pred - y)^2)
  )
}

tune_elastic_net <- function(data, feat_cols, alpha_grid = c(0, 0.25, 0.5, 0.75, 1)) {
  map_dfr(alpha_grid, function(a) {
    cv_elastic_net(data, feat_cols, alpha = a) %>%
      mutate(alpha = a) %>%
      select(alpha, AUC, LogLoss, Brier)
  })
}

results_en <- map_dfr(checkpoints, function(cp) {
  data_cp <- snap_t20 %>% filter(overs_faced == cp)
  
  tuning <- tune_elastic_net(data_cp, feat_cols)
  
  best_alpha <- tuning %>%
    slice_max(AUC, n = 1, with_ties = FALSE) %>%
    pull(alpha)
  
  cv_elastic_net(data_cp, feat_cols, alpha = best_alpha) %>%
    mutate(
      Checkpoint = cp,
      Model = paste0("Elastic Net (alpha=", best_alpha, ")")
    ) %>%
    select(Checkpoint, Model, AUC, LogLoss, Brier)
})

# 12. Random Forest ----------------------------------------------------------

cv_random_forest <- function(data, feat_cols, k = 5, seed = 42, ntree = 500) {
  data <- data %>% select(home_win, all_of(feat_cols)) %>% drop_na()
  
  y <- as.integer(data$home_win)
  X <- fix_bad(data %>% select(all_of(feat_cols)))
  
  fold_id <- make_folds(y, k, seed)
  pred <- rep(NA_real_, nrow(X))
  
  for (fold in 1:k) {
    train_idx <- which(fold_id != fold)
    test_idx <- which(fold_id == fold)
    
    Xtr <- X[train_idx, , drop = FALSE]
    Xte <- X[test_idx, , drop = FALSE]
    ytr <- factor(y[train_idx], levels = c(0, 1))
    
    meds <- sapply(Xtr, median, na.rm = TRUE)
    
    for (nm in names(meds)) {
      Xtr[[nm]][is.na(Xtr[[nm]])] <- meds[[nm]]
      Xte[[nm]][is.na(Xte[[nm]])] <- meds[[nm]]
    }
    
    fit <- randomForest::randomForest(
      x = Xtr,
      y = ytr,
      ntree = ntree,
      mtry = floor(sqrt(ncol(Xtr))),
      nodesize = 10
    )
    
    pred[test_idx] <- predict(fit, newdata = Xte, type = "prob")[, 2]
  }
  
  tibble(
    AUC = suppressMessages(as.numeric(pROC::auc(y, pred))),
    LogLoss = log_loss(pred, y),
    Brier = mean((pred - y)^2)
  )
}

tune_ntree_rf <- function(data, feat_cols, ntree_grid = c(100, 200, 300, 500, 700, 1000)) {
  map_dfr(ntree_grid, function(nt) {
    cv_random_forest(data, feat_cols, ntree = nt) %>%
      mutate(ntree = nt)
  })
}

results_rf <- map_dfr(checkpoints, function(cp) {
  data_cp <- snap_t20 %>% filter(overs_faced == cp)
  
  tuning <- tune_ntree_rf(data_cp, feat_cols)
  
  best_ntree <- tuning %>%
    slice_max(AUC, n = 1, with_ties = FALSE) %>%
    pull(ntree)
  
  cv_random_forest(data_cp, feat_cols, ntree = best_ntree) %>%
    mutate(
      Checkpoint = cp,
      Model = paste0("Random Forest (ntree=", best_ntree, ")")
    ) %>%
    select(Checkpoint, Model, AUC, LogLoss, Brier)
})

# 13. XGBoost ----------------------------------------------------------------

cv_xgboost <- function(data, feat_cols, k = 5, seed = 42, nrounds = 300) {
  data <- data %>% select(home_win, all_of(feat_cols)) %>% drop_na()
  
  y <- as.integer(data$home_win)
  X <- fix_bad(data %>% select(all_of(feat_cols)))
  
  fold_id <- make_folds(y, k, seed)
  pred <- rep(NA_real_, nrow(X))
  
  for (fold in 1:k) {
    train_idx <- which(fold_id != fold)
    test_idx <- which(fold_id == fold)
    
    Xtr <- X[train_idx, , drop = FALSE]
    Xte <- X[test_idx, , drop = FALSE]
    ytr <- y[train_idx]
    
    meds <- sapply(Xtr, median, na.rm = TRUE)
    
    for (nm in names(meds)) {
      Xtr[[nm]][is.na(Xtr[[nm]])] <- meds[[nm]]
      Xte[[nm]][is.na(Xte[[nm]])] <- meds[[nm]]
    }
    
    dtr <- xgboost::xgb.DMatrix(data = as.matrix(Xtr), label = ytr)
    dte <- xgboost::xgb.DMatrix(data = as.matrix(Xte))
    
    params <- list(
      objective = "binary:logistic",
      eval_metric = "logloss",
      max_depth = 3,
      eta = 0.08,
      subsample = 0.8,
      colsample_bytree = 0.8,
      min_child_weight = 5
    )
    
    fit <- xgboost::xgb.train(
      params = params,
      data = dtr,
      nrounds = nrounds,
      verbose = 0
    )
    
    pred[test_idx] <- predict(fit, newdata = dte)
  }
  
  tibble(
    AUC = suppressMessages(as.numeric(pROC::auc(y, pred))),
    LogLoss = log_loss(pred, y),
    Brier = mean((pred - y)^2)
  )
}

tune_nrounds_xgb <- function(data, feat_cols, nrounds_grid = c(50, 100, 200, 300, 500, 700)) {
  map_dfr(nrounds_grid, function(nr) {
    cv_xgboost(data, feat_cols, nrounds = nr) %>%
      mutate(nrounds = nr) %>%
      select(nrounds, AUC, LogLoss, Brier)
  })
}

results_xgb <- map_dfr(checkpoints, function(cp) {
  data_cp <- snap_t20 %>% filter(overs_faced == cp)
  
  tuning <- tune_nrounds_xgb(data_cp, feat_cols)
  
  best_nrounds <- tuning %>%
    slice_max(AUC, n = 1, with_ties = FALSE) %>%
    pull(nrounds)
  
  cv_xgboost(data_cp, feat_cols, nrounds = best_nrounds) %>%
    mutate(
      Checkpoint = cp,
      Model = paste0("XGBoost (nrounds=", best_nrounds, ")")
    ) %>%
    select(Checkpoint, Model, AUC, LogLoss, Brier)
})

# 14. Combine results --------------------------------------------------------

all_partial_results <- bind_rows(
  results_logit_best,
  results_en,
  results_rf,
  results_xgb
) %>%
  arrange(Checkpoint, Model)

all_models_full <- bind_rows(
  results_logit_all,
  results_en,
  results_rf,
  results_xgb
) %>%
  arrange(Checkpoint, Model) %>%
  mutate(
    Model_Group = case_when(
      grepl("^Logistic", Model) ~ "Logistic Regression",
      grepl("Elastic Net", Model) ~ "Elastic Net",
      grepl("Random Forest", Model) ~ "Random Forest",
      grepl("XGBoost", Model) ~ "XGBoost",
      TRUE ~ "Other"
    )
  )

print(all_partial_results)
print(all_models_full)

# =========================================================
# Best model at each checkpoint
# =========================================================

best_model_each_cp <- all_models_full %>%
  dplyr::group_by(Checkpoint) %>%
  dplyr::slice_max(AUC, n = 1, with_ties = FALSE) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(Checkpoint)

print(best_model_each_cp)

readr::write_csv(baseline_tbl, "baseline_results.csv")
readr::write_csv(all_partial_results, "all_partial_model_results.csv")
readr::write_csv(all_models_full, "all_models_full_results.csv")

# 15. Visualisations ---------------------------------------------------------

ggplot(all_models_full, aes(x = Checkpoint, y = AUC, color = Model)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 3) +
  theme_minimal() +
  labs(
    title = "Comparison of All Partial-State Models Across T20 Checkpoints",
    x = "Over Checkpoint",
    y = "AUC",
    color = "Model"
  )

ggplot(all_models_full, aes(x = factor(Checkpoint), y = Model, fill = AUC)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "lightblue", high = "darkblue") +
  theme_minimal() +
  labs(
    title = "Heatmap of All Partial-State Model Performance",
    x = "Over Checkpoint",
    y = "Model"
  )

best_model_each_cp <- all_models_full %>%
  group_by(Checkpoint) %>%
  slice_max(AUC, n = 1, with_ties = FALSE) %>%
  ungroup()

ggplot(best_model_each_cp, aes(x = Checkpoint, y = AUC)) +
  geom_line(linewidth = 1.2, color = "black") +
  geom_point(size = 4, aes(color = Model)) +
  geom_text(aes(label = Model), vjust = -0.8, size = 3.5) +
  theme_minimal() +
  labs(
    title = "Best Predictive Model at Each Match Checkpoint",
    x = "Over Checkpoint",
    y = "AUC"
  )

ggplot(all_models_full,
       aes(x = Model, y = AUC, fill = Model_Group)) +
  geom_col(width = 0.7) +
  facet_wrap(~ Checkpoint, ncol = 2) +
  coord_flip() +
  theme_minimal() +
  labs(
    title = "AUC of Each Model Within Each T20 Checkpoint",
    x = "Model",
    y = "AUC",
    fill = "Model Group"
  )
