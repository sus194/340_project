suppressPackageStartupMessages({
  library(spatstat.geom)
})

# ============================================================
# Config
# ============================================================
input_csv  <- "data/synthetic/protein_point_cloud_3d.csv"
out_dir    <- "results/ripley_3d"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

curves_csv <- file.path(out_dir, "ripley_curves_3d.csv")
matrix_long_csv <- file.path(out_dir, "ripley_matrix_long_3d.csv")
matrix_csv <- file.path(out_dir, "ripley_matrix_3d.csv")

n_r <- 80
r_frac_max <- 0.25

# Summary radius window
summary_r_min <- 2.0
summary_r_max <- 20.0

# ============================================================
# Helpers
# ============================================================
validate_input <- function(df) {
  required <- c("x", "y", "z", "protein")
  missing <- setdiff(required, names(df))
  if (length(missing) > 0) {
    stop(sprintf("Missing required columns: %s", paste(missing, collapse = ", ")))
  }
  if (nrow(df) == 0) stop("Input CSV is empty.")

  if (any(is.na(df$x)) || any(is.na(df$y)) || any(is.na(df$z))) {
    stop("Columns x, y, z must not contain NA.")
  }
  if (any(is.na(df$protein))) {
    stop("Column protein must not contain NA.")
  }
}

sphere_volume <- function(r) {
  (4 / 3) * pi * r^3
}

# 3D cross-K:
# K_ij(r) = volume / (n_i * n_j) * number of ordered cross-pairs within r
#
# same-type version:
# K_ii(r) = volume / (n_i * (n_i - 1)) * number of ordered same-type pairs
# excluding self-pairs, within r
compute_k3_cross <- function(points_i, points_j, radii, volume, same_type = FALSE) {
  n_i <- nrow(points_i)
  n_j <- nrow(points_j)

  if (n_i == 0 || n_j == 0) {
    return(rep(NA_real_, length(radii)))
  }

  dmat <- as.matrix(dist(rbind(points_i, points_j)))
  d_ij <- dmat[seq_len(n_i), n_i + seq_len(n_j), drop = FALSE]

  if (same_type) {
    if (n_i < 2) {
      return(rep(NA_real_, length(radii)))
    }
    # same-type distance matrix
    d_same <- as.matrix(dist(points_i))
    out <- numeric(length(radii))
    for (k in seq_along(radii)) {
      r <- radii[k]
      # ordered pairs excluding self
      total <- sum(d_same <= r) - n_i
      out[k] <- volume * total / (n_i * (n_i - 1))
    }
    return(out)
  } else {
    out <- numeric(length(radii))
    for (k in seq_along(radii)) {
      r <- radii[k]
      total <- sum(d_ij <= r)
      out[k] <- volume * total / (n_i * n_j)
    }
    return(out)
  }
}

# 3D L-transform:
# L3(r) = (3 K(r) / (4 pi))^(1/3)
compute_l3_from_k3 <- function(k_vals) {
  ((3 * pmax(k_vals, 0)) / (4 * pi))^(1 / 3)
}

summarise_curve <- function(curve_df, r_min = NULL, r_max = NULL) {
  sub <- curve_df
  if (!is.null(r_min)) sub <- sub[sub$r >= r_min, , drop = FALSE]
  if (!is.null(r_max)) sub <- sub[sub$r <= r_max, , drop = FALSE]

  if (nrow(sub) == 0) {
    return(data.frame(
      mean_centered = NA_real_,
      max_abs_centered = NA_real_,
      min_centered = NA_real_,
      max_centered = NA_real_
    ))
  }

  vals <- sub$L_minus_r
  data.frame(
    mean_centered = mean(vals, na.rm = TRUE),
    max_abs_centered = vals[which.max(abs(vals))],
    min_centered = min(vals, na.rm = TRUE),
    max_centered = max(vals, na.rm = TRUE)
  )
}

# ============================================================
# Load data
# ============================================================
df <- read.csv(input_csv, stringsAsFactors = FALSE)
validate_input(df)
df$protein <- as.factor(df$protein)

# Observation box from data range
xrange <- range(df$x)
yrange <- range(df$y)
zrange <- range(df$z)

box <- box3(xrange, yrange, zrange)
X <- pp3(x = df$x, y = df$y, z = df$z, box = box, marks = df$protein)

# Use the box volume
vol <- diff(xrange) * diff(yrange) * diff(zrange)

# Radius grid
r_max <- r_frac_max * min(diff(xrange), diff(yrange), diff(zrange))
rvals <- seq(1e-6, r_max, length.out = n_r)

types <- levels(df$protein)

curve_rows <- list()
matrix_rows <- list()

# ============================================================
# Pairwise 3D Ripley computation
# ============================================================
for (i in types) {
  for (j in types) {
    pts_i <- as.matrix(df[df$protein == i, c("x", "y", "z")])
    pts_j <- as.matrix(df[df$protein == j, c("x", "y", "z")])
    same_type <- (i == j)

    k_vals <- compute_k3_cross(
      points_i = pts_i,
      points_j = pts_j,
      radii = rvals,
      volume = vol,
      same_type = same_type
    )

    l_vals <- compute_l3_from_k3(k_vals)
    theo_k <- sphere_volume(rvals)
    theo_l <- rvals
    centered <- l_vals - rvals

    curve_df <- data.frame(
      protein_i = i,
      protein_j = j,
      r = rvals,
      K = k_vals,
      L = l_vals,
      theoretical_K = theo_k,
      theoretical_L = theo_l,
      L_minus_r = centered
    )
    curve_rows[[length(curve_rows) + 1]] <- curve_df

    summary_df <- summarise_curve(
      curve_df,
      r_min = summary_r_min,
      r_max = summary_r_max
    )
    summary_df$protein_i <- i
    summary_df$protein_j <- j

    matrix_rows[[length(matrix_rows) + 1]] <- summary_df
  }
}

curves_df <- do.call(rbind, curve_rows)
matrix_long_df <- do.call(rbind, matrix_rows)

# Reorder columns
matrix_long_df <- matrix_long_df[, c(
  "protein_i", "protein_j",
  "mean_centered", "max_abs_centered",
  "min_centered", "max_centered"
)]

# Square matrix using mean_centered
proteins <- sort(unique(as.character(df$protein)))
matrix_df <- matrix(NA_real_, nrow = length(proteins), ncol = length(proteins),
                    dimnames = list(proteins, proteins))

for (row_idx in seq_len(nrow(matrix_long_df))) {
  pi <- as.character(matrix_long_df$protein_i[row_idx])
  pj <- as.character(matrix_long_df$protein_j[row_idx])
  matrix_df[pi, pj] <- matrix_long_df$mean_centered[row_idx]
}

matrix_df <- as.data.frame(matrix_df)
matrix_df <- cbind(protein_i = rownames(matrix_df), matrix_df)
rownames(matrix_df) <- NULL

# ============================================================
# Save outputs
# ============================================================
write.csv(curves_df, curves_csv, row.names = FALSE)
write.csv(matrix_long_df, matrix_long_csv, row.names = FALSE)
write.csv(matrix_df, matrix_csv, row.names = FALSE)

cat("\nSaved 3D Ripley outputs to:\n")
cat("  ", curves_csv, "\n", sep = "")
cat("  ", matrix_long_csv, "\n", sep = "")
cat("  ", matrix_csv, "\n", sep = "")

cat("\nInteraction matrix (mean L(r)-r):\n")
print(matrix_df)
cat("\nInterpretation:\n")
cat("  positive  -> clustering / attraction\n")
cat("  near zero -> random / weak interaction\n")
cat("  negative  -> repulsion\n")