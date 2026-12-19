# LC-MS raw data augmentation script for MassLinker.
#
# This script generates augmented LC-MS raw files by applying small stochastic
# perturbations to m/z values, peak intensities, and retention times. The goal
# is to expand the training set while preserving the overall metabolomic signal
# structure for downstream MassLinker tokenization and supervised modeling.
#
# Command-line arguments:
#   args[1] : work_dir
#       Directory containing raw LC-MS files.
#   args[2] : output
#       Directory used to save augmented raw files.
#   args[3] : enhance_num
#       Number of augmented files generated for each input file.
#   args[4] : profile_align
#       Optional. Peak-shape based retention-time alignment, "true" or "false".
#       Default is "true". When "true", the retention-time perturbation is not
#       written into the raw scans, because the alignment would remove it; it is
#       stored in a <file>.rt.json sidecar and applied to the fitted RBF centres
#       after alignment. When "false", the perturbation is applied to the raw
#       retention times.

library(mzR)

args <- commandArgs(trailingOnly = TRUE)
work_dir <- args[1]
output <- args[2]
enhance_num <- as.integer(args[3])

# Optional parameter. Calls that pass only the three positional arguments keep
# the default, so the parameter stays optional.
profile_align <- if (length(args) >= 4) tolower(args[4]) == "true" else TRUE

# Create the output directory if it does not already exist.
dir.create(output, showWarnings = FALSE, recursive = TRUE)

# Set a fixed seed for reproducible augmentation.
set.seed(42)

# Select supported LC-MS raw data formats.
files <- list.files(
  work_dir,
  pattern = "\\.(mzXML|mzML|cdf|CDF)$",
  full.names = TRUE
)

# Process each raw LC-MS file.
for (file_name in files) {
  message("Processing: ", file_name)

  # Open the raw MS file and extract scan headers, peak lists, and retention time.
  file1 <- mzR::openMSfile(file_name)
  header <- mzR::header(file1)
  peaks <- ProtGenerics::peaks(object = file1)
  rt <- header$retentionTime

  # Generate sample-level retention-time shifts.
  rt_diff <- rnorm(enhance_num, mean = 0, sd = 10)

  # With the profile-based alignment the raw retention times stay untouched, so
  # the drawn shift is limited to the range the run can absorb without negative
  # retention times.
  if (profile_align) {
    rt_diff <- pmax(rt_diff, -min(rt))
  }

  for (i in seq_len(enhance_num)) {
    # Apply scan-level m/z and intensity perturbations.
    augmented_peaks <- lapply(peaks, function(x) {
      x <- data.frame(x)

      if (nrow(x) == 0) {
        return(as.matrix(x))
      }

      # Add a small m/z shift scaled by peak m/z.
      mz_shift <- rnorm(
        nrow(x),
        mean = 0,
        sd = 5
      ) * ifelse(x$mz < 400, 400, x$mz) / 1000000

      x$mz <- x$mz + mz_shift

      # Apply bounded multiplicative intensity perturbation.
      int_shift <- rnorm(nrow(x), mean = 0, sd = 0.06)
      int_shift <- pmax(pmin(int_shift, 0.3), -0.3)
      x$intensity <- x$intensity * (1 - int_shift)

      # Keep intensities non-negative.
      x$intensity[x$intensity < 0] <- 0

      return(as.matrix(x))
    })

    # Apply sample-level retention-time perturbation. With the profile-based
    # alignment the raw retention times are left untouched, because the
    # alignment would remove a shift written into the scans; the shift is
    # stored in a sidecar and applied to the fitted centres after alignment.
    header_i <- header
    if (!profile_align) {
      header_i$retentionTime <- rt + rt_diff[i]
      header_i$retentionTime[header_i$retentionTime < 0] <- 0
    }

    # Prefix the original filename with the augmentation index.
    sample_name <- basename(file_name)
    output_file <- file.path(output, paste0(i, "-", sample_name))

    # Store the retention-time shift for the profile-based alignment.
    if (profile_align) {
      writeLines(
        sprintf('{"shift_seconds": %.9f, "rt_last_seconds": %.9f, "profile_align": true}',
                rt_diff[i], rt[length(rt)]),
        con = paste0(output_file, ".rt.json")
      )
    }

    message("Writing: ", output_file)

    # Write the augmented MS data to disk.
    mzR::writeMSData(
      object = augmented_peaks,
      file = output_file,
      header = header_i
    )
  }

  # Close the input MS file handle.
  mzR::close(file1)
}
