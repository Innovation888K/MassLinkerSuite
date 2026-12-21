#!/usr/bin/env bash
# MassLinker Suite quick start: encode, build the dataset, train and evaluate classifiers.
# Usage: bash quickstart/quickstart.sh   (run from the repository root)
set -e

# Configuration: input mzML folder, label file and output folders.
WORK_DIR="./smoketest"; TARGET="./smoketest/target.xlsx"; POLARITY="positive"
OUT="./quickstart_out"; TOKENS="$OUT/tokens"; DATASET="$OUT/dataset.joblib"; RESULTS="$OUT/results"

# Step 0: prepare the output folders and check the label file.
mkdir -p "$TOKENS" "$RESULTS"
[ -f "$TARGET" ] || { echo "Missing $TARGET with columns filename, label, is_positive"; exit 1; }

# Step 1: encode the mzML files into MassLinker tokens.
Rscript ./R/MassLinker_tokenizer.R "$WORK_DIR" "$TOKENS" "$POLARITY" ./R

# Step 2: build the dataloader object from the tokens and the label file.
PYTHONPATH=./python python ./quickstart/build_dataset.py --data_path "$TOKENS" --target_path "$TARGET" --output_path "$DATASET" --mode origin

# Step 3: train the classifiers on three fixed folds with seed 42 and evaluate them.
PYTHONPATH=./python python -c "import random, numpy as np; random.seed(42); np.random.seed(42); import ML_model_validation as m; m.fold_n_valid('$DATASET','quickstart','$RESULTS',3,'single')"
