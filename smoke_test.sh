#!/usr/bin/env bash
# Smoke test: encode six small mzML files, build the dataset and train the classifiers.
# Usage: bash smoke_test.sh   (run from the repository root)
set -e

# Configuration: smoke data folder, label file and output folders.
WORK_DIR="./smoketest"; TARGET="./smoketest/target.xlsx"; POLARITY="positive"
OUT="./smoke_out"; TOKENS="$OUT/tokens"; DATASET="$OUT/dataset.joblib"; RESULTS="$OUT/results"

# Step 0: prepare the output folders.
mkdir -p "$TOKENS" "$RESULTS"

# Step 1: encode the six mzML files into MassLinker tokens.
Rscript ./R/MassLinker_tokenizer.R "$WORK_DIR" "$TOKENS" "$POLARITY" ./R

# Step 2: build the dataloader object from the tokens and the label file.
PYTHONPATH=./python python ./quickstart/build_dataset.py --data_path "$TOKENS" --target_path "$TARGET" --output_path "$DATASET" --mode origin

# Step 3: train the classifiers on three fixed folds with seed 42 and evaluate them.
PYTHONPATH=./python python -c "import random, numpy as np; random.seed(42); np.random.seed(42); import ML_model_validation as m; m.fold_n_valid('$DATASET','smoke','$RESULTS',3,'single')"
