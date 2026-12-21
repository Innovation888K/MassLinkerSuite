@echo off
REM MassLinker Suite quick start: encode, build the dataset, train and evaluate classifiers.
REM Usage: quickstart\quickstart.bat   (run from the repository root)

REM Configuration: input mzML folder, label file and output folders.
set WORK_DIR=smoketest
set TARGET=smoketest/target.xlsx
set POLARITY=positive
set OUT=quickstart_out
set TOKENS=%OUT%/tokens
set DATASET=%OUT%/dataset.joblib
set RESULTS=%OUT%/results

REM Step 0: prepare the output folders and check the label file.
if not exist "%TARGET%" ( echo Missing %TARGET% with columns filename, label, is_positive & exit /b 1 )
if not exist "%TOKENS%" mkdir "%TOKENS%"
if not exist "%RESULTS%" mkdir "%RESULTS%"

REM Step 1: encode the mzML files into MassLinker tokens.
Rscript R\MassLinker_tokenizer.R "%WORK_DIR%" "%TOKENS%" %POLARITY% R

REM Step 2: build the dataloader object from the tokens and the label file.
set PYTHONPATH=python
python quickstart\build_dataset.py --data_path "%TOKENS%" --target_path "%TARGET%" --output_path "%DATASET%" --mode origin

REM Step 3: train the classifiers on three fixed folds with seed 42 and evaluate them.
python -c "import random, numpy as np; random.seed(42); np.random.seed(42); import ML_model_validation as m; m.fold_n_valid('%DATASET%','quickstart','%RESULTS%',3,'single')"
