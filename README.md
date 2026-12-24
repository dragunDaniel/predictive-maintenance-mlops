# Predictive Maintenance MLOps

Estimate which machines in a fleet are about to fail, and which component will cause it, early enough to plan the repair. The project takes that problem from raw files to a served model: reproducible data, leakage-free features, time-aware evaluation and a prediction API.

## Status

Work advances in phases. Each one starts only after the previous one is approved.

| Phase | Scope | Status |
|---|---|---|
| 0 | Repository structure, tooling and working rules | Done |
| 1 | Reproducible raw data and [audit](docs/01_raw_data_audit.md) | Done |
| 2 | ETL: [hourly inputs and targets](docs/adr/0001-hourly-inputs-and-targets.md) | Done |
| 3 | Evaluation: [periods, alarm score and baseline rules](docs/adr/0002-evaluation-protocol.md) | Done |
| 4 | Features: [sensor averages and error counts](docs/adr/0003-feature-windows.md) | Done |
| 5 | Model: [one small decision tree per component](docs/adr/0004-main-model.md) | Done |
| 6 | Final comparison: [main model on the test months](docs/adr/0004-main-model.md#result) | Done |

The `api` package is a placeholder until its phase starts.

## Quickstart

Requires Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

python scripts/download_data.py      # 32 MB download, no account needed
python scripts/audit_raw_data.py     # rebuild the audit report
python scripts/build_dataset.py      # write the model tables to data/processed
python scripts/evaluate_baseline.py  # score the rules that a model has to beat
python scripts/analyze_windows.py    # reproduce the figures of ADR 0003
python scripts/evaluate_model.py     # score the main model against the error rule
python scripts/compare_models.py     # reproduce the comparison of ADR 0004
python scripts/final_comparison.py   # score the test months, never to choose or tune a model
python -m pytest
```

## Data

The *Microsoft Azure Predictive Maintenance* dataset covers 100 machines during 2015: hourly sensor readings, error logs, component replacements, failures and machine metadata.

**The data is simulated.** Microsoft published it with its 2016 Predictive Maintenance Modelling Guide. Results obtained here demonstrate engineering practice and say nothing about the reliability of real equipment.

The CSV files are not stored in this repository. The download script fetches a pinned version from [Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance) and checks every file against the SHA-256 values in [`data/raw/manifest.json`](data/raw/manifest.json).

`scripts/build_dataset.py` turns the raw files into three tables with one row per machine and hour. `inputs.parquet` holds what was recorded up to that hour, `features.parquet` summarizes the recent past for the model, and `targets.parquet` holds the hours until each component fails next. Targets have their own file because they describe the future.

## Evaluation

A rule without a model already detects every failure in the validation months, because the data is simulated and failures fall on scheduled visits. Models are therefore compared without the visit calendar, on three numbers: failures detected, false alarms and hours of notice. [ADR 0002](docs/adr/0002-evaluation-protocol.md) has the protocol and the results to beat.

The main model is one decision tree with two levels per component. An alarm needs both an error and a shift in the sensor that goes with it, and it names the component. It was chosen inside the training months, so both periods below measure a finished model. The test months were measured once, at the end.

| Months | Alarm | Failures detected | False alarms | Median notice |
|---|---|---|---|---|
| Validation: September and October | Rule: any error | 102 of 102 | 412 | 23 hours |
| | Main model | 102 of 102 | 19 | 23 hours |
| Test: November and December | Rule: any error | 104 of 104 | 378 | 23 hours |
| | Main model | 104 of 104 | 27 | 23 hours |

[ADR 0004](docs/adr/0004-main-model.md) compares it with other models and shows what it learned.

## Layout

```text
src/pdm/      production package: data, features, models, api
scripts/      command-line entry points
data/         raw, interim and processed files (not versioned)
notebooks/    exploration only
tests/        data validation and unit tests
docs/         audits, and decision records in docs/adr
```

The working rules are in [CLAUDE.md](CLAUDE.md).
