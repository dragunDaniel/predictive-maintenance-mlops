# Predictive Maintenance MLOps

Estimate which machines in a fleet are about to fail, and which component will cause it, early enough to plan the repair. The project takes that problem from raw files to a served model: reproducible data, leakage-free features, time-aware evaluation and a prediction API.

The finished model was measured on the last two months of the data. **It detected all 104 failures, with 27 false alarms and a median notice of 23 hours.** An alarm for any logged error also detects them all, but gives 378 false alarms. The data is [simulated](#data), so this demonstrates engineering practice and says nothing about real equipment.

## Try it

The API is published as a container image, with the model inside. It needs Docker, but neither Python nor the dataset:

```bash
docker run --rm -p 127.0.0.1:8000:8000 --platform linux/amd64 ghcr.io/dragundaniel/pdm-api
```

Open `http://127.0.0.1:8000/docs`, unfold `POST /predict`, press *Try it out* and then *Execute*. The request is already there, with 24 hours of readings from the dataset. The answer is an alarm for component 1 of that machine, which failed 24 hours after the last reading:

```json
{
  "machineID": 26,
  "datetime": "2015-09-02T06:00:00",
  "alarms": ["comp1"],
  "probability": {
    "comp1": 0.8862973760932945,
    "comp2": 0.0013964398058075895,
    "comp3": 0.00036543128091764656,
    "comp4": 0.001216826559725753
  }
}
```

Keep the `127.0.0.1`. The API has no authentication, and without that address the port would be open to the network.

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

## Data

The *Microsoft Azure Predictive Maintenance* dataset covers 100 machines during 2015: hourly sensor readings, error logs, component replacements, failures and machine metadata.

**The data is simulated.** Microsoft published it with its 2016 Predictive Maintenance Modelling Guide. Results obtained here demonstrate engineering practice and say nothing about the reliability of real equipment.

The CSV files are not stored in this repository. The download script fetches a pinned version from [Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance) and checks every file against the SHA-256 values in [`data/raw/manifest.json`](data/raw/manifest.json).

`scripts/build_dataset.py` turns the raw files into three tables with one row per machine and hour. `inputs.parquet` holds what was recorded up to that hour, `features.parquet` summarizes the recent past for the model, and `targets.parquet` holds the hours until each component fails next. Targets have their own file because they describe the future.

## Run it from source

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

On every push, GitHub Actions downloads the data, runs the tests on Linux and builds the container image. Pushes to `main` also publish it.

## Prediction API

`POST /predict` takes the last 24 hours of one machine and names the components that are more likely than not to fail in the next 48. An alarm stands for 48 hours, even if a later answer does not repeat it. [ADR 0005](docs/adr/0005-prediction-api.md) explains the design, and the running server documents every field at `http://127.0.0.1:8000/docs`.

To serve it from source:

```bash
python scripts/train_model.py        # save the main model to models/
python scripts/serve_model.py        # serve it on this computer until Ctrl+C
```

With the server running, this takes the request shown in *Try it* from the dataset, and gets the same answer:

```python
import httpx2
import pandas as pd

inputs = pd.read_parquet("data/processed/inputs.parquet")
last_day = inputs["datetime"].between("2015-09-01 07:00", "2015-09-02 06:00")
readings = [
    {
        "datetime": hour["datetime"].isoformat(),
        **{sensor: hour[sensor] for sensor in ("volt", "rotate", "pressure", "vibration")},
        "errors": [name for name in hour if name.startswith("error") and hour[name]],
    }
    for hour in inputs[last_day & (inputs["machineID"] == 26)].to_dict("records")
]
request = {"machineID": 26, "readings": readings}
print(httpx2.post("http://127.0.0.1:8000/predict", json=request).text)
```

### Container image

Every push to `main` that passes the tests publishes a new image, and the name in *Try it* always points to the newest one. An older one is still available under the first seven characters of its commit, as in `ghcr.io/dragundaniel/pdm-api:20db6cb`. GitHub lists [all of them](https://github.com/dragunDaniel/predictive-maintenance-mlops/pkgs/container/pdm-api/versions).

To build the image from a local copy, save the model with `train_model.py` first:

```bash
docker build -t pdm-api .
docker run --rm -p 127.0.0.1:8000:8000 pdm-api
```

[ADR 0006](docs/adr/0006-container-image.md) records the choices behind the image.

## Layout

```text
src/pdm/      production package: data, features, models, api
scripts/      command-line entry points
data/         raw, interim and processed files (not versioned)
models/       saved model (not versioned)
notebooks/    exploration only
tests/        data validation and unit tests
docs/         audits, and decision records in docs/adr
```

The working rules are in [CLAUDE.md](CLAUDE.md).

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
| 7 | API: [predictions from the last 24 hours of a machine](docs/adr/0005-prediction-api.md) | Done |
| 8 | Packaging: [container image with the API and the model](docs/adr/0006-container-image.md) | Done |
| 9 | Automation: [tests and image on every push](.github/workflows/ci.yml) | Done |
| 10 | Publication: [container image on GitHub](https://github.com/dragunDaniel/predictive-maintenance-mlops/pkgs/container/pdm-api) | Done |
