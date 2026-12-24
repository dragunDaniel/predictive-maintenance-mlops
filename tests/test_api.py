"""The API answers like the tables that the model was measured on, and refuses unclear requests."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.multioutput import MultiOutputClassifier

from pdm.api.app import HISTORY_HOURS, create_app
from pdm.data.etl import ERROR_TYPES
from pdm.features.windows import SENSORS
from pdm.models.evaluation import PERIODS
from pdm.models.training import SIGNALS, failure_probability, fit_model, model_alarms


@pytest.fixture(scope="module")
def model(features, targets) -> MultiOutputClassifier:
    return fit_model(features, targets, cutoff=PERIODS["validation"][0])


@pytest.fixture(scope="module")
def client(model) -> TestClient:
    return TestClient(create_app(model))


def request_for(inputs: pd.DataFrame, row: int) -> dict:
    """Ask about the hour in that row, with the real readings that lead to it."""
    history = inputs.loc[row - HISTORY_HOURS + 1 : row].to_dict("records")
    return {
        "machineID": history[-1]["machineID"],
        "readings": [
            {
                "datetime": hour["datetime"].isoformat(),
                **{sensor: hour[sensor] for sensor in SENSORS},
                "errors": [error for error in ERROR_TYPES if hour[error]],
            }
            for hour in history
        ],
    }


def test_answers_match_the_tables(client, model, inputs, features):
    """Try one hour of each combination of branches that the trees reach before the test months."""
    complete = features[SIGNALS].notna().all(axis=1)
    known = features[complete & (features["datetime"] < PERIODS["test"][0])]
    probability = failure_probability(model, known).drop_duplicates()
    alarms = model_alarms(model, known.loc[probability.index])
    assert alarms.any().all()

    for row in probability.index:
        response = client.post("/predict", json=request_for(inputs, row))
        assert response.json() == {
            "machineID": inputs.at[row, "machineID"],
            "datetime": inputs.at[row, "datetime"].isoformat(),
            "alarms": [component for component in alarms if alarms.at[row, component]],
            "probability": probability.loc[row].to_dict(),
        }


def test_documentation_has_a_real_request_ready(client, inputs):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["MachineHistory"]
    [example] = schema["examples"]
    hour = (inputs["machineID"] == 26) & (inputs["datetime"] == "2015-09-02 06:00")
    assert example == request_for(inputs, inputs.index[hour].item())
    assert client.post("/predict", json=example).json()["alarms"] == ["comp1"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda body: body.update(horizon=24), "not permitted"),
        (lambda body: body["readings"].pop(), "at least 24 items"),
        (lambda body: body["readings"].append(body["readings"][0]), "at most 24 items"),
        (lambda body: body["readings"].reverse(), "one hour apart"),
        (lambda body: body["readings"][0].update(datetime="2015-01-01T06:00:00"), "one hour apart"),
        (lambda body: body["readings"][0].update(datetime="2015-01-01T07:00:00Z"), "timezone"),
        (lambda body: body["readings"][0].pop("errors"), "Field required"),
        (lambda body: body["readings"][0].update(errors=["error9"]), "'error5'"),
        (lambda body: body["readings"][0].update(voltage=170), "not permitted"),
        (lambda body: body["readings"][0].update(volt=float("nan")), "finite number"),
        (lambda body: body["readings"][0].update(volt=1e39), "less than or equal"),
        (lambda body: body["readings"][0].update(volt=-1), "greater than or equal"),
    ],
)
def test_unclear_requests_are_refused(client, inputs, change, message):
    body = request_for(inputs, row=HISTORY_HOURS)
    change(body)
    # json.dumps writes NaN, which the client would refuse to send.
    response = client.post(
        "/predict", content=json.dumps(body), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert message in response.json()["detail"][0]["msg"]
