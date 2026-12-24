"""HTTP API that says which components of a machine are about to fail.

The reasons are in docs/adr/0005-prediction-api.md.
"""

import json
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NaiveDatetime,
    field_validator,
)
from sklearn.multioutput import MultiOutputClassifier

from pdm.data.etl import ERROR_TYPES
from pdm.features.windows import ERROR_WINDOW, SENSOR_WINDOWS, summarize_windows
from pdm.models.training import failure_probability, model_alarms

HISTORY_HOURS = max(ERROR_WINDOW, *SENSOR_WINDOWS)

# The highest reading in the dataset is 695, so this only stops values that are clearly wrong.
SensorValue = Annotated[FiniteFloat, Field(ge=0, le=10_000)]

# A real request, ready to send from the documentation page. Component 1 failed 24 hours later.
EXAMPLE = json.loads(Path(__file__).with_name("example_request.json").read_text(encoding="utf-8"))


class Reading(BaseModel):
    """What the machine logged during one hour. ``errors`` is an empty list if there were none."""

    model_config = ConfigDict(extra="forbid")

    datetime: NaiveDatetime
    volt: SensorValue
    rotate: SensorValue
    pressure: SensorValue
    vibration: SensorValue
    errors: list[Literal[*ERROR_TYPES]]


class MachineHistory(BaseModel):
    """The last 24 hours of one machine, with one reading per hour and the oldest first."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    machineID: int
    readings: list[Reading] = Field(min_length=HISTORY_HOURS, max_length=HISTORY_HOURS)

    @field_validator("readings")
    @classmethod
    def check_hours(cls, readings: list[Reading]) -> list[Reading]:
        for earlier, later in pairwise(readings):
            if later.datetime - earlier.datetime != timedelta(hours=1):
                raise ValueError("readings must be one hour apart, with the oldest first")
        return readings


class Prediction(BaseModel):
    """What to expect in the 48 hours after the last reading.

    ``alarms`` names the components that are more likely than not to fail. An alarm stands for
    those 48 hours, even if a later answer does not repeat it.
    """

    machineID: int
    datetime: NaiveDatetime
    alarms: list[str]
    probability: dict[str, float]


def create_app(model: MultiOutputClassifier) -> FastAPI:
    """Return the application that answers with the given model."""
    app = FastAPI(title="Predictive maintenance API")

    @app.post("/predict")
    def predict(history: MachineHistory) -> Prediction:
        """Say which components of a machine are about to fail."""
        latest = summarize_windows(_to_inputs(history)).tail(1)
        alarms = model_alarms(model, latest).iloc[0]
        return Prediction(
            machineID=history.machineID,
            datetime=history.readings[-1].datetime,
            alarms=alarms.index[alarms].tolist(),
            probability=failure_probability(model, latest).iloc[0].to_dict(),
        )

    @app.exception_handler(RequestValidationError)
    def reject(request: Request, error: RequestValidationError) -> JSONResponse:
        """Explain what is wrong without repeating the request, as FastAPI does by default.

        A value such as NaN cannot be written in the answer, which would then fail with a 500.
        """
        problems = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
        return JSONResponse({"detail": problems}, status_code=422)

    return app


def _to_inputs(history: MachineHistory) -> pd.DataFrame:
    """Give the request the columns of the inputs table that the windows need."""
    return pd.DataFrame(
        {
            "machineID": history.machineID,
            **reading.model_dump(exclude={"errors"}),
            **{error: error in reading.errors for error in ERROR_TYPES},
        }
        for reading in history.readings
    )
