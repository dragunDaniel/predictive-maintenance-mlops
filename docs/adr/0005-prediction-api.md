# 0005. Prediction API

- **Status:** accepted
- **Date:** 2026-12-24

## Context

The [main model](0004-main-model.md) reads averages and counts over the last 24 hours, but a machine only logs hourly readings and errors. Something has to turn one into the other for every prediction. If that step differs from the one used in training, the answers are wrong and nothing fails.

## Decision

1. **The client sends raw readings and the API computes the features.** `POST /predict` takes the last 24 hours of one machine and summarizes them with the code that builds the training table. If clients sent the features, each of them would have to repeat that code. If the API stored the history, it would need a database.
2. **An incomplete or unclear request is refused.** It needs 24 readings, one hour apart and with the oldest first. Each one has to list its errors, even when there were none. Filling a gap, or assuming that there were no errors, could make a failing machine look healthy.
3. **The answer covers the 48 hours after the last reading.** `alarms` names the components that are more likely than not to fail. `probability` gives the chance for each component, which is the share of the training hours in the same branch of its tree that came before a failure. Those shares held up in the validation months. The branches that raise an alarm give 88% or more, and at least 94% of their hours came before a failure. The others give 16% or less, and at most 19% did.
4. **The saved model is the one that was measured.** `python scripts/train_model.py` fits it again on the training months and writes `models/main_model.pkl`, which is not versioned. Adding later months would give it more data, but the scores in ADR 0004 would no longer describe it.
5. **The file is a pickle, which needs no extra package.** Opening a pickle can run any code, so the API only opens the file written by that script. It refuses a model saved with another version of scikit-learn.
6. **The server only listens on this computer unless it is told otherwise.** It has no authentication, so nobody else should be able to reach it. [ADR 0006](0006-container-image.md) keeps that limit in the container.

## Consequences

- **An alarm stands for 48 hours, even if a later answer does not repeat it.** That is how ADR 0002 scores it. Of the 106 components that failed in the validation months, 27 had an alarm that paused for at least an hour before the failure, because the average of the sensor crossed its limit again. The API keeps no history, so the client has to remember the alarm.
- The answer for the hour of a failure means little. Those hours were left out when the model was fitted and scored.
- An answer takes about 20 ms on the development machine, so asking about the 100 machines takes a couple of seconds.
- Before other computers can use it, the API needs authentication and an encrypted connection.
- FastAPI and uvicorn become dependencies. The tests also need httpx2.
