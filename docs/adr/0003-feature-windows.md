# 0003. Feature windows

- **Status:** accepted
- **Date:** 2026-12-24

## Context

A fault moves one sensor by 1.3 to 2.4 standard deviations, starting 48 hours before the failure (R6 in the [raw data audit](../01_raw_data_audit.md)). A single hourly reading is too noisy to show it, so readings have to be averaged. A longer average is steadier, but it reacts later and takes longer to return to normal after a repair.

All the figures below come from the training months alone, so the validation and test periods had no say in these choices. `python scripts/analyze_windows.py` reproduces them.

## Decision

1. **Each sensor is averaged over the last 3 and the last 12 hours.** More windows add almost nothing, and neither does the variation inside them:

   | Averages of the sensor | All 48 hours before a failure | Hours 48 to 25, before the error |
   | --- | --- | --- |
   | 24 h | 0.956 | 0.922 |
   | 12 h | 0.968 | 0.948 |
   | 6 h | 0.972 | 0.961 |
   | 3 and 24 h | 0.975 | 0.960 |
   | **3 and 12 h** | **0.976** | **0.964** |
   | 3 and 12 h, plus the variation over 12 h | 0.976 | 0.965 |
   | 3, 12 and 24 h | 0.976 | 0.963 |
   | 1, 3, 6, 12, 24 and 48 h | 0.977 | 0.965 |

   Each figure is the chance that an hour before a failure scores above a normal hour (AUC), averaged over the four sensors. The score is a linear combination fitted on January to June and measured on July and August, with a 48-hour gap between them so that they share no failure.
2. **Each error type is counted over the last 24 hours.** Every repaired failure comes exactly 24 hours after an error, so an older error says nothing about the future.
3. **A window ends at the current hour and needs all its readings.** Until then it is missing. This affects the first 23 hours of each machine: 2,300 rows, all in the training period, which training has to leave out.
4. **The table holds only what the main model may use.** Besides the windows, that is the model and the age of the machine. [ADR 0002](0002-evaluation-protocol.md) explains why replacements, past failures, the date and the hour are left out. The two key columns identify the row and are not features.
5. **Nothing is fitted here.** Scaling, encoding and imputation learn from the data, so they belong to the training code and to the training period.

## Consequences

- **Sensors alone cannot announce a failure.** In the training months, 1,314 of 1,817 sustained shifts (72%) ended without one, and they are about as large and as long as the shifts that precede a failure. The error that matches the sensor tells them apart: it was logged within 24 hours of the start of all 503 shifts that ended in a failure, and of only 44 of the others. That error comes only 24 hours before the failure. A sustained shift is one that takes the 24-hour average past three quarters of the usual shift before a failure.
- The main model can therefore be expected to cut false alarms more than to add notice.
- The 12-hour average still shows a fault for up to 12 hours after the repair. The 3-hour average returns to normal first, which lets a model tell a repaired machine from a failing one.
