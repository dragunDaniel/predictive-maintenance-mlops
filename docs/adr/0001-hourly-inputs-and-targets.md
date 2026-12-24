# 0001. Hourly inputs and targets

- **Status:** accepted
- **Date:** 2026-12-24

## Context

The ETL turns the five raw tables into rows that a model can learn from. The [raw data audit](../01_raw_data_audit.md) shows how a small mistake can leak the answer:

- Records carry an hour, not the moment they became known. Readings are hourly averages and events are rounded to the closest hour, so a record stamped 06:00 may describe something that happened later (R4).
- 743 of 761 failures have their repair logged in the same hour (R5), and every repaired failure follows an error by exactly 24 hours (R7). Being one hour off changes what the model sees.
- 18 failures have no repair on record (R1), sensors still show the fault during the failure hour (R6), and nothing is known after the last reading (R3).

## Decision

1. **A record stamped `h` is known one hour later.** The row for hour `h` holds everything stamped up to and including `h`. A prediction that uses the row is made at `h` + 1 hour.
2. **Targets look strictly after `h`.** `hours_to_compN` counts the hours from `h` to the next failure of that component stamped after `h`, so it is never 0. A horizon of `H` hours means `hours_to_compN <= H`, which is the interval (`h`, `h` + `H`].
3. **Inputs and targets are separate files with the same keys.** Anything that depends on records stamped after `h` belongs in `targets.parquet` and must not be used as a model input.
4. **The horizon stays open.** Targets store hours instead of a label. Horizons of 24 and 48 hours will be compared in a later phase.
5. **Rows that need care are marked, not deleted.** The marks are in `targets.parquet`:

   | Column | Meaning | Use |
   | --- | --- | --- |
   | `failure_hour` | At least one component failed in this hour | Exclude from training and evaluation |
   | `unrepaired_failure` | One of those failures has no repair on record | Keep, with the caution below |
   | `hours_observed` | Hours of records left after this row | Exclude rows with fewer hours than the horizon, because their outcome is not fully known |

6. **Assumptions about the source.**
   - All timestamps share one time zone without daylight saving time. The gap-free hourly series supports this.
   - `age` stays constant during the year.
   - The failure log reaches the last reading, although its last failure is 24 hours older. Seven components were replaced in that final hour, and none of those machines logged an error 24 hours before, as every repaired failure does.

## Consequences

- The real warning time is one hour shorter than `hours_to_compN`, because the prediction is made at `h` + 1 hour.
- `last_replaced_compN` stores a time instead of a flag. This keeps the 400 replacements logged before the first reading.
- After an unrepaired failure, `last_replaced_compN` still shows the previous replacement. Feature code has to decide whether that failure restarts the life of the component.
- The tests rebuild the inputs from raw data cut at several dates. If an earlier row changes, the ETL is reading the future and the suite fails.
- R8, R9 and R10 remain open. They concern features, splits and fitted transformations, which belong to later phases.
