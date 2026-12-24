# 0002. Evaluation protocol

- **Status:** accepted
- **Date:** 2026-12-24

## Context

[ADR 0001](0001-hourly-inputs-and-targets.md) left open the horizon and the way to judge a model. Three facts from the [raw data audit](../01_raw_data_audit.md) make it easy to report a good result that means nothing:

- The hours before a failure look alike. A random split would put some of them in training and the rest in evaluation (R9), and counting correct hours would reward a late warning as much as an early one.
- Only about 4% of the hours come within 48 hours of a failure, so a model that never warns is right 96% of the time.
- The data is simulated and very regular. Every repaired failure falls on a scheduled visit and follows an error by exactly 24 hours (R7, R8), so a rule without sensors can find them.

## Decision

1. **Periods are split by date.**

   | Period | First hour | Last hour | Failures counted | Use |
   | --- | --- | --- | --- | --- |
   | Train | 2015-01-01 06:00 | 2015-08-31 23:00 | 467 | Fit models and transformations |
   | Validation | 2015-09-01 00:00 | 2015-10-31 23:00 | 102 | Compare models and set thresholds |
   | Test | 2015-11-01 00:00 | 2016-01-01 06:00 | 104 | Final comparison, once |

2. **The horizon is 48 hours.** That is when a fault starts to show in the sensors (R6). A 24-hour horizon leaves nothing to improve, because the `error + calendar` rule below is already almost perfect.
3. **A row is used only if the 48 hours after it belong to the same period.** Its outcome is then settled before the next period starts, and no fault is shared by two periods. Failure hours stay out, as ADR 0001 requires. Inputs may look back into the previous period, as they would in production.
4. **Alarms are scored, not hours.**
   - A failure is detected if an alarm was raised in the 48 hours before it. It counts only if those 48 hours are usable rows.
   - Notice is the time between the first of those alarms and the failure. It allows for the hour that a record takes to be known.
   - An alarm is false if no failure follows within 48 hours. Repeats on the same machine during those 48 hours are the same alarm.
5. **A model has to improve on rules that need no model.** These are their results in the validation period:

   | Rule | Raises an alarm | Detected | False alarms | Median notice |
   | --- | --- | --- | --- | --- |
   | `error` | When the machine logs an error | 102 of 102 | 412 | 23 hours |
   | `error + calendar` | When it logs an error 24 hours before a scheduled visit | 102 of 102 | 1 | 23 hours |
   | `calendar` | 48 hours before every scheduled visit | 102 of 102 | 283 | 47 hours |

6. **The main result leaves the visit calendar out.** The calendar gives the answer away only because the data is simulated. The main model must not use `last_replaced_compN`, `failed_compN`, the date or the hour of the day, because all of them reveal it. That model has to beat the `error` rule: fewer false alarms or more notice, without missing failures. A second model may use the calendar and is compared with the other two rules.

## Consequences

- One failure is about one percentage point of the validation or the test period. Differences of one or two failures are noise.
- If two models are too close to call, add validation periods inside the training months. The test period is not a tiebreaker.
- The test period is not completely unseen. The audit described the whole year, and the rules were also tried on the test months while this protocol was written. They have nothing to tune, and a test checks that the facts behind them hold in the training months alone.
- The score does not say which component fails. That measure will be added with the first model that names one.
