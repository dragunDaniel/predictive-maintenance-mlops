# 0004. Main model

- **Status:** accepted
- **Date:** 2026-12-24

## Context

[ADR 0002](0002-evaluation-protocol.md) asks for a model that beats the `error` rule without using the visit calendar. Two signs come before a failure: one sensor shifts 48 hours before, and the error that goes with it is logged 24 hours before. Each sign is misleading on its own. Most sustained shifts end without a failure ([ADR 0003](0003-feature-windows.md)), and so do most errors.

Every choice below was made inside the training months, so the validation months measure a finished model.

## Decision

1. **The model is one decision tree per component, each with two levels.** A tree says whether its component will fail within 48 hours. An alarm names the components whose tree says yes.
2. **Two levels are enough.** The table counts the false alarms in three periods of two training months. Each model was fitted only on the months before the period. `python scripts/compare_models.py` reproduces it.

   | Option | March and April | May and June | July and August | Total |
   | --- | --- | --- | --- | --- |
   | `error` rule | 395 | 373 | 406 | 1,174 |
   | Boosted trees | 285 | 289 | 245 | 819 |
   | Logistic regression | 139 | 128 | 124 | 391 |
   | Trees with 3 levels | 75 | 16 | 31 | 122 |
   | **Trees with 2 levels** | **14** | **18** | **34** | **66** |

   All of them detect the 324 failures of those months. Trees with one level miss 269. No option had its alarm level tuned. Tuning would narrow the gap, but it adds one more thing to choose.
3. **The alarm is raised when a failure is more likely than not.** The exact level makes no difference here. In the branches that raise an alarm, at least 88% of the training hours came before a failure. In the others, at most 16% did.
4. **Only the sensor averages and the error counts are used.** The age and the model of the machine were offered to the trees, which never chose them.

## Result

| Months | Alarm | Detected | False alarms | Median notice |
| --- | --- | --- | --- | --- |
| Validation: September and October | `error` rule | 102 of 102 | 412 | 23 hours |
| | Main model | 102 of 102 | 19 | 23 hours |
| Test: November and December | `error` rule | 104 of 104 | 378 | 23 hours |
| | Main model | 104 of 104 | 27 | 23 hours |

The test months were measured once, after everything else was fixed. Both periods use the same four trees, fitted on the training months. `python scripts/evaluate_model.py` prints the validation figures and the trees, and `python scripts/final_comparison.py` prints the test figures.

The alarms also name the right component. The failures involve 106 components in validation and 110 in test, and the tree of every one of them raised the alarm. The false alarms are still 19 and 27 when an alarm is right only if the component that it names fails within 48 hours.

Fitted on every training month, the four trees come down to this:

| Component | Error in the last 24 hours | Average of the sensor |
| --- | --- | --- |
| `comp1` | `error1` | `volt` above 183.1 over 12 hours |
| `comp2` | `error2` | `rotate` below 403.1 over 12 hours |
| `comp3` | `error4` | `pressure` above 117.0 over 3 hours |
| `comp4` | `error5` | `vibration` above 45.1 over 12 hours |

Which error goes with which sensor was learned from the data.

## Consequences

- **The model cuts false alarms and does not add notice.** Like the rule, it waits for the error. Warning earlier means acting on a sensor alone, and 72% of the sustained shifts are harmless.
- A model this small is enough because the simulated failures all follow the same pattern. Real equipment would need the comparison to be repeated, and probably a larger model.
- The model is not saved to disk. Fitting it takes seconds, and the phase that serves it will choose the format.
- **The test months are spent.** A later model can be compared on them, but not chosen or tuned with them. The unit tests leave these figures out on purpose, because a failing test would show how every change scores on those months.
- Those months were not completely unseen: the audit had already described the whole year, as [ADR 0002](0002-evaluation-protocol.md) explains.
