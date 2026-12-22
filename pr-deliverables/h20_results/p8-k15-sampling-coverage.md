# Real-switch sampling coverage

All four configurations passed across smoke and remaining runs on commit `7702b96c4f679f7ea945f5a724afb3bdab1d5a90`: `1 passed in 449.14s (0:07:29)`. Coverage is matches/expected for each affected-position category and reference mode. `insufficient_coverage` is reported explicitly and is not counted as complete validation.

| Mode | Events | Unique requests | Unique rounds | Reached | Comparison positions | Missing output positions | Distribution groups by category | Unvalidated categories |
|---|---:|---:|---:|---:|---:|---:|---|---|
| default-sync | 94 | 94 | 94 | 94 | 508 | 12 | {'accepted': 1, 'accepted_after': 6, 'rejected': 1} | none |
| default-async | 109 | 109 | 109 | 109 | 614 | 11 | {'accepted': 1, 'accepted_after': 6, 'rejected': 1} | none |
| invariant-sync | 441 | 441 | 441 | 441 | 2912 | 13 | {'accepted': 1, 'accepted_after': 6, 'rejected': 1} | none |
| invariant-async | 202 | 202 | 202 | 202 | 1222 | 18 | {'accepted': 1, 'accepted_after': 6, 'rejected': 1} | none |

| Mode | Category / reference | Reached | Visible | Matches / expected | Coverage | Max absolute error | Status |
|---|---|---:|---:|---:|---:|---:|---|
| default-sync | accepted:native | 71 | 71 | 71 / 71 | 100.0% | 0.0 | checked |
| default-sync | accepted:native_repeat | 71 | 71 | 71 / 71 | 100.0% | 0.0 | checked |
| default-sync | accepted:target | 71 | 71 | 71 / 71 | 100.0% | 0.0 | checked |
| default-sync | accepted_after:native | 426 | 426 | 426 / 426 | 100.0% | 0.0 | checked |
| default-sync | accepted_after:native_repeat | 426 | 426 | 426 / 426 | 100.0% | 0.0 | checked |
| default-sync | accepted_after:target | 426 | 426 | 426 / 426 | 100.0% | 2.3841846541472478e-07 | checked |
| default-sync | rejected:native | 23 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| default-sync | rejected:native_repeat | 23 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| default-sync | rejected:target | 23 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| default-sync | rejected_after:native | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:native_repeat | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:target | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | accepted:native | 86 | 86 | 86 / 86 | 100.0% | 0.0 | checked |
| default-async | accepted:native_repeat | 86 | 86 | 86 / 86 | 100.0% | 0.0 | checked |
| default-async | accepted:target | 86 | 86 | 86 / 86 | 100.0% | 0.0 | checked |
| default-async | accepted_after:native | 516 | 516 | 516 / 516 | 100.0% | 0.0 | checked |
| default-async | accepted_after:native_repeat | 516 | 516 | 516 / 516 | 100.0% | 0.0 | checked |
| default-async | accepted_after:target | 516 | 516 | 516 / 516 | 100.0% | 2.3841846541472478e-07 | checked |
| default-async | rejected:native | 23 | 12 | 12 / 12 | 100.0% | 0.0 | checked |
| default-async | rejected:native_repeat | 23 | 12 | 12 / 12 | 100.0% | 0.0 | checked |
| default-async | rejected:target | 23 | 12 | 12 / 12 | 100.0% | 0.0 | checked |
| default-async | rejected_after:native | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:native_repeat | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:target | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-sync | accepted:native | 414 | 414 | 414 / 414 | 100.0% | 0.0 | checked |
| invariant-sync | accepted:native_repeat | 414 | 414 | 414 / 414 | 100.0% | 0.0 | checked |
| invariant-sync | accepted:target | 414 | 414 | 414 / 414 | 100.0% | 0.0 | checked |
| invariant-sync | accepted_after:native | 2484 | 2484 | 2484 / 2484 | 100.0% | 0.0 | checked |
| invariant-sync | accepted_after:native_repeat | 2484 | 2484 | 2484 / 2484 | 100.0% | 0.0 | checked |
| invariant-sync | accepted_after:target | 2484 | 2484 | 2484 / 2484 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:native | 27 | 14 | 14 / 14 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:native_repeat | 27 | 14 | 14 / 14 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:target | 27 | 14 | 14 / 14 | 100.0% | 0.0 | checked |
| invariant-sync | rejected_after:native | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-sync | rejected_after:native_repeat | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-sync | rejected_after:target | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-async | accepted:native | 173 | 173 | 173 / 173 | 100.0% | 0.0 | checked |
| invariant-async | accepted:native_repeat | 173 | 173 | 173 / 173 | 100.0% | 0.0 | checked |
| invariant-async | accepted:target | 173 | 173 | 173 / 173 | 100.0% | 0.0 | checked |
| invariant-async | accepted_after:native | 1038 | 1038 | 1038 / 1038 | 100.0% | 0.0 | checked |
| invariant-async | accepted_after:native_repeat | 1038 | 1038 | 1038 / 1038 | 100.0% | 0.0 | checked |
| invariant-async | accepted_after:target | 1038 | 1038 | 1038 / 1038 | 100.0% | 0.0 | checked |
| invariant-async | rejected:native | 29 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| invariant-async | rejected:native_repeat | 29 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| invariant-async | rejected:target | 29 | 11 | 11 / 11 | 100.0% | 0.0 | checked |
| invariant-async | rejected_after:native | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-async | rejected_after:native_repeat | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-async | rejected_after:target | 0 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
