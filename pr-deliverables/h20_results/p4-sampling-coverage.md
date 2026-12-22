# Real-switch sampling coverage

All four configurations passed in one invocation on commit `667fec4dba57e65fa64192a2af6b60ce7f676d05` (980.46 seconds). Coverage is matches/expected for each affected-position category and reference mode. `insufficient_coverage` is reported explicitly and is not counted as complete validation.

| Mode | Events | Reached | Missing output positions | Distribution groups by category | Unvalidated categories |
|---|---:|---:|---:|---|---|
| default-sync | 848 | 802 | 879 | {'accepted': 2, 'accepted_after': 2, 'rejected': 1} | rejected_after |
| default-async | 994 | 906 | 987 | {'accepted': 2, 'accepted_after': 2, 'rejected': 1} | rejected_after |
| invariant-sync | 923 | 810 | 713 | {'accepted': 4, 'accepted_after': 3, 'rejected': 2} | rejected_after |
| invariant-async | 1132 | 951 | 841 | {'accepted': 4, 'accepted_after': 3, 'rejected': 2} | rejected_after |

| Mode | Category / reference | Matches / expected | Coverage | Max absolute error | Status |
|---|---|---:|---:|---:|---|
| default-sync | accepted:native | 38 / 46 | 82.6% | 0.0 | checked |
| default-sync | accepted:native_repeat | 38 / 46 | 82.6% | 0.0 | checked |
| default-sync | accepted:target | 36 / 46 | 78.3% | 0.0 | checked |
| default-sync | accepted_after:native | 20 / 42 | 47.6% | 0.0 | checked |
| default-sync | accepted_after:native_repeat | 20 / 42 | 47.6% | 0.0 | checked |
| default-sync | accepted_after:target | 19 / 42 | 45.2% | 0.0 | checked |
| default-sync | rejected:native | 15 / 15 | 100.0% | 0.0 | checked |
| default-sync | rejected:native_repeat | 15 / 15 | 100.0% | 0.0 | checked |
| default-sync | rejected:target | 14 / 15 | 93.3% | 0.0 | checked |
| default-sync | rejected_after:native | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:native_repeat | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:target | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | accepted:native | 42 / 54 | 77.8% | 0.0 | checked |
| default-async | accepted:native_repeat | 42 / 54 | 77.8% | 0.0 | checked |
| default-async | accepted:target | 43 / 54 | 79.6% | 0.0 | checked |
| default-async | accepted_after:native | 22 / 51 | 43.1% | 0.0 | checked |
| default-async | accepted_after:native_repeat | 22 / 51 | 43.1% | 0.0 | checked |
| default-async | accepted_after:target | 25 / 51 | 49.0% | 0.0 | checked |
| default-async | rejected:native | 19 / 19 | 100.0% | 0.0 | checked |
| default-async | rejected:native_repeat | 19 / 19 | 100.0% | 0.0 | checked |
| default-async | rejected:target | 18 / 19 | 94.7% | 0.0 | checked |
| default-async | rejected_after:native | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:native_repeat | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:target | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-sync | accepted:native | 120 / 187 | 64.2% | 0.0 | checked |
| invariant-sync | accepted:native_repeat | 120 / 187 | 64.2% | 0.0 | checked |
| invariant-sync | accepted:target | 117 / 187 | 62.6% | 0.0 | checked |
| invariant-sync | accepted_after:native | 22 / 117 | 18.8% | 0.0 | checked |
| invariant-sync | accepted_after:native_repeat | 22 / 117 | 18.8% | 0.0 | checked |
| invariant-sync | accepted_after:target | 46 / 117 | 39.3% | 0.0 | checked |
| invariant-sync | rejected:native | 65 / 65 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:native_repeat | 65 / 65 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:target | 57 / 65 | 87.7% | 0.0 | checked |
| invariant-sync | rejected_after:native | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-sync | rejected_after:native_repeat | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-sync | rejected_after:target | 0 / 1 | 0.0% | n/a | insufficient_coverage |
| invariant-async | accepted:native | 121 / 190 | 63.7% | 0.0 | checked |
| invariant-async | accepted:native_repeat | 121 / 190 | 63.7% | 0.0 | checked |
| invariant-async | accepted:target | 120 / 190 | 63.2% | 0.0 | checked |
| invariant-async | accepted_after:native | 20 / 117 | 17.1% | 0.0 | checked |
| invariant-async | accepted_after:native_repeat | 20 / 117 | 17.1% | 0.0 | checked |
| invariant-async | accepted_after:target | 49 / 117 | 41.9% | 0.0 | checked |
| invariant-async | rejected:native | 75 / 75 | 100.0% | 0.0 | checked |
| invariant-async | rejected:native_repeat | 75 / 75 | 100.0% | 0.0 | checked |
| invariant-async | rejected:target | 67 / 75 | 89.3% | 0.0 | checked |
| invariant-async | rejected_after:native | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-async | rejected_after:native_repeat | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-async | rejected_after:target | 0 / 1 | 0.0% | n/a | insufficient_coverage |
