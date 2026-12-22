# Real-switch sampling coverage

All four configurations passed in one invocation on commit `cded72f1db507c82741f90bec5ad25b7064fb82d`: `4 passed, 26 deselected in 946.77s (0:15:46)`. Coverage is matches/expected for each affected-position category and reference mode. `insufficient_coverage` is reported explicitly and is not counted as complete validation.

| Mode | Events | Unique requests | Unique rounds | Reached | Comparison positions | Missing output positions | Distribution groups by category | Unvalidated categories |
|---|---:|---:|---:|---:|---:|---:|---|---|
| default-sync | 914 | 870 | 914 | 858 | 125 | 934 | {'accepted': 2, 'rejected': 1, 'accepted_after': 2} | none |
| default-async | 998 | 915 | 998 | 900 | 97 | 999 | {'accepted': 2, 'rejected': 1, 'accepted_after': 2} | none |
| invariant-sync | 921 | 763 | 921 | 838 | 415 | 703 | {'accepted': 4, 'rejected': 2, 'accepted_after': 3} | rejected_after |
| invariant-async | 1129 | 847 | 1129 | 944 | 366 | 852 | {'accepted': 4, 'rejected': 2, 'accepted_after': 3} | rejected_after |

| Mode | Category / reference | Reached | Visible | Matches / expected | Coverage | Max absolute error | Status |
|---|---|---:|---:|---:|---:|---:|---|
| default-sync | accepted:native | 203 | 54 | 43 / 54 | 79.6% | 0.0 | checked |
| default-sync | accepted:native_repeat | 203 | 54 | 43 / 54 | 79.6% | 0.0 | checked |
| default-sync | accepted:target | 203 | 54 | 42 / 54 | 77.8% | 0.0 | checked |
| default-sync | accepted_after:native | 52 | 51 | 21 / 51 | 41.2% | 0.0 | checked |
| default-sync | accepted_after:native_repeat | 52 | 51 | 21 / 51 | 41.2% | 0.0 | checked |
| default-sync | accepted_after:target | 52 | 51 | 24 / 51 | 47.1% | 0.0 | checked |
| default-sync | rejected:native | 655 | 20 | 20 / 20 | 100.0% | 0.0 | checked |
| default-sync | rejected:native_repeat | 655 | 20 | 20 / 20 | 100.0% | 0.0 | checked |
| default-sync | rejected:target | 655 | 20 | 19 / 20 | 95.0% | 0.0 | checked |
| default-sync | rejected_after:native | 149 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:native_repeat | 149 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-sync | rejected_after:target | 149 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | accepted:native | 198 | 43 | 35 / 43 | 81.4% | 0.0 | checked |
| default-async | accepted:native_repeat | 198 | 43 | 35 / 43 | 81.4% | 0.0 | checked |
| default-async | accepted:target | 198 | 43 | 34 / 43 | 79.1% | 0.0 | checked |
| default-async | accepted_after:native | 41 | 41 | 18 / 41 | 43.9% | 0.0 | checked |
| default-async | accepted_after:native_repeat | 41 | 41 | 18 / 41 | 43.9% | 0.0 | checked |
| default-async | accepted_after:target | 41 | 41 | 19 / 41 | 46.3% | 0.0 | checked |
| default-async | rejected:native | 702 | 13 | 13 / 13 | 100.0% | 0.0 | checked |
| default-async | rejected:native_repeat | 702 | 13 | 13 / 13 | 100.0% | 0.0 | checked |
| default-async | rejected:target | 702 | 13 | 13 / 13 | 100.0% | 0.0 | checked |
| default-async | rejected_after:native | 155 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:native_repeat | 155 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| default-async | rejected_after:target | 155 | 0 | 0 / 0 | 0.0% | n/a | not_applicable |
| invariant-sync | accepted:native | 357 | 205 | 127 / 205 | 62.0% | 0.0 | checked |
| invariant-sync | accepted:native_repeat | 357 | 205 | 127 / 205 | 62.0% | 0.0 | checked |
| invariant-sync | accepted:target | 357 | 205 | 136 / 205 | 66.3% | 0.0 | checked |
| invariant-sync | accepted_after:native | 127 | 127 | 20 / 127 | 15.7% | 0.0 | checked |
| invariant-sync | accepted_after:native_repeat | 127 | 127 | 20 / 127 | 15.7% | 0.0 | checked |
| invariant-sync | accepted_after:target | 127 | 127 | 56 / 127 | 44.1% | 0.0 | checked |
| invariant-sync | rejected:native | 481 | 82 | 82 / 82 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:native_repeat | 481 | 82 | 82 / 82 | 100.0% | 0.0 | checked |
| invariant-sync | rejected:target | 481 | 82 | 77 / 82 | 93.9% | 0.0 | checked |
| invariant-sync | rejected_after:native | 153 | 1 | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-sync | rejected_after:native_repeat | 153 | 1 | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-sync | rejected_after:target | 153 | 1 | 0 / 1 | 0.0% | n/a | insufficient_coverage |
| invariant-async | accepted:native | 339 | 182 | 119 / 182 | 65.4% | 0.0 | checked |
| invariant-async | accepted:native_repeat | 339 | 182 | 119 / 182 | 65.4% | 0.0 | checked |
| invariant-async | accepted:target | 339 | 182 | 123 / 182 | 67.6% | 0.0 | checked |
| invariant-async | accepted_after:native | 116 | 116 | 21 / 116 | 18.1% | 0.0 | checked |
| invariant-async | accepted_after:native_repeat | 116 | 116 | 21 / 116 | 18.1% | 0.0 | checked |
| invariant-async | accepted_after:target | 116 | 116 | 50 / 116 | 43.1% | 0.0 | checked |
| invariant-async | rejected:native | 605 | 67 | 67 / 67 | 100.0% | 0.0 | checked |
| invariant-async | rejected:native_repeat | 605 | 67 | 67 / 67 | 100.0% | 0.0 | checked |
| invariant-async | rejected:target | 605 | 67 | 59 / 67 | 88.1% | 0.0 | checked |
| invariant-async | rejected_after:native | 158 | 1 | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-async | rejected_after:native_repeat | 158 | 1 | 1 / 1 | 100.0% | 0.0 | insufficient_coverage |
| invariant-async | rejected_after:target | 158 | 1 | 0 / 1 | 0.0% | n/a | insufficient_coverage |
