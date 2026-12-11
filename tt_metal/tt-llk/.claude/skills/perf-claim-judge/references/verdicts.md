# Verdict classes

One verdict per claim, and one for the PR as a whole.

| Verdict | When |
|---|---|
| REAL | The gain is outside the noise floor, the CI excludes 1.0, the code in the measured window changed, and held-out configs move the same way. |
| REAL-NARROW | Real in the claimed configs, but not in held-out configs. Say which configs gain. |
| TEST-ONLY | The gain goes away when the product code runs with the base tests. The test changed, the kernel did not get faster. |
| LAYOUT-LUCK | The code in the measured window is the same, or the gain changes sign over code positions or layout seeds. |
| HIDDEN-REGRESSION | The claim holds, but other configs or ops get slower by more than the noise floor. List them. |
| INCONCLUSIVE | The data cannot decide. Name the one measurement that would decide it. |

A PR can be REAL and still too large. The size result (section 7 of the report) is separate from the verdict.
