# Sensitivity summary (current as of 23 December 2026)

This file summarizes the final design-based sensitivity analyses reported with the revised manuscript. It supersedes an earlier exploratory `robustness.md` generated during the first release snapshot.

| Analysis | N | OR per 5 PHQ-9 points (95% CI) |
|---|---:|---:|
| Primary Model 4, 42-item FI | 11,311 | 2.47 (2.26–2.69) |
| Age 60–79 only | 9,342 | 2.48 (2.25–2.73) |
| Excluding PHQ-9 = 0 | 7,133 | 2.07 (1.89–2.28) |
| FI excluding sleep disturbance (SLQ050) | 11,311 | 2.38 (2.19–2.58) |
| FI excluding nocturnal awakenings (HOD050) | 11,311 | 2.49 (2.29–2.71) |
| FI excluding both sleep items | 11,311 | 2.44 (2.24–2.66) |
| Restricted 38-item FI (excluding HUQ010, SLQ050, HOD050, WHQ030) | 11,258 | 2.36 (2.17–2.56) |
| Restricted 18-item FI (also excluding 20 ADL items) | 11,233 | 1.73 (1.60–1.87) |
| Primary Model 4 + recorded antidepressant use (PHQ-9 term) | 11,311 | 2.28 (2.09–2.49) |
| Complete-case analysis | 10,114 | 2.43 (2.21–2.67) |

Additional results: cycle-specific estimates, leave-one-item-out range and continuous-FI mean difference are in `results/extra_sensitivity_results.json`, manuscript Table 3, and Supplementary Table S8. The earlier leave-one-item-out numbers computed under Model 3 in the first snapshot are not the final estimates.
