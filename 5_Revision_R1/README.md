# Revision R1 – additional analyses (Journal of Engineering, manuscript #4629)

These scripts were added in response to the reviewers' comments. Neither analysis retrains, recalibrates or re-thresholds the frozen models reported in the paper.

## zero_trust_policy/  (Section 2.8, Section 3.6, Table 9)
`zt_policy.py` applies a time-based step-up policy P_T (T = 0, 10, 30, 60 s) to the frozen Stage 4B UEBA test claims (Enrolled Impostor-All protocol, per-user threshold at the validation EER point). It reports, per cohort and model, the share of takeover sessions detected, detection within 60 s, median time to detection, step-ups per genuine hour and the share of genuine sessions with a step-up, with 95% user-level bootstrap intervals (10,000 replicates, seed 2026).
`zt_policy_results.csv` contains the output (Table 9 uses the Random Forest rows).

Usage: `python zt_policy.py <path/to/evaluated_test_claims/>`

## epoch_sensitivity/  (Section 2.4, Section 3.7)
`deep_epochs.py` re-trains the UEBA CNN+BiLSTM on the training part only for 30 epochs (batch 128, AdamW, lr 0.001) and records the user-macro test EER at 8, 15 and 30 epochs. Validation and test data are never used for fitting or stopping; the test EER at fixed epochs is recorded only to report sensitivity.
`results/` holds the outputs for seeds 31082026, 42 and 43 (keyboard and multimodal_any).

Usage: `python deep_epochs.py <keyboard|multimodal_any> <seed> <path/to/stage2c/sequences/>`

| CNN+BiLSTM EER % (mean ± SD, 3 seeds) | 8 epochs | 15 epochs | 30 epochs |
|---|---|---|---|
| Keyboard | 39.39 ± 0.82 | 39.28 ± 0.81 | 38.86 ± 0.41 |
| Multimodal_any | 37.55 ± 0.95 | 35.98 ± 0.98 | 37.29 ± 0.87 |

Data: Keystroke and Mouse Dynamics for UEBA dataset (Martín et al., Mendeley Data v2, doi:10.17632/f78jsh6zp9.2, CC BY 4.0).
