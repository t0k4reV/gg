# Feature Selection Report

Date: 2026-05-01

## Dataset State

- `train-2.csv`: 50,000 rows, 225 columns including `target`.
- `test-2.csv`: 50,000 rows, 224 columns.
- `calc` features: 0. They are already absent from the current competition files.
- Current feature groups:
  - `Cat_*` one-hot columns: 184
  - count columns: 15
  - binary columns: 11
  - `ps_ind_*`: 18
  - `ps_reg_*`: 3
  - `ps_car_*`: 16

## LGBM Ablation

All runs use fixed 4,000 positives for F1 comparison.

| Feature set | Features | OOF F1@4000 | Notes |
|---|---:|---:|---|
| `all_plus_no_cat_ohe` | 61 | 0.105119 | Best plain LGBM set. Uses numeric/count/bin + derived interactions, drops `Cat_*`. |
| `numeric_core` | 24 | 0.096530 | Too little categorical/count signal. |
| `all_plus_no_count` | 230 | 0.095156 | Count features are important. |
| `all_existing` | 223 | 0.094126 | Current raw feature table, no added derivatives. |
| `all_plus` | 245 | 0.090347 | Derivatives plus all `Cat_*`; plain LGBM overfits/noises out. |

Top LGBM gain features in the best ablation:

- `count_sum`
- `ps_car_14`
- `car13_x_ind03`
- `new_ind_count`
- `ps_car_13_x_ps_reg_03`
- `ps_reg_03`
- `ps_car_13`
- `ps_car_13_x_ps_reg_02`
- `ps_car_13_x_ps_reg_01`
- `ps_ind_03_x_ps_ind_15`

## Jahrer/DAE Checks

| Model | Feature set | OOF F1@4000 |
|---|---|---:|
| `model_jahrer_blend` | existing strong baseline | 0.119203 |
| `model_jahrer_all_plus_s314` | all + derivatives, new seed | 0.105119 |
| `model_jahrer_no_cat_ohe_s314` | no `Cat_*` one-hot | 0.103057 |

Interpretation: dropping `Cat_*` helps plain LGBM but hurts the stronger DAE/Jahrer family. The `Cat_*` one-hot block should not be globally removed from the best model family.

## Current Best Candidate

The best local OOF candidate remains:

- `model_f1_greedy_feature_rank_blend/submission_f1_binary.csv`
- OOF F1@4000: 0.119890
- fixed 4,000 positives
- differs from the current public best by 14 rows

This is effectively the same tiny-change family as the already submitted pairblend, which scored 0.10821. Treat it as low-priority unless only a very small, rounding-sensitive probe is desired.
