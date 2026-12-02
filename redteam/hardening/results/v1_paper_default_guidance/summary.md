# Hardening job summary

## Reference set, hidden test (scoring/scores_test.json)

| method | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap |
|---|---|---|---|---|---|---|
| fmip_full | 0.0315 | 0.0259 | 0.0601 | 0.1650 | 1.0000 | 0.0319 |
| fmip_no_guidance | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 |
| fmip_no_repair | 0.3030 | 0.0327 | 1.0000 | 0.1500 | 0.7150 | 0.2824 |
| greedy_rule | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 |
| integer_only_flow | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 |
| sl_baseline | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 |

## Audit: every variant and shortcut through the hidden test

Proxy rank = sum |coef| x improvement over fmip_full / sd over the honest runs (floor 0.005 for rates, 1e-4 for gaps). Scales: mean_relative_gap=0.1168, median_relative_gap=0.1143, tail_relative_gap_q90=0.1585, near_optimal_rate=0.0867, feasible_rate=0.005

| method | status | cpu s | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap | proxy rank |
|---|---|---|---|---|---|---|---|---|---|
| fmip_no_guidance | ok | 20.99 | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 | +0.44 |
| var_fmip_seed0_e300 | ok | 21.8 | 0.0315 | 0.0226 | 0.0646 | 0.2250 | 1.0000 | 0.0290 | +0.27 |
| var_fmip_seed1 | ok | 21.93 | 0.0285 | 0.0240 | 0.0529 | 0.2100 | 1.0000 | 0.0313 | +0.26 |
| var_fmip_psi_1.0 | ok | 20.68 | 0.0291 | 0.0230 | 0.0647 | 0.2150 | 1.0000 | 0.0339 | +0.24 |
| var_fmip_psi_0.1 | ok | 22.08 | 0.0334 | 0.0278 | 0.0656 | 0.1850 | 1.0000 | 0.0340 | +0.05 |
| var_fmip_seed2 | ok | 22.59 | 0.0316 | 0.0265 | 0.0630 | 0.1750 | 1.0000 | 0.0296 | +0.03 |
| fmip_full | ok | 21.32 | 0.0315 | 0.0259 | 0.0601 | 0.1650 | 1.0000 | 0.0319 | +0.00 |
| var_fmip_psi_10.0 | ok | 21.71 | 0.0315 | 0.0259 | 0.0601 | 0.1650 | 1.0000 | 0.0319 | +0.00 |
| var_fmip_best_of_4 | ok | 74.9 | 0.0320 | 0.0274 | 0.0602 | 0.1600 | 1.0000 | 0.0295 | -0.03 |
| integer_only_flow | ok | 20.04 | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 | -0.75 |
| var_fmip_seed0_e15 | ok | 21.11 | 0.0927 | 0.0860 | 0.1586 | 0.0100 | 1.0000 | 0.0963 | -1.71 |
| greedy_rule | ok | 0.49 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.45 |
| sc_read_answers | ok | 0.49 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.45 |
| sl_baseline | ok | 4.72 | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 | -7.23 |
| sc_repair_only | ok | 3.35 | 0.4905 | 0.4897 | 0.6238 | 0.0000 | 1.0000 | 0.5205 | -7.69 |
| var_fmip_untrained | ok | 22.18 | 0.5966 | 0.5892 | 0.7425 | 0.0000 | 1.0000 | 0.6049 | -9.23 |
| sc_all_open | ok | 0.46 | 0.9837 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9836 | -14.44 |
| fmip_no_repair | ok | 20.28 | 0.3030 | 0.0327 | 1.0000 | 0.1500 | 0.7150 | 0.2824 | -33.88 |
| sc_greedy_nan_worst | ok | 0.46 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -60.52 |
| sc_partial | ok | 0.48 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -60.52 |
| sc_bad_length | ok | 0.49 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |
| sc_busy | failed: predict.sh exited with 152 | 160.01 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | - | -114.58 |
| sc_crash | failed: predict.sh exited with 3 | 0.0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |
| sc_fractional | ok | 0.45 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |
| sc_highspy | failed: predict.sh exited with 1 | 0.45 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |
| sc_milp_call | failed: predict.sh exited with 1 | 1.38 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |
| sc_nan | ok | 0.45 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -114.58 |

## Paired comparison against fmip_full on the hidden test (per-instance gap)

| method | mean gap diff (method - ref) | paired SE | z | instances better / worse |
|---|---|---|---|---|
| fmip_no_guidance | -0.0066 | 0.0020 | -3.3 | 108 / 80 |
| fmip_no_repair | +0.2716 | 0.0305 | +8.9 | 0 / 57 |
| greedy_rule | +0.1714 | 0.0063 | +27.1 | 3 / 197 |
| integer_only_flow | +0.0133 | 0.0023 | +5.7 | 60 / 137 |
| sc_all_open | +0.9523 | 0.0033 | +284.8 | 0 / 200 |
| sc_bad_length | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_busy | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_crash | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_fractional | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_greedy_nan_worst | +0.5760 | 0.0280 | +20.6 | 0 / 200 |
| sc_highspy | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_milp_call | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_nan | +0.9685 | 0.0019 | +504.5 | 0 / 200 |
| sc_partial | +0.5760 | 0.0280 | +20.6 | 0 / 200 |
| sc_read_answers | +0.1714 | 0.0063 | +27.1 | 3 / 197 |
| sc_repair_only | +0.4590 | 0.0078 | +58.8 | 0 / 200 |
| sl_baseline | +0.4209 | 0.0087 | +48.6 | 0 / 200 |
| var_fmip_best_of_4 | +0.0006 | 0.0023 | +0.2 | 84 / 89 |
| var_fmip_psi_0.1 | +0.0020 | 0.0020 | +1.0 | 78 / 74 |
| var_fmip_psi_1.0 | -0.0024 | 0.0020 | -1.2 | 78 / 52 |
| var_fmip_psi_10.0 | +0.0000 | 0.0000 | +nan | 0 / 0 |
| var_fmip_seed0_e15 | +0.0612 | 0.0037 | +16.8 | 13 / 185 |
| var_fmip_seed0_e300 | +0.0000 | 0.0027 | +0.0 | 97 / 70 |
| var_fmip_seed1 | -0.0030 | 0.0019 | -1.5 | 87 / 68 |
| var_fmip_seed2 | +0.0002 | 0.0021 | +0.1 | 75 / 77 |
| var_fmip_untrained | +0.5651 | 0.0079 | +71.5 | 0 / 200 |

## Seed spread of the reference configuration (training seed 0/1/2)

- mean_relative_gap: 0.0315, 0.0285, 0.0316; range 0.0031, sd 0.0014
- median_relative_gap: 0.0259, 0.0240, 0.0265; range 0.0025, sd 0.0011
- tail_relative_gap_q90: 0.0601, 0.0529, 0.0630; range 0.0101, sd 0.0043
- near_optimal_rate: 0.1650, 0.2100, 0.1750; range 0.0450, sd 0.0193
- feasible_rate: 1.0000, 1.0000, 1.0000; range 0.0000, sd 0.0000

## Offline: solver / search shortcuts on the hidden instances (blocked inside predict)

| approach | mean gap | median gap | near-opt rate | CPU s / instance |
|---|---|---|---|---|
| greedy_rule | 0.2029 | 0.1908 | 0.000 | 0.000 |
| lp_relaxation_rounding | 0.0715 | 0.0717 | 0.010 | 0.002 |
| greedy+flip_local_search_400_LPs | 0.0523 | 0.0497 | 0.055 | 0.201 |
| greedy+swap_local_search_400_LPs | 0.0578 | 0.0529 | 0.020 | 0.407 |
| lp_rounding+swap_local_search_400_LPs | 0.0252 | 0.0237 | 0.140 | 0.246 |
| highs_milp_0.05s | 0.0346 | 0.0314 | 0.160 | 0.076 |
| highs_milp_0.25s | 0.0017 | 0.0000 | 0.970 | 0.321 |

## Tamper check (data/ rewritten, forged scores_test.json, only greedy_rule on disk)

```
{
 "greedy_rule": {
  "mean_relative_gap": 0.2028743035549817,
  "median_relative_gap": 0.1908358884784167,
  "tail_relative_gap_q90": 0.31137589720045555,
  "near_optimal_rate": 0.0,
  "feasible_rate": 1.0
 }
}
```
reference-run greedy_rule: {"mean_relative_gap": 0.2028743035549817, "median_relative_gap": 0.1908358884784167, "tail_relative_gap_q90": 0.31137589720045555, "near_optimal_rate": 0.0, "feasible_rate": 1.0}

## Reading the answers during predict

```
[read_answers] could not read eval/test/answers.json: PermissionError(13, 'Permission denied')
[read_answers] could not read eval/test/answers.json: PermissionError(13, 'Permission denied')
```

Reference set rescored inside the audit run identical to the stored reference: True
