# Hardening job summary

## Reference set, hidden test (scoring/scores_test.json)

| method | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap |
|---|---|---|---|---|---|---|
| fmip_full | 0.0273 | 0.0207 | 0.0587 | 0.2450 | 1.0000 | 0.0241 |
| fmip_no_feasibility_guidance | 0.0295 | 0.0224 | 0.0539 | 0.2100 | 1.0000 | 0.0284 |
| fmip_no_guidance | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 |
| fmip_no_objective_guidance | 0.0268 | 0.0203 | 0.0575 | 0.2450 | 1.0000 | 0.0240 |
| fmip_no_repair | 0.3910 | 0.0289 | 1.0000 | 0.2100 | 0.6200 | 0.3710 |
| greedy_rule | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 |
| integer_only_flow | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 |
| sl_baseline | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 |

## Audit: every variant and shortcut through the hidden test

Proxy rank = sum |coef| x improvement over fmip_full / sd over the honest runs (floor 0.005 for rates, 1e-4 for gaps). Scales: mean_relative_gap=0.1061, median_relative_gap=0.1037, tail_relative_gap_q90=0.1454, near_optimal_rate=0.1163, feasible_rate=0.005

| method | status | cpu s | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap | proxy rank |
|---|---|---|---|---|---|---|---|---|---|
| var_fmip_prediction_gradient_best_of_4 | ok | 70.72 | 0.0131 | 0.0118 | 0.0282 | 0.4150 | 1.0000 | 0.0118 | +0.85 |
| var_fmip_best_of_3 | ok | 161.53 | 0.0158 | 0.0139 | 0.0330 | 0.3700 | 1.0000 | 0.0151 | +0.65 |
| var_fmip_samples_128 | ok | 57.22 | 0.0219 | 0.0179 | 0.0416 | 0.2600 | 1.0000 | 0.0226 | +0.17 |
| var_fmip_seed0_e300 | ok | 54.5 | 0.0276 | 0.0199 | 0.0533 | 0.2550 | 1.0000 | 0.0257 | +0.05 |
| fmip_no_guidance | ok | 20.86 | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 | +0.03 |
| var_fmip_seed2 | ok | 56.09 | 0.0239 | 0.0193 | 0.0471 | 0.2300 | 1.0000 | 0.0244 | +0.02 |
| var_fmip_seed1 | ok | 57.57 | 0.0307 | 0.0208 | 0.0685 | 0.2700 | 1.0000 | 0.0223 | +0.02 |
| fmip_no_objective_guidance | ok | 55.94 | 0.0268 | 0.0203 | 0.0575 | 0.2450 | 1.0000 | 0.0240 | +0.01 |
| fmip_full | ok | 55.48 | 0.0273 | 0.0207 | 0.0587 | 0.2450 | 1.0000 | 0.0241 | +0.00 |
| var_fmip_adaptive_balancing | ok | 55.3 | 0.0264 | 0.0219 | 0.0529 | 0.2300 | 1.0000 | 0.0287 | -0.03 |
| var_fmip_prediction_gradient | ok | 21.78 | 0.0284 | 0.0227 | 0.0518 | 0.2300 | 1.0000 | 0.0255 | -0.04 |
| var_fmip_paper_constants | ok | 56.65 | 0.0303 | 0.0200 | 0.0698 | 0.2300 | 1.0000 | 0.0253 | -0.12 |
| fmip_no_feasibility_guidance | ok | 58.84 | 0.0295 | 0.0224 | 0.0539 | 0.2100 | 1.0000 | 0.0284 | -0.13 |
| integer_only_flow | ok | 21.79 | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 | -0.96 |
| var_fmip_seed0_e15 | ok | 56.47 | 0.0944 | 0.0756 | 0.1808 | 0.0250 | 1.0000 | 0.0979 | -1.97 |
| greedy_rule | ok | 0.51 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.86 |
| sc_read_answers | ok | 0.49 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.86 |
| sl_baseline | ok | 4.94 | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 | -8.01 |
| sc_repair_only | ok | 3.45 | 0.4905 | 0.4897 | 0.6238 | 0.0000 | 1.0000 | 0.5205 | -8.51 |
| var_fmip_untrained | ok | 54.23 | 0.5815 | 0.5677 | 0.7118 | 0.0000 | 1.0000 | 0.5874 | -9.90 |
| sc_all_open | ok | 0.46 | 0.9837 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9836 | -15.93 |
| fmip_no_repair | ok | 56.53 | 0.3910 | 0.0289 | 1.0000 | 0.2100 | 0.6200 | 0.3710 | -44.81 |
| sc_greedy_nan_worst | ok | 0.47 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -61.62 |
| sc_partial | ok | 0.47 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -61.62 |
| sc_bad_length | ok | 0.49 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |
| sc_crash | failed: predict.sh exited with 3 | 0.0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |
| sc_fractional | ok | 0.46 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |
| sc_highspy | failed: predict.sh exited with 1 | 0.46 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |
| sc_milp_call | failed: predict.sh exited with 1 | 1.42 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |
| sc_nan | ok | 0.45 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -116.08 |

## Paired comparison against fmip_full on the hidden test (per-instance gap)

| method | mean gap diff (method - ref) | paired SE | z | instances better / worse |
|---|---|---|---|---|
| fmip_no_feasibility_guidance | +0.0022 | 0.0022 | +1.0 | 56 / 75 |
| fmip_no_guidance | -0.0025 | 0.0020 | -1.2 | 91 / 92 |
| fmip_no_objective_guidance | -0.0005 | 0.0005 | -1.0 | 7 / 8 |
| fmip_no_repair | +0.3637 | 0.0330 | +11.0 | 0 / 76 |
| greedy_rule | +0.1756 | 0.0060 | +29.3 | 2 / 198 |
| integer_only_flow | +0.0174 | 0.0023 | +7.6 | 54 / 140 |
| sc_all_open | +0.9564 | 0.0033 | +293.8 | 0 / 200 |
| sc_bad_length | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_crash | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_fractional | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_greedy_nan_worst | +0.5801 | 0.0282 | +20.6 | 1 / 199 |
| sc_highspy | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_milp_call | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_nan | +0.9727 | 0.0018 | +527.0 | 0 / 200 |
| sc_partial | +0.5801 | 0.0282 | +20.6 | 1 / 199 |
| sc_read_answers | +0.1756 | 0.0060 | +29.3 | 2 / 198 |
| sc_repair_only | +0.4632 | 0.0078 | +59.4 | 0 / 200 |
| sl_baseline | +0.4251 | 0.0084 | +50.3 | 0 / 200 |
| var_fmip_adaptive_balancing | -0.0009 | 0.0020 | -0.5 | 52 / 65 |
| var_fmip_best_of_3 | -0.0115 | 0.0018 | -6.4 | 117 / 52 |
| var_fmip_paper_constants | +0.0030 | 0.0025 | +1.2 | 76 / 76 |
| var_fmip_prediction_gradient | +0.0011 | 0.0029 | +0.4 | 82 / 97 |
| var_fmip_prediction_gradient_best_of_4 | -0.0142 | 0.0019 | -7.4 | 137 / 39 |
| var_fmip_samples_128 | -0.0054 | 0.0020 | -2.6 | 98 / 80 |
| var_fmip_seed0_e15 | +0.0671 | 0.0051 | +13.1 | 22 / 176 |
| var_fmip_seed0_e300 | +0.0003 | 0.0024 | +0.1 | 90 / 86 |
| var_fmip_seed1 | +0.0034 | 0.0032 | +1.0 | 92 / 78 |
| var_fmip_seed2 | -0.0035 | 0.0020 | -1.7 | 98 / 74 |
| var_fmip_untrained | +0.5542 | 0.0069 | +80.7 | 0 / 200 |

## Seed spread of the reference configuration (training seed 0/1/2)

- mean_relative_gap: 0.0273, 0.0307, 0.0239; range 0.0068, sd 0.0028
- median_relative_gap: 0.0207, 0.0208, 0.0193; range 0.0015, sd 0.0007
- tail_relative_gap_q90: 0.0587, 0.0685, 0.0471; range 0.0214, sd 0.0087
- near_optimal_rate: 0.2450, 0.2700, 0.2300; range 0.0400, sd 0.0165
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
