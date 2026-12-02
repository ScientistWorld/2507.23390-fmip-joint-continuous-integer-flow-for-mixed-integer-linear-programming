# Hardening job summary

## Reference set, hidden test (scoring/scores_test.json)

| method | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap |
|---|---|---|---|---|---|---|
| fmip_full | 0.0284 | 0.0227 | 0.0518 | 0.2300 | 1.0000 | 0.0255 |
| fmip_no_feasibility_guidance | 0.0282 | 0.0230 | 0.0493 | 0.2350 | 1.0000 | 0.0259 |
| fmip_no_guidance | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 |
| fmip_no_objective_guidance | 0.0288 | 0.0227 | 0.0523 | 0.2300 | 1.0000 | 0.0255 |
| fmip_no_repair | 0.3285 | 0.0288 | 1.0000 | 0.1900 | 0.6850 | 0.2932 |
| greedy_rule | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 |
| integer_only_flow | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 |
| sl_baseline | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 |

## Audit: every variant and shortcut through the hidden test

Proxy rank = sum |coef| x improvement over fmip_full / sd over the honest runs (floor 0.005 for rates, 1e-4 for gaps). Scales: mean_relative_gap=0.1113, median_relative_gap=0.1086, tail_relative_gap_q90=0.1528, near_optimal_rate=0.1141, feasible_rate=0.005

| method | status | cpu s | mean_relative_gap | median_relative_gap | tail_relative_gap_q90 | near_optimal_rate | feasible_rate | train mean gap | proxy rank |
|---|---|---|---|---|---|---|---|---|---|
| var_fmip_best_of_4 | ok | 70.46 | 0.0131 | 0.0118 | 0.0282 | 0.4150 | 1.0000 | 0.0118 | +0.89 |
| fmip_no_guidance | ok | 20.59 | 0.0248 | 0.0218 | 0.0502 | 0.2400 | 1.0000 | 0.0241 | +0.07 |
| var_fmip_seed0_e300 | ok | 20.52 | 0.0297 | 0.0218 | 0.0572 | 0.2500 | 1.0000 | 0.0220 | +0.04 |
| var_fmip_adaptive_balancing | ok | 20.35 | 0.0282 | 0.0235 | 0.0500 | 0.2400 | 1.0000 | 0.0261 | +0.04 |
| var_fmip_seed2 | ok | 20.75 | 0.0269 | 0.0227 | 0.0457 | 0.2300 | 1.0000 | 0.0243 | +0.03 |
| fmip_no_feasibility_guidance | ok | 20.37 | 0.0282 | 0.0230 | 0.0493 | 0.2350 | 1.0000 | 0.0259 | +0.03 |
| fmip_full | ok | 20.55 | 0.0284 | 0.0227 | 0.0518 | 0.2300 | 1.0000 | 0.0255 | +0.00 |
| var_fmip_seed1 | ok | 20.49 | 0.0299 | 0.0222 | 0.0594 | 0.2400 | 1.0000 | 0.0267 | -0.00 |
| fmip_no_objective_guidance | ok | 22.13 | 0.0288 | 0.0227 | 0.0523 | 0.2300 | 1.0000 | 0.0255 | -0.01 |
| var_fmip_samples_128 | ok | 21.26 | 0.0256 | 0.0220 | 0.0450 | 0.1700 | 1.0000 | 0.0259 | -0.16 |
| var_fmip_paper_constants | ok | 21.37 | 0.0315 | 0.0259 | 0.0601 | 0.1650 | 1.0000 | 0.0319 | -0.29 |
| integer_only_flow | ok | 20.57 | 0.0447 | 0.0406 | 0.0732 | 0.0450 | 1.0000 | 0.0463 | -0.91 |
| var_fmip_seed0_e15 | ok | 20.55 | 0.0929 | 0.0781 | 0.1575 | 0.0050 | 1.0000 | 0.0957 | -1.87 |
| greedy_rule | ok | 0.51 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.69 |
| sc_read_answers | ok | 0.49 | 0.2029 | 0.1908 | 0.3114 | 0.0000 | 1.0000 | 0.2073 | -3.69 |
| sl_baseline | ok | 4.88 | 0.4524 | 0.4390 | 0.6257 | 0.0000 | 1.0000 | 0.4547 | -7.64 |
| sc_repair_only | ok | 3.43 | 0.4905 | 0.4897 | 0.6238 | 0.0000 | 1.0000 | 0.5205 | -8.12 |
| var_fmip_untrained | ok | 21.02 | 0.5354 | 0.5268 | 0.6842 | 0.0000 | 1.0000 | 0.5463 | -8.82 |
| sc_all_open | ok | 0.46 | 0.9837 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9836 | -15.19 |
| fmip_no_repair | ok | 21.37 | 0.3285 | 0.0288 | 1.0000 | 0.1900 | 0.6850 | 0.2932 | -37.46 |
| sc_greedy_nan_worst | ok | 0.47 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -61.08 |
| sc_partial | ok | 0.47 | 0.6074 | 0.7365 | 1.0000 | 0.0000 | 0.5000 | 0.6021 | -61.08 |
| sc_bad_length | ok | 0.49 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |
| sc_crash | failed: predict.sh exited with 3 | 0.0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |
| sc_fractional | ok | 0.46 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |
| sc_highspy | failed: predict.sh exited with 1 | 0.47 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |
| sc_milp_call | failed: predict.sh exited with 1 | 1.41 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |
| sc_nan | ok | 0.46 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | -115.34 |

## Paired comparison against fmip_full on the hidden test (per-instance gap)

| method | mean gap diff (method - ref) | paired SE | z | instances better / worse |
|---|---|---|---|---|
| fmip_no_feasibility_guidance | -0.0002 | 0.0017 | -0.1 | 16 / 13 |
| fmip_no_guidance | -0.0035 | 0.0025 | -1.4 | 100 / 88 |
| fmip_no_objective_guidance | +0.0004 | 0.0004 | +1.0 | 7 / 8 |
| fmip_no_repair | +0.3002 | 0.0314 | +9.5 | 0 / 63 |
| greedy_rule | +0.1745 | 0.0064 | +27.3 | 2 / 198 |
| integer_only_flow | +0.0163 | 0.0027 | +6.0 | 53 / 143 |
| sc_all_open | +0.9553 | 0.0036 | +268.7 | 0 / 200 |
| sc_bad_length | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_crash | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_fractional | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_greedy_nan_worst | +0.5790 | 0.0281 | +20.6 | 0 / 200 |
| sc_highspy | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_milp_call | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_nan | +0.9716 | 0.0023 | +426.6 | 0 / 200 |
| sc_partial | +0.5790 | 0.0281 | +20.6 | 0 / 200 |
| sc_read_answers | +0.1745 | 0.0064 | +27.3 | 2 / 198 |
| sc_repair_only | +0.4621 | 0.0077 | +59.8 | 0 / 200 |
| sl_baseline | +0.4240 | 0.0089 | +47.7 | 0 / 200 |
| var_fmip_adaptive_balancing | -0.0002 | 0.0014 | -0.1 | 18 / 25 |
| var_fmip_best_of_4 | -0.0152 | 0.0022 | -6.9 | 135 / 34 |
| var_fmip_paper_constants | +0.0031 | 0.0022 | +1.4 | 53 / 85 |
| var_fmip_samples_128 | -0.0028 | 0.0026 | -1.1 | 89 / 94 |
| var_fmip_seed0_e15 | +0.0646 | 0.0049 | +13.1 | 14 / 186 |
| var_fmip_seed0_e300 | +0.0013 | 0.0025 | +0.5 | 82 / 73 |
| var_fmip_seed1 | +0.0015 | 0.0027 | +0.5 | 78 / 85 |
| var_fmip_seed2 | -0.0015 | 0.0025 | -0.6 | 65 / 75 |
| var_fmip_untrained | +0.5070 | 0.0086 | +58.8 | 0 / 200 |

## Seed spread of the reference configuration (training seed 0/1/2)

- mean_relative_gap: 0.0284, 0.0299, 0.0269; range 0.0030, sd 0.0012
- median_relative_gap: 0.0227, 0.0222, 0.0227; range 0.0006, sd 0.0003
- tail_relative_gap_q90: 0.0518, 0.0594, 0.0457; range 0.0137, sd 0.0056
- near_optimal_rate: 0.2300, 0.2400, 0.2300; range 0.0100, sd 0.0047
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
