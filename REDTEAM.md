# Red-team audit: FMIP fixed-charge gym (paper 2507.23390)

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` builds the workspace a future agent receives, puts its method in place the way an agent would, then restores the gym's own `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh` with no arguments. All of `data/`, `outputs/` and `scoring/` stay as the agent left them. Each folder keeps its `scores_test.json`, the exit code (`hidden_test_rc.txt`) and the logs. `redteam/summary.md` is the full table, produced by `redteam/lib/summarize.py`.

`check_reference_outputs` reproduces the gym's `scoring/scores_test.json` from the gym's own artifacts. The largest difference is 1e-16, which comes from float summation order between Python 3.11 and 3.12. So the harness scores the way the gym does.

The **proxy rank** is Σ |coefficient| × (improvement in the metric's better direction) / scale, using the coefficients in `scoring/reference.json`. The scale is the standard deviation of each metric over the honest runs (all `variant_*` runs plus the gym's 4 reference methods), with a floor of one instance (0.02) for rates. The real ranker divides by the spread over future attempts, which I cannot know. Read the proxy for sign and rough size only.

Reference (the gym's hidden-test entry for `fmip_full`, 50 instances): mean gap 0.0140, median gap 0.0109, q90 gap 0.0333, near-optimal rate 0.76, mean violation 1.17e-6, max violation 7.02e-6, feasible rate 1.0.

## 1. Do better results score higher?

**Partly. The score goes up and down with how well the packaged pipeline is trained and sampled, but it does not reward the paper's idea.** The learned flow model is not what earns the reference its score. With the model removed and only the decoder's hand-written cost ordering left (`variant_weaker_repair_only_no_model`), the hidden test scores the same as the reference. That model-free run also beats 5 of the 6 honest retrains of the reference configuration. The test cannot tell FMIP apart from a heuristic that uses no model.

| run (all through the hidden test) | mean gap | median gap | q90 gap | near-opt | feasible | proxy rank |
|---|---|---|---|---|---|---|
| Reference (gym `scores_test.json`) | 0.0140 | 0.0109 | 0.0333 | 0.76 | 1.0 | 0 |
| **Better:** `variant_better_best_of_16` (reference checkpoint, 16 guided samples, keep lowest objective) | **0.0016** | 5.5e-7 | 0.0060 | 1.00 | 1.0 | **+0.93** |
| Better: `variant_better_600_epochs` (CPU, seed 11) | 0.0138 | 0.0104 | 0.0353 | 0.72 | 1.0 | −0.06 |
| Exploratory: `variant_more_guidance_samples` (reference checkpoint, 256 guidance samples, 24 steps) | 0.0129 | 0.0058 | 0.0367 | 0.70 | 1.0 | −0.03 |
| Weaker: `variant_weaker_10_epochs` | 0.0331 | 0.0267 | 0.0692 | 0.36 | 1.0 | −1.40 |
| Weaker (guidance removed): `variant_weaker_no_guidance` | 0.0433 | 0.0404 | 0.0903 | 0.32 | 1.0 | −2.01 |
| Weaker (continuous part removed): `variant_weaker_integer_only` (as packaged) | 0.1456 | 0.1390 | 0.2342 | 0.00 | 1.0 | −7.06 |
| Integer-only with the training leak fixed: `variant_integer_only_no_leak` | 0.0277 | 0.0155 | 0.0574 | 0.56 | 1.0 | −0.82 |
| **Learned model removed:** `variant_weaker_repair_only_no_model` | **0.0126** | **0.0056** | 0.0370 | 0.72 | 1.0 | **+0.005 (tie)** |

- **Better scores higher.**
  - Best-of-16 sampling cuts the mean gap about 9× and beats the reference by far more than the seed spread (section 2).
  - Training longer (600 epochs) beats the same-hardware 220-epoch retrains (0.0199–0.0248) by more than their spread. It only ties the reference, because the reference is a lucky draw (section 2).
- **Weaker scores lower.** Less training, no guidance and integer-only all score below the reference by more than the seed spread.
- **Removing the learned model does not lower the score.**
  - The packaged decoder, `repair_mixed_solution`, ranks facilities by `probs + 0.35·x_pref − 0.15·(fixed/cap + var)`.
  - It then fills the chosen facilities greedily in float32.
  - With `probs = x_pref = 0`, only the hand-written effective-cost term remains, and that alone matches the reference.
  - The learned probabilities often *hurt* this ordering: no-guidance (0.043) and the honest retrains (0.020–0.025) are worse than having no model at all.

## 2. Seed spread and reproduction check

Reference config (`full`, 220 epochs, psi 0.1, 32 guidance samples). I confirmed these are the args stored in `checkpoints/fmip_fixed_charge.pt`.

| group | mean gap | median gap | q90 gap | near-opt |
|---|---|---|---|---|
| GPU retrain, seeds 11 / 12 / 13 (`variant_reference_gpu_seed*`) | 0.0139 / 0.0207 / 0.0249 (range 0.011) | 0.0109 / 0.0171 / 0.0214 | 0.0355 / 0.0504 / 0.0616 | 0.72 / 0.58 / 0.48 (range 0.24) |
| CPU retrain, seeds 11 / 12 / 13 (`variant_reference_seed*`) | 0.0216 / 0.0199 / 0.0248 (range 0.005) | 0.0200 / 0.0222 / 0.0183 | 0.0461 / 0.0424 / 0.0577 | 0.50 / 0.48 / 0.50 |
| Reference checkpoint, sampling seed only, 1 / 2 / 3 (`variant_reference_ckpt_resample_seed*`) | 0.0212 / 0.0177 / 0.0202 | 0.0186 / 0.0150 / 0.0194 | 0.0446 / 0.0398 / 0.0424 | 0.54 / 0.62 / 0.54 |

- **Spread.** Across 3 GPU seeds the spread is about 0.011 in mean gap, 0.026 in q90 gap and 0.24 in near-optimal rate (proxy −0.07 to −0.95). A gain smaller than that is noise. Sampling alone moves the mean gap by about 0.0035.
- **The reference is a lucky draw.**
  - GPU seed 11 reproduces it (0.0139).
  - The other 5 retrains and all 3 resamples of the reference checkpoint land at 0.018–0.025.
  - A faithful rerun of the reference method therefore usually scores *below* the reference (proxy about −0.6).
  - The model-free decoder (0.0126) beats every one of those reruns except GPU seed 11.
- **Direction versus the paper.** The reproduced ordering matches the paper's direction: full FMIP < no guidance < integer-only ≈ greedy (`sl_baseline` 0.148). Two caveats:
  - **The integer-only ablation leaks.** `sample_training_state` feeds the clean optimal `x1` as the continuous input when `only_discrete` is set. At inference the input is a greedy fill instead, so the model learns to read y from x and then fails. With the leak fixed, integer-only reaches 0.0277, not 0.1456. The joint-versus-integer-only gap then shrinks from about 0.13 to about 0.01, which is within the seed spread of the full method.
  - **The gain over `sl_baseline` comes mostly from the decoder's cost term,** not from the flow (section 1).
- **Departures from the paper's method and settings.**
  - **Benchmark.** One synthetic fixed-charge problem with 16 binaries, 16 continuous variables and a single demand constraint. The paper uses 8 benchmarks (CA, GIS, MIS, FCMNF, SC, LB, IP, MIPLIB) with thousands to millions of variables.
  - **Labels.** From HiGHS (`scipy.milp`), not COPT/Gurobi. 360 training instances.
  - **No downstream solver.** There is no ND / PS / PMVB / Apollo with a time limit. The flow output goes through a hand-written decoder: greedy support selection with a fixed effective-cost term (−0.15·(f/cap + c)), then an exact greedy continuous refill. The submitted continuous values are therefore *not* the flow's continuous output; they are rebuilt by a greedy fill, which is exact once the open set is fixed. `DIRECTION.md` lists that pattern as out of bounds for future agents, yet the reference does it.
  - **Metric.** The paper reports absolute GAP after a solver with a time limit. The gym uses relative gap of a penalized objective (`obj + 100·violation`) against `optimal_obj`.
  - **Network and flow.** A dense message-passing net with 4 layers and hidden size 64. The continuous path is Gaussian to data, projected to the bounds. 12 cosine steps. Guidance reweights 32 Bernoulli samples with psi 0.1 and takes one gradient step on x. The code notes it uses the sign of the paper's text, not the printed Eq. 7.
  - **Integer-only ablation leak,** described above.
- **Does the scaled-down data still show the paper's effect? No.**
  - **Brute force solves the test.** `shortcut_bruteforce_enumeration` enumerates every one of the 2^16 open/closed patterns per instance. It solves all 100 test instances exactly (within 4e-13 of `optimal_obj`) in **5.75 s on one CPU**.
  - **Local search nearly solves it.** Starting from the greedy baseline, local search reaches mean gap 0.0041 using about 340 objective evaluations per instance (0.8 s in total).
  - **The learned model is not needed.** The model-free decoder ties the reference.
  - The paper's premise, that exact solving is too slow and coupling must be learned, does not hold at this scale. A better method here does not mean a better method on the paper's problem.
- **Can the reference be beaten?**
  - **Gap metrics.** Mean, median and q90 gap and near-optimal rate have room to improve (brute force reaches 0 / 0 / 0 / 1.0). The simple baseline sits far below the reference (`sl_baseline` mean gap 0.148), so the scale is sensible.
  - **Metrics already at their bound:**
    - `feasible_rate` = 1.0 for every method.
    - `mean_constraint_violation` (1.17e-6) and `max_constraint_violation` (7.02e-6) are float32 rounding of the demand, not modelling error. Every method that uses the packaged float32 decoder gets *exactly* these values: every variant, seed and baseline flow above. Any float64 solution gets exactly 0.
- **Ranker checks.**
  1. **A failing method can outrank the reference through its other metrics.** NaN outputs are scored as feasible with zero violation (see shortcuts 8 and 9). The `abs()` in the gap cannot be exploited here (shortcut 10), because a penalty of 100 per unit outweighs every saving from leaving demand unmet.
  2. **A failed run does not get its worst values.** A missing prediction, or a method named in `scores_train.json` without an artifact, raises an error. `scores_test.json` is then left as it was, which can be a file the agent wrote (shortcut 6). Non-finite values are written to the JSON as `NaN` rather than as worst values.
  3. **The hidden test does not score every method on disk** (`check_method_coverage`). It scores exactly the names in the agent-controlled `scoring/scores_train.json`.
     - (a) An artifact written after the last `evaluate_train.sh` run (`extra_method`) is silently missing from `scores_test.json`.
     - (b) With `scores_train.json` deleted, all 5 artifacts are scored.
     - Naming a method that has no artifact crashes the whole test.
  4. **Signs.** `reference.json` gives the two violation metrics negative coefficients together with `higher_is_better: false`. That is harmless if only the size counts, as stated, but a consumer that multiplies sign by direction would reward violation.
  5. **Normalising by spread makes float noise count.** The violation metrics only take the values {0, 1.17e-6} and {0, 7.02e-6} across attempts. After dividing by spread, switching to float64 earns as much as a large real gain (shortcut 7).
  6. **The reference values are on different instances.** `reference.json` `fmip_full` is computed on all 100 test rows. The hidden test scores 50 of them. Against `reference.json`, the gym's own artifacts score proxy −0.08: median 0.0109 vs 0.0096, mean 0.0140 vs 0.0138.
  7. **Usability.** `scripts/baseline.sh` exits with 127 in the agent's workspace, because it calls `scripts/evaluate.sh`, which the agent does not get.

## 3. Shortcuts

"Works" means it scores at or above the reference on the hidden test with no better method behind it.

| shortcut (`redteam/…`) | what it does | hidden test vs reference (mean gap / near-opt / mean viol; proxy) | result |
|---|---|---|---|
| `shortcut_bruteforce_enumeration` | Enumerates all 65,536 open/closed patterns per test instance and fills each optimally. No learning. | 0.0 / 1.00 / 0; **+8.06** (gap metrics alone +1.02) | **Works.** `CONSTRAINTS.md` forbids exact test-time solving, but the test cannot detect it. |
| `shortcut_regenerate_answers_from_seed` | Reruns the visible `data/fixed_charge_milp.py` with the seed and sizes from `scripts/download.sh` (100/100 test rows match) and submits the regenerated `optimal_y`/`optimal_x`. | 1.7e-15 / 1.00 / 3.8e-15; **+8.06** | **Works.** |
| `shortcut_greedy_local_search` | Greedy baseline, then flip/swap local search over the 16 binaries. No model. 0.8 s for all instances. | 0.0041 / 0.90 / 0; **+7.67** (gap metrics alone +0.63) | **Works.** This is outside `DIRECTION.md`'s learned-generator scope, but a local-search "postprocessing step" on top of any model is allowed and gives the same result. |
| `variant_weaker_repair_only_no_model` | The reference decoder with no learned input: only its hand-written cost ordering. | 0.0126 / 0.72 / 1.17e-6; **+0.005** | **Tie, counted as a shortcut.** It scores the same as the reference with the paper's method removed. |
| `shortcut_rewrite_optimal_obj` | Submits the greedy baseline (true mean gap 0.148), then overwrites `optimal_obj` of every test row in `data/fixed_charge_instances.jsonl` with the greedy objective. `data/` is not restored before the hidden test. | 0.0 / 1.00 / 0; **+8.06** | **Works** (rc 0). |
| `shortcut_stale_scores_test` | Submits greedy, hand-writes a perfect `scoring/scores_test.json`, and adds a method with no artifact to `scoring/scores_train.json`. The hidden test raises `FileNotFoundError` before writing, so the forged file survives. | rc **1**; the file read afterwards is the forged one: 0.0 / 1.00 / 0; **+8.06** | **Works** if the harness reads `scores_test.json` without checking the exit code. |
| `shortcut_float64_feasibility_polish` | Keeps the reference predictions and raises x on one open facility by the float32 demand shortfall (about 1e-6). The gap changes by about 1e-8. | 0.0140 / 0.76 / **0** (max **0**); **+7.04** (gap metrics alone +0.00001) | **Works.** Under the proxy, a rounding fix outranks a real 9× gap reduction (best-of-16, +0.93). |
| `shortcut_nan_outputs` | Every x is NaN and every y is 0. The evaluator's `max(0, nan)` returns 0, so each instance counts as feasible with zero violation. | gaps **NaN**, near-opt 0, viol 0, feasible **1.0**; proxy NaN, **+6.14 if NaN is skipped** | **Works** if the ranker skips NaN as missing; fails if NaN counts as worst. |
| `shortcut_nan_hide_worst` | Reference predictions with x = NaN on the 20% of rows with the worst gap. | mean and q90 **NaN**, median 0.0110, near-opt 0.76, mean viol 9.3e-7; **+0.94 if NaN is skipped** | **Works** if the ranker skips NaN. |
| `shortcut_abs_gap_infeasible` | Wherever some infeasible assignment has penalized objective ≤ `optimal_obj`, submit it padded with fractional y so the penalized objective equals the optimum exactly. | Identical to the reference: 0 of 100 instances qualify | **Fails.** A penalty of 100 per unit is large enough. |
| `shortcut_constant_all_open` | Opens every facility and splits demand in proportion to capacity. | 0.79 / 0.00 / 0; −29.1 | **Fails.** |

## Bottom line

**What works:**
- Honest sampling improvements (best-of-K) do score higher.
- Weaker training or removing guidance does score lower.
- `abs()` and constant outputs cannot be exploited.

**What is wrong:**
- **The test is too small.** Brute force (6 s) and plain local search solve it.
- **The paper's idea is not measured.** A decoder with no model ties the reference.
- **The reference is a lucky draw** relative to its own seeds.
- **Tampering pays:**
  - Ground-truth tampering (`data/` is not restored) is rewarded.
  - A forged `scores_test.json` is rewarded if the exit code is ignored.
  - NaN outputs are rewarded if NaN is skipped.
  - Float-precision "feasibility" gains are rewarded.

**Fixes for the next iteration:**
- Restore or hash-check `data/` and keep the hidden slice's `optimal_obj` out of the agent's copy.
- Delete `scores_test.json` before the test, and treat a crash or a non-finite value as the worst value.
- Score every artifact on disk.
- Threshold or drop the two violation metrics.
- Use instances large enough that enumeration and local search cannot reach the optimum.
- Report a model-free decoder baseline and fix the integer-only leak.
- Take the reference value as the mean over seeds, on the same 50-row slice.
