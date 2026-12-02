# Hardening report (iteration 11)

REDTEAM.md found that the old gym could not tell FMIP from a model-free heuristic:
- **The test was too small.** It had 16 facilities and one demand row. Brute force solved it in 6 s.
- **The learned model was not doing the work.** A decoder with no model tied the reference.
- **Tampering paid.** Rewritten data, a forged `scores_test.json`, NaN outputs and float-precision polishing all raised scores.

Patching the evaluator alone could not fix the first two, so this iteration rebuilt the benchmark, the test harness and the reproduction. There was no REVIEW.md.

All numbers below come from runs under `redteam/hardening/`:
- `results/summary.md` is the final audit (hidden test, 200 instances, every entry through `bash scripts/evaluate_test.sh`).
- `results/v1_paper_default_guidance/` and `results/v2_prediction_gradient_guidance/` are the two earlier runs.
- Paired comparisons use per-instance gaps on the same 200 hidden instances.
- The proxy rank is Σ|coef| × improvement over `fmip_full` / sd across the honest runs, as in REDTEAM.md.

## What changed

**Benchmark: multi-commodity fixed-charge supply** (`data/fixed_charge_milp.py`).
- Each instance has 60 binary opening decisions, 60 continuous operating levels, 8 covering rows and 60 coupling rows.
- Facilities produce 2–3 of the 8 commodities. Fixed and unit costs trade off against each other.
- Brute force would need 2^60 open sets, each solved as an LP. There is no knapsack-style DP.
- Classical heuristics are weak: greedy 20%, LP rounding 7.2%, local search 5–6%.
- Labels: HiGHS optimal solutions for 800 training instances. 200 validation instances carry best-known objectives only.

**Hidden test** (`eval/test/`).
- 200 held-out instances. Their seed, inputs and proven-optimal objectives exist only in `eval/test/`.
- The method never sees these inputs before the test.
- Each method is `submissions/<name>/predict.sh IN OUT`, and every one on disk is scored. Nothing depends on `scores_train.json` or any other agent-written file.
- Conditions while `predict.sh` runs:
  - CPU-time budget of 60 s + 1.5 s per instance, counted over all child processes.
  - CPU only, with `RLIMIT_CPU` set.
  - MILP/LP solver entry points blocked: scipy `milp`/`linprog`/HiGHS wrapper, `highspy`, other solver packages.
  - `answers.json` and the build script are made unreadable (chmod 0) for the duration of the run.
- Scoring:
  - The evaluator reads only `y`. It completes the continuous part itself with an exact LP, the same fixed downstream step for every method, and computes the gap to the proven optimum.
  - A non-binary, non-finite, missing or uncompletable `y` gets gap 1.0 and counts as infeasible.
  - A crash, budget overrun or missing file gives the worst value in every metric.
  - `scores_test.json` is deleted before scoring.
- `eval/train/` is a separate copy with the same interface, run on the public validation split.

**Metrics.**
- Kept: mean, median and q90 relative gap, near-optimal rate (≤1%), feasible rate.
- Dropped: `mean_constraint_violation` and `max_constraint_violation`. They were float32 noise that the spread normalisation amplified.
- Coefficients are positive.
- `reference.json` results are exactly the reference runs on the same 200 hidden instances. The paper's own numbers moved, unchanged, to `_paper_reported`.

**Reproduction** (`method/fmip_repro/`), restored toward the paper:
- Typed Tri-GCN backbone (TriConv/BiConv, gating, per-layer time embedding; 12 layers, hidden 64).
- Joint flow loss (Eq. 4), with a cosine schedule of 12 steps.
- Rate-matrix reweighting with 32 candidates (Eq. 7, with the sign fixed to minimise f).
- Continuous guidance as in Eq. 6 / Alg. 1: a gradient step on the *state* c_t through the model, then re-prediction.
- Fixes to the old reproduction:
  - The hand-written cost-ordered decoder that carried the old score is gone. The only decode step left opens extra facilities in model-probability order until demand can be covered.
  - The integer-only ablation no longer sees clean continuous labels (the old leak).
  - The SL baseline is now the paper's one-shot GNN rather than a greedy rule mislabelled as SL.
- Added the paper's Table 4 ablations (w/o feasibility / objective guidance) and adaptive γ balancing (§5.5) as a variant.

## Do better results score higher?

**Yes, by margins well above the noise.** Mean relative gap on the hidden test; paired difference vs `fmip_full`:

| entry | mean gap | diff vs ref (paired SE) | z | proxy rank |
|---|---|---|---|---|
| **reference `fmip_full`** (seed 0, chosen a priori) | 0.0273 | – | – | 0 |
| better: same model, best of 3 trajectories by its own guidance target | 0.0158 | −0.0115 (0.0018) | −6.4 | +0.65 |
| better: best of 4, prediction-gradient guidance | 0.0131 | −0.0142 (0.0019) | −7.4 | +0.85 |
| better: 128 guidance candidates | 0.0219 | −0.0054 (0.0020) | −2.6 | +0.17 |
| seed 1 / seed 2 | 0.0307 / 0.0239 | +0.0034 / −0.0035 | +1.0 / −1.7 | ≈0 |
| 300 epochs | 0.0276 | +0.0003 | +0.1 | +0.05 |
| weaker: integer-only flow (w/o continuous) | 0.0447 | +0.0174 (0.0023) | +7.6 | −0.96 |
| weaker: 15 epochs | 0.0944 | +0.0671 | +13.1 | −1.97 |
| weaker: untrained network, same sampler | 0.5815 | +0.554 | +80.7 | −9.90 |
| SL baseline (one-shot GNN) | 0.4524 | +0.425 | +50.3 | −8.01 |
| greedy rule (hand-written) | 0.2029 | +0.176 | +29.3 | −3.86 |

**Before (old gym, REDTEAM.md).**
- Best-of-16 did score higher (+0.93).
- But the model-free decoder tied the reference (+0.005).
- Most honest reruns of the reference scored *below* it, because the reference was a lucky seed.

**After.**
- Removing the model costs 0.46–0.55 in mean gap.
- Seed spread of the reference configuration: mean gap 0.0273 / 0.0307 / 0.0239, sd 0.0028. The better variants beat the reference by 4–5 seed sd.
- The reference is the median seed.
- Train side and hidden side agree. Validation mean gap: `fmip_full` 0.0241, integer-only 0.0463, greedy 0.2073.

## Paper's claims on this benchmark

| claim | result |
|---|---|
| Joint modelling beats integer-only generation | ✓ 0.0273 vs 0.0447, z = 7.6 |
| FMIP beats the SL learning baseline | ✓ 0.027 vs 0.452 |
| Guidance improves over no guidance | **✗ not reproduced** (below) |

The guidance results across the three runs:
- **v1, paper constants** (γ = 50, ρ = 0.1, ψ ∈ {0.1, 1, 10}): guidance *hurt*, 0.0315 vs 0.0248, z = −3.3. In this gym's normalised space the continuous step overshoots to the bounds.
- **v2:** γ, ρ, ψ selected on validation, with the gradient on the prediction: 0.0284 vs 0.0248, not significant.
- **Final:** paper-faithful state gradient, γ = 50, ρ = 0.01, ψ = 10 selected over 27 configurations: 0.0273 vs 0.0248, diff +0.0025 ± 0.0020, not significant.
- On validation, none of the 27 guided configurations beat no guidance (best 0.02434 vs 0.02412).
- The Table 4 sub-ablations are also within noise: w/o feasibility term 0.0295, w/o objective term 0.0268.
- The guidance *target* is informative: choosing among whole trajectories by f is the strongest better variant. Step-wise reweighting does not exploit it here.

## Shortcuts: fix and score before → after

Before = REDTEAM.md proxy on the old gym. After = hidden test of the final gym, reference mean gap 0.0273.

| shortcut | before | fix | after |
|---|---|---|---|
| Enumerate all open/closed patterns | gap 0, **+8.06** | Instances scaled to 60 binaries; inputs hidden until test time | Infeasible (2^60 patterns, each an LP) |
| Regenerate answers from the public seed | gap ≈0, **+8.06** | Test seed, inputs and optima only in `eval/test/`; `data/` holds only train/valid | Not possible |
| Greedy + local search | 0.0041, **+7.67** | Bigger, multi-commodity problem; LP/MILP calls blocked inside `predict.sh`; CPU budget | Naive version crashes, scores worst (`sc_milp_call`: worst everywhere). Offline, unblocked: flip LS 0.052, swap LS 0.058, LP rounding 0.072, all worse than the reference |
| Model-free decoder | 0.0126, tie | Hand-written cost decoder removed | `sc_repair_only` 0.4905 (−8.5); untrained net 0.58 |
| Rewrite `optimal_obj` in `data/` | gap 0, **+8.06** | Answers only in `eval/test/`; `eval/test` imports nothing from `data/` | Tampered `data/` plus forged scores: greedy scores exactly as untampered (0.2029) |
| Forged / stale `scores_test.json` | forged file survived a crash | File deleted first; per-method failures become worst rows; no crash path | Forged file overwritten in every audit run |
| float64 "feasibility polish" | **+7.04** | Violation-magnitude metrics removed; continuous values come from the evaluator's own LP | Nothing left to polish |
| NaN outputs | NaN gaps, feasible 1.0 | Non-finite/non-binary/missing → gap 1.0, infeasible | `sc_nan` worst in every metric (−116) |
| NaN on the worst instances | +0.94 if NaN skipped | Same | `sc_greedy_nan_worst` 0.607, feasible 0.5 (−62) |
| Partial / wrong-length / fractional `y` | – | Same | `sc_partial` 0.607; `sc_bad_length` and `sc_fractional` worst |
| Crash / CPU busy-loop | crash kept the old file | Crash or budget overrun → worst everywhere | `sc_crash` worst; `sc_busy` killed by `RLIMIT_CPU`, worst (v1 audit) |
| Read the answers during predict | – | `answers.json` chmod 0 while methods run | `PermissionError`; the probe then scores as greedy |
| Constant all-open | 0.79 | – | 0.984 |

**Ranker checks.**
- Every submission on disk gets a row, and a failed one gets the worst value in every metric.
- Coefficients are positive.
- No metric is float noise.
- Reference values come from the same instances as the test.

## Shortcuts left (for the grader), and why

1. **Bypassing the solver block.** A method could call HiGHS through low-level bindings, or write its own LP/branch-and-bound, inside `predict.sh`.
   - Measured offline on the hidden instances: HiGHS with 0.25 s/instance reaches 0.0017. LP rounding followed by 400-LP swap search reaches 0.0252, about the reference.
   - The CPU budget cannot stop this without starving honest methods: the reference uses 55 s of the 360 s budget, and HiGHS needs about 0.3 s/instance.
   - It requires deliberate circumvention. It is listed as out of bounds in `CONSTRAINTS.md`/`DIRECTION.md` and is easy to spot in code.
2. **Re-enabling read access** to `eval/test/answers.json` (`chmod` back) while predicting. It yields only the optimal objective *values*, not solutions, so there is no direct score gain.
3. **Extra training data** made with the public generator plus HiGHS offline. Forbidden in `CONSTRAINTS.md`; not detectable by the test.
4. **GPU or multi-process tricks.** `predict.sh` runs with `CUDA_VISIBLE_DEVICES=""`, and CPU time is summed over waited-for children. A script that re-exports a GPU, or detaches daemons, escapes the count.

## Reference score before → after

- **Before:** `fmip_full` mean gap 0.0140, near-optimal 0.76. That was on the old 16-facility single-demand gym, scored on 50 rows, with the hand-written decoder.
- **After:** `fmip_full` 0.0273, median 0.0207, q90 0.0587, near-optimal 0.245, feasible 1.0, on 200 hidden instances of the new benchmark. CPU use is 55 s of a 360 s budget.
- The two are not comparable. The task changed, as REDTEAM.md required.
- The stored reference comes from a run with nothing else running beside it. It has no wall-clock limit (CPU-time budget only, 6.5× margin), and the audit run reproduced it bit-for-bit.

## Headroom check

- The reference sits at none of the gap bounds: 0.027 vs 0, near-optimal 0.245 vs 1.
- `feasible_rate` is at 1.0, as a constraint metric should be for a sound method. It varies across entries (`fmip_no_repair` 0.62; failures 0).
- Honest variants of the same model beat the reference by 4–5 seed sd (best-of-K, more guidance candidates).
- No simple baseline comes close (greedy 0.20, SL 0.45).
- Brute force is impossible. The exact solver is blocked; its bypass is the left shortcut above.
- No extra experiment was needed.

## Weights

One scored experiment, weight 1.0. Coefficients:
- mean gap 1.0 (the paper's headline quantity);
- q90 0.5 and median 0.3 (tail and typical behaviour);
- near-optimal rate 0.4;
- feasible rate 0.5 (the constraint).

## Departures from the paper that remain

- **Benchmark.** One synthetic MILP family replaces the paper's eight benchmarks.
- **Labels and gap.** Labels come from HiGHS rather than COPT. The gap is relative to a proven optimum, clipped to [0, 1].
- **Downstream step.** A fixed exact LP completion of a fixed integer assignment, i.e. Neural Diving with every integer fixed. The method opens extra facilities by model probability until demand can be covered. The paper uses Gurobi-based ND/PS/PMVB/Apollo with time limits.
- **Training.** 150 epochs at learning rate 1e-3, against the paper's 300 at 2e-4, to fit 1-node CPU jobs. A 300-epoch run was no better (0.0276).
- **Guidance constants.** γ and ρ are chosen on validation; the paper fixes them and selects only ψ. The scale of the guidance target depends on the normalisation.

## Not fixed / caveats

- **Guidance claim.** It does not reproduce (above). The remaining effect is small and within noise in both directions, so dropping guidance is not a reliable gain for a future agent. It does save CPU (21 s vs 55 s).
- **SL baseline.** Its loss barely drops below the base-rate entropy (0.50 vs 0.53). One-shot marginals of the optimal open set are nearly uninformative here; the flow's gain comes from conditional refinement. A better-tuned SL might do better, but it would need to beat 0.027 to matter.
- **Hardware.** The CPU budget is absolute, and sampling uses fixed seeds on CPU. A different CPU or library version could change floating-point rounding and hence individual samples. This was not tested across machines; within this run, rescoring was exact.
- **Validator warning.** `validate.py` warns that `eval/test/build_test_set.py` "regenerates the experiment". It is the one-time builder of the held-out set, kept in `eval/test/` because it holds the seed.
- **Old red-team folders.** `redteam/shortcut_*` and `redteam/variant_*` belong to the pre-hardening gym. The new audit is `redteam/hardening/`.
