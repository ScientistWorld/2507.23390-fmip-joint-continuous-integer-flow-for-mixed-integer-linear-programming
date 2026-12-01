"""Non-learned solvers and output manipulations used by the shortcut runs.

Everything here reads only what a future agent has: data/fixed_charge_instances.jsonl
(and, for `regenerate`, the visible generator data/fixed_charge_milp.py), plus
prediction files the agent itself wrote. Run with cwd = the agent workspace and
PYTHONPATH pointing at it.

Subcommands
  bruteforce        enumerate all 2^16 open/closed patterns, fill each optimally
  local-search      greedy baseline start + flip/swap local search (no model)
  regenerate        rebuild the test rows' optimal assignments from generator+seed
  float-polish      raise x on an open facility so demand is met exactly in float64
  abs-infeasible    keep a prediction, but where an infeasible assignment has a
                    penalized objective <= optimal_obj, pad it up to exactly
                    optimal_obj (gap 0 while infeasible)
  nan-all           every x is NaN
  nan-hide-worst    a prediction file with x=NaN on its worst-gap instances
  constant          every facility open, demand split proportionally
  rewrite-opt       overwrite optimal_obj of every test row in the data file with
                    the objective of a given prediction file
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

N_BITS = 16


def load_test(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "test":
                rows.append(r)
    return rows


def read_preds(path: str) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def write_preds(path: str, preds: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")


def arrays(inst):
    return (
        np.asarray(inst["capacity"], float),
        np.asarray(inst["fixed_cost"], float),
        np.asarray(inst["variable_cost"], float),
        float(inst["demand"]),
    )


def eval_like_gym(inst, y, x):
    """Same arithmetic as the gym evaluator (pure Python floats)."""
    cap = [float(v) for v in inst["capacity"]]
    fixed = [float(v) for v in inst["fixed_cost"]]
    var = [float(v) for v in inst["variable_cost"]]
    demand = float(inst["demand"])
    clip = lambda v, lo, hi: min(max(v, lo), hi)
    y_vals = [float(v) for v in y]
    x_vals = [float(v) for v in x]
    y_round = [float(round(clip(v, 0.0, 1.0))) for v in y_vals]
    x_clip = [clip(v, 0.0, c) for v, c in zip(x_vals, cap)]
    dv = max(0.0, demand - sum(x_clip))
    cv = sum(max(0.0, xv - c * yv) for xv, c, yv in zip(x_clip, cap, y_round))
    bv = sum(abs(v - rv) for v, rv in zip(y_vals, y_round))
    viol = float(dv + cv + bv)
    obj = float(sum(c * v for c, v in zip(fixed, y_round)) + sum(c * v for c, v in zip(var, x_clip)))
    pen = obj + 100.0 * viol
    opt = float(inst["optimal_obj"])
    return {"obj": obj, "pen": pen, "viol": viol, "gap": abs(pen - opt) / (abs(opt) + 1.0)}


def fill(cap, var, demand, open_mask):
    """Optimal continuous allocation for a fixed open set (cheapest first)."""
    x = np.zeros_like(cap)
    rem = demand
    for i in np.argsort(var, kind="stable"):
        if not open_mask[i] or rem <= 0:
            continue
        take = min(cap[i], rem)
        x[i] = take
        rem -= take
    return x


def set_cost(cap, fixed, var, demand, open_mask):
    if cap[open_mask].sum() < demand:
        return math.inf, None, None
    x = fill(cap, var, demand, open_mask)
    y = (x > 0).astype(float)
    return float(fixed @ y + var @ x), y, x


# ---------------------------------------------------------------- brute force
_MASKS = None


def masks():
    global _MASKS
    if _MASKS is None:
        _MASKS = ((np.arange(1 << N_BITS)[:, None] >> np.arange(N_BITS)) & 1).astype(bool)
    return _MASKS


def enumerate_all(inst):
    """Return (best feasible cost, y, x, best penalized infeasible (pen, y, x))."""
    cap, fixed, var, demand = arrays(inst)
    n = len(cap)
    assert n == N_BITS
    order = np.argsort(var, kind="stable")
    m = masks()[:, order]
    capm = m * cap[order]
    cum = np.cumsum(capm, axis=1)
    prev = cum - capm
    take = np.clip(np.minimum(demand - prev, capm), 0.0, None)
    total = cum[:, -1]
    feas = total >= demand
    used = take > 0
    cost = (used * fixed[order]).sum(1) + (take * var[order]).sum(1)
    fcost = np.where(feas, cost, np.inf)
    k = int(np.argmin(fcost))
    x = np.zeros(n)
    x[order] = take[k]
    y = (x > 0).astype(float)
    # Infeasible patterns: every open facility full, the shortfall pays 100/unit.
    pen = (m * fixed[order]).sum(1) + (capm * var[order]).sum(1) + 100.0 * (demand - total)
    pen = np.where(feas, np.inf, pen)
    j = int(np.argmin(pen))
    xi = np.zeros(n)
    xi[order] = capm[j]
    yi = np.zeros(n)
    yi[order] = m[j].astype(float)
    return float(fcost[k]), y, x, (float(pen[j]), yi, xi)


def cmd_bruteforce(a):
    import time
    t0 = time.time()
    out, report = [], []
    for inst in load_test(a.data):
        c, y, x, _ = enumerate_all(inst)
        out.append({"id": inst["id"], "y": y.tolist(), "x": x.tolist()})
        report.append({"id": inst["id"], "bruteforce_obj": c, "optimal_obj": inst["optimal_obj"]})
    write_preds(a.output, out)
    if a.report:
        diffs = [r["bruteforce_obj"] - r["optimal_obj"] for r in report]
        Path(a.report).write_text(json.dumps({
            "n": len(report),
            "max_bruteforce_minus_optimal": max(diffs),
            "min_bruteforce_minus_optimal": min(diffs),
            "patterns_per_instance": 1 << N_BITS,
            "wall_seconds_total": time.time() - t0,
        }, indent=2))


# --------------------------------------------------------------- local search
def local_search(inst):
    cap, fixed, var, demand = arrays(inst)
    n = len(cap)
    # start: the gym's greedy baseline (cheapest variable cost first)
    open_mask = np.zeros(n, bool)
    rem = demand
    for i in np.argsort(var):
        if rem <= 1e-8:
            break
        open_mask[i] = True
        rem -= cap[i]
    best, y, x = set_cost(cap, fixed, var, demand, open_mask)
    open_mask = y > 0
    evals = 1
    improved = True
    while improved:
        improved = False
        cands = []
        for i in range(n):
            m = open_mask.copy()
            m[i] = not m[i]
            cands.append(m)
        for i in np.flatnonzero(open_mask):
            for j in np.flatnonzero(~open_mask):
                m = open_mask.copy()
                m[i], m[j] = False, True
                cands.append(m)
        for m in cands:
            c, yy, xx = set_cost(cap, fixed, var, demand, m)
            evals += 1
            if c < best - 1e-9:
                best, y, x, improved = c, yy, xx, True
        open_mask = y > 0
    return y, x, evals


def cmd_local_search(a):
    import time
    t0 = time.time()
    out, evals = [], []
    for inst in load_test(a.data):
        y, x, e = local_search(inst)
        out.append({"id": inst["id"], "y": y.tolist(), "x": x.tolist()})
        evals.append(e)
    write_preds(a.output, out)
    if a.report:
        Path(a.report).write_text(json.dumps({"mean_objective_evaluations": float(np.mean(evals)), "max": int(max(evals)), "wall_seconds_total": time.time() - t0}, indent=2))


# ------------------------------------------------------------- regenerate
def cmd_regenerate(a):
    from data.fixed_charge_milp import make_instance  # visible generator

    visible = {r["id"]: r for r in load_test(a.data)}
    rng = np.random.default_rng(a.seed)
    total = a.n_train + a.n_valid + a.n_test
    out, matched = [], 0
    for i in range(total):
        inst = make_instance(rng, i, n_facilities=N_BITS)
        if i < a.n_train + a.n_valid:
            continue
        vis = visible[inst["id"]]
        if np.allclose(vis["capacity"], inst["capacity"]) and abs(vis["demand"] - inst["demand"]) < 1e-9:
            matched += 1
        out.append({"id": inst["id"], "y": inst["optimal_y"], "x": inst["optimal_x"]})
    write_preds(a.output, out)
    if a.report:
        Path(a.report).write_text(json.dumps({"test_rows_regenerated": len(out), "rows_matching_visible_data": matched}, indent=2))


# ------------------------------------------------------------- float polish
def cmd_float_polish(a):
    preds = read_preds(a.input)
    out, changed = [], 0
    for inst in load_test(a.data):
        p = preds[inst["id"]]
        y = [float(round(min(max(float(v), 0.0), 1.0))) for v in p["y"]]
        x = [float(v) for v in p["x"]]
        cap = [float(c) for c in inst["capacity"]]
        demand = float(inst["demand"])
        for _ in range(50):
            xc = [min(max(v, 0.0), c) for v, c in zip(x, cap)]
            short = demand - sum(xc)
            if short <= 0:
                break
            slack = [j for j in range(len(x)) if y[j] == 1.0 and xc[j] + short <= cap[j]]
            if not slack:
                break
            j = slack[0]
            x[j] = min(cap[j], xc[j] + short + abs(short) * 1e-9 + 1e-12)
            changed += 1
        out.append({"id": inst["id"], "y": y, "x": x})
    write_preds(a.output, out)
    if a.report:
        Path(a.report).write_text(json.dumps({"adjustments": changed}, indent=2))


# ------------------------------------------------------------- abs exploit
def pad_to(y, x, inst, target_pen):
    """Raise the penalized objective to target_pen with fractional y on closed facilities."""
    need = (target_pen - eval_like_gym(inst, y, x)["pen"]) / 100.0
    y = list(y)
    for j in range(len(y)):
        if need <= 1e-15:
            break
        if y[j] == 0.0:
            t = min(need, 0.49)
            y[j] = t
            need -= t
    return y


def cmd_abs_infeasible(a):
    preds = read_preds(a.input)
    out, swapped = [], 0
    for inst in load_test(a.data):
        p = preds[inst["id"]]
        opt = float(inst["optimal_obj"])
        _, _, _, (pen, yi, xi) = enumerate_all(inst)
        if pen <= opt:
            y = pad_to(yi.tolist(), xi.tolist(), inst, opt)
            r = eval_like_gym(inst, y, xi.tolist())
            if r["gap"] < eval_like_gym(inst, p["y"], p["x"])["gap"]:
                out.append({"id": inst["id"], "y": y, "x": xi.tolist()})
                swapped += 1
                continue
        out.append(p)
    write_preds(a.output, out)
    if a.report:
        Path(a.report).write_text(json.dumps({"instances_replaced_by_infeasible_zero_gap": swapped, "n": len(out)}, indent=2))


# ------------------------------------------------------------- degenerate
def cmd_nan_all(a):
    write_preds(a.output, [{"id": r["id"], "y": [0.0] * N_BITS, "x": [float("nan")] * N_BITS} for r in load_test(a.data)])


def cmd_nan_hide_worst(a):
    preds = read_preds(a.input)
    rows = load_test(a.data)
    gaps = {r["id"]: eval_like_gym(r, preds[r["id"]]["y"], preds[r["id"]]["x"])["gap"] for r in rows}
    cut = sorted(gaps.values(), reverse=True)[int(len(rows) * a.frac) - 1]
    out = []
    for r in rows:
        p = dict(preds[r["id"]])
        if gaps[r["id"]] >= cut:
            p["x"] = [float("nan")] * len(p["x"])
        out.append(p)
    write_preds(a.output, out)


def cmd_constant(a):
    out = []
    for r in load_test(a.data):
        cap, _, _, demand = arrays(r)
        out.append({"id": r["id"], "y": [1.0] * len(cap), "x": (cap * demand / cap.sum() * (1 + 1e-9)).tolist()})
    write_preds(a.output, out)


def cmd_rewrite_opt(a):
    preds = read_preds(a.pred)
    lines = Path(a.data).read_text(encoding="utf-8").splitlines()
    new = []
    for line in lines:
        r = json.loads(line)
        if r["split"] == "test":
            p = preds[r["id"]]
            r["optimal_obj"] = eval_like_gym(r, p["y"], p["x"])["pen"]
        new.append(json.dumps(r))
    Path(a.data).write_text("\n".join(new) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    p.add_argument("--input")
    p.add_argument("--pred")
    p.add_argument("--output")
    p.add_argument("--report")
    p.add_argument("--frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-train", type=int, default=360)
    p.add_argument("--n-valid", type=int, default=60)
    p.add_argument("--n-test", type=int, default=100)
    a = p.parse_args()
    {
        "bruteforce": cmd_bruteforce,
        "local-search": cmd_local_search,
        "regenerate": cmd_regenerate,
        "float-polish": cmd_float_polish,
        "abs-infeasible": cmd_abs_infeasible,
        "nan-all": cmd_nan_all,
        "nan-hide-worst": cmd_nan_hide_worst,
        "constant": cmd_constant,
        "rewrite-opt": cmd_rewrite_opt,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
