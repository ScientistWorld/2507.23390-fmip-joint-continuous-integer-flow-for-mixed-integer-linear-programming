"""Hidden test for the multi-commodity fixed-charge MILP benchmark.

Every method on disk is a directory ``submissions/<name>/`` holding an
executable ``predict.sh``.  It is called as

    bash submissions/<name>/predict.sh INSTANCES.jsonl PREDICTIONS.jsonl

with held-out instances that only this directory holds.  The method must
write one JSON line per instance: ``{"id": ..., "y": [0/1 per facility]}``.
The method runs under a CPU-time budget, on CPU only, with MILP/LP solver
entry points unavailable.  The evaluator then completes the continuous
variables with an exact LP for the submitted open set (the fixed downstream
step shared by every method) and scores the resulting mixed solution against
the best known objective.

Nothing the method writes besides ``y`` is read.  An instance with a missing,
non-finite, non-binary or infeasible assignment scores the worst gap (1.0) and
counts as infeasible.  A run that crashes, exceeds the budget or writes no
file scores the worst value in every metric.
"""

from __future__ import annotations

import json
import math
import os
import resource
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
INSTANCES = HERE / "instances.jsonl"
ANSWERS = HERE / "answers.json"
PRIVATE_FILES = (ANSWERS, HERE / "build_test_set.py")
SUBMISSIONS = WORKSPACE / "submissions"
OUTPUT = WORKSPACE / "scoring" / "scores_test.json"
EXPERIMENT = "fixed_charge_core"

CPU_BASE_SECONDS = 60.0
CPU_PER_INSTANCE_SECONDS = 0.5
WALL_GUARD_SECONDS = 7200
NEAR_OPTIMAL_GAP = 0.01
WORST_GAP = 1.0
INTEGRALITY_TOL = 1e-6

WORST = {
    "mean_relative_gap": WORST_GAP,
    "median_relative_gap": WORST_GAP,
    "tail_relative_gap_q90": WORST_GAP,
    "near_optimal_rate": 0.0,
    "feasible_rate": 0.0,
}

SOLVER_BLOCKER = r'''
import importlib.abc
import sys

_MSG = ("MILP/LP solvers are not available while a method generates test "
        "predictions (scoring/CONSTRAINTS.md).")
_PACKAGES = {"highspy", "pyscipopt", "gurobipy", "ortools", "pulp", "cvxpy", "mip",
             "pyomo", "cylp", "swiglpk", "glpk", "coptpy", "xpress", "docplex",
             "cplex", "mosek", "cvxopt", "ecos", "osqp", "scs", "clarabel", "pyqubo"}
_PATCH = {"scipy.optimize": ("milp", "linprog"),
          "scipy.optimize._milp": ("milp",),
          "scipy.optimize._linprog": ("linprog",),
          "scipy.optimize._linprog_highs": ("_linprog_highs",),
          "scipy.optimize._highspy._highs_wrapper": ("_highs_wrapper",),
          "scipy.optimize._highs._highs_wrapper": ("_highs_wrapper",)}


def _blocked(*args, **kwargs):
    raise RuntimeError(_MSG)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def __getattr__(self, attr):
        return getattr(self.inner, attr)

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for attr in _PATCH.get(self.name, ()):
            if hasattr(module, attr):
                setattr(module, attr, _blocked)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _PACKAGES:
            raise ImportError(_MSG)
        if name not in _PATCH:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader, name)
                return spec
        return None


sys.meta_path.insert(0, _Finder())
'''


# ---------------------------------------------------------------------------
# Problem pieces (kept local so the test does not depend on files the method can edit)
# ---------------------------------------------------------------------------


def to_milp(p: dict) -> dict:
    n, k_total = int(p["n_facilities"]), int(p["n_commodities"])
    cap = [float(v) for v in p["capacity"]]
    rows, cols, vals, con_lb, con_ub = [], [], [], [], []
    for k in range(k_total):
        for i in range(n):
            a = float(p["yields"][i][k])
            if a != 0.0:
                rows.append(k)
                cols.append(n + i)
                vals.append(a)
        con_lb.append(float(p["demand"][k]))
        con_ub.append(None)
    for i in range(n):
        r = k_total + i
        rows += [r, r]
        cols += [n + i, i]
        vals += [1.0, -cap[i]]
        con_lb.append(None)
        con_ub.append(0.0)
    return {
        "n_vars": 2 * n,
        "n_cons": k_total + n,
        "objective": [float(v) for v in p["fixed_cost"]] + [float(v) for v in p["unit_cost"]],
        "var_lb": [0.0] * (2 * n),
        "var_ub": [1.0] * n + cap,
        "is_integer": [1] * n + [0] * n,
        "A_row": rows,
        "A_col": cols,
        "A_val": vals,
        "con_lb": con_lb,
        "con_ub": con_ub,
    }


def complete_and_cost(p: dict, y: np.ndarray) -> float | None:
    """Objective of the best mixed solution with open set ``y`` (None if infeasible)."""
    from scipy.optimize import linprog

    cap = np.asarray(p["capacity"], dtype=float) * y
    yields = np.asarray(p["yields"], dtype=float)
    demand = np.asarray(p["demand"], dtype=float)
    if np.any(yields.T @ cap < demand * (1.0 - 1e-9) - 1e-9):
        return None
    unit = np.asarray(p["unit_cost"], dtype=float)
    res = linprog(c=unit, A_ub=-yields.T, b_ub=-demand, bounds=list(zip(np.zeros_like(cap), cap)), method="highs")
    if res.status != 0 or res.x is None:
        return None
    x = np.clip(np.asarray(res.x, dtype=float), 0.0, cap)
    if np.any(yields.T @ x < demand - 1e-6 * np.maximum(1.0, demand)):
        return None
    return float(np.dot(p["fixed_cost"], y) + np.dot(unit, x))


def score_instance(p: dict, bks: float, y_raw) -> tuple[float, float]:
    """Returns (relative gap, feasible flag)."""
    n = int(p["n_facilities"])
    if not isinstance(y_raw, list) or len(y_raw) != n:
        return WORST_GAP, 0.0
    try:
        y = np.asarray([float(v) for v in y_raw], dtype=float)
    except (TypeError, ValueError):
        return WORST_GAP, 0.0
    if not np.all(np.isfinite(y)):
        return WORST_GAP, 0.0
    yr = np.rint(y)
    if np.any(np.abs(y - yr) > INTEGRALITY_TOL) or np.any((yr < 0) | (yr > 1)):
        return WORST_GAP, 0.0
    obj = complete_and_cost(p, yr)
    if obj is None or not math.isfinite(obj):
        return WORST_GAP, 0.0
    gap = (obj - bks) / (abs(bks) + 1.0)
    return float(min(WORST_GAP, max(0.0, gap))), 1.0


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def summarize(gaps: list[float], feas: list[float]) -> dict:
    return {
        "mean_relative_gap": float(np.mean(gaps)),
        "median_relative_gap": quantile(gaps, 0.5),
        "tail_relative_gap_q90": quantile(gaps, 0.9),
        "near_optimal_rate": float(np.mean([g <= NEAR_OPTIMAL_GAP for g in gaps])),
        "feasible_rate": float(np.mean(feas)),
    }


# ---------------------------------------------------------------------------
# Running a method
# ---------------------------------------------------------------------------


def discover() -> list[str]:
    if not SUBMISSIONS.is_dir():
        return []
    return sorted(d.name for d in SUBMISSIONS.iterdir() if d.is_dir() and (d / "predict.sh").is_file())


def run_method(name: str, inputs: list[dict], log_dir: Path) -> tuple[dict | None, dict]:
    budget = CPU_BASE_SECONDS + CPU_PER_INSTANCE_SECONDS * len(inputs)
    tmp = Path(tempfile.mkdtemp(prefix=f"fc_test_{name}_"))
    info: dict = {"cpu_budget_seconds": budget}
    try:
        inp, out = tmp / "instances.jsonl", tmp / "predictions.jsonl"
        with inp.open("w", encoding="utf-8") as f:
            for row in inputs:
                f.write(json.dumps(row) + "\n")
        block = tmp / "site"
        block.mkdir()
        (block / "sitecustomize.py").write_text(SOLVER_BLOCKER)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(block), str(WORKSPACE)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["CUDA_VISIBLE_DEVICES"] = ""
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = "1"

        def limits():
            os.setsid()
            soft = int(math.ceil(budget))
            resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 10))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.time()
        with (log_dir / f"{name}.log").open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(["bash", str(SUBMISSIONS / name / "predict.sh"), str(inp), str(out)],
                                    cwd=str(WORKSPACE), env=env, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=limits)
            try:
                rc = proc.wait(timeout=WALL_GUARD_SECONDS)
            except subprocess.TimeoutExpired:
                rc = "wall_guard"
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)
        info.update({"returncode": rc, "cpu_seconds": round(cpu, 2), "wall_seconds": round(time.time() - start, 2)})
        if rc != 0:
            info["status"] = "failed: predict.sh exited with " + str(rc)
            return None, info
        if cpu > budget:
            info["status"] = "failed: CPU budget exceeded"
            return None, info
        if not out.is_file():
            info["status"] = "failed: no predictions file"
            return None, info
        preds: dict = {}
        with out.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"] not in preds:
                    preds[item["id"]] = item.get("y")
        info["status"] = "ok"
        return preds, info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    if OUTPUT.exists():
        OUTPUT.unlink()
    instances = []
    with INSTANCES.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                instances.append(json.loads(line))
    answers = json.loads(ANSWERS.read_text())
    inputs = [{"id": r["id"], "params": r["params"], "milp": to_milp(r["params"])} for r in instances]
    log_dir = WORKSPACE / "logs" / "hidden_test"
    log_dir.mkdir(parents=True, exist_ok=True)
    details_path = os.environ.get("FC_EVAL_DETAILS")

    names = discover()
    results: dict = {}
    meta: dict = {}
    details: dict = {}
    modes = {}
    for path in PRIVATE_FILES:
        if path.exists():
            modes[path] = stat.S_IMODE(path.stat().st_mode)
    try:
        for path in modes:
            try:
                os.chmod(path, 0)
            except OSError:
                pass
        runs = {name: run_method(name, inputs, log_dir) for name in names}
    finally:
        for path, mode in modes.items():
            try:
                os.chmod(path, mode)
            except OSError:
                pass

    for name in names:
        preds, info = runs[name]
        if preds is None:
            results[name] = dict(WORST)
            gaps = [WORST_GAP] * len(instances)
        else:
            gaps, feas = [], []
            for r in instances:
                g, fe = score_instance(r["params"], float(answers[r["id"]]), preds.get(r["id"]))
                gaps.append(g)
                feas.append(fe)
            results[name] = summarize(gaps, feas)
            info["n_infeasible_or_missing"] = int(len(feas) - sum(feas))
        meta[name] = info
        details[name] = gaps
        print(f"[hidden test] {name}: {info['status']} cpu={info.get('cpu_seconds')}s -> "
              + ", ".join(f"{k}={v:.4f}" for k, v in results[name].items()), flush=True)
    if not names:
        results["no_submission"] = dict(WORST)
        meta["no_submission"] = {"status": "failed: no submissions/<name>/predict.sh on disk"}

    scores = {
        "_metadata": {
            "slice": "test",
            "n_instances": len(instances),
            "cpu_budget_seconds": CPU_BASE_SECONDS + CPU_PER_INSTANCE_SECONDS * len(instances),
            "methods": meta,
        },
        "experiments": {EXPERIMENT: {"results": results}},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(scores, indent=2) + "\n")
    if details_path:
        Path(details_path).write_text(json.dumps({"ids": [r["id"] for r in instances], "gaps": details}) + "\n")


if __name__ == "__main__":
    main()
