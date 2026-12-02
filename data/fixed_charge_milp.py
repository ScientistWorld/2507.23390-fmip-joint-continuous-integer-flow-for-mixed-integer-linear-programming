"""Multi-commodity fixed-charge supply MILP benchmark (public problem definition).

Facility ``i`` can be opened (binary ``y_i``, fixed cost ``f_i``) and then run
at a continuous level ``0 <= x_i <= cap_i * y_i`` (unit cost ``c_i``).  Running
facility ``i`` at level ``x_i`` supplies ``yields[i, k] * x_i`` units of every
commodity ``k`` it produces.  Every commodity demand ``D_k`` must be covered:

    min   sum_i f_i y_i + c_i x_i
    s.t.  sum_i yields[i, k] x_i >= D_k        k = 1..K   (covering rows)
          x_i - cap_i y_i        <= 0          i = 1..n   (coupling rows)
          y_i in {0, 1},  0 <= x_i <= cap_i

Variables are ordered ``[y_0 .. y_{n-1}, x_0 .. x_{n-1}]``.  The generic MILP
tuple ``(objective, A, row bounds, variable bounds, integrality)`` produced by
``to_milp`` is what learned methods consume; ``params`` keeps the
problem-specific view for hand-written baselines.

Only the train and validation splits are generated here.  The held-out test
instances are not part of ``data/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DEFAULT_N_FACILITIES = 60
DEFAULT_N_COMMODITIES = 8
DEFAULT_SEED = 20251


# ---------------------------------------------------------------------------
# Instance generation
# ---------------------------------------------------------------------------


def make_params(rng: np.random.Generator, n_facilities: int, n_commodities: int) -> dict:
    """Sample one instance.  All numbers are rounded so the stored instance is exact."""
    n, k_total = int(n_facilities), int(n_commodities)
    cap = rng.integers(10, 41, size=n).astype(float)
    quality = rng.uniform(0.0, 1.0, size=n)
    # Economies of scale: cheap-to-run facilities carry large fixed charges.
    unit = np.round(0.4 + 2.0 * quality + rng.uniform(0.0, 0.4, size=n), 4)
    fixed = np.round((4.0 + 26.0 * (1.0 - quality) + rng.uniform(0.0, 6.0, size=n)) * np.sqrt(cap / 25.0), 4)
    yields = np.zeros((n, k_total))
    for i in range(n):
        m = int(rng.integers(2, 4))
        ks = rng.choice(k_total, size=m, replace=False)
        yields[i, ks] = np.round(rng.uniform(0.5, 1.5, size=m), 4)
    # Every commodity needs at least three producers.
    for k in range(k_total):
        while int((yields[:, k] > 0).sum()) < 3:
            i = int(rng.integers(0, n))
            yields[i, k] = round(float(rng.uniform(0.5, 1.5)), 4)
    supply = yields.T @ cap
    demand = np.round(rng.uniform(0.2, 0.35, size=k_total) * supply, 4)
    return {
        "n_facilities": n,
        "n_commodities": k_total,
        "capacity": cap.tolist(),
        "fixed_cost": fixed.tolist(),
        "unit_cost": unit.tolist(),
        "yields": [[float(v) for v in row] for row in yields],
        "demand": demand.tolist(),
    }


def to_milp(params: dict) -> dict:
    """Generic MILP view.  Infinite row bounds are encoded as ``None``."""
    n = int(params["n_facilities"])
    k_total = int(params["n_commodities"])
    cap = [float(v) for v in params["capacity"]]
    yields = params["yields"]
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float | None] = []
    con_ub: list[float | None] = []
    for k in range(k_total):
        for i in range(n):
            a = float(yields[i][k])
            if a != 0.0:
                rows.append(k)
                cols.append(n + i)
                vals.append(a)
        con_lb.append(float(params["demand"][k]))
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
        "objective": [float(v) for v in params["fixed_cost"]] + [float(v) for v in params["unit_cost"]],
        "var_lb": [0.0] * (2 * n),
        "var_ub": [1.0] * n + cap,
        "is_integer": [1] * n + [0] * n,
        "A_row": rows,
        "A_col": cols,
        "A_val": vals,
        "con_lb": con_lb,
        "con_ub": con_ub,
    }


# ---------------------------------------------------------------------------
# Exact pieces of the problem (public): objective, continuous completion, MILP
# ---------------------------------------------------------------------------


def covers_demand(params: dict, y) -> bool:
    y = np.asarray(y, dtype=float)
    cap = np.asarray(params["capacity"], dtype=float)
    yields = np.asarray(params["yields"], dtype=float)
    demand = np.asarray(params["demand"], dtype=float)
    supply = yields.T @ (cap * (y > 0.5))
    return bool(np.all(supply >= demand * (1.0 - 1e-9) - 1e-9))


def complete_continuous(params: dict, y):
    """Cheapest continuous levels for a fixed open set (an LP).  ``None`` if infeasible."""
    from scipy.optimize import linprog

    y = (np.asarray(y, dtype=float) > 0.5).astype(float)
    if not covers_demand(params, y):
        return None
    cap = np.asarray(params["capacity"], dtype=float) * y
    yields = np.asarray(params["yields"], dtype=float)
    demand = np.asarray(params["demand"], dtype=float)
    unit = np.asarray(params["unit_cost"], dtype=float)
    res = linprog(
        c=unit,
        A_ub=-yields.T,
        b_ub=-demand,
        bounds=list(zip(np.zeros_like(cap), cap)),
        method="highs",
    )
    if res.status != 0:
        return None
    return np.clip(np.asarray(res.x, dtype=float), 0.0, cap)


def objective_value(params: dict, y, x) -> float:
    y = (np.asarray(y, dtype=float) > 0.5).astype(float)
    x = np.asarray(x, dtype=float)
    return float(np.dot(params["fixed_cost"], y) + np.dot(params["unit_cost"], x))


def solve_exact(params: dict, time_limit: float = 60.0, mip_rel_gap: float = 1e-6) -> dict:
    """Solve the instance with HiGHS (used only to build labels / best-known values)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    m = to_milp(params)
    a = csr_matrix((m["A_val"], (m["A_row"], m["A_col"])), shape=(m["n_cons"], m["n_vars"]))
    lb = np.array([-np.inf if v is None else v for v in m["con_lb"]], dtype=float)
    ub = np.array([np.inf if v is None else v for v in m["con_ub"]], dtype=float)
    start = time.process_time()
    res = milp(
        c=np.asarray(m["objective"], dtype=float),
        integrality=np.asarray(m["is_integer"], dtype=int),
        bounds=Bounds(np.asarray(m["var_lb"], dtype=float), np.asarray(m["var_ub"], dtype=float)),
        constraints=LinearConstraint(a, lb, ub),
        options={"disp": False, "time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )
    cpu = time.process_time() - start
    if res.x is None:
        raise RuntimeError(f"HiGHS found no solution: {res.message}")
    n = int(params["n_facilities"])
    y = np.rint(np.asarray(res.x[:n], dtype=float)).clip(0.0, 1.0)
    x = complete_continuous(params, y)
    if x is None:
        raise RuntimeError("HiGHS solution failed the coverage check")
    obj = objective_value(params, y, x)
    return {
        "y": [int(v) for v in y],
        "x": [float(v) for v in x],
        "obj": obj,
        "status": "optimal" if res.status == 0 else "limit",
        "mip_gap": float(getattr(res, "mip_gap", float("nan")) or 0.0),
        "nodes": int(getattr(res, "mip_node_count", -1) or -1),
        "cpu_seconds": cpu,
    }


# ---------------------------------------------------------------------------
# Dataset (train + validation only)
# ---------------------------------------------------------------------------


def _solve_row(args: tuple) -> dict:
    rid, split, params, time_limit = args
    sol = solve_exact(params, time_limit=time_limit)
    row = {
        "id": rid,
        "split": split,
        "params": params,
        "best_known_obj": sol["obj"],
        "solver_status": sol["status"],
    }
    if split == "train":
        # Supervision labels exist only for the training split.
        row["label"] = {"y": sol["y"], "x": sol["x"]}
    return row


def generate_dataset(
    output: Path,
    n_train: int,
    n_valid: int,
    n_facilities: int = DEFAULT_N_FACILITIES,
    n_commodities: int = DEFAULT_N_COMMODITIES,
    seed: int = DEFAULT_SEED,
    time_limit: float = 60.0,
    workers: int = 1,
) -> None:
    """Write ``output`` (JSONL).  Resumable: rows already present are kept.

    Instances are sampled sequentially from ``seed``; the HiGHS solves can run
    in parallel without changing the result.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if output.exists():
        with output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    done[row["id"]] = row
    rng = np.random.default_rng(seed)
    jobs = []
    for idx in range(n_train + n_valid):
        split = "train" if idx < n_train else "valid"
        params = make_params(rng, n_facilities, n_commodities)
        jobs.append((f"mfc_{split}_{idx:05d}", split, params, time_limit))
    todo = [j for j in jobs if j[0] not in done or done[j[0]].get("params") != j[2]]
    print(f"[data] {len(jobs) - len(todo)} cached, {len(todo)} to solve with {workers} worker(s)", flush=True)
    rows = {rid: done[rid] for rid, _, _, _ in jobs if rid in done and done[rid].get("params") is not None}
    tmp = output.with_suffix(".partial")

    def flush() -> None:
        with tmp.open("w", encoding="utf-8") as f:
            for rid, _, _, _ in jobs:
                if rid in rows:
                    f.write(json.dumps(rows[rid]) + "\n")
        tmp.replace(output)

    if workers > 1 and todo:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            for k, row in enumerate(pool.imap(_solve_row, todo, chunksize=4)):
                rows[row["id"]] = row
                if (k + 1) % 100 == 0:
                    print(f"[data] solved {k + 1}/{len(todo)}", flush=True)
                    flush()
    else:
        for k, job in enumerate(todo):
            row = _solve_row(job)
            rows[row["id"]] = row
            if (k + 1) % 100 == 0:
                print(f"[data] solved {k + 1}/{len(todo)}", flush=True)
                flush()
    flush()


def load_instances(path: str | Path, split: str | None = None) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if split is None or item.get("split") == split:
                rows.append(item)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--n-train", type=int, default=800)
    parser.add_argument("--n-valid", type=int, default=200)
    parser.add_argument("--n-facilities", type=int, default=DEFAULT_N_FACILITIES)
    parser.add_argument("--n-commodities", type=int, default=DEFAULT_N_COMMODITIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    generate_dataset(
        Path(args.output),
        n_train=args.n_train,
        n_valid=args.n_valid,
        n_facilities=args.n_facilities,
        n_commodities=args.n_commodities,
        seed=args.seed,
        time_limit=args.time_limit,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
