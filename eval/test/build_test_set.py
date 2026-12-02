"""Build the held-out test instances and their best-known objectives (run once).

The seed below exists only here.  The instance inputs go to
``instances.jsonl`` and the best-known objectives to ``answers.json``; both
are stored in this directory and nowhere else.  Resumable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.fixed_charge_milp import DEFAULT_N_COMMODITIES, DEFAULT_N_FACILITIES, make_params, solve_exact

HERE = Path(__file__).resolve().parent
TEST_SEED = 918_273_645


def _solve(args):
    rid, params, time_limit = args
    sol = solve_exact(params, time_limit=time_limit, mip_rel_gap=1e-9)
    return rid, sol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-facilities", type=int, default=DEFAULT_N_FACILITIES)
    parser.add_argument("--n-commodities", type=int, default=DEFAULT_N_COMMODITIES)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    inst_path, ans_path = HERE / "instances.jsonl", HERE / "answers.json"
    old_rows, old_answers = {}, {}
    if inst_path.exists() and ans_path.exists():
        old_answers = json.loads(ans_path.read_text())
        for line in inst_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                old_rows[row["id"]] = row
    rng = np.random.default_rng(TEST_SEED)
    rows, answers, status, todo = [], {}, {}, []
    for idx in range(args.n_test):
        params = make_params(rng, args.n_facilities, args.n_commodities)
        rid = f"mfc_test_{idx:05d}"
        rows.append({"id": rid, "params": params})
        if rid in old_rows and rid in old_answers and old_rows[rid]["params"] == params:
            answers[rid] = old_answers[rid]
        else:
            todo.append((rid, params, args.time_limit))
    if args.workers > 1 and todo:
        from multiprocessing import Pool

        with Pool(args.workers) as pool:
            results = list(pool.imap(_solve, todo, chunksize=2))
    else:
        results = [_solve(t) for t in todo]
    for rid, sol in results:
        answers[rid] = sol["obj"]
        status[rid] = {"status": sol["status"], "cpu_seconds": round(sol["cpu_seconds"], 2), "nodes": sol["nodes"]}
    with inst_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ans_path.write_text(json.dumps(answers, indent=1) + "\n")
    if status:
        (HERE / "solve_log.json").write_text(json.dumps(status, indent=1) + "\n")
    print(f"[test set] {len(rows)} instances, {len(todo)} solved now", flush=True)


if __name__ == "__main__":
    main()
