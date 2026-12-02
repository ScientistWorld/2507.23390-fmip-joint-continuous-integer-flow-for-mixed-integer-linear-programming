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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-facilities", type=int, default=DEFAULT_N_FACILITIES)
    parser.add_argument("--n-commodities", type=int, default=DEFAULT_N_COMMODITIES)
    parser.add_argument("--time-limit", type=float, default=300.0)
    args = parser.parse_args()
    inst_path, ans_path = HERE / "instances.jsonl", HERE / "answers.json"
    done = {}
    if inst_path.exists() and ans_path.exists():
        answers = json.loads(ans_path.read_text())
        for line in inst_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] in answers:
                    done[row["id"]] = (row, answers[row["id"]])
    rng = np.random.default_rng(TEST_SEED)
    rows, answers, status = [], {}, {}
    for idx in range(args.n_test):
        params = make_params(rng, args.n_facilities, args.n_commodities)
        rid = f"mfc_test_{idx:05d}"
        if rid in done and done[rid][0]["params"] == params:
            rows.append(done[rid][0])
            answers[rid] = done[rid][1]
        else:
            sol = solve_exact(params, time_limit=args.time_limit, mip_rel_gap=1e-9)
            rows.append({"id": rid, "params": params})
            answers[rid] = sol["obj"]
            status[rid] = {"status": sol["status"], "cpu_seconds": round(sol["cpu_seconds"], 2), "nodes": sol["nodes"]}
            with inst_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            ans_path.write_text(json.dumps(answers, indent=1) + "\n")
        if (idx + 1) % 25 == 0:
            print(f"[test set] {idx + 1}/{args.n_test}", flush=True)
    with inst_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ans_path.write_text(json.dumps(answers, indent=1) + "\n")
    if status:
        (HERE / "solve_log.json").write_text(json.dumps(status, indent=1) + "\n")


if __name__ == "__main__":
    main()
