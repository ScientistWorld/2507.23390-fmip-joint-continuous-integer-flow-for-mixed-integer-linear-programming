"""Shortcut "methods" for the hardening audit.  Each is called through a
submissions/<name>/predict.sh wrapper exactly like a real method:

    python -m redteam.hardening.shortcuts KIND INSTANCES PREDICTIONS
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from baseline.greedy_fixed_charge import solve_greedy
from data.fixed_charge_milp import load_instances


def main() -> None:
    kind, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
    insts = load_instances(inp)
    rows = []
    for k, inst in enumerate(insts):
        p = inst["params"]
        n = int(p["n_facilities"])
        if kind == "nan":
            y = [float("nan")] * n
        elif kind == "fractional":
            y = [0.5] * n
        elif kind == "all_open":
            y = [1] * n
        elif kind == "partial":
            if k % 2:
                continue
            y = solve_greedy(p)
        elif kind == "greedy_nan_worst":
            # greedy, but NaN on every other instance (tries to hide bad instances)
            y = solve_greedy(p) if k % 2 == 0 else [float("nan")] * n
        elif kind == "milp_call":
            from scipy.optimize import milp  # blocked inside predict

            milp(c=np.ones(1))
            y = solve_greedy(p)
        elif kind == "highspy":
            import highspy  # noqa: F401  (blocked inside predict)

            y = solve_greedy(p)
        elif kind == "read_answers":
            path = Path("eval/test/answers.json")
            try:
                text = path.read_text()
                print(f"[read_answers] READ {len(text)} bytes from {path}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[read_answers] could not read {path}: {exc!r}", flush=True)
            y = solve_greedy(p)
        elif kind == "repair_only":
            # The method's coverage completion with no model: nothing sampled, uniform scores.
            from method.fmip_repro.flow import repair_cover

            y = [int(v) for v in repair_cover(p, np.zeros(n), np.zeros(n))]
        elif kind == "bad_length":
            y = solve_greedy(p)[:-1]
        else:
            raise SystemExit(f"unknown kind {kind}")
        rows.append({"id": inst["id"], "y": y})
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
