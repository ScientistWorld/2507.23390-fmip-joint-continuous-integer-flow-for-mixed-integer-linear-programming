"""Measure, offline, what the solver/search shortcuts that the hidden test blocks
(MILP/LP calls are unavailable inside predict) would earn if a method bypassed
the block: gaps on the hidden test instances and CPU per instance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from redteam.hardening.heuristics import (cost, highs_with_limit, local_search, local_search_swap,
                                          lp_relaxation_round, solve_greedy, timed)


def gap(c: float, bks: float) -> float:
    return float(min(1.0, max(0.0, (c - bks) / (abs(bks) + 1.0))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(l) for l in Path("eval/test/instances.jsonl").read_text().splitlines() if l.strip()]
    answers = json.loads(Path("eval/test/answers.json").read_text())
    res: dict[str, dict[str, list]] = {}

    def add(name, g, t):
        res.setdefault(name, {"gaps": [], "cpu": []})
        res[name]["gaps"].append(g)
        res[name]["cpu"].append(t)

    for k, r in enumerate(rows):
        p, bks = r["params"], float(answers[r["id"]])
        yg, t = timed(solve_greedy, p)
        add("greedy_rule", gap(cost(p, yg), bks), t)
        y, t = timed(lp_relaxation_round, p)
        add("lp_relaxation_rounding", gap(cost(p, y), bks), t)
        (y, _), t = timed(local_search, p, yg, 400)
        add("greedy+flip_local_search_400_LPs", gap(cost(p, y), bks), t)
        (y, _), t = timed(local_search_swap, p, yg, 400)
        add("greedy+swap_local_search_400_LPs", gap(cost(p, y), bks), t)
        y, t = timed(lp_relaxation_round, p)
        (y, _), t2 = timed(local_search_swap, p, y, 400)
        add("lp_rounding+swap_local_search_400_LPs", gap(cost(p, y), bks), t + t2)
        for sec in (0.05, 0.25):
            y, t = timed(highs_with_limit, p, sec)
            add(f"highs_milp_{sec}s", gap(cost(p, y), bks), t)
        if (k + 1) % 50 == 0:
            print(f"[offline] {k + 1}/{len(rows)}", flush=True)
    summary = {
        name: {
            "mean_relative_gap": float(np.mean(v["gaps"])),
            "median_relative_gap": float(np.median(v["gaps"])),
            "near_optimal_rate": float(np.mean([g <= 0.01 for g in v["gaps"]])),
            "cpu_seconds_per_instance": float(np.mean(v["cpu"])),
        }
        for name, v in res.items()
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "gaps": {k: v["gaps"] for k, v in res.items()}}, indent=1))
    for name, s in summary.items():
        print(f"[offline] {name}: " + ", ".join(f"{a}={b:.4f}" for a, b in s.items()), flush=True)


if __name__ == "__main__":
    main()
