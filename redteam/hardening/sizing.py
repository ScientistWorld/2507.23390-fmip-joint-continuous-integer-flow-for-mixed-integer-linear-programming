"""Smoke-job sizing study: exact-solve cost and how far cheap heuristics get, per instance size."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from data.fixed_charge_milp import make_params, solve_exact

from redteam.hardening.heuristics import (cost, highs_with_limit, local_search, local_search_swap,
                                          lp_relaxation_round, solve_greedy, timed)


def gap(c: float, bks: float) -> float:
    return float(min(1.0, max(0.0, (c - bks) / (abs(bks) + 1.0))))


def sizing(sizes, n_inst, time_limit):
    report = {}
    for n, k in sizes:
        rng = np.random.default_rng(1234 + n)
        rows = []
        for _ in range(n_inst):
            p = make_params(rng, n, k)
            sol = solve_exact(p, time_limit=time_limit, mip_rel_gap=1e-9)
            bks = sol["obj"]
            row = {"exact_cpu": sol["cpu_seconds"], "exact_status": sol["status"], "nodes": sol["nodes"],
                   "n_open_opt": int(sum(sol["y"]))}
            yg = solve_greedy(p)
            row["greedy_gap"] = gap(cost(p, yg), bks)
            ylp, t = timed(lp_relaxation_round, p)
            row["lp_round_gap"], row["lp_round_cpu"] = gap(cost(p, ylp), bks), t
            for ev in (60, 150, 400):
                (yl, used), t = timed(local_search, p, yg, ev)
                row[f"ls_flip_{ev}_gap"], row[f"ls_flip_{ev}_cpu"] = gap(cost(p, yl), bks), t
            (ys, used), t = timed(local_search_swap, p, yg, 400)
            row["ls_swap_400_gap"], row["ls_swap_400_cpu"] = gap(cost(p, ys), bks), t
            for sec in (0.25, 0.5, 2.0):
                yh, t = timed(highs_with_limit, p, sec)
                row[f"highs_{sec}s_gap"], row[f"highs_{sec}s_cpu"] = gap(cost(p, yh), bks), t
            rows.append(row)
            print(f"[sizing n={n} K={k}] " + json.dumps({a: round(b, 4) if isinstance(b, float) else b for a, b in row.items()}), flush=True)
        agg = {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if isinstance(rows[0][key], (int, float))}
        agg["exact_cpu_max"] = float(max(r["exact_cpu"] for r in rows))
        agg["n_limit"] = int(sum(r["exact_status"] != "optimal" for r in rows))
        report[f"n{n}_K{k}"] = agg
        print(f"[sizing summary n={n} K={k}] " + json.dumps({a: round(b, 4) for a, b in agg.items()}), flush=True)
    return report


def micro_benchmark():
    from method.fmip_repro.graph import collate, encode
    from method.fmip_repro.model import FMIPNet
    from method.fmip_repro.flow import sample_batch

    rng = np.random.default_rng(0)
    insts = [{"id": str(i), "params": make_params(rng, 60, 8)} for i in range(64)]
    encs = [encode(i) for i in insts]
    out = {}
    default_threads = torch.get_num_threads()
    for threads in (1, default_threads):
        torch.set_num_threads(threads)
        for hidden, layers in ((64, 12), (64, 8), (32, 12), (64, 6)):
            model = FMIPNet(hidden=hidden, layers=layers)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batch = collate(encs[:32])
            d = torch.randint(0, 2, (batch["n_I"],)).float()
            c = torch.rand(batch["n_C"])
            t0 = time.time()
            for _ in range(3):
                logits, c_hat = model(batch, d, c, torch.rand(32))
                loss = logits.square().mean() + c_hat.square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            train_step = (time.time() - t0) / 3
            big = collate(encs)
            gen = torch.Generator().manual_seed(0)
            t0 = time.process_time()
            sample_batch(model, big, "joint", True, 12, 32, 1.0, 0.1, 50.0, gen)
            infer = (time.process_time() - t0) / 64
            key = f"h{hidden}_L{layers}_threads{torch.get_num_threads()}"
            out[key] = {"train_step_s_per_32": train_step, "infer_cpu_s_per_instance": infer}
            print(f"[bench] {key}: {out[key]}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-inst", type=int, default=6)
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()
    import os
    print(f"cpu_count={os.cpu_count()} sched_affinity={len(os.sched_getaffinity(0))} torch_threads={torch.get_num_threads()}", flush=True)
    report = {"bench": micro_benchmark()}
    report["sizing"] = sizing([(40, 6), (60, 8), (80, 10)], args.n_inst, args.time_limit)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
