"""Select the guidance hyper-parameters on the public validation split.

The paper selects the integer-guidance temperature psi by validation
performance (App. D.4) and treats gamma as the weight that balances the
objective and violation terms (Eq. 5).  The scale of both terms depends on how
an instance is normalised, so here gamma and the continuous step size rho are
selected together with psi.  ``--alphas`` (> 1) evaluates the paper's adaptive
balancing (Sec. 5.5) on top of a base configuration.

Validation gap uses the public LP completion and the stored best-known
objectives of the validation rows.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from data.fixed_charge_milp import complete_continuous, load_instances, objective_value

from .flow import predict
from .predict import load_model


def mean_gap(instances: list[dict], preds: list[dict]) -> float:
    by_id = {p["id"]: p["y"] for p in preds}
    gaps = []
    for inst in instances:
        y = np.asarray(by_id[inst["id"]], dtype=float)
        x = complete_continuous(inst["params"], y)
        if x is None:
            gaps.append(1.0)
            continue
        obj = objective_value(inst["params"], y, x)
        bks = float(inst["best_known_obj"])
        gaps.append(min(1.0, max(0.0, (obj - bks) / (abs(bks) + 1.0))))
    return float(np.mean(gaps))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--gammas", type=float, nargs="+", default=[1.0, 5.0, 50.0])
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    parser.add_argument("--psis", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0])
    parser.add_argument("--cont-guidance", choices=["state", "prediction"], default="state")
    parser.add_argument("--base", default=None, help="Config whose gamma/rho/psi are kept when only --alphas varies.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, cfg = load_model(args.checkpoint)
    valid = load_instances(args.data, "valid")
    if args.base:
        base = json.loads(Path(args.base).read_text())
        grid = [(base["gamma"], base["rho"], base["psi"], a) for a in args.alphas]
    else:
        grid = list(itertools.product(args.gammas, args.rhos, args.psis, args.alphas))
    scores = {}
    nog = mean_gap(valid, predict(model, valid, kind=cfg["kind"], guidance=False))
    print(f"[select_guidance] no guidance: validation mean gap {nog:.5f}", flush=True)
    for gamma, rho, psi, alpha in grid:
        preds = predict(model, valid, kind=cfg["kind"], guidance=True, gamma=gamma, rho=rho, psi=psi, adaptive_alpha=alpha,
                        cont_guidance=args.cont_guidance)
        key = f"gamma={gamma},rho={rho},psi={psi},alpha={alpha}"
        scores[key] = mean_gap(valid, preds)
        print(f"[select_guidance] {key}: validation mean gap {scores[key]:.5f}", flush=True)
    best = min(grid, key=lambda g: scores[f"gamma={g[0]},rho={g[1]},psi={g[2]},alpha={g[3]}"])
    out = {"gamma": best[0], "rho": best[1], "psi": best[2], "adaptive_alpha": best[3], "cont_guidance": args.cont_guidance,
           "validation_mean_gap": scores, "validation_mean_gap_no_guidance": nog}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[select_guidance] selected {best}", flush=True)


if __name__ == "__main__":
    main()
