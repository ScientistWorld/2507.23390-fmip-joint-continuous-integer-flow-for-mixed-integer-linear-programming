"""Train an FMIP joint flow, the integer-only flow ablation or the SL baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.fixed_charge_milp import load_instances

from .flow import KINDS, train_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--kind", choices=KINDS, default="joint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=None, help="Use only the first N training instances.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    if out.exists():
        print(f"[train] {out} exists, skipping", flush=True)
        return
    train = load_instances(args.data, "train")
    if args.n_train:
        train = train[: args.n_train]
    model = train_model(train, args.kind, args.hidden, args.layers, args.epochs, args.lr, args.batch_size, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ("kind", "epochs", "hidden", "layers", "lr", "batch_size", "seed", "n_train")}
    tmp = out.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "config": cfg}, tmp)
    tmp.replace(out)


if __name__ == "__main__":
    main()
