"""Scaled reproduction of FMIP on the fixed-charge MILP benchmark."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.fixed_charge_milp import load_instances


class FMIPNet(nn.Module):
    def __init__(self, n_facilities: int, hidden_dim: int = 64, layers: int = 4):
        super().__init__()
        self.n = n_facilities
        self.var_in = nn.Linear(8, hidden_dim)
        self.con_in = nn.Linear(3, hidden_dim)
        self.var_layers = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(layers)])
        self.con_layers = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(layers)])
        self.y_head = nn.Linear(hidden_dim, 2)
        self.x_head = nn.Linear(hidden_dim, 1)

    def forward(self, features: dict[str, torch.Tensor], y_t: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        bsz, n = y_t.shape
        t_var = t.view(bsz, 1, 1).expand(-1, n, 1)
        static = torch.stack(
            [
                features["fixed"],
                features["variable"],
                features["capacity"],
                features["demand"].view(bsz, 1).expand(-1, n) / (features["capacity"].sum(1, keepdim=True) + 1e-6),
                y_t,
                x_t / (features["capacity"] + 1e-6),
                t_var.squeeze(-1),
                torch.ones_like(y_t),
            ],
            dim=-1,
        )
        var_h = torch.relu(self.var_in(static))
        con_raw = torch.stack(
            [
                features["demand"] / (features["capacity"].sum(1) + 1e-6),
                (x_t.sum(1) - features["demand"]) / (features["capacity"].sum(1) + 1e-6),
                t,
            ],
            dim=-1,
        ).unsqueeze(1)
        con_h = torch.relu(self.con_in(con_raw))
        for v_layer, c_layer in zip(self.var_layers, self.con_layers):
            con_msg = var_h.mean(dim=1, keepdim=True)
            con_h = con_h + torch.relu(c_layer(torch.cat([con_h, con_msg], dim=-1)))
            var_msg = con_h.expand(-1, n, -1)
            var_h = var_h + torch.relu(v_layer(torch.cat([var_h, var_msg], dim=-1)))
        y_logits = self.y_head(var_h)
        x_pred = self.x_head(var_h).squeeze(-1) * features["capacity"]
        return y_logits, torch.clamp(x_pred, 0.0, features["capacity"])


def tensorize(instances: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    def arr(key):
        return torch.tensor([i[key] for i in instances], dtype=torch.float32, device=device)

    return {
        "capacity": arr("capacity"),
        "fixed": arr("fixed_cost"),
        "variable": arr("variable_cost"),
        "demand": torch.tensor([i["demand"] for i in instances], dtype=torch.float32, device=device),
        "y": arr("optimal_y"),
        "x": arr("optimal_x"),
    }


def batch_iter(data: dict[str, torch.Tensor], batch_size: int, shuffle: bool = True):
    n = data["y"].shape[0]
    order = torch.randperm(n, device=data["y"].device) if shuffle else torch.arange(n, device=data["y"].device)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield {k: v[idx] for k, v in data.items()}


def sample_training_state(batch: dict[str, torch.Tensor], only_discrete: bool):
    y1 = batch["y"]
    x1 = batch["x"]
    bsz, n = y1.shape
    t = torch.rand(bsz, device=y1.device) * 0.98 + 0.01
    random_y = torch.randint(0, 2, y1.shape, device=y1.device).float()
    keep = (torch.rand(y1.shape, device=y1.device) < t.view(-1, 1)).float()
    y_t = keep * y1 + (1 - keep) * random_y
    noise = torch.rand_like(x1) * batch["capacity"]
    x_t = x1 if only_discrete else t.view(-1, 1) * x1 + (1 - t.view(-1, 1)) * noise
    return y_t, x_t, t


def target_value(features: dict[str, torch.Tensor], y: torch.Tensor, x: torch.Tensor, gamma: float):
    cap = features["capacity"]
    y = torch.clamp(y, 0.0, 1.0)
    x = torch.clamp(x, 0.0, cap)
    obj = (features["fixed"] * y + features["variable"] * x).sum(dim=1)
    demand_v = torch.relu(features["demand"] - x.sum(dim=1))
    cap_v = torch.relu(x - cap * y).sum(dim=1)
    return obj + gamma * (demand_v.square() + cap_v.square())


def train(args) -> FMIPNet:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = tensorize(load_instances(args.data, "train"), device)
    n = train_data["y"].shape[1]
    model = FMIPNet(n, hidden_dim=args.hidden_dim, layers=args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    for epoch in range(args.epochs):
        model.train()
        for batch in batch_iter(train_data, args.batch_size, shuffle=True):
            y_t, x_t, t = sample_training_state(batch, args.variant == "integer_only")
            y_logits, x_pred = model(batch, y_t, x_t, t)
            ce = F.cross_entropy(y_logits.reshape(-1, 2), batch["y"].long().reshape(-1))
            if args.variant == "integer_only":
                loss = ce
            else:
                mse = ((x_pred - batch["x"]).square() / (1.0 - t.view(-1, 1) + 1e-3)).mean()
                loss = ce + args.c_weight * mse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_facilities": n, "args": vars(args)}, args.checkpoint)
    return model


def cosine_times(steps: int, device: torch.device):
    s = torch.linspace(0, 1, steps + 1, device=device)
    return 1.0 - torch.cos(s * math.pi / 2.0)


def sample_model(model: FMIPNet, instances: list[dict], args) -> list[dict]:
    device = next(model.parameters()).device
    data = tensorize(instances, device)
    bsz, n = data["y"].shape
    y_t = torch.randint(0, 2, (bsz, n), device=device).float()
    x_t = torch.rand((bsz, n), device=device) * data["capacity"]
    times = cosine_times(args.inference_steps, device)
    for k in range(args.inference_steps):
        t0 = times[k].expand(bsz)
        t1 = times[k + 1].expand(bsz)
        dt = (t1 - t0).view(-1, 1)
        logits, x_pred = model(data, y_t, x_t, t0)
        probs = torch.softmax(logits, dim=-1)[..., 1]

        if args.variant != "no_guidance":
            # The paper's text says to minimize the guidance objective; the
            # printed Eq. 7 has the opposite sign. We use exp(-f / psi).
            samples = torch.bernoulli(probs.unsqueeze(0).expand(args.discrete_samples, -1, -1))
            x_rep = x_pred.unsqueeze(0).expand(args.discrete_samples, -1, -1).reshape(-1, n)
            sample_flat = samples.reshape(-1, n)
            features_rep = {key: val.repeat(args.discrete_samples, 1) if val.ndim == 2 else val.repeat(args.discrete_samples) for key, val in data.items() if key not in {"y", "x"}}
            score = target_value(features_rep, sample_flat, x_rep, args.gamma).view(args.discrete_samples, bsz)
            weights = torch.softmax(-score / args.psi, dim=0).unsqueeze(-1)
            probs = (weights * samples).sum(dim=0)

            x_guided = x_pred.detach().clone().requires_grad_(True)
            y_soft = probs.detach()
            f = target_value(data, y_soft, x_guided, args.gamma).sum()
            grad = torch.autograd.grad(f, x_guided)[0]
            x_pred = torch.clamp(x_pred - args.rho * grad, 0.0, data["capacity"])

        y_t = torch.bernoulli((1 - dt) * y_t + dt * probs).float()
        if args.variant == "integer_only":
            x_t = greedy_continuous_fill(data, y_t)
        else:
            velocity = (x_pred - x_t) / (1.0 - t0.view(-1, 1) + 1e-3)
            x_t = torch.clamp(x_t + dt * velocity, 0.0, data["capacity"])
    if args.variant == "integer_only":
        x_t = greedy_continuous_fill(data, y_t)
    return [
        {"id": inst["id"], "y": y_t[i].detach().cpu().numpy().round().tolist(), "x": x_t[i].detach().cpu().numpy().tolist()}
        for i, inst in enumerate(instances)
    ]


def greedy_continuous_fill(data: dict[str, torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    x = torch.zeros_like(y)
    order = torch.argsort(data["variable"], dim=1)
    for b in range(y.shape[0]):
        remaining = data["demand"][b].clone()
        for j in order[b]:
            jj = int(j.item())
            if y[b, jj] < 0.5:
                continue
            take = torch.minimum(remaining, data["capacity"][b, jj])
            x[b, jj] = torch.clamp(take, min=0.0)
            remaining = remaining - take
            if remaining <= 0:
                break
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--checkpoint", default="checkpoints/fmip_fixed_charge.pt")
    parser.add_argument("--output", default="outputs/fmip_predictions.jsonl")
    parser.add_argument("--variant", choices=["full", "no_guidance", "integer_only"], default="full")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--c-weight", type=float, default=0.05)
    parser.add_argument("--inference-steps", type=int, default=12)
    parser.add_argument("--discrete-samples", type=int, default=16)
    parser.add_argument("--gamma", type=float, default=50.0)
    parser.add_argument("--rho", type=float, default=0.1)
    parser.add_argument("--psi", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    model = train(args)
    model.eval()
    predictions = sample_model(model, load_instances(args.data, "test"), args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")


if __name__ == "__main__":
    main()
