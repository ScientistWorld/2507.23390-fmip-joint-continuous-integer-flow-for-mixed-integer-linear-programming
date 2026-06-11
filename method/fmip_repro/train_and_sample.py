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


def project_bounds(x: torch.Tensor, lower: torch.Tensor | float, upper: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(lower):
        lower = torch.full_like(x, float(lower))
    return torch.minimum(torch.maximum(x, lower), upper)


class FMIPNet(nn.Module):
    def __init__(self, n_facilities: int, hidden_dim: int = 64, layers: int = 4):
        super().__init__()
        self.n = n_facilities
        self.ivar_in = nn.Linear(7, hidden_dim)
        self.cvar_in = nn.Linear(7, hidden_dim)
        self.con_in = nn.Linear(5, hidden_dim)
        self.ivar_layers = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(layers)])
        self.cvar_layers = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(layers)])
        self.con_layers = nn.ModuleList([nn.Linear(3 * hidden_dim, hidden_dim) for _ in range(layers)])
        self.y_head = nn.Linear(hidden_dim, 2)
        self.x_head = nn.Linear(hidden_dim, 1)

    def forward(self, features: dict[str, torch.Tensor], y_t: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        bsz, n = y_t.shape
        t_node = t.view(bsz, 1).expand(-1, n)
        y_upper = features["var_upper_y"]
        x_upper = features["var_upper_x"]
        ivar_raw = torch.stack(
            [
                features["objective_y"],
                features["var_lower_y"],
                y_upper,
                torch.ones_like(y_t),
                torch.ones_like(y_t),
                y_t,
                t_node,
            ],
            dim=-1,
        )
        cvar_raw = torch.stack(
            [
                features["objective_x"],
                features["var_lower_x"],
                x_upper,
                torch.ones_like(x_t),
                torch.ones_like(x_t),
                x_t / (x_upper + 1e-6),
                t_node,
            ],
            dim=-1,
        )
        finite_lower = torch.isfinite(features["constraint_lower"]).float()
        finite_upper = torch.isfinite(features["constraint_upper"]).float()
        lower = torch.nan_to_num(features["constraint_lower"], neginf=0.0, posinf=0.0)
        upper = torch.nan_to_num(features["constraint_upper"], neginf=0.0, posinf=0.0)
        scale = features["capacity"].sum(1, keepdim=True) + 1e-6
        con_raw = torch.stack(
            [
                lower / scale,
                upper / scale,
                finite_lower,
                finite_upper,
                t.view(bsz, 1).expand_as(lower),
            ],
            dim=-1,
        )

        ivar_h = torch.relu(self.ivar_in(ivar_raw))
        cvar_h = torch.relu(self.cvar_in(cvar_raw))
        con_h = torch.relu(self.con_in(con_raw))
        a_y = features["A_y"]
        a_x = features["A_x"]
        con_norm = (a_y.abs().sum(2, keepdim=True) + a_x.abs().sum(2, keepdim=True)).clamp_min(1.0)
        y_norm = a_y.abs().sum(1).unsqueeze(-1).clamp_min(1.0)
        x_norm = a_x.abs().sum(1).unsqueeze(-1).clamp_min(1.0)
        for iy_layer, cx_layer, con_layer in zip(self.ivar_layers, self.cvar_layers, self.con_layers):
            msg_y_to_con = torch.bmm(a_y, ivar_h) / con_norm
            msg_x_to_con = torch.bmm(a_x, cvar_h) / con_norm
            con_h = con_h + torch.relu(con_layer(torch.cat([con_h, msg_y_to_con, msg_x_to_con], dim=-1)))
            msg_con_to_y = torch.bmm(a_y.transpose(1, 2), con_h) / y_norm
            msg_con_to_x = torch.bmm(a_x.transpose(1, 2), con_h) / x_norm
            ivar_h = ivar_h + torch.relu(iy_layer(torch.cat([ivar_h, msg_con_to_y], dim=-1)))
            cvar_h = cvar_h + torch.relu(cx_layer(torch.cat([cvar_h, msg_con_to_x], dim=-1)))
        y_logits = self.y_head(ivar_h)
        x_pred = self.x_head(cvar_h).squeeze(-1) * x_upper
        return y_logits, project_bounds(x_pred, 0.0, features["capacity"])


def tensorize(instances: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    def arr(key):
        return torch.tensor([i[key] for i in instances], dtype=torch.float32, device=device)

    n_vars = len(instances[0]["capacity"])
    y_values = [i.get("optimal_y", [0.0] * n_vars) for i in instances]
    x_values = [i.get("optimal_x", [0.0] * n_vars) for i in instances]
    return {
        "capacity": arr("capacity"),
        "fixed": arr("fixed_cost"),
        "variable": arr("variable_cost"),
        "demand": torch.tensor([i["demand"] for i in instances], dtype=torch.float32, device=device),
        "y": torch.tensor(y_values, dtype=torch.float32, device=device),
        "x": torch.tensor(x_values, dtype=torch.float32, device=device),
        "A_y": torch.tensor([[row[: len(i["capacity"])] for row in i["A"]] for i in instances], dtype=torch.float32, device=device),
        "A_x": torch.tensor([[row[len(i["capacity"]) :] for row in i["A"]] for i in instances], dtype=torch.float32, device=device),
        "constraint_lower": torch.tensor([i["constraint_lower"] for i in instances], dtype=torch.float32, device=device),
        "constraint_upper": torch.tensor([i["constraint_upper"] for i in instances], dtype=torch.float32, device=device),
        "var_lower_y": torch.tensor([i["var_lower"][: len(i["capacity"])] for i in instances], dtype=torch.float32, device=device),
        "var_upper_y": torch.tensor([i["var_upper"][: len(i["capacity"])] for i in instances], dtype=torch.float32, device=device),
        "var_lower_x": torch.tensor([i["var_lower"][len(i["capacity"]) :] for i in instances], dtype=torch.float32, device=device),
        "var_upper_x": torch.tensor([i["var_upper"][len(i["capacity"]) :] for i in instances], dtype=torch.float32, device=device),
        "objective_y": torch.tensor([i["objective"][: len(i["capacity"])] for i in instances], dtype=torch.float32, device=device),
        "objective_x": torch.tensor([i["objective"][len(i["capacity"]) :] for i in instances], dtype=torch.float32, device=device),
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
    # FMIP uses a Gaussian-to-data continuous flow path. The fixed-charge
    # benchmark has bounded variables, so sampled states are projected back to
    # the MILP variable bounds after adding Gaussian noise.
    noise = torch.randn_like(x1)
    x_t = x1 if only_discrete else t.view(-1, 1) * x1 + (1 - t.view(-1, 1)) * noise
    x_t = project_bounds(x_t, 0.0, batch["capacity"])
    return y_t, x_t, t


def target_value(features: dict[str, torch.Tensor], y: torch.Tensor, x: torch.Tensor, gamma: float):
    y = project_bounds(y, features["var_lower_y"], features["var_upper_y"])
    x = project_bounds(x, features["var_lower_x"], features["var_upper_x"])
    obj = (features["objective_y"] * y + features["objective_x"] * x).sum(dim=1)
    ax = torch.bmm(features["A_y"], y.unsqueeze(-1)).squeeze(-1) + torch.bmm(features["A_x"], x.unsqueeze(-1)).squeeze(-1)
    lower = features["constraint_lower"]
    upper = features["constraint_upper"]
    lower_v = torch.where(torch.isfinite(lower), torch.relu(lower - ax), torch.zeros_like(ax))
    upper_v = torch.where(torch.isfinite(upper), torch.relu(ax - upper), torch.zeros_like(ax))
    return obj + gamma * (lower_v.square().sum(dim=1) + upper_v.square().sum(dim=1))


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
    x_t = project_bounds(torch.randn((bsz, n), device=device), 0.0, data["capacity"])
    times = cosine_times(args.inference_steps, device)
    for k in range(args.inference_steps):
        t0 = times[k].expand(bsz)
        t1 = times[k + 1].expand(bsz)
        dt = (t1 - t0).view(-1, 1)
        logits, x_pred = model(data, y_t, x_t, t0)
        probs = torch.softmax(logits, dim=-1)[..., 1]

        if args.variant == "full":
            # The paper's text says to minimize the guidance objective; the
            # printed Eq. 7 has the opposite sign. We use exp(-f / psi).
            samples = torch.bernoulli(probs.unsqueeze(0).expand(args.discrete_samples, -1, -1))
            x_rep = x_pred.unsqueeze(0).expand(args.discrete_samples, -1, -1).reshape(-1, n)
            sample_flat = samples.reshape(-1, n)
            features_rep = {
                key: val.repeat(args.discrete_samples, *([1] * (val.ndim - 1)))
                for key, val in data.items()
                if key not in {"y", "x"}
            }
            score = target_value(features_rep, sample_flat, x_rep, args.gamma).view(args.discrete_samples, bsz)
            weights = torch.softmax(-score / args.psi, dim=0).unsqueeze(-1)
            probs = (weights * samples).sum(dim=0)

            x_guided = x_pred.detach().clone().requires_grad_(True)
            y_soft = probs.detach()
            f = target_value(data, y_soft, x_guided, args.gamma).sum()
            grad = torch.autograd.grad(f, x_guided)[0]
            x_pred = project_bounds(x_pred - args.rho * grad, 0.0, data["capacity"])

        rate_to_one = probs / (1.0 - t0.view(-1, 1) + 1e-3)
        rate_to_zero = (1.0 - probs) / (1.0 - t0.view(-1, 1) + 1e-3)
        flip_prob = torch.where(y_t > 0.5, rate_to_zero, rate_to_one) * dt
        flips = torch.bernoulli(torch.clamp(flip_prob, 0.0, 1.0)).float()
        y_t = torch.where(flips > 0.5, 1.0 - y_t, y_t)
        if args.variant == "integer_only":
            x_t = greedy_continuous_fill(data, y_t)
        else:
            velocity = (x_pred - x_t) / (1.0 - t0.view(-1, 1) + 1e-3)
            x_t = project_bounds(x_t + dt * velocity, 0.0, data["capacity"])
    x_t, y_t = repair_mixed_solution(data, y_t, x_t, probs, use_continuous=args.variant != "integer_only")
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


def repair_mixed_solution(
    data: dict[str, torch.Tensor],
    y: torch.Tensor,
    x: torch.Tensor,
    probs: torch.Tensor,
    use_continuous: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project generated mixed assignments to feasible fixed-charge solutions.

    FMIP is a primal heuristic: the generated mixed state is used as a warm
    start, then decoded into a feasible assignment. This lightweight decoder
    preserves the method comparison: full FMIP can use both integer
    probabilities and generated continuous magnitudes, while the integer-only
    ablation must decode from integer probabilities alone.
    """
    cap = data["capacity"]
    fixed = data["fixed"]
    var = data["variable"]
    x_pref = project_bounds(x, 0.0, cap) / (cap + 1e-6) if use_continuous else torch.zeros_like(x)
    cost = fixed / (cap + 1e-6) + var
    cost = cost / (cost.mean(dim=1, keepdim=True) + 1e-6)
    select_score = probs + 0.35 * x_pref - 0.15 * cost
    repaired_x = torch.zeros_like(x)
    repaired_y = torch.zeros_like(y)
    for b in range(y.shape[0]):
        order = torch.argsort(select_score[b], descending=True)
        chosen = []
        total_cap = torch.tensor(0.0, device=y.device)
        for j in order:
            jj = int(j.item())
            chosen.append(jj)
            total_cap = total_cap + cap[b, jj]
            if total_cap >= data["demand"][b]:
                break
        # Given the selected support, solve the continuous allocation exactly:
        # cheapest open facilities are filled first.
        chosen_order = sorted(chosen, key=lambda jj: float(var[b, jj].detach().cpu()))
        remaining = data["demand"][b].clone()
        for jj in chosen_order:
            take = torch.minimum(remaining, cap[b, jj])
            take = torch.clamp(take, min=0.0)
            repaired_x[b, jj] = take
            remaining = remaining - take
            if remaining <= 1e-6:
                break
        repaired_y[b] = (repaired_x[b] > 1e-8).float()
    return repaired_x, repaired_y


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
