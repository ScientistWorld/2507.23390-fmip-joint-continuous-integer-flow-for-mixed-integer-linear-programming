"""FMIP joint continuous-integer flow: training (Eq. 4), sampling (Eq. 3,
cosine schedule) and holistic guidance (Eqs. 5-7), plus the ablations used
by the paper (w/o guidance, w/o continuous) and the one-shot SL baseline.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .graph import collate, encode, target_parts, target_value
from .model import FMIPNet

KINDS = ("joint", "integer_only", "sl")


def cosine_times(steps: int) -> list[float]:
    return [1.0 - math.cos(0.5 * math.pi * k / steps) for k in range(steps + 1)]


def _labels(enc: dict, inst: dict) -> tuple[np.ndarray, np.ndarray]:
    lab = inst["label"]
    full_y = np.asarray(lab["y"], dtype=float)
    full_x = np.asarray(lab["x"], dtype=float)
    n_int = len(enc["int_idx"])
    # Labels are stored per problem block: y for the integer variables, x for the continuous ones.
    d1 = full_y if len(full_y) == n_int else full_y[enc["int_idx"]]
    x1 = full_x if len(full_x) == len(enc["cont_idx"]) else full_x[enc["cont_idx"]]
    return d1, x1 / enc["scaleC"]


def train_model(instances: list[dict], kind: str, hidden: int, layers: int, epochs: int, lr: float,
                batch_size: int, seed: int, omega: float = 1.0, log_every: int = 10) -> FMIPNet:
    assert kind in KINDS
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    encs = [encode(i) for i in instances]
    labels = [_labels(e, i) for e, i in zip(encs, instances)]
    model = FMIPNet(hidden=hidden, layers=layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(encs))
        tot = 0.0
        nb = 0
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            batch = collate([encs[i] for i in idx])
            d1 = torch.as_tensor(np.concatenate([labels[i][0] for i in idx]), dtype=torch.float32)
            c1 = torch.as_tensor(np.concatenate([labels[i][1] for i in idx]), dtype=torch.float32)
            b = batch["n_graphs"]
            if kind == "sl":
                t = torch.zeros(b)
                d_t = torch.zeros(batch["n_I"])
                c_t = torch.zeros(batch["n_C"])
            else:
                t = torch.rand(b)
                tI = t[batch["I_graph"]]
                keep = torch.rand(batch["n_I"]) < tI
                d_t = torch.where(keep, d1, torch.randint(0, 2, (batch["n_I"],)).float())
                if kind == "joint":
                    tC = t[batch["C_graph"]]
                    c_t = tC * c1 + (1.0 - tC) * torch.randn(batch["n_C"])
                    c_t = torch.minimum(torch.maximum(c_t, batch["lbC"]), batch["ubC"])
                else:
                    # Integer-only model: no continuous state at all (train and sample alike).
                    c_t = torch.zeros(batch["n_C"])
            logits, c_hat = model(batch, d_t, c_t, t)
            loss = omega * F.cross_entropy(logits, d1.long())
            if kind == "joint":
                w = 1.0 / torch.clamp(1.0 - t[batch["C_graph"]], min=0.05)
                loss = loss + (w * (c_hat - c1).square()).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if (epoch + 1) % log_every == 0 or epoch == 0 or epoch + 1 == epochs:
            print(f"[train:{kind}] epoch {epoch + 1}/{epochs} loss {tot / max(nb, 1):.4f} ({time.time() - start:.0f}s)", flush=True)
    model.eval()
    return model


def _bern(p: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return (torch.rand(p.shape, generator=gen) < p).float()


@torch.no_grad()
def sample_batch(model: FMIPNet, batch: dict, kind: str, guidance: bool, steps: int, n_samples: int,
                 psi: float, rho: float, gamma: float, gen: torch.Generator, obj_weight: float = 1.0,
                 adaptive_alpha: float = 1.0, cont_guidance: str = "state"):
    """One generative trajectory per graph.  Returns (d_1, c_1, p) over the batch nodes.

    ``adaptive_alpha > 1`` enables the paper's adaptive guidance balancing
    (Sec. 5.5): per instance, gamma is multiplied by alpha when the objective
    term dominates the violation term and divided by alpha otherwise,
    cumulatively over the sampling steps.

    ``cont_guidance="state"`` is the paper's continuous guidance (Eq. 6, Alg. 1):
    a gradient step on the current state c_t of f(d_hat, c_hat_1(G_t)) taken
    through the model, followed by a fresh prediction from the guided state.
    ``"prediction"`` steps the predicted values c_hat_1 directly (cheaper).
    """
    nI, nC = batch["n_I"], batch["n_C"]
    if kind == "sl":
        logits, c_hat = model(batch, torch.zeros(nI), torch.zeros(nC), torch.zeros(batch["n_graphs"]))
        p = torch.softmax(logits, dim=-1)[:, 1]
        return (p > 0.5).float(), c_hat, p
    lbC, ubC = batch["lbC"], batch["ubC"]
    d = _bern(torch.full((nI,), 0.5), gen)
    if kind == "joint":
        c = torch.minimum(torch.maximum(torch.randn(nC, generator=gen), lbC), ubC)
    else:
        c = torch.zeros(nC)
    times = cosine_times(steps)
    p = torch.full((nI,), 0.5)
    c_hat = c
    gam = torch.full((batch["n_graphs"],), float(gamma))
    for k in range(steps):
        t0, t1 = times[k], times[k + 1]
        tg = torch.full((batch["n_graphs"],), t0)
        logits, c_hat = model(batch, d, c, tg)
        p = torch.softmax(logits, dim=-1)[:, 1]
        if guidance and kind == "joint":
            # Integer guidance (Eq. 7): reweight candidates d_r ~ p by exp(-f/psi).
            # (The printed Eq. 7 has exp(+f/psi); the text minimises f, so we use the minus sign.)
            cand = _bern(p.unsqueeze(0).expand(n_samples, nI), gen)
            obj, viol = target_parts(batch, cand, c_hat.unsqueeze(0).expand(n_samples, nC))
            if adaptive_alpha > 1.0:
                obj_mag = (obj_weight * obj).abs().mean(0)
                viol_mag = (gam * viol).mean(0)
                gam = torch.where(obj_mag > viol_mag, gam * adaptive_alpha, gam / adaptive_alpha).clamp(1e-3, 1e4)
            f = obj_weight * obj + gam * viol
            w = torch.softmax(-f / psi, dim=0)
            p = (w[:, batch["I_graph"]] * cand).sum(0)
            if cont_guidance == "state":
                # Continuous guidance (Eq. 6 / Alg. 1): d_hat is drawn from the reweighted
                # candidates; step the state c_t down the gradient of f(d_hat, c_hat_1(d_t, c_t))
                # taken through the model, then re-predict c_hat_1 from the guided state.
                idx = torch.multinomial(w.t().contiguous(), 1, generator=gen).squeeze(1)
                d_hat = cand[idx[batch["I_graph"]], torch.arange(nI)]
                with torch.enable_grad():
                    cs = c.detach().clone().requires_grad_(True)
                    _, ch = model(batch, d, cs, tg)
                    fv = target_value(batch, d_hat.unsqueeze(0), ch.unsqueeze(0), gam, obj_weight).sum()
                    (g,) = torch.autograd.grad(fv, cs)
                c = torch.minimum(torch.maximum(c - rho * g, lbC), ubC)
                _, c_hat = model(batch, d, c, tg)
            else:
                # Cheaper variant: gradient step on the predicted continuous values themselves.
                with torch.enable_grad():
                    cv = c_hat.detach().clone().requires_grad_(True)
                    fv = target_value(batch, p.detach().unsqueeze(0), cv.unsqueeze(0), gam, obj_weight).sum()
                    (g,) = torch.autograd.grad(fv, cv)
                c_hat = torch.minimum(torch.maximum(c_hat - rho * g, lbC), ubC)
        ratio = (t1 - t0) / max(1.0 - t0, 1e-6)
        flip = torch.clamp(torch.where(d > 0.5, 1.0 - p, p) * ratio, 0.0, 1.0)
        d = torch.where(_bern(flip, gen) > 0.5, 1.0 - d, d)
        if kind == "joint":
            c = torch.minimum(torch.maximum(c + (c_hat - c) * ratio, lbC), ubC)
    return d, c_hat, p


def repair_cover(params: dict, y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Open closed facilities in decreasing model probability until every demand can be met."""
    cap = np.asarray(params["capacity"], dtype=float)
    yields = np.asarray(params["yields"], dtype=float)
    demand = np.asarray(params["demand"], dtype=float)
    y = (np.asarray(y) > 0.5).astype(float)
    supply = yields.T @ (cap * y)
    for i in np.argsort(-p, kind="stable"):
        if np.all(supply >= demand * (1.0 + 1e-9) + 1e-9):
            break
        if y[i] < 0.5:
            y[i] = 1.0
            supply = supply + yields[i] * cap[i]
    return y


def predict(model: FMIPNet | None, instances: list[dict], kind: str, guidance: bool = True, steps: int = 12,
            n_samples: int = 32, psi: float = 1.0, rho: float = 0.1, gamma: float = 50.0, repair: bool = True,
            best_of: int = 1, seed: int = 0, batch_size: int = 64, obj_weight: float = 1.0,
            adaptive_alpha: float = 1.0, cont_guidance: str = "state") -> list[dict]:
    gen = torch.Generator().manual_seed(seed)
    preds = []
    for s in range(0, len(instances), batch_size):
        chunk = instances[s : s + batch_size]
        encs = [encode(i) for i in chunk]
        batch = collate(encs)
        best = [None] * len(chunk)
        for _ in range(max(1, best_of)):
            d, c, p = sample_batch(model, batch, kind, guidance, steps, n_samples, psi, rho, gamma, gen,
                                   obj_weight=obj_weight, adaptive_alpha=adaptive_alpha,
                                   cont_guidance=cont_guidance)
            ys = []
            for g, inst in enumerate(chunk):
                a, b = batch["I_ptr"][g], batch["I_ptr"][g + 1]
                y = d[a:b].numpy()
                if repair:
                    y = repair_cover(inst["params"], y, p[a:b].numpy())
                ys.append(y)
            if best_of > 1:
                dd = torch.as_tensor(np.concatenate(ys), dtype=torch.float32).unsqueeze(0)
                fv = target_value(batch, dd, c.unsqueeze(0), gamma)[0].numpy()
            else:
                fv = np.zeros(len(chunk))
            for g in range(len(chunk)):
                if best[g] is None or fv[g] < best[g][0]:
                    best[g] = (fv[g], ys[g])
        for g, inst in enumerate(chunk):
            preds.append({"id": inst["id"], "y": [int(v) for v in best[g][1]]})
    return preds
