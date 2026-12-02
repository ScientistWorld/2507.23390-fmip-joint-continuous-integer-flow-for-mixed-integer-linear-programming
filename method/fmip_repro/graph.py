"""Typed MILP graph encoding (integer-variable, continuous-variable and
constraint nodes; Appendix B of the paper) and batching.

Everything here is generic in the MILP tuple ``(w, A, row bounds, l, u,
integrality)``; the fixed-charge parameters are only used by the coverage
repair in ``flow.py``.
"""

from __future__ import annotations

import numpy as np
import torch


def instance_milp(inst: dict) -> dict:
    if "milp" in inst:
        return inst["milp"]
    from data.fixed_charge_milp import to_milp

    return to_milp(inst["params"])


def _arr(values, none_value: float) -> np.ndarray:
    return np.array([none_value if v is None else float(v) for v in values], dtype=float)


def encode(inst: dict) -> dict:
    """Static graph of one instance in a scaled space.

    Continuous columns are scaled by their bound magnitude, rows by their
    infinity norm and the objective by its largest coefficient, so features
    and the guidance target are O(1) regardless of the instance's units.
    """
    m = instance_milp(inst)
    nv = int(m["n_vars"])
    ncons = int(m["n_cons"])
    is_int = np.asarray(m["is_integer"], dtype=bool)
    lb = _arr(m["var_lb"], -np.inf)
    ub = _arr(m["var_ub"], np.inf)
    obj = np.asarray(m["objective"], dtype=float)
    rows = np.asarray(m["A_row"], dtype=np.int64)
    cols = np.asarray(m["A_col"], dtype=np.int64)
    vals = np.asarray(m["A_val"], dtype=float)

    span = np.maximum(np.where(np.isfinite(lb), np.abs(lb), 0.0), np.where(np.isfinite(ub), np.abs(ub), 0.0))
    scale = np.where(is_int | (span <= 0), 1.0, span)
    sv = vals * scale[cols]
    rnorm = np.zeros(ncons)
    np.maximum.at(rnorm, rows, np.abs(sv))
    rnorm[rnorm <= 0] = 1.0
    av = sv / rnorm[rows]
    clb = _arr(m["con_lb"], np.nan) / rnorm
    cub = _arr(m["con_ub"], np.nan) / rnorm

    ws = obj * scale
    wt = ws / max(float(np.abs(ws).max()), 1e-12)
    lbs = np.where(np.isfinite(lb), lb / scale, 0.0)
    ubs = np.where(np.isfinite(ub), ub / scale, 0.0)
    has_lb = np.isfinite(lb).astype(float)
    has_ub = np.isfinite(ub).astype(float)
    ub_rel = np.zeros(nv)
    for mask in (is_int, ~is_int):
        fin = mask & np.isfinite(ub)
        if fin.any():
            ub_rel[fin] = ub[fin] / max(float(np.abs(ub[fin]).max()), 1e-12)
    var_feat = np.stack([wt, lbs, ubs, has_lb, has_ub, ub_rel], axis=1)
    con_feat = np.stack([np.nan_to_num(clb), np.nan_to_num(cub), np.isfinite(clb), np.isfinite(cub)], axis=1).astype(float)

    int_idx = np.where(is_int)[0]
    cont_idx = np.where(~is_int)[0]
    local = np.zeros(nv, dtype=np.int64)
    local[int_idx] = np.arange(len(int_idx))
    local[cont_idx] = np.arange(len(cont_idx))
    e_int = is_int[cols]
    return {
        "I_feat": var_feat[int_idx],
        "C_feat": var_feat[cont_idx],
        "R_feat": con_feat,
        "eI_src": local[cols[e_int]],
        "eI_dst": rows[e_int],
        "eI_w": av[e_int],
        "eC_src": local[cols[~e_int]],
        "eC_dst": rows[~e_int],
        "eC_w": av[~e_int],
        "wI": wt[int_idx],
        "wC": wt[cont_idx],
        "clb": clb,
        "cub": cub,
        "lbI": lbs[int_idx],
        "ubI": ubs[int_idx],
        "lbC": lbs[cont_idx],
        "ubC": ubs[cont_idx],
        "scaleC": scale[cont_idx],
        "int_idx": int_idx,
        "cont_idx": cont_idx,
    }


def collate(encs: list[dict], device: torch.device | str = "cpu") -> dict:
    """Concatenate graphs into one disjoint batch graph."""
    out: dict[str, list] = {k: [] for k in ("I_feat", "C_feat", "R_feat", "wI", "wC", "clb", "cub", "lbI", "ubI", "lbC", "ubC")}
    eI_src, eI_dst, eI_w, eC_src, eC_dst, eC_w = [], [], [], [], [], []
    I_graph, C_graph, R_graph = [], [], []
    oi = oc = orow = 0
    I_ptr = [0]
    C_ptr = [0]
    for g, e in enumerate(encs):
        ni, nc, nr = len(e["I_feat"]), len(e["C_feat"]), len(e["R_feat"])
        for k in out:
            out[k].append(e[k])
        eI_src.append(e["eI_src"] + oi)
        eI_dst.append(e["eI_dst"] + orow)
        eI_w.append(e["eI_w"])
        eC_src.append(e["eC_src"] + oc)
        eC_dst.append(e["eC_dst"] + orow)
        eC_w.append(e["eC_w"])
        I_graph.append(np.full(ni, g))
        C_graph.append(np.full(nc, g))
        R_graph.append(np.full(nr, g))
        oi += ni
        oc += nc
        orow += nr
        I_ptr.append(oi)
        C_ptr.append(oc)

    def f32(x):
        return torch.as_tensor(np.concatenate(x), dtype=torch.float32, device=device)

    def i64(x):
        return torch.as_tensor(np.concatenate(x), dtype=torch.long, device=device)

    batch = {k: f32(v) for k, v in out.items()}
    batch.update(
        {
            "eI_src": i64(eI_src),
            "eI_dst": i64(eI_dst),
            "eI_w": f32(eI_w),
            "eC_src": i64(eC_src),
            "eC_dst": i64(eC_dst),
            "eC_w": f32(eC_w),
            "I_graph": i64(I_graph),
            "C_graph": i64(C_graph),
            "R_graph": i64(R_graph),
            "n_graphs": len(encs),
            "n_I": oi,
            "n_C": oc,
            "n_R": orow,
            "I_ptr": I_ptr,
            "C_ptr": C_ptr,
        }
    )
    return batch


def target_parts(batch: dict, d: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Objective and squared row violation of candidates in the scaled space.

    ``d`` is ``[S, n_I]`` and ``c`` is ``[S, n_C]``; both parts are ``[S, n_graphs]``.
    """
    s = d.shape[0]
    b = batch["n_graphs"]
    obj = torch.zeros(s, b, dtype=d.dtype, device=d.device)
    obj = obj.index_add(1, batch["I_graph"], d * batch["wI"])
    obj = obj.index_add(1, batch["C_graph"], c * batch["wC"])
    act = torch.zeros(s, batch["n_R"], dtype=d.dtype, device=d.device)
    act = act.index_add(1, batch["eI_dst"], d[:, batch["eI_src"]] * batch["eI_w"])
    act = act.index_add(1, batch["eC_dst"], c[:, batch["eC_src"]] * batch["eC_w"])
    clb, cub = batch["clb"], batch["cub"]
    lo = torch.where(torch.isnan(clb), torch.zeros_like(act), torch.relu(torch.nan_to_num(clb) - act))
    hi = torch.where(torch.isnan(cub), torch.zeros_like(act), torch.relu(act - torch.nan_to_num(cub)))
    viol = torch.zeros(s, b, dtype=d.dtype, device=d.device).index_add(1, batch["R_graph"], lo.square() + hi.square())
    return obj, viol


def target_value(batch: dict, d: torch.Tensor, c: torch.Tensor, gamma, obj_weight: float = 1.0) -> torch.Tensor:
    """Guidance target (Eq. 5): objective + gamma * squared row violation.

    ``gamma`` is a float or a per-graph tensor ``[n_graphs]``; returns ``[S, n_graphs]``.
    """
    obj, viol = target_parts(batch, d, c)
    return obj_weight * obj + gamma * viol
