"""Tri-GCN backbone with integer / continuous heads (Appendix C of the paper).

Three node types (integer variables, continuous variables, constraints).  Each
layer updates constraint nodes with TriConv (messages from both variable
types, gated) and then each variable type with BiConv (messages from
constraints); a time embedding is added to every node at every layer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0).unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class EdgeAggregate(nn.Module):
    """a = sum_u Linear_final(GELU(LN(Linear_t(h_v) + Linear_s(h_u) + Linear_e(e_uv)))).

    Linear_final has no bias, so it is applied once after the sum (identical
    result, cheaper than applying it per edge).
    """

    def __init__(self, h: int):
        super().__init__()
        self.ls = nn.Linear(h, h)
        self.le = nn.Linear(1, h)
        self.ln = nn.LayerNorm(h)
        self.lf = nn.Linear(h, h, bias=False)

    def forward(self, h_src, ht_dst, src, dst, w, n_dst):
        z = ht_dst[dst] + self.ls(h_src)[src] + self.le(w.unsqueeze(-1))
        z = F.gelu(self.ln(z))
        agg = torch.zeros(n_dst, z.shape[-1], dtype=z.dtype, device=z.device).index_add_(0, dst, z)
        return self.lf(agg)


class TriConv(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.lt = nn.Linear(h, h)
        self.a1 = EdgeAggregate(h)
        self.a2 = EdgeAggregate(h)
        self.fg = nn.Linear(2 * h, h)
        self.ln_pc = nn.LayerNorm(h)
        self.o1 = nn.Linear(2 * h, h)
        self.o2 = nn.Linear(h, h)
        self.ln_out = nn.LayerNorm(h)

    def forward(self, h_dst, h1, e1, h2, e2):
        ht = self.lt(h_dst)
        n = h_dst.shape[0]
        a1 = self.a1(h1, ht, e1[0], e1[1], e1[2], n)
        a2 = self.a2(h2, ht, e2[0], e2[1], e2[2], n)
        g = torch.sigmoid(self.fg(torch.cat([a1, a2], dim=-1)))
        m = self.ln_pc(g * a1 + (1.0 - g) * a2)
        return self.ln_out(self.o2(F.gelu(self.o1(torch.cat([m, h_dst], dim=-1))))) + h_dst


class BiConv(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.lt = nn.Linear(h, h)
        self.a = EdgeAggregate(h)
        self.ln_pc = nn.LayerNorm(h)
        self.o1 = nn.Linear(2 * h, h)
        self.o2 = nn.Linear(h, h)
        self.ln_out = nn.LayerNorm(h)

    def forward(self, h_dst, h_src, e):
        a = self.a(h_src, self.lt(h_dst), e[0], e[1], e[2], h_dst.shape[0])
        m = self.ln_pc(a)
        return self.ln_out(self.o2(F.gelu(self.o1(torch.cat([m, h_dst], dim=-1))))) + h_dst


class FMIPNet(nn.Module):
    """Shared backbone; integer head -> 2 logits, continuous head -> value in the scaled box."""

    def __init__(self, hidden: int = 64, layers: int = 12, var_feat: int = 7, con_feat: int = 4):
        super().__init__()
        self.hidden = hidden
        self.embed_I = mlp(var_feat, hidden, hidden)
        self.embed_C = mlp(var_feat, hidden, hidden)
        self.embed_R = mlp(con_feat, hidden, hidden)
        self.time = nn.ModuleList([mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.tri = nn.ModuleList([TriConv(hidden) for _ in range(layers)])
        self.mlp_R = nn.ModuleList([mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.bi_I = nn.ModuleList([BiConv(hidden) for _ in range(layers)])
        self.bi_C = nn.ModuleList([BiConv(hidden) for _ in range(layers)])
        self.mlp_I = nn.ModuleList([mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.mlp_C = nn.ModuleList([mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.out_I = mlp(hidden, hidden, 2)
        self.out_C = mlp(hidden, hidden, 1)

    def forward(self, batch: dict, d_t: torch.Tensor, c_t: torch.Tensor, t: torch.Tensor):
        """``d_t``: [n_I] state, ``c_t``: [n_C] scaled state, ``t``: [n_graphs]."""
        h_I = self.embed_I(torch.cat([batch["I_feat"], d_t.unsqueeze(-1)], dim=-1))
        h_C = self.embed_C(torch.cat([batch["C_feat"], c_t.unsqueeze(-1)], dim=-1))
        h_R = self.embed_R(batch["R_feat"])
        e_t = timestep_embedding(t, self.hidden)
        eI = (batch["eI_src"], batch["eI_dst"], batch["eI_w"])
        eC = (batch["eC_src"], batch["eC_dst"], batch["eC_w"])
        eI_rev = (batch["eI_dst"], batch["eI_src"], batch["eI_w"])
        eC_rev = (batch["eC_dst"], batch["eC_src"], batch["eC_w"])
        for l in range(len(self.tri)):
            ht = self.time[l](e_t)
            h_R = h_R + ht[batch["R_graph"]] + self.mlp_R[l](self.tri[l](h_R, h_I, eI, h_C, eC))
            h_I = h_I + ht[batch["I_graph"]] + self.mlp_I[l](self.bi_I[l](h_I, h_R, eI_rev))
            h_C = h_C + ht[batch["C_graph"]] + self.mlp_C[l](self.bi_C[l](h_C, h_R, eC_rev))
        logits = self.out_I(h_I)
        lo, hi = batch["lbC"], batch["ubC"]
        c_hat = lo + (hi - lo) * torch.sigmoid(self.out_C(h_C).squeeze(-1))
        return logits, c_hat
