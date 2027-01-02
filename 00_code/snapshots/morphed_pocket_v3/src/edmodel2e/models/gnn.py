from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)
        self.proj = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] float in [0,1]
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000.0) / max(half - 1, 1)))
        args = t[:, None] * freq[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(t[:, None])], dim=-1)
        return self.proj(emb)


def radius_graph(x: torch.Tensor, r: float, batch: torch.Tensor) -> torch.Tensor:
    # Pure torch radius graph (O(N^2)). Scaffold only.
    dist = torch.cdist(x, x)
    same = batch[:, None] == batch[None, :]
    mask = (dist < float(r)) & same
    mask.fill_diagonal_(False)
    row, col = mask.nonzero(as_tuple=True)
    return torch.stack([row, col], dim=0)


class RBF(nn.Module):
    def __init__(self, bins: int, cutoff: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, float(cutoff), int(bins)))
        self.gamma = nn.Parameter(torch.tensor(10.0), requires_grad=False)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist[..., None] - self.centers
        return torch.exp(-self.gamma * diff**2)


class EGNNLayer(nn.Module):
    def __init__(self, *, hidden_dim: int, rbf_bins: int, edge_state_dim: int, cutoff: float):
        super().__init__()
        self.rbf = RBF(bins=rbf_bins, cutoff=cutoff)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + rbf_bins + edge_state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1, bias=False))
        self.node_mlp = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(
        self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor, edge_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        row, col = edge_index
        diff = x[row] - x[col]
        dist = torch.norm(diff, dim=-1).clamp_min(0.0)
        rbf = self.rbf(dist)
        msg = self.edge_mlp(torch.cat([h[row], h[col], rbf, edge_state], dim=-1)) if row.numel() else h.new_zeros((0, h.size(-1)))
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, msg)

        w = self.coord_mlp(msg)
        trans = diff * w
        agg_trans = torch.zeros_like(x)
        agg_trans.index_add_(0, row, trans)
        x = x + agg_trans / (torch.norm(agg_trans, dim=-1, keepdim=True) + 1e-2)

        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, x


class GraphDenoiser(nn.Module):
    """
    Scaffold denoiser: takes noisy (x, node onehot, edge onehot), plus conditioning embedding,
    outputs:
      - pred_x0: [N,3]
      - node_logits: [N,K]
      - edge_logits: [E,Ke]
    """

    def __init__(
        self,
        *,
        node_dim: int,
        bond_dim: int,
        hidden_dim: int,
        num_layers: int,
        cutoff: float,
        time_dim: int,
        cond_dim: int,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.bond_dim = int(bond_dim)
        self.hidden_dim = int(hidden_dim)
        self.cutoff = float(cutoff)

        self.node_in = nn.Linear(self.node_dim, self.hidden_dim)
        self.time = SinTimeEmbedding(time_dim)
        self.time_to_hidden = nn.Linear(time_dim, self.hidden_dim)

        self.edge_state_dim = self.hidden_dim
        self.rbf_bins = 32

        # Explicit edge-state on the complete-graph domain (DiffMCGen spirit, but sparse).
        self.edge_state_init = nn.Sequential(
            nn.Linear(self.bond_dim, self.edge_state_dim),
            nn.SiLU(),
            nn.Linear(self.edge_state_dim, self.edge_state_dim),
        )
        self.edge_rbf = RBF(bins=self.rbf_bins, cutoff=self.cutoff)
        self.edge_state_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim * 2 + self.edge_state_dim + self.rbf_bins, self.edge_state_dim),
            nn.SiLU(),
            nn.Linear(self.edge_state_dim, self.edge_state_dim),
            nn.SiLU(),
        )
        self.edge_state_ln = nn.LayerNorm(self.edge_state_dim)
        self.edge_to_node = nn.Sequential(nn.Linear(self.edge_state_dim, self.hidden_dim), nn.SiLU(), nn.Linear(self.hidden_dim, self.hidden_dim))

        self.layers = nn.ModuleList(
            [
                EGNNLayer(
                    hidden_dim=self.hidden_dim,
                    rbf_bins=self.rbf_bins,
                    edge_state_dim=self.edge_state_dim,
                    cutoff=self.cutoff,
                )
                for _ in range(int(num_layers))
            ]
        )

        self.out_x0 = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(), nn.Linear(self.hidden_dim, 3))
        self.out_node = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(), nn.Linear(self.hidden_dim, self.node_dim))
        self.out_edge = nn.Sequential(nn.Linear(self.edge_state_dim, self.hidden_dim), nn.SiLU(), nn.Linear(self.hidden_dim, self.bond_dim))

        # Condition adapter (from 3D density pooled features to per-node bias)
        self.cond_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.edge_noise_proj = nn.Linear(self.bond_dim, self.edge_state_dim)
        self.node_cond_proj = nn.Linear(int(cond_dim), self.hidden_dim)
        self.edge_cond_proj = nn.Linear(int(cond_dim), self.edge_state_dim)

    def forward(
        self,
        *,
        x_noisy: torch.Tensor,
        h_noisy: torch.Tensor,
        node_cond: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr_noisy: torch.Tensor,
        edge_cond: torch.Tensor,
        bond_idx_mp: torch.Tensor,
        edge_index_complete: torch.Tensor,
        edge_attr_noisy_complete: torch.Tensor,
        t_float: torch.Tensor,
        batch: torch.Tensor,
        cond_graph: torch.Tensor,
        node_layer_control: list[torch.Tensor] | None = None,
        edge_layer_control: list[torch.Tensor] | None = None,
        coord_layer_control: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # cond_graph: [B, C] pooled conditioning
        h = self.node_in(h_noisy)
        t_emb = self.time(t_float)
        h = h + self.time_to_hidden(t_emb)[batch]

        # Pre-compute condition embeddings (reused every layer)
        cond_global = self.cond_proj(cond_graph)[batch]  # [N, hidden]
        cond_local = self.node_cond_proj(node_cond)       # [N, hidden]

        # Initial condition injection
        h = h + cond_global + cond_local

        # Initialize edge-state on the fixed complete-graph domain.
        e = self.edge_state_init(edge_attr_noisy_complete) if edge_index_complete.numel() else h.new_zeros((0, self.edge_state_dim))

        for layer_idx, layer in enumerate(self.layers):
            if node_layer_control is not None:
                h = h + node_layer_control[layer_idx]
            # Update complete-graph edge state (u<v edges).
            if edge_index_complete.numel():
                u, v = edge_index_complete
                diff = x_noisy[u] - x_noisy[v]
                dist = torch.norm(diff, dim=-1).clamp_min(0.0)
                rbf = self.edge_rbf(dist)
                e_in = torch.cat([h[u], h[v], e, rbf], dim=-1)
                e = self.edge_state_ln(e + self.edge_state_mlp(e_in))
                if edge_layer_control is not None:
                    e = e + edge_layer_control[layer_idx]

                # Feed edge info back to nodes (symmetric scatter).
                msg_n = self.edge_to_node(e)
                agg = torch.zeros_like(h)
                agg.index_add_(0, u, msg_n)
                agg.index_add_(0, v, msg_n)
                h = h + agg

            # Use local edges for coordinate updates with edge_state looked up from complete edges.
            if edge_index.numel():
                e_mp = e[bond_idx_mp] if e.numel() else h.new_zeros((edge_index.size(1), self.edge_state_dim))
                e_mp = e_mp + self.edge_noise_proj(edge_attr_noisy)
                e_mp = e_mp + self.edge_cond_proj(edge_cond)
            else:
                e_mp = h.new_zeros((0, self.edge_state_dim))

            h, x_noisy = layer(h, x_noisy, edge_index, e_mp)
            if coord_layer_control is not None:
                x_noisy = x_noisy + coord_layer_control[layer_idx]

            # Re-inject conditions every layer (key change for stronger conditioning)
            h = h + cond_global + cond_local

        pred_x0 = x_noisy + self.out_x0(h)
        node_logits = self.out_node(h)

        edge_logits = self.out_edge(e) if e.numel() else h.new_zeros((0, self.bond_dim))
        return pred_x0, node_logits, edge_logits
