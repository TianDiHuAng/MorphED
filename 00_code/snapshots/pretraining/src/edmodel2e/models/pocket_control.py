from __future__ import annotations

import torch
import torch.nn as nn


def _make_zero_linear(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class PocketControlBranch(nn.Module):
    """
    Minimal layer-wise pocket control branch.

    The branch consumes protein-only local features and emits per-layer residual
    controls for node and edge hidden states. Final projections are zero-initialized
    so the branch starts as a no-op and can be introduced safely during finetuning.
    """

    def __init__(
        self,
        *,
        cond_dim: int,
        global_dim: int | None = None,
        hidden_dim: int,
        edge_dim: int,
        num_layers: int,
        zero_init: bool = True,
    ):
        super().__init__()
        global_dim = int(cond_dim if global_dim is None else global_dim)
        self.hidden_dim = int(hidden_dim)
        self.edge_dim = int(edge_dim)
        self.num_layers = int(num_layers)

        self.node_base = nn.Sequential(
            nn.Linear(int(cond_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.edge_base = nn.Sequential(
            nn.Linear(int(cond_dim), int(edge_dim)),
            nn.SiLU(),
            nn.Linear(int(edge_dim), int(edge_dim)),
            nn.SiLU(),
        )
        self.global_node = nn.Sequential(
            nn.Linear(global_dim, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
        )
        self.global_edge = nn.Sequential(
            nn.Linear(global_dim, int(edge_dim)),
            nn.SiLU(),
            nn.Linear(int(edge_dim), int(edge_dim)),
        )

        node_layers = []
        edge_layers = []
        for _ in range(self.num_layers):
            if bool(zero_init):
                node_layers.append(_make_zero_linear(int(hidden_dim), int(hidden_dim)))
                edge_layers.append(_make_zero_linear(int(edge_dim), int(edge_dim)))
            else:
                node_layers.append(nn.Linear(int(hidden_dim), int(hidden_dim)))
                edge_layers.append(nn.Linear(int(edge_dim), int(edge_dim)))
        self.node_layers = nn.ModuleList(node_layers)
        self.edge_layers = nn.ModuleList(edge_layers)

    def forward(
        self,
        *,
        node_local_feat: torch.Tensor,
        edge_local_feat: torch.Tensor,
        global_feat: torch.Tensor,
        node_batch: torch.Tensor,
        edge_batch: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        node_base = self.node_base(node_local_feat)
        node_base = node_base + self.global_node(global_feat)[node_batch]

        if edge_local_feat.numel():
            edge_base = self.edge_base(edge_local_feat)
            edge_base = edge_base + self.global_edge(global_feat)[edge_batch]
        else:
            edge_base = node_local_feat.new_zeros((0, self.edge_dim))

        node_controls = [layer(node_base) for layer in self.node_layers]
        edge_controls = [layer(edge_base) for layer in self.edge_layers]
        return node_controls, edge_controls
