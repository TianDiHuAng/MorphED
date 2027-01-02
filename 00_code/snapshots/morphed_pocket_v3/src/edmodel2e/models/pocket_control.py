from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VDW_RADII = torch.tensor([1.70, 1.55, 1.52, 1.47, 1.80, 1.80, 1.75, 1.85], dtype=torch.float32)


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


class PocketRBFControlBranch(nn.Module):
    """
    Atom-level pocket control from nearby protein atoms.

    This is intentionally node-only and zero-initialized at the final per-layer
    projections so enabling the branch starts as a no-op for resumed checkpoints.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        hidden_dim: int,
        num_layers: int,
        radius: float = 5.0,
        topk: int = 32,
        rbf_bins: int = 32,
        protein_atom_types: int = 8,
        gate_init: float = -5.0,
        zero_init: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.radius = float(radius)
        self.topk = int(topk)
        self.rbf_bins = int(rbf_bins)

        centers = torch.linspace(0.0, self.radius, self.rbf_bins)
        self.register_buffer("centers", centers)
        width = max(self.radius / max(self.rbf_bins, 1), 1e-6)
        self.gamma = 1.0 / (width**2)

        self.ligand_type_emb = nn.Embedding(int(node_dim), self.hidden_dim)
        self.protein_type_emb = nn.Embedding(int(protein_atom_types), self.hidden_dim)
        self.global_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.query_proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.key_proj = nn.Sequential(
            nn.Linear(self.hidden_dim + self.rbf_bins, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.value_proj = nn.Sequential(
            nn.Linear(self.hidden_dim + self.rbf_bins + 1, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.dist_bias = nn.Sequential(
            nn.Linear(self.rbf_bins, max(self.hidden_dim // 2, 1)),
            nn.SiLU(),
            nn.Linear(max(self.hidden_dim // 2, 1), 1),
        )
        self.out_base = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

        layers = []
        for _ in range(self.num_layers):
            if bool(zero_init):
                layers.append(_make_zero_linear(self.hidden_dim, self.hidden_dim))
            else:
                layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
        self.node_layers = nn.ModuleList(layers)

    def _rbf(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers.to(device=dist.device, dtype=dist.dtype)
        return torch.exp(-self.gamma * diff.pow(2))

    def _empty_controls(self, x: torch.Tensor) -> list[torch.Tensor]:
        zero = x.new_zeros((x.size(0), self.hidden_dim))
        return [zero for _ in range(self.num_layers)]

    def forward(
        self,
        *,
        ligand_pos: torch.Tensor,
        ligand_atom_state: torch.Tensor,
        ligand_batch: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        global_feat: torch.Tensor,
    ) -> list[torch.Tensor]:
        if (
            ligand_pos.numel() == 0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
            or self.topk <= 0
            or self.radius <= 0.0
        ):
            return self._empty_controls(ligand_pos)

        device = ligand_pos.device
        dtype = ligand_pos.dtype
        protein_pos = protein_atom_pos.to(device=device, dtype=dtype)
        protein_type = protein_atom_type.to(device=device, dtype=torch.long)
        protein_batch = protein_atom_batch.to(device=device, dtype=torch.long)
        ligand_atom_state = ligand_atom_state.to(device=device, dtype=torch.long).clamp(0, self.ligand_type_emb.num_embeddings - 1)

        global_node = self.global_proj(global_feat.to(device=device, dtype=dtype))[ligand_batch]
        q_in = torch.cat([self.ligand_type_emb(ligand_atom_state), global_node], dim=-1)
        q_all = self.query_proj(q_in)
        out = ligand_pos.new_zeros((ligand_pos.size(0), self.hidden_dim))

        num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
        for graph_idx in range(num_graphs):
            lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                continue

            lig = ligand_pos[lig_idx]
            prot = protein_pos[prot_idx]
            dist = torch.cdist(lig, prot).clamp_min(1e-6)
            k = min(self.topk, int(prot_idx.numel()))
            nearest_dist, nearest_local = torch.topk(dist, k=k, dim=1, largest=False)
            valid = nearest_dist <= self.radius
            nearest_global = prot_idx[nearest_local]

            rbf = self._rbf(nearest_dist)
            prot_type = protein_type[nearest_global].clamp(0, self.protein_type_emb.num_embeddings - 1)
            prot_feat = self.protein_type_emb(prot_type)
            key = self.key_proj(torch.cat([prot_feat, rbf], dim=-1))
            value = self.value_proj(
                torch.cat([prot_feat, rbf, (nearest_dist / max(self.radius, 1e-6)).unsqueeze(-1)], dim=-1)
            )

            q = q_all[lig_idx].unsqueeze(1)
            logits = (q * key).sum(dim=-1) / math.sqrt(float(self.hidden_dim))
            logits = logits + self.dist_bias(rbf).squeeze(-1)
            logits = logits.masked_fill(~valid, -1.0e4)
            alpha = F.softmax(logits, dim=1) * valid.to(dtype=logits.dtype)
            alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)
            out[lig_idx] = (alpha.unsqueeze(-1) * value).sum(dim=1)

        base = self.out_base(out)
        scale = torch.sigmoid(self.gate)
        return [scale * layer(base) for layer in self.node_layers]


class PocketRBFCoordControlBranch(nn.Module):
    """
    Equivariant RBF coordinate control from nearby protein atoms.

    Unlike PocketRBFControlBranch, this branch does not update node or edge
    hidden states. It emits a small residual for pred_x0 only, so protein clash
    learning is less likely to damage atom and bond logits.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        hidden_dim: int,
        radius: float = 5.0,
        topk: int = 32,
        rbf_bins: int = 32,
        protein_atom_types: int = 8,
        gate_init: float = -6.0,
        max_delta: float = 0.12,
        base_clash_strength: float = 0.0,
        clash_margin: float = 0.45,
        bond_preserve_strength: float = 0.0,
        bond_preserve_min_prob: float = 0.35,
        bond_preserve_rounds: int = 1,
        fragment_rigid_strength: float = 0.0,
        fragment_rigid_min_prob: float = 0.35,
        fragment_rigid_max_size: int = 8,
        fragment_rigid_min_active_fraction: float = 0.25,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.radius = float(radius)
        self.topk = int(topk)
        self.rbf_bins = int(rbf_bins)
        self.max_delta = float(max_delta)
        self.base_clash_strength = float(base_clash_strength)
        self.clash_margin = float(clash_margin)
        self.bond_preserve_strength = float(bond_preserve_strength)
        self.bond_preserve_min_prob = float(bond_preserve_min_prob)
        self.bond_preserve_rounds = int(bond_preserve_rounds)
        self.fragment_rigid_strength = float(fragment_rigid_strength)
        self.fragment_rigid_min_prob = float(fragment_rigid_min_prob)
        self.fragment_rigid_max_size = int(fragment_rigid_max_size)
        self.fragment_rigid_min_active_fraction = float(fragment_rigid_min_active_fraction)

        centers = torch.linspace(0.0, self.radius, self.rbf_bins)
        self.register_buffer("centers", centers)
        width = max(self.radius / max(self.rbf_bins, 1), 1e-6)
        self.gamma = 1.0 / (width**2)

        self.ligand_type_emb = nn.Embedding(int(node_dim), self.hidden_dim)
        self.protein_type_emb = nn.Embedding(int(protein_atom_types), self.hidden_dim)
        self.global_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        pair_dim = self.hidden_dim * 3 + self.rbf_bins + 2
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)
        nn.init.zeros_(self.pair_mlp[-1].bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def _rbf(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers.to(device=dist.device, dtype=dist.dtype)
        return torch.exp(-self.gamma * diff.pow(2))

    @staticmethod
    def _smooth_by_bonds(
        *,
        delta: torch.Tensor,
        edge_index: torch.Tensor | None,
        edge_probs: torch.Tensor | None,
        min_prob: float,
        strength: float,
        rounds: int,
    ) -> torch.Tensor:
        if (
            delta.numel() == 0
            or edge_index is None
            or edge_probs is None
            or edge_index.numel() == 0
            or edge_probs.numel() == 0
            or edge_probs.size(-1) <= 1
            or float(strength) <= 0.0
            or int(rounds) <= 0
        ):
            return delta

        bond_prob = edge_probs[:, 1:].amax(dim=-1)
        mask = bond_prob >= float(min_prob)
        if not bool(mask.any()):
            return delta

        u = edge_index[0, mask]
        v = edge_index[1, mask]
        w = bond_prob[mask].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        out = delta
        blend = max(0.0, min(float(strength), 1.0))
        for _ in range(int(rounds)):
            agg = torch.zeros_like(out)
            deg = torch.zeros((out.size(0), 1), device=out.device, dtype=out.dtype)
            agg.index_add_(0, u, out[v] * w)
            agg.index_add_(0, v, out[u] * w)
            deg.index_add_(0, u, w)
            deg.index_add_(0, v, w)
            avg = agg / deg.clamp_min(1e-8)
            has_neighbor = deg.squeeze(-1) > 0
            out = torch.where(has_neighbor.unsqueeze(-1), (1.0 - blend) * out + blend * avg, out)
        return out

    @staticmethod
    def _transport_by_fragments(
        *,
        delta: torch.Tensor,
        active_mask: torch.Tensor,
        edge_index: torch.Tensor | None,
        edge_probs: torch.Tensor | None,
        batch: torch.Tensor,
        min_prob: float,
        strength: float,
        max_size: int,
        min_active_fraction: float,
    ) -> torch.Tensor:
        if (
            delta.numel() == 0
            or edge_index is None
            or edge_probs is None
            or edge_index.numel() == 0
            or edge_probs.numel() == 0
            or edge_probs.size(-1) <= 1
            or float(strength) <= 0.0
        ):
            return delta

        device = delta.device
        edge_index = edge_index.to(device=device, dtype=torch.long)
        edge_probs = edge_probs.to(device=device, dtype=delta.dtype)
        active_mask = active_mask.to(device=device, dtype=torch.bool)
        batch = batch.to(device=device, dtype=torch.long)
        bond_prob = edge_probs[:, 1:].amax(dim=-1)
        mask = bond_prob >= float(min_prob)
        if not bool(mask.any()):
            return delta

        batch_list = batch.detach().cpu().tolist()
        adj: list[list[int]] = [[] for _ in range(int(delta.size(0)))]
        for u_raw, v_raw in edge_index[:, mask].t().detach().cpu().tolist():
            u = int(u_raw)
            v = int(v_raw)
            if batch_list[u] != batch_list[v]:
                continue
            adj[u].append(v)
            adj[v].append(u)

        out = delta.clone()
        n_nodes = int(delta.size(0))
        seen = [False] * n_nodes
        active_list = active_mask.detach().cpu().tolist()
        blend = max(0.0, min(float(strength), 1.0))
        max_size = max(int(max_size), 1)
        min_active_fraction = max(0.0, min(float(min_active_fraction), 1.0))
        for start in range(n_nodes):
            if seen[start] or not adj[start]:
                continue
            stack = [start]
            component: list[int] = []
            seen[start] = True
            while stack:
                node = stack.pop()
                component.append(node)
                for nxt in adj[node]:
                    if not seen[nxt]:
                        seen[nxt] = True
                        stack.append(nxt)
            if len(component) > max_size:
                continue
            act_cnt = sum(1 for c in component if active_list[c])
            if act_cnt == 0:
                continue
            if (float(act_cnt) / float(len(component))) < min_active_fraction:
                continue
            idx = torch.tensor(component, device=device, dtype=torch.long)
            act_idx = torch.tensor([c for c in component if active_list[c]], device=device, dtype=torch.long)
            mean_delta = out[act_idx].mean(dim=0, keepdim=True)
            out[idx] = (1.0 - blend) * out[idx] + blend * mean_delta
        return out

    def forward(
        self,
        *,
        ligand_pos: torch.Tensor,
        ligand_atom_state: torch.Tensor,
        ligand_batch: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        global_feat: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            ligand_pos.numel() == 0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
            or self.topk <= 0
            or self.radius <= 0.0
        ):
            return ligand_pos.new_zeros(ligand_pos.shape)

        device = ligand_pos.device
        dtype = ligand_pos.dtype
        protein_pos = protein_atom_pos.to(device=device, dtype=dtype)
        protein_type = protein_atom_type.to(device=device, dtype=torch.long)
        protein_batch = protein_atom_batch.to(device=device, dtype=torch.long)
        ligand_atom_state = ligand_atom_state.to(device=device, dtype=torch.long).clamp(
            0, self.ligand_type_emb.num_embeddings - 1
        )
        radii = VDW_RADII.to(device=device, dtype=dtype)

        lig_emb_all = self.ligand_type_emb(ligand_atom_state)
        global_node = self.global_proj(global_feat.to(device=device, dtype=dtype))[ligand_batch]
        out = ligand_pos.new_zeros(ligand_pos.shape)

        num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
        for graph_idx in range(num_graphs):
            lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                continue

            lig = ligand_pos[lig_idx]
            prot = protein_pos[prot_idx]
            diff = lig.unsqueeze(1) - prot.unsqueeze(0)
            dist = torch.norm(diff, dim=-1).clamp_min(1e-6)
            k = min(self.topk, int(prot_idx.numel()))
            nearest_dist, nearest_local = torch.topk(dist, k=k, dim=1, largest=False)
            valid = nearest_dist <= self.radius
            nearest_global = prot_idx[nearest_local]

            nearest_diff = torch.gather(
                diff,
                dim=1,
                index=nearest_local.unsqueeze(-1).expand(-1, -1, 3),
            )
            direction = nearest_diff / nearest_dist.unsqueeze(-1).clamp_min(1e-6)
            rbf = self._rbf(nearest_dist)
            prot_type = protein_type[nearest_global].clamp(0, self.protein_type_emb.num_embeddings - 1)
            prot_emb = self.protein_type_emb(prot_type)
            lig_emb = lig_emb_all[lig_idx].unsqueeze(1).expand(-1, k, -1)
            graph_emb = global_node[lig_idx].unsqueeze(1).expand(-1, k, -1)
            norm_dist = (nearest_dist / max(self.radius, 1e-6)).unsqueeze(-1)
            near_weight = ((self.radius - nearest_dist).clamp_min(0.0) / max(self.radius, 1e-6)).unsqueeze(-1)
            pair_feat = torch.cat([lig_emb, prot_emb, graph_emb, rbf, norm_dist, near_weight], dim=-1)

            raw = self.pair_mlp(pair_feat).squeeze(-1)
            learned_weight = (F.softplus(raw) - math.log(2.0)) * near_weight.squeeze(-1)
            lig_r = radii[ligand_atom_state[lig_idx].clamp(0, radii.numel() - 1)].view(-1, 1)
            prot_r = radii[prot_type.clamp(0, radii.numel() - 1)]
            allowed = (lig_r + prot_r - float(self.clash_margin)).clamp_min(1e-3)
            overlap = ((allowed - nearest_dist).clamp_min(0.0) / allowed).clamp(0.0, 1.0)
            base_weight = float(self.base_clash_strength) * overlap
            pair_weight = (base_weight + learned_weight).clamp_min(0.0)
            pair_weight = pair_weight.masked_fill(~valid, 0.0)
            delta = (pair_weight.unsqueeze(-1) * direction).sum(dim=1)
            norm = torch.norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
            if self.max_delta > 0.0:
                delta = delta * (float(self.max_delta) / norm).clamp(max=1.0)
            out[lig_idx] = delta

        active_mask = out.norm(dim=-1) > 1e-6
        if self.fragment_rigid_strength > 0.0:
            out = self._transport_by_fragments(
                delta=out,
                active_mask=active_mask,
                edge_index=edge_index,
                edge_probs=edge_probs,
                batch=ligand_batch,
                min_prob=float(self.fragment_rigid_min_prob),
                strength=float(self.fragment_rigid_strength),
                max_size=int(self.fragment_rigid_max_size),
                min_active_fraction=float(self.fragment_rigid_min_active_fraction),
            )
        if self.bond_preserve_strength > 0.0:
            out = self._smooth_by_bonds(
                delta=out,
                edge_index=edge_index,
                edge_probs=edge_probs,
                min_prob=float(self.bond_preserve_min_prob),
                strength=float(self.bond_preserve_strength),
                rounds=int(self.bond_preserve_rounds),
            )
        if self.max_delta > 0.0:
            norm = torch.norm(out, dim=-1, keepdim=True).clamp_min(1e-8)
            out = out * (float(self.max_delta) / norm).clamp(max=1.0)
        return torch.sigmoid(self.gate) * out


class PocketRBFLayerwiseCoordControlBranch(nn.Module):
    """
    Layer-wise coordinate-only protein control.

    This branch emits one equivariant coordinate residual per EGNN layer and
    does not directly update node or edge hidden states.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        hidden_dim: int,
        num_layers: int,
        radius: float = 5.0,
        topk: int = 32,
        rbf_bins: int = 32,
        protein_atom_types: int = 8,
        gate_init: float = -6.0,
        max_delta: float = 0.04,
        base_clash_strength: float = 0.0,
        clash_margin: float = 0.45,
        bond_preserve_strength: float = 0.0,
        bond_preserve_min_prob: float = 0.35,
        bond_preserve_rounds: int = 1,
        fragment_rigid_strength: float = 0.0,
        fragment_rigid_min_prob: float = 0.35,
        fragment_rigid_max_size: int = 8,
        fragment_rigid_min_active_fraction: float = 0.25,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.radius = float(radius)
        self.topk = int(topk)
        self.rbf_bins = int(rbf_bins)
        self.max_delta = float(max_delta)
        self.base_clash_strength = float(base_clash_strength)
        self.clash_margin = float(clash_margin)
        self.bond_preserve_strength = float(bond_preserve_strength)
        self.bond_preserve_min_prob = float(bond_preserve_min_prob)
        self.bond_preserve_rounds = int(bond_preserve_rounds)
        self.fragment_rigid_strength = float(fragment_rigid_strength)
        self.fragment_rigid_min_prob = float(fragment_rigid_min_prob)
        self.fragment_rigid_max_size = int(fragment_rigid_max_size)
        self.fragment_rigid_min_active_fraction = float(fragment_rigid_min_active_fraction)

        centers = torch.linspace(0.0, self.radius, self.rbf_bins)
        self.register_buffer("centers", centers)
        width = max(self.radius / max(self.rbf_bins, 1), 1e-6)
        self.gamma = 1.0 / (width**2)

        self.ligand_type_emb = nn.Embedding(int(node_dim), self.hidden_dim)
        self.protein_type_emb = nn.Embedding(int(protein_atom_types), self.hidden_dim)
        self.global_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        pair_dim = self.hidden_dim * 3 + self.rbf_bins + 2
        self.pair_base = nn.Sequential(
            nn.Linear(pair_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.layer_heads = nn.ModuleList([_make_zero_linear(self.hidden_dim, 1) for _ in range(self.num_layers)])
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

    def _rbf(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers.to(device=dist.device, dtype=dist.dtype)
        return torch.exp(-self.gamma * diff.pow(2))

    def _empty_controls(self, ligand_pos: torch.Tensor) -> list[torch.Tensor]:
        zero = ligand_pos.new_zeros(ligand_pos.shape)
        return [zero for _ in range(self.num_layers)]

    def forward(
        self,
        *,
        ligand_pos: torch.Tensor,
        ligand_atom_state: torch.Tensor,
        ligand_batch: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        global_feat: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_probs: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        if (
            ligand_pos.numel() == 0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
            or self.topk <= 0
            or self.radius <= 0.0
        ):
            return self._empty_controls(ligand_pos)

        device = ligand_pos.device
        dtype = ligand_pos.dtype
        protein_pos = protein_atom_pos.to(device=device, dtype=dtype)
        protein_type = protein_atom_type.to(device=device, dtype=torch.long)
        protein_batch = protein_atom_batch.to(device=device, dtype=torch.long)
        ligand_atom_state = ligand_atom_state.to(device=device, dtype=torch.long).clamp(
            0, self.ligand_type_emb.num_embeddings - 1
        )
        radii = VDW_RADII.to(device=device, dtype=dtype)

        lig_emb_all = self.ligand_type_emb(ligand_atom_state)
        global_node = self.global_proj(global_feat.to(device=device, dtype=dtype))[ligand_batch]
        outs = [ligand_pos.new_zeros(ligand_pos.shape) for _ in range(self.num_layers)]

        num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
        for graph_idx in range(num_graphs):
            lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                continue

            lig = ligand_pos[lig_idx]
            prot = protein_pos[prot_idx]
            diff = lig.unsqueeze(1) - prot.unsqueeze(0)
            dist = torch.norm(diff, dim=-1).clamp_min(1e-6)
            k = min(self.topk, int(prot_idx.numel()))
            nearest_dist, nearest_local = torch.topk(dist, k=k, dim=1, largest=False)
            valid = nearest_dist <= self.radius
            nearest_global = prot_idx[nearest_local]

            nearest_diff = torch.gather(
                diff,
                dim=1,
                index=nearest_local.unsqueeze(-1).expand(-1, -1, 3),
            )
            direction = nearest_diff / nearest_dist.unsqueeze(-1).clamp_min(1e-6)
            rbf = self._rbf(nearest_dist)
            prot_type = protein_type[nearest_global].clamp(0, self.protein_type_emb.num_embeddings - 1)
            prot_emb = self.protein_type_emb(prot_type)
            lig_emb = lig_emb_all[lig_idx].unsqueeze(1).expand(-1, k, -1)
            graph_emb = global_node[lig_idx].unsqueeze(1).expand(-1, k, -1)
            norm_dist = (nearest_dist / max(self.radius, 1e-6)).unsqueeze(-1)
            near_weight = ((self.radius - nearest_dist).clamp_min(0.0) / max(self.radius, 1e-6)).unsqueeze(-1)
            pair_feat = torch.cat([lig_emb, prot_emb, graph_emb, rbf, norm_dist, near_weight], dim=-1)
            pair_base = self.pair_base(pair_feat)

            lig_r = radii[ligand_atom_state[lig_idx].clamp(0, radii.numel() - 1)].view(-1, 1)
            prot_r = radii[prot_type.clamp(0, radii.numel() - 1)]
            allowed = (lig_r + prot_r - float(self.clash_margin)).clamp_min(1e-3)
            overlap = ((allowed - nearest_dist).clamp_min(0.0) / allowed).clamp(0.0, 1.0)
            base_weight = float(self.base_clash_strength) * overlap

            for layer_idx, head in enumerate(self.layer_heads):
                raw = head(pair_base).squeeze(-1)
                learned_weight = (F.softplus(raw) - math.log(2.0)) * near_weight.squeeze(-1)
                pair_weight = (base_weight + learned_weight).clamp_min(0.0)
                pair_weight = pair_weight.masked_fill(~valid, 0.0)
                delta = (pair_weight.unsqueeze(-1) * direction).sum(dim=1)
                norm = torch.norm(delta, dim=-1, keepdim=True).clamp_min(1e-8)
                if self.max_delta > 0.0:
                    delta = delta * (float(self.max_delta) / norm).clamp(max=1.0)
                outs[layer_idx][lig_idx] = delta

        scale = torch.sigmoid(self.gate)
        smoothed = []
        for out in outs:
            active_mask = out.norm(dim=-1) > 1e-6
            if self.fragment_rigid_strength > 0.0:
                out = PocketRBFCoordControlBranch._transport_by_fragments(
                    delta=out,
                    active_mask=active_mask,
                    edge_index=edge_index,
                    edge_probs=edge_probs,
                    batch=ligand_batch,
                    min_prob=float(self.fragment_rigid_min_prob),
                    strength=float(self.fragment_rigid_strength),
                    max_size=int(self.fragment_rigid_max_size),
                    min_active_fraction=float(self.fragment_rigid_min_active_fraction),
                )
            if self.bond_preserve_strength > 0.0:
                out = PocketRBFCoordControlBranch._smooth_by_bonds(
                    delta=out,
                    edge_index=edge_index,
                    edge_probs=edge_probs,
                    min_prob=float(self.bond_preserve_min_prob),
                    strength=float(self.bond_preserve_strength),
                    rounds=int(self.bond_preserve_rounds),
                )
            if self.max_delta > 0.0:
                norm = torch.norm(out, dim=-1, keepdim=True).clamp_min(1e-8)
                out = out * (float(self.max_delta) / norm).clamp(max=1.0)
            smoothed.append(scale * out)
        return smoothed


class RigidPoseCorrectionHead(nn.Module):
    """
    Molecule-level rigid translation head for protein clash correction.

    This predicts one translation vector per ligand graph. Applying the same
    translation to every atom preserves all internal bond lengths, bond angles,
    and molecular topology by construction.
    """

    def __init__(
        self,
        *,
        node_dim: int,
        global_dim: int,
        hidden_dim: int,
        radius: float = 6.0,
        topk: int = 32,
        protein_atom_types: int = 8,
        gate_init: float = -3.0,
        max_delta: float = 0.44,
        clash_margin: float = 0.45,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.radius = float(radius)
        self.topk = int(topk)
        self.max_delta = float(max_delta)
        self.clash_margin = float(clash_margin)

        self.ligand_type_emb = nn.Embedding(int(node_dim), self.hidden_dim // 2)
        self.protein_type_emb = nn.Embedding(int(protein_atom_types), self.hidden_dim // 2)
        self.global_proj = nn.Sequential(
            nn.Linear(int(global_dim), self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # 3 xyz + 1 min_sdf + 1 mean_sdf + 1 clash_frac + 1 density proxy
        atom_feat_dim = self.hidden_dim + 7
        self.atom_mlp = nn.Sequential(
            nn.Linear(atom_feat_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.graph_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim * 2 + 7, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 3),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

        # Start as a no-op when loaded on top of existing checkpoints.
        nn.init.zeros_(self.graph_mlp[-1].weight)
        nn.init.zeros_(self.graph_mlp[-1].bias)

    def forward(
        self,
        *,
        ligand_pos: torch.Tensor,
        ligand_atom_state: torch.Tensor,
        ligand_batch: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        global_feat: torch.Tensor,
    ) -> torch.Tensor:
        num_graphs = int(global_feat.size(0))
        if (
            ligand_pos.numel() == 0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
        ):
            return ligand_pos.new_zeros((num_graphs, 3))

        device = ligand_pos.device
        dtype = ligand_pos.dtype
        protein_pos = protein_atom_pos.to(device=device, dtype=dtype)
        protein_type = protein_atom_type.to(device=device, dtype=torch.long).clamp(0, self.protein_type_emb.num_embeddings - 1)
        protein_batch = protein_atom_batch.to(device=device, dtype=torch.long)
        ligand_type = ligand_atom_state.to(device=device, dtype=torch.long).clamp(0, self.ligand_type_emb.num_embeddings - 1)
        radii = VDW_RADII.to(device=device, dtype=dtype)

        graph_global = self.global_proj(global_feat.to(device=device, dtype=dtype))
        graph_sum = ligand_pos.new_zeros((num_graphs, self.hidden_dim))
        graph_count = ligand_pos.new_zeros((num_graphs, 1))
        graph_stats = ligand_pos.new_zeros((num_graphs, 6))

        for graph_idx in range(num_graphs):
            lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if lig_idx.numel() == 0 or prot_idx.numel() == 0:
                continue

            lig = ligand_pos[lig_idx]
            prot = protein_pos[prot_idx]
            diff = lig.unsqueeze(1) - prot.unsqueeze(0)
            dist = torch.norm(diff, dim=-1).clamp_min(1e-6)
            nearest_dist, nearest_local = dist.min(dim=1)
            nearest_global = prot_idx[nearest_local]
            nearest_diff = diff[torch.arange(int(lig_idx.numel()), device=device), nearest_local]
            nearest_dir = nearest_diff / nearest_dist.view(-1, 1).clamp_min(1e-6)

            lig_r = radii[ligand_type[lig_idx].clamp(0, radii.numel() - 1)]
            prot_r = radii[protein_type[nearest_global].clamp(0, radii.numel() - 1)]
            sdf = nearest_dist - (lig_r + prot_r - float(self.clash_margin))
            violation = (-sdf).clamp_min(0.0)
            clash_frac = (sdf < 0.0).to(dtype=dtype).mean()

            lig_emb = self.ligand_type_emb(ligand_type[lig_idx])
            prot_emb = self.protein_type_emb(protein_type[nearest_global])
            density_proxy = torch.exp(-torch.norm(lig, dim=-1, keepdim=True) / max(self.radius, 1e-6))
            atom_scalar = torch.cat(
                [
                    (lig / max(self.radius, 1e-6)).clamp(-2.0, 2.0),
                    sdf.clamp(-3.0, 3.0).view(-1, 1) / 3.0,
                    violation.view(-1, 1),
                    torch.full((int(lig_idx.numel()), 1), float(clash_frac.item()), device=device, dtype=dtype),
                    density_proxy,
                ],
                dim=-1,
            )
            atom_feat = self.atom_mlp(torch.cat([lig_emb, prot_emb, atom_scalar], dim=-1))
            weights = (violation + 0.05).view(-1, 1)
            graph_sum[graph_idx] = (atom_feat * weights).sum(dim=0) / weights.sum().clamp_min(1e-6)
            graph_count[graph_idx, 0] = float(lig_idx.numel())
            graph_stats[graph_idx] = torch.stack(
                [
                    sdf.min(),
                    sdf.mean(),
                    clash_frac,
                    violation.max(),
                    violation.mean(),
                    torch.norm((nearest_dir * violation.view(-1, 1)).sum(dim=0)),
                ]
            )

        count_scaled = (graph_count / 64.0).clamp(0.0, 2.0)
        graph_input = torch.cat([graph_sum, graph_global, graph_stats, count_scaled], dim=-1)
        delta = torch.tanh(self.graph_mlp(graph_input)) * float(self.max_delta)
        return torch.sigmoid(self.gate) * delta
