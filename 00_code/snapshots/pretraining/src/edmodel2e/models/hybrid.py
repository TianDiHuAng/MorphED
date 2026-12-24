from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..postprocess import repair_generated_batch
from ..diffusion.continuous import GaussianDiffuser
from ..diffusion.discrete import CategoricalDiffuser, index_to_log_onehot, log_sample_categorical
from .density import DensityEncoder3D, compute_density_center, sample_volume_directional_shell_features
from .geometry import min_distance_window_loss
from .gnn import GraphDenoiser, radius_graph
from .pocket_control import PocketControlBranch
from .pocket_fields import (
    apply_clashsafe_guidance,
    apply_pocket_guidance,
    apply_protein_atom_clash_projection,
    build_ligand_support_fields,
    build_pocket_fields,
    low_density_protein_atom_clash_loss,
    pocket_field_losses,
    protein_atom_clash_loss,
)


COVALENT_RADII = torch.tensor([0.76, 0.71, 0.66, 0.57, 1.07, 1.05, 1.02, 1.20], dtype=torch.float32)
BOND_LENGTH_SCALE = torch.tensor([1.00, 1.00, 0.92, 0.85, 0.93], dtype=torch.float32)
BOND_ORDER_VALUES = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5], dtype=torch.float32)
MAX_VALENCE_BY_ATOM_TYPE = torch.tensor([4.0, 3.0, 2.0, 1.0, 5.0, 6.0, 1.0, 1.0], dtype=torch.float32)
COUNT_ED_REL_THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
COUNT_ED_ABS_THRESHOLDS = (0.25, 0.50, 0.75, 1.00)
COUNT_ED_FEATURE_DIM = len(COUNT_ED_REL_THRESHOLDS) + len(COUNT_ED_ABS_THRESHOLDS) + 6


def count_ed_features_from_volume(cctbx: torch.Tensor) -> torch.Tensor:
    """Small ED statistics block for atom-count prediction."""
    flat = cctbx.detach().to(dtype=torch.float32).clamp_min(0.0).flatten(1)
    if flat.numel() == 0:
        return torch.zeros((int(cctbx.size(0)), COUNT_ED_FEATURE_DIM), device=cctbx.device, dtype=torch.float32)

    num_voxels = max(int(flat.size(1)), 1)
    vmax = flat.amax(dim=1)
    pos_mask = flat > 0.0
    pos_count = pos_mask.sum(dim=1).to(dtype=flat.dtype).clamp_min(1.0)
    sum_pos = flat.sum(dim=1)
    features = []

    for threshold in COUNT_ED_REL_THRESHOLDS:
        cutoff = vmax.view(-1, 1) * float(threshold)
        features.append((flat > cutoff).to(dtype=flat.dtype).mean(dim=1))
    for threshold in COUNT_ED_ABS_THRESHOLDS:
        features.append((flat > float(threshold)).to(dtype=flat.dtype).mean(dim=1))

    rel_010 = vmax.view(-1, 1) * 0.10
    features.extend(
        [
            vmax,
            sum_pos / float(num_voxels),
            (flat * (flat > rel_010).to(dtype=flat.dtype)).sum(dim=1) / float(num_voxels),
            sum_pos / pos_count,
            torch.quantile(flat, 0.95, dim=1),
            torch.quantile(flat, 0.99, dim=1),
        ]
    )
    out = torch.stack(features, dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def complete_graph_undirected_from_ptr(ptr: torch.Tensor) -> torch.Tensor:
    edges = []
    for graph_idx in range(int(ptr.numel()) - 1):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        num_nodes = end - start
        if num_nodes <= 1:
            continue
        nodes = torch.arange(start, end, device=ptr.device, dtype=torch.long)
        pair_idx = torch.combinations(nodes, r=2)
        edges.append(pair_idx.t())
    if not edges:
        return torch.zeros((2, 0), device=ptr.device, dtype=torch.long)
    return torch.cat(edges, dim=1)


def bond_offsets_from_counts(counts: torch.Tensor) -> torch.Tensor:
    per_graph = counts * (counts - 1) // 2
    offsets = torch.zeros_like(counts)
    if counts.numel() > 1:
        offsets[1:] = torch.cumsum(per_graph[:-1], dim=0)
    return offsets


def packed_undir_index(local_a: torch.Tensor, local_b: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    base = local_a * (n - 1) - (local_a * (local_a - 1)) // 2
    return base + (local_b - local_a - 1)


def bond_index_from_global_pairs(
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    counts: torch.Tensor,
    bond_offsets: torch.Tensor,
) -> torch.Tensor:
    graph_idx = batch[u]
    start = ptr[graph_idx]
    local_u = u - start
    local_v = v - start
    a = torch.minimum(local_u, local_v)
    b = torch.maximum(local_u, local_v)
    n = counts[graph_idx]
    return bond_offsets[graph_idx] + packed_undir_index(a, b, n)


def canonicalize_undirected_edges(
    *,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_logits: torch.Tensor | None = None,
    num_nodes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if edge_index.numel() == 0:
        return edge_index, edge_type, edge_logits

    row = torch.minimum(edge_index[0], edge_index[1])
    col = torch.maximum(edge_index[0], edge_index[1])
    canon = torch.stack([row, col], dim=0)
    if num_nodes is None:
        num_nodes = int(col.max().item()) + 1 if col.numel() else 0
    keys = row.to(dtype=torch.long) * int(max(num_nodes, 1)) + col.to(dtype=torch.long)
    sort_idx = torch.argsort(keys)
    canon = canon[:, sort_idx]
    edge_type = edge_type[sort_idx]
    edge_logits = edge_logits[sort_idx] if edge_logits is not None else None
    return canon, edge_type, edge_logits


def bond_reference_lengths(
    *,
    atom_types_u: torch.Tensor,
    atom_types_v: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    radii = COVALENT_RADII.to(device=device)
    scales = BOND_LENGTH_SCALE.to(device=device)
    base = radii[atom_types_u] + radii[atom_types_v]  # [E]
    return base.unsqueeze(-1) * scales.view(1, -1)  # [E,5]


def edge_distance_prior_scores(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    sigma_scale: float = 0.12,
    no_bond_margin_scale: float = 1.25,
) -> torch.Tensor:
    if edge_index.numel() == 0:
        return x.new_zeros((0, BOND_LENGTH_SCALE.numel()))

    row, col = edge_index
    dist = torch.norm(x[row] - x[col], dim=-1).clamp_min(1e-6)  # [E]
    ref = bond_reference_lengths(
        atom_types_u=atom_types[row],
        atom_types_v=atom_types[col],
        device=x.device,
    )  # [E,5]
    sigma = (float(sigma_scale) * ref[:, 1:]).clamp_min(0.08)
    bond_scores = -((dist.unsqueeze(-1) - ref[:, 1:]) / sigma).pow(2)  # [E,4]

    single_ref = ref[:, 1]
    sigma0 = (float(sigma_scale) * single_ref).clamp_min(0.08)
    cutoff = single_ref * float(no_bond_margin_scale)
    no_bond_score = ((dist - cutoff) / sigma0).clamp(min=-2.0, max=2.0).unsqueeze(-1)  # [E,1]
    return torch.cat([no_bond_score, bond_scores], dim=-1)  # [E,5]


def edge_triangle_prior_scores(
    *,
    edge_index: torch.Tensor,
    edge_logits: torch.Tensor,
    ptr: torch.Tensor,
) -> torch.Tensor:
    if edge_index.numel() == 0 or edge_logits.numel() == 0 or ptr.numel() <= 1:
        return edge_logits.new_zeros(edge_logits.shape)

    pred_edge_type = edge_logits.argmax(dim=-1).to(dtype=torch.long)
    scores = edge_logits.new_zeros(edge_logits.shape)
    atom_counts = (ptr[1:] - ptr[:-1]).tolist()
    edge_offsets = [0]
    for count in atom_counts:
        edge_offsets.append(edge_offsets[-1] + (int(count) * (int(count) - 1)) // 2)

    for graph_idx, count in enumerate(atom_counts):
        n = int(count)
        if n < 3:
            continue
        start = int(ptr[graph_idx].item())
        e0 = int(edge_offsets[graph_idx])
        e1 = int(edge_offsets[graph_idx + 1])
        if e1 <= e0:
            continue

        local_edges = edge_index[:, e0:e1] - start
        local_types = pred_edge_type[e0:e1]
        bonded = local_types > 0
        if int(bonded.sum().item()) < 2:
            continue

        adj = torch.zeros((n, n), device=edge_logits.device, dtype=torch.bool)
        bonded_edges = local_edges[:, bonded]
        adj[bonded_edges[0], bonded_edges[1]] = True
        adj[bonded_edges[1], bonded_edges[0]] = True

        common_neighbor = (adj[local_edges[0]] & adj[local_edges[1]]).any(dim=1)
        if not bool(common_neighbor.any()):
            continue

        tri = common_neighbor.to(dtype=edge_logits.dtype)
        scores[e0:e1, 0] = tri
        scores[e0:e1, 1:] = -tri.unsqueeze(-1)

    return scores


def expected_valence_penalty(
    *,
    edge_logits: torch.Tensor,
    edge_index: torch.Tensor,
    atom_types: torch.Tensor,
    node_batch: torch.Tensor,
    graph_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or edge_index.numel() == 0 or atom_types.numel() == 0:
        return atom_types.new_zeros((), dtype=torch.float32)
    order_values = BOND_ORDER_VALUES.to(device=edge_logits.device, dtype=edge_logits.dtype)
    probs = torch.softmax(edge_logits, dim=-1)
    expected_orders = probs @ order_values[: probs.size(-1)]
    valence = torch.zeros(atom_types.numel(), device=edge_logits.device, dtype=edge_logits.dtype)
    row, col = edge_index
    valence.index_add_(0, row, expected_orders)
    valence.index_add_(0, col, expected_orders)
    vmax = MAX_VALENCE_BY_ATOM_TYPE.to(device=edge_logits.device, dtype=edge_logits.dtype)[
        atom_types.clamp(min=0, max=MAX_VALENCE_BY_ATOM_TYPE.numel() - 1)
    ]
    values = F.relu(valence - vmax).pow(2)
    if graph_weights is None:
        return values.mean()
    weights = graph_weights[node_batch].to(dtype=edge_logits.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def bond_budget_penalty(
    *,
    edge_logits: torch.Tensor,
    bond_labels: torch.Tensor,
    edge_batch: torch.Tensor,
    graph_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or bond_labels.numel() == 0 or edge_batch.numel() == 0:
        return edge_logits.new_zeros(())
    order_values = BOND_ORDER_VALUES.to(device=edge_logits.device, dtype=edge_logits.dtype)
    probs = torch.softmax(edge_logits, dim=-1)
    pred_orders = probs @ order_values[: probs.size(-1)]
    true_orders = order_values[bond_labels.clamp(min=0, max=order_values.numel() - 1)]
    num_graphs = int(edge_batch.max().item()) + 1 if edge_batch.numel() else 0
    if num_graphs <= 0:
        return edge_logits.new_zeros(())
    pred_total = torch.zeros(num_graphs, device=edge_logits.device, dtype=edge_logits.dtype)
    true_total = torch.zeros(num_graphs, device=edge_logits.device, dtype=edge_logits.dtype)
    pred_total.index_add_(0, edge_batch, pred_orders)
    true_total.index_add_(0, edge_batch, true_orders)
    values = ((pred_total - true_total) / true_total.clamp_min(1.0)).pow(2)
    if graph_weights is None:
        return values.mean()
    weights = graph_weights.to(device=edge_logits.device, dtype=edge_logits.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


class HybridEDDiffusion(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        bond_dim: int,
        num_timesteps: int,
        beta_schedule: str,
        v_beta_schedule: str,
        hidden_dim: int,
        num_layers: int,
        cutoff: float,
        density_dim: int,
        protein_density_dim: int | None = None,
        size_min_n: int = 1,
        size_max_n: int = 128,
        local_density_radii: list[float] | None = None,
        local_density_num_directions: int = 14,
        cfg_dropout_prob: float = 0.0,
        grid_extent: float = 12.0,
        min_distance_scale: float = 0.8,
        sample_step_mode: str = "posterior",
        discrete_sample_impl: str = "legacy_buggy_gumbel",
        discrete_init_mode: str = "dense_random",
        enable_pocket_adapter: bool = False,
        enable_pocket_control_branch: bool = False,
        pocket_control_zero_init: bool = True,
        pocket_gate_init: float = -5.0,
        pocket_excluded_threshold: float = 0.2,
        pocket_excluded_radius_vox: int = 1,
        pocket_contact_radius_vox: int = 3,
        pocket_boundary_margin: float = 2.0,
        enable_count_ed_features: bool = False,
    ):
        super().__init__()
        self.node_dim = int(node_dim)
        self.bond_dim = int(bond_dim)
        self.num_timesteps = int(num_timesteps)
        self.cutoff = float(cutoff)
        self.size_min_n = int(size_min_n)
        self.size_max_n = int(size_max_n)
        self.local_density_radii = list(local_density_radii or [1.5, 3.0, 4.5])
        self.local_density_num_directions = int(local_density_num_directions)
        self.cfg_dropout_prob = float(cfg_dropout_prob)
        self.grid_extent = float(grid_extent)
        self.min_distance_scale = float(min_distance_scale)
        self.sample_step_mode = str(sample_step_mode)
        self.discrete_sample_impl = str(discrete_sample_impl)
        self.discrete_init_mode = str(discrete_init_mode)
        self.enable_pocket_adapter = bool(enable_pocket_adapter)
        self.enable_pocket_control_branch = bool(enable_pocket_control_branch)
        self.pocket_excluded_threshold = float(pocket_excluded_threshold)
        self.pocket_excluded_radius_vox = int(pocket_excluded_radius_vox)
        self.pocket_contact_radius_vox = int(pocket_contact_radius_vox)
        self.pocket_boundary_margin = float(pocket_boundary_margin)
        self.enable_count_ed_features = bool(enable_count_ed_features)
        if self.size_max_n < self.size_min_n:
            raise ValueError(f"size_max_n must be >= size_min_n, got {self.size_max_n} < {self.size_min_n}")
        if self.local_density_num_directions <= 0:
            raise ValueError("local_density_num_directions must be > 0")
        if self.sample_step_mode not in {"posterior", "renoise_clean"}:
            raise ValueError(
                f"sample_step_mode must be 'posterior' or 'renoise_clean', got {self.sample_step_mode!r}"
            )
        if self.discrete_init_mode not in {"dense_random", "no_bond_sparse"}:
            raise ValueError(
                f"discrete_init_mode must be 'dense_random' or 'no_bond_sparse', got {self.discrete_init_mode!r}"
            )

        self.pos_diffuser = GaussianDiffuser(self.num_timesteps, schedule=beta_schedule)
        self.node_diffuser = CategoricalDiffuser(
            num_classes=self.node_dim,
            timesteps=self.num_timesteps,
            schedule=v_beta_schedule,
            sample_impl=self.discrete_sample_impl,
        )
        self.edge_diffuser = CategoricalDiffuser(
            num_classes=self.bond_dim,
            timesteps=self.num_timesteps,
            schedule=v_beta_schedule,
            sample_impl=self.discrete_sample_impl,
        )

        self.density_enc = DensityEncoder3D(out_dim=density_dim)
        protein_dim = int(protein_density_dim or density_dim)
        self.protein_enc = DensityEncoder3D(out_dim=protein_dim)
        self.protein_proj = nn.Conv3d(protein_dim, density_dim, kernel_size=1)
        self.pocket_fusion = nn.Sequential(
            nn.Conv3d(density_dim * 3, density_dim, kernel_size=1),
            nn.GroupNorm(8, density_dim),
            nn.SiLU(),
            nn.Conv3d(density_dim, density_dim, kernel_size=1),
        )
        self.pocket_only_adapter = nn.Sequential(
            nn.Conv3d(density_dim, density_dim, kernel_size=1),
            nn.GroupNorm(8, density_dim),
            nn.SiLU(),
            nn.Conv3d(density_dim, density_dim, kernel_size=1),
        )
        self.pocket_gate = nn.Parameter(torch.tensor(float(pocket_gate_init), dtype=torch.float32))
        self.cond_pool = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(density_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        shell_mult = 1 + len(self.local_density_radii) * self.local_density_num_directions
        self.node_local_cond_proj = nn.Sequential(
            nn.Linear(density_dim * shell_mult, density_dim),
            nn.SiLU(),
            nn.Linear(density_dim, density_dim),
        )
        self.edge_local_cond_proj = nn.Sequential(
            nn.Linear(density_dim * shell_mult, density_dim),
            nn.SiLU(),
            nn.Linear(density_dim, density_dim),
        )
        size_bins = self.size_max_n - self.size_min_n + 1
        self.size_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, size_bins),
        )
        self.count_ed_feature_proj = nn.Sequential(
            nn.Linear(COUNT_ED_FEATURE_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.count_ed_feature_proj[-1].weight)
        nn.init.zeros_(self.count_ed_feature_proj[-1].bias)
        self.denoiser = GraphDenoiser(
            node_dim=self.node_dim,
            bond_dim=self.bond_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            cutoff=self.cutoff,
            time_dim=hidden_dim,
            cond_dim=density_dim,
        )
        self.pocket_control = PocketControlBranch(
            cond_dim=density_dim,
            global_dim=hidden_dim,
            hidden_dim=hidden_dim,
            edge_dim=hidden_dim,
            num_layers=num_layers,
            zero_init=bool(pocket_control_zero_init),
        )

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.pos_diffuser.to(next(self.parameters()).device)
        return self

    def set_discrete_sample_impl(self, sample_impl: str) -> None:
        self.discrete_sample_impl = str(sample_impl)
        self.node_diffuser.set_sample_impl(sample_impl)
        self.edge_diffuser.set_sample_impl(sample_impl)

    def set_discrete_init_mode(self, discrete_init_mode: str) -> None:
        discrete_init_mode = str(discrete_init_mode)
        if discrete_init_mode not in {"dense_random", "no_bond_sparse"}:
            raise ValueError(
                f"discrete_init_mode must be 'dense_random' or 'no_bond_sparse', got {discrete_init_mode!r}"
            )
        self.discrete_init_mode = discrete_init_mode

    def _disc_time_weight(
        self,
        *,
        mode: str,
        t: torch.Tensor,
        batch: torch.Tensor,
        w_min: float,
        w_max: float,
    ) -> torch.Tensor | None:
        if mode in ("none", "", None, False):
            return None
        if mode != "linear":
            raise ValueError(f"Unsupported discrete time weighting mode: {mode}")
        denom = max(self.num_timesteps - 1, 1)
        weights = 1.0 - t.float() / float(denom)
        weights = float(w_min) + (float(w_max) - float(w_min)) * weights
        return weights[batch]

    def _apply_edge_loss_weighting(
        self,
        *,
        edge_raw: torch.Tensor,
        edge_logits: torch.Tensor,
        bond_labels: torch.Tensor,
        device: torch.device,
        edge_focal_alpha: torch.Tensor | list[float] | None,
        edge_focal_gamma: float,
    ) -> torch.Tensor:
        if edge_raw.numel() == 0:
            return edge_raw

        use_focal = (edge_focal_alpha is not None) or (float(edge_focal_gamma) > 0.0)
        if use_focal:
            if edge_focal_alpha is not None:
                alpha = torch.as_tensor(edge_focal_alpha, device=device, dtype=edge_raw.dtype)
                if alpha.numel() != self.bond_dim:
                    raise ValueError(f"edge_focal_alpha must have {self.bond_dim} elements, got {alpha.numel()}")
                edge_raw = edge_raw * alpha[bond_labels]

            if float(edge_focal_gamma) > 0.0:
                probs = torch.softmax(edge_logits, dim=-1)
                pt = probs.gather(1, bond_labels.view(-1, 1)).squeeze(1).clamp(1e-6, 1.0)
                edge_raw = edge_raw * (1.0 - pt).pow(float(edge_focal_gamma))
            return edge_raw

        class_counts = torch.bincount(bond_labels, minlength=self.bond_dim).float()
        class_freq = class_counts / bond_labels.numel()
        inv_freq = 1.0 / (class_freq + 0.05)
        inv_freq = inv_freq / inv_freq.mean()
        return edge_raw * inv_freq[bond_labels]

    def _encode_condition(
        self,
        cctbx: torch.Tensor,
        *,
        protein_cctbx: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
        cfg_drop: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if cfg_drop:
            cctbx = torch.zeros_like(cctbx)
            if protein_cctbx is not None:
                protein_cctbx = torch.zeros_like(protein_cctbx)
        ligand_feat = self.density_enc(cctbx)
        if enable_protein_condition and protein_cctbx is not None:
            protein_feat = self.protein_proj(self.protein_enc(protein_cctbx))
            if self.enable_pocket_adapter:
                inter_feat = ligand_feat * protein_feat
                delta = self.pocket_fusion(torch.cat([ligand_feat, protein_feat, inter_feat], dim=1))
                gated_delta = torch.sigmoid(self.pocket_gate) * delta
                ligand_present = (cctbx.abs().flatten(1).mean(dim=1) > 1e-8).to(dtype=ligand_feat.dtype)
                ligand_present = ligand_present.view(ligand_feat.size(0), 1, 1, 1, 1)
                fused_ligand_pocket = ligand_feat + gated_delta
                fused_pocket_only = self.pocket_only_adapter(protein_feat)
                fused = ligand_present * fused_ligand_pocket + (1.0 - ligand_present) * fused_pocket_only
            elif self.enable_pocket_control_branch:
                fused = ligand_feat
            else:
                fused = ligand_feat + protein_feat
        else:
            fused = ligand_feat
        density_center = compute_density_center(volume=cctbx, grid_extent=self.grid_extent)
        return fused, self.cond_pool(fused), density_center

    def _sample_local_density_features(
        self,
        *,
        cond_volume: torch.Tensor,
        points_xyz: torch.Tensor,
        batch: torch.Tensor,
        is_edge: bool,
    ) -> torch.Tensor:
        shell_feat = sample_volume_directional_shell_features(
            volume=cond_volume,
            centers_xyz=points_xyz,
            batch=batch,
            radii=self.local_density_radii,
            grid_extent=self.grid_extent,
            num_directions=self.local_density_num_directions,
        )
        proj = self.edge_local_cond_proj if is_edge else self.node_local_cond_proj
        return proj(shell_feat)

    def _ligand_only_pooled_condition(
        self,
        *,
        cctbx: torch.Tensor,
    ) -> torch.Tensor:
        ligand_feat = self.density_enc(cctbx)
        return self.cond_pool(ligand_feat)

    def _protein_condition_features(
        self,
        *,
        protein_cctbx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        protein_feat = self.protein_proj(self.protein_enc(protein_cctbx))
        return protein_feat, self.cond_pool(protein_feat)

    def _size_logits_from_condition(
        self,
        *,
        cctbx: torch.Tensor,
        protein_cctbx: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
    ) -> torch.Tensor:
        ligand_present = (cctbx.abs().flatten(1).mean(dim=1) > 1e-8)
        if bool(ligand_present.any()):
            # Atom-count should be driven by ligand ED when ligand density is present.
            # Detach to prevent count loss from pushing the shared generation condition.
            pooled = self._ligand_only_pooled_condition(cctbx=cctbx).detach()
            if not bool(ligand_present.all()):
                _, pooled_fused, _ = self._encode_condition(
                    cctbx,
                    protein_cctbx=protein_cctbx,
                    enable_protein_condition=enable_protein_condition,
                    cfg_drop=False,
                )
                pooled_fused = pooled_fused.detach()
                mask = ligand_present.to(dtype=pooled.dtype).view(pooled.size(0), 1)
                pooled = mask * pooled + (1.0 - mask) * pooled_fused
        else:
            _, pooled, _ = self._encode_condition(
                cctbx,
                protein_cctbx=protein_cctbx,
                enable_protein_condition=enable_protein_condition,
                cfg_drop=False,
            )
            pooled = pooled.detach()
        if self.enable_count_ed_features:
            count_features = count_ed_features_from_volume(cctbx).to(device=pooled.device, dtype=pooled.dtype)
            pooled = pooled + self.count_ed_feature_proj(count_features)
        return self.size_head(pooled)

    def _predict_clean_from_noisy_state(
        self,
        *,
        x_noisy: torch.Tensor,
        vt_node: torch.Tensor,
        vt_edge: torch.Tensor,
        t: torch.Tensor,
        batch_index: torch.Tensor,
        ptr: torch.Tensor,
        counts: torch.Tensor,
        bond_offsets: torch.Tensor,
        edge_index_complete: torch.Tensor,
        cond_volume: torch.Tensor,
        cond_graph: torch.Tensor,
        density_center: torch.Tensor,
        protein_cond_volume: torch.Tensor | None = None,
        protein_cond_graph: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_index_mp = radius_graph(x_noisy, r=self.cutoff, batch=batch_index)
        x_abs = x_noisy + density_center[batch_index]
        if edge_index_mp.numel() > 0:
            row, col = edge_index_mp
            bond_idx_mp = bond_index_from_global_pairs(
                row,
                col,
                batch=batch_index,
                ptr=ptr,
                counts=counts,
                bond_offsets=bond_offsets,
            )
            vt_edge_mp = vt_edge[bond_idx_mp]
            midpoints = 0.5 * (x_abs[row] + x_abs[col])
        else:
            bond_idx_mp = torch.zeros((0,), device=x_noisy.device, dtype=torch.long)
            vt_edge_mp = torch.zeros((0,), device=x_noisy.device, dtype=torch.long)

        node_cond = self._sample_local_density_features(
            cond_volume=cond_volume,
            points_xyz=x_abs,
            batch=batch_index,
            is_edge=False,
        )

        node_layer_control = None
        edge_layer_control = None
        if (
            self.enable_pocket_control_branch
            and protein_cond_volume is not None
            and protein_cond_graph is not None
        ):
            node_pocket_cond = self._sample_local_density_features(
                cond_volume=protein_cond_volume,
                points_xyz=x_abs,
                batch=batch_index,
                is_edge=False,
            )
            if edge_index_complete.numel() > 0:
                edge_row_complete, edge_col_complete = edge_index_complete
                edge_midpoints_complete = 0.5 * (x_abs[edge_row_complete] + x_abs[edge_col_complete])
                edge_pocket_cond = self._sample_local_density_features(
                    cond_volume=protein_cond_volume,
                    points_xyz=edge_midpoints_complete,
                    batch=batch_index[edge_row_complete],
                    is_edge=True,
                )
                edge_control_batch = batch_index[edge_row_complete]
            else:
                edge_pocket_cond = x_noisy.new_zeros((0, protein_cond_volume.size(1)))
                edge_control_batch = torch.zeros((0,), device=x_noisy.device, dtype=torch.long)
            node_layer_control, edge_layer_control = self.pocket_control(
                node_local_feat=node_pocket_cond,
                edge_local_feat=edge_pocket_cond,
                global_feat=protein_cond_graph,
                node_batch=batch_index,
                edge_batch=edge_control_batch,
            )

        return self.denoiser(
            x_noisy=x_noisy,
            h_noisy=F.one_hot(vt_node, self.node_dim).float(),
            node_cond=node_cond,
            edge_index=edge_index_mp,
            edge_attr_noisy=F.one_hot(vt_edge_mp, self.bond_dim).float(),
            edge_cond=self._sample_local_density_features(
                cond_volume=cond_volume,
                points_xyz=midpoints if edge_index_mp.numel() > 0 else x_noisy.new_zeros((0, 3)),
                batch=batch_index[row] if edge_index_mp.numel() > 0 else torch.zeros((0,), device=x_noisy.device, dtype=torch.long),
                is_edge=True,
            ) if edge_index_mp.numel() > 0 else x_noisy.new_zeros((0, cond_volume.size(1))),
            bond_idx_mp=bond_idx_mp,
            edge_index_complete=edge_index_complete,
            edge_attr_noisy_complete=F.one_hot(vt_edge, self.bond_dim).float(),
            t_float=t.float() / float(self.num_timesteps),
            batch=batch_index,
            cond_graph=cond_graph,
            node_layer_control=node_layer_control,
            edge_layer_control=edge_layer_control,
        )

    def _sample_prev_positions(
        self,
        *,
        pred_x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.sample_step_mode == "posterior":
            mean = self.pos_diffuser.q_posterior_mean(pred_x0, xt, t, batch)
            log_var = self.pos_diffuser.posterior_logvar[t][batch].unsqueeze(-1)
            sampled = mean + torch.exp(0.5 * log_var) * torch.randn_like(xt)
            is0 = (t == 0)[batch].unsqueeze(-1)
            return torch.where(is0, mean, sampled)

        t_prev = (t - 1).clamp_min(0)
        renoised = self.pos_diffuser.sample_from_x0(pred_x0, t_prev, batch)
        is0 = (t == 0)[batch].unsqueeze(-1)
        return torch.where(is0, pred_x0, renoised)

    def _sample_prev_discrete(
        self,
        *,
        diffuser: CategoricalDiffuser,
        pred_logits: torch.Tensor,
        vt: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        final_argmax: bool,
    ) -> torch.Tensor:
        if self.sample_step_mode == "posterior":
            return diffuser.p_sample(
                pred_logits=pred_logits,
                vt=vt,
                t=t,
                batch=batch,
                final_argmax=final_argmax,
            )

        t_prev = (t - 1).clamp_min(0)
        renoised = diffuser.sample_from_v0(pred_logits=pred_logits, t=t_prev, batch=batch)
        if final_argmax:
            final_clean = pred_logits.argmax(dim=-1)
        else:
            final_clean = log_sample_categorical(
                F.log_softmax(pred_logits, dim=-1), impl=diffuser.sample_impl
            )
        is0 = (t == 0)[batch]
        return torch.where(is0, final_clean, renoised)

    def _repair_predicted_clean_state(
        self,
        *,
        pred_x0: torch.Tensor,
        node_logits: torch.Tensor,
        edge_logits: torch.Tensor,
        edge_index_complete: torch.Tensor,
        ptr: torch.Tensor,
        final_discrete_argmax: bool,
        min_ring_size: int,
        max_ring_size: int,
        sample_proj_steps: int,
        sample_proj_strength: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        clean_h = node_logits.argmax(dim=-1).to(dtype=torch.long)
        if final_discrete_argmax:
            clean_e = edge_logits.argmax(dim=-1).to(dtype=torch.long)
        else:
            clean_e = log_sample_categorical(
                F.log_softmax(edge_logits, dim=-1), impl=self.discrete_sample_impl
            )
        repaired = repair_generated_batch(
            x=pred_x0,
            h=clean_h,
            edge_index=edge_index_complete,
            edge_type=clean_e,
            ptr=ptr,
            edge_probs=F.softmax(edge_logits, dim=-1) if edge_logits.numel() else None,
            sample_proj_steps=int(sample_proj_steps),
            sample_proj_strength=float(sample_proj_strength),
            min_distance_scale=float(self.min_distance_scale),
            min_ring_size=int(min_ring_size),
            max_ring_size=int(max_ring_size),
        )
        return repaired["x"], repaired["h"], repaired["edge_type"]

    def _renoise_clean_state_to_timestep(
        self,
        *,
        clean_x: torch.Tensor,
        clean_h: torch.Tensor,
        clean_e: torch.Tensor,
        next_t: torch.Tensor,
        batch: torch.Tensor,
        edge_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_next = self.pos_diffuser.sample_from_x0(clean_x, next_t, batch)
        h_next = self.node_diffuser.q_sample(
            index_to_log_onehot(clean_h, self.node_dim),
            next_t,
            batch,
        )
        if clean_e.numel():
            e_next = self.edge_diffuser.q_sample(
                index_to_log_onehot(clean_e, self.bond_dim),
                next_t,
                edge_batch,
            )
        else:
            e_next = clean_e
        return x_next, h_next, e_next

    def _build_sampling_step_schedule(
        self,
        *,
        num_sampling_steps: int,
        schedule: str,
        device: torch.device,
    ) -> torch.Tensor:
        total_steps = max(int(num_sampling_steps), 1)
        if schedule == "uniform":
            grid = torch.linspace(1.0, 0.0, steps=total_steps, device=device)
        elif schedule == "late_dense":
            base = torch.linspace(1.0, 0.0, steps=total_steps, device=device)
            grid = base.pow(2.0)
        else:
            raise ValueError(f"Unknown step schedule: {schedule!r} (expected uniform|late_dense)")
        step_schedule = (grid * float(self.num_timesteps - 1)).round().to(dtype=torch.long)
        if step_schedule.numel() > 1:
            keep = torch.ones_like(step_schedule, dtype=torch.bool)
            keep[1:] = step_schedule[1:] != step_schedule[:-1]
            step_schedule = step_schedule[keep]
        if step_schedule.numel() == 0:
            step_schedule = torch.zeros((1,), device=device, dtype=torch.long)
        return step_schedule

    def _build_snapshot_schedule_ids(
        self,
        *,
        raw_snapshot_count: int,
        num_sampling_steps: int,
        device: torch.device,
        mode: str,
    ) -> set[int]:
        if int(raw_snapshot_count) <= 1 or int(num_sampling_steps) <= 0:
            return set()
        num_loop_snaps = min(max(int(raw_snapshot_count) - 1, 1), int(num_sampling_steps))
        if mode == "uniform":
            grid = torch.linspace(0.0, float(num_sampling_steps - 1), steps=num_loop_snaps, device=device)
        elif mode == "late_dense":
            base = torch.linspace(0.0, 1.0, steps=num_loop_snaps, device=device)
            grid = base.pow(0.5) * float(num_sampling_steps - 1)
        else:
            raise ValueError(f"Unknown raw snapshot mode: {mode!r} (expected uniform|late_dense)")
        return {int(v) for v in grid.round().to(dtype=torch.long).tolist()}

    def forward_train_step(
        self,
        *,
        batch,
        w_pos: float,
        w_node: float,
        w_edge: float,
        w_edge_dist: float = 0.0,
        w_min_dist: float = 0.0,
        w_valence: float = 0.0,
        w_bond_budget: float = 0.0,
        w_size: float = 0.0,
        w_pocket_clash: float = 0.0,
        w_pocket_contact: float = 0.0,
        w_pocket_boundary: float = 0.0,
        w_atom_protein_clash: float = 0.0,
        w_tail_atom_protein_clash: float = 0.0,
        pocket_clash_tolerance: float = 0.05,
        pocket_contact_target: float = 0.15,
        pocket_contact_top_fraction: float = 0.25,
        atom_protein_clash_margin: float = 0.25,
        tail_clash_density_threshold: float = 0.25,
        tail_clash_density_gamma: float = 1.0,
        tail_clash_margin: float = 0.35,
        edge_focal_alpha: list[float] | None = None,
        edge_focal_gamma: float = 0.0,
        enable_protein_condition: bool = False,
        disc_time_weight_mode: str = "linear",
        disc_w_min: float = 0.2,
        disc_w_max: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        device = batch.x.device
        num_graphs = int(batch.batch.max().item() + 1)
        cfg_drop = self.training and self.cfg_dropout_prob > 0.0 and random.random() < self.cfg_dropout_prob

        t = torch.randint(0, self.num_timesteps, (num_graphs,), device=device)
        x0 = batch.x
        xt, _ = self.pos_diffuser.q_sample(x0, t, batch.batch)

        log_h0 = index_to_log_onehot(batch.h, self.node_dim)
        vt_node = self.node_diffuser.q_sample(log_h0, t, batch.batch)

        counts = (batch.ptr[1:] - batch.ptr[:-1]).to(device=device, dtype=torch.long)
        bond_offsets = bond_offsets_from_counts(counts)
        edge_index_complete = complete_graph_undirected_from_ptr(batch.ptr.to(device))
        edge_batch = batch.batch[edge_index_complete[0]] if edge_index_complete.numel() else torch.zeros((0,), device=device, dtype=torch.long)

        bond_labels = torch.zeros(edge_index_complete.size(1), dtype=torch.long, device=device)
        for graph_idx in range(num_graphs):
            start = int(batch.ptr[graph_idx].item())
            n = int(counts[graph_idx].item())
            if n <= 1:
                continue
            edge_start = int(bond_offsets[graph_idx].item())
            edge_end = edge_start + n * (n - 1) // 2
            local_u = edge_index_complete[0, edge_start:edge_end] - start
            local_v = edge_index_complete[1, edge_start:edge_end] - start
            bond_labels[edge_start:edge_end] = batch.adj[graph_idx].to(device)[local_u, local_v]

        log_e0 = index_to_log_onehot(bond_labels, self.bond_dim)
        vt_edge = self.edge_diffuser.q_sample(log_e0, t, edge_batch)

        cond_volume, cond_graph, density_center = self._encode_condition(
            batch.cctbx,
            protein_cctbx=getattr(batch, "protein_cctbx", None),
            enable_protein_condition=bool(enable_protein_condition),
            cfg_drop=cfg_drop,
        )
        protein_cond_volume = None
        protein_cond_graph = None
        if (
            self.enable_pocket_control_branch
            and bool(enable_protein_condition)
            and getattr(batch, "protein_cctbx", None) is not None
            and not cfg_drop
        ):
            protein_cond_volume, protein_cond_graph = self._protein_condition_features(
                protein_cctbx=batch.protein_cctbx,
            )
        pred_x0, node_logits, edge_logits = self._predict_clean_from_noisy_state(
            x_noisy=xt,
            vt_node=vt_node,
            vt_edge=vt_edge,
            t=t,
            batch_index=batch.batch,
            ptr=batch.ptr.to(device),
            counts=counts,
            bond_offsets=bond_offsets,
            edge_index_complete=edge_index_complete,
            cond_volume=cond_volume,
            cond_graph=cond_graph,
            density_center=density_center,
            protein_cond_volume=protein_cond_volume,
            protein_cond_graph=protein_cond_graph,
        )

        pos_loss = self.pos_diffuser.pos_loss(pred_x0, xt, x0, t, batch.batch).mean()
        tw_node = self._disc_time_weight(mode=disc_time_weight_mode, t=t, batch=batch.batch, w_min=disc_w_min, w_max=disc_w_max)
        node_loss = self.node_diffuser.disc_loss(
            pred_logits=node_logits,
            vt=vt_node,
            v0=batch.h,
            t=t,
            batch=batch.batch,
            time_weight=tw_node,
        ).mean()
        tw_edge = self._disc_time_weight(mode=disc_time_weight_mode, t=t, batch=edge_batch, w_min=disc_w_min, w_max=disc_w_max)
        edge_loss = self.edge_diffuser.disc_loss(
            pred_logits=edge_logits,
            vt=vt_edge,
            v0=bond_labels,
            t=t,
            batch=edge_batch,
            time_weight=tw_edge,
        )
        if edge_loss.numel():
            edge_loss = self._apply_edge_loss_weighting(
                edge_raw=edge_loss,
                edge_logits=edge_logits,
                bond_labels=bond_labels,
                device=device,
                edge_focal_alpha=edge_focal_alpha,
                edge_focal_gamma=edge_focal_gamma,
            )
        edge_loss = edge_loss.mean() if edge_logits.numel() else torch.zeros((), device=device)

        edge_dist_loss = torch.zeros((), device=device)
        if float(w_edge_dist) > 0.0 and edge_logits.numel():
            dist_scores = edge_distance_prior_scores(
                x=pred_x0.detach(),
                atom_types=batch.h,
                edge_index=edge_index_complete,
            )
            dist_probs = torch.softmax(dist_scores, dim=-1).clamp_min(1e-8)
            log_q = torch.log_softmax(edge_logits, dim=-1)
            edge_dist_loss = F.kl_div(log_q, dist_probs, reduction="batchmean", log_target=False)

        min_dist_loss = torch.zeros((), device=device)
        if float(w_min_dist) > 0.0 and edge_index_complete.numel():
            min_dist_loss = min_distance_window_loss(
                x=pred_x0,
                atom_types=batch.h,
                edge_index=edge_index_complete,
                edge_type=bond_labels,
                edge_batch=edge_batch,
                graph_weights=None,
                min_scale=self.min_distance_scale,
            )

        valence_loss = torch.zeros((), device=device)
        if float(w_valence) > 0.0 and edge_index_complete.numel():
            valence_loss = expected_valence_penalty(
                edge_logits=edge_logits,
                edge_index=edge_index_complete,
                atom_types=batch.h,
                node_batch=batch.batch,
                graph_weights=None,
            )

        bond_budget_loss = torch.zeros((), device=device)
        if float(w_bond_budget) > 0.0 and edge_index_complete.numel() and edge_batch.numel():
            bond_budget_loss = bond_budget_penalty(
                edge_logits=edge_logits,
                bond_labels=bond_labels,
                edge_batch=edge_batch,
                graph_weights=None,
            )

        pocket_clash_loss = torch.zeros((), device=device)
        pocket_contact_loss = torch.zeros((), device=device)
        pocket_boundary_loss = torch.zeros((), device=device)
        use_pocket_loss = (
            bool(enable_protein_condition)
            and getattr(batch, "protein_cctbx", None) is not None
            and (float(w_pocket_clash) > 0.0 or float(w_pocket_contact) > 0.0 or float(w_pocket_boundary) > 0.0)
        )
        if use_pocket_loss:
            pocket_fields = build_pocket_fields(
                protein_cctbx=batch.protein_cctbx.to(device),
                grid_extent=float(self.grid_extent),
                excluded_threshold=float(self.pocket_excluded_threshold),
                excluded_radius_vox=int(self.pocket_excluded_radius_vox),
                contact_radius_vox=int(self.pocket_contact_radius_vox),
                boundary_margin=float(self.pocket_boundary_margin),
            )
            pred_x_abs = pred_x0 + density_center[batch.batch]
            pocket_losses = pocket_field_losses(
                pred_x_abs=pred_x_abs,
                batch=batch.batch,
                fields=pocket_fields,
                grid_extent=float(self.grid_extent),
                clash_tolerance=float(pocket_clash_tolerance),
                contact_target=float(pocket_contact_target),
                contact_top_fraction=float(pocket_contact_top_fraction),
            )
            pocket_clash_loss = pocket_losses["clash"]
            pocket_contact_loss = pocket_losses["contact"]
            pocket_boundary_loss = pocket_losses["boundary"]

        atom_protein_clash = torch.zeros((), device=device)
        if (
            float(w_atom_protein_clash) > 0.0
            and bool(enable_protein_condition)
            and hasattr(batch, "protein_atom_pos")
            and hasattr(batch, "protein_atom_type")
            and hasattr(batch, "protein_atom_batch")
        ):
            atom_protein_clash = protein_atom_clash_loss(
                ligand_x_abs=pred_x0 + density_center[batch.batch],
                ligand_atom_types=batch.h,
                ligand_batch=batch.batch,
                protein_atom_pos=batch.protein_atom_pos,
                protein_atom_types=batch.protein_atom_type,
                protein_atom_batch=batch.protein_atom_batch,
                margin=float(atom_protein_clash_margin),
            )

        tail_atom_protein_clash = torch.zeros((), device=device)
        if (
            float(w_tail_atom_protein_clash) > 0.0
            and bool(enable_protein_condition)
            and hasattr(batch, "protein_atom_pos")
            and hasattr(batch, "protein_atom_type")
            and hasattr(batch, "protein_atom_batch")
        ):
            tail_atom_protein_clash = low_density_protein_atom_clash_loss(
                ligand_x_abs=pred_x0 + density_center[batch.batch],
                ligand_atom_types=batch.h,
                ligand_batch=batch.batch,
                ligand_density=batch.cctbx,
                protein_atom_pos=batch.protein_atom_pos,
                protein_atom_types=batch.protein_atom_type,
                protein_atom_batch=batch.protein_atom_batch,
                margin=float(tail_clash_margin),
                density_threshold=float(tail_clash_density_threshold),
                density_gamma=float(tail_clash_density_gamma),
                grid_extent=float(self.grid_extent),
            )

        size_loss = torch.zeros((), device=device)
        size_loss_active = torch.zeros((), device=device)
        if float(w_size) > 0.0 and not cfg_drop:
            size_logits = self._size_logits_from_condition(
                cctbx=batch.cctbx,
                protein_cctbx=getattr(batch, "protein_cctbx", None),
                enable_protein_condition=bool(enable_protein_condition),
            )
            target_n = counts.clamp(min=self.size_min_n, max=self.size_max_n)
            target_idx = (target_n - self.size_min_n).to(dtype=torch.long)
            size_loss = F.cross_entropy(size_logits, target_idx)
            size_loss_active = torch.ones((), device=device)

        total = (
            float(w_pos) * pos_loss
            + float(w_node) * node_loss
            + float(w_edge) * edge_loss
            + float(w_edge_dist) * edge_dist_loss
            + float(w_min_dist) * min_dist_loss
            + float(w_valence) * valence_loss
            + float(w_bond_budget) * bond_budget_loss
            + float(w_size) * size_loss
            + float(w_pocket_clash) * pocket_clash_loss
            + float(w_pocket_contact) * pocket_contact_loss
            + float(w_pocket_boundary) * pocket_boundary_loss
            + float(w_atom_protein_clash) * atom_protein_clash
            + float(w_tail_atom_protein_clash) * tail_atom_protein_clash
        )
        return {
            "loss": total,
            "loss_pos": pos_loss,
            "loss_node": node_loss,
            "loss_edge": edge_loss,
            "reg/edge_dist": edge_dist_loss,
            "reg/min_dist": min_dist_loss,
            "reg/valence": valence_loss,
            "reg/bond_budget": bond_budget_loss,
            "reg/pocket_clash": pocket_clash_loss,
            "reg/pocket_contact": pocket_contact_loss,
            "reg/pocket_boundary": pocket_boundary_loss,
            "reg/atom_protein_clash": atom_protein_clash,
            "reg/tail_atom_protein_clash": tail_atom_protein_clash,
            "loss_size": size_loss,
            "diag/size_loss_active": size_loss_active,
        }

    @torch.no_grad()
    def predict_atom_count_distribution(
        self,
        *,
        cctbx: torch.Tensor,
        protein_cctbx: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
        num_graphs: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_graphs <= 0:
            raise ValueError("num_graphs must be > 0")
        device = next(self.parameters()).device
        cctbx = cctbx.to(device)
        if cctbx.size(0) == 1 and num_graphs > 1:
            cctbx = cctbx.repeat(num_graphs, 1, 1, 1, 1)
        if protein_cctbx is not None:
            protein_cctbx = protein_cctbx.to(device)
            if protein_cctbx.size(0) == 1 and num_graphs > 1:
                protein_cctbx = protein_cctbx.repeat(num_graphs, 1, 1, 1, 1)
        logits = self._size_logits_from_condition(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
        )
        if logits.size(0) != int(num_graphs):
            raise ValueError(f"conditioning batch {logits.size(0)} does not match num_graphs {num_graphs}")
        temperature = float(temperature)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        probs = torch.softmax(logits / temperature, dim=-1)
        return logits, probs

    @torch.no_grad()
    def predict_atom_counts(
        self,
        *,
        cctbx: torch.Tensor,
        protein_cctbx: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
        num_graphs: int,
        mode: str = "argmax",
        temperature: float = 1.0,
    ) -> torch.Tensor:
        logits, probs = self.predict_atom_count_distribution(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            num_graphs=num_graphs,
            temperature=temperature,
        )
        if mode == "argmax":
            idx = logits.argmax(dim=-1)
        elif mode == "sample":
            idx = torch.multinomial(probs, num_samples=1).squeeze(1)
        else:
            raise ValueError(f"Unknown mode: {mode} (expected argmax|sample)")
        return idx.to(dtype=torch.long) + self.size_min_n

    @torch.no_grad()
    def sample(
        self,
        *,
        atom_counts: torch.Tensor,
        cctbx: torch.Tensor,
        protein_cctbx: torch.Tensor | None = None,
        protein_atom_pos: torch.Tensor | None = None,
        protein_atom_type: torch.Tensor | None = None,
        protein_atom_batch: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
        steps: int | None = None,
        final_discrete_argmax: bool = True,
        project_center: bool = True,
        max_radius: float | None = None,
        guidance_scale: float = 1.0,
        edge_distance_prior_strength: float = 0.0,
        step_schedule: str = "uniform",
        stepwise_repair: bool | None = None,
        stepwise_repair_min_ring_size: int = 0,
        stepwise_repair_max_ring_size: int = 7,
        stepwise_repair_proj_steps: int = 1,
        stepwise_repair_proj_strength: float = 0.15,
        stepwise_repair_start_t: int = 300,
        stepwise_repair_every: int = 2,
        stepwise_repair_late_threshold_t: int = 80,
        stepwise_repair_late_every: int = 1,
        raw_snapshot_count: int = 0,
        raw_snapshot_mode: str = "uniform",
        pocket_guidance: bool = False,
        pocket_guidance_start_t: int = 300,
        pocket_clash_strength: float = 0.0,
        pocket_contact_strength: float = 0.0,
        pocket_boundary_strength: float = 0.0,
        clashsafe_guidance: bool = False,
        clashsafe_ligand_strength: float = 0.0,
        clashsafe_clash_strength: float = 0.0,
        clashsafe_boundary_strength: float = 0.0,
        clashsafe_anchor_strength: float = 0.0,
        clashsafe_max_step: float = 0.15,
        clashsafe_tail_density_threshold: float = 0.20,
        atom_clash_projection: bool = False,
        atom_clash_strength: float = 0.0,
        atom_clash_max_step: float = 0.15,
        atom_clash_margin: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        atom_counts = atom_counts.to(device=device, dtype=torch.long)
        num_graphs = int(atom_counts.numel())
        if num_graphs <= 0:
            raise ValueError("atom_counts must be non-empty")

        cctbx = cctbx.to(device)
        if cctbx.size(0) == 1 and num_graphs > 1:
            cctbx = cctbx.repeat(num_graphs, 1, 1, 1, 1)
        if cctbx.size(0) != num_graphs:
            raise ValueError(f"Condition batch size {cctbx.size(0)} does not match atom_counts {num_graphs}")
        if protein_cctbx is not None:
            protein_cctbx = protein_cctbx.to(device)
            if protein_cctbx.size(0) == 1 and num_graphs > 1:
                protein_cctbx = protein_cctbx.repeat(num_graphs, 1, 1, 1, 1)
            if protein_cctbx.size(0) != num_graphs:
                raise ValueError(f"Protein condition batch size {protein_cctbx.size(0)} does not match atom_counts {num_graphs}")

        protein_atom_pos_prepared = None
        protein_atom_type_prepared = None
        protein_atom_batch_prepared = None
        if protein_atom_pos is not None and protein_atom_type is not None:
            protein_atom_pos_prepared = protein_atom_pos.to(device=device, dtype=torch.float32)
            protein_atom_type_prepared = protein_atom_type.to(device=device, dtype=torch.long)
            if protein_atom_batch is None:
                protein_atom_batch_prepared = torch.zeros(
                    (int(protein_atom_pos_prepared.size(0)),),
                    device=device,
                    dtype=torch.long,
                )
            else:
                protein_atom_batch_prepared = protein_atom_batch.to(device=device, dtype=torch.long)
            if protein_atom_pos_prepared.numel() > 0:
                protein_graphs = int(protein_atom_batch_prepared.max().item() + 1)
                if protein_graphs == 1 and num_graphs > 1:
                    n_protein = int(protein_atom_pos_prepared.size(0))
                    protein_atom_pos_prepared = protein_atom_pos_prepared.repeat(num_graphs, 1)
                    protein_atom_type_prepared = protein_atom_type_prepared.repeat(num_graphs)
                    protein_atom_batch_prepared = torch.arange(num_graphs, device=device, dtype=torch.long).repeat_interleave(n_protein)
                elif protein_graphs != num_graphs:
                    raise ValueError(f"Protein atom batch size {protein_graphs} does not match atom_counts {num_graphs}")

        ptr = torch.zeros(num_graphs + 1, device=device, dtype=torch.long)
        ptr[1:] = torch.cumsum(atom_counts, dim=0)
        batch = torch.repeat_interleave(torch.arange(num_graphs, device=device, dtype=torch.long), atom_counts)

        cond_volume, cond_graph, density_center = self._encode_condition(
            cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=bool(enable_protein_condition),
        )
        protein_cond_volume = None
        protein_cond_graph = None
        if self.enable_pocket_control_branch and bool(enable_protein_condition) and protein_cctbx is not None:
            protein_cond_volume, protein_cond_graph = self._protein_condition_features(
                protein_cctbx=protein_cctbx,
            )
        pocket_fields = None
        use_pocket_guidance = bool(pocket_guidance) and bool(enable_protein_condition) and protein_cctbx is not None
        use_clashsafe_guidance = bool(clashsafe_guidance) and bool(enable_protein_condition) and protein_cctbx is not None
        use_atom_clash_projection = (
            bool(atom_clash_projection)
            and bool(enable_protein_condition)
            and protein_atom_pos_prepared is not None
            and protein_atom_type_prepared is not None
            and protein_atom_batch_prepared is not None
        )
        if use_pocket_guidance or use_clashsafe_guidance:
            pocket_fields = build_pocket_fields(
                protein_cctbx=protein_cctbx,
                grid_extent=float(self.grid_extent),
                excluded_threshold=float(self.pocket_excluded_threshold),
                excluded_radius_vox=int(self.pocket_excluded_radius_vox),
                contact_radius_vox=int(self.pocket_contact_radius_vox),
                boundary_margin=float(self.pocket_boundary_margin),
            )
        ligand_fields = None
        if use_clashsafe_guidance:
            ligand_fields = build_ligand_support_fields(
                ligand_cctbx=cctbx,
                grid_extent=float(self.grid_extent),
            )
        use_cfg = float(guidance_scale) != 1.0
        if use_cfg:
            cond_volume_uncond, cond_graph_uncond, density_center_uncond = self._encode_condition(
                cctbx,
                protein_cctbx=protein_cctbx,
                enable_protein_condition=bool(enable_protein_condition),
                cfg_drop=True,
            )

        x = torch.randn(int(ptr[-1].item()), 3, device=device)
        node_marginals = self.node_diffuser.log_marginals.exp()
        h = torch.multinomial(node_marginals, num_samples=x.size(0), replacement=True)

        edge_index_complete = complete_graph_undirected_from_ptr(ptr)
        edge_batch = batch[edge_index_complete[0]] if edge_index_complete.numel() else torch.zeros((0,), device=device, dtype=torch.long)
        edge_marginals = self.edge_diffuser.log_marginals.exp()
        if edge_index_complete.numel():
            if self.discrete_init_mode == "dense_random":
                e = torch.multinomial(edge_marginals, num_samples=edge_index_complete.size(1), replacement=True)
            else:
                e = torch.zeros((edge_index_complete.size(1),), device=device, dtype=torch.long)
        else:
            e = torch.zeros((0,), device=device, dtype=torch.long)

        counts = atom_counts
        bond_offsets = bond_offsets_from_counts(counts)
        edge_logits_last = torch.zeros((edge_index_complete.size(1), self.bond_dim), device=device)
        use_stepwise_repair = bool(self.sample_step_mode == "renoise_clean") if stepwise_repair is None else bool(stepwise_repair)
        num_sampling_steps = max(1, int(steps or self.num_timesteps))
        step_schedule = self._build_sampling_step_schedule(
            num_sampling_steps=num_sampling_steps,
            schedule=str(step_schedule),
            device=device,
        )
        repair_phase_idx = 0
        raw_snapshots: list[dict[str, object]] = []
        clean_snapshots: list[dict[str, object]] = []
        snapshot_schedule_ids = self._build_snapshot_schedule_ids(
            raw_snapshot_count=int(raw_snapshot_count),
            num_sampling_steps=int(step_schedule.numel()),
            device=device,
            mode=str(raw_snapshot_mode),
        )

        def _capture_raw_snapshot(snapshot_id: int, *, stage: str, step_value: int, state_x: torch.Tensor, state_h: torch.Tensor, state_e: torch.Tensor) -> None:
            if any(int(snap["snapshot_id"]) == int(snapshot_id) for snap in raw_snapshots):
                return
            raw_snapshots.append(
                {
                    "snapshot_id": int(snapshot_id),
                    "stage": str(stage),
                    "step": int(step_value),
                    "x": (state_x + density_center[batch]).detach().cpu().clone(),
                    "h": state_h.detach().cpu().clone(),
                    "edge_index": edge_index_complete.detach().cpu().clone(),
                    "edge_type": state_e.detach().cpu().clone(),
                    "ptr": ptr.detach().cpu().clone(),
                    "num_bonds": int((state_e > 0).sum().item()),
                }
            )

        def _capture_clean_snapshot(snapshot_id: int, *, stage: str, step_value: int, state_x: torch.Tensor, state_h: torch.Tensor, state_e: torch.Tensor) -> None:
            if any(int(snap["snapshot_id"]) == int(snapshot_id) for snap in clean_snapshots):
                return
            clean_snapshots.append(
                {
                    "snapshot_id": int(snapshot_id),
                    "stage": str(stage),
                    "step": int(step_value),
                    "x": (state_x + density_center[batch]).detach().cpu().clone(),
                    "h": state_h.detach().cpu().clone(),
                    "edge_index": edge_index_complete.detach().cpu().clone(),
                    "edge_type": state_e.detach().cpu().clone(),
                    "ptr": ptr.detach().cpu().clone(),
                    "num_bonds": int((state_e > 0).sum().item()),
                }
            )

        initial_step_value = int(step_schedule[0].item()) if step_schedule.numel() else int(self.num_timesteps - 1)
        _capture_raw_snapshot(
            0,
            stage="init_raw",
            step_value=initial_step_value,
            state_x=x,
            state_h=h,
            state_e=e,
        )

        for schedule_idx, step_tensor in enumerate(step_schedule.tolist()):
            step = int(step_tensor)
            t = torch.full((num_graphs,), step, device=device, dtype=torch.long)
            is_last_step = schedule_idx == int(step_schedule.numel()) - 1
            next_step = 0 if is_last_step else int(step_schedule[schedule_idx + 1].item())
            t_next = torch.full((num_graphs,), next_step, device=device, dtype=torch.long)
            pred_x0, node_logits, edge_logits = self._predict_clean_from_noisy_state(
                x_noisy=x,
                vt_node=h,
                vt_edge=e,
                t=t,
                batch_index=batch,
                ptr=ptr,
                counts=counts,
                bond_offsets=bond_offsets,
                edge_index_complete=edge_index_complete,
                cond_volume=cond_volume,
                cond_graph=cond_graph,
                density_center=density_center,
                protein_cond_volume=protein_cond_volume,
                protein_cond_graph=protein_cond_graph,
            )
            if use_cfg:
                pred_x0_uncond, node_logits_uncond, edge_logits_uncond = self._predict_clean_from_noisy_state(
                    x_noisy=x,
                    vt_node=h,
                    vt_edge=e,
                    t=t,
                    batch_index=batch,
                    ptr=ptr,
                    counts=counts,
                    bond_offsets=bond_offsets,
                    edge_index_complete=edge_index_complete,
                    cond_volume=cond_volume_uncond,
                    cond_graph=cond_graph_uncond,
                    density_center=density_center_uncond,
                    protein_cond_volume=None,
                    protein_cond_graph=None,
                )
                pred_x0 = pred_x0_uncond + float(guidance_scale) * (pred_x0 - pred_x0_uncond)
                node_logits = node_logits_uncond + float(guidance_scale) * (node_logits - node_logits_uncond)
                edge_logits = edge_logits_uncond + float(guidance_scale) * (edge_logits - edge_logits_uncond)

            if use_pocket_guidance and pocket_fields is not None and step <= int(pocket_guidance_start_t):
                pred_x0_abs = pred_x0 + density_center[batch]
                pred_x0_abs = apply_pocket_guidance(
                    x_abs=pred_x0_abs,
                    batch=batch,
                    fields=pocket_fields,
                    grid_extent=float(self.grid_extent),
                    clash_strength=float(pocket_clash_strength),
                    contact_strength=float(pocket_contact_strength),
                    boundary_strength=float(pocket_boundary_strength),
                )
                pred_x0 = pred_x0_abs - density_center[batch]
            if use_clashsafe_guidance and pocket_fields is not None and ligand_fields is not None and step <= int(pocket_guidance_start_t):
                pred_x0_abs = pred_x0 + density_center[batch]
                pred_x0_abs = apply_clashsafe_guidance(
                    x_abs=pred_x0_abs,
                    batch=batch,
                    protein_fields=pocket_fields,
                    ligand_fields=ligand_fields,
                    grid_extent=float(self.grid_extent),
                    ligand_strength=float(clashsafe_ligand_strength),
                    clash_strength=float(clashsafe_clash_strength),
                    boundary_strength=float(clashsafe_boundary_strength),
                    anchor_strength=float(clashsafe_anchor_strength),
                    max_step=float(clashsafe_max_step),
                    tail_density_threshold=float(clashsafe_tail_density_threshold),
                )
                pred_x0 = pred_x0_abs - density_center[batch]
            if use_atom_clash_projection and step <= int(pocket_guidance_start_t):
                pred_atom_types_for_clash = node_logits.argmax(dim=-1).to(dtype=torch.long)
                pred_x0_abs = pred_x0 + density_center[batch]
                pred_x0_abs = apply_protein_atom_clash_projection(
                    x_abs=pred_x0_abs,
                    ligand_atom_types=pred_atom_types_for_clash,
                    batch=batch,
                    protein_atom_pos=protein_atom_pos_prepared,
                    protein_atom_types=protein_atom_type_prepared,
                    protein_atom_batch=protein_atom_batch_prepared,
                    margin=float(atom_clash_margin),
                    strength=float(atom_clash_strength),
                    max_step=float(atom_clash_max_step),
                )
                pred_x0 = pred_x0_abs - density_center[batch]

            if float(edge_distance_prior_strength) > 0.0 and edge_index_complete.numel():
                pred_atom_types = node_logits.argmax(dim=-1).to(dtype=torch.long)
                dist_scores = edge_distance_prior_scores(
                    x=pred_x0,
                    atom_types=pred_atom_types,
                    edge_index=edge_index_complete,
                )
                edge_logits = edge_logits + float(edge_distance_prior_strength) * dist_scores
            if self.sample_step_mode == "renoise_clean" and edge_index_complete.numel() and step <= int(stepwise_repair_start_t):
                # Suppress edges that would close a 3-cycle before discrete repair runs.
                triangle_scores = edge_triangle_prior_scores(
                    edge_index=edge_index_complete,
                    edge_logits=edge_logits,
                    ptr=ptr,
                )
                edge_logits = edge_logits + 1.25 * triangle_scores
            edge_logits_last = edge_logits

            clean_h_pred = node_logits.argmax(dim=-1).to(dtype=torch.long)
            if edge_index_complete.numel():
                if final_discrete_argmax:
                    clean_e_pred = edge_logits.argmax(dim=-1).to(dtype=torch.long)
                else:
                    clean_e_pred = log_sample_categorical(
                        F.log_softmax(edge_logits, dim=-1), impl=self.discrete_sample_impl
                    )
            else:
                clean_e_pred = e
            if schedule_idx in snapshot_schedule_ids or is_last_step:
                _capture_clean_snapshot(
                    len(clean_snapshots),
                    stage=("final_clean" if is_last_step else "step_clean"),
                    step_value=step,
                    state_x=pred_x0,
                    state_h=clean_h_pred,
                    state_e=clean_e_pred,
                )

            apply_stepwise_repair = False
            if use_stepwise_repair and edge_index_complete.numel() and step <= int(stepwise_repair_start_t):
                cadence = int(stepwise_repair_late_every) if step <= int(stepwise_repair_late_threshold_t) else int(stepwise_repair_every)
                cadence = max(cadence, 1)
                apply_stepwise_repair = is_last_step or (repair_phase_idx % cadence == 0)
                repair_phase_idx += 1

            if apply_stepwise_repair:
                clean_x, clean_h, clean_e = self._repair_predicted_clean_state(
                    pred_x0=pred_x0,
                    node_logits=node_logits,
                    edge_logits=edge_logits,
                    edge_index_complete=edge_index_complete,
                    ptr=ptr,
                    final_discrete_argmax=final_discrete_argmax,
                    min_ring_size=int(stepwise_repair_min_ring_size),
                    max_ring_size=int(stepwise_repair_max_ring_size),
                    sample_proj_steps=int(stepwise_repair_proj_steps),
                    sample_proj_strength=float(stepwise_repair_proj_strength),
                )
                if is_last_step:
                    x = clean_x
                    h = clean_h
                    e = clean_e
                    continue
                x, h, e = self._renoise_clean_state_to_timestep(
                    clean_x=clean_x,
                    clean_h=clean_h,
                    clean_e=clean_e,
                    next_t=t_next,
                    batch=batch,
                    edge_batch=edge_batch,
                )
                if project_center and num_graphs > 0:
                    sums = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
                    sums.index_add_(0, batch, x)
                    denom = torch.bincount(batch, minlength=num_graphs).to(device=device, dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)
                    x = x - (sums / denom)[batch]
                if max_radius is not None:
                    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    x = x * torch.minimum(torch.ones_like(r), float(max_radius) / r)
                if schedule_idx in snapshot_schedule_ids:
                    _capture_raw_snapshot(
                        len(raw_snapshots),
                        stage=("final_raw" if is_last_step else "step_raw"),
                        step_value=(step if is_last_step else next_step),
                        state_x=x,
                        state_h=h,
                        state_e=e,
                    )
                continue

            if is_last_step:
                x = pred_x0
                h = node_logits.argmax(dim=-1).to(dtype=torch.long)
                if edge_index_complete.numel():
                    if final_discrete_argmax:
                        e = edge_logits.argmax(dim=-1).to(dtype=torch.long)
                    else:
                        e = log_sample_categorical(
                            F.log_softmax(edge_logits, dim=-1), impl=self.discrete_sample_impl
                        )
                if schedule_idx in snapshot_schedule_ids:
                    _capture_raw_snapshot(
                        len(raw_snapshots),
                        stage="final_raw",
                        step_value=step,
                        state_x=x,
                        state_h=h,
                        state_e=e,
                    )
                continue

            if self.sample_step_mode != "posterior" or next_step != step - 1:
                clean_h = node_logits.argmax(dim=-1).to(dtype=torch.long)
                if edge_index_complete.numel():
                    if final_discrete_argmax:
                        clean_e = edge_logits.argmax(dim=-1).to(dtype=torch.long)
                    else:
                        clean_e = log_sample_categorical(
                            F.log_softmax(edge_logits, dim=-1), impl=self.discrete_sample_impl
                        )
                else:
                    clean_e = e
                x, h, e = self._renoise_clean_state_to_timestep(
                    clean_x=pred_x0,
                    clean_h=clean_h,
                    clean_e=clean_e,
                    next_t=t_next,
                    batch=batch,
                    edge_batch=edge_batch,
                )
                if project_center and num_graphs > 0:
                    sums = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
                    sums.index_add_(0, batch, x)
                    denom = torch.bincount(batch, minlength=num_graphs).to(device=device, dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)
                    x = x - (sums / denom)[batch]
                if max_radius is not None:
                    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    x = x * torch.minimum(torch.ones_like(r), float(max_radius) / r)
                if schedule_idx in snapshot_schedule_ids:
                    _capture_raw_snapshot(
                        len(raw_snapshots),
                        stage="step_raw",
                        step_value=next_step,
                        state_x=x,
                        state_h=h,
                        state_e=e,
                    )
                continue

            x = self._sample_prev_positions(
                pred_x0=pred_x0,
                xt=x,
                t=t,
                batch=batch,
            )

            if project_center and num_graphs > 0:
                sums = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
                sums.index_add_(0, batch, x)
                denom = torch.bincount(batch, minlength=num_graphs).to(device=device, dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)
                x = x - (sums / denom)[batch]
            if max_radius is not None:
                r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                x = x * torch.minimum(torch.ones_like(r), float(max_radius) / r)

            h = self._sample_prev_discrete(
                diffuser=self.node_diffuser,
                pred_logits=node_logits,
                vt=h,
                t=t,
                batch=batch,
                final_argmax=final_discrete_argmax,
            )
            if edge_index_complete.numel():
                e = self._sample_prev_discrete(
                    diffuser=self.edge_diffuser,
                    pred_logits=edge_logits,
                    vt=e,
                    t=t,
                    batch=edge_batch,
                    final_argmax=final_discrete_argmax,
                )
            if schedule_idx in snapshot_schedule_ids:
                _capture_raw_snapshot(
                    len(raw_snapshots),
                    stage=("final_raw" if is_last_step else "step_raw"),
                    step_value=(step if is_last_step else next_step),
                    state_x=x,
                    state_h=h,
                    state_e=e,
                )

        if int(raw_snapshot_count) > 0 and not any(str(snap["stage"]) == "final_raw" for snap in raw_snapshots):
            _capture_raw_snapshot(
                len(raw_snapshots),
                stage="final_raw",
                step_value=0,
                state_x=x,
                state_h=h,
                state_e=e,
            )

        edge_index_complete, e, edge_logits_last = canonicalize_undirected_edges(
            edge_index=edge_index_complete,
            edge_type=e,
            edge_logits=edge_logits_last,
            num_nodes=int(ptr[-1].item()),
        )

        return {
            "x": x + density_center[batch],
            "h": h,
            "edge_index": edge_index_complete,
            "edge_type": e,
            "edge_probs": F.softmax(edge_logits_last, dim=-1) if edge_logits_last.numel() else torch.zeros((0, self.bond_dim), device=device),
            "ptr": ptr,
            "raw_snapshots": raw_snapshots,
            "clean_snapshots": clean_snapshots,
        }
