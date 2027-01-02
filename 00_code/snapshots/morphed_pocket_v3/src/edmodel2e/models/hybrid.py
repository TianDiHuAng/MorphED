from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..postprocess import repair_generated_batch
from ..diffusion.continuous import GaussianDiffuser
from ..diffusion.discrete import CategoricalDiffuser, index_to_log_onehot, log_sample_categorical
from .density import DensityEncoder3D, compute_density_center, sample_volume_directional_shell_features
from ..interface_ed import attenuate_ligand_ed
from .ed_shape_init import initialize_ed_shape_noise
from .geometry import bond_relative_lengths, min_distance_window_loss
from .gnn import GraphDenoiser, radius_graph
from .pocket_control import (
    PocketControlBranch,
    PocketRBFControlBranch,
    PocketRBFCoordControlBranch,
    PocketRBFLayerwiseCoordControlBranch,
    RigidPoseCorrectionHead,
)
from .pocket_fields import (
    VDW_RADII,
    apply_clashsafe_guidance,
    apply_pocket_guidance,
    apply_protein_atom_clash_projection,
    apply_protein_atom_rigid_rotation_step,
    build_ligand_support_fields,
    build_pocket_fields,
    compute_clashsafe_rigid_delta,
    compute_protein_atom_rigid_delta,
    low_density_protein_atom_clash_loss,
    pocket_field_losses,
    protein_atom_clash_loss,
    protein_vdw_signed_distance,
    protein_vdw_sdf_clash_loss,
)


COVALENT_RADII = torch.tensor([0.76, 0.71, 0.66, 0.57, 1.07, 1.05, 1.02, 1.20], dtype=torch.float32)
BOND_LENGTH_SCALE = torch.tensor([1.00, 1.00, 0.92, 0.85, 0.93], dtype=torch.float32)
BOND_ORDER_VALUES = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5], dtype=torch.float32)
MAX_VALENCE_BY_ATOM_TYPE = torch.tensor([4.0, 3.0, 2.0, 1.0, 5.0, 6.0, 1.0, 1.0], dtype=torch.float32)
DRUGLIKE_ATOM_FRACTION_PRIOR = torch.tensor(
    [0.7315, 0.1205, 0.1271, 0.0151, 0.0007, 0.0039, 0.0008, 0.0],
    dtype=torch.float32,
)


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


def edge_distance_consistency_loss(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_logits: torch.Tensor,
    backprop_to_coords: bool = False,
) -> torch.Tensor:
    if edge_logits.numel() == 0:
        return x.new_zeros(())
    prior_x = x if bool(backprop_to_coords) else x.detach()
    dist_scores = edge_distance_prior_scores(
        x=prior_x,
        atom_types=atom_types,
        edge_index=edge_index,
    )
    dist_probs = torch.softmax(dist_scores, dim=-1).clamp_min(1e-8)
    log_q = torch.log_softmax(edge_logits, dim=-1)
    return F.kl_div(log_q, dist_probs, reduction="batchmean", log_target=False)


def single_like_double_penalty(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_logits: torch.Tensor,
    margin: float = 0.04,
    temperature: float = 0.03,
    include_cn: bool = True,
    backprop_to_coords: bool = False,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or edge_logits.size(-1) <= 2 or edge_index.numel() == 0:
        return x.new_zeros(())

    row, col = edge_index
    type_u = atom_types[row].clamp(min=0, max=COVALENT_RADII.numel() - 1)
    type_v = atom_types[col].clamp(min=0, max=COVALENT_RADII.numel() - 1)
    cc_mask = (type_u == 0) & (type_v == 0)
    cn_mask = ((type_u == 0) & (type_v == 1)) | ((type_u == 1) & (type_v == 0))
    pair_mask = cc_mask | cn_mask if bool(include_cn) else cc_mask
    if not bool(pair_mask.any()):
        return x.new_zeros(())

    x_for_dist = x if bool(backprop_to_coords) else x.detach()
    dist = torch.norm(x_for_dist[row[pair_mask]] - x_for_dist[col[pair_mask]], dim=-1).clamp_min(1e-6)
    ref_all = bond_reference_lengths(
        atom_types_u=type_u[pair_mask],
        atom_types_v=type_v[pair_mask],
        device=x.device,
    )
    single_ref = ref_all[:, 1]
    double_ref = ref_all[:, 2]
    single_advantage = (dist - double_ref).abs() - (dist - single_ref).abs()
    temp = max(float(temperature), 1.0e-4)
    single_like_weight = torch.sigmoid((single_advantage - float(margin)) / temp)
    if not bool((single_like_weight > 1.0e-3).any()):
        return x.new_zeros(())

    probs = torch.softmax(edge_logits[pair_mask], dim=-1)
    p_double = probs[:, 2].clamp(1.0e-8, 1.0 - 1.0e-6)
    return (single_like_weight * (-torch.log1p(-p_double))).sum() / single_like_weight.sum().clamp_min(1.0e-8)


def bond_length_geometry_loss(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_logits: torch.Tensor | None = None,
    rel_tol: float = 0.12,
    abs_tol: float = 0.08,
    min_prob: float = 0.0,
    use_true_bonds: bool = True,
    short_weight: float = 2.0,
    long_weight: float = 1.0,
) -> torch.Tensor:
    if edge_index.numel() == 0 or edge_type.numel() == 0:
        return x.new_zeros(())

    row, col = edge_index
    if bool(use_true_bonds):
        bond_type = edge_type.to(dtype=torch.long)
        mask = bond_type > 0
    else:
        if edge_logits is None or edge_logits.numel() == 0:
            return x.new_zeros(())
        probs = torch.softmax(edge_logits, dim=-1)
        bond_prob, bond_type_rel = probs[:, 1:].max(dim=-1)
        bond_type = bond_type_rel.to(dtype=torch.long) + 1
        mask = bond_prob >= float(min_prob)

    if not bool(mask.any()):
        return x.new_zeros(())

    row = row[mask]
    col = col[mask]
    bond_type = bond_type[mask].clamp(min=1, max=BOND_LENGTH_SCALE.numel() - 1)
    dist = torch.norm(x[row] - x[col], dim=-1).clamp_min(1e-6)
    ref_all = bond_reference_lengths(
        atom_types_u=atom_types[row],
        atom_types_v=atom_types[col],
        device=x.device,
    )
    ref = ref_all.gather(1, bond_type.view(-1, 1)).squeeze(1).clamp_min(1e-6)
    tol = (float(rel_tol) * ref).clamp_min(float(abs_tol))
    short = F.relu(ref - dist - tol) / tol
    long = F.relu(dist - ref - tol) / tol
    short_pen = F.smooth_l1_loss(short, torch.zeros_like(short), beta=1.0, reduction="none")
    long_pen = F.smooth_l1_loss(long, torch.zeros_like(long), beta=1.0, reduction="none")
    return (float(short_weight) * short_pen + float(long_weight) * long_pen).mean()


def local_pair_geometry_preservation_loss(
    *,
    pred_x: torch.Tensor,
    target_x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    ptr: torch.Tensor,
    node_mask: torch.Tensor | None = None,
    max_hops: int = 2,
    rel_tol: float = 0.08,
    abs_tol: float = 0.05,
    max_pairs_per_graph: int = 512,
) -> torch.Tensor:
    if pred_x.numel() == 0 or target_x.numel() == 0 or ptr.numel() <= 1:
        return pred_x.new_zeros(())

    losses = []
    for graph_idx in range(int(ptr.numel()) - 1):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        n = end - start
        if n <= 1:
            continue

        mask = (edge_index[0] >= start) & (edge_index[0] < end) & (edge_type > 0)
        if not bool(mask.any()):
            continue

        local_edges = edge_index[:, mask] - start
        adj = torch.zeros((n, n), device=pred_x.device, dtype=torch.bool)
        adj[local_edges[0], local_edges[1]] = True
        adj[local_edges[1], local_edges[0]] = True

        pair_mask = adj
        if int(max_hops) >= 2:
            two_hop = (adj.to(dtype=torch.float32) @ adj.to(dtype=torch.float32)) > 0
            pair_mask = pair_mask | two_hop
        pair_mask.fill_diagonal_(False)

        rows, cols = torch.triu(pair_mask, diagonal=1).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        if node_mask is not None:
            active = node_mask.to(device=pred_x.device, dtype=torch.bool).view(-1)
            if active.numel() != pred_x.size(0):
                raise ValueError(f"node_mask has {active.numel()} entries for {pred_x.size(0)} atoms")
            global_rows = rows + start
            global_cols = cols + start
            pair_active = active[global_rows] | active[global_cols]
            if not bool(pair_active.any()):
                continue
            rows = rows[pair_active]
            cols = cols[pair_active]
        if int(max_pairs_per_graph) > 0 and rows.numel() > int(max_pairs_per_graph):
            keep = torch.randperm(rows.numel(), device=pred_x.device)[: int(max_pairs_per_graph)]
            rows = rows[keep]
            cols = cols[keep]

        rows = rows + start
        cols = cols + start
        pred_dist = torch.norm(pred_x[rows] - pred_x[cols], dim=-1).clamp_min(1e-6)
        target_dist = torch.norm(target_x[rows] - target_x[cols], dim=-1).clamp_min(1e-6)
        tol = (float(rel_tol) * target_dist).clamp_min(float(abs_tol))
        excess = F.relu((pred_dist - target_dist).abs() - tol).div(tol)
        losses.append(F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=1.0, reduction="none"))

    if not losses:
        return pred_x.new_zeros(())
    return torch.cat(losses, dim=0).mean()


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


def atom_composition_prior_scores(
    *,
    node_logits: torch.Tensor,
    ptr: torch.Tensor,
    strength: float = 0.0,
    target_fractions: torch.Tensor | None = None,
) -> torch.Tensor:
    if float(strength) <= 0.0 or node_logits.numel() == 0 or ptr.numel() <= 1:
        return node_logits.new_zeros(node_logits.shape)

    node_dim = int(node_logits.size(-1))
    if node_dim <= 1:
        return node_logits.new_zeros(node_logits.shape)

    if target_fractions is None:
        target = DRUGLIKE_ATOM_FRACTION_PRIOR.to(device=node_logits.device, dtype=node_logits.dtype)
    else:
        target = target_fractions.to(device=node_logits.device, dtype=node_logits.dtype)
    if int(target.numel()) < node_dim:
        pad = node_logits.new_zeros((node_dim - int(target.numel()),))
        target = torch.cat([target, pad], dim=0)
    target = target[:node_dim].clamp_min(0.0)
    target = target / target.sum().clamp_min(1.0e-8)

    pred_atom_types = node_logits.argmax(dim=-1).to(dtype=torch.long)
    scores = node_logits.new_zeros(node_logits.shape)
    for graph_idx in range(int(ptr.numel()) - 1):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        count = max(end - start, 1)
        local = pred_atom_types[start:end].clamp(min=0, max=node_dim - 1)
        observed = torch.bincount(local, minlength=node_dim).to(dtype=node_logits.dtype)
        observed = observed / float(count)
        # Positive deviation means the class is overrepresented, so subtract it.
        scores[start:end, :] = scores[start:end, :] - float(strength) * (observed - target).view(1, -1)
    return scores


def molecule_prior_guidance_scores(
    *,
    edge_index: torch.Tensor,
    edge_logits: torch.Tensor,
    atom_types: torch.Tensor,
    ptr: torch.Tensor,
    valence_strength: float = 0.0,
    ring_strength: float = 0.0,
    bridge_strength: float = 0.0,
    bond_budget_strength: float = 0.0,
    bond_budget_ring_scale: float = 0.12,
    bond_budget_ring_bias: float = 0.10,
    bond_budget_ring_min: float = 1.0,
    bond_budget_ring_max: float = 5.0,
    aromatic_strength: float = 0.0,
    aromatic_target_fraction: float = 0.45,
    max_path_len: int = 6,
) -> torch.Tensor:
    if edge_index.numel() == 0 or edge_logits.numel() == 0 or ptr.numel() <= 1:
        return edge_logits.new_zeros(edge_logits.shape)

    scores = edge_logits.new_zeros(edge_logits.shape)
    bond_dim = int(edge_logits.size(-1))
    if bond_dim <= 1:
        return scores

    pred_edge_type = edge_logits.argmax(dim=-1).to(dtype=torch.long)
    order_values = BOND_ORDER_VALUES.to(device=edge_logits.device, dtype=edge_logits.dtype)[:bond_dim]

    if float(valence_strength) > 0.0:
        row, col = edge_index
        current_order = order_values[pred_edge_type.clamp(min=0, max=bond_dim - 1)]
        valence = edge_logits.new_zeros((int(atom_types.numel()),))
        valence.index_add_(0, row, current_order)
        valence.index_add_(0, col, current_order)
        vmax = MAX_VALENCE_BY_ATOM_TYPE.to(device=edge_logits.device, dtype=edge_logits.dtype)[
            atom_types.clamp(min=0, max=MAX_VALENCE_BY_ATOM_TYPE.numel() - 1)
        ]
        candidate_orders = order_values[1:].view(1, -1)
        base_u = (valence[row] - current_order).view(-1, 1)
        base_v = (valence[col] - current_order).view(-1, 1)
        excess_u = F.relu(base_u + candidate_orders - vmax[row].view(-1, 1))
        excess_v = F.relu(base_v + candidate_orders - vmax[col].view(-1, 1))
        penalty = float(valence_strength) * (excess_u.pow(2) + excess_v.pow(2))
        scores[:, 1:bond_dim] = scores[:, 1:bond_dim] - penalty
        scores[:, 0] = scores[:, 0] + penalty.max(dim=-1).values

    atom_counts = (ptr[1:] - ptr[:-1]).tolist()
    edge_offsets = [0]
    for count in atom_counts:
        edge_offsets.append(edge_offsets[-1] + (int(count) * (int(count) - 1)) // 2)

    if float(bond_budget_strength) > 0.0:
        for graph_idx, count in enumerate(atom_counts):
            n = int(count)
            if n <= 1:
                continue
            e0 = int(edge_offsets[graph_idx])
            e1 = int(edge_offsets[graph_idx + 1])
            if e1 <= e0:
                continue
            positive_count = float((pred_edge_type[e0:e1] > 0).sum().item())
            target_rings = min(
                max(float(bond_budget_ring_scale) * float(n) + float(bond_budget_ring_bias), float(bond_budget_ring_min)),
                float(bond_budget_ring_max),
            )
            target_edges = float(n - 1) + target_rings
            overshoot = max(0.0, positive_count - target_edges)
            if overshoot <= 0.0:
                continue
            penalty_value = float(bond_budget_strength) * float(overshoot)
            scores[e0:e1, 0] = scores[e0:e1, 0] + penalty_value
            scores[e0:e1, 1:bond_dim] = scores[e0:e1, 1:bond_dim] - penalty_value

    if float(aromatic_strength) > 0.0 and bond_dim > 4:
        for graph_idx, count in enumerate(atom_counts):
            e0 = int(edge_offsets[graph_idx])
            e1 = int(edge_offsets[graph_idx + 1])
            if e1 <= e0:
                continue
            local_types = pred_edge_type[e0:e1]
            bonded = local_types > 0
            bonded_count = int(bonded.sum().item())
            if bonded_count <= 0:
                continue
            aromatic_fraction = float((local_types[bonded] == 4).sum().item()) / float(bonded_count)
            deficit = max(0.0, float(aromatic_target_fraction) - aromatic_fraction)
            if deficit <= 0.0:
                continue
            start = int(ptr[graph_idx].item())
            local_edges = edge_index[:, e0:e1] - start
            local_atoms = atom_types[start : int(ptr[graph_idx + 1].item())]
            u_type = local_atoms[local_edges[0].clamp(min=0, max=max(int(local_atoms.numel()) - 1, 0))]
            v_type = local_atoms[local_edges[1].clamp(min=0, max=max(int(local_atoms.numel()) - 1, 0))]
            aromatic_pair = ((u_type == 0) | (u_type == 1)) & ((v_type == 0) | (v_type == 1))
            eligible = bonded & aromatic_pair.to(device=bonded.device)
            if not bool(eligible.any()):
                continue
            boost = float(aromatic_strength) * deficit
            edge_sel = torch.arange(e0, e1, device=edge_logits.device)[eligible]
            scores[edge_sel, 4] = scores[edge_sel, 4] + boost
            scores[edge_sel, 1] = scores[edge_sel, 1] - 0.50 * boost

    if float(ring_strength) <= 0.0 and float(bridge_strength) <= 0.0:
        return scores

    def _bounded_path_len(adj: list[list[tuple[int, int]]], start: int, goal: int, skip_edge: int) -> int | None:
        queue: list[tuple[int, int]] = [(start, 0)]
        seen = {start}
        cursor = 0
        while cursor < len(queue):
            node, depth = queue[cursor]
            cursor += 1
            if depth >= int(max_path_len):
                continue
            for nxt, edge_idx in adj[node]:
                if edge_idx == skip_edge or nxt in seen:
                    continue
                if nxt == goal:
                    return depth + 1
                seen.add(nxt)
                queue.append((nxt, depth + 1))
        return None

    for graph_idx, count in enumerate(atom_counts):
        n = int(count)
        if n < 3:
            continue
        start = int(ptr[graph_idx].item())
        e0 = int(edge_offsets[graph_idx])
        e1 = int(edge_offsets[graph_idx + 1])
        if e1 <= e0:
            continue
        local_edges = (edge_index[:, e0:e1] - start).detach().cpu()
        local_types = pred_edge_type[e0:e1].detach().cpu()
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for local_edge_idx in range(e1 - e0):
            if int(local_types[local_edge_idx].item()) <= 0:
                continue
            u = int(local_edges[0, local_edge_idx].item())
            v = int(local_edges[1, local_edge_idx].item())
            adj[u].append((v, local_edge_idx))
            adj[v].append((u, local_edge_idx))

        for local_edge_idx in range(e1 - e0):
            u = int(local_edges[0, local_edge_idx].item())
            v = int(local_edges[1, local_edge_idx].item())
            path_len = _bounded_path_len(adj, u, v, local_edge_idx)
            if path_len is None:
                continue
            cycle_size = path_len + 1
            penalty_value = 0.0
            if float(ring_strength) > 0.0:
                if cycle_size <= 4:
                    penalty_value += 1.50 * float(ring_strength)
                elif cycle_size <= 6:
                    penalty_value += 0.35 * float(ring_strength)
            if float(bridge_strength) > 0.0:
                degree_u = len(adj[u])
                degree_v = len(adj[v])
                if degree_u >= 3 or degree_v >= 3:
                    penalty_value += float(bridge_strength)
                if degree_u >= 2 and degree_v >= 2 and cycle_size <= 6:
                    penalty_value += 0.35 * float(bridge_strength)
            if penalty_value <= 0.0:
                continue
            edge_idx = e0 + local_edge_idx
            scores[edge_idx, 0] = scores[edge_idx, 0] + penalty_value
            scores[edge_idx, 1:bond_dim] = scores[edge_idx, 1:bond_dim] - penalty_value

    return scores


def learned_chemistry_prior_scores(
    *,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_logits: torch.Tensor,
    atom_types: torch.Tensor,
    prior: dict,
    min_pair_count: int = 3,
) -> torch.Tensor:
    if edge_index.numel() == 0 or edge_logits.numel() == 0 or atom_types.numel() == 0:
        return edge_logits.new_zeros(edge_logits.shape)

    bond_dim = int(edge_logits.size(-1))
    if bond_dim <= 1:
        return edge_logits.new_zeros(edge_logits.shape)

    try:
        node_dim = int(prior.get("node_dim", int(atom_types.max().item()) + 1))
        counts = torch.as_tensor(prior["counts"], device=edge_logits.device, dtype=edge_logits.dtype)
        mu = torch.as_tensor(prior["mu"], device=edge_logits.device, dtype=edge_logits.dtype)
        sigma = torch.as_tensor(prior["sigma"], device=edge_logits.device, dtype=edge_logits.dtype)
        global_mu = torch.as_tensor(prior["global_mu"], device=edge_logits.device, dtype=edge_logits.dtype)
        global_sigma = torch.as_tensor(prior["global_sigma"], device=edge_logits.device, dtype=edge_logits.dtype)
        log_prior = torch.as_tensor(prior["log_prior"], device=edge_logits.device, dtype=edge_logits.dtype)
        no_bond_p05 = torch.as_tensor(prior["no_bond_p05"], device=edge_logits.device, dtype=edge_logits.dtype)
        no_bond_p20 = torch.as_tensor(prior["no_bond_p20"], device=edge_logits.device, dtype=edge_logits.dtype)
    except Exception:
        return edge_logits.new_zeros(edge_logits.shape)

    usable_bond_dim = min(bond_dim, int(counts.size(1)), int(mu.size(1)), int(sigma.size(1)))
    if usable_bond_dim <= 1:
        return edge_logits.new_zeros(edge_logits.shape)

    row, col = edge_index
    type_u = atom_types[row].clamp(min=0, max=node_dim - 1)
    type_v = atom_types[col].clamp(min=0, max=node_dim - 1)
    pair_lo = torch.minimum(type_u, type_v)
    pair_hi = torch.maximum(type_u, type_v)
    pair_code = (pair_lo * node_dim + pair_hi).clamp(min=0, max=int(counts.size(0)) - 1)

    dist = torch.norm(x[row] - x[col], dim=-1).clamp_min(1.0e-6)
    pair_counts = counts[pair_code, :usable_bond_dim]
    pair_mu = mu[pair_code, :usable_bond_dim]
    pair_sigma = sigma[pair_code, :usable_bond_dim].clamp_min(0.04)
    pair_log_prior = log_prior[pair_code, :usable_bond_dim]

    global_counts = counts[:, :usable_bond_dim].sum(dim=0)
    global_positive = global_counts[1:usable_bond_dim]
    global_log_prior = torch.log(
        (global_positive + 1.0)
        / (global_positive.sum().clamp_min(1.0) + float(max(usable_bond_dim - 1, 1)))
    )
    fallback_mu = global_mu[:usable_bond_dim].view(1, -1).expand_as(pair_mu)
    fallback_sigma = global_sigma[:usable_bond_dim].clamp_min(0.04).view(1, -1).expand_as(pair_sigma)
    valid = pair_counts >= float(max(int(min_pair_count), 1))

    selected_mu = torch.where(valid, pair_mu, fallback_mu)
    selected_sigma = torch.where(valid, pair_sigma, fallback_sigma)
    selected_log_prior = torch.where(
        valid[:, 1:usable_bond_dim],
        pair_log_prior[:, 1:usable_bond_dim],
        global_log_prior.view(1, -1).expand(pair_log_prior.size(0), usable_bond_dim - 1),
    )

    z2 = ((dist.view(-1, 1) - selected_mu[:, 1:usable_bond_dim]) / selected_sigma[:, 1:usable_bond_dim]).pow(2)
    positive_scores = selected_log_prior - 0.5 * z2 - torch.log(selected_sigma[:, 1:usable_bond_dim])

    best_z2 = z2.min(dim=-1).values
    p20 = no_bond_p20[pair_code].clamp_min(1.0)
    p05 = no_bond_p05[pair_code].clamp_min(0.6)
    far_bonus = ((dist - p20) / (0.2 * p20).clamp_min(0.2)).clamp(-1.0, 1.0)
    too_close_penalty = ((p05 - dist) / (0.15 * p05).clamp_min(0.15)).clamp(0.0, 2.0)
    no_bond_score = 0.25 * (best_z2 - 1.0).clamp(-4.0, 4.0) + 0.20 * far_bonus - 0.15 * too_close_penalty

    scores = edge_logits.new_zeros(edge_logits.shape)
    raw = edge_logits.new_zeros((edge_logits.size(0), usable_bond_dim))
    raw[:, 0] = no_bond_score
    raw[:, 1:usable_bond_dim] = positive_scores
    raw = raw - raw.mean(dim=-1, keepdim=True)
    scores[:, :usable_bond_dim] = raw.clamp(-3.0, 3.0)
    return scores


def expected_valence_penalty(
    *,
    edge_logits: torch.Tensor,
    edge_index: torch.Tensor,
    atom_types: torch.Tensor,
    node_batch: torch.Tensor,
    node_mask: torch.Tensor | None = None,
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
    if node_mask is not None:
        active = node_mask.to(device=edge_logits.device, dtype=torch.bool).view(-1)
        if active.numel() != values.numel():
            raise ValueError(f"node_mask has {active.numel()} entries for {values.numel()} atoms")
        if not bool(active.any()):
            return values.new_zeros(())
        values = values[active]
        node_batch = node_batch[active]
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


def global_graph_distribution_losses(
    *,
    node_logits: torch.Tensor,
    edge_logits: torch.Tensor,
    edge_index: torch.Tensor,
    node_batch: torch.Tensor,
    edge_batch: torch.Tensor,
    node_mask: torch.Tensor | None = None,
    hetero_target: float = 0.30,
    aromatic_bond_target: float = 0.40,
    single_bond_target: float = 0.52,
    ring_excess_min: float = 0.04,
    ring_excess_max: float = 0.22,
) -> dict[str, torch.Tensor]:
    ref = node_logits if node_logits.numel() else edge_logits
    zero = ref.new_zeros(())
    losses = {
        "hetero": zero,
        "aromatic_bond": zero,
        "single_bond": zero,
        "ring_excess": zero,
    }
    if node_logits.numel() == 0 or node_batch.numel() == 0:
        return losses

    device = node_logits.device
    dtype = node_logits.dtype
    num_graphs = int(node_batch.max().item()) + 1
    if edge_batch.numel():
        num_graphs = max(num_graphs, int(edge_batch.max().item()) + 1)

    active = torch.ones((int(node_logits.size(0)),), device=device, dtype=torch.bool)
    if node_mask is not None:
        active = node_mask.to(device=device, dtype=torch.bool).view(-1)
        if active.numel() != node_logits.size(0):
            raise ValueError(f"node_mask has {active.numel()} entries for {node_logits.size(0)} atoms")
    if not bool(active.any()):
        return losses

    active_batch = node_batch[active].to(device=device, dtype=torch.long)
    node_count = torch.zeros((num_graphs,), device=device, dtype=dtype)
    node_count.index_add_(0, active_batch, torch.ones_like(active_batch, dtype=dtype))

    node_probs = torch.softmax(node_logits[active], dim=-1)
    if node_probs.size(-1) > 1:
        hetero_prob = 1.0 - node_probs[:, 0]
        hetero_sum = torch.zeros((num_graphs,), device=device, dtype=dtype)
        hetero_sum.index_add_(0, active_batch, hetero_prob)
        valid_nodes = node_count > 0
        hetero_fraction = hetero_sum[valid_nodes] / node_count[valid_nodes].clamp_min(1.0)
        losses["hetero"] = (hetero_fraction - float(hetero_target)).pow(2).mean()

    if edge_logits.numel() == 0 or edge_index.numel() == 0 or edge_batch.numel() == 0:
        return losses

    bond_dim = int(edge_logits.size(-1))
    if bond_dim <= 1:
        return losses

    edge_probs = torch.softmax(edge_logits, dim=-1)
    pos_prob = edge_probs[:, 1:bond_dim].sum(dim=-1)
    single_prob = edge_probs[:, 1] if bond_dim > 1 else edge_logits.new_zeros((edge_logits.size(0),))
    aromatic_prob = edge_probs[:, 4] if bond_dim > 4 else edge_logits.new_zeros((edge_logits.size(0),))

    edge_batch = edge_batch.to(device=device, dtype=torch.long)
    pos_sum = torch.zeros((num_graphs,), device=device, dtype=dtype)
    single_sum = torch.zeros((num_graphs,), device=device, dtype=dtype)
    aromatic_sum = torch.zeros((num_graphs,), device=device, dtype=dtype)
    pos_sum.index_add_(0, edge_batch, pos_prob)
    single_sum.index_add_(0, edge_batch, single_prob)
    aromatic_sum.index_add_(0, edge_batch, aromatic_prob)

    valid_edges = (node_count > 1) & (pos_sum > 1.0e-6)
    if bool(valid_edges.any()):
        denom = pos_sum[valid_edges].clamp_min(1.0e-6)
        aromatic_fraction = aromatic_sum[valid_edges] / denom
        single_fraction = single_sum[valid_edges] / denom
        losses["aromatic_bond"] = F.relu(float(aromatic_bond_target) - aromatic_fraction).pow(2).mean()
        losses["single_bond"] = F.relu(single_fraction - float(single_bond_target)).pow(2).mean()

        expected_ring_excess = (pos_sum[valid_edges] - (node_count[valid_edges] - 1.0)).clamp_min(0.0)
        ring_excess_fraction = expected_ring_excess / node_count[valid_edges].clamp_min(1.0)
        low = F.relu(float(ring_excess_min) - ring_excess_fraction)
        high = F.relu(ring_excess_fraction - float(ring_excess_max))
        losses["ring_excess"] = (low.pow(2) + high.pow(2)).mean()
    return losses


def masked_true_bond_cross_entropy_loss(
    *,
    edge_logits: torch.Tensor,
    bond_labels: torch.Tensor,
    edge_mask: torch.Tensor,
    class_weights: torch.Tensor | list[float] | None = None,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or bond_labels.numel() == 0 or edge_mask.numel() == 0:
        return edge_logits.new_zeros(())
    active = edge_mask.to(device=edge_logits.device, dtype=torch.bool).view(-1)
    active = active & (bond_labels.to(device=edge_logits.device) > 0)
    if active.numel() != edge_logits.size(0):
        raise ValueError(f"edge_mask has {active.numel()} entries for {edge_logits.size(0)} edges")
    if not bool(active.any()):
        return edge_logits.new_zeros(())
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, device=edge_logits.device, dtype=edge_logits.dtype)
        if weight.numel() != edge_logits.size(-1):
            raise ValueError(f"class_weights must have {edge_logits.size(-1)} elements, got {weight.numel()}")
    return F.cross_entropy(edge_logits[active], bond_labels[active].to(dtype=torch.long), weight=weight)


def true_hetero_node_cross_entropy_loss(
    *,
    node_logits: torch.Tensor,
    node_labels: torch.Tensor,
    node_mask: torch.Tensor | None = None,
    class_weights: torch.Tensor | list[float] | None = None,
) -> torch.Tensor:
    if node_logits.numel() == 0 or node_labels.numel() == 0:
        return node_logits.new_zeros(())
    active = node_labels.to(device=node_logits.device) > 0
    if node_mask is not None:
        mask = node_mask.to(device=node_logits.device, dtype=torch.bool).view(-1)
        if mask.numel() != node_logits.size(0):
            raise ValueError(f"node_mask has {mask.numel()} entries for {node_logits.size(0)} atoms")
        active = active & mask
    if not bool(active.any()):
        return node_logits.new_zeros(())
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, device=node_logits.device, dtype=node_logits.dtype)
        if weight.numel() != node_logits.size(-1):
            raise ValueError(f"class_weights must have {node_logits.size(-1)} elements, got {weight.numel()}")
    return F.cross_entropy(node_logits[active], node_labels[active].to(dtype=torch.long), weight=weight)


def masked_node_cross_entropy_loss(
    *,
    node_logits: torch.Tensor,
    node_labels: torch.Tensor,
    node_mask: torch.Tensor,
    class_weights: torch.Tensor | list[float] | None = None,
) -> torch.Tensor:
    if node_logits.numel() == 0 or node_labels.numel() == 0 or node_mask.numel() == 0:
        return node_logits.new_zeros(())
    active = node_mask.to(device=node_logits.device, dtype=torch.bool).view(-1)
    if active.numel() != node_logits.size(0):
        raise ValueError(f"node_mask has {active.numel()} entries for {node_logits.size(0)} atoms")
    if not bool(active.any()):
        return node_logits.new_zeros(())
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, device=node_logits.device, dtype=node_logits.dtype)
        if weight.numel() != node_logits.size(-1):
            raise ValueError(f"class_weights must have {node_logits.size(-1)} elements, got {weight.numel()}")
    return F.cross_entropy(node_logits[active], node_labels[active].to(dtype=torch.long), weight=weight)


def predicted_cycle_aromaticity_loss(
    *,
    edge_logits: torch.Tensor,
    edge_index: torch.Tensor,
    ptr: torch.Tensor,
    atom_types: torch.Tensor,
    node_mask: torch.Tensor | None = None,
    min_bond_prob: float = 0.35,
    target_aromatic_prob: float = 0.55,
    min_cycle_size: int = 5,
    max_cycle_size: int = 6,
    max_path_len: int = 6,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or edge_index.numel() == 0 or ptr.numel() <= 1 or edge_logits.size(-1) <= 4:
        return edge_logits.new_zeros(())

    probs = torch.softmax(edge_logits, dim=-1)
    p_bond = probs[:, 1:].sum(dim=-1)
    pred_edge_type = edge_logits.argmax(dim=-1).detach()
    active_nodes = None
    if node_mask is not None:
        active_nodes = node_mask.to(device=edge_logits.device, dtype=torch.bool).view(-1).detach().cpu()

    edge_cpu = edge_index.detach().cpu()
    pred_cpu = pred_edge_type.detach().cpu()
    p_bond_cpu = p_bond.detach().cpu()
    ptr_cpu = ptr.detach().cpu()
    atom_cpu = atom_types.detach().cpu()

    selected: list[int] = []
    min_size = max(int(min_cycle_size), 3)
    max_size = max(int(max_cycle_size), min_size)
    max_depth = max(int(max_path_len), 2)

    def _path_len(adj: list[list[tuple[int, int]]], start: int, goal: int, skip_edge: int) -> int | None:
        queue: list[tuple[int, int]] = [(start, 0)]
        seen = {start}
        cursor = 0
        while cursor < len(queue):
            node, depth = queue[cursor]
            cursor += 1
            if depth >= max_depth:
                continue
            for nxt, local_edge_idx in adj[node]:
                if local_edge_idx == skip_edge or nxt in seen:
                    continue
                if nxt == goal:
                    return depth + 1
                seen.add(nxt)
                queue.append((nxt, depth + 1))
        return None

    for graph_idx in range(int(ptr_cpu.numel()) - 1):
        start = int(ptr_cpu[graph_idx].item())
        end = int(ptr_cpu[graph_idx + 1].item())
        n = end - start
        if n < min_size:
            continue
        edge_ids = [
            idx
            for idx in range(int(edge_cpu.size(1)))
            if start <= int(edge_cpu[0, idx].item()) < end and start <= int(edge_cpu[1, idx].item()) < end
        ]
        if not edge_ids:
            continue
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        local_pairs: list[tuple[int, int]] = []
        for local_idx, edge_id in enumerate(edge_ids):
            u = int(edge_cpu[0, edge_id].item()) - start
            v = int(edge_cpu[1, edge_id].item()) - start
            local_pairs.append((u, v))
            if int(pred_cpu[edge_id].item()) <= 0 or float(p_bond_cpu[edge_id].item()) < float(min_bond_prob):
                continue
            if active_nodes is not None and (not bool(active_nodes[start + u].item()) or not bool(active_nodes[start + v].item())):
                continue
            adj[u].append((v, local_idx))
            adj[v].append((u, local_idx))

        for local_idx, edge_id in enumerate(edge_ids):
            if int(pred_cpu[edge_id].item()) <= 0 or float(p_bond_cpu[edge_id].item()) < float(min_bond_prob):
                continue
            u, v = local_pairs[local_idx]
            if active_nodes is not None and (not bool(active_nodes[start + u].item()) or not bool(active_nodes[start + v].item())):
                continue
            u_type = int(atom_cpu[start + u].item())
            v_type = int(atom_cpu[start + v].item())
            if u_type not in (0, 1) or v_type not in (0, 1):
                continue
            path = _path_len(adj, u, v, local_idx)
            if path is None:
                continue
            cycle_size = path + 1
            if min_size <= cycle_size <= max_size:
                selected.append(edge_id)

    if not selected:
        return edge_logits.new_zeros(())
    idx = torch.as_tensor(selected, device=edge_logits.device, dtype=torch.long)
    aromatic_prob = probs[idx, 4]
    weights = p_bond[idx].detach().clamp_min(0.05)
    target = float(target_aromatic_prob)
    return (weights * F.relu(target - aromatic_prob).pow(2)).sum() / weights.sum().clamp_min(1.0e-8)


def aromatic_full_graph_bce_loss(
    *,
    edge_logits: torch.Tensor,
    bond_labels: torch.Tensor,
    edge_index: torch.Tensor,
    aromatic_atom_mask: torch.Tensor | None = None,
    pos_weight: float = 6.0,
    neg_pos_ratio: float = 16.0,
    negative_min_prob: float = 0.01,
    negative_mask_mode: str = "outside_aromatic_atom_pair",
) -> torch.Tensor:
    """Binary aromatic-vs-not loss with hard negatives from the complete graph.

    V307b only trained aromatic-vs-other on true positive bonds. That lets the
    aromatic adapter over-activate class 4 on non-bond / off-ring pairs at
    sampling time. This loss keeps all true aromatic bonds as positives, then
    adds the hardest non-aromatic complete-graph edges as negatives.
    """

    if edge_logits.numel() == 0 or bond_labels.numel() == 0 or edge_logits.size(-1) <= 4:
        return edge_logits.new_zeros(())
    if bond_labels.numel() != edge_logits.size(0):
        raise ValueError(f"bond_labels has {bond_labels.numel()} entries for {edge_logits.size(0)} edges")

    labels = bond_labels.to(device=edge_logits.device, dtype=torch.long).view(-1)
    positive = labels == 4
    negative = ~positive
    mode = str(negative_mask_mode or "outside_aromatic_atom_pair").strip().lower()

    if aromatic_atom_mask is not None and edge_index.numel() and mode in {
        "outside_aromatic_atom_pair",
        "outside_aromatic_atoms",
        "non_aromatic_atom_pair",
    }:
        atom_mask = aromatic_atom_mask.to(device=edge_logits.device, dtype=torch.bool).view(-1)
        if atom_mask.numel() >= int(edge_index.max().item()) + 1:
            row, col = edge_index.to(device=edge_logits.device, dtype=torch.long)
            endpoint_aromatic = atom_mask[row] & atom_mask[col]
            negative = negative & (~endpoint_aromatic)
    elif mode in {"positive_non_aromatic", "true_bond_non_aromatic"}:
        negative = negative & (labels > 0)
    elif mode not in {"all", "all_non_aromatic", "outside_aromatic_atom_pair", "outside_aromatic_atoms", "non_aromatic_atom_pair"}:
        raise ValueError(
            "negative_mask_mode must be one of "
            "all|all_non_aromatic|outside_aromatic_atom_pair|positive_non_aromatic"
        )

    aromatic_logit = edge_logits[:, 4] - torch.logsumexp(edge_logits[:, :4], dim=-1)
    aromatic_prob = torch.sigmoid(aromatic_logit).detach()

    neg_candidate = negative & (aromatic_prob >= float(negative_min_prob))
    if not bool(neg_candidate.any()):
        neg_candidate = negative

    pos_count = int(positive.sum().item())
    neg_idx = torch.nonzero(neg_candidate, as_tuple=False).view(-1)
    if neg_idx.numel() and float(neg_pos_ratio) > 0.0:
        max_neg = max(1, int(round(max(pos_count, 1) * float(neg_pos_ratio))))
        if neg_idx.numel() > max_neg:
            _, order = torch.topk(aromatic_prob[neg_idx], k=max_neg, largest=True, sorted=False)
            neg_idx = neg_idx[order]

    pos_idx = torch.nonzero(positive, as_tuple=False).view(-1)
    if pos_idx.numel() == 0 and neg_idx.numel() == 0:
        return edge_logits.new_zeros(())
    selected = torch.cat([pos_idx, neg_idx], dim=0) if neg_idx.numel() else pos_idx
    targets = positive[selected].to(dtype=edge_logits.dtype)
    pos_w = torch.tensor(float(pos_weight), device=edge_logits.device, dtype=edge_logits.dtype)
    return F.binary_cross_entropy_with_logits(aromatic_logit[selected], targets, pos_weight=pos_w)


def generated_degree_recall_loss(
    *,
    edge_logits: torch.Tensor,
    bond_labels: torch.Tensor,
    edge_index: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    if edge_logits.numel() == 0 or bond_labels.numel() == 0 or edge_index.numel() == 0 or node_mask.numel() == 0:
        return edge_logits.new_zeros(())
    active_nodes = node_mask.to(device=edge_logits.device, dtype=torch.bool).view(-1)
    if not bool(active_nodes.any()):
        return edge_logits.new_zeros(())
    probs = torch.softmax(edge_logits, dim=-1)
    pred_bond_prob = probs[:, 1:].sum(dim=-1)
    true_bond = (bond_labels.to(device=edge_logits.device) > 0).to(dtype=edge_logits.dtype)
    num_nodes = int(active_nodes.numel())
    pred_degree = edge_logits.new_zeros((num_nodes,))
    true_degree = edge_logits.new_zeros((num_nodes,))
    row, col = edge_index.to(device=edge_logits.device, dtype=torch.long)
    pred_degree.index_add_(0, row, pred_bond_prob)
    pred_degree.index_add_(0, col, pred_bond_prob)
    true_degree.index_add_(0, row, true_bond)
    true_degree.index_add_(0, col, true_bond)
    active = active_nodes & (true_degree > 0.0)
    if not bool(active.any()):
        return edge_logits.new_zeros(())
    deficit = F.relu(true_degree[active] - pred_degree[active])
    return (deficit / true_degree[active].clamp_min(1.0)).pow(2).mean()


class TopologyLogitRefiner(nn.Module):
    """Residual node/edge logit refiner for low-noise topology correction."""

    def __init__(
        self,
        *,
        node_dim: int,
        bond_dim: int,
        density_dim: int,
        node_cond_dim: int,
        hidden_dim: int,
        gate_init: float = -4.0,
        max_delta: float = 3.0,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.bond_dim = int(bond_dim)
        self.max_delta = float(max_delta)
        self.node_mlp = nn.Sequential(
            nn.Linear(int(node_dim) + int(node_cond_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(node_dim)),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(int(bond_dim) + int(density_dim) + 2 * int(node_dim) + 4, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(bond_dim)),
        )
        self.node_gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        self.edge_gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        nn.init.zeros_(self.node_mlp[-1].weight)
        nn.init.zeros_(self.node_mlp[-1].bias)
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)

    @staticmethod
    def _distance_features(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x.new_zeros((0, 4))
        row, col = edge_index
        dist = torch.norm(x[row] - x[col], dim=-1, keepdim=True).clamp_min(1.0e-6)
        return torch.cat(
            [
                dist / 5.0,
                torch.exp(-dist),
                1.0 / (1.0 + dist),
                (dist - 1.5) / 3.0,
            ],
            dim=-1,
        )

    def forward(
        self,
        *,
        node_logits: torch.Tensor,
        edge_logits: torch.Tensor,
        node_cond: torch.Tensor,
        edge_cond: torch.Tensor,
        edge_index: torch.Tensor,
        x_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if node_logits.numel() == 0:
            return node_logits, edge_logits
        node_input = torch.cat([node_logits, node_cond.to(dtype=node_logits.dtype)], dim=-1)
        node_delta = torch.tanh(self.node_mlp(node_input)) * float(self.max_delta)
        refined_node_logits = node_logits + torch.sigmoid(self.node_gate) * node_delta
        if edge_logits.numel() == 0 or edge_index.numel() == 0:
            return refined_node_logits, edge_logits

        row, col = edge_index
        node_probs = torch.softmax(refined_node_logits, dim=-1)
        dist_feat = self._distance_features(x_ref.detach(), edge_index).to(dtype=edge_logits.dtype)
        edge_input = torch.cat(
            [
                edge_logits,
                edge_cond.to(dtype=edge_logits.dtype),
                node_probs[row].to(dtype=edge_logits.dtype),
                node_probs[col].to(dtype=edge_logits.dtype),
                dist_feat,
            ],
            dim=-1,
        )
        edge_delta = torch.tanh(self.edge_mlp(edge_input)) * float(self.max_delta)
        refined_edge_logits = edge_logits + torch.sigmoid(self.edge_gate) * edge_delta
        return refined_node_logits, refined_edge_logits


class GraphPriorLogitAdapter(nn.Module):
    """Soft graph-prior residual applied directly to clean node/edge logits."""

    def __init__(
        self,
        *,
        node_dim: int,
        bond_dim: int,
        global_dim: int,
        hidden_dim: int,
        gate_init: float = -5.0,
        max_delta: float = 1.5,
        start_t: int = 340,
        full_t: int = 0,
        enable_node: bool = True,
        enable_edge: bool = True,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.bond_dim = int(bond_dim)
        self.global_dim = int(global_dim)
        self.max_delta = float(max_delta)
        self.start_t = int(start_t)
        self.full_t = int(full_t)
        self.enable_node = bool(enable_node)
        self.enable_edge = bool(enable_edge)
        self.node_mlp = nn.Sequential(
            nn.Linear(int(node_dim) + int(global_dim) + 1, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(node_dim)),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(int(bond_dim) + int(global_dim) + 2 * int(node_dim) + 5, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(bond_dim)),
        )
        self.node_gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        self.edge_gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        nn.init.zeros_(self.node_mlp[-1].weight)
        nn.init.zeros_(self.node_mlp[-1].bias)
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)

    def _time_gate(self, t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        start_t = float(self.start_t)
        full_t = float(self.full_t)
        t_float = t.to(dtype=dtype)
        if start_t <= full_t:
            return (t_float <= start_t).to(dtype=dtype)
        return ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)

    @staticmethod
    def _distance_features(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x.new_zeros((0, 4))
        row, col = edge_index
        dist = torch.norm(x[row] - x[col], dim=-1, keepdim=True).clamp_min(1.0e-6)
        return torch.cat(
            [
                dist / 5.0,
                torch.exp(-dist),
                1.0 / (1.0 + dist),
                (dist - 1.5) / 3.0,
            ],
            dim=-1,
        )

    def forward(
        self,
        *,
        node_logits: torch.Tensor,
        edge_logits: torch.Tensor,
        cond_graph: torch.Tensor,
        t: torch.Tensor,
        node_batch: torch.Tensor,
        edge_index: torch.Tensor,
        edge_batch: torch.Tensor,
        x_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if node_logits.numel() == 0:
            return node_logits, edge_logits
        graph_gate = self._time_gate(t, dtype=node_logits.dtype)
        gate_feat = graph_gate.unsqueeze(-1)
        refined_node_logits = node_logits
        if self.enable_node:
            node_input = torch.cat(
                [
                    node_logits,
                    cond_graph[node_batch].to(dtype=node_logits.dtype),
                    gate_feat[node_batch].to(dtype=node_logits.dtype),
                ],
                dim=-1,
            )
            node_delta = torch.tanh(self.node_mlp(node_input)) * float(self.max_delta)
            refined_node_logits = node_logits + (
                torch.sigmoid(self.node_gate).to(dtype=node_logits.dtype)
                * graph_gate[node_batch].unsqueeze(-1)
                * node_delta
            )
        if (not self.enable_edge) or edge_logits.numel() == 0 or edge_index.numel() == 0:
            return refined_node_logits, edge_logits

        row, col = edge_index
        node_probs = torch.softmax(refined_node_logits, dim=-1)
        edge_gate_feat = gate_feat[edge_batch].to(dtype=edge_logits.dtype)
        dist_feat = self._distance_features(x_ref.detach(), edge_index).to(dtype=edge_logits.dtype)
        edge_input = torch.cat(
            [
                edge_logits,
                cond_graph[edge_batch].to(dtype=edge_logits.dtype),
                node_probs[row].to(dtype=edge_logits.dtype),
                node_probs[col].to(dtype=edge_logits.dtype),
                dist_feat,
                edge_gate_feat,
            ],
            dim=-1,
        )
        edge_delta = torch.tanh(self.edge_mlp(edge_input)) * float(self.max_delta)
        refined_edge_logits = edge_logits + (
            torch.sigmoid(self.edge_gate).to(dtype=edge_logits.dtype)
            * graph_gate[edge_batch].unsqueeze(-1).to(dtype=edge_logits.dtype)
            * edge_delta
        )
        return refined_node_logits, refined_edge_logits


class AromaticLogitAdapter(nn.Module):
    """Dedicated residual path for aromatic-bond logits."""

    def __init__(
        self,
        *,
        node_dim: int,
        bond_dim: int,
        global_dim: int,
        hidden_dim: int,
        gate_init: float = 0.0,
        max_delta: float = 12.0,
        start_t: int = 360,
        full_t: int = 0,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.bond_dim = int(bond_dim)
        self.global_dim = int(global_dim)
        self.max_delta = float(max_delta)
        self.start_t = int(start_t)
        self.full_t = int(full_t)
        self.edge_mlp = nn.Sequential(
            nn.Linear(int(bond_dim) + int(global_dim) + 2 * int(node_dim) + 5, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 1),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)

    def _time_gate(self, t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        start_t = float(self.start_t)
        full_t = float(self.full_t)
        t_float = t.to(dtype=dtype)
        if start_t <= full_t:
            return (t_float <= start_t).to(dtype=dtype)
        return ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)

    @staticmethod
    def _distance_features(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x.new_zeros((0, 4))
        row, col = edge_index
        dist = torch.norm(x[row] - x[col], dim=-1, keepdim=True).clamp_min(1.0e-6)
        return torch.cat(
            [
                dist / 5.0,
                torch.exp(-dist),
                1.0 / (1.0 + dist),
                (dist - 1.5) / 3.0,
            ],
            dim=-1,
        )

    def forward(
        self,
        *,
        node_logits: torch.Tensor,
        edge_logits: torch.Tensor,
        cond_graph: torch.Tensor,
        t: torch.Tensor,
        edge_index: torch.Tensor,
        edge_batch: torch.Tensor,
        x_ref: torch.Tensor,
    ) -> torch.Tensor:
        if edge_logits.numel() == 0 or edge_index.numel() == 0 or self.bond_dim <= 4:
            return edge_logits
        row, col = edge_index
        graph_gate = self._time_gate(t, dtype=edge_logits.dtype)
        edge_gate_feat = graph_gate[edge_batch].unsqueeze(-1).to(dtype=edge_logits.dtype)
        node_probs = torch.softmax(node_logits, dim=-1)
        edge_input = torch.cat(
            [
                edge_logits,
                cond_graph[edge_batch].to(dtype=edge_logits.dtype),
                node_probs[row].to(dtype=edge_logits.dtype),
                node_probs[col].to(dtype=edge_logits.dtype),
                self._distance_features(x_ref.detach(), edge_index).to(dtype=edge_logits.dtype),
                edge_gate_feat,
            ],
            dim=-1,
        )
        aromatic_delta = torch.tanh(self.edge_mlp(edge_input)).squeeze(-1) * float(self.max_delta)
        aromatic_delta = torch.sigmoid(self.gate).to(dtype=edge_logits.dtype) * edge_gate_feat.squeeze(-1) * aromatic_delta
        refined = edge_logits.clone()
        refined[:, 4] = refined[:, 4] + aromatic_delta
        return refined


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
        enable_decoupled_pos_diffusion: bool = False,
        center_beta_schedule: str = "decode_center_half_advance",
        structure_beta_schedule: str = "decode_structure_advance",
        decode_guidance_center_mode: str = "mean",
        decode_guidance_center_weight_power: float = 1.0,
        decode_guidance_center_mix: float = 0.5,
        decode_guidance_structure_scale: float = 0.15,
        decode_guidance_structure_start_t: int = 220,
        decode_guidance_structure_full_t: int = 80,
        discrete_sample_impl: str = "legacy_buggy_gumbel",
        discrete_init_mode: str = "dense_random",
        discrete_train_fixed_prob: float = 0.0,
        discrete_train_no_bond_edge_prob: float = 0.0,
        discrete_train_no_bond_edge_min_t: int = 0,
        discrete_train_no_bond_edge_max_t: int | None = None,
        discrete_train_self_condition_prob: float = 0.0,
        discrete_train_self_condition_min_t: int = 0,
        discrete_train_self_condition_max_t: int | None = None,
        discrete_train_self_condition_edges_only: bool = False,
        enable_pocket_adapter: bool = False,
        enable_pocket_control_branch: bool = False,
        enable_pocket_rbf_control: bool = False,
        enable_pocket_rbf_coord_control: bool = False,
        enable_pocket_rbf_layerwise_coord_control: bool = False,
        enable_rigid_pose_head: bool = False,
        enable_protein_sdf_condition: bool = False,
        enable_atom_count_adapter: bool = False,
        enable_topology_refiner: bool = False,
        topology_refiner_hidden_dim: int | None = None,
        topology_refiner_gate_init: float = -4.0,
        topology_refiner_max_delta: float = 3.0,
        enable_graph_prior_logit_adapter: bool = False,
        graph_prior_logit_adapter_hidden_dim: int | None = None,
        graph_prior_logit_adapter_gate_init: float = -5.0,
        graph_prior_logit_adapter_max_delta: float = 1.5,
        graph_prior_logit_adapter_start_t: int = 340,
        graph_prior_logit_adapter_full_t: int = 0,
        graph_prior_logit_adapter_enable_node: bool = True,
        graph_prior_logit_adapter_enable_edge: bool = True,
        enable_aromatic_logit_adapter: bool = False,
        aromatic_logit_adapter_hidden_dim: int | None = None,
        aromatic_logit_adapter_gate_init: float = 0.0,
        aromatic_logit_adapter_max_delta: float = 12.0,
        aromatic_logit_adapter_start_t: int = 360,
        aromatic_logit_adapter_full_t: int = 0,
        pocket_control_zero_init: bool = True,
        pocket_rbf_control_zero_init: bool = True,
        pocket_rbf_radius: float = 5.0,
        pocket_rbf_topk: int = 32,
        pocket_rbf_bins: int = 32,
        pocket_rbf_gate_init: float = -5.0,
        pocket_rbf_coord_gate_init: float = -6.0,
        pocket_rbf_coord_max_delta: float = 0.12,
        pocket_rbf_coord_base_clash_strength: float = 0.0,
        pocket_rbf_coord_clash_margin: float = 0.45,
        pocket_rbf_coord_bond_preserve_strength: float = 0.0,
        pocket_rbf_coord_bond_preserve_min_prob: float = 0.35,
        pocket_rbf_coord_bond_preserve_rounds: int = 1,
        pocket_rbf_coord_fragment_rigid_strength: float = 0.0,
        pocket_rbf_coord_fragment_rigid_min_prob: float = 0.35,
        pocket_rbf_coord_fragment_rigid_max_size: int = 8,
        pocket_rbf_coord_fragment_rigid_min_active_fraction: float = 0.25,
        rigid_pose_gate_init: float = -3.0,
        rigid_pose_max_delta: float = 0.44,
        rigid_pose_start_t: int = 220,
        rigid_pose_full_t: int = 80,
        atom_count_adapter_gate_init: float = -2.0,
        pocket_gate_init: float = -5.0,
        pocket_excluded_threshold: float = 0.2,
        pocket_excluded_radius_vox: int = 1,
        pocket_contact_radius_vox: int = 3,
        pocket_boundary_margin: float = 2.0,
        enable_property_condition: bool = False,
        property_condition_dim: int = 3,
        property_condition_gate_init: float = -2.0,
        property_condition_dropout_prob: float = 0.0,
        enable_motif_prediction: bool = False,
        motif_dim: int = 0,
        motif_hidden_dim: int | None = None,
        motif_condition_dropout_prob: float = 0.0,
        enable_motif_topology_bias: bool = False,
        motif_bias_gate_init: float = -4.0,
        motif_bias_max_delta: float = 1.0,
        motif_bias_start_t: int = 220,
        motif_bias_full_t: int = 0,
        motif_topology_bias_use_gt_labels: bool = False,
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
        self.enable_decoupled_pos_diffusion = bool(enable_decoupled_pos_diffusion)
        self.center_beta_schedule = str(center_beta_schedule)
        self.structure_beta_schedule = str(structure_beta_schedule)
        self.decode_guidance_center_mode = str(decode_guidance_center_mode).strip().lower()
        if self.decode_guidance_center_mode not in {"mean", "magnitude_weighted"}:
            raise ValueError(
                "decode_guidance_center_mode must be 'mean' or 'magnitude_weighted', "
                f"got {decode_guidance_center_mode!r}"
            )
        self.decode_guidance_center_weight_power = float(decode_guidance_center_weight_power)
        if self.decode_guidance_center_weight_power <= 0.0:
            raise ValueError("decode_guidance_center_weight_power must be > 0")
        self.decode_guidance_center_mix = float(decode_guidance_center_mix)
        if not 0.0 <= self.decode_guidance_center_mix <= 1.0:
            raise ValueError("decode_guidance_center_mix must be in [0, 1]")
        self.decode_guidance_structure_scale = float(decode_guidance_structure_scale)
        self.decode_guidance_structure_start_t = int(decode_guidance_structure_start_t)
        self.decode_guidance_structure_full_t = int(decode_guidance_structure_full_t)
        self.discrete_sample_impl = str(discrete_sample_impl)
        self.discrete_init_mode = str(discrete_init_mode)
        self.discrete_train_fixed_prob = float(discrete_train_fixed_prob)
        self.discrete_train_no_bond_edge_prob = float(discrete_train_no_bond_edge_prob)
        self.discrete_train_no_bond_edge_min_t = int(discrete_train_no_bond_edge_min_t)
        self.discrete_train_no_bond_edge_max_t = (
            None if discrete_train_no_bond_edge_max_t is None else int(discrete_train_no_bond_edge_max_t)
        )
        self.discrete_train_self_condition_prob = float(discrete_train_self_condition_prob)
        self.discrete_train_self_condition_min_t = int(discrete_train_self_condition_min_t)
        self.discrete_train_self_condition_max_t = (
            None
            if discrete_train_self_condition_max_t is None
            else int(discrete_train_self_condition_max_t)
        )
        self.discrete_train_self_condition_edges_only = bool(discrete_train_self_condition_edges_only)
        self.enable_pocket_adapter = bool(enable_pocket_adapter)
        self.enable_pocket_control_branch = bool(enable_pocket_control_branch)
        self.enable_pocket_rbf_control = bool(enable_pocket_rbf_control)
        self.enable_pocket_rbf_coord_control = bool(enable_pocket_rbf_coord_control)
        self.enable_pocket_rbf_layerwise_coord_control = bool(enable_pocket_rbf_layerwise_coord_control)
        self.enable_rigid_pose_head = bool(enable_rigid_pose_head)
        self.enable_protein_sdf_condition = bool(enable_protein_sdf_condition)
        self.enable_atom_count_adapter = bool(enable_atom_count_adapter)
        self.enable_topology_refiner = bool(enable_topology_refiner)
        self.enable_graph_prior_logit_adapter = bool(enable_graph_prior_logit_adapter)
        self.enable_aromatic_logit_adapter = bool(enable_aromatic_logit_adapter)
        self.enable_property_condition = bool(enable_property_condition)
        self.property_condition_dim = int(property_condition_dim)
        self.property_condition_dropout_prob = float(property_condition_dropout_prob)
        self.enable_motif_prediction = bool(enable_motif_prediction)
        self.motif_dim = int(motif_dim)
        self.motif_condition_dropout_prob = float(motif_condition_dropout_prob)
        self.enable_motif_topology_bias = bool(enable_motif_topology_bias)
        self.motif_bias_max_delta = float(motif_bias_max_delta)
        self.motif_bias_start_t = int(motif_bias_start_t)
        self.motif_bias_full_t = int(motif_bias_full_t)
        self.motif_topology_bias_use_gt_labels = bool(motif_topology_bias_use_gt_labels)
        self.pocket_rbf_coord_clash_margin = float(pocket_rbf_coord_clash_margin)
        self.rigid_pose_start_t = int(rigid_pose_start_t)
        self.rigid_pose_full_t = int(rigid_pose_full_t)
        self.pocket_excluded_threshold = float(pocket_excluded_threshold)
        self.pocket_excluded_radius_vox = int(pocket_excluded_radius_vox)
        self.pocket_contact_radius_vox = int(pocket_contact_radius_vox)
        self.pocket_boundary_margin = float(pocket_boundary_margin)
        if self.size_max_n < self.size_min_n:
            raise ValueError(f"size_max_n must be >= size_min_n, got {self.size_max_n} < {self.size_min_n}")
        if self.local_density_num_directions <= 0:
            raise ValueError("local_density_num_directions must be > 0")
        if self.sample_step_mode not in {"posterior", "renoise_clean"}:
            raise ValueError(
                f"sample_step_mode must be 'posterior' or 'renoise_clean', got {self.sample_step_mode!r}"
            )
        if not 0.0 <= self.decode_guidance_structure_scale <= 1.0:
            raise ValueError(
                "decode_guidance_structure_scale must be in [0, 1], "
                f"got {self.decode_guidance_structure_scale}"
            )
        if self.discrete_init_mode not in {
            "dense_random",
            "no_bond_sparse",
            "no_bond_sparse_matched_rng",
        }:
            raise ValueError(
                "discrete_init_mode must be 'dense_random', 'no_bond_sparse', "
                f"or 'no_bond_sparse_matched_rng', got {self.discrete_init_mode!r}"
            )
        if not 0.0 <= self.discrete_train_fixed_prob <= 1.0:
            raise ValueError(
                "discrete_train_fixed_prob must be in [0, 1], "
                f"got {self.discrete_train_fixed_prob}"
            )
        if not 0.0 <= self.discrete_train_no_bond_edge_prob <= 1.0:
            raise ValueError(
                "discrete_train_no_bond_edge_prob must be in [0, 1], "
                f"got {self.discrete_train_no_bond_edge_prob}"
            )
        if self.discrete_train_no_bond_edge_min_t < 0:
            raise ValueError("discrete_train_no_bond_edge_min_t must be >= 0")
        if (
            self.discrete_train_no_bond_edge_max_t is not None
            and self.discrete_train_no_bond_edge_max_t < self.discrete_train_no_bond_edge_min_t
        ):
            raise ValueError(
                "discrete_train_no_bond_edge_max_t must be >= discrete_train_no_bond_edge_min_t "
                "when set"
            )
        if not 0.0 <= self.discrete_train_self_condition_prob <= 1.0:
            raise ValueError(
                "discrete_train_self_condition_prob must be in [0, 1], "
                f"got {self.discrete_train_self_condition_prob}"
            )
        if self.discrete_train_self_condition_min_t < 0:
            raise ValueError("discrete_train_self_condition_min_t must be >= 0")
        if (
            self.discrete_train_self_condition_max_t is not None
            and self.discrete_train_self_condition_max_t < self.discrete_train_self_condition_min_t
        ):
            raise ValueError(
                "discrete_train_self_condition_max_t must be >= discrete_train_self_condition_min_t "
                "when set"
            )

        self.pos_diffuser = GaussianDiffuser(self.num_timesteps, schedule=beta_schedule)
        self.center_diffuser = GaussianDiffuser(self.num_timesteps, schedule=self.center_beta_schedule)
        self.structure_diffuser = GaussianDiffuser(self.num_timesteps, schedule=self.structure_beta_schedule)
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
        if self.enable_property_condition:
            if self.property_condition_dim <= 0:
                raise ValueError("property_condition_dim must be > 0 when property conditioning is enabled")
            self.property_cond_proj = nn.Sequential(
                nn.Linear(self.property_condition_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.property_cond_gate = nn.Parameter(
                torch.tensor(float(property_condition_gate_init), dtype=torch.float32)
            )
            nn.init.zeros_(self.property_cond_proj[-1].weight)
            nn.init.zeros_(self.property_cond_proj[-1].bias)
        else:
            self.property_cond_proj = None
            self.property_cond_gate = None
        if self.enable_motif_prediction:
            if self.motif_dim <= 0:
                raise ValueError("motif_dim must be > 0 when motif prediction is enabled")
            mh = int(motif_hidden_dim or hidden_dim)
            self.motif_head = nn.Sequential(
                nn.Linear(hidden_dim, mh),
                nn.SiLU(),
                nn.Linear(mh, int(self.motif_dim)),
            )
        else:
            self.motif_head = None
        if self.enable_motif_topology_bias:
            if not self.enable_motif_prediction:
                raise ValueError("enable_motif_topology_bias requires enable_motif_prediction=True")
            self.motif_node_bias = nn.Sequential(
                nn.Linear(int(self.motif_dim), hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.node_dim),
            )
            self.motif_edge_bias = nn.Sequential(
                nn.Linear(int(self.motif_dim), hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.bond_dim),
            )
            self.motif_node_bias_gate = nn.Parameter(torch.tensor(float(motif_bias_gate_init), dtype=torch.float32))
            self.motif_edge_bias_gate = nn.Parameter(torch.tensor(float(motif_bias_gate_init), dtype=torch.float32))
            nn.init.zeros_(self.motif_node_bias[-1].weight)
            nn.init.zeros_(self.motif_node_bias[-1].bias)
            nn.init.zeros_(self.motif_edge_bias[-1].weight)
            nn.init.zeros_(self.motif_edge_bias[-1].bias)
        else:
            self.motif_node_bias = None
            self.motif_edge_bias = None
            self.motif_node_bias_gate = None
            self.motif_edge_bias_gate = None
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
        self.atom_count_stats_proj = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.atom_count_adapter = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.atom_count_adapter_gate = nn.Parameter(
            torch.tensor(float(atom_count_adapter_gate_init), dtype=torch.float32)
        )
        nn.init.zeros_(self.atom_count_adapter[-1].weight)
        nn.init.zeros_(self.atom_count_adapter[-1].bias)
        cond_dim = density_dim + (1 if self.enable_protein_sdf_condition else 0)
        self.denoiser = GraphDenoiser(
            node_dim=self.node_dim,
            bond_dim=self.bond_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            cutoff=self.cutoff,
            time_dim=hidden_dim,
            cond_dim=cond_dim,
        )
        node_refiner_cond_dim = density_dim + (1 if self.enable_protein_sdf_condition else 0)
        self.topology_refiner = TopologyLogitRefiner(
            node_dim=self.node_dim,
            bond_dim=self.bond_dim,
            density_dim=density_dim,
            node_cond_dim=node_refiner_cond_dim,
            hidden_dim=int(topology_refiner_hidden_dim or hidden_dim),
            gate_init=float(topology_refiner_gate_init),
            max_delta=float(topology_refiner_max_delta),
        )
        if self.enable_graph_prior_logit_adapter:
            self.graph_prior_logit_adapter = GraphPriorLogitAdapter(
                node_dim=self.node_dim,
                bond_dim=self.bond_dim,
                global_dim=hidden_dim,
                hidden_dim=int(graph_prior_logit_adapter_hidden_dim or hidden_dim),
                gate_init=float(graph_prior_logit_adapter_gate_init),
                max_delta=float(graph_prior_logit_adapter_max_delta),
                start_t=int(graph_prior_logit_adapter_start_t),
                full_t=int(graph_prior_logit_adapter_full_t),
                enable_node=bool(graph_prior_logit_adapter_enable_node),
                enable_edge=bool(graph_prior_logit_adapter_enable_edge),
            )
        else:
            self.graph_prior_logit_adapter = None
        if self.enable_aromatic_logit_adapter:
            self.aromatic_logit_adapter = AromaticLogitAdapter(
                node_dim=self.node_dim,
                bond_dim=self.bond_dim,
                global_dim=hidden_dim,
                hidden_dim=int(aromatic_logit_adapter_hidden_dim or hidden_dim),
                gate_init=float(aromatic_logit_adapter_gate_init),
                max_delta=float(aromatic_logit_adapter_max_delta),
                start_t=int(aromatic_logit_adapter_start_t),
                full_t=int(aromatic_logit_adapter_full_t),
            )
        else:
            self.aromatic_logit_adapter = None
        self.pocket_control = PocketControlBranch(
            cond_dim=density_dim,
            global_dim=hidden_dim,
            hidden_dim=hidden_dim,
            edge_dim=hidden_dim,
            num_layers=num_layers,
            zero_init=bool(pocket_control_zero_init),
        )
        self.pocket_rbf_control = PocketRBFControlBranch(
            node_dim=self.node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            radius=float(pocket_rbf_radius),
            topk=int(pocket_rbf_topk),
            rbf_bins=int(pocket_rbf_bins),
            gate_init=float(pocket_rbf_gate_init),
            zero_init=bool(pocket_rbf_control_zero_init),
        )
        self.pocket_rbf_coord_control = PocketRBFCoordControlBranch(
            node_dim=self.node_dim,
            hidden_dim=hidden_dim,
            radius=float(pocket_rbf_radius),
            topk=int(pocket_rbf_topk),
            rbf_bins=int(pocket_rbf_bins),
            gate_init=float(pocket_rbf_coord_gate_init),
            max_delta=float(pocket_rbf_coord_max_delta),
            base_clash_strength=float(pocket_rbf_coord_base_clash_strength),
            clash_margin=float(pocket_rbf_coord_clash_margin),
            bond_preserve_strength=float(pocket_rbf_coord_bond_preserve_strength),
            bond_preserve_min_prob=float(pocket_rbf_coord_bond_preserve_min_prob),
            bond_preserve_rounds=int(pocket_rbf_coord_bond_preserve_rounds),
            fragment_rigid_strength=float(pocket_rbf_coord_fragment_rigid_strength),
            fragment_rigid_min_prob=float(pocket_rbf_coord_fragment_rigid_min_prob),
            fragment_rigid_max_size=int(pocket_rbf_coord_fragment_rigid_max_size),
            fragment_rigid_min_active_fraction=float(pocket_rbf_coord_fragment_rigid_min_active_fraction),
        )
        self.pocket_rbf_layerwise_coord_control = PocketRBFLayerwiseCoordControlBranch(
            node_dim=self.node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            radius=float(pocket_rbf_radius),
            topk=int(pocket_rbf_topk),
            rbf_bins=int(pocket_rbf_bins),
            gate_init=float(pocket_rbf_coord_gate_init),
            max_delta=float(pocket_rbf_coord_max_delta),
            base_clash_strength=float(pocket_rbf_coord_base_clash_strength),
            clash_margin=float(pocket_rbf_coord_clash_margin),
            bond_preserve_strength=float(pocket_rbf_coord_bond_preserve_strength),
            bond_preserve_min_prob=float(pocket_rbf_coord_bond_preserve_min_prob),
            bond_preserve_rounds=int(pocket_rbf_coord_bond_preserve_rounds),
            fragment_rigid_strength=float(pocket_rbf_coord_fragment_rigid_strength),
            fragment_rigid_min_prob=float(pocket_rbf_coord_fragment_rigid_min_prob),
            fragment_rigid_max_size=int(pocket_rbf_coord_fragment_rigid_max_size),
            fragment_rigid_min_active_fraction=float(pocket_rbf_coord_fragment_rigid_min_active_fraction),
        )
        self.rigid_pose_head = RigidPoseCorrectionHead(
            node_dim=self.node_dim,
            global_dim=hidden_dim,
            hidden_dim=hidden_dim,
            radius=float(pocket_rbf_radius),
            topk=int(pocket_rbf_topk),
            gate_init=float(rigid_pose_gate_init),
            max_delta=float(rigid_pose_max_delta),
            clash_margin=float(pocket_rbf_coord_clash_margin),
        )

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        device = next(self.parameters()).device
        self.pos_diffuser.to(device)
        self.center_diffuser.to(device)
        self.structure_diffuser.to(device)
        return self

    @staticmethod
    def _graph_mean(x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        mean = torch.zeros((int(num_graphs), x.size(-1)), device=x.device, dtype=x.dtype)
        if x.numel():
            mean.index_add_(0, batch, x)
        counts = torch.bincount(batch, minlength=int(num_graphs)).to(device=x.device, dtype=x.dtype)
        return mean / counts.clamp_min(1.0).unsqueeze(-1)

    def _decompose_positions(
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        center = self._graph_mean(x, batch, num_graphs)
        structure = x - center[batch]
        return center, structure

    @staticmethod
    def _center_noise_like(center: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        scale = counts.to(device=center.device, dtype=center.dtype).clamp_min(1.0).rsqrt().unsqueeze(-1)
        return torch.randn_like(center) * scale

    def _structure_noise_like(
        self,
        structure: torch.Tensor,
        batch: torch.Tensor,
        counts: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        noise = torch.randn_like(structure)
        noise = noise - self._graph_mean(noise, batch, num_graphs)[batch]
        counts_float = counts.to(device=structure.device, dtype=structure.dtype)
        variance_scale = torch.zeros_like(counts_float)
        valid = counts_float > 1.0
        variance_scale[valid] = torch.sqrt(counts_float[valid] / (counts_float[valid] - 1.0))
        return noise * variance_scale[batch].unsqueeze(-1)

    def _sample_decoupled_from_clean(
        self,
        *,
        clean_x: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        num_graphs = int(t.numel())
        counts = torch.bincount(batch, minlength=num_graphs)
        graph_batch = torch.arange(num_graphs, device=batch.device, dtype=torch.long)
        clean_center, clean_structure = self._decompose_positions(clean_x, batch, num_graphs)
        center_noise = self._center_noise_like(clean_center, counts)
        structure_noise = self._structure_noise_like(clean_structure, batch, counts, num_graphs)
        center_t = self.center_diffuser.sample_from_x0(
            clean_center,
            t,
            graph_batch,
            noise=center_noise,
        )
        structure_t = self.structure_diffuser.sample_from_x0(
            clean_structure,
            t,
            batch,
            noise=structure_noise,
        )
        return center_t[batch] + structure_t

    def _sample_prev_decoupled_positions(
        self,
        *,
        pred_x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        num_graphs = int(t.numel())
        counts = torch.bincount(batch, minlength=num_graphs)
        graph_batch = torch.arange(num_graphs, device=batch.device, dtype=torch.long)
        pred_center0, pred_structure0 = self._decompose_positions(pred_x0, batch, num_graphs)
        center_t, structure_t = self._decompose_positions(xt, batch, num_graphs)

        center_mean = self.center_diffuser.q_posterior_mean(
            pred_center0,
            center_t,
            t,
            graph_batch,
        )
        structure_mean = self.structure_diffuser.q_posterior_mean(
            pred_structure0,
            structure_t,
            t,
            batch,
        )
        center_noise = self._center_noise_like(center_mean, counts)
        structure_noise = self._structure_noise_like(structure_mean, batch, counts, num_graphs)
        center_log_var = self.center_diffuser.posterior_logvar[t].unsqueeze(-1)
        structure_log_var = self.structure_diffuser.posterior_logvar[t][batch].unsqueeze(-1)
        center_sample = center_mean + torch.exp(0.5 * center_log_var) * center_noise
        structure_sample = structure_mean + torch.exp(0.5 * structure_log_var) * structure_noise
        center_prev = torch.where((t == 0).unsqueeze(-1), center_mean, center_sample)
        structure_prev = torch.where((t == 0)[batch].unsqueeze(-1), structure_mean, structure_sample)
        return center_prev[batch] + structure_prev

    def _blend_decoupled_guidance(
        self,
        *,
        base_x: torch.Tensor,
        guided_x: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if not self.enable_decoupled_pos_diffusion:
            return guided_x
        num_graphs = int(t.numel())
        delta = guided_x - base_x
        mean_center_delta = self._graph_mean(delta, batch, num_graphs)
        center_delta = mean_center_delta
        if self.decode_guidance_center_mode == "magnitude_weighted":
            weights = delta.norm(dim=-1).pow(self.decode_guidance_center_weight_power)
            weight_sum = torch.zeros((num_graphs,), device=delta.device, dtype=delta.dtype)
            weighted_delta_sum = torch.zeros_like(mean_center_delta)
            weight_sum.index_add_(0, batch, weights)
            weighted_delta_sum.index_add_(0, batch, delta * weights.unsqueeze(-1))
            weighted_center_delta = weighted_delta_sum / weight_sum.clamp_min(1.0e-12).unsqueeze(-1)
            weighted_center_delta = torch.where(
                (weight_sum > 1.0e-12).unsqueeze(-1),
                weighted_center_delta,
                mean_center_delta,
            )
            center_delta = (
                (1.0 - self.decode_guidance_center_mix) * mean_center_delta
                + self.decode_guidance_center_mix * weighted_center_delta
            )
        structure_delta = delta - mean_center_delta[batch]
        start_t = float(self.decode_guidance_structure_start_t)
        full_t = float(self.decode_guidance_structure_full_t)
        if start_t <= full_t:
            ramp = (t.to(dtype=base_x.dtype) <= start_t).to(dtype=base_x.dtype)
        else:
            ramp = ((start_t - t.to(dtype=base_x.dtype)) / (start_t - full_t)).clamp(0.0, 1.0)
        structure_scale = float(self.decode_guidance_structure_scale) * ramp
        return base_x + center_delta[batch] + structure_scale[batch].unsqueeze(-1) * structure_delta

    def _stabilize_decoupled_positions(
        self,
        *,
        x: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
        max_radius: float | None,
    ) -> torch.Tensor:
        center, structure = self._decompose_positions(x, batch, num_graphs)
        if max_radius is not None:
            radius = structure.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
            structure = structure * torch.minimum(
                torch.ones_like(radius),
                float(max_radius) / radius,
            )
        structure = structure - self._graph_mean(structure, batch, num_graphs)[batch]
        return center[batch] + structure

    @staticmethod
    def _apply_renoise_rigid_delta(
        *,
        state_x: torch.Tensor,
        graph_delta: torch.Tensor,
        batch: torch.Tensor,
        state_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if state_mode == "offset":
            return state_x, graph_delta, torch.zeros_like(graph_delta)
        if state_mode == "center_state":
            return state_x + graph_delta[batch], torch.zeros_like(graph_delta), graph_delta
        raise ValueError(
            f"renoise_rigid_state_mode must be 'offset' or 'center_state', got {state_mode!r}"
        )

    def _replace_graph_center(
        self,
        *,
        state_x: torch.Tensor,
        graph_center: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        current_center = self._graph_mean(
            state_x,
            batch,
            int(graph_center.size(0)),
        )
        return state_x + (graph_center - current_center)[batch]

    def _transport_decoupled_rigid_next_state(
        self,
        *,
        base_next_x: torch.Tensor,
        base_clean_x: torch.Tensor,
        guided_clean_x: torch.Tensor,
        next_t: torch.Tensor,
        batch: torch.Tensor,
        rotation_matrices: torch.Tensor,
    ) -> torch.Tensor:
        if not self.enable_decoupled_pos_diffusion:
            raise ValueError(
                "Rigid next-state transport requires decoupled position diffusion"
            )
        num_graphs = int(next_t.numel())
        base_next_center, base_next_structure = self._decompose_positions(
            base_next_x,
            batch,
            num_graphs,
        )
        base_clean_center, _ = self._decompose_positions(
            base_clean_x,
            batch,
            num_graphs,
        )
        guided_clean_center, _ = self._decompose_positions(
            guided_clean_x,
            batch,
            num_graphs,
        )
        center_scale = self.center_diffuser.sqrt_alphas_cumprod[
            next_t
        ].to(
            device=base_next_x.device,
            dtype=base_next_x.dtype,
        ).unsqueeze(-1)
        transported_center = (
            base_next_center
            + center_scale * (guided_clean_center - base_clean_center)
        )
        if rotation_matrices.shape != (num_graphs, 3, 3):
            raise ValueError(
                "rotation_matrices must have shape "
                f"({num_graphs}, 3, 3), got {tuple(rotation_matrices.shape)}"
            )
        transported_structure = torch.bmm(
            rotation_matrices[batch],
            base_next_structure.unsqueeze(-1),
        ).squeeze(-1)
        transported_structure = (
            transported_structure
            - self._graph_mean(
                transported_structure,
                batch,
                num_graphs,
            )[batch]
        )
        return transported_center[batch] + transported_structure

    def set_discrete_sample_impl(self, sample_impl: str) -> None:
        self.discrete_sample_impl = str(sample_impl)
        self.node_diffuser.set_sample_impl(sample_impl)
        self.edge_diffuser.set_sample_impl(sample_impl)

    def set_discrete_init_mode(self, discrete_init_mode: str) -> None:
        discrete_init_mode = str(discrete_init_mode)
        if discrete_init_mode not in {
            "dense_random",
            "no_bond_sparse",
            "no_bond_sparse_matched_rng",
        }:
            raise ValueError(
                "discrete_init_mode must be 'dense_random', 'no_bond_sparse', "
                f"or 'no_bond_sparse_matched_rng', got {discrete_init_mode!r}"
            )
        self.discrete_init_mode = discrete_init_mode

    def _sample_initial_edge_types(
        self,
        *,
        edge_marginals: torch.Tensor,
        num_edges: int,
    ) -> torch.Tensor:
        if int(num_edges) <= 0:
            return torch.zeros((0,), device=edge_marginals.device, dtype=torch.long)
        if self.discrete_init_mode == "dense_random":
            return torch.multinomial(edge_marginals, num_samples=int(num_edges), replacement=True)
        if self.discrete_init_mode == "no_bond_sparse_matched_rng":
            torch.multinomial(edge_marginals, num_samples=int(num_edges), replacement=True)
        return torch.zeros((int(num_edges),), device=edge_marginals.device, dtype=torch.long)

    @staticmethod
    def _sample_mixed_training_categories(
        *,
        diffuser: CategoricalDiffuser,
        log_v0: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        fixed_graph_mask: torch.Tensor,
    ) -> torch.Tensor:
        if bool(fixed_graph_mask.all()):
            return diffuser.q_sample(log_v0, t, batch, impl="fixed_gumbel")
        if not bool(fixed_graph_mask.any()):
            return diffuser.q_sample(log_v0, t, batch, impl="legacy_buggy_gumbel")
        legacy = diffuser.q_sample(log_v0, t, batch, impl="legacy_buggy_gumbel")
        fixed = diffuser.q_sample(log_v0, t, batch, impl="fixed_gumbel")
        return torch.where(fixed_graph_mask[batch], fixed, legacy)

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

    def _apply_node_loss_weighting(
        self,
        *,
        node_raw: torch.Tensor,
        node_logits: torch.Tensor,
        node_labels: torch.Tensor,
        device: torch.device,
        node_focal_alpha: torch.Tensor | list[float] | None,
        node_focal_gamma: float,
    ) -> torch.Tensor:
        if node_raw.numel() == 0:
            return node_raw
        if node_focal_alpha is not None:
            alpha = torch.as_tensor(node_focal_alpha, device=device, dtype=node_raw.dtype)
            if alpha.numel() != self.node_dim:
                raise ValueError(f"node_focal_alpha must have {self.node_dim} elements, got {alpha.numel()}")
            node_raw = node_raw * alpha[node_labels]
        if float(node_focal_gamma) > 0.0:
            probs = torch.softmax(node_logits, dim=-1)
            pt = probs.gather(1, node_labels.view(-1, 1)).squeeze(1).clamp(1e-6, 1.0)
            node_raw = node_raw * (1.0 - pt).pow(float(node_focal_gamma))
        return node_raw

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if values.numel() == 0:
            return values.new_zeros(())
        if mask is None:
            return values.mean()
        mask_f = mask.to(device=values.device, dtype=values.dtype).view(-1)
        if mask_f.numel() != values.numel():
            raise ValueError(
                f"mask shape {tuple(mask_f.shape)} does not match values shape {tuple(values.shape)}"
            )
        denom = mask_f.sum()
        if float(denom.item()) <= 0.0:
            return values.new_zeros(())
        return (values.view(-1) * mask_f).sum() / denom.clamp_min(1.0)

    def _encode_condition(
        self,
        cctbx: torch.Tensor,
        *,
        protein_cctbx: torch.Tensor | None = None,
        property_cond: torch.Tensor | None = None,
        enable_protein_condition: bool = False,
        cfg_drop: bool = False,
        ligand_reference_density: torch.Tensor | None = None,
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
            elif (
                self.enable_pocket_control_branch
                or self.enable_pocket_rbf_control
                or self.enable_pocket_rbf_coord_control
                or self.enable_pocket_rbf_layerwise_coord_control
                or self.enable_rigid_pose_head
            ):
                # V3 Pure-L: keep ligand density feature volume L 100% uncorrupted for sharp F1!
                fused = ligand_feat
            else:
                fused = ligand_feat + protein_feat
        else:
            fused = ligand_feat
        center_volume = cctbx if ligand_reference_density is None or cfg_drop else ligand_reference_density
        density_center = compute_density_center(volume=center_volume, grid_extent=self.grid_extent)
        pooled = self.cond_pool(fused)
        pooled = self._apply_property_condition(
            pooled=pooled,
            property_cond=property_cond,
            cfg_drop=cfg_drop,
        )
        return fused, pooled, density_center

    def _apply_property_condition(
        self,
        *,
        pooled: torch.Tensor,
        property_cond: torch.Tensor | None,
        cfg_drop: bool = False,
    ) -> torch.Tensor:
        if not self.enable_property_condition:
            return pooled
        if self.property_cond_proj is None or self.property_cond_gate is None:
            return pooled
        num_graphs = int(pooled.size(0))
        if property_cond is None:
            prop = pooled.new_zeros((num_graphs, self.property_condition_dim))
        else:
            prop = property_cond.to(device=pooled.device, dtype=pooled.dtype)
            if prop.dim() == 1:
                prop = prop.view(1, -1)
            if prop.size(0) == 1 and num_graphs > 1:
                prop = prop.repeat(num_graphs, 1)
            if prop.size(0) != num_graphs:
                raise ValueError(
                    f"property_cond batch size {prop.size(0)} does not match condition batch size {num_graphs}"
                )
            if prop.size(1) != self.property_condition_dim:
                raise ValueError(
                    f"property_cond dim {prop.size(1)} does not match configured dim {self.property_condition_dim}"
                )
        if cfg_drop:
            prop = torch.zeros_like(prop)
        elif self.training and self.property_condition_dropout_prob > 0.0:
            keep = (
                torch.rand((num_graphs, 1), device=pooled.device, dtype=pooled.dtype)
                >= float(self.property_condition_dropout_prob)
            )
            prop = prop * keep
        delta = self.property_cond_proj(prop)
        return pooled + torch.sigmoid(self.property_cond_gate) * delta

    def _motif_logits_from_condition(self, cond_graph: torch.Tensor) -> torch.Tensor | None:
        if not self.enable_motif_prediction or self.motif_head is None:
            return None
        return self.motif_head(cond_graph)

    def _motif_time_gate(self, t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        start_t = float(self.motif_bias_start_t)
        full_t = float(self.motif_bias_full_t)
        t_float = t.to(dtype=dtype)
        if start_t <= full_t:
            return (t_float <= start_t).to(dtype=dtype)
        return ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)

    def _apply_motif_topology_bias(
        self,
        *,
        node_logits: torch.Tensor,
        edge_logits: torch.Tensor,
        cond_graph: torch.Tensor,
        t: torch.Tensor,
        node_batch: torch.Tensor,
        edge_batch: torch.Tensor,
        motif_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        motif_logits = self._motif_logits_from_condition(cond_graph)
        if (
            not self.enable_motif_topology_bias
            or self.motif_node_bias is None
            or self.motif_edge_bias is None
            or self.motif_node_bias_gate is None
            or self.motif_edge_bias_gate is None
        ):
            return node_logits, edge_logits, motif_logits
        num_graphs = int(cond_graph.size(0))
        if motif_cond is not None:
            motif_prob = motif_cond.to(device=cond_graph.device, dtype=cond_graph.dtype)
            if motif_prob.dim() == 1:
                motif_prob = motif_prob.view(1, -1)
            if motif_prob.size(0) == 1 and num_graphs > 1:
                motif_prob = motif_prob.repeat(num_graphs, 1)
            if motif_prob.shape != (num_graphs, int(self.motif_dim)):
                raise ValueError(
                    "motif_cond must have shape "
                    f"({num_graphs}, {int(self.motif_dim)}), got {tuple(motif_prob.shape)}"
                )
            motif_prob = motif_prob.clamp(0.0, 1.0)
        else:
            if motif_logits is None:
                return node_logits, edge_logits, motif_logits
            motif_prob = torch.sigmoid(motif_logits)
        if self.training and self.motif_condition_dropout_prob > 0.0:
            keep = (
                torch.rand((motif_prob.size(0), 1), device=motif_prob.device, dtype=motif_prob.dtype)
                >= float(self.motif_condition_dropout_prob)
            )
            motif_prob = motif_prob * keep
        graph_gate = self._motif_time_gate(t, dtype=node_logits.dtype)
        node_delta = torch.tanh(self.motif_node_bias(motif_prob).to(dtype=node_logits.dtype)) * float(self.motif_bias_max_delta)
        node_logits = node_logits + (
            torch.sigmoid(self.motif_node_bias_gate).to(dtype=node_logits.dtype)
            * graph_gate[node_batch].unsqueeze(-1)
            * node_delta[node_batch]
        )
        if edge_logits.numel() and edge_batch.numel():
            edge_delta = torch.tanh(self.motif_edge_bias(motif_prob).to(dtype=edge_logits.dtype)) * float(self.motif_bias_max_delta)
            edge_logits = edge_logits + (
                torch.sigmoid(self.motif_edge_bias_gate).to(dtype=edge_logits.dtype)
                * graph_gate[edge_batch].unsqueeze(-1)
                * edge_delta[edge_batch]
            )
        return node_logits, edge_logits, motif_logits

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

    def _protein_sdf_node_condition(
        self,
        *,
        x_abs: torch.Tensor,
        ligand_atom_types: torch.Tensor,
        ligand_batch: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        margin: float,
    ) -> torch.Tensor:
        sdf = protein_vdw_signed_distance(
            ligand_x_abs=x_abs,
            ligand_atom_types=ligand_atom_types,
            ligand_batch=ligand_batch,
            protein_atom_pos=protein_atom_pos,
            protein_atom_types=protein_atom_type,
            protein_atom_batch=protein_atom_batch,
            margin=float(margin),
        )
        # Clamp to a stable local range and keep sign information.
        sdf = sdf.clamp(min=-3.0, max=3.0).unsqueeze(-1)
        return sdf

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

    def _density_count_stats(self, cctbx: torch.Tensor) -> torch.Tensor:
        flat = cctbx.float().flatten(1).clamp_min(0.0)
        mean = flat.mean(dim=1)
        std = flat.std(dim=1, unbiased=False)
        max_v = flat.max(dim=1).values
        log_mass = torch.log1p(flat.sum(dim=1)) / 10.0
        frac_005 = (flat > 0.05).to(dtype=flat.dtype).mean(dim=1)
        frac_010 = (flat > 0.10).to(dtype=flat.dtype).mean(dim=1)
        frac_020 = (flat > 0.20).to(dtype=flat.dtype).mean(dim=1)
        frac_040 = (flat > 0.40).to(dtype=flat.dtype).mean(dim=1)
        return torch.stack(
            [mean, std, max_v, log_mass, frac_005, frac_010, frac_020, frac_040],
            dim=1,
        )

    def _apply_atom_count_adapter(self, *, pooled: torch.Tensor, cctbx: torch.Tensor) -> torch.Tensor:
        if not self.enable_atom_count_adapter:
            return pooled
        stats = self._density_count_stats(cctbx).to(device=pooled.device, dtype=pooled.dtype)
        stats_feat = self.atom_count_stats_proj(stats)
        delta = self.atom_count_adapter(torch.cat([pooled, stats_feat], dim=1))
        return pooled + torch.sigmoid(self.atom_count_adapter_gate) * delta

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
        pooled = self._apply_atom_count_adapter(pooled=pooled, cctbx=cctbx)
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
        protein_atom_pos: torch.Tensor | None = None,
        protein_atom_type: torch.Tensor | None = None,
        protein_atom_batch: torch.Tensor | None = None,
        motif_cond: torch.Tensor | None = None,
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
            edge_cond = self._sample_local_density_features(
                cond_volume=cond_volume,
                points_xyz=midpoints,
                batch=batch_index[row],
                is_edge=True,
            )
            if self.enable_protein_sdf_condition:
                edge_cond = torch.cat([edge_cond, edge_cond.new_zeros((edge_cond.size(0), 1))], dim=-1)
        else:
            bond_idx_mp = torch.zeros((0,), device=x_noisy.device, dtype=torch.long)
            vt_edge_mp = torch.zeros((0,), device=x_noisy.device, dtype=torch.long)
            edge_cond = x_noisy.new_zeros((0, cond_volume.size(1) + (1 if self.enable_protein_sdf_condition else 0)))

        node_cond = self._sample_local_density_features(
            cond_volume=cond_volume,
            points_xyz=x_abs,
            batch=batch_index,
            is_edge=False,
        )
        if self.enable_protein_sdf_condition:
            sdf_cond = self._protein_sdf_node_condition(
                x_abs=x_abs,
                ligand_atom_types=vt_node,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_type=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                margin=float(self.pocket_rbf_coord_clash_margin),
            )
            node_cond = torch.cat([node_cond, sdf_cond], dim=-1)

        node_layer_control = None
        edge_layer_control = None
        coord_layer_control = None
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
        if (
            self.enable_pocket_rbf_control
            and protein_cond_graph is not None
            and protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
        ):
            rbf_node_control = self.pocket_rbf_control(
                ligand_pos=x_abs,
                ligand_atom_state=vt_node,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_type=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                global_feat=protein_cond_graph,
            )
            if node_layer_control is None:
                node_layer_control = rbf_node_control
            else:
                node_layer_control = [
                    base_control + rbf_control
                    for base_control, rbf_control in zip(node_layer_control, rbf_node_control)
                ]

        if (
            self.enable_pocket_rbf_layerwise_coord_control
            and protein_cond_graph is not None
            and protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
        ):
            coord_layer_control = self.pocket_rbf_layerwise_coord_control(
                ligand_pos=x_abs,
                ligand_atom_state=vt_node,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_type=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                global_feat=protein_cond_graph,
                edge_index=edge_index_complete,
                edge_probs=F.one_hot(vt_edge, num_classes=self.bond_dim).to(dtype=x_noisy.dtype) if vt_edge.numel() else None,
            )

        pred_x0, node_logits, edge_logits = self.denoiser(
            x_noisy=x_noisy,
            h_noisy=F.one_hot(vt_node, self.node_dim).float(),
            node_cond=node_cond,
            edge_index=edge_index_mp,
            edge_attr_noisy=F.one_hot(vt_edge_mp, self.bond_dim).float(),
            edge_cond=edge_cond,
            bond_idx_mp=bond_idx_mp,
            edge_index_complete=edge_index_complete,
            edge_attr_noisy_complete=F.one_hot(vt_edge, self.bond_dim).float(),
            t_float=t.float() / float(self.num_timesteps),
            batch=batch_index,
            cond_graph=cond_graph,
            node_layer_control=node_layer_control,
            edge_layer_control=edge_layer_control,
            coord_layer_control=coord_layer_control,
        )
        if self.enable_topology_refiner:
            if edge_index_complete.numel() > 0:
                edge_row_complete, edge_col_complete = edge_index_complete
                pred_abs = pred_x0.detach() + density_center[batch_index]
                edge_midpoints_complete = 0.5 * (pred_abs[edge_row_complete] + pred_abs[edge_col_complete])
                edge_refiner_cond = self._sample_local_density_features(
                    cond_volume=cond_volume,
                    points_xyz=edge_midpoints_complete,
                    batch=batch_index[edge_row_complete],
                    is_edge=True,
                )
            else:
                edge_refiner_cond = x_noisy.new_zeros((0, cond_volume.size(1)))
            node_logits, edge_logits = self.topology_refiner(
                node_logits=node_logits,
                edge_logits=edge_logits,
                node_cond=node_cond,
                edge_cond=edge_refiner_cond,
                edge_index=edge_index_complete,
                x_ref=pred_x0,
            )
        edge_batch_complete = (
            batch_index[edge_index_complete[0]]
            if edge_index_complete.numel() > 0
            else torch.zeros((0,), device=x_noisy.device, dtype=torch.long)
        )
        node_logits, edge_logits, _ = self._apply_motif_topology_bias(
            node_logits=node_logits,
            edge_logits=edge_logits,
            cond_graph=cond_graph,
            t=t,
            node_batch=batch_index,
            edge_batch=edge_batch_complete,
            motif_cond=motif_cond,
        )
        if self.enable_graph_prior_logit_adapter and self.graph_prior_logit_adapter is not None:
            node_logits, edge_logits = self.graph_prior_logit_adapter(
                node_logits=node_logits,
                edge_logits=edge_logits,
                cond_graph=cond_graph,
                t=t,
                node_batch=batch_index,
                edge_index=edge_index_complete,
                edge_batch=edge_batch_complete,
                x_ref=pred_x0,
            )
        if self.enable_aromatic_logit_adapter and self.aromatic_logit_adapter is not None:
            edge_logits = self.aromatic_logit_adapter(
                node_logits=node_logits,
                edge_logits=edge_logits,
                cond_graph=cond_graph,
                t=t,
                edge_index=edge_index_complete,
                edge_batch=edge_batch_complete,
                x_ref=pred_x0,
            )
        if (
            self.enable_pocket_rbf_coord_control
            and protein_cond_graph is not None
            and protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
        ):
            pred_atom_state = node_logits.argmax(dim=-1).to(dtype=torch.long)
            coord_delta = self.pocket_rbf_coord_control(
                ligand_pos=pred_x0 + density_center[batch_index],
                ligand_atom_state=pred_atom_state,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_type=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                global_feat=protein_cond_graph,
                edge_index=edge_index_complete,
                edge_probs=F.softmax(edge_logits, dim=-1) if edge_logits.numel() else None,
            )
            # Smoothly gate post-denoiser clean-state coordinate refinement to low/mid noise (t <= 300)
            rc_gate = ((300.0 - t.float()) / 200.0).clamp(0.0, 1.0)
            pred_x0 = pred_x0 + coord_delta * rc_gate[batch_index].view(-1, 1)
        if (
            self.enable_rigid_pose_head
            and protein_cond_graph is not None
            and protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
        ):
            start_t = float(self.rigid_pose_start_t)
            full_t = float(self.rigid_pose_full_t)
            if start_t <= full_t:
                time_gate = (t.float() <= start_t).to(dtype=pred_x0.dtype)
            else:
                time_gate = ((start_t - t.float()) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            pred_atom_state = node_logits.argmax(dim=-1).to(dtype=torch.long)
            rigid_delta = self.rigid_pose_head(
                ligand_pos=pred_x0 + density_center[batch_index],
                ligand_atom_state=pred_atom_state,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_type=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                global_feat=protein_cond_graph,
            )
            pred_x0 = pred_x0 + rigid_delta[batch_index] * time_gate[batch_index].view(-1, 1)
        return pred_x0, node_logits, edge_logits

    def _sample_prev_positions(
        self,
        *,
        pred_x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.enable_decoupled_pos_diffusion:
            if self.sample_step_mode == "posterior":
                return self._sample_prev_decoupled_positions(
                    pred_x0=pred_x0,
                    xt=xt,
                    t=t,
                    batch=batch,
                )
            t_prev = (t - 1).clamp_min(0)
            renoised = self._sample_decoupled_from_clean(
                clean_x=pred_x0,
                t=t_prev,
                batch=batch,
            )
            is0 = (t == 0)[batch].unsqueeze(-1)
            return torch.where(is0, pred_x0, renoised)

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
            final_clean = log_sample_categorical(F.log_softmax(pred_logits, dim=-1))
        is0 = (t == 0)[batch]
        return torch.where(is0, final_clean, renoised)

    @staticmethod
    def _kabsch_align_to_reference(
        *,
        candidate_x: torch.Tensor,
        reference_x: torch.Tensor,
    ) -> torch.Tensor:
        if candidate_x.numel() == 0 or reference_x.numel() == 0:
            return candidate_x
        if candidate_x.shape != reference_x.shape:
            raise ValueError(
                "candidate_x and reference_x must have the same shape for Kabsch alignment"
            )
        if candidate_x.size(0) <= 1:
            return candidate_x - candidate_x.mean(dim=0, keepdim=True) + reference_x.mean(dim=0, keepdim=True)

        cand_center = candidate_x.mean(dim=0, keepdim=True)
        ref_center = reference_x.mean(dim=0, keepdim=True)
        cand_zero = candidate_x - cand_center
        ref_zero = reference_x - ref_center
        cov = cand_zero.transpose(0, 1) @ ref_zero
        try:
            u, _, vh = torch.linalg.svd(cov, full_matrices=False)
            rot = u @ vh
            if torch.det(rot) < 0:
                u = u.clone()
                u[:, -1] = -u[:, -1]
                rot = u @ vh
            return cand_zero @ rot + ref_center
        except RuntimeError:
            return cand_zero + ref_center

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
        max_small_cycle_breaks: int,
        max_ring_size: int,
        sample_proj_steps: int,
        sample_proj_strength: float,
        ring_aware_projection: bool,
        adaptive_short_bond_projection: bool,
        adaptive_extra_steps: int,
        adaptive_extra_start_t: int,
        adaptive_short_bond_trigger: float,
        adaptive_short_bond_target: float,
        long_bond_projection: bool,
        long_bond_steps: int,
        long_bond_start_t: int,
        long_bond_strength: float,
        long_bond_trigger: float,
        long_bond_target: float,
        angle_outlier_projection: bool,
        angle_outlier_extra_steps: int,
        angle_outlier_start_t: int,
        angle_outlier_strength: float,
        angle_outlier_threshold_deg: float,
        protein_clearance_gate: bool,
        protein_clearance_tolerance: float,
        protein_clearance_margin: float,
        protein_clearance_max_atoms: int,
        protein_clearance_radius: float,
        pose_preserving_angle_repair: bool,
        pose_max_center_shift: float,
        pose_max_kabsch_rmsd: float,
        pose_bond_ratio_tolerance: float,
        batch_index: torch.Tensor,
        sample_center: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        current_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        clean_h = node_logits.argmax(dim=-1).to(dtype=torch.long)
        if final_discrete_argmax:
            clean_e = edge_logits.argmax(dim=-1).to(dtype=torch.long)
        else:
            clean_e = log_sample_categorical(F.log_softmax(edge_logits, dim=-1))

        def _run_repair(*, use_angle_outlier: bool) -> dict[str, object]:
            return repair_generated_batch(
                x=pred_x0,
                h=clean_h,
                edge_index=edge_index_complete,
                edge_type=clean_e,
                ptr=ptr,
                edge_probs=F.softmax(edge_logits, dim=-1) if edge_logits.numel() else None,
                sample_proj_steps=int(sample_proj_steps),
                sample_proj_strength=float(sample_proj_strength),
                ring_aware_projection=bool(ring_aware_projection),
                adaptive_short_bond_projection=bool(adaptive_short_bond_projection),
                adaptive_extra_steps=int(adaptive_extra_steps),
                adaptive_extra_start_t=int(adaptive_extra_start_t),
                adaptive_short_bond_trigger=float(adaptive_short_bond_trigger),
                adaptive_short_bond_target=float(adaptive_short_bond_target),
                long_bond_projection=bool(long_bond_projection),
                long_bond_steps=int(long_bond_steps),
                long_bond_start_t=int(long_bond_start_t),
                long_bond_strength=float(long_bond_strength),
                long_bond_trigger=float(long_bond_trigger),
                long_bond_target=float(long_bond_target),
                angle_outlier_projection=bool(use_angle_outlier),
                angle_outlier_extra_steps=int(angle_outlier_extra_steps),
                angle_outlier_start_t=int(angle_outlier_start_t),
                angle_outlier_strength=float(angle_outlier_strength),
                angle_outlier_threshold_deg=float(angle_outlier_threshold_deg),
                current_t=current_t,
                min_distance_scale=float(self.min_distance_scale),
                min_ring_size=int(min_ring_size),
                max_small_cycle_breaks=int(max_small_cycle_breaks),
                max_ring_size=int(max_ring_size),
            )

        current_t_tensor = torch.as_tensor(current_t, device=pred_x0.device)
        angle_window_active = bool(
            (current_t_tensor <= int(angle_outlier_start_t)).any().item()
        )
        repair_diag: dict[str, float] = {
            "angle_window_active": float(angle_window_active),
            "angle_gate_enabled": 0.0,
            "angle_pose_preserve_enabled": float(bool(pose_preserving_angle_repair)),
            "angle_candidate_graphs": 0.0,
            "angle_candidate_accepted_graphs": 0.0,
            "angle_candidate_rejected_clearance": 0.0,
            "angle_candidate_rejected_center_shift": 0.0,
            "angle_candidate_rejected_kabsch_rmsd": 0.0,
            "angle_candidate_rejected_bond_ratio": 0.0,
            "angle_candidate_mean_clearance_delta": 0.0,
            "angle_candidate_min_clearance_delta": 0.0,
            "angle_candidate_mean_center_shift": 0.0,
            "angle_candidate_mean_kabsch_rmsd": 0.0,
            "angle_candidate_mean_base_min_bond_ratio": 1.0,
            "angle_candidate_mean_candidate_min_bond_ratio": 1.0,
            "angle_candidate_corrected_angles": 0.0,
        }
        use_clearance_gate = (
            bool(protein_clearance_gate)
            and bool(angle_outlier_projection)
            and angle_window_active
            and protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
            and protein_atom_pos.numel() > 0
            and batch_index.numel() == pred_x0.size(0)
        )
        if not use_clearance_gate:
            repaired = _run_repair(use_angle_outlier=bool(angle_outlier_projection))
            summary = repaired.get("summary", {})
            if isinstance(summary, dict):
                repair_diag["angle_candidate_corrected_angles"] = float(
                    summary.get("angle_outlier_corrected_angles", 0.0)
                )
            return repaired["x"], repaired["h"], repaired["edge_type"], repair_diag

        base = _run_repair(use_angle_outlier=False)
        candidate = _run_repair(use_angle_outlier=True)
        base_x = base["x"]
        base_h = base["h"]
        base_e = base["edge_type"]
        cand_x = candidate["x"]
        cand_h = candidate["h"]
        cand_e = candidate["edge_type"]
        candidate_summary = candidate.get("summary", {})
        if isinstance(candidate_summary, dict):
            repair_diag["angle_candidate_corrected_angles"] = float(
                candidate_summary.get("angle_outlier_corrected_angles", 0.0)
            )

        sample_center = sample_center.to(device=pred_x0.device, dtype=pred_x0.dtype)
        batch_index = batch_index.to(device=pred_x0.device, dtype=torch.long)
        protein_atom_pos = protein_atom_pos.to(device=pred_x0.device, dtype=pred_x0.dtype)
        protein_atom_type = protein_atom_type.to(device=pred_x0.device, dtype=torch.long)
        protein_atom_batch = protein_atom_batch.to(device=pred_x0.device, dtype=torch.long)
        if bool(pose_preserving_angle_repair):
            aligned_x = cand_x.clone()
            for graph_idx in range(int(ptr.numel() - 1)):
                node_mask = batch_index == graph_idx
                if bool(node_mask.any()):
                    aligned_x[node_mask] = self._kabsch_align_to_reference(
                        candidate_x=cand_x[node_mask],
                        reference_x=base_x[node_mask],
                    )
            cand_x = aligned_x
        if int(protein_clearance_max_atoms) > 0:
            keep_masks = []
            radius = float(protein_clearance_radius)
            radius_sq = radius * radius
            for graph_idx in range(int(ptr.numel() - 1)):
                ligand_mask = batch_index == graph_idx
                protein_mask = protein_atom_batch == graph_idx
                if not bool(ligand_mask.any()) or not bool(protein_mask.any()):
                    keep_masks.append(protein_mask)
                    continue
                ligand_abs = base_x[ligand_mask] + sample_center[graph_idx]
                protein_pos_g = protein_atom_pos[protein_mask]
                dist_sq = torch.cdist(ligand_abs, protein_pos_g).amin(dim=0).pow(2)
                if radius > 0.0:
                    local = dist_sq <= radius_sq
                else:
                    local = torch.ones_like(dist_sq, dtype=torch.bool)
                if not bool(local.any()):
                    k = min(int(protein_clearance_max_atoms), int(dist_sq.numel()))
                    local_idx = torch.topk(-dist_sq, k=k).indices
                    local = torch.zeros_like(dist_sq, dtype=torch.bool)
                    local[local_idx] = True
                elif int(local.sum().item()) > int(protein_clearance_max_atoms):
                    local_dist = dist_sq.clone()
                    local_dist[~local] = torch.inf
                    local_idx = torch.topk(-local_dist, k=int(protein_clearance_max_atoms)).indices
                    trimmed = torch.zeros_like(local, dtype=torch.bool)
                    trimmed[local_idx] = True
                    local = trimmed
                full_local = torch.zeros_like(protein_mask, dtype=torch.bool)
                full_local[protein_mask.nonzero(as_tuple=False).flatten()[local]] = True
                keep_masks.append(full_local)
            if keep_masks:
                keep_protein = torch.stack(keep_masks, dim=0).any(dim=0)
                if bool(keep_protein.any()):
                    protein_atom_pos = protein_atom_pos[keep_protein]
                    protein_atom_type = protein_atom_type[keep_protein]
                    protein_atom_batch = protein_atom_batch[keep_protein]
        base_signed = protein_vdw_signed_distance(
            ligand_x_abs=base_x + sample_center[batch_index],
            ligand_atom_types=base_h,
            ligand_batch=batch_index,
            protein_atom_pos=protein_atom_pos,
            protein_atom_types=protein_atom_type,
            protein_atom_batch=protein_atom_batch,
            margin=float(protein_clearance_margin),
        )
        cand_signed = protein_vdw_signed_distance(
            ligand_x_abs=cand_x + sample_center[batch_index],
            ligand_atom_types=cand_h,
            ligand_batch=batch_index,
            protein_atom_pos=protein_atom_pos,
            protein_atom_types=protein_atom_type,
            protein_atom_batch=protein_atom_batch,
            margin=float(protein_clearance_margin),
        )
        num_graphs = int(ptr.numel() - 1)
        accept = torch.ones((num_graphs,), device=pred_x0.device, dtype=torch.bool)
        reject_clearance = torch.zeros_like(accept)
        reject_center = torch.zeros_like(accept)
        reject_rmsd = torch.zeros_like(accept)
        reject_bond = torch.zeros_like(accept)
        clearance_deltas: list[float] = []
        center_shifts: list[float] = []
        kabsch_rmsds: list[float] = []
        base_min_ratios: list[float] = []
        cand_min_ratios: list[float] = []
        for graph_idx in range(num_graphs):
            node_mask = batch_index == graph_idx
            if not bool(node_mask.any()):
                continue
            base_min = base_signed[node_mask].min()
            cand_min = cand_signed[node_mask].min()
            clearance_delta = cand_min - base_min
            clearance_deltas.append(float(clearance_delta.item()))
            clearance_ok = cand_min + float(protein_clearance_tolerance) >= base_min

            center_shift = torch.norm(
                cand_x[node_mask].mean(dim=0) - base_x[node_mask].mean(dim=0)
            )
            center_shifts.append(float(center_shift.item()))
            center_ok = center_shift <= float(pose_max_center_shift)

            diff = cand_x[node_mask] - base_x[node_mask]
            kabsch_rmsd = torch.sqrt(diff.pow(2).sum(dim=-1).mean().clamp_min(0.0))
            kabsch_rmsds.append(float(kabsch_rmsd.item()))
            rmsd_ok = kabsch_rmsd <= float(pose_max_kabsch_rmsd)

            edge_mask = None
            if edge_index_complete.numel():
                edge_mask = (batch_index[edge_index_complete[0]] == graph_idx) & (base_e > 0)
            if edge_mask is not None and bool(edge_mask.any()):
                base_rel = bond_relative_lengths(
                    x=base_x,
                    atom_types=base_h,
                    edge_index=edge_index_complete[:, edge_mask],
                    edge_type=base_e[edge_mask],
                )
                cand_rel = bond_relative_lengths(
                    x=cand_x,
                    atom_types=cand_h,
                    edge_index=edge_index_complete[:, edge_mask],
                    edge_type=base_e[edge_mask],
                )
                base_min_ratio = base_rel.min()
                cand_min_ratio = cand_rel.min()
            else:
                base_min_ratio = pred_x0.new_tensor(1.0)
                cand_min_ratio = pred_x0.new_tensor(1.0)
            base_min_ratios.append(float(base_min_ratio.item()))
            cand_min_ratios.append(float(cand_min_ratio.item()))
            bond_ok = cand_min_ratio + float(pose_bond_ratio_tolerance) >= base_min_ratio

            clearance_ok_bool = bool(clearance_ok.item())
            center_ok_bool = bool(center_ok.item())
            rmsd_ok_bool = bool(rmsd_ok.item())
            bond_ok_bool = bool(bond_ok.item())
            reject_clearance[graph_idx] = not clearance_ok_bool
            reject_center[graph_idx] = not center_ok_bool
            reject_rmsd[graph_idx] = not rmsd_ok_bool
            reject_bond[graph_idx] = not bond_ok_bool
            accept[graph_idx] = clearance_ok_bool and center_ok_bool and rmsd_ok_bool and bond_ok_bool

        repair_diag["angle_gate_enabled"] = 1.0
        repair_diag["angle_candidate_graphs"] = float(num_graphs)
        repair_diag["angle_candidate_accepted_graphs"] = float(accept.sum().item())
        repair_diag["angle_candidate_rejected_clearance"] = float(reject_clearance.sum().item())
        repair_diag["angle_candidate_rejected_center_shift"] = float(reject_center.sum().item())
        repair_diag["angle_candidate_rejected_kabsch_rmsd"] = float(reject_rmsd.sum().item())
        repair_diag["angle_candidate_rejected_bond_ratio"] = float(reject_bond.sum().item())
        if clearance_deltas:
            repair_diag["angle_candidate_mean_clearance_delta"] = float(sum(clearance_deltas) / len(clearance_deltas))
            repair_diag["angle_candidate_min_clearance_delta"] = float(min(clearance_deltas))
            repair_diag["angle_candidate_mean_center_shift"] = float(sum(center_shifts) / len(center_shifts))
            repair_diag["angle_candidate_mean_kabsch_rmsd"] = float(sum(kabsch_rmsds) / len(kabsch_rmsds))
            repair_diag["angle_candidate_mean_base_min_bond_ratio"] = float(sum(base_min_ratios) / len(base_min_ratios))
            repair_diag["angle_candidate_mean_candidate_min_bond_ratio"] = float(sum(cand_min_ratios) / len(cand_min_ratios))

        node_accept = accept[batch_index]
        out_x = torch.where(node_accept.unsqueeze(-1), cand_x, base_x)
        out_h = cand_h.clone()
        out_h[~node_accept] = base_h[~node_accept]
        out_e = cand_e.clone()
        if edge_index_complete.numel():
            edge_accept = accept[batch_index[edge_index_complete[0]]]
            out_e[~edge_accept] = base_e[~edge_accept]
        return out_x, out_h, out_e, repair_diag

    def _accept_post_repair_atom_clash_candidate(
        self,
        *,
        base_x: torch.Tensor,
        candidate_x: torch.Tensor,
        clean_h: torch.Tensor,
        clean_e: torch.Tensor,
        edge_index_complete: torch.Tensor,
        ptr: torch.Tensor,
        batch_index: torch.Tensor,
        sample_center: torch.Tensor,
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        atom_clash_margin: float,
        protein_tolerance: float,
        bond_ratio_tolerance: float,
        max_bond_ratio_tolerance: float,
        nonbonded_clash_tolerance: float,
        max_center_shift: float,
        max_kabsch_rmsd: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        num_graphs = int(ptr.numel() - 1)
        diag: dict[str, float] = {
            "post_atom_gate_enabled": 1.0,
            "post_atom_candidate_graphs": float(num_graphs),
            "post_atom_candidate_accepted_graphs": 0.0,
            "post_atom_candidate_rejected_protein": 0.0,
            "post_atom_candidate_rejected_center_shift": 0.0,
            "post_atom_candidate_rejected_kabsch_rmsd": 0.0,
            "post_atom_candidate_rejected_min_bond_ratio": 0.0,
            "post_atom_candidate_rejected_max_bond_ratio": 0.0,
            "post_atom_candidate_rejected_nonbonded_clash": 0.0,
            "post_atom_candidate_mean_protein_delta": 0.0,
            "post_atom_candidate_min_protein_delta": 0.0,
            "post_atom_candidate_mean_center_shift": 0.0,
            "post_atom_candidate_mean_kabsch_rmsd": 0.0,
            "post_atom_candidate_mean_base_min_bond_ratio": 1.0,
            "post_atom_candidate_mean_candidate_min_bond_ratio": 1.0,
            "post_atom_candidate_mean_base_max_bond_ratio": 1.0,
            "post_atom_candidate_mean_candidate_max_bond_ratio": 1.0,
            "post_atom_candidate_mean_base_nonbonded_clash": 0.0,
            "post_atom_candidate_mean_candidate_nonbonded_clash": 0.0,
        }
        if num_graphs <= 0 or base_x.numel() == 0:
            return base_x, diag

        batch_index = batch_index.to(device=base_x.device, dtype=torch.long)
        sample_center = sample_center.to(device=base_x.device, dtype=base_x.dtype)
        clean_h = clean_h.to(device=base_x.device, dtype=torch.long)
        clean_e = clean_e.to(device=base_x.device, dtype=torch.long)

        has_protein = (
            protein_atom_pos is not None
            and protein_atom_type is not None
            and protein_atom_batch is not None
            and protein_atom_pos.numel() > 0
        )
        if has_protein:
            protein_atom_pos = protein_atom_pos.to(device=base_x.device, dtype=base_x.dtype)
            protein_atom_type = protein_atom_type.to(device=base_x.device, dtype=torch.long)
            protein_atom_batch = protein_atom_batch.to(device=base_x.device, dtype=torch.long)
            base_signed = protein_vdw_signed_distance(
                ligand_x_abs=base_x + sample_center[batch_index],
                ligand_atom_types=clean_h,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_types=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                margin=float(atom_clash_margin),
            )
            candidate_signed = protein_vdw_signed_distance(
                ligand_x_abs=candidate_x + sample_center[batch_index],
                ligand_atom_types=clean_h,
                ligand_batch=batch_index,
                protein_atom_pos=protein_atom_pos,
                protein_atom_types=protein_atom_type,
                protein_atom_batch=protein_atom_batch,
                margin=float(atom_clash_margin),
            )
        else:
            base_signed = base_x.new_zeros((int(base_x.size(0)),))
            candidate_signed = base_x.new_zeros((int(base_x.size(0)),))

        accept = torch.ones((num_graphs,), device=base_x.device, dtype=torch.bool)
        reject_protein = torch.zeros_like(accept)
        reject_center = torch.zeros_like(accept)
        reject_rmsd = torch.zeros_like(accept)
        reject_min_bond = torch.zeros_like(accept)
        reject_max_bond = torch.zeros_like(accept)
        reject_nonbond = torch.zeros_like(accept)

        protein_deltas: list[float] = []
        center_shifts: list[float] = []
        kabsch_rmsds: list[float] = []
        base_min_ratios: list[float] = []
        cand_min_ratios: list[float] = []
        base_max_ratios: list[float] = []
        cand_max_ratios: list[float] = []
        base_nonbond_losses: list[float] = []
        cand_nonbond_losses: list[float] = []

        for graph_idx in range(num_graphs):
            node_mask = batch_index == graph_idx
            if not bool(node_mask.any()):
                continue

            base_min_protein = base_signed[node_mask].min()
            candidate_min_protein = candidate_signed[node_mask].min()
            protein_delta = candidate_min_protein - base_min_protein
            protein_deltas.append(float(protein_delta.item()))
            protein_ok = candidate_min_protein + float(protein_tolerance) >= base_min_protein

            base_graph_x = base_x[node_mask]
            candidate_graph_x = candidate_x[node_mask]
            center_shift = torch.norm(candidate_graph_x.mean(dim=0) - base_graph_x.mean(dim=0))
            center_shifts.append(float(center_shift.item()))
            center_ok = center_shift <= float(max_center_shift)

            aligned_candidate_x = self._kabsch_align_to_reference(
                candidate_x=candidate_graph_x,
                reference_x=base_graph_x,
            )
            kabsch_rmsd = torch.sqrt(
                (aligned_candidate_x - base_graph_x).pow(2).sum(dim=-1).mean().clamp_min(0.0)
            )
            kabsch_rmsds.append(float(kabsch_rmsd.item()))
            rmsd_ok = kabsch_rmsd <= float(max_kabsch_rmsd)

            edge_mask = None
            if edge_index_complete.numel():
                edge_mask = batch_index[edge_index_complete[0]] == graph_idx
            if edge_mask is not None and bool(edge_mask.any()):
                graph_edge_index = edge_index_complete[:, edge_mask]
                graph_edge_type = clean_e[edge_mask]
                bonded_mask = graph_edge_type > 0
                if bool(bonded_mask.any()):
                    base_rel = bond_relative_lengths(
                        x=base_x,
                        atom_types=clean_h,
                        edge_index=graph_edge_index[:, bonded_mask],
                        edge_type=graph_edge_type[bonded_mask],
                    )
                    candidate_rel = bond_relative_lengths(
                        x=candidate_x,
                        atom_types=clean_h,
                        edge_index=graph_edge_index[:, bonded_mask],
                        edge_type=graph_edge_type[bonded_mask],
                    )
                    base_min_ratio = base_rel.min()
                    candidate_min_ratio = candidate_rel.min()
                    base_max_ratio = base_rel.max()
                    candidate_max_ratio = candidate_rel.max()
                else:
                    base_min_ratio = base_x.new_tensor(1.0)
                    candidate_min_ratio = base_x.new_tensor(1.0)
                    base_max_ratio = base_x.new_tensor(1.0)
                    candidate_max_ratio = base_x.new_tensor(1.0)
                nonbond_mask = graph_edge_type <= 0
                if bool(nonbond_mask.any()):
                    base_nonbond_loss = min_distance_window_loss(
                        x=base_x,
                        atom_types=clean_h,
                        edge_index=graph_edge_index[:, nonbond_mask],
                        edge_type=graph_edge_type[nonbond_mask],
                        min_scale=float(self.min_distance_scale),
                    )
                    candidate_nonbond_loss = min_distance_window_loss(
                        x=candidate_x,
                        atom_types=clean_h,
                        edge_index=graph_edge_index[:, nonbond_mask],
                        edge_type=graph_edge_type[nonbond_mask],
                        min_scale=float(self.min_distance_scale),
                    )
                else:
                    base_nonbond_loss = base_x.new_zeros(())
                    candidate_nonbond_loss = base_x.new_zeros(())
            else:
                base_min_ratio = base_x.new_tensor(1.0)
                candidate_min_ratio = base_x.new_tensor(1.0)
                base_max_ratio = base_x.new_tensor(1.0)
                candidate_max_ratio = base_x.new_tensor(1.0)
                base_nonbond_loss = base_x.new_zeros(())
                candidate_nonbond_loss = base_x.new_zeros(())

            base_min_ratios.append(float(base_min_ratio.item()))
            cand_min_ratios.append(float(candidate_min_ratio.item()))
            base_max_ratios.append(float(base_max_ratio.item()))
            cand_max_ratios.append(float(candidate_max_ratio.item()))
            base_nonbond_losses.append(float(base_nonbond_loss.item()))
            cand_nonbond_losses.append(float(candidate_nonbond_loss.item()))

            min_bond_ok = candidate_min_ratio + float(bond_ratio_tolerance) >= base_min_ratio
            max_bond_ok = candidate_max_ratio <= base_max_ratio + float(max_bond_ratio_tolerance)
            nonbond_ok = candidate_nonbond_loss <= base_nonbond_loss + float(nonbonded_clash_tolerance)

            reject_protein[graph_idx] = not bool(protein_ok.item())
            reject_center[graph_idx] = not bool(center_ok.item())
            reject_rmsd[graph_idx] = not bool(rmsd_ok.item())
            reject_min_bond[graph_idx] = not bool(min_bond_ok.item())
            reject_max_bond[graph_idx] = not bool(max_bond_ok.item())
            reject_nonbond[graph_idx] = not bool(nonbond_ok.item())
            accept[graph_idx] = (
                bool(protein_ok.item())
                and bool(center_ok.item())
                and bool(rmsd_ok.item())
                and bool(min_bond_ok.item())
                and bool(max_bond_ok.item())
                and bool(nonbond_ok.item())
            )

        diag["post_atom_candidate_accepted_graphs"] = float(accept.sum().item())
        diag["post_atom_candidate_rejected_protein"] = float(reject_protein.sum().item())
        diag["post_atom_candidate_rejected_center_shift"] = float(reject_center.sum().item())
        diag["post_atom_candidate_rejected_kabsch_rmsd"] = float(reject_rmsd.sum().item())
        diag["post_atom_candidate_rejected_min_bond_ratio"] = float(reject_min_bond.sum().item())
        diag["post_atom_candidate_rejected_max_bond_ratio"] = float(reject_max_bond.sum().item())
        diag["post_atom_candidate_rejected_nonbonded_clash"] = float(reject_nonbond.sum().item())
        if protein_deltas:
            diag["post_atom_candidate_mean_protein_delta"] = float(sum(protein_deltas) / len(protein_deltas))
            diag["post_atom_candidate_min_protein_delta"] = float(min(protein_deltas))
            diag["post_atom_candidate_mean_center_shift"] = float(sum(center_shifts) / len(center_shifts))
            diag["post_atom_candidate_mean_kabsch_rmsd"] = float(sum(kabsch_rmsds) / len(kabsch_rmsds))
            diag["post_atom_candidate_mean_base_min_bond_ratio"] = float(sum(base_min_ratios) / len(base_min_ratios))
            diag["post_atom_candidate_mean_candidate_min_bond_ratio"] = float(sum(cand_min_ratios) / len(cand_min_ratios))
            diag["post_atom_candidate_mean_base_max_bond_ratio"] = float(sum(base_max_ratios) / len(base_max_ratios))
            diag["post_atom_candidate_mean_candidate_max_bond_ratio"] = float(sum(cand_max_ratios) / len(cand_max_ratios))
            diag["post_atom_candidate_mean_base_nonbonded_clash"] = float(sum(base_nonbond_losses) / len(base_nonbond_losses))
            diag["post_atom_candidate_mean_candidate_nonbonded_clash"] = float(sum(cand_nonbond_losses) / len(cand_nonbond_losses))

        accepted_x = torch.where(accept[batch_index].unsqueeze(-1), candidate_x, base_x)
        return accepted_x, diag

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
        if self.enable_decoupled_pos_diffusion:
            x_next = self._sample_decoupled_from_clean(
                clean_x=clean_x,
                t=next_t,
                batch=batch,
            )
        else:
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

    def _apply_clash_biased_coordinate_noising(
        self,
        *,
        xt: torch.Tensor,
        x0: torch.Tensor,
        density_center: torch.Tensor,
        batch_index: torch.Tensor,
        ptr: torch.Tensor,
        t: torch.Tensor,
        ligand_atom_types: torch.Tensor,
        adj: list[torch.Tensor],
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        prob: float,
        min_t: int,
        max_t: int,
        atom_fraction: float,
        neighbor_hops: int,
        push_distance: float,
        jitter_sigma: float,
        margin: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            float(prob) <= 0.0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
        ):
            zero = xt.new_zeros(())
            return xt, zero, zero

        out = xt.clone()
        radii = VDW_RADII.to(device=xt.device, dtype=xt.dtype)
        protein_pos = protein_atom_pos.to(device=xt.device, dtype=xt.dtype)
        protein_type = protein_atom_type.to(device=xt.device, dtype=torch.long).clamp(0, radii.numel() - 1)
        protein_batch = protein_atom_batch.to(device=xt.device, dtype=torch.long)
        ligand_types = ligand_atom_types.to(device=xt.device, dtype=torch.long).clamp(0, radii.numel() - 1)

        active_graphs = 0
        active_atoms = 0
        num_graphs = int(t.numel())
        min_t_i = int(min_t)
        max_t_i = int(max_t)
        if max_t_i < min_t_i:
            max_t_i = min_t_i

        for graph_idx in range(num_graphs):
            tg = int(t[graph_idx].item())
            if tg < min_t_i or tg > max_t_i:
                continue
            if float(torch.rand((), device=xt.device).item()) > float(prob):
                continue

            start = int(ptr[graph_idx].item())
            end = int(ptr[graph_idx + 1].item())
            n = end - start
            if n <= 0:
                continue
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if prot_idx.numel() == 0:
                continue

            node_idx = torch.arange(start, end, device=xt.device, dtype=torch.long)
            lig_abs = x0[node_idx] + density_center[graph_idx].view(1, 3)
            prot = protein_pos[prot_idx]
            prot_t = protein_type[prot_idx]
            dist = torch.cdist(lig_abs, prot).clamp_min(1e-6)
            allowed = radii[ligand_types[node_idx]].view(-1, 1) + radii[prot_t].view(1, -1) - float(margin)
            sdf_matrix = dist - allowed
            nearest_col = sdf_matrix.argmin(dim=1)
            signed = sdf_matrix.gather(1, nearest_col.view(-1, 1)).squeeze(1)

            k = max(1, min(n, int(float(atom_fraction) * float(n) + 0.999)))
            active_local = torch.topk(-signed, k=k, dim=0).indices
            local_mask = torch.zeros((n,), device=xt.device, dtype=torch.bool)
            local_mask[active_local] = True

            if int(neighbor_hops) > 0 and graph_idx < len(adj):
                adj_g = adj[graph_idx].to(device=xt.device)
                if adj_g.numel() and adj_g.dim() == 2:
                    adj_g = adj_g[:n, :n]
                    bonded = adj_g > 0
                    for _ in range(int(neighbor_hops)):
                        if not bool(local_mask.any()):
                            break
                        local_mask = local_mask | bonded[local_mask].any(dim=0) | bonded[:, local_mask].any(dim=1)

            local_idx = local_mask.nonzero(as_tuple=False).view(-1)
            if local_idx.numel() == 0:
                continue

            nearest_prot = prot[nearest_col[local_idx]]
            direction = nearest_prot - lig_abs[local_idx]
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = float(push_distance) * (0.5 + torch.rand((local_idx.numel(), 1), device=xt.device, dtype=xt.dtype))
            step = direction * scale
            if float(jitter_sigma) > 0.0:
                step = step + float(jitter_sigma) * torch.randn_like(step)

            out[node_idx[local_idx]] = out[node_idx[local_idx]] + step
            active_graphs += 1
            active_atoms += int(local_idx.numel())

        return (
            out,
            xt.new_tensor(float(active_graphs) / max(float(num_graphs), 1.0)),
            xt.new_tensor(float(active_atoms) / max(float(xt.size(0)), 1.0)),
        )

    def _apply_renoise_recovery_coordinate_noising(
        self,
        *,
        xt: torch.Tensor,
        x0: torch.Tensor,
        density_center: torch.Tensor,
        batch_index: torch.Tensor,
        ptr: torch.Tensor,
        t: torch.Tensor,
        ligand_atom_types: torch.Tensor,
        adj: list[torch.Tensor],
        protein_atom_pos: torch.Tensor | None,
        protein_atom_type: torch.Tensor | None,
        protein_atom_batch: torch.Tensor | None,
        prob: float,
        min_t: int,
        max_t: int,
        whole_pose_prob: float,
        atom_fraction: float,
        neighbor_hops: int,
        inward_distance: float,
        local_push_distance: float,
        jitter_sigma: float,
        margin: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            float(prob) <= 0.0
            or protein_atom_pos is None
            or protein_atom_type is None
            or protein_atom_batch is None
            or protein_atom_pos.numel() == 0
        ):
            zero = xt.new_zeros(())
            return xt, zero, zero

        out = xt.clone()
        radii = VDW_RADII.to(device=xt.device, dtype=xt.dtype)
        protein_pos = protein_atom_pos.to(device=xt.device, dtype=xt.dtype)
        protein_type = protein_atom_type.to(device=xt.device, dtype=torch.long).clamp(0, radii.numel() - 1)
        protein_batch = protein_atom_batch.to(device=xt.device, dtype=torch.long)
        ligand_types = ligand_atom_types.to(device=xt.device, dtype=torch.long).clamp(0, radii.numel() - 1)

        active_graphs = 0
        active_atoms = 0
        num_graphs = int(t.numel())
        min_t_i = int(min_t)
        max_t_i = int(max_t)
        if max_t_i < min_t_i:
            max_t_i = min_t_i

        for graph_idx in range(num_graphs):
            tg = int(t[graph_idx].item())
            if tg < min_t_i or tg > max_t_i:
                continue
            if float(torch.rand((), device=xt.device).item()) > float(prob):
                continue

            start = int(ptr[graph_idx].item())
            end = int(ptr[graph_idx + 1].item())
            n = end - start
            if n <= 0:
                continue
            prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if prot_idx.numel() == 0:
                continue

            node_idx = torch.arange(start, end, device=xt.device, dtype=torch.long)
            lig_abs = x0[node_idx] + density_center[graph_idx].view(1, 3)
            prot = protein_pos[prot_idx]
            prot_t = protein_type[prot_idx]
            dist = torch.cdist(lig_abs, prot).clamp_min(1e-6)
            allowed = radii[ligand_types[node_idx]].view(-1, 1) + radii[prot_t].view(1, -1) - float(margin)
            sdf_matrix = dist - allowed
            nearest_col = sdf_matrix.argmin(dim=1)
            signed = sdf_matrix.gather(1, nearest_col.view(-1, 1)).squeeze(1)

            ligand_center_abs = lig_abs.mean(dim=0, keepdim=True)
            protein_center_abs = prot.mean(dim=0, keepdim=True)
            whole_direction = protein_center_abs - ligand_center_abs
            whole_direction = whole_direction / whole_direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            if float(torch.rand((), device=xt.device).item()) < float(whole_pose_prob):
                scale = float(inward_distance) * (0.5 + torch.rand((), device=xt.device, dtype=xt.dtype))
                step = whole_direction * scale
                if float(jitter_sigma) > 0.0:
                    step = step + float(jitter_sigma) * torch.randn((1, 3), device=xt.device, dtype=xt.dtype)
                out[node_idx] = out[node_idx] + step
                active_graphs += 1
                active_atoms += int(n)
                continue

            k = max(1, min(n, int(float(atom_fraction) * float(n) + 0.999)))
            active_local = torch.topk(-signed, k=k, dim=0).indices
            local_mask = torch.zeros((n,), device=xt.device, dtype=torch.bool)
            local_mask[active_local] = True

            if int(neighbor_hops) > 0 and graph_idx < len(adj):
                adj_g = adj[graph_idx].to(device=xt.device)
                if adj_g.numel() and adj_g.dim() == 2:
                    adj_g = adj_g[:n, :n]
                    bonded = adj_g > 0
                    for _ in range(int(neighbor_hops)):
                        if not bool(local_mask.any()):
                            break
                        local_mask = local_mask | bonded[local_mask].any(dim=0) | bonded[:, local_mask].any(dim=1)

            local_idx = local_mask.nonzero(as_tuple=False).view(-1)
            if local_idx.numel() == 0:
                continue

            nearest_prot = prot[nearest_col[local_idx]]
            direction = nearest_prot - lig_abs[local_idx]
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = float(local_push_distance) * (0.5 + torch.rand((local_idx.numel(), 1), device=xt.device, dtype=xt.dtype))
            step = direction * scale
            if float(jitter_sigma) > 0.0:
                step = step + float(jitter_sigma) * torch.randn_like(step)

            out[node_idx[local_idx]] = out[node_idx[local_idx]] + step
            active_graphs += 1
            active_atoms += int(local_idx.numel())

        return (
            out,
            xt.new_tensor(float(active_graphs) / max(float(num_graphs), 1.0)),
            xt.new_tensor(float(active_atoms) / max(float(xt.size(0)), 1.0)),
        )

    def forward_train_step(
        self,
        *,
        batch,
        w_pos: float,
        w_node: float,
        w_edge: float,
        ligand_ed_attenuation: str = "none",
        w_edge_dist: float = 0.0,
        edge_dist_backprop_to_coords: bool = False,
        w_min_dist: float = 0.0,
        w_valence: float = 0.0,
        w_bond_budget: float = 0.0,
        w_global_graph_distribution: float = 0.0,
        global_graph_hetero_weight: float = 1.0,
        global_graph_aromatic_bond_weight: float = 2.0,
        global_graph_single_bond_weight: float = 1.0,
        global_graph_ring_excess_weight: float = 0.5,
        global_graph_hetero_target: float = 0.30,
        global_graph_aromatic_bond_target: float = 0.40,
        global_graph_single_bond_target: float = 0.52,
        global_graph_ring_excess_min: float = 0.04,
        global_graph_ring_excess_max: float = 0.22,
        w_bond_length_geometry: float = 0.0,
        bond_length_geometry_rel_tol: float = 0.12,
        bond_length_geometry_abs_tol: float = 0.08,
        bond_length_geometry_min_prob: float = 0.0,
        bond_length_geometry_use_true_bonds: bool = True,
        bond_length_geometry_short_weight: float = 2.0,
        bond_length_geometry_long_weight: float = 1.0,
        bond_geometry_t_gate_start_t: int = 700,
        bond_geometry_t_gate_full_t: int = 250,
        bond_geometry_t_gate_min_weight: float = 0.20,
        w_local_pair_geometry: float = 0.0,
        local_pair_geometry_hops: int = 2,
        local_pair_geometry_rel_tol: float = 0.08,
        local_pair_geometry_abs_tol: float = 0.05,
        local_pair_geometry_max_pairs_per_graph: int = 512,
        local_pair_geometry_t_gate_start_t: int = 700,
        local_pair_geometry_t_gate_full_t: int = 150,
        local_pair_geometry_t_gate_min_weight: float = 0.20,
        w_single_like_double: float = 0.0,
        single_like_double_margin: float = 0.04,
        single_like_double_temperature: float = 0.03,
        single_like_double_include_cn: bool = True,
        single_like_double_backprop_to_coords: bool = False,
        single_like_double_t_gate_start_t: int = 300,
        single_like_double_t_gate_full_t: int = 0,
        single_like_double_t_gate_min_weight: float = 0.0,
        w_generated_true_bond_ce: float = 0.0,
        w_boundary_true_bond_ce: float = 0.0,
        w_generated_degree_recall: float = 0.0,
        w_true_positive_bond_ce: float = 0.0,
        true_positive_bond_ce_alpha: list[float] | None = None,
        true_positive_bond_ce_t_gate_start_t: int = 300,
        true_positive_bond_ce_t_gate_full_t: int = 0,
        true_positive_bond_ce_t_gate_min_weight: float = 0.0,
        w_true_hetero_node_ce: float = 0.0,
        true_hetero_node_ce_alpha: list[float] | None = None,
        true_hetero_node_ce_t_gate_start_t: int = 300,
        true_hetero_node_ce_t_gate_full_t: int = 0,
        true_hetero_node_ce_t_gate_min_weight: float = 0.0,
        w_aromatic_vs_single_margin: float = 0.0,
        aromatic_vs_single_margin: float = 1.0,
        aromatic_margin_t_gate_start_t: int = 320,
        aromatic_margin_t_gate_full_t: int = 0,
        aromatic_margin_t_gate_min_weight: float = 0.0,
        w_hetero_vs_carbon_margin: float = 0.0,
        hetero_vs_carbon_margin: float = 1.0,
        hetero_margin_t_gate_start_t: int = 320,
        hetero_margin_t_gate_full_t: int = 0,
        hetero_margin_t_gate_min_weight: float = 0.0,
        w_aromatic_positive_bce: float = 0.0,
        aromatic_positive_bce_pos_weight: float = 8.0,
        aromatic_positive_bce_t_gate_start_t: int = 360,
        aromatic_positive_bce_t_gate_full_t: int = 0,
        aromatic_positive_bce_t_gate_min_weight: float = 0.0,
        w_aromatic_full_graph_bce: float = 0.0,
        aromatic_full_graph_bce_pos_weight: float = 6.0,
        aromatic_full_graph_bce_neg_pos_ratio: float = 16.0,
        aromatic_full_graph_bce_negative_min_prob: float = 0.01,
        aromatic_full_graph_bce_negative_mask_mode: str = "outside_aromatic_atom_pair",
        aromatic_full_graph_bce_t_gate_start_t: int = 360,
        aromatic_full_graph_bce_t_gate_full_t: int = 0,
        aromatic_full_graph_bce_t_gate_min_weight: float = 0.0,
        w_true_degree_recall: float = 0.0,
        true_degree_recall_t_gate_start_t: int = 300,
        true_degree_recall_t_gate_full_t: int = 0,
        true_degree_recall_t_gate_min_weight: float = 0.0,
        w_fragment_scaffold_node_ce: float = 0.0,
        w_fragment_scaffold_bond_ce: float = 0.0,
        w_fragment_aromatic_bond_ce: float = 0.0,
        fragment_aromatic_bond_mask_mode: str = "label4",
        fragment_aux_t_gate_start_t: int = 260,
        fragment_aux_t_gate_full_t: int = 0,
        fragment_aux_t_gate_min_weight: float = 0.05,
        w_pred_cycle_aromaticity: float = 0.0,
        pred_cycle_aromaticity_target: float = 0.55,
        pred_cycle_aromaticity_min_bond_prob: float = 0.35,
        pred_cycle_aromaticity_min_cycle_size: int = 5,
        pred_cycle_aromaticity_max_cycle_size: int = 6,
        pred_cycle_aromaticity_max_path_len: int = 6,
        pred_cycle_aromaticity_t_gate_start_t: int = 300,
        pred_cycle_aromaticity_t_gate_full_t: int = 0,
        pred_cycle_aromaticity_t_gate_min_weight: float = 0.05,
        w_size: float = 0.0,
        w_size_oversize: float = 0.0,
        w_size_distance: float = 0.0,
        size_oversize_margin: float = 0.0,
        size_distance_power: float = 1.0,
        size_distance_over_weight: float = 1.0,
        size_distance_under_weight: float = 1.0,
        w_motif_prediction: float = 0.0,
        w_pocket_clash: float = 0.0,
        w_pocket_contact: float = 0.0,
        w_pocket_boundary: float = 0.0,
        w_atom_protein_clash: float = 0.0,
        w_tail_atom_protein_clash: float = 0.0,
        w_protein_vdw_sdf_clash: float = 0.0,
        pocket_clash_tolerance: float = 0.05,
        pocket_contact_target: float = 0.15,
        pocket_contact_top_fraction: float = 0.25,
        atom_protein_clash_margin: float = 0.25,
        protein_vdw_sdf_target_distance: float = 0.0,
        protein_vdw_sdf_power: float = 2.0,
        clash_biased_noising_prob: float = 0.0,
        clash_biased_noising_min_t: int = 50,
        clash_biased_noising_max_t: int = 450,
        clash_biased_noising_atom_fraction: float = 0.30,
        clash_biased_noising_neighbor_hops: int = 1,
        clash_biased_noising_push_distance: float = 0.65,
        clash_biased_noising_jitter_sigma: float = 0.05,
        clash_biased_noising_margin: float = 0.45,
        decoupled_pos_loss: bool = False,
        decoupled_pos_noising: bool = False,
        decoupled_center_noise_scale: float = 1.0,
        decoupled_structure_noise_scale: float = 1.0,
        center_shift_noising_prob: float = 0.0,
        center_shift_noising_sigma: float = 0.0,
        center_shift_noising_min_t: int = 0,
        center_shift_noising_max_t: int | None = None,
        rigid_pose_noising_prob: float = 0.0,
        rigid_pose_noising_translate_sigma: float = 0.0,
        rigid_pose_noising_rotate_deg: float = 0.0,
        rigid_pose_noising_min_t: int = 0,
        rigid_pose_noising_max_t: int | None = None,
        w_center_pos: float = 1.0,
        w_structure_pos: float = 1.0,
        renoise_recovery_prob: float = 0.0,
        renoise_recovery_min_t: int = 0,
        renoise_recovery_max_t: int = 180,
        renoise_recovery_whole_pose_prob: float = 0.35,
        renoise_recovery_atom_fraction: float = 0.25,
        renoise_recovery_neighbor_hops: int = 1,
        renoise_recovery_inward_distance: float = 0.35,
        renoise_recovery_local_push_distance: float = 0.45,
        renoise_recovery_jitter_sigma: float = 0.03,
        renoise_recovery_margin: float = 0.48,
        tail_clash_density_threshold: float = 0.25,
        tail_clash_density_gamma: float = 1.0,
        tail_clash_margin: float = 0.35,
        node_focal_alpha: list[float] | None = None,
        node_focal_gamma: float = 0.0,
        edge_focal_alpha: list[float] | None = None,
        edge_focal_gamma: float = 0.0,
        enable_protein_condition: bool = False,
        disc_time_weight_mode: str = "linear",
        disc_w_min: float = 0.2,
        disc_w_max: float = 1.0,
        timestep_sampling: str = "uniform",
        timestep_low_prob: float = 0.0,
        timestep_low_min_t: int = 0,
        timestep_low_max_t: int | None = None,
    ) -> dict[str, torch.Tensor]:
        device = batch.x.device
        num_graphs = int(batch.batch.max().item() + 1)
        cfg_drop = self.training and self.cfg_dropout_prob > 0.0 and random.random() < self.cfg_dropout_prob

        sampling_mode = str(timestep_sampling)
        if sampling_mode == "uniform":
            t = torch.randint(0, self.num_timesteps, (num_graphs,), device=device)
        elif sampling_mode == "low_noise":
            low_min = max(int(timestep_low_min_t), 0)
            low_max = self.num_timesteps - 1 if timestep_low_max_t is None else int(timestep_low_max_t)
            low_max = min(max(low_max, low_min), self.num_timesteps - 1)
            t = torch.randint(low_min, low_max + 1, (num_graphs,), device=device)
        elif sampling_mode == "mixed_low_noise":
            t_base = torch.randint(0, self.num_timesteps, (num_graphs,), device=device)
            low_min = max(int(timestep_low_min_t), 0)
            low_max = self.num_timesteps - 1 if timestep_low_max_t is None else int(timestep_low_max_t)
            low_max = min(max(low_max, low_min), self.num_timesteps - 1)
            t_low = torch.randint(low_min, low_max + 1, (num_graphs,), device=device)
            use_low = torch.rand((num_graphs,), device=device) < float(timestep_low_prob)
            t = torch.where(use_low, t_low, t_base)
        else:
            raise ValueError(
                f"Unknown timestep_sampling={sampling_mode!r}; "
                "expected uniform|low_noise|mixed_low_noise"
            )
        x0 = batch.x
        counts = (batch.ptr[1:] - batch.ptr[:-1]).to(device=device, dtype=torch.long)
        fixed_node_mask = getattr(batch, "ligand_fixed_mask", None)
        if fixed_node_mask is None:
            fixed_node_mask = torch.zeros((int(x0.size(0)),), device=device, dtype=torch.bool)
        else:
            fixed_node_mask = fixed_node_mask.to(device=device, dtype=torch.bool).view(-1)
            if fixed_node_mask.numel() != x0.size(0):
                raise ValueError(
                    "ligand_fixed_mask must have one entry per ligand atom, "
                    f"got {fixed_node_mask.numel()} for {x0.size(0)} atoms"
                )
        gen_node_mask = getattr(batch, "ligand_gen_mask", None)
        if gen_node_mask is None:
            gen_node_mask = torch.ones((int(x0.size(0)),), device=device, dtype=torch.bool)
        else:
            gen_node_mask = gen_node_mask.to(device=device, dtype=torch.bool).view(-1)
            if gen_node_mask.numel() != x0.size(0):
                raise ValueError(
                    "ligand_gen_mask must have one entry per ligand atom, "
                    f"got {gen_node_mask.numel()} for {x0.size(0)} atoms"
                )
            if not bool(gen_node_mask.any()):
                gen_node_mask = torch.ones_like(gen_node_mask)
                fixed_node_mask = torch.zeros_like(fixed_node_mask)
        has_masked_fixed_context = bool(fixed_node_mask.any())
        true_center = torch.zeros((num_graphs, 3), device=device, dtype=x0.dtype)
        true_center.index_add_(0, batch.batch, x0)
        denom = counts.to(device=device, dtype=x0.dtype).clamp_min(1).view(-1, 1)
        true_center = true_center / denom
        true_struct = x0 - true_center[batch.batch]
        if self.enable_decoupled_pos_diffusion:
            xt = self._sample_decoupled_from_clean(
                clean_x=x0,
                t=t,
                batch=batch.batch,
            )
        elif bool(decoupled_pos_noising):
            center_t = torch.arange(num_graphs, device=device, dtype=torch.long)
            center_noisy, _ = self.pos_diffuser.q_sample(true_center, t, center_t)
            struct_noisy, _ = self.pos_diffuser.q_sample(true_struct, t, batch.batch)
            center_delta = center_noisy - true_center
            struct_delta = struct_noisy - true_struct
            xt = (
                true_center[batch.batch]
                + true_struct
                + float(decoupled_center_noise_scale) * center_delta[batch.batch]
                + float(decoupled_structure_noise_scale) * struct_delta
            )
        else:
            xt, _ = self.pos_diffuser.q_sample(x0, t, batch.batch)
        center_shift_noising_graphs = torch.zeros((), device=device)
        if (
            self.training
            and not bool(decoupled_pos_noising)
            and float(center_shift_noising_prob) > 0.0
            and float(center_shift_noising_sigma) > 0.0
        ):
            shift_min_t = max(int(center_shift_noising_min_t), 0)
            shift_max_t = self.num_timesteps - 1 if center_shift_noising_max_t is None else int(center_shift_noising_max_t)
            shift_max_t = min(max(shift_max_t, shift_min_t), self.num_timesteps - 1)
            t_mask = (t >= shift_min_t) & (t <= shift_max_t)
            graph_mask = (torch.rand((num_graphs,), device=device) < float(center_shift_noising_prob)) & t_mask
            if bool(graph_mask.any()):
                shift = torch.randn((num_graphs, 3), device=device, dtype=xt.dtype) * float(center_shift_noising_sigma)
                xt = xt + shift[batch.batch] * graph_mask[batch.batch].to(dtype=xt.dtype).view(-1, 1)
                center_shift_noising_graphs = graph_mask.to(dtype=xt.dtype).sum()
        rigid_pose_noising_graphs = torch.zeros((), device=device)
        if (
            self.training
            and not bool(decoupled_pos_noising)
            and float(rigid_pose_noising_prob) > 0.0
            and (float(rigid_pose_noising_translate_sigma) > 0.0 or float(rigid_pose_noising_rotate_deg) > 0.0)
        ):
            rigid_min_t = max(int(rigid_pose_noising_min_t), 0)
            rigid_max_t = self.num_timesteps - 1 if rigid_pose_noising_max_t is None else int(rigid_pose_noising_max_t)
            rigid_max_t = min(max(rigid_max_t, rigid_min_t), self.num_timesteps - 1)
            t_mask = (t >= rigid_min_t) & (t <= rigid_max_t)
            graph_mask = (torch.rand((num_graphs,), device=device) < float(rigid_pose_noising_prob)) & t_mask
            if bool(graph_mask.any()):
                xt_center = torch.zeros((num_graphs, 3), device=device, dtype=xt.dtype)
                xt_center.index_add_(0, batch.batch, xt)
                xt_center = xt_center / denom.to(dtype=xt.dtype)
                centered_xt = xt - xt_center[batch.batch]

                angle_max = float(rigid_pose_noising_rotate_deg) * torch.pi / 180.0
                angle = (2.0 * torch.rand((num_graphs,), device=device, dtype=xt.dtype) - 1.0) * angle_max
                axis = torch.randn((num_graphs, 3), device=device, dtype=xt.dtype)
                axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                x_axis, y_axis, z_axis = axis.unbind(dim=-1)
                zero = torch.zeros_like(x_axis)
                k_mat = torch.stack(
                    [
                        zero,
                        -z_axis,
                        y_axis,
                        z_axis,
                        zero,
                        -x_axis,
                        -y_axis,
                        x_axis,
                        zero,
                    ],
                    dim=-1,
                ).view(num_graphs, 3, 3)
                eye = torch.eye(3, device=device, dtype=xt.dtype).expand(num_graphs, 3, 3)
                sin_a = torch.sin(angle).view(-1, 1, 1)
                cos_a = torch.cos(angle).view(-1, 1, 1)
                rot = eye + sin_a * k_mat + (1.0 - cos_a) * torch.bmm(k_mat, k_mat)
                rotated = torch.bmm(centered_xt.unsqueeze(1), rot[batch.batch].transpose(1, 2)).squeeze(1)
                translate = torch.randn((num_graphs, 3), device=device, dtype=xt.dtype) * float(rigid_pose_noising_translate_sigma)
                rigid_xt = xt_center[batch.batch] + rotated + translate[batch.batch]
                atom_mask = graph_mask[batch.batch].view(-1, 1)
                xt = torch.where(atom_mask, rigid_xt, xt)
                rigid_pose_noising_graphs = graph_mask.to(dtype=xt.dtype).sum()
        clash_noising_graphs = torch.zeros((), device=device)
        clash_noising_atoms = torch.zeros((), device=device)
        recovery_noising_graphs = torch.zeros((), device=device)
        recovery_noising_atoms = torch.zeros((), device=device)

        log_h0 = index_to_log_onehot(batch.h, self.node_dim)
        fixed_noise_prob = float(self.discrete_train_fixed_prob)
        if fixed_noise_prob <= 0.0:
            fixed_noise_graph_mask = torch.zeros((num_graphs,), device=device, dtype=torch.bool)
        elif fixed_noise_prob >= 1.0:
            fixed_noise_graph_mask = torch.ones((num_graphs,), device=device, dtype=torch.bool)
        else:
            fixed_noise_graph_mask = torch.rand((num_graphs,), device=device) < fixed_noise_prob
        vt_node = self._sample_mixed_training_categories(
            diffuser=self.node_diffuser,
            log_v0=log_h0,
            t=t,
            batch=batch.batch,
            fixed_graph_mask=fixed_noise_graph_mask,
        )

        bond_offsets = bond_offsets_from_counts(counts)
        edge_index_complete = complete_graph_undirected_from_ptr(batch.ptr.to(device))
        edge_batch = batch.batch[edge_index_complete[0]] if edge_index_complete.numel() else torch.zeros((0,), device=device, dtype=torch.long)
        if edge_index_complete.numel():
            edge_loss_mask = (
                gen_node_mask[edge_index_complete[0]]
                | gen_node_mask[edge_index_complete[1]]
            )
        else:
            edge_loss_mask = torch.zeros((0,), device=device, dtype=torch.bool)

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
        vt_edge = self._sample_mixed_training_categories(
            diffuser=self.edge_diffuser,
            log_v0=log_e0,
            t=t,
            batch=edge_batch,
            fixed_graph_mask=fixed_noise_graph_mask,
        )
        no_bond_edge_graph_mask = torch.zeros((num_graphs,), device=device, dtype=torch.bool)
        no_bond_edge_prob = float(self.discrete_train_no_bond_edge_prob)
        if self.training and no_bond_edge_prob > 0.0 and vt_edge.numel():
            edge_min_t = max(int(self.discrete_train_no_bond_edge_min_t), 0)
            edge_max_t = (
                self.num_timesteps - 1
                if self.discrete_train_no_bond_edge_max_t is None
                else int(self.discrete_train_no_bond_edge_max_t)
            )
            edge_max_t = min(max(edge_max_t, edge_min_t), self.num_timesteps - 1)
            time_mask = (t >= edge_min_t) & (t <= edge_max_t)
            if no_bond_edge_prob >= 1.0:
                no_bond_edge_graph_mask = time_mask
            else:
                no_bond_edge_graph_mask = (
                    torch.rand((num_graphs,), device=device) < no_bond_edge_prob
                ) & time_mask
            if bool(no_bond_edge_graph_mask.any()):
                vt_edge = torch.where(
                    no_bond_edge_graph_mask[edge_batch],
                    torch.zeros_like(vt_edge),
                    vt_edge,
                )
        if has_masked_fixed_context:
            vt_node = torch.where(fixed_node_mask, batch.h, vt_node)
            if vt_edge.numel():
                fixed_fixed_edge_mask = ~edge_loss_mask
                vt_edge = torch.where(fixed_fixed_edge_mask, bond_labels, vt_edge)

        ligand_condition_density = None
        attenuation_stats = None
        if ligand_ed_attenuation != "none":
            ligand_condition_density, attenuation_stats = attenuate_ligand_ed(
                batch, mode=ligand_ed_attenuation, grid_extent=self.grid_extent,
            )
        cond_volume, cond_graph, density_center = self._encode_condition(
            batch.cctbx if ligand_condition_density is None else ligand_condition_density,
            protein_cctbx=getattr(batch, "protein_cctbx", None),
            property_cond=getattr(batch, "property_cond", None),
            enable_protein_condition=bool(enable_protein_condition),
            cfg_drop=cfg_drop,
            ligand_reference_density=batch.cctbx if ligand_condition_density is not None else None,
        )
        motif_prediction_loss = torch.zeros((), device=device)
        motif_prediction_active = torch.zeros((), device=device)
        motif_cond_for_bias = None
        if (
            self.motif_topology_bias_use_gt_labels
            and hasattr(batch, "motif_labels")
            and not cfg_drop
        ):
            motif_cond_for_bias = batch.motif_labels.to(device=device, dtype=cond_graph.dtype)
            if motif_cond_for_bias.dim() == 1:
                motif_cond_for_bias = motif_cond_for_bias.view(1, -1)
            if motif_cond_for_bias.size(0) == 1 and cond_graph.size(0) > 1:
                motif_cond_for_bias = motif_cond_for_bias.repeat(cond_graph.size(0), 1)
            if motif_cond_for_bias.shape != (cond_graph.size(0), int(self.motif_dim)):
                raise ValueError(
                    "motif_labels must have shape "
                    f"({cond_graph.size(0)}, {int(self.motif_dim)}), got {tuple(motif_cond_for_bias.shape)}"
                )
        if (
            float(w_motif_prediction) > 0.0
            and self.enable_motif_prediction
            and self.motif_head is not None
            and hasattr(batch, "motif_labels")
            and not cfg_drop
        ):
            motif_labels = batch.motif_labels.to(device=device, dtype=cond_graph.dtype)
            if motif_labels.dim() == 1:
                motif_labels = motif_labels.view(1, -1)
            if motif_labels.size(0) == 1 and cond_graph.size(0) > 1:
                motif_labels = motif_labels.repeat(cond_graph.size(0), 1)
            if motif_labels.shape != (cond_graph.size(0), self.motif_dim):
                raise ValueError(
                    "motif_labels must have shape "
                    f"({cond_graph.size(0)}, {self.motif_dim}), got {tuple(motif_labels.shape)}"
                )
            motif_logits = self._motif_logits_from_condition(cond_graph)
            if motif_logits is not None:
                motif_prediction_loss = F.binary_cross_entropy_with_logits(motif_logits, motif_labels)
                motif_prediction_active = torch.ones((), device=device)
        protein_cond_volume = None
        protein_cond_graph = None
        if (
            (
                self.enable_pocket_control_branch
                or self.enable_pocket_rbf_control
                or self.enable_pocket_rbf_coord_control
                or self.enable_pocket_rbf_layerwise_coord_control
                or self.enable_rigid_pose_head
            )
            and bool(enable_protein_condition)
            and getattr(batch, "protein_cctbx", None) is not None
            and not cfg_drop
        ):
            protein_cond_volume, protein_cond_graph = self._protein_condition_features(
                protein_cctbx=batch.protein_cctbx,
            )
        if (
            self.training
            and bool(enable_protein_condition)
            and not cfg_drop
            and float(clash_biased_noising_prob) > 0.0
            and hasattr(batch, "protein_atom_pos")
            and hasattr(batch, "protein_atom_type")
            and hasattr(batch, "protein_atom_batch")
        ):
            clash_xt, clash_noising_graphs, clash_noising_atoms = self._apply_clash_biased_coordinate_noising(
                xt=xt,
                x0=x0,
                density_center=density_center,
                batch_index=batch.batch,
                ptr=batch.ptr.to(device),
                t=t,
                ligand_atom_types=batch.h,
                adj=batch.adj,
                protein_atom_pos=batch.protein_atom_pos,
                protein_atom_type=batch.protein_atom_type,
                protein_atom_batch=batch.protein_atom_batch,
                prob=float(clash_biased_noising_prob),
                min_t=int(clash_biased_noising_min_t),
                max_t=int(clash_biased_noising_max_t),
                atom_fraction=float(clash_biased_noising_atom_fraction),
                neighbor_hops=int(clash_biased_noising_neighbor_hops),
                push_distance=float(clash_biased_noising_push_distance),
                jitter_sigma=float(clash_biased_noising_jitter_sigma),
                margin=float(clash_biased_noising_margin),
            )
            xt = self._blend_decoupled_guidance(
                base_x=xt,
                guided_x=clash_xt,
                t=t,
                batch=batch.batch,
            )
        if (
            self.training
            and bool(enable_protein_condition)
            and not cfg_drop
            and float(renoise_recovery_prob) > 0.0
            and hasattr(batch, "protein_atom_pos")
            and hasattr(batch, "protein_atom_type")
            and hasattr(batch, "protein_atom_batch")
        ):
            recovery_xt, recovery_noising_graphs, recovery_noising_atoms = self._apply_renoise_recovery_coordinate_noising(
                xt=xt,
                x0=x0,
                density_center=density_center,
                batch_index=batch.batch,
                ptr=batch.ptr.to(device),
                t=t,
                ligand_atom_types=batch.h,
                adj=batch.adj,
                protein_atom_pos=batch.protein_atom_pos,
                protein_atom_type=batch.protein_atom_type,
                protein_atom_batch=batch.protein_atom_batch,
                prob=float(renoise_recovery_prob),
                min_t=int(renoise_recovery_min_t),
                max_t=int(renoise_recovery_max_t),
                whole_pose_prob=float(renoise_recovery_whole_pose_prob),
                atom_fraction=float(renoise_recovery_atom_fraction),
                neighbor_hops=int(renoise_recovery_neighbor_hops),
                inward_distance=float(renoise_recovery_inward_distance),
                local_push_distance=float(renoise_recovery_local_push_distance),
                jitter_sigma=float(renoise_recovery_jitter_sigma),
                margin=float(renoise_recovery_margin),
            )
            xt = self._blend_decoupled_guidance(
                base_x=xt,
                guided_x=recovery_xt,
                t=t,
                batch=batch.batch,
            )
        if has_masked_fixed_context:
            xt = torch.where(fixed_node_mask.view(-1, 1), x0, xt)
            vt_node = torch.where(fixed_node_mask, batch.h, vt_node)
            if vt_edge.numel():
                vt_edge = torch.where(~edge_loss_mask, bond_labels, vt_edge)

        self_condition_graph_mask = torch.zeros((num_graphs,), device=device, dtype=torch.bool)
        predict_vt_node = vt_node
        predict_vt_edge = vt_edge
        self_condition_prob = float(self.discrete_train_self_condition_prob)
        if self.training and self_condition_prob > 0.0:
            sc_min_t = max(int(self.discrete_train_self_condition_min_t), 0)
            sc_max_t = (
                self.num_timesteps - 1
                if self.discrete_train_self_condition_max_t is None
                else int(self.discrete_train_self_condition_max_t)
            )
            sc_max_t = min(max(sc_max_t, sc_min_t), self.num_timesteps - 1)
            sc_time_mask = (t >= sc_min_t) & (t <= sc_max_t)
            if self_condition_prob >= 1.0:
                self_condition_graph_mask = sc_time_mask
            else:
                self_condition_graph_mask = (
                    torch.rand((num_graphs,), device=device) < self_condition_prob
                ) & sc_time_mask
            if bool(self_condition_graph_mask.any()):
                with torch.no_grad():
                    _, sc_node_logits, sc_edge_logits = self._predict_clean_from_noisy_state(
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
                        protein_atom_pos=getattr(batch, "protein_atom_pos", None),
                        protein_atom_type=getattr(batch, "protein_atom_type", None),
                        protein_atom_batch=getattr(batch, "protein_atom_batch", None),
                        motif_cond=motif_cond_for_bias,
                    )
                if not bool(self.discrete_train_self_condition_edges_only):
                    decoded_node = sc_node_logits.argmax(dim=-1).to(dtype=vt_node.dtype)
                    predict_vt_node = torch.where(
                        self_condition_graph_mask[batch.batch],
                        decoded_node,
                        vt_node,
                    )
                if vt_edge.numel() and sc_edge_logits.numel():
                    decoded_edge = sc_edge_logits.argmax(dim=-1).to(dtype=vt_edge.dtype)
                    predict_vt_edge = torch.where(
                        self_condition_graph_mask[edge_batch],
                        decoded_edge,
                        vt_edge,
                    )
        pred_x0, node_logits, edge_logits = self._predict_clean_from_noisy_state(
            x_noisy=xt,
            vt_node=predict_vt_node,
            vt_edge=predict_vt_edge,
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
            protein_atom_pos=getattr(batch, "protein_atom_pos", None),
            protein_atom_type=getattr(batch, "protein_atom_type", None),
            protein_atom_batch=getattr(batch, "protein_atom_batch", None),
            motif_cond=motif_cond_for_bias,
        )

        center_pos_loss = torch.zeros((), device=device)
        structure_pos_loss = torch.zeros((), device=device)
        if has_masked_fixed_context:
            pos_raw = self.pos_diffuser.pos_loss(pred_x0, xt, x0, t, batch.batch)
            pos_loss = self._masked_mean(pos_raw, gen_node_mask)
            structure_pos_loss = pos_loss
        elif self.enable_decoupled_pos_diffusion or bool(decoupled_pos_loss):
            pred_center = torch.zeros((num_graphs, 3), device=device, dtype=pred_x0.dtype)
            pred_center.index_add_(0, batch.batch, pred_x0)
            pred_center = pred_center / denom.to(dtype=pred_x0.dtype)
            pred_struct = pred_x0 - pred_center[batch.batch]
            center_pos_loss = (pred_center - true_center).pow(2).sum(dim=-1).mean()
            structure_pos_loss = (pred_struct - true_struct).pow(2).sum(dim=-1).mean()
            pos_loss = float(w_center_pos) * center_pos_loss + float(w_structure_pos) * structure_pos_loss
        else:
            pos_loss = self.pos_diffuser.pos_loss(pred_x0, xt, x0, t, batch.batch).mean()
        tw_node = self._disc_time_weight(mode=disc_time_weight_mode, t=t, batch=batch.batch, w_min=disc_w_min, w_max=disc_w_max)
        node_loss = self.node_diffuser.disc_loss(
            pred_logits=node_logits,
            vt=vt_node,
            v0=batch.h,
            t=t,
            batch=batch.batch,
            time_weight=tw_node,
        )
        node_loss = self._apply_node_loss_weighting(
            node_raw=node_loss,
            node_logits=node_logits,
            node_labels=batch.h,
            device=device,
            node_focal_alpha=node_focal_alpha,
            node_focal_gamma=node_focal_gamma,
        )
        node_loss = self._masked_mean(node_loss, gen_node_mask)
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
        edge_loss = self._masked_mean(edge_loss, edge_loss_mask) if edge_logits.numel() else torch.zeros((), device=device)

        if has_masked_fixed_context and edge_logits.numel():
            reg_edge_mask = edge_loss_mask
            reg_edge_index = edge_index_complete[:, reg_edge_mask]
            reg_edge_logits = edge_logits[reg_edge_mask]
            reg_bond_labels = bond_labels[reg_edge_mask]
            reg_edge_batch = edge_batch[reg_edge_mask]
            reg_node_mask = gen_node_mask
        else:
            reg_edge_index = edge_index_complete
            reg_edge_logits = edge_logits
            reg_bond_labels = bond_labels
            reg_edge_batch = edge_batch
            reg_node_mask = None

        edge_dist_loss = torch.zeros((), device=device)
        if float(w_edge_dist) > 0.0 and reg_edge_logits.numel():
            edge_dist_loss = edge_distance_consistency_loss(
                x=pred_x0,
                atom_types=batch.h,
                edge_index=reg_edge_index,
                edge_logits=reg_edge_logits,
                backprop_to_coords=bool(edge_dist_backprop_to_coords),
            )

        min_dist_loss = torch.zeros((), device=device)
        if float(w_min_dist) > 0.0 and reg_edge_index.numel():
            min_dist_loss = min_distance_window_loss(
                x=pred_x0,
                atom_types=batch.h,
                edge_index=reg_edge_index,
                edge_type=reg_bond_labels,
                edge_batch=reg_edge_batch,
                graph_weights=None,
                min_scale=self.min_distance_scale,
            )

        valence_loss = torch.zeros((), device=device)
        if float(w_valence) > 0.0 and reg_edge_index.numel():
            valence_loss = expected_valence_penalty(
                edge_logits=reg_edge_logits,
                edge_index=reg_edge_index,
                atom_types=batch.h,
                node_batch=batch.batch,
                node_mask=reg_node_mask,
                graph_weights=None,
            )

        bond_budget_loss = torch.zeros((), device=device)
        if float(w_bond_budget) > 0.0 and reg_edge_index.numel() and reg_edge_batch.numel():
            bond_budget_loss = bond_budget_penalty(
                edge_logits=reg_edge_logits,
                bond_labels=reg_bond_labels,
                edge_batch=reg_edge_batch,
                graph_weights=None,
            )

        global_graph_losses = {
            "hetero": torch.zeros((), device=device),
            "aromatic_bond": torch.zeros((), device=device),
            "single_bond": torch.zeros((), device=device),
            "ring_excess": torch.zeros((), device=device),
        }
        global_graph_distribution = torch.zeros((), device=device)
        if float(w_global_graph_distribution) > 0.0:
            global_graph_losses = global_graph_distribution_losses(
                node_logits=node_logits,
                edge_logits=reg_edge_logits,
                edge_index=reg_edge_index,
                node_batch=batch.batch,
                edge_batch=reg_edge_batch,
                node_mask=reg_node_mask,
                hetero_target=float(global_graph_hetero_target),
                aromatic_bond_target=float(global_graph_aromatic_bond_target),
                single_bond_target=float(global_graph_single_bond_target),
                ring_excess_min=float(global_graph_ring_excess_min),
                ring_excess_max=float(global_graph_ring_excess_max),
            )
            global_graph_distribution = (
                float(global_graph_hetero_weight) * global_graph_losses["hetero"]
                + float(global_graph_aromatic_bond_weight) * global_graph_losses["aromatic_bond"]
                + float(global_graph_single_bond_weight) * global_graph_losses["single_bond"]
                + float(global_graph_ring_excess_weight) * global_graph_losses["ring_excess"]
            )

        true_positive_bond_ce = torch.zeros((), device=device)
        if float(w_true_positive_bond_ce) > 0.0 and reg_edge_logits.numel():
            true_positive_bond_ce_raw = masked_true_bond_cross_entropy_loss(
                edge_logits=reg_edge_logits,
                bond_labels=reg_bond_labels,
                edge_mask=torch.ones((reg_edge_logits.size(0),), device=device, dtype=torch.bool),
                class_weights=true_positive_bond_ce_alpha,
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(true_positive_bond_ce_t_gate_start_t)
            full_t = float(true_positive_bond_ce_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(true_positive_bond_ce_t_gate_min_weight) + (
                1.0 - float(true_positive_bond_ce_t_gate_min_weight)
            ) * gate
            true_positive_bond_ce = true_positive_bond_ce_raw * gate.mean()

        true_hetero_node_ce = torch.zeros((), device=device)
        if float(w_true_hetero_node_ce) > 0.0:
            true_hetero_node_ce_raw = true_hetero_node_cross_entropy_loss(
                node_logits=node_logits,
                node_labels=batch.h,
                node_mask=reg_node_mask,
                class_weights=true_hetero_node_ce_alpha,
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(true_hetero_node_ce_t_gate_start_t)
            full_t = float(true_hetero_node_ce_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(true_hetero_node_ce_t_gate_min_weight) + (
                1.0 - float(true_hetero_node_ce_t_gate_min_weight)
            ) * gate
            true_hetero_node_ce = true_hetero_node_ce_raw * gate.mean()

        aromatic_vs_single_margin_loss = torch.zeros((), device=device)
        if float(w_aromatic_vs_single_margin) > 0.0 and reg_edge_logits.numel() and reg_edge_logits.size(-1) > 4:
            aromatic_edge_mask = reg_bond_labels.to(device=device) == 4
            if bool(aromatic_edge_mask.any()):
                edge_margin = reg_edge_logits[aromatic_edge_mask, 4] - reg_edge_logits[aromatic_edge_mask, 1]
                aromatic_margin_raw = F.relu(float(aromatic_vs_single_margin) - edge_margin).mean()
                edge_t = t[reg_edge_batch[aromatic_edge_mask].to(device=device, dtype=torch.long)].to(dtype=pred_x0.dtype)
                start_t = float(aromatic_margin_t_gate_start_t)
                full_t = float(aromatic_margin_t_gate_full_t)
                if start_t > full_t:
                    gate = ((start_t - edge_t) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
                else:
                    gate = torch.ones_like(edge_t)
                gate = float(aromatic_margin_t_gate_min_weight) + (
                    1.0 - float(aromatic_margin_t_gate_min_weight)
                ) * gate
                aromatic_vs_single_margin_loss = aromatic_margin_raw * gate.mean()

        hetero_vs_carbon_margin_loss = torch.zeros((), device=device)
        if float(w_hetero_vs_carbon_margin) > 0.0 and node_logits.numel() and node_logits.size(-1) > 1:
            node_labels = batch.h.to(device=device, dtype=torch.long)
            hetero_node_mask = node_labels > 0
            if reg_node_mask is not None:
                hetero_node_mask = hetero_node_mask & reg_node_mask.to(device=device, dtype=torch.bool).view(-1)
            if bool(hetero_node_mask.any()):
                target_labels = node_labels[hetero_node_mask].clamp(min=0, max=node_logits.size(-1) - 1)
                target_logits = node_logits[hetero_node_mask].gather(1, target_labels.view(-1, 1)).squeeze(1)
                carbon_logits = node_logits[hetero_node_mask, 0]
                node_margin = target_logits - carbon_logits
                hetero_margin_raw = F.relu(float(hetero_vs_carbon_margin) - node_margin).mean()
                node_t = t[batch.batch.to(device=device, dtype=torch.long)[hetero_node_mask]].to(dtype=pred_x0.dtype)
                start_t = float(hetero_margin_t_gate_start_t)
                full_t = float(hetero_margin_t_gate_full_t)
                if start_t > full_t:
                    gate = ((start_t - node_t) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
                else:
                    gate = torch.ones_like(node_t)
                gate = float(hetero_margin_t_gate_min_weight) + (
                    1.0 - float(hetero_margin_t_gate_min_weight)
                ) * gate
                hetero_vs_carbon_margin_loss = hetero_margin_raw * gate.mean()

        aromatic_positive_bce = torch.zeros((), device=device)
        if float(w_aromatic_positive_bce) > 0.0 and reg_edge_logits.numel() and reg_edge_logits.size(-1) > 4:
            positive_edge_mask = reg_bond_labels.to(device=device) > 0
            if bool(positive_edge_mask.any()):
                positive_logits = reg_edge_logits[positive_edge_mask]
                positive_labels = reg_bond_labels[positive_edge_mask].to(device=device, dtype=torch.long)
                arom_binary_logit = positive_logits[:, 4] - torch.logsumexp(positive_logits[:, 1:4], dim=-1)
                arom_target = (positive_labels == 4).to(dtype=positive_logits.dtype)
                pos_weight = torch.tensor(
                    float(aromatic_positive_bce_pos_weight),
                    device=device,
                    dtype=positive_logits.dtype,
                )
                raw_bce = F.binary_cross_entropy_with_logits(
                    arom_binary_logit,
                    arom_target,
                    pos_weight=pos_weight,
                    reduction="none",
                )
                edge_t = t[reg_edge_batch[positive_edge_mask].to(device=device, dtype=torch.long)].to(dtype=pred_x0.dtype)
                start_t = float(aromatic_positive_bce_t_gate_start_t)
                full_t = float(aromatic_positive_bce_t_gate_full_t)
                if start_t > full_t:
                    gate = ((start_t - edge_t) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
                else:
                    gate = torch.ones_like(edge_t)
                gate = float(aromatic_positive_bce_t_gate_min_weight) + (
                    1.0 - float(aromatic_positive_bce_t_gate_min_weight)
                ) * gate
                aromatic_positive_bce = (raw_bce * gate.to(dtype=raw_bce.dtype)).mean()

        aromatic_full_graph_bce = torch.zeros((), device=device)
        if float(w_aromatic_full_graph_bce) > 0.0 and reg_edge_logits.numel() and reg_edge_logits.size(-1) > 4:
            aromatic_atom_mask = None
            if hasattr(batch, "ligand_aromatic_atom_mask"):
                candidate = batch.ligand_aromatic_atom_mask.to(device=device, dtype=torch.bool).view(-1)
                if candidate.numel() == node_logits.size(0):
                    aromatic_atom_mask = candidate
            aromatic_full_graph_bce_raw = aromatic_full_graph_bce_loss(
                edge_logits=reg_edge_logits,
                bond_labels=reg_bond_labels,
                edge_index=reg_edge_index,
                aromatic_atom_mask=aromatic_atom_mask,
                pos_weight=float(aromatic_full_graph_bce_pos_weight),
                neg_pos_ratio=float(aromatic_full_graph_bce_neg_pos_ratio),
                negative_min_prob=float(aromatic_full_graph_bce_negative_min_prob),
                negative_mask_mode=str(aromatic_full_graph_bce_negative_mask_mode),
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(aromatic_full_graph_bce_t_gate_start_t)
            full_t = float(aromatic_full_graph_bce_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(aromatic_full_graph_bce_t_gate_min_weight) + (
                1.0 - float(aromatic_full_graph_bce_t_gate_min_weight)
            ) * gate
            aromatic_full_graph_bce = aromatic_full_graph_bce_raw * gate.mean()

        true_degree_recall = torch.zeros((), device=device)
        if float(w_true_degree_recall) > 0.0 and reg_edge_logits.numel():
            degree_node_mask = (
                reg_node_mask
                if reg_node_mask is not None
                else torch.ones((int(x0.size(0)),), device=device, dtype=torch.bool)
            )
            true_degree_recall_raw = generated_degree_recall_loss(
                edge_logits=reg_edge_logits,
                bond_labels=reg_bond_labels,
                edge_index=reg_edge_index,
                node_mask=degree_node_mask,
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(true_degree_recall_t_gate_start_t)
            full_t = float(true_degree_recall_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(true_degree_recall_t_gate_min_weight) + (
                1.0 - float(true_degree_recall_t_gate_min_weight)
            ) * gate
            true_degree_recall = true_degree_recall_raw * gate.mean()

        fragment_scaffold_node_ce = torch.zeros((), device=device)
        fragment_scaffold_bond_ce = torch.zeros((), device=device)
        fragment_aromatic_bond_ce = torch.zeros((), device=device)
        fragment_aux_active = torch.zeros((), device=device)
        if (
            (
                float(w_fragment_scaffold_node_ce) > 0.0
                or float(w_fragment_scaffold_bond_ce) > 0.0
                or float(w_fragment_aromatic_bond_ce) > 0.0
            )
            and hasattr(batch, "ligand_scaffold_atom_mask")
        ):
            scaffold_mask = batch.ligand_scaffold_atom_mask.to(device=device, dtype=torch.bool).view(-1)
            if scaffold_mask.numel() != node_logits.size(0):
                raise ValueError(
                    "ligand_scaffold_atom_mask must have one entry per ligand atom, "
                    f"got {scaffold_mask.numel()} for {node_logits.size(0)} atoms"
                )
            if reg_node_mask is not None:
                scaffold_node_mask = scaffold_mask & reg_node_mask.to(device=device, dtype=torch.bool).view(-1)
            else:
                scaffold_node_mask = scaffold_mask
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(fragment_aux_t_gate_start_t)
            full_t = float(fragment_aux_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(fragment_aux_t_gate_min_weight) + (1.0 - float(fragment_aux_t_gate_min_weight)) * gate
            gate_mean = gate.mean()
            if bool(scaffold_node_mask.any()) and float(w_fragment_scaffold_node_ce) > 0.0:
                fragment_scaffold_node_ce = masked_node_cross_entropy_loss(
                    node_logits=node_logits,
                    node_labels=batch.h,
                    node_mask=scaffold_node_mask,
                    class_weights=node_focal_alpha,
                ) * gate_mean
            if edge_logits.numel() and edge_index_complete.numel():
                edge_u, edge_v = edge_index_complete
                scaffold_edge_mask = scaffold_mask[edge_u] & scaffold_mask[edge_v]
                if has_masked_fixed_context:
                    scaffold_edge_mask = scaffold_edge_mask & edge_loss_mask
                if float(w_fragment_scaffold_bond_ce) > 0.0:
                    fragment_scaffold_bond_ce = masked_true_bond_cross_entropy_loss(
                        edge_logits=edge_logits,
                        bond_labels=bond_labels,
                        edge_mask=scaffold_edge_mask,
                        class_weights=true_positive_bond_ce_alpha,
                    ) * gate_mean
                if float(w_fragment_aromatic_bond_ce) > 0.0:
                    mode = str(fragment_aromatic_bond_mask_mode or "label4").strip().lower()
                    aromatic_atom_mask = None
                    if hasattr(batch, "ligand_aromatic_atom_mask"):
                        candidate = batch.ligand_aromatic_atom_mask.to(device=device, dtype=torch.bool).view(-1)
                        if candidate.numel() == node_logits.size(0):
                            aromatic_atom_mask = candidate
                    label4_mask = bond_labels.to(device=device) == 4
                    if mode in {"aromatic_atom_positive", "atom_positive", "kekule"} and aromatic_atom_mask is not None:
                        aromatic_edge_mask = (
                            (bond_labels.to(device=device) > 0)
                            & aromatic_atom_mask[edge_u]
                            & aromatic_atom_mask[edge_v]
                        )
                    elif mode in {"label4_or_aromatic_atom_positive", "label4_or_atom_positive"} and aromatic_atom_mask is not None:
                        aromatic_edge_mask = label4_mask | (
                            (bond_labels.to(device=device) > 0)
                            & aromatic_atom_mask[edge_u]
                            & aromatic_atom_mask[edge_v]
                        )
                    else:
                        aromatic_edge_mask = label4_mask
                        if aromatic_atom_mask is not None:
                            aromatic_edge_mask = aromatic_edge_mask & (
                                aromatic_atom_mask[edge_u] | aromatic_atom_mask[edge_v]
                            )
                    if has_masked_fixed_context:
                        aromatic_edge_mask = aromatic_edge_mask & edge_loss_mask
                    fragment_aromatic_bond_ce = masked_true_bond_cross_entropy_loss(
                        edge_logits=edge_logits,
                        bond_labels=bond_labels,
                        edge_mask=aromatic_edge_mask,
                        class_weights=true_positive_bond_ce_alpha,
                    ) * gate_mean
            fragment_aux_active = torch.ones((), device=device)

        pred_cycle_aromaticity = torch.zeros((), device=device)
        if float(w_pred_cycle_aromaticity) > 0.0 and reg_edge_logits.numel():
            pred_cycle_aromaticity_raw = predicted_cycle_aromaticity_loss(
                edge_logits=reg_edge_logits,
                edge_index=reg_edge_index,
                ptr=batch.ptr.to(device),
                atom_types=batch.h,
                node_mask=reg_node_mask,
                min_bond_prob=float(pred_cycle_aromaticity_min_bond_prob),
                target_aromatic_prob=float(pred_cycle_aromaticity_target),
                min_cycle_size=int(pred_cycle_aromaticity_min_cycle_size),
                max_cycle_size=int(pred_cycle_aromaticity_max_cycle_size),
                max_path_len=int(pred_cycle_aromaticity_max_path_len),
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(pred_cycle_aromaticity_t_gate_start_t)
            full_t = float(pred_cycle_aromaticity_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(pred_cycle_aromaticity_t_gate_min_weight) + (
                1.0 - float(pred_cycle_aromaticity_t_gate_min_weight)
            ) * gate
            pred_cycle_aromaticity = pred_cycle_aromaticity_raw * gate.mean()

        bond_length_geometry = torch.zeros((), device=device)
        if float(w_bond_length_geometry) > 0.0 and reg_edge_index.numel():
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(bond_geometry_t_gate_start_t)
            full_t = float(bond_geometry_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(bond_geometry_t_gate_min_weight) + (1.0 - float(bond_geometry_t_gate_min_weight)) * gate
            # V3 true per-graph masking: ONLY low-noise graphs with gate > 0 enter bond-length loss!
            edge_graph_ids = batch.batch[reg_edge_index[0]]
            edge_gate = gate[edge_graph_ids]
            active_edge_mask = edge_gate > 0.0
            if bool(active_edge_mask.any()):
                geom_raw = bond_length_geometry_loss(
                    x=pred_x0,
                    atom_types=batch.h,
                    edge_index=reg_edge_index[:, active_edge_mask],
                    edge_type=reg_bond_labels[active_edge_mask],
                    edge_logits=(reg_edge_logits[active_edge_mask] if reg_edge_logits is not None else None),
                    rel_tol=float(bond_length_geometry_rel_tol),
                    abs_tol=float(bond_length_geometry_abs_tol),
                    min_prob=float(bond_length_geometry_min_prob),
                    use_true_bonds=bool(bond_length_geometry_use_true_bonds),
                    short_weight=float(bond_length_geometry_short_weight),
                    long_weight=float(bond_length_geometry_long_weight),
                )
                bond_length_geometry = geom_raw * gate.mean()

        local_pair_geometry = torch.zeros((), device=device)
        if float(w_local_pair_geometry) > 0.0 and reg_edge_index.numel():
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(local_pair_geometry_t_gate_start_t)
            full_t = float(local_pair_geometry_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(local_pair_geometry_t_gate_min_weight) + (1.0 - float(local_pair_geometry_t_gate_min_weight)) * gate
            # V3 true per-graph masking: ONLY low-noise graphs with gate > 0 enter local-pair loss!
            active_node_mask = gate[batch.batch] > 0.0
            if reg_node_mask is not None:
                active_node_mask = active_node_mask & reg_node_mask
            if bool(active_node_mask.any()):
                local_geom_raw = local_pair_geometry_preservation_loss(
                    pred_x=pred_x0,
                    target_x=x0,
                    edge_index=reg_edge_index,
                    edge_type=reg_bond_labels,
                    ptr=batch.ptr.to(device),
                    node_mask=active_node_mask,
                    max_hops=int(local_pair_geometry_hops),
                    rel_tol=float(local_pair_geometry_rel_tol),
                    abs_tol=float(local_pair_geometry_abs_tol),
                    max_pairs_per_graph=int(local_pair_geometry_max_pairs_per_graph),
                )
                local_pair_geometry = local_geom_raw * gate.mean()

        single_like_double = torch.zeros((), device=device)
        if float(w_single_like_double) > 0.0 and reg_edge_index.numel():
            sld_raw = single_like_double_penalty(
                x=pred_x0,
                atom_types=batch.h,
                edge_index=reg_edge_index,
                edge_logits=reg_edge_logits,
                margin=float(single_like_double_margin),
                temperature=float(single_like_double_temperature),
                include_cn=bool(single_like_double_include_cn),
                backprop_to_coords=bool(single_like_double_backprop_to_coords),
            )
            t_float = t.to(dtype=pred_x0.dtype)
            start_t = float(single_like_double_t_gate_start_t)
            full_t = float(single_like_double_t_gate_full_t)
            if start_t > full_t:
                gate = ((start_t - t_float) / max(start_t - full_t, 1.0)).clamp(0.0, 1.0)
            else:
                gate = torch.ones_like(t_float)
            gate = float(single_like_double_t_gate_min_weight) + (1.0 - float(single_like_double_t_gate_min_weight)) * gate
            single_like_double = sld_raw * gate.mean()

        generated_true_bond_ce = torch.zeros((), device=device)
        boundary_true_bond_ce = torch.zeros((), device=device)
        generated_degree_recall = torch.zeros((), device=device)
        if has_masked_fixed_context and edge_logits.numel():
            edge_u, edge_v = edge_index_complete
            gen_gen_edges = gen_node_mask[edge_u] & gen_node_mask[edge_v]
            boundary_edges = gen_node_mask[edge_u] ^ gen_node_mask[edge_v]
            if float(w_generated_true_bond_ce) > 0.0:
                generated_true_bond_ce = masked_true_bond_cross_entropy_loss(
                    edge_logits=edge_logits,
                    bond_labels=bond_labels,
                    edge_mask=gen_gen_edges,
                )
            if float(w_boundary_true_bond_ce) > 0.0:
                boundary_true_bond_ce = masked_true_bond_cross_entropy_loss(
                    edge_logits=edge_logits,
                    bond_labels=bond_labels,
                    edge_mask=boundary_edges,
                )
            if float(w_generated_degree_recall) > 0.0:
                generated_degree_recall = generated_degree_recall_loss(
                    edge_logits=edge_logits,
                    bond_labels=bond_labels,
                    edge_index=edge_index_complete,
                    node_mask=gen_node_mask,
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

        protein_vdw_sdf_clash = torch.zeros((), device=device)
        if (
            float(w_protein_vdw_sdf_clash) > 0.0
            and hasattr(batch, "protein_atom_pos")
            and hasattr(batch, "protein_atom_type")
            and hasattr(batch, "protein_atom_batch")
        ):
            protein_vdw_sdf_clash = protein_vdw_sdf_clash_loss(
                ligand_x_abs=pred_x0 + density_center[batch.batch],
                ligand_atom_types=batch.h,
                ligand_batch=batch.batch,
                protein_atom_pos=batch.protein_atom_pos,
                protein_atom_types=batch.protein_atom_type,
                protein_atom_batch=batch.protein_atom_batch,
                margin=float(atom_protein_clash_margin),
                target_distance=float(protein_vdw_sdf_target_distance),
                power=float(protein_vdw_sdf_power),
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
        size_oversize_loss = torch.zeros((), device=device)
        size_distance_loss = torch.zeros((), device=device)
        size_loss_active = torch.zeros((), device=device)
        use_size_head_loss = (
            float(w_size) > 0.0
            or float(w_size_oversize) > 0.0
            or float(w_size_distance) > 0.0
        ) and not cfg_drop
        if use_size_head_loss:
            size_logits = self._size_logits_from_condition(
                cctbx=batch.cctbx,
                protein_cctbx=getattr(batch, "protein_cctbx", None),
                enable_protein_condition=bool(enable_protein_condition),
            )
            target_n = counts.clamp(min=self.size_min_n, max=self.size_max_n)
            target_idx = (target_n - self.size_min_n).to(dtype=torch.long)
            if float(w_size) > 0.0:
                size_loss = F.cross_entropy(size_logits, target_idx)
            if float(w_size_oversize) > 0.0:
                bins = torch.arange(
                    self.size_min_n,
                    self.size_max_n + 1,
                    device=device,
                    dtype=size_logits.dtype,
                )
                probs = torch.softmax(size_logits, dim=-1)
                expected_n = probs @ bins
                allowed_n = target_n.to(dtype=size_logits.dtype) + float(size_oversize_margin)
                size_oversize_loss = F.relu(expected_n - allowed_n).pow(2).mean()
            if float(w_size_distance) > 0.0:
                bins = torch.arange(
                    self.size_min_n,
                    self.size_max_n + 1,
                    device=device,
                    dtype=size_logits.dtype,
                )
                probs = torch.softmax(size_logits, dim=-1)
                signed = bins.view(1, -1) - target_n.to(dtype=size_logits.dtype).view(-1, 1)
                dist = signed.abs()
                if float(size_distance_power) != 1.0:
                    dist = dist.pow(float(size_distance_power))
                side_weight = torch.where(
                    signed > 0.0,
                    torch.full_like(signed, float(size_distance_over_weight)),
                    torch.full_like(signed, float(size_distance_under_weight)),
                )
                size_distance_loss = (probs * dist * side_weight).sum(dim=-1).mean()
            size_loss_active = torch.ones((), device=device)

        total = (
            float(w_pos) * pos_loss
            + float(w_node) * node_loss
            + float(w_edge) * edge_loss
            + float(w_edge_dist) * edge_dist_loss
            + float(w_min_dist) * min_dist_loss
            + float(w_valence) * valence_loss
            + float(w_bond_budget) * bond_budget_loss
            + float(w_global_graph_distribution) * global_graph_distribution
            + float(w_true_positive_bond_ce) * true_positive_bond_ce
            + float(w_true_hetero_node_ce) * true_hetero_node_ce
            + float(w_aromatic_vs_single_margin) * aromatic_vs_single_margin_loss
            + float(w_hetero_vs_carbon_margin) * hetero_vs_carbon_margin_loss
            + float(w_aromatic_positive_bce) * aromatic_positive_bce
            + float(w_aromatic_full_graph_bce) * aromatic_full_graph_bce
            + float(w_true_degree_recall) * true_degree_recall
            + float(w_fragment_scaffold_node_ce) * fragment_scaffold_node_ce
            + float(w_fragment_scaffold_bond_ce) * fragment_scaffold_bond_ce
            + float(w_fragment_aromatic_bond_ce) * fragment_aromatic_bond_ce
            + float(w_pred_cycle_aromaticity) * pred_cycle_aromaticity
            + float(w_bond_length_geometry) * bond_length_geometry
            + float(w_local_pair_geometry) * local_pair_geometry
            + float(w_single_like_double) * single_like_double
            + float(w_generated_true_bond_ce) * generated_true_bond_ce
            + float(w_boundary_true_bond_ce) * boundary_true_bond_ce
            + float(w_generated_degree_recall) * generated_degree_recall
            + float(w_size) * size_loss
            + float(w_size_oversize) * size_oversize_loss
            + float(w_size_distance) * size_distance_loss
            + float(w_motif_prediction) * motif_prediction_loss
            + float(w_pocket_clash) * pocket_clash_loss
            + float(w_pocket_contact) * pocket_contact_loss
            + float(w_pocket_boundary) * pocket_boundary_loss
            + float(w_atom_protein_clash) * atom_protein_clash
            + float(w_protein_vdw_sdf_clash) * protein_vdw_sdf_clash
            + float(w_tail_atom_protein_clash) * tail_atom_protein_clash
        )
        return {
            "loss": total,
            "loss_pos": pos_loss,
            "loss_pos_center": center_pos_loss,
            "loss_pos_structure": structure_pos_loss,
            "loss_node": node_loss,
            "loss_edge": edge_loss,
            "reg/edge_dist": edge_dist_loss,
            "reg/min_dist": min_dist_loss,
            "reg/valence": valence_loss,
            "reg/bond_budget": bond_budget_loss,
            "reg/global_graph_distribution": global_graph_distribution,
            "reg/global_graph_hetero": global_graph_losses["hetero"],
            "reg/global_graph_aromatic_bond": global_graph_losses["aromatic_bond"],
            "reg/global_graph_single_bond": global_graph_losses["single_bond"],
            "reg/global_graph_ring_excess": global_graph_losses["ring_excess"],
            "reg/true_positive_bond_ce": true_positive_bond_ce,
            "reg/true_hetero_node_ce": true_hetero_node_ce,
            "reg/aromatic_vs_single_margin": aromatic_vs_single_margin_loss,
            "reg/hetero_vs_carbon_margin": hetero_vs_carbon_margin_loss,
            "reg/aromatic_positive_bce": aromatic_positive_bce,
            "reg/aromatic_full_graph_bce": aromatic_full_graph_bce,
            "reg/true_degree_recall": true_degree_recall,
            "reg/fragment_scaffold_node_ce": fragment_scaffold_node_ce,
            "reg/fragment_scaffold_bond_ce": fragment_scaffold_bond_ce,
            "reg/fragment_aromatic_bond_ce": fragment_aromatic_bond_ce,
            "reg/pred_cycle_aromaticity": pred_cycle_aromaticity,
            "reg/bond_length_geometry": bond_length_geometry,
            "reg/local_pair_geometry": local_pair_geometry,
            "reg/single_like_double": single_like_double,
            "reg/generated_true_bond_ce": generated_true_bond_ce,
            "reg/boundary_true_bond_ce": boundary_true_bond_ce,
            "reg/generated_degree_recall": generated_degree_recall,
            "reg/pocket_clash": pocket_clash_loss,
            "reg/pocket_contact": pocket_contact_loss,
            "reg/pocket_boundary": pocket_boundary_loss,
            "reg/atom_protein_clash": atom_protein_clash,
            "reg/protein_vdw_sdf_clash": protein_vdw_sdf_clash,
            "reg/tail_atom_protein_clash": tail_atom_protein_clash,
            "reg/size_oversize": size_oversize_loss,
            "reg/size_distance": size_distance_loss,
            "reg/motif_prediction": motif_prediction_loss,
            "loss_size": size_loss,
            "diag/size_loss_active": size_loss_active,
            "diag/motif_prediction_active": motif_prediction_active,
            "diag/fragment_aux_active": fragment_aux_active,
            "diag/clash_biased_noising_graphs": clash_noising_graphs,
            "diag/clash_biased_noising_atoms": clash_noising_atoms,
            "diag/center_shift_noising_graphs": center_shift_noising_graphs,
            "diag/rigid_pose_noising_graphs": rigid_pose_noising_graphs,
            "diag/renoise_recovery_graphs": recovery_noising_graphs,
            "diag/renoise_recovery_atoms": recovery_noising_atoms,
            "diag/discrete_fixed_noise_graph_fraction": fixed_noise_graph_mask.float().mean(),
            "diag/discrete_no_bond_edge_graph_fraction": no_bond_edge_graph_mask.float().mean(),
            "diag/discrete_self_condition_graph_fraction": self_condition_graph_mask.float().mean(),
            "diag/masked_fragment_fixed_atom_fraction": fixed_node_mask.float().mean(),
            "diag/masked_fragment_generated_atom_fraction": gen_node_mask.float().mean(),
            "diag/masked_fragment_fixed_context_active": torch.as_tensor(
                1.0 if has_masked_fixed_context else 0.0,
                device=device,
            ),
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
        protein_guidance_cctbx: torch.Tensor | None = None,
        protein_atom_pos: torch.Tensor | None = None,
        protein_atom_type: torch.Tensor | None = None,
        protein_atom_batch: torch.Tensor | None = None,
        rigid_guidance_protein_atom_pos: torch.Tensor | None = None,
        property_cond: torch.Tensor | None = None,
        motif_cond: torch.Tensor | None = None,
        oracle_reference_h: torch.Tensor | None = None,
        oracle_reference_edge_type: torch.Tensor | None = None,
        oracle_discrete_init: str = "noisy_reference",
        enable_protein_condition: bool = False,
        steps: int | None = None,
        final_discrete_argmax: bool = True,
        project_center: bool = True,
        max_radius: float | None = None,
        guidance_scale: float = 1.0,
        edge_distance_prior_strength: float = 0.0,
        molecule_prior_guidance: bool = False,
        molecule_prior_start_t: int = 80,
        molecule_prior_valence_strength: float = 0.0,
        molecule_prior_ring_strength: float = 0.0,
        molecule_prior_bridge_strength: float = 0.0,
        molecule_prior_bond_budget_strength: float = 0.0,
        molecule_prior_bond_budget_ring_scale: float = 0.12,
        molecule_prior_bond_budget_ring_bias: float = 0.10,
        molecule_prior_bond_budget_ring_min: float = 1.0,
        molecule_prior_bond_budget_ring_max: float = 5.0,
        molecule_prior_atom_composition_strength: float = 0.0,
        molecule_prior_aromatic_strength: float = 0.0,
        molecule_prior_aromatic_target_fraction: float = 0.45,
        learned_chemistry_prior: dict | None = None,
        learned_chemistry_prior_strength: float = 0.0,
        learned_chemistry_prior_start_t: int = 80,
        learned_chemistry_prior_min_pair_count: int = 3,
        step_schedule: str = "uniform",
        stepwise_repair: bool | None = None,
        stepwise_repair_min_ring_size: int = 0,
        stepwise_repair_min_ring_start_t: int = 40,
        stepwise_repair_max_small_cycle_breaks: int = -1,
        stepwise_repair_max_ring_size: int = 7,
        stepwise_repair_proj_steps: int = 1,
        stepwise_repair_proj_strength: float = 0.15,
        stepwise_repair_ring_aware: bool = False,
        stepwise_repair_adaptive_extra_proj: bool = False,
        stepwise_repair_extra_proj_steps: int = 2,
        stepwise_repair_extra_proj_start_t: int = 60,
        stepwise_repair_short_bond_trigger: float = 0.78,
        stepwise_repair_short_bond_target: float = 0.82,
        stepwise_repair_long_bond_proj: bool = False,
        stepwise_repair_long_bond_steps: int = 1,
        stepwise_repair_long_bond_start_t: int = 20,
        stepwise_repair_long_bond_strength: float = 0.10,
        stepwise_repair_long_bond_trigger: float = 1.25,
        stepwise_repair_long_bond_target: float = 1.22,
        stepwise_repair_angle_outlier_proj: bool = False,
        stepwise_repair_angle_outlier_steps: int = 1,
        stepwise_repair_angle_outlier_start_t: int = 40,
        stepwise_repair_angle_outlier_strength: float = 0.05,
        stepwise_repair_angle_outlier_threshold_deg: float = 20.0,
        stepwise_repair_protein_clearance_gate: bool = False,
        stepwise_repair_clearance_tolerance: float = 0.02,
        stepwise_repair_clearance_max_atoms: int = 256,
        stepwise_repair_clearance_radius: float = 6.0,
        stepwise_repair_pose_preserving_angle: bool = False,
        stepwise_repair_pose_max_center_shift: float = 0.05,
        stepwise_repair_pose_max_kabsch_rmsd: float = 0.25,
        stepwise_repair_pose_bond_ratio_tolerance: float = 0.02,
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
        atom_clash_bond_preserve_strength: float = 0.0,
        atom_clash_bond_preserve_min_prob: float = 0.35,
        atom_clash_bond_preserve_rounds: int = 1,
        atom_clash_fragment_rigid_strength: float = 0.0,
        atom_clash_fragment_rigid_min_prob: float = 0.45,
        atom_clash_fragment_rigid_mode: str = "active_component",
        atom_clash_fragment_rigid_max_size: int = 6,
        atom_clash_fragment_rigid_min_active_fraction: float = 1.0,
        atom_clash_post_rigid_bond_preserve_strength: float = 0.0,
        atom_clash_post_rigid_bond_preserve_min_prob: float = 0.35,
        atom_clash_post_rigid_bond_preserve_rounds: int = 1,
        post_repair_atom_clash_projection: bool = False,
        post_repair_atom_clash_strength: float = 0.0,
        post_repair_atom_clash_max_step: float = 0.10,
        post_repair_atom_clash_start_t: int = 120,
        post_repair_atom_clash_accept_gate: bool = False,
        post_repair_accept_bond_ratio_tol: float = 0.005,
        post_repair_accept_max_bond_ratio_tol: float = 0.010,
        post_repair_accept_nonbonded_clash_tol: float = 0.0,
        post_repair_accept_max_center_shift: float = 0.05,
        post_repair_accept_max_kabsch_rmsd: float = 0.25,
        post_repair_accept_protein_tol: float = 0.0,
        renoise_rigid_guidance: bool = False,
        renoise_rigid_state_mode: str = "offset",
        renoise_rigid_state_transport_mode: str = "resample",
        renoise_rigid_apply_final: bool = True,
        renoise_rigid_guidance_start_t: int = 120,
        renoise_rigid_ligand_strength: float = 0.0,
        renoise_rigid_clash_strength: float = 0.0,
        renoise_rigid_boundary_strength: float = 0.0,
        renoise_rigid_max_step: float = 0.05,
        renoise_rigid_tail_density_threshold: float = 0.20,
        renoise_rigid_atom_clash_strength: float = 0.0,
        renoise_rigid_atom_clash_margin: float = 0.25,
        renoise_rigid_atom_direction_count: int = 26,
        renoise_rigid_atom_worst_weight: float = 1.0,
        renoise_rigid_atom_final_iterations: int = 1,
        renoise_rigid_state_max_rotation_deg: float = 0.0,
        renoise_rigid_state_rotation_start_t: int = 40,
        renoise_rigid_state_rotation_min_translation: float = 0.0,
        sample_start_t: int | None = None,
        ed_shape_init: str = "none",
        ed_shape_init_rho: float = 0.0,
        ed_shape_density_threshold: float = 0.20,
        ed_shape_density_power: float = 1.5,
        ed_shape_jitter_sigma: float = 0.25,
        ed_shape_min_atom_distance: float = 0.8,
        ed_shape_max_support_voxels: int = 4096,
        ed_shape_max_attempts: int = 64,
        ed_shape_rms_clip: float = 1.5,
        ed_shape_protein_rejection: bool = True,
        ed_shape_protein_margin: float = 0.3,
        ed_shape_reject_fixed_atoms: bool = True,
        v119_masked_fragment_generation: bool = False,
        v119_reference_x: torch.Tensor | None = None,
        v119_reference_h: torch.Tensor | None = None,
        v119_reference_edge_type: torch.Tensor | None = None,
        v119_fixed_mask: torch.Tensor | None = None,
        v119_freeze_fixed_atoms: bool = True,
        v119_restore_boundary_edges: bool = True,
        v119_inpaint_init_reference: bool = False,
        v119_inpaint_start_t: int | None = None,
        v119_inpaint_discrete_init: str = "noisy_reference",
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        atom_counts = atom_counts.to(device=device, dtype=torch.long)
        num_graphs = int(atom_counts.numel())
        if num_graphs <= 0:
            raise ValueError("atom_counts must be non-empty")
        renoise_rigid_state_mode = str(renoise_rigid_state_mode)
        if renoise_rigid_state_mode not in {"offset", "center_state"}:
            raise ValueError(
                "renoise_rigid_state_mode must be 'offset' or 'center_state', "
                f"got {renoise_rigid_state_mode!r}"
            )
        renoise_rigid_state_transport_mode = str(
            renoise_rigid_state_transport_mode
        )
        if renoise_rigid_state_transport_mode not in {
            "resample",
            "rigid_transport",
        }:
            raise ValueError(
                "renoise_rigid_state_transport_mode must be 'resample' or "
                f"'rigid_transport', got {renoise_rigid_state_transport_mode!r}"
            )
        if (
            bool(renoise_rigid_guidance)
            and renoise_rigid_state_mode == "center_state"
            and not self.enable_decoupled_pos_diffusion
        ):
            raise ValueError(
                "renoise_rigid_state_mode='center_state' requires "
                "enable_decoupled_pos_diffusion=True"
            )
        if (
            bool(renoise_rigid_guidance)
            and renoise_rigid_state_transport_mode == "rigid_transport"
            and renoise_rigid_state_mode != "center_state"
        ):
            raise ValueError(
                "renoise_rigid_state_transport_mode='rigid_transport' requires "
                "renoise_rigid_state_mode='center_state'"
            )
        oracle_discrete_init = str(oracle_discrete_init)
        if oracle_discrete_init not in {"random", "noisy_reference", "reference"}:
            raise ValueError(
                "oracle_discrete_init must be one of "
                "'random', 'noisy_reference', or 'reference', "
                f"got {oracle_discrete_init!r}"
            )
        v119_inpaint_discrete_init = str(v119_inpaint_discrete_init)
        if v119_inpaint_discrete_init not in {"random", "noisy_reference", "reference"}:
            raise ValueError(
                "v119_inpaint_discrete_init must be one of "
                "'random', 'noisy_reference', or 'reference', "
                f"got {v119_inpaint_discrete_init!r}"
            )
        if bool(v119_inpaint_init_reference) and not bool(v119_masked_fragment_generation):
            raise ValueError(
                "v119_inpaint_init_reference requires v119 masked fragment generation"
            )
        ed_shape_mode = str(ed_shape_init or "none").strip().lower()
        if ed_shape_mode not in {"none", "density_voxel"}:
            raise ValueError("ed_shape_init must be one of: none, density_voxel")
        if ed_shape_mode != "none" and bool(v119_inpaint_init_reference):
            raise ValueError(
                "ed_shape_init and v119_inpaint_init_reference are mutually exclusive; "
                "use ED-derived init or GT-reference init, not both"
            )
        use_learned_chemistry_prior = (
            learned_chemistry_prior is not None
            and float(learned_chemistry_prior_strength) > 0.0
        )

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
        if protein_guidance_cctbx is None:
            protein_guidance_cctbx = protein_cctbx
        elif protein_guidance_cctbx is not None:
            protein_guidance_cctbx = protein_guidance_cctbx.to(device)
            if protein_guidance_cctbx.size(0) == 1 and num_graphs > 1:
                protein_guidance_cctbx = protein_guidance_cctbx.repeat(num_graphs, 1, 1, 1, 1)
            if protein_guidance_cctbx.size(0) != num_graphs:
                raise ValueError(
                    f"Protein guidance batch size {protein_guidance_cctbx.size(0)} does not match atom_counts {num_graphs}"
                )
        motif_cond_prepared = None
        if motif_cond is not None:
            motif_cond_prepared = motif_cond.to(device=device, dtype=torch.float32)
            if motif_cond_prepared.dim() == 1:
                motif_cond_prepared = motif_cond_prepared.view(1, -1)
            if motif_cond_prepared.size(0) == 1 and num_graphs > 1:
                motif_cond_prepared = motif_cond_prepared.repeat(num_graphs, 1)
            if motif_cond_prepared.shape != (num_graphs, int(self.motif_dim)):
                raise ValueError(
                    "motif_cond must have shape "
                    f"({num_graphs}, {int(self.motif_dim)}), got {tuple(motif_cond_prepared.shape)}"
                )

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
        rigid_guidance_protein_atom_pos_prepared = protein_atom_pos_prepared
        if rigid_guidance_protein_atom_pos is not None:
            rigid_guidance_protein_atom_pos_prepared = rigid_guidance_protein_atom_pos.to(
                device=device,
                dtype=torch.float32,
            )
            if (
                protein_atom_pos_prepared is None
                or rigid_guidance_protein_atom_pos_prepared.size(0)
                != protein_atom_pos_prepared.size(0)
            ):
                raise ValueError(
                    "rigid_guidance_protein_atom_pos must match prepared protein atom count"
                )

        ptr = torch.zeros(num_graphs + 1, device=device, dtype=torch.long)
        ptr[1:] = torch.cumsum(atom_counts, dim=0)
        batch = torch.repeat_interleave(torch.arange(num_graphs, device=device, dtype=torch.long), atom_counts)

        cond_volume, cond_graph, density_center = self._encode_condition(
            cctbx,
            protein_cctbx=protein_cctbx,
            property_cond=property_cond,
            enable_protein_condition=bool(enable_protein_condition),
        )
        protein_cond_volume = None
        protein_cond_graph = None
        if (
            self.enable_pocket_control_branch
            or self.enable_pocket_rbf_control
            or self.enable_pocket_rbf_coord_control
            or self.enable_pocket_rbf_layerwise_coord_control
            or self.enable_rigid_pose_head
        ) and bool(enable_protein_condition) and protein_cctbx is not None:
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
        use_post_repair_atom_clash_projection = (
            bool(post_repair_atom_clash_projection)
            and bool(enable_protein_condition)
            and protein_atom_pos_prepared is not None
            and protein_atom_type_prepared is not None
            and protein_atom_batch_prepared is not None
        )
        use_renoise_rigid_field_guidance = (
            bool(renoise_rigid_guidance)
            and self.sample_step_mode == "renoise_clean"
            and bool(enable_protein_condition)
            and protein_cctbx is not None
        )
        use_renoise_rigid_atom_guidance = (
            bool(renoise_rigid_guidance)
            and self.sample_step_mode == "renoise_clean"
            and bool(enable_protein_condition)
            and float(renoise_rigid_atom_clash_strength) > 0.0
            and protein_atom_pos_prepared is not None
            and protein_atom_type_prepared is not None
            and protein_atom_batch_prepared is not None
        )
        use_renoise_rigid_guidance = (
            use_renoise_rigid_field_guidance or use_renoise_rigid_atom_guidance
        )
        if use_pocket_guidance or use_clashsafe_guidance or use_renoise_rigid_field_guidance:
            pocket_fields = build_pocket_fields(
                protein_cctbx=protein_guidance_cctbx,
                grid_extent=float(self.grid_extent),
                excluded_threshold=float(self.pocket_excluded_threshold),
                excluded_radius_vox=int(self.pocket_excluded_radius_vox),
                contact_radius_vox=int(self.pocket_contact_radius_vox),
                boundary_margin=float(self.pocket_boundary_margin),
            )
        ligand_fields = None
        if use_clashsafe_guidance or (use_renoise_rigid_field_guidance and float(renoise_rigid_ligand_strength) != 0.0):
            ligand_fields = build_ligand_support_fields(
                ligand_cctbx=cctbx,
                grid_extent=float(self.grid_extent),
            )
        use_cfg = float(guidance_scale) != 1.0
        if use_cfg:
            cond_volume_uncond, cond_graph_uncond, density_center_uncond = self._encode_condition(
                cctbx,
                protein_cctbx=protein_cctbx,
                property_cond=property_cond,
                enable_protein_condition=bool(enable_protein_condition),
                cfg_drop=True,
            )

        if self.enable_decoupled_pos_diffusion:
            initial_t = torch.full(
                (num_graphs,),
                self.num_timesteps - 1,
                device=device,
                dtype=torch.long,
            )
            x = self._sample_decoupled_from_clean(
                clean_x=torch.zeros((int(ptr[-1].item()), 3), device=device),
                t=initial_t,
                batch=batch,
            )
        else:
            x = torch.randn(int(ptr[-1].item()), 3, device=device)
        node_marginals = self.node_diffuser.log_marginals.exp()
        h = torch.multinomial(node_marginals, num_samples=x.size(0), replacement=True)

        edge_index_complete = complete_graph_undirected_from_ptr(ptr)
        edge_batch = batch[edge_index_complete[0]] if edge_index_complete.numel() else torch.zeros((0,), device=device, dtype=torch.long)
        edge_marginals = self.edge_diffuser.log_marginals.exp()
        e = self._sample_initial_edge_types(
            edge_marginals=edge_marginals,
            num_edges=int(edge_index_complete.size(1)),
        )

        oracle_reference_h_prepared = None
        oracle_reference_edge_type_prepared = None
        if oracle_reference_h is not None:
            oracle_reference_h_prepared = oracle_reference_h.to(device=device, dtype=torch.long)
            if oracle_reference_h_prepared.shape != h.shape:
                raise ValueError(
                    "oracle_reference_h must have shape "
                    f"{tuple(h.shape)}, got {tuple(oracle_reference_h_prepared.shape)}"
                )
            if bool((oracle_reference_h_prepared < 0).any()) or bool(
                (oracle_reference_h_prepared >= self.node_dim).any()
            ):
                raise ValueError("oracle_reference_h contains atom type outside model node_dim")
        if oracle_reference_edge_type is not None:
            oracle_reference_edge_type_prepared = oracle_reference_edge_type.to(
                device=device,
                dtype=torch.long,
            )
            if oracle_reference_edge_type_prepared.shape != e.shape:
                raise ValueError(
                    "oracle_reference_edge_type must have shape "
                    f"{tuple(e.shape)}, got {tuple(oracle_reference_edge_type_prepared.shape)}"
                )
            if bool((oracle_reference_edge_type_prepared < 0).any()) or bool(
                (oracle_reference_edge_type_prepared >= self.bond_dim).any()
            ):
                raise ValueError("oracle_reference_edge_type contains bond type outside model bond_dim")
        use_oracle_discrete = (
            oracle_reference_h_prepared is not None
            or oracle_reference_edge_type_prepared is not None
        )

        v119_restore_fixed = bool(v119_masked_fragment_generation) and bool(v119_freeze_fixed_atoms)
        v119_reference_x_prepared = None
        v119_reference_h_prepared = None
        v119_reference_edge_type_prepared = None
        v119_fixed_mask_prepared = None
        v119_edge_restore_mask = None
        if v119_restore_fixed:
            if (
                v119_reference_x is None
                or v119_reference_h is None
                or v119_reference_edge_type is None
                or v119_fixed_mask is None
            ):
                raise ValueError(
                    "v119 masked fragment generation requires reference_x, "
                    "reference_h, reference_edge_type, and fixed_mask"
                )
            v119_reference_x_prepared = v119_reference_x.to(device=device, dtype=x.dtype)
            v119_reference_h_prepared = v119_reference_h.to(device=device, dtype=torch.long)
            v119_reference_edge_type_prepared = v119_reference_edge_type.to(
                device=device,
                dtype=torch.long,
            )
            v119_fixed_mask_prepared = v119_fixed_mask.to(device=device, dtype=torch.bool)
            if v119_reference_x_prepared.shape != x.shape:
                raise ValueError(
                    "v119_reference_x must have shape "
                    f"{tuple(x.shape)}, got {tuple(v119_reference_x_prepared.shape)}"
                )
            if v119_reference_h_prepared.shape != h.shape:
                raise ValueError(
                    "v119_reference_h must have shape "
                    f"{tuple(h.shape)}, got {tuple(v119_reference_h_prepared.shape)}"
                )
            if v119_fixed_mask_prepared.shape != h.shape:
                raise ValueError(
                    "v119_fixed_mask must have shape "
                    f"{tuple(h.shape)}, got {tuple(v119_fixed_mask_prepared.shape)}"
                )
            if v119_reference_edge_type_prepared.shape != e.shape:
                raise ValueError(
                    "v119_reference_edge_type must have shape "
                    f"{tuple(e.shape)}, got {tuple(v119_reference_edge_type_prepared.shape)}"
                )
            if bool((v119_reference_h_prepared < 0).any()) or bool((v119_reference_h_prepared >= self.node_dim).any()):
                raise ValueError("v119_reference_h contains atom type outside model node_dim")
            if bool((v119_reference_edge_type_prepared < 0).any()) or bool((v119_reference_edge_type_prepared >= self.bond_dim).any()):
                raise ValueError("v119_reference_edge_type contains bond type outside model bond_dim")
            if not bool(v119_fixed_mask_prepared.any()):
                raise ValueError("v119_fixed_mask contains no fixed atoms")
            if bool(v119_fixed_mask_prepared.all()):
                raise ValueError("v119_fixed_mask fixes the whole molecule")
            if edge_index_complete.numel():
                row, col = edge_index_complete
                if bool(v119_restore_boundary_edges):
                    v119_edge_restore_mask = v119_fixed_mask_prepared[row] | v119_fixed_mask_prepared[col]
                else:
                    v119_edge_restore_mask = v119_fixed_mask_prepared[row] & v119_fixed_mask_prepared[col]
            else:
                v119_edge_restore_mask = torch.zeros((0,), device=device, dtype=torch.bool)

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
        if sample_start_t is not None or bool(v119_inpaint_init_reference):
            start_t = (
                self.num_timesteps - 1
                if (sample_start_t is None and v119_inpaint_start_t is None)
                else int(v119_inpaint_start_t if sample_start_t is None else sample_start_t)
            )
            start_t = min(max(start_t, 0), self.num_timesteps - 1)
            inpaint_grid = torch.linspace(
                float(start_t),
                0.0,
                steps=num_sampling_steps,
                device=device,
            )
            step_schedule = inpaint_grid.round().to(dtype=torch.long)
            if step_schedule.numel() > 1:
                keep = torch.ones_like(step_schedule, dtype=torch.bool)
                keep[1:] = step_schedule[1:] != step_schedule[:-1]
                step_schedule = step_schedule[keep]
            if step_schedule.numel() == 0:
                step_schedule = torch.zeros((1,), device=device, dtype=torch.long)
        repair_phase_idx = 0
        raw_snapshots: list[dict[str, object]] = []
        clean_snapshots: list[dict[str, object]] = []
        stepwise_repair_stats: list[dict[str, float]] = []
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
        renoise_rigid_offset = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
        renoise_rigid_state_delta = torch.zeros_like(renoise_rigid_offset)
        renoise_rigid_state_anchor = torch.zeros_like(renoise_rigid_offset)
        renoise_rigid_state_rotation_deg = torch.zeros(
            (num_graphs,),
            device=device,
            dtype=x.dtype,
        )
        renoise_rigid_state_initialized = False

        def _current_density_center() -> torch.Tensor:
            return density_center + renoise_rigid_offset

        def _v119_reference_state_x() -> torch.Tensor:
            if not v119_restore_fixed or v119_reference_x_prepared is None:
                return x.new_zeros(x.shape)
            return v119_reference_x_prepared - _current_density_center()[batch]

        def _restore_v119_state(
            *,
            state_x: torch.Tensor,
            state_h: torch.Tensor | None,
            state_e: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            if not v119_restore_fixed or v119_fixed_mask_prepared is None:
                return state_x, state_h, state_e
            ref_x_state = _v119_reference_state_x().to(device=state_x.device, dtype=state_x.dtype)
            fixed_mask = v119_fixed_mask_prepared.to(device=state_x.device)
            out_x = torch.where(fixed_mask.view(-1, 1), ref_x_state, state_x)
            out_h = state_h
            if state_h is not None and v119_reference_h_prepared is not None:
                out_h = torch.where(
                    fixed_mask,
                    v119_reference_h_prepared.to(device=state_h.device, dtype=state_h.dtype),
                    state_h,
                )
            out_e = state_e
            if (
                state_e is not None
                and v119_reference_edge_type_prepared is not None
                and v119_edge_restore_mask is not None
                and state_e.numel()
            ):
                edge_mask = v119_edge_restore_mask.to(device=state_e.device)
                out_e = torch.where(
                    edge_mask,
                    v119_reference_edge_type_prepared.to(device=state_e.device, dtype=state_e.dtype),
                    state_e,
                )
            return out_x, out_h, out_e

        def _restore_v119_logits(
            *,
            node_logits: torch.Tensor,
            edge_logits: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not v119_restore_fixed or v119_fixed_mask_prepared is None:
                return node_logits, edge_logits
            fixed_mask = v119_fixed_mask_prepared.to(device=node_logits.device)
            if bool(fixed_mask.any()) and v119_reference_h_prepared is not None:
                node_logits = node_logits.clone()
                forced = torch.full_like(node_logits[fixed_mask], -30.0)
                ref_h = v119_reference_h_prepared.to(device=node_logits.device, dtype=torch.long)[fixed_mask]
                forced.scatter_(1, ref_h.view(-1, 1), 30.0)
                node_logits[fixed_mask] = forced
            if (
                edge_logits.numel()
                and v119_edge_restore_mask is not None
                and v119_reference_edge_type_prepared is not None
            ):
                edge_mask = v119_edge_restore_mask.to(device=edge_logits.device)
                if bool(edge_mask.any()):
                    edge_logits = edge_logits.clone()
                    forced_e = torch.full_like(edge_logits[edge_mask], -30.0)
                    ref_e = v119_reference_edge_type_prepared.to(device=edge_logits.device, dtype=torch.long)[edge_mask]
                    forced_e.scatter_(1, ref_e.view(-1, 1), 30.0)
                    edge_logits[edge_mask] = forced_e
            return node_logits, edge_logits

        def _force_oracle_discrete_logits(
            *,
            node_logits: torch.Tensor,
            edge_logits: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not use_oracle_discrete:
                return node_logits, edge_logits
            if oracle_reference_h_prepared is not None:
                forced_h = torch.full_like(node_logits, -30.0)
                ref_h = oracle_reference_h_prepared.to(device=node_logits.device, dtype=torch.long)
                forced_h.scatter_(1, ref_h.view(-1, 1), 30.0)
                node_logits = forced_h
            if oracle_reference_edge_type_prepared is not None and edge_logits.numel():
                forced_e = torch.full_like(edge_logits, -30.0)
                ref_e = oracle_reference_edge_type_prepared.to(
                    device=edge_logits.device,
                    dtype=torch.long,
                )
                forced_e.scatter_(1, ref_e.view(-1, 1), 30.0)
                edge_logits = forced_e
            return node_logits, edge_logits

        def _apply_oracle_discrete_init() -> None:
            nonlocal h, e
            if not use_oracle_discrete or oracle_discrete_init == "random":
                return
            init_t = torch.full(
                (num_graphs,),
                int(initial_step_value),
                device=device,
                dtype=torch.long,
            )
            if oracle_reference_h_prepared is not None:
                if oracle_discrete_init == "reference":
                    h = oracle_reference_h_prepared.clone()
                elif oracle_discrete_init == "noisy_reference":
                    h = self.node_diffuser.q_sample(
                        index_to_log_onehot(oracle_reference_h_prepared, self.node_dim),
                        init_t,
                        batch,
                    )
                else:
                    raise AssertionError(oracle_discrete_init)
            if oracle_reference_edge_type_prepared is not None:
                if oracle_discrete_init == "reference":
                    e = oracle_reference_edge_type_prepared.clone()
                elif oracle_discrete_init == "noisy_reference":
                    if oracle_reference_edge_type_prepared.numel():
                        e = self.edge_diffuser.q_sample(
                            index_to_log_onehot(oracle_reference_edge_type_prepared, self.bond_dim),
                            init_t,
                            edge_batch,
                        )
                    else:
                        e = oracle_reference_edge_type_prepared.clone()
                else:
                    raise AssertionError(oracle_discrete_init)

        def _apply_v119_reference_inpaint_init() -> None:
            nonlocal x, h, e
            if not bool(v119_inpaint_init_reference):
                return
            if (
                not v119_restore_fixed
                or v119_reference_h_prepared is None
                or v119_reference_edge_type_prepared is None
            ):
                raise ValueError("V119 reference inpaint initialization requires prepared reference state")
            init_t = torch.full(
                (num_graphs,),
                int(initial_step_value),
                device=device,
                dtype=torch.long,
            )
            ref_x_state = _v119_reference_state_x().to(device=device, dtype=x.dtype)
            if self.enable_decoupled_pos_diffusion:
                x = self._sample_decoupled_from_clean(
                    clean_x=ref_x_state,
                    t=init_t,
                    batch=batch,
                )
            else:
                x = self.pos_diffuser.sample_from_x0(ref_x_state, init_t, batch)

            if v119_inpaint_discrete_init == "reference":
                h = v119_reference_h_prepared.clone()
                e = v119_reference_edge_type_prepared.clone()
            elif v119_inpaint_discrete_init == "noisy_reference":
                h = self.node_diffuser.q_sample(
                    index_to_log_onehot(v119_reference_h_prepared, self.node_dim),
                    init_t,
                    batch,
                )
                if v119_reference_edge_type_prepared.numel():
                    e = self.edge_diffuser.q_sample(
                        index_to_log_onehot(v119_reference_edge_type_prepared, self.bond_dim),
                        init_t,
                        edge_batch,
                    )
                else:
                    e = v119_reference_edge_type_prepared.clone()
            elif v119_inpaint_discrete_init != "random":
                raise AssertionError(v119_inpaint_discrete_init)

        def _apply_ed_shape_init() -> None:
            nonlocal x
            if ed_shape_mode != "density_voxel" or float(ed_shape_init_rho) <= 0.0:
                return
            reject_pos_parts: list[torch.Tensor] = []
            reject_type_parts: list[torch.Tensor] = []
            reject_batch_parts: list[torch.Tensor] = []
            if (
                bool(ed_shape_protein_rejection)
                and protein_atom_pos_prepared is not None
                and protein_atom_type_prepared is not None
                and protein_atom_batch_prepared is not None
                and protein_atom_pos_prepared.numel() > 0
            ):
                reject_pos_parts.append(protein_atom_pos_prepared)
                reject_type_parts.append(protein_atom_type_prepared)
                reject_batch_parts.append(protein_atom_batch_prepared)
            if (
                bool(ed_shape_reject_fixed_atoms)
                and v119_restore_fixed
                and v119_reference_x_prepared is not None
                and v119_fixed_mask_prepared is not None
                and bool(v119_fixed_mask_prepared.any())
            ):
                fixed_mask = v119_fixed_mask_prepared.to(device=device, dtype=torch.bool)
                fixed_pos = v119_reference_x_prepared[fixed_mask].to(device=device, dtype=torch.float32)
                reject_pos_parts.append(fixed_pos)
                reject_type_parts.append(torch.zeros((int(fixed_pos.size(0)),), device=device, dtype=torch.long))
                reject_batch_parts.append(batch[fixed_mask])
            reject_pos = torch.cat(reject_pos_parts, dim=0) if reject_pos_parts else None
            reject_type = torch.cat(reject_type_parts, dim=0) if reject_type_parts else None
            reject_batch = torch.cat(reject_batch_parts, dim=0) if reject_batch_parts else None
            rho = max(0.0, min(float(ed_shape_init_rho), 1.0))
            init_t = torch.full(
                (num_graphs,),
                int(initial_step_value),
                device=device,
                dtype=torch.long,
            )
            if sample_start_t is not None:
                clean_shape = initialize_ed_shape_noise(
                    cctbx=cctbx,
                    density_center=density_center,
                    atom_counts=atom_counts,
                    batch=batch,
                    reference_noise=x,
                    grid_extent=float(self.grid_extent),
                    density_threshold=float(ed_shape_density_threshold),
                    density_power=float(ed_shape_density_power),
                    jitter_sigma=float(ed_shape_jitter_sigma),
                    min_atom_distance=float(ed_shape_min_atom_distance),
                    max_support_voxels=int(ed_shape_max_support_voxels),
                    max_attempts=int(ed_shape_max_attempts),
                    rms_clip=float(ed_shape_rms_clip),
                    protein_rejection=bool(ed_shape_protein_rejection) or bool(ed_shape_reject_fixed_atoms),
                    protein_margin=float(ed_shape_protein_margin),
                    normalize_to_reference_rms=False,
                    protein_atom_pos=reject_pos,
                    protein_atom_type=reject_type,
                    protein_atom_batch=reject_batch,
                )
                if self.enable_decoupled_pos_diffusion:
                    ed_state = self._sample_decoupled_from_clean(
                        clean_x=clean_shape,
                        t=init_t,
                        batch=batch,
                    )
                    random_state = self._sample_decoupled_from_clean(
                        clean_x=torch.zeros_like(clean_shape),
                        t=init_t,
                        batch=batch,
                    )
                else:
                    ed_state = self.pos_diffuser.sample_from_x0(clean_shape, init_t, batch)
                    random_state = self.pos_diffuser.sample_from_x0(torch.zeros_like(clean_shape), init_t, batch)
                x = (max(1.0 - rho, 0.0) ** 0.5) * random_state + (rho ** 0.5) * ed_state
            else:
                shape_noise = initialize_ed_shape_noise(
                    cctbx=cctbx,
                    density_center=density_center,
                    atom_counts=atom_counts,
                    batch=batch,
                    reference_noise=x,
                    grid_extent=float(self.grid_extent),
                    density_threshold=float(ed_shape_density_threshold),
                    density_power=float(ed_shape_density_power),
                    jitter_sigma=float(ed_shape_jitter_sigma),
                    min_atom_distance=float(ed_shape_min_atom_distance),
                    max_support_voxels=int(ed_shape_max_support_voxels),
                    max_attempts=int(ed_shape_max_attempts),
                    rms_clip=float(ed_shape_rms_clip),
                    protein_rejection=bool(ed_shape_protein_rejection) or bool(ed_shape_reject_fixed_atoms),
                    protein_margin=float(ed_shape_protein_margin),
                    normalize_to_reference_rms=True,
                    protein_atom_pos=reject_pos,
                    protein_atom_type=reject_type,
                    protein_atom_batch=reject_batch,
                )
                x = (max(1.0 - rho, 0.0) ** 0.5) * x + (rho ** 0.5) * shape_noise

        def _restore_renoise_rigid_center_state(
            *,
            state_x: torch.Tensor,
        ) -> torch.Tensor:
            nonlocal renoise_rigid_state_anchor, renoise_rigid_state_initialized
            if renoise_rigid_state_mode != "center_state":
                return state_x
            if not renoise_rigid_state_initialized:
                current_center = self._graph_mean(state_x, batch, num_graphs)
                renoise_rigid_state_anchor = (
                    current_center - renoise_rigid_state_delta
                )
                renoise_rigid_state_initialized = True
            return self._replace_graph_center(
                state_x=state_x,
                graph_center=(
                    renoise_rigid_state_anchor + renoise_rigid_state_delta
                ),
                batch=batch,
            )

        def _apply_graph_rigid_delta(
            *,
            state_x: torch.Tensor,
            graph_delta: torch.Tensor,
        ) -> torch.Tensor:
            nonlocal renoise_rigid_offset, renoise_rigid_state_delta
            state_x, offset_delta, state_delta = self._apply_renoise_rigid_delta(
                state_x=state_x,
                graph_delta=graph_delta,
                batch=batch,
                state_mode=renoise_rigid_state_mode,
            )
            renoise_rigid_offset = renoise_rigid_offset + offset_delta
            renoise_rigid_state_delta = renoise_rigid_state_delta + state_delta
            return state_x

        def _apply_atom_rigid_guidance(
            *,
            state_x: torch.Tensor,
            state_h: torch.Tensor,
            iterations: int,
            allow_rotation: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal renoise_rigid_state_rotation_deg
            total_rotation = torch.eye(
                3,
                device=state_x.device,
                dtype=state_x.dtype,
            ).unsqueeze(0).repeat(num_graphs, 1, 1)
            for _ in range(max(int(iterations), 0)):
                atom_delta = compute_protein_atom_rigid_delta(
                    x_abs=state_x + _current_density_center()[batch],
                    ligand_atom_types=state_h.to(dtype=torch.long),
                    batch=batch,
                    protein_atom_pos=rigid_guidance_protein_atom_pos_prepared,
                    protein_atom_types=protein_atom_type_prepared,
                    protein_atom_batch=protein_atom_batch_prepared,
                    margin=float(renoise_rigid_atom_clash_margin),
                    max_step=(
                        float(renoise_rigid_max_step)
                        * float(renoise_rigid_atom_clash_strength)
                    ),
                    direction_count=int(renoise_rigid_atom_direction_count),
                    worst_weight=float(renoise_rigid_atom_worst_weight),
                )
                translation_changed = bool(
                    (atom_delta.norm(dim=-1) > 1.0e-8).any()
                )
                if translation_changed:
                    state_x = _apply_graph_rigid_delta(
                        state_x=state_x,
                        graph_delta=atom_delta,
                    )

                rotation_changed = False
                rotation_graph_mask = (
                    renoise_rigid_state_delta.norm(dim=-1)
                    >= float(renoise_rigid_state_rotation_min_translation)
                )
                if (
                    bool(allow_rotation)
                    and float(renoise_rigid_state_max_rotation_deg) > 0.0
                    and bool(rotation_graph_mask.any())
                ):
                    current_center = _current_density_center()
                    rotated_x_abs, rotation_deg, step_rotation = (
                        apply_protein_atom_rigid_rotation_step(
                            x_abs=state_x + current_center[batch],
                            ligand_atom_types=state_h.to(dtype=torch.long),
                            batch=batch,
                            protein_atom_pos=(
                                rigid_guidance_protein_atom_pos_prepared
                            ),
                            protein_atom_types=protein_atom_type_prepared,
                            protein_atom_batch=protein_atom_batch_prepared,
                            margin=float(renoise_rigid_atom_clash_margin),
                            max_rotation_deg=float(
                                renoise_rigid_state_max_rotation_deg
                            ),
                            worst_weight=float(
                                renoise_rigid_atom_worst_weight
                            ),
                        )
                    )
                    rotation_deg = (
                        rotation_deg
                        * rotation_graph_mask.to(dtype=rotation_deg.dtype)
                    )
                    rotation_changed = bool(
                        (rotation_deg.abs() > 1.0e-8).any()
                    )
                    if rotation_changed:
                        rotated_state_x = (
                            rotated_x_abs - current_center[batch]
                        )
                        state_x = torch.where(
                            rotation_graph_mask[batch].unsqueeze(-1),
                            rotated_state_x,
                            state_x,
                        )
                        identity = torch.eye(
                            3,
                            device=state_x.device,
                            dtype=state_x.dtype,
                        ).unsqueeze(0).repeat(num_graphs, 1, 1)
                        step_rotation = torch.where(
                            rotation_graph_mask.view(-1, 1, 1),
                            step_rotation,
                            identity,
                        )
                        total_rotation = torch.bmm(
                            step_rotation,
                            total_rotation,
                        )
                        renoise_rigid_state_rotation_deg = (
                            renoise_rigid_state_rotation_deg
                            + rotation_deg.abs() * (180.0 / torch.pi)
                        )
                if not translation_changed and not rotation_changed:
                    break
            return state_x, total_rotation

        _apply_oracle_discrete_init()
        _apply_v119_reference_inpaint_init()
        _apply_ed_shape_init()

        if v119_restore_fixed:
            x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
            h = h.to(dtype=torch.long) if h is not None else h
            e = e.to(dtype=torch.long) if e is not None else e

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
                protein_atom_pos=protein_atom_pos_prepared,
                protein_atom_type=protein_atom_type_prepared,
                protein_atom_batch=protein_atom_batch_prepared,
                motif_cond=motif_cond_prepared,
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

            node_logits, edge_logits = _force_oracle_discrete_logits(
                node_logits=node_logits,
                edge_logits=edge_logits,
            )
            if use_pocket_guidance and pocket_fields is not None and step <= int(pocket_guidance_start_t):
                sample_center = _current_density_center()
                pred_x0_abs = pred_x0 + sample_center[batch]
                guided_x0_abs = apply_pocket_guidance(
                    x_abs=pred_x0_abs,
                    batch=batch,
                    fields=pocket_fields,
                    grid_extent=float(self.grid_extent),
                    clash_strength=float(pocket_clash_strength),
                    contact_strength=float(pocket_contact_strength),
                    boundary_strength=float(pocket_boundary_strength),
                )
                guided_x0 = guided_x0_abs - sample_center[batch]
                pred_x0 = self._blend_decoupled_guidance(
                    base_x=pred_x0,
                    guided_x=guided_x0,
                    t=t,
                    batch=batch,
                )
            if use_clashsafe_guidance and pocket_fields is not None and ligand_fields is not None and step <= int(pocket_guidance_start_t):
                sample_center = _current_density_center()
                pred_x0_abs = pred_x0 + sample_center[batch]
                guided_x0_abs = apply_clashsafe_guidance(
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
                guided_x0 = guided_x0_abs - sample_center[batch]
                pred_x0 = self._blend_decoupled_guidance(
                    base_x=pred_x0,
                    guided_x=guided_x0,
                    t=t,
                    batch=batch,
                )
            if use_atom_clash_projection and step <= int(pocket_guidance_start_t):
                pred_atom_types_for_clash = node_logits.argmax(dim=-1).to(dtype=torch.long)
                sample_center = _current_density_center()
                pred_x0_abs = pred_x0 + sample_center[batch]
                guided_x0_abs = apply_protein_atom_clash_projection(
                    x_abs=pred_x0_abs,
                    ligand_atom_types=pred_atom_types_for_clash,
                    batch=batch,
                    # Match the coordinate frame used by renoise rigid atom
                    # guidance and exported ligand-centered samples.  The
                    # grid-centered protein_atom_pos_prepared is for density/
                    # model conditioning and is not comparable to
                    # clean_x + sample_center here.
                    protein_atom_pos=rigid_guidance_protein_atom_pos_prepared,
                    protein_atom_types=protein_atom_type_prepared,
                    protein_atom_batch=protein_atom_batch_prepared,
                    margin=float(atom_clash_margin),
                    strength=float(atom_clash_strength),
                    max_step=float(atom_clash_max_step),
                    edge_index=edge_index_complete,
                    edge_probs=F.softmax(edge_logits, dim=-1) if edge_logits.numel() else None,
                    bond_preserve_strength=float(atom_clash_bond_preserve_strength),
                    bond_preserve_min_prob=float(atom_clash_bond_preserve_min_prob),
                    bond_preserve_rounds=int(atom_clash_bond_preserve_rounds),
                    fragment_rigid_strength=float(atom_clash_fragment_rigid_strength),
                    fragment_rigid_min_prob=float(atom_clash_fragment_rigid_min_prob),
                    fragment_rigid_mode=str(atom_clash_fragment_rigid_mode),
                    fragment_rigid_max_size=int(atom_clash_fragment_rigid_max_size),
                    fragment_rigid_min_active_fraction=float(atom_clash_fragment_rigid_min_active_fraction),
                    post_rigid_bond_preserve_strength=float(atom_clash_post_rigid_bond_preserve_strength),
                    post_rigid_bond_preserve_min_prob=float(atom_clash_post_rigid_bond_preserve_min_prob),
                    post_rigid_bond_preserve_rounds=int(atom_clash_post_rigid_bond_preserve_rounds),
                )
                guided_x0 = guided_x0_abs - sample_center[batch]
                pred_x0 = self._blend_decoupled_guidance(
                    base_x=pred_x0,
                    guided_x=guided_x0,
                    t=t,
                    batch=batch,
                )
            apply_renoise_rigid_search_this_step = (
                step <= int(renoise_rigid_guidance_start_t)
                and (bool(renoise_rigid_apply_final) or not is_last_step)
            )
            restore_renoise_rigid_state_this_step = (
                use_renoise_rigid_guidance
                and renoise_rigid_state_mode == "center_state"
                and step <= int(renoise_rigid_guidance_start_t)
                and (
                    renoise_rigid_state_initialized
                    or apply_renoise_rigid_search_this_step
                )
            )
            if restore_renoise_rigid_state_this_step:
                pred_x0 = _restore_renoise_rigid_center_state(
                    state_x=pred_x0,
                )
            if (
                use_renoise_rigid_field_guidance
                and apply_renoise_rigid_search_this_step
            ):
                sample_center = _current_density_center()
                pred_x0_abs = pred_x0 + sample_center[batch]
                delta = pred_x0.new_zeros((num_graphs, 3))
                if pocket_fields is not None:
                    delta = delta + compute_clashsafe_rigid_delta(
                        x_abs=pred_x0_abs,
                        batch=batch,
                        protein_fields=pocket_fields,
                        ligand_fields=ligand_fields,
                        grid_extent=float(self.grid_extent),
                        ligand_strength=float(renoise_rigid_ligand_strength),
                        clash_strength=float(renoise_rigid_clash_strength),
                        boundary_strength=float(renoise_rigid_boundary_strength),
                        max_step=float(renoise_rigid_max_step),
                        tail_density_threshold=float(renoise_rigid_tail_density_threshold),
                    )
                if float(renoise_rigid_max_step) > 0.0:
                    delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
                    delta = delta * torch.minimum(
                        torch.ones_like(delta_norm),
                        torch.full_like(delta_norm, float(renoise_rigid_max_step)) / delta_norm,
                    )
                pred_x0 = _apply_graph_rigid_delta(
                    state_x=pred_x0,
                    graph_delta=delta,
                )

            if v119_restore_fixed:
                pred_x0, _, _ = _restore_v119_state(
                    state_x=pred_x0,
                    state_h=None,
                    state_e=None,
                )
                node_logits, edge_logits = _restore_v119_logits(
                    node_logits=node_logits,
                    edge_logits=edge_logits,
                )

            if bool(molecule_prior_guidance) and step <= int(molecule_prior_start_t):
                node_logits = node_logits + atom_composition_prior_scores(
                    node_logits=node_logits,
                    ptr=ptr,
                    strength=float(molecule_prior_atom_composition_strength),
                )
            if float(edge_distance_prior_strength) > 0.0 and edge_index_complete.numel():
                pred_atom_types = node_logits.argmax(dim=-1).to(dtype=torch.long)
                dist_scores = edge_distance_prior_scores(
                    x=pred_x0,
                    atom_types=pred_atom_types,
                    edge_index=edge_index_complete,
                )
                edge_logits = edge_logits + float(edge_distance_prior_strength) * dist_scores
            if use_learned_chemistry_prior and edge_index_complete.numel() and step <= int(learned_chemistry_prior_start_t):
                pred_atom_types = node_logits.argmax(dim=-1).to(dtype=torch.long)
                learned_prior_scores = learned_chemistry_prior_scores(
                    x=pred_x0,
                    edge_index=edge_index_complete,
                    edge_logits=edge_logits,
                    atom_types=pred_atom_types,
                    prior=learned_chemistry_prior,
                    min_pair_count=int(learned_chemistry_prior_min_pair_count),
                )
                edge_logits = edge_logits + float(learned_chemistry_prior_strength) * learned_prior_scores
            if self.sample_step_mode == "renoise_clean" and edge_index_complete.numel() and step <= int(stepwise_repair_start_t):
                # Suppress edges that would close a 3-cycle before discrete repair runs.
                triangle_scores = edge_triangle_prior_scores(
                    edge_index=edge_index_complete,
                    edge_logits=edge_logits,
                    ptr=ptr,
                )
                edge_logits = edge_logits + 1.25 * triangle_scores
            if bool(molecule_prior_guidance) and edge_index_complete.numel() and step <= int(molecule_prior_start_t):
                pred_atom_types = node_logits.argmax(dim=-1).to(dtype=torch.long)
                mol_prior_scores = molecule_prior_guidance_scores(
                    edge_index=edge_index_complete,
                    edge_logits=edge_logits,
                    atom_types=pred_atom_types,
                    ptr=ptr,
                    valence_strength=float(molecule_prior_valence_strength),
                    ring_strength=float(molecule_prior_ring_strength),
                    bridge_strength=float(molecule_prior_bridge_strength),
                    bond_budget_strength=float(molecule_prior_bond_budget_strength),
                    bond_budget_ring_scale=float(molecule_prior_bond_budget_ring_scale),
                    bond_budget_ring_bias=float(molecule_prior_bond_budget_ring_bias),
                    bond_budget_ring_min=float(molecule_prior_bond_budget_ring_min),
                    bond_budget_ring_max=float(molecule_prior_bond_budget_ring_max),
                    aromatic_strength=float(molecule_prior_aromatic_strength),
                    aromatic_target_fraction=float(molecule_prior_aromatic_target_fraction),
                )
                edge_logits = edge_logits + mol_prior_scores
            if v119_restore_fixed:
                node_logits, edge_logits = _restore_v119_logits(
                    node_logits=node_logits,
                    edge_logits=edge_logits,
                )
            node_logits, edge_logits = _force_oracle_discrete_logits(
                node_logits=node_logits,
                edge_logits=edge_logits,
            )
            edge_logits_last = edge_logits

            clean_h_pred = node_logits.argmax(dim=-1).to(dtype=torch.long)
            if edge_index_complete.numel():
                if final_discrete_argmax:
                    clean_e_pred = edge_logits.argmax(dim=-1).to(dtype=torch.long)
                else:
                    clean_e_pred = log_sample_categorical(F.log_softmax(edge_logits, dim=-1))
            else:
                clean_e_pred = e
            if v119_restore_fixed:
                pred_x0, clean_h_pred, clean_e_pred = _restore_v119_state(
                    state_x=pred_x0,
                    state_h=clean_h_pred,
                    state_e=clean_e_pred,
                )
                clean_h_pred = clean_h_pred.to(dtype=torch.long)
                clean_e_pred = clean_e_pred.to(dtype=torch.long)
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
                active_min_ring_size = (
                    int(stepwise_repair_min_ring_size)
                    if step <= int(stepwise_repair_min_ring_start_t)
                    else 0
                )
                clean_x, clean_h, clean_e, repair_diag = self._repair_predicted_clean_state(
                    pred_x0=pred_x0,
                    node_logits=node_logits,
                    edge_logits=edge_logits,
                    edge_index_complete=edge_index_complete,
                    ptr=ptr,
                    final_discrete_argmax=final_discrete_argmax,
                    min_ring_size=int(active_min_ring_size),
                    max_small_cycle_breaks=int(stepwise_repair_max_small_cycle_breaks),
                    max_ring_size=int(stepwise_repair_max_ring_size),
                    sample_proj_steps=int(stepwise_repair_proj_steps),
                    sample_proj_strength=float(stepwise_repair_proj_strength),
                    ring_aware_projection=bool(stepwise_repair_ring_aware),
                    adaptive_short_bond_projection=bool(stepwise_repair_adaptive_extra_proj),
                    adaptive_extra_steps=int(stepwise_repair_extra_proj_steps),
                    adaptive_extra_start_t=int(stepwise_repair_extra_proj_start_t),
                    adaptive_short_bond_trigger=float(stepwise_repair_short_bond_trigger),
                    adaptive_short_bond_target=float(stepwise_repair_short_bond_target),
                    long_bond_projection=bool(stepwise_repair_long_bond_proj),
                    long_bond_steps=int(stepwise_repair_long_bond_steps),
                    long_bond_start_t=int(stepwise_repair_long_bond_start_t),
                    long_bond_strength=float(stepwise_repair_long_bond_strength),
                    long_bond_trigger=float(stepwise_repair_long_bond_trigger),
                    long_bond_target=float(stepwise_repair_long_bond_target),
                    angle_outlier_projection=bool(stepwise_repair_angle_outlier_proj),
                    angle_outlier_extra_steps=int(stepwise_repair_angle_outlier_steps),
                    angle_outlier_start_t=int(stepwise_repair_angle_outlier_start_t),
                    angle_outlier_strength=float(stepwise_repair_angle_outlier_strength),
                    angle_outlier_threshold_deg=float(stepwise_repair_angle_outlier_threshold_deg),
                    protein_clearance_gate=bool(stepwise_repair_protein_clearance_gate),
                    protein_clearance_tolerance=float(stepwise_repair_clearance_tolerance),
                    protein_clearance_margin=float(atom_clash_margin),
                    protein_clearance_max_atoms=int(stepwise_repair_clearance_max_atoms),
                    protein_clearance_radius=float(stepwise_repair_clearance_radius),
                    pose_preserving_angle_repair=bool(stepwise_repair_pose_preserving_angle),
                    pose_max_center_shift=float(stepwise_repair_pose_max_center_shift),
                    pose_max_kabsch_rmsd=float(stepwise_repair_pose_max_kabsch_rmsd),
                    pose_bond_ratio_tolerance=float(stepwise_repair_pose_bond_ratio_tolerance),
                    batch_index=batch,
                    sample_center=_current_density_center(),
                    # The repair gate evaluates clean_x + sample_center, so it
                    # must compare against ligand-centered protein coordinates.
                    # protein_atom_pos_prepared is grid/density-centered and
                    # makes the gate effectively meaningless here.
                    protein_atom_pos=rigid_guidance_protein_atom_pos_prepared,
                    protein_atom_type=protein_atom_type_prepared,
                    protein_atom_batch=protein_atom_batch_prepared,
                    current_t=t,
                )
                if v119_restore_fixed:
                    clean_x, clean_h, clean_e = _restore_v119_state(
                        state_x=clean_x,
                        state_h=clean_h,
                        state_e=clean_e,
                    )
                    clean_h = clean_h.to(dtype=torch.long)
                    clean_e = clean_e.to(dtype=torch.long)
                repair_diag = dict(repair_diag)
                repair_diag["step"] = float(step)
                repair_diag["next_step"] = float(next_step)
                if use_post_repair_atom_clash_projection and step <= int(post_repair_atom_clash_start_t):
                    sample_center = _current_density_center()
                    clean_x_abs = clean_x + sample_center[batch]
                    post_repair_protein_atom_pos = (
                        rigid_guidance_protein_atom_pos_prepared
                        if bool(post_repair_atom_clash_accept_gate)
                        else protein_atom_pos_prepared
                    )
                    guided_clean_x_abs = apply_protein_atom_clash_projection(
                        x_abs=clean_x_abs,
                        ligand_atom_types=clean_h,
                        batch=batch,
                        protein_atom_pos=post_repair_protein_atom_pos,
                        protein_atom_types=protein_atom_type_prepared,
                        protein_atom_batch=protein_atom_batch_prepared,
                        margin=float(atom_clash_margin),
                        strength=float(post_repair_atom_clash_strength),
                        max_step=float(post_repair_atom_clash_max_step),
                        edge_index=edge_index_complete,
                        edge_probs=F.one_hot(clean_e, num_classes=self.bond_dim).to(dtype=clean_x_abs.dtype) if clean_e.numel() else None,
                        bond_preserve_strength=0.0,
                        bond_preserve_min_prob=float(atom_clash_bond_preserve_min_prob),
                        bond_preserve_rounds=0,
                        fragment_rigid_strength=0.0,
                        fragment_rigid_min_prob=float(atom_clash_fragment_rigid_min_prob),
                        fragment_rigid_mode=str(atom_clash_fragment_rigid_mode),
                        fragment_rigid_max_size=int(atom_clash_fragment_rigid_max_size),
                        fragment_rigid_min_active_fraction=float(atom_clash_fragment_rigid_min_active_fraction),
                        post_rigid_bond_preserve_strength=0.0,
                        post_rigid_bond_preserve_min_prob=float(atom_clash_post_rigid_bond_preserve_min_prob),
                        post_rigid_bond_preserve_rounds=0,
                    )
                    guided_clean_x = guided_clean_x_abs - sample_center[batch]
                    candidate_clean_x = self._blend_decoupled_guidance(
                        base_x=clean_x,
                        guided_x=guided_clean_x,
                        t=t,
                        batch=batch,
                    )
                    if bool(post_repair_atom_clash_accept_gate):
                        clean_x, post_gate_diag = self._accept_post_repair_atom_clash_candidate(
                            base_x=clean_x,
                            candidate_x=candidate_clean_x,
                            clean_h=clean_h,
                            clean_e=clean_e,
                            edge_index_complete=edge_index_complete,
                            ptr=ptr,
                            batch_index=batch,
                            sample_center=sample_center,
                            protein_atom_pos=rigid_guidance_protein_atom_pos_prepared,
                            protein_atom_type=protein_atom_type_prepared,
                            protein_atom_batch=protein_atom_batch_prepared,
                            atom_clash_margin=float(atom_clash_margin),
                            protein_tolerance=float(post_repair_accept_protein_tol),
                            bond_ratio_tolerance=float(post_repair_accept_bond_ratio_tol),
                            max_bond_ratio_tolerance=float(post_repair_accept_max_bond_ratio_tol),
                            nonbonded_clash_tolerance=float(post_repair_accept_nonbonded_clash_tol),
                            max_center_shift=float(post_repair_accept_max_center_shift),
                            max_kabsch_rmsd=float(post_repair_accept_max_kabsch_rmsd),
                        )
                        repair_diag.update(post_gate_diag)
                    else:
                        clean_x = candidate_clean_x
                    if v119_restore_fixed:
                        clean_x, clean_h, clean_e = _restore_v119_state(
                            state_x=clean_x,
                            state_h=clean_h,
                            state_e=clean_e,
                        )
                        clean_h = clean_h.to(dtype=torch.long)
                        clean_e = clean_e.to(dtype=torch.long)
                stepwise_repair_stats.append(repair_diag)
                rigid_transport_base_clean_x = None
                rigid_transport_rotation = None
                if (
                    use_renoise_rigid_atom_guidance
                    and apply_renoise_rigid_search_this_step
                ):
                    if (
                        renoise_rigid_state_transport_mode
                        == "rigid_transport"
                    ):
                        rigid_transport_base_clean_x = clean_x
                    clean_x, rigid_transport_rotation = (
                        _apply_atom_rigid_guidance(
                            state_x=clean_x,
                            state_h=clean_h,
                            iterations=(
                                int(renoise_rigid_atom_final_iterations)
                                if is_last_step
                                else 1
                            ),
                            allow_rotation=(
                                step
                                <= int(renoise_rigid_state_rotation_start_t)
                            ),
                        )
                    )
                    if v119_restore_fixed:
                        clean_x, clean_h, clean_e = _restore_v119_state(
                            state_x=clean_x,
                            state_h=clean_h,
                            state_e=clean_e,
                        )
                        clean_h = clean_h.to(dtype=torch.long)
                        clean_e = clean_e.to(dtype=torch.long)
                if is_last_step:
                    x = clean_x
                    h = clean_h
                    e = clean_e
                    continue
                renoise_clean_x = (
                    rigid_transport_base_clean_x
                    if rigid_transport_base_clean_x is not None
                    else clean_x
                )
                x, h, e = self._renoise_clean_state_to_timestep(
                    clean_x=renoise_clean_x,
                    clean_h=clean_h,
                    clean_e=clean_e,
                    next_t=t_next,
                    batch=batch,
                    edge_batch=edge_batch,
                )
                if rigid_transport_base_clean_x is not None:
                    if rigid_transport_rotation is None:
                        raise RuntimeError(
                            "Missing rigid rotation for next-state transport"
                        )
                    x = self._transport_decoupled_rigid_next_state(
                        base_next_x=x,
                        base_clean_x=rigid_transport_base_clean_x,
                        guided_clean_x=clean_x,
                        next_t=t_next,
                        batch=batch,
                        rotation_matrices=rigid_transport_rotation,
                    )
                if self.enable_decoupled_pos_diffusion:
                    x = self._stabilize_decoupled_positions(
                        x=x,
                        batch=batch,
                        num_graphs=num_graphs,
                        max_radius=max_radius,
                    )
                else:
                    if project_center and num_graphs > 0:
                        sums = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
                        sums.index_add_(0, batch, x)
                        denom = torch.bincount(batch, minlength=num_graphs).to(device=device, dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)
                        x = x - (sums / denom)[batch]
                    if max_radius is not None:
                        r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        x = x * torch.minimum(torch.ones_like(r), float(max_radius) / r)
                if v119_restore_fixed:
                    x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
                    h = h.to(dtype=torch.long)
                    e = e.to(dtype=torch.long)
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
                        e = log_sample_categorical(F.log_softmax(edge_logits, dim=-1))
                if v119_restore_fixed:
                    x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
                    h = h.to(dtype=torch.long)
                    e = e.to(dtype=torch.long)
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
                        clean_e = log_sample_categorical(F.log_softmax(edge_logits, dim=-1))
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
                if self.enable_decoupled_pos_diffusion:
                    x = self._stabilize_decoupled_positions(
                        x=x,
                        batch=batch,
                        num_graphs=num_graphs,
                        max_radius=max_radius,
                    )
                else:
                    if project_center and num_graphs > 0:
                        sums = torch.zeros((num_graphs, 3), device=device, dtype=x.dtype)
                        sums.index_add_(0, batch, x)
                        denom = torch.bincount(batch, minlength=num_graphs).to(device=device, dtype=x.dtype).clamp_min(1.0).unsqueeze(-1)
                        x = x - (sums / denom)[batch]
                    if max_radius is not None:
                        r = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        x = x * torch.minimum(torch.ones_like(r), float(max_radius) / r)
                if v119_restore_fixed:
                    x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
                    h = h.to(dtype=torch.long)
                    e = e.to(dtype=torch.long)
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

            if self.enable_decoupled_pos_diffusion:
                x = self._stabilize_decoupled_positions(
                    x=x,
                    batch=batch,
                    num_graphs=num_graphs,
                    max_radius=max_radius,
                )
            else:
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
            if v119_restore_fixed:
                x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
                h = h.to(dtype=torch.long)
                e = e.to(dtype=torch.long)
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
        if v119_restore_fixed:
            x, h, e = _restore_v119_state(state_x=x, state_h=h, state_e=e)
            h = h.to(dtype=torch.long)
            e = e.to(dtype=torch.long)
            if edge_logits_last is not None and edge_logits_last.numel():
                _, edge_logits_last = _restore_v119_logits(
                    node_logits=torch.zeros((h.numel(), self.node_dim), device=device, dtype=x.dtype),
                    edge_logits=edge_logits_last,
                )
        if oracle_reference_h_prepared is not None:
            h = oracle_reference_h_prepared.to(device=h.device, dtype=h.dtype)
        if oracle_reference_edge_type_prepared is not None:
            e = oracle_reference_edge_type_prepared.to(device=e.device, dtype=e.dtype)
            if edge_logits_last is not None and edge_logits_last.numel():
                edge_logits_last = torch.full_like(edge_logits_last, -30.0)
                edge_logits_last.scatter_(
                    1,
                    oracle_reference_edge_type_prepared.to(
                        device=edge_logits_last.device,
                        dtype=torch.long,
                    ).view(-1, 1),
                    30.0,
                )
        renoise_rigid_state_output_delta = torch.zeros_like(
            renoise_rigid_state_delta
        )
        if (
            renoise_rigid_state_mode == "center_state"
            and renoise_rigid_state_initialized
        ):
            renoise_rigid_state_output_delta = (
                self._graph_mean(x, batch, num_graphs)
                - renoise_rigid_state_anchor
            )

        return {
            "x": x + _current_density_center()[batch],
            "h": h,
            "edge_index": edge_index_complete,
            "edge_type": e,
            "edge_probs": F.softmax(edge_logits_last, dim=-1) if edge_logits_last.numel() else torch.zeros((0, self.bond_dim), device=device),
            "renoise_rigid_offset": renoise_rigid_offset.detach(),
            "renoise_rigid_state_delta": renoise_rigid_state_delta.detach(),
            "renoise_rigid_state_output_delta": (
                renoise_rigid_state_output_delta.detach()
            ),
            "renoise_rigid_state_rotation_deg": (
                renoise_rigid_state_rotation_deg.detach()
            ),
            "ptr": ptr,
            "raw_snapshots": raw_snapshots,
            "clean_snapshots": clean_snapshots,
            "stepwise_repair_stats": stepwise_repair_stats,
            "v119_masked_fragment_generation": torch.tensor(
                float(v119_restore_fixed),
                device=device,
            ),
            "v119_inpaint_init_reference": torch.tensor(
                float(bool(v119_inpaint_init_reference)),
                device=device,
            ),
            "v119_inpaint_initial_step": torch.tensor(
                float(initial_step_value),
                device=device,
            ),
        }
