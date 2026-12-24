from __future__ import annotations

import torch
import torch.nn.functional as F


COVALENT_RADII = torch.tensor([0.76, 0.71, 0.66, 0.57, 1.07, 1.05, 1.02, 1.20], dtype=torch.float32)
BOND_LENGTH_SCALE = torch.tensor([1.00, 1.00, 0.92, 0.85, 0.93], dtype=torch.float32)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_zeros(())
    if weights is None:
        return values.mean()
    weights = weights.to(device=values.device, dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def _bond_reference_lengths(
    atom_types_u: torch.Tensor,
    atom_types_v: torch.Tensor,
    bond_types: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    radii = COVALENT_RADII.to(device=device)
    scales = BOND_LENGTH_SCALE.to(device=device)
    base = radii[atom_types_u] + radii[atom_types_v]
    return base * scales[bond_types.clamp(min=0, max=scales.numel() - 1)]


def min_distance_window_loss(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_batch: torch.Tensor | None = None,
    graph_weights: torch.Tensor | None = None,
    min_scale: float = 0.8,
) -> torch.Tensor:
    mask = edge_type <= 0
    if not mask.any():
        return x.new_zeros(())

    u = edge_index[0, mask]
    v = edge_index[1, mask]
    radii = COVALENT_RADII.to(device=x.device)
    ref = (radii[atom_types[u]] + radii[atom_types[v]]) * float(min_scale)
    dist = torch.norm(x[u] - x[v], dim=-1).clamp_min(1e-6)
    overlap = F.relu(ref - dist)
    values = (overlap / ref.clamp_min(1e-6)).pow(2)

    weights = None
    if graph_weights is not None and edge_batch is not None:
        weights = graph_weights[edge_batch[mask]]
    return _weighted_mean(values, weights)


def _build_neighbors(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> list[list[int]]:
    neighbors = [[] for _ in range(int(num_nodes))]
    if edge_index.numel() == 0:
        return neighbors
    for idx in range(int(edge_type.numel())):
        if int(edge_type[idx].item()) <= 0:
            continue
        u = int(edge_index[0, idx].item())
        v = int(edge_index[1, idx].item())
        neighbors[u].append(v)
        neighbors[v].append(u)
    return neighbors


def _ideal_angle_deg(degree: int) -> float | None:
    if degree <= 1:
        return None
    if degree == 2:
        return 180.0
    if degree == 3:
        return 120.0
    return 109.5


def project_to_chemical_geometry(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    num_steps: int = 1,
    step_strength: float = 0.15,
    min_dist_scale: float = 0.8,
) -> torch.Tensor:
    if x.numel() == 0 or edge_index.numel() == 0 or int(num_steps) <= 0 or float(step_strength) <= 0:
        return x

    out = x
    radii = COVALENT_RADII.to(device=x.device)
    neighbors = _build_neighbors(num_nodes=out.size(0), edge_index=edge_index, edge_type=edge_type)
    angle_strength = 0.5 * float(step_strength)
    torsion_strength = 0.35 * float(step_strength)

    for _ in range(int(num_steps)):
        delta = torch.zeros_like(out)
        u = edge_index[0]
        v = edge_index[1]
        diff = out[v] - out[u]
        dist = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-6)
        direction = diff / dist

        bonded = edge_type > 0
        if bonded.any():
            ref = _bond_reference_lengths(
                atom_types[u[bonded]],
                atom_types[v[bonded]],
                edge_type[bonded].to(dtype=torch.long),
                device=out.device,
            )
            err = (dist[bonded, 0] - ref).unsqueeze(-1)
            step = 0.5 * float(step_strength) * err * direction[bonded]
            delta.index_add_(0, u[bonded], step)
            delta.index_add_(0, v[bonded], -step)

        nonbonded = ~bonded
        if nonbonded.any():
            ref = (radii[atom_types[u[nonbonded]]] + radii[atom_types[v[nonbonded]]]) * float(min_dist_scale)
            overlap = F.relu(ref - dist[nonbonded, 0]).unsqueeze(-1)
            step = 0.5 * float(step_strength) * overlap * direction[nonbonded]
            delta.index_add_(0, u[nonbonded], -step)
            delta.index_add_(0, v[nonbonded], step)

        if angle_strength > 0:
            for center, nbrs in enumerate(neighbors):
                ideal_deg = _ideal_angle_deg(len(nbrs))
                if ideal_deg is None or len(nbrs) < 2:
                    continue
                target_cos = torch.cos(out.new_tensor(ideal_deg * torch.pi / 180.0))
                for idx_a in range(len(nbrs) - 1):
                    for idx_c in range(idx_a + 1, len(nbrs)):
                        a = nbrs[idx_a]
                        c = nbrs[idx_c]
                        vec_a = out[a] - out[center]
                        vec_c = out[c] - out[center]
                        norm_a = vec_a.norm().clamp_min(1e-6)
                        norm_c = vec_c.norm().clamp_min(1e-6)
                        dir_a = vec_a / norm_a
                        dir_c = vec_c / norm_c
                        cos_now = torch.clamp((dir_a * dir_c).sum(), min=-1.0, max=1.0)
                        err = cos_now - target_cos
                        tan_a = dir_c - cos_now * dir_a
                        tan_c = dir_a - cos_now * dir_c
                        tan_a = tan_a / tan_a.norm().clamp_min(1e-6)
                        tan_c = tan_c / tan_c.norm().clamp_min(1e-6)
                        step_a = -angle_strength * err * tan_a * norm_a
                        step_c = -angle_strength * err * tan_c * norm_c
                        delta.index_add_(0, out.new_tensor([a], dtype=torch.long), step_a.unsqueeze(0))
                        delta.index_add_(0, out.new_tensor([c], dtype=torch.long), step_c.unsqueeze(0))
                        delta.index_add_(0, out.new_tensor([center], dtype=torch.long), -(step_a + step_c).unsqueeze(0))

        if torsion_strength > 0 and edge_index.numel() > 0:
            rigid_mask = edge_type > 1
            rigid_indices = rigid_mask.nonzero(as_tuple=False).view(-1)
            for idx in rigid_indices.tolist():
                j = int(edge_index[0, idx].item())
                k = int(edge_index[1, idx].item())
                left = [node for node in neighbors[j] if node != k]
                right = [node for node in neighbors[k] if node != j]
                if not left or not right:
                    continue
                for i in left:
                    for l in right:
                        if len({i, j, k, l}) < 4:
                            continue
                        plane_left = torch.cross(out[j] - out[i], out[k] - out[j], dim=0)
                        plane_right = torch.cross(out[k] - out[l], out[j] - out[k], dim=0)
                        plane_left = plane_left / plane_left.norm().clamp_min(1e-6)
                        plane_right = plane_right / plane_right.norm().clamp_min(1e-6)
                        dist_i = torch.dot(out[i] - out[j], plane_right)
                        dist_l = torch.dot(out[l] - out[k], plane_left)
                        step_i = -torsion_strength * dist_i * plane_right
                        step_l = -torsion_strength * dist_l * plane_left
                        delta.index_add_(0, out.new_tensor([i], dtype=torch.long), step_i.unsqueeze(0))
                        delta.index_add_(0, out.new_tensor([l], dtype=torch.long), step_l.unsqueeze(0))

        out = out + delta
        out = out - out.mean(dim=0, keepdim=True)

    return out
