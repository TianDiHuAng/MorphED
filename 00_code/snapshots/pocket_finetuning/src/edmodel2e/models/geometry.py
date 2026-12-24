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


def _cycle_edge_mask(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> torch.Tensor:
    mask = torch.zeros(edge_type.shape, device=edge_type.device, dtype=torch.bool)
    if num_nodes <= 2 or edge_index.numel() == 0:
        return mask

    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(int(num_nodes))]
    for edge_idx in range(int(edge_type.numel())):
        if int(edge_type[edge_idx].item()) <= 0:
            continue
        u = int(edge_index[0, edge_idx].item())
        v = int(edge_index[1, edge_idx].item())
        adjacency[u].append((v, edge_idx))
        adjacency[v].append((u, edge_idx))

    for edge_idx in range(int(edge_type.numel())):
        if int(edge_type[edge_idx].item()) <= 0:
            continue
        start = int(edge_index[0, edge_idx].item())
        goal = int(edge_index[1, edge_idx].item())
        queue = [start]
        seen = {start}
        found = False
        while queue and not found:
            node = queue.pop(0)
            for nxt, nxt_edge_idx in adjacency[node]:
                if nxt_edge_idx == edge_idx or nxt in seen:
                    continue
                if nxt == goal:
                    found = True
                    break
                seen.add(nxt)
                queue.append(nxt)
        mask[edge_idx] = found
    return mask


def _edge_lookup(edge_index: torch.Tensor) -> dict[tuple[int, int], int]:
    lookup: dict[tuple[int, int], int] = {}
    for edge_idx in range(int(edge_index.size(1))):
        u = int(edge_index[0, edge_idx].item())
        v = int(edge_index[1, edge_idx].item())
        lookup[(min(u, v), max(u, v))] = edge_idx
    return lookup


def bond_relative_lengths(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> torch.Tensor:
    bonded = edge_type > 0
    if not bool(bonded.any()):
        return x.new_zeros((0,))
    u = edge_index[0, bonded]
    v = edge_index[1, bonded]
    ref = _bond_reference_lengths(
        atom_types[u],
        atom_types[v],
        edge_type[bonded].to(dtype=torch.long),
        device=x.device,
    )
    dist = torch.norm(x[v] - x[u], dim=-1)
    return dist / ref.clamp_min(1.0e-6)


def project_short_bonds(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    num_steps: int = 2,
    step_strength: float = 0.15,
    trigger_ratio: float = 0.78,
    target_ratio: float = 0.82,
) -> tuple[torch.Tensor, dict[str, float]]:
    stats = {
        "adaptive_projection_activated": 0.0,
        "adaptive_short_edges": 0.0,
        "adaptive_min_bond_ratio_before": 1.0,
        "adaptive_min_bond_ratio_after": 1.0,
    }
    if (
        x.numel() == 0
        or edge_index.numel() == 0
        or int(num_steps) <= 0
        or float(step_strength) <= 0.0
    ):
        return x, stats

    bonded = edge_type > 0
    if not bool(bonded.any()):
        return x, stats

    out = x
    target_center = x.mean(dim=0, keepdim=True)
    rel_before = bond_relative_lengths(
        x=out,
        atom_types=atom_types,
        edge_index=edge_index,
        edge_type=edge_type,
    )
    min_before = float(rel_before.min().item())
    stats["adaptive_min_bond_ratio_before"] = min_before
    if min_before >= float(trigger_ratio):
        stats["adaptive_min_bond_ratio_after"] = min_before
        return out, stats

    stats["adaptive_projection_activated"] = 1.0
    u_bonded = edge_index[0, bonded]
    v_bonded = edge_index[1, bonded]
    type_bonded = edge_type[bonded].to(dtype=torch.long)
    ref = _bond_reference_lengths(
        atom_types[u_bonded],
        atom_types[v_bonded],
        type_bonded,
        device=x.device,
    )

    for _ in range(int(num_steps)):
        diff = out[v_bonded] - out[u_bonded]
        dist = torch.norm(diff, dim=-1).clamp_min(1.0e-6)
        rel = dist / ref.clamp_min(1.0e-6)
        short = rel < float(target_ratio)
        if not bool(short.any()):
            break
        stats["adaptive_short_edges"] = max(
            stats["adaptive_short_edges"],
            float(short.sum().item()),
        )
        direction = diff[short] / dist[short].unsqueeze(-1)
        target_dist = ref[short] * float(target_ratio)
        err = (dist[short] - target_dist).unsqueeze(-1)
        step = 0.5 * float(step_strength) * err * direction
        delta = torch.zeros_like(out)
        delta.index_add_(0, u_bonded[short], step)
        delta.index_add_(0, v_bonded[short], -step)
        out = out + delta
        out = out - out.mean(dim=0, keepdim=True) + target_center

    rel_after = bond_relative_lengths(
        x=out,
        atom_types=atom_types,
        edge_index=edge_index,
        edge_type=edge_type,
    )
    stats["adaptive_min_bond_ratio_after"] = float(rel_after.min().item())
    return out, stats


def project_long_bonds(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    num_steps: int = 1,
    step_strength: float = 0.10,
    trigger_ratio: float = 1.25,
    target_ratio: float = 1.22,
) -> tuple[torch.Tensor, dict[str, float]]:
    stats = {
        "long_bond_projection_activated": 0.0,
        "long_bond_corrected_edges": 0.0,
        "long_bond_max_ratio_before": 1.0,
        "long_bond_max_ratio_after": 1.0,
    }
    if (
        x.numel() == 0
        or edge_index.numel() == 0
        or int(num_steps) <= 0
        or float(step_strength) <= 0.0
    ):
        return x, stats

    bonded = edge_type > 0
    if not bool(bonded.any()):
        return x, stats

    rel_before = bond_relative_lengths(
        x=x,
        atom_types=atom_types,
        edge_index=edge_index,
        edge_type=edge_type,
    )
    max_before = float(rel_before.max().item())
    stats["long_bond_max_ratio_before"] = max_before
    if max_before <= float(trigger_ratio):
        stats["long_bond_max_ratio_after"] = max_before
        return x, stats

    cycle_edges = _cycle_edge_mask(
        num_nodes=int(x.size(0)),
        edge_index=edge_index,
        edge_type=edge_type,
    )
    eligible = bonded & ~cycle_edges
    if not bool(eligible.any()):
        stats["long_bond_max_ratio_after"] = max_before
        return x, stats

    out = x
    target_center = x.mean(dim=0, keepdim=True)
    u_bonded = edge_index[0, eligible]
    v_bonded = edge_index[1, eligible]
    type_bonded = edge_type[eligible].to(dtype=torch.long)
    ref = _bond_reference_lengths(
        atom_types[u_bonded],
        atom_types[v_bonded],
        type_bonded,
        device=x.device,
    )

    for _ in range(int(num_steps)):
        diff = out[v_bonded] - out[u_bonded]
        dist = torch.norm(diff, dim=-1).clamp_min(1.0e-6)
        rel = dist / ref.clamp_min(1.0e-6)
        long = rel > float(target_ratio)
        if not bool(long.any()):
            break
        stats["long_bond_projection_activated"] = 1.0
        stats["long_bond_corrected_edges"] = max(
            stats["long_bond_corrected_edges"],
            float(long.sum().item()),
        )
        direction = diff[long] / dist[long].unsqueeze(-1)
        target_dist = ref[long] * float(target_ratio)
        err = (dist[long] - target_dist).unsqueeze(-1)
        step = 0.5 * float(step_strength) * err * direction
        delta = torch.zeros_like(out)
        delta.index_add_(0, u_bonded[long], step)
        delta.index_add_(0, v_bonded[long], -step)
        out = out + delta
        out = out - out.mean(dim=0, keepdim=True) + target_center

    rel_after = bond_relative_lengths(
        x=out,
        atom_types=atom_types,
        edge_index=edge_index,
        edge_type=edge_type,
    )
    stats["long_bond_max_ratio_after"] = float(rel_after.max().item())
    return out, stats


def _ideal_angle_deg(degree: int) -> float | None:
    if degree <= 1:
        return None
    if degree == 2:
        return 180.0
    if degree == 3:
        return 120.0
    return 109.5


def project_angle_outliers(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    num_steps: int = 1,
    step_strength: float = 0.05,
    threshold_deg: float = 20.0,
    ring_aware: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    stats = {
        "angle_outlier_projection_activated": 0.0,
        "angle_outlier_corrected_angles": 0.0,
        "angle_outlier_max_error_deg": 0.0,
    }
    if (
        x.numel() == 0
        or edge_index.numel() == 0
        or int(num_steps) <= 0
        or float(step_strength) <= 0.0
    ):
        return x, stats

    out = x
    reference_x = x.detach().clone()
    target_center = x.mean(dim=0, keepdim=True)
    neighbors = _build_neighbors(num_nodes=out.size(0), edge_index=edge_index, edge_type=edge_type)
    cycle_mask = _cycle_edge_mask(
        num_nodes=int(out.size(0)),
        edge_index=edge_index,
        edge_type=edge_type,
    ) if bool(ring_aware) else torch.zeros_like(edge_type, dtype=torch.bool)
    edge_lookup = _edge_lookup(edge_index) if bool(ring_aware) else {}
    threshold_rad = max(float(threshold_deg), 0.0) * torch.pi / 180.0

    for _ in range(int(num_steps)):
        delta = torch.zeros_like(out)
        corrected_this_step = 0
        for center, nbrs in enumerate(neighbors):
            ideal_deg = _ideal_angle_deg(len(nbrs))
            if ideal_deg is None or len(nbrs) < 2:
                continue
            for idx_a in range(len(nbrs) - 1):
                for idx_c in range(idx_a + 1, len(nbrs)):
                    a = nbrs[idx_a]
                    c = nbrs[idx_c]
                    target_cos = torch.cos(out.new_tensor(ideal_deg * torch.pi / 180.0))
                    if bool(ring_aware):
                        edge_a = edge_lookup.get((min(center, a), max(center, a)))
                        edge_c = edge_lookup.get((min(center, c), max(center, c)))
                        if (
                            edge_a is not None
                            and edge_c is not None
                            and bool(cycle_mask[edge_a].item())
                            and bool(cycle_mask[edge_c].item())
                        ):
                            if (
                                int(edge_type[edge_a].item()) == 4
                                and int(edge_type[edge_c].item()) == 4
                            ):
                                target_cos = torch.cos(out.new_tensor(120.0 * torch.pi / 180.0))
                            else:
                                ref_a = reference_x[a] - reference_x[center]
                                ref_c = reference_x[c] - reference_x[center]
                                target_cos = torch.clamp(
                                    torch.dot(ref_a, ref_c)
                                    / (ref_a.norm() * ref_c.norm()).clamp_min(1.0e-6),
                                    min=-1.0,
                                    max=1.0,
                                )

                    vec_a = out[a] - out[center]
                    vec_c = out[c] - out[center]
                    norm_a = vec_a.norm().clamp_min(1e-6)
                    norm_c = vec_c.norm().clamp_min(1e-6)
                    dir_a = vec_a / norm_a
                    dir_c = vec_c / norm_c
                    cos_now = torch.clamp((dir_a * dir_c).sum(), min=-1.0, max=1.0)
                    angle_err = torch.abs(torch.acos(cos_now) - torch.acos(target_cos))
                    angle_err_deg = float(angle_err.item() * 180.0 / torch.pi)
                    stats["angle_outlier_max_error_deg"] = max(
                        stats["angle_outlier_max_error_deg"],
                        angle_err_deg,
                    )
                    if angle_err_deg <= float(threshold_deg):
                        continue

                    err = cos_now - target_cos
                    tan_a = dir_c - cos_now * dir_a
                    tan_c = dir_a - cos_now * dir_c
                    tan_a = tan_a / tan_a.norm().clamp_min(1e-6)
                    tan_c = tan_c / tan_c.norm().clamp_min(1e-6)
                    step_a = -float(step_strength) * err * tan_a * norm_a
                    step_c = -float(step_strength) * err * tan_c * norm_c
                    delta.index_add_(0, out.new_tensor([a], dtype=torch.long), step_a.unsqueeze(0))
                    delta.index_add_(0, out.new_tensor([c], dtype=torch.long), step_c.unsqueeze(0))
                    delta.index_add_(0, out.new_tensor([center], dtype=torch.long), -(step_a + step_c).unsqueeze(0))
                    corrected_this_step += 1

        if corrected_this_step <= 0:
            break
        stats["angle_outlier_projection_activated"] = 1.0
        stats["angle_outlier_corrected_angles"] += float(corrected_this_step)
        out = out + delta
        out = out - out.mean(dim=0, keepdim=True) + target_center

    return out, stats


def project_to_chemical_geometry(
    *,
    x: torch.Tensor,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    num_steps: int = 1,
    step_strength: float = 0.15,
    min_dist_scale: float = 0.8,
    ring_aware: bool = False,
) -> torch.Tensor:
    if x.numel() == 0 or edge_index.numel() == 0 or int(num_steps) <= 0 or float(step_strength) <= 0:
        return x

    out = x
    reference_x = x.detach().clone()
    target_center = x.mean(dim=0, keepdim=True)
    radii = COVALENT_RADII.to(device=x.device)
    neighbors = _build_neighbors(num_nodes=out.size(0), edge_index=edge_index, edge_type=edge_type)
    cycle_mask = _cycle_edge_mask(
        num_nodes=int(out.size(0)),
        edge_index=edge_index,
        edge_type=edge_type,
    ) if bool(ring_aware) else torch.zeros_like(edge_type, dtype=torch.bool)
    edge_lookup = _edge_lookup(edge_index) if bool(ring_aware) else {}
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
                for idx_a in range(len(nbrs) - 1):
                    for idx_c in range(idx_a + 1, len(nbrs)):
                        a = nbrs[idx_a]
                        c = nbrs[idx_c]
                        target_cos = torch.cos(out.new_tensor(ideal_deg * torch.pi / 180.0))
                        if bool(ring_aware):
                            edge_a = edge_lookup.get((min(center, a), max(center, a)))
                            edge_c = edge_lookup.get((min(center, c), max(center, c)))
                            if (
                                edge_a is not None
                                and edge_c is not None
                                and bool(cycle_mask[edge_a].item())
                                and bool(cycle_mask[edge_c].item())
                            ):
                                if (
                                    int(edge_type[edge_a].item()) == 4
                                    and int(edge_type[edge_c].item()) == 4
                                ):
                                    target_cos = torch.cos(out.new_tensor(120.0 * torch.pi / 180.0))
                                else:
                                    ref_a = reference_x[a] - reference_x[center]
                                    ref_c = reference_x[c] - reference_x[center]
                                    target_cos = torch.clamp(
                                        torch.dot(ref_a, ref_c)
                                        / (ref_a.norm() * ref_c.norm()).clamp_min(1.0e-6),
                                        min=-1.0,
                                        max=1.0,
                                    )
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
                if (
                    bool(ring_aware)
                    and bool(cycle_mask[idx].item())
                    and int(edge_type[idx].item()) != 4
                ):
                    continue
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
        out = out - out.mean(dim=0, keepdim=True) + target_center

    return out
