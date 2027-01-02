from __future__ import annotations

import math
from collections import deque

import torch

from .models.geometry import project_angle_outliers, project_long_bonds, project_short_bonds, project_to_chemical_geometry


ATOM_COVALENT_RADII = torch.tensor([0.76, 0.71, 0.66, 0.57, 1.07, 1.05, 1.02, 1.20], dtype=torch.float32)
BOND_LENGTH_SCALE = torch.tensor([1.00, 1.00, 0.92, 0.85, 0.93], dtype=torch.float32)
BOND_TYPE_ORDER = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5], dtype=torch.float32)
MAX_VALENCE = torch.tensor([4.0, 3.0, 2.0, 1.0, 5.0, 6.0, 1.0, 1.0], dtype=torch.float32)


def edge_offsets_from_ptr(ptr: torch.Tensor) -> list[int]:
    ptr = ptr.detach().to(dtype=torch.long).cpu()
    atom_counts = (ptr[1:] - ptr[:-1]).tolist()
    offsets = [0]
    for n in atom_counts:
        offsets.append(offsets[-1] + (int(n) * (int(n) - 1)) // 2)
    return offsets


def compute_valences(
    *,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> torch.Tensor:
    n = int(atom_types.numel())
    valences = torch.zeros(n, device=edge_type.device, dtype=torch.float32)
    if edge_index.numel() == 0 or edge_type.numel() == 0:
        return valences
    orders = BOND_TYPE_ORDER.to(device=edge_type.device)[edge_type.clamp(min=0, max=4)]
    mask = orders > 0
    if not mask.any():
        return valences
    row = edge_index[0, mask]
    col = edge_index[1, mask]
    ord_masked = orders[mask]
    valences.index_add_(0, row, ord_masked)
    valences.index_add_(0, col, ord_masked)
    return valences


def oversaturated_atom_fraction(
    *,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> float:
    if atom_types.numel() == 0:
        return 0.0
    valences = compute_valences(atom_types=atom_types, edge_index=edge_index, edge_type=edge_type)
    vmax = MAX_VALENCE.to(device=atom_types.device)[atom_types.clamp(min=0, max=MAX_VALENCE.numel() - 1)]
    return float((valences > (vmax + 1e-6)).float().mean().item())


def _bond_reference_length(
    *,
    atom_types: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_idx: int,
) -> float:
    t = int(edge_type[edge_idx].item())
    if t <= 0:
        return 0.0
    u = int(edge_index[0, edge_idx].item())
    v = int(edge_index[1, edge_idx].item())
    radii = ATOM_COVALENT_RADII.to(device=atom_types.device)
    scale = BOND_LENGTH_SCALE.to(device=atom_types.device)
    ref = (radii[atom_types[u]] + radii[atom_types[v]]) * scale[min(max(t, 0), int(scale.numel() - 1))]
    return float(ref.item())


def _edge_distance(
    *,
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    edge_idx: int,
) -> float:
    u = int(edge_index[0, edge_idx].item())
    v = int(edge_index[1, edge_idx].item())
    return float(torch.norm(positions[u] - positions[v]).item())


def _graph_adj_lists(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> list[list[tuple[int, int]]]:
    adj = [[] for _ in range(int(num_nodes))]
    for idx in range(int(edge_type.numel())):
        if int(edge_type[idx].item()) <= 0:
            continue
        u = int(edge_index[0, idx].item())
        v = int(edge_index[1, idx].item())
        adj[u].append((v, idx))
        adj[v].append((u, idx))
    return adj


def _shortest_path_without_edge(
    *,
    adj: list[list[tuple[int, int]]],
    start: int,
    goal: int,
    skip_edge_idx: int,
) -> int | None:
    q: deque[tuple[int, int]] = deque([(start, 0)])
    seen = {start}
    while q:
        node, dist = q.popleft()
        for nxt, edge_idx in adj[node]:
            if edge_idx == skip_edge_idx:
                continue
            if nxt == goal:
                return dist + 1
            if nxt in seen:
                continue
            seen.add(nxt)
            q.append((nxt, dist + 1))
    return None


def max_cycle_size(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> int:
    if num_nodes <= 2 or edge_type.numel() == 0:
        return 0
    adj = _graph_adj_lists(num_nodes=num_nodes, edge_index=edge_index, edge_type=edge_type)
    max_size = 0
    for idx in range(int(edge_type.numel())):
        if int(edge_type[idx].item()) <= 0:
            continue
        u = int(edge_index[0, idx].item())
        v = int(edge_index[1, idx].item())
        path_len = _shortest_path_without_edge(adj=adj, start=u, goal=v, skip_edge_idx=idx)
        if path_len is None:
            continue
        max_size = max(max_size, path_len + 1)
    return int(max_size)


def has_large_cycle(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    max_ring_size: int,
) -> bool:
    return max_cycle_size(num_nodes=num_nodes, edge_index=edge_index, edge_type=edge_type) > int(max_ring_size)


def largest_component_fraction(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> float:
    if num_nodes <= 0:
        return 0.0
    adj = _graph_adj_lists(num_nodes=num_nodes, edge_index=edge_index, edge_type=edge_type)
    seen = [False] * int(num_nodes)
    best = 0
    for start in range(int(num_nodes)):
        if seen[start]:
            continue
        q: deque[int] = deque([start])
        seen[start] = True
        size = 0
        while q:
            node = q.popleft()
            size += 1
            for nxt, _ in adj[node]:
                if seen[nxt]:
                    continue
                seen[nxt] = True
                q.append(nxt)
        best = max(best, size)
    return float(best) / max(float(num_nodes), 1.0)


def clash_rate(
    *,
    positions: torch.Tensor,
    thresh: float = 0.6,
) -> float:
    n = int(positions.size(0))
    if n <= 1:
        return 0.0
    dist = torch.cdist(positions, positions)
    mask = torch.triu(torch.ones_like(dist), diagonal=1).bool()
    num = (dist[mask] < float(thresh)).sum().item()
    denom = mask.sum().item()
    return float(num) / max(float(denom), 1.0)


def graph_plausibility_score(
    *,
    atom_types: torch.Tensor,
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    max_ring_size: int = 7,
    clash_thresh: float = 0.6,
) -> float:
    oversat = oversaturated_atom_fraction(atom_types=atom_types, edge_index=edge_index, edge_type=edge_type)
    max_cycle = float(max_cycle_size(num_nodes=int(atom_types.numel()), edge_index=edge_index, edge_type=edge_type))
    large_ring = 1.0 if max_cycle > float(max_ring_size) else 0.0
    conn = largest_component_fraction(num_nodes=int(atom_types.numel()), edge_index=edge_index, edge_type=edge_type)
    clash = clash_rate(positions=positions, thresh=clash_thresh)
    ring_penalty = max(max_cycle - float(max_ring_size), 0.0)
    return (1.5 * (1.0 - oversat)) + (0.5 * conn) - (0.5 * large_ring) - (0.15 * ring_penalty) - (0.5 * clash)


def _default_edge_probs(
    *,
    edge_type: torch.Tensor,
    bond_dim: int,
) -> torch.Tensor:
    probs = torch.full((edge_type.numel(), int(bond_dim)), 1.0 / max(int(bond_dim), 1), device=edge_type.device, dtype=torch.float32)
    if edge_type.numel():
        probs.scatter_(1, edge_type.view(-1, 1).clamp(min=0, max=int(bond_dim) - 1), 0.7)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return probs


def _edge_keep_score(
    *,
    atom_types: torch.Tensor,
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_probs: torch.Tensor,
    edge_idx: int,
    bond_type: int | None = None,
) -> float:
    t = int(edge_type[edge_idx].item()) if bond_type is None else int(bond_type)
    if t <= 0:
        return float(edge_probs[edge_idx, 0].item())
    p = float(edge_probs[edge_idx, min(max(t, 0), edge_probs.size(1) - 1)].item())
    dist = _edge_distance(positions=positions, edge_index=edge_index, edge_idx=edge_idx)
    ref = _bond_reference_length(atom_types=atom_types, edge_index=edge_index, edge_type=edge_type, edge_idx=edge_idx)
    if bond_type is not None and bond_type > 0:
        ref = float(
            (
                ATOM_COVALENT_RADII.to(device=atom_types.device)[atom_types[int(edge_index[0, edge_idx].item())]]
                + ATOM_COVALENT_RADII.to(device=atom_types.device)[atom_types[int(edge_index[1, edge_idx].item())]]
            ).item()
            * float(BOND_LENGTH_SCALE[min(max(bond_type, 0), int(BOND_LENGTH_SCALE.numel() - 1))].item())
        )
    geom = 1.0 if ref <= 1e-6 else math.exp(-2.5 * abs(dist - ref) / max(ref, 1e-6))
    return 0.7 * p + 0.3 * geom


def _bridge_penalty(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_idx: int,
) -> float:
    adj = _graph_adj_lists(num_nodes=num_nodes, edge_index=edge_index, edge_type=edge_type)
    u = int(edge_index[0, edge_idx].item())
    v = int(edge_index[1, edge_idx].item())
    path_len = _shortest_path_without_edge(adj=adj, start=u, goal=v, skip_edge_idx=edge_idx)
    return 0.2 if path_len is None else 0.0


def _candidate_new_types(old_type: int) -> list[int]:
    if old_type <= 0:
        return []
    if old_type == 4:
        return [1, 0]
    if old_type == 1:
        return [0]
    return [old_type - 1]


def repair_molecule_graph(
    *,
    atom_types: torch.Tensor,
    positions: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_probs: torch.Tensor | None = None,
    min_ring_size: int = 0,
    max_small_cycle_breaks: int = -1,
    max_ring_size: int = 7,
    max_passes: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    repaired = edge_type.clone()
    probs = edge_probs if edge_probs is not None else _default_edge_probs(edge_type=edge_type, bond_dim=5)
    num_nodes = int(atom_types.numel())
    max_val = MAX_VALENCE.to(device=atom_types.device)[atom_types.clamp(min=0, max=MAX_VALENCE.numel() - 1)]

    stats: dict[str, float] = {
        "oversaturated_atom_frac_before": oversaturated_atom_fraction(atom_types=atom_types, edge_index=edge_index, edge_type=edge_type),
        "max_cycle_size_before": float(max_cycle_size(num_nodes=num_nodes, edge_index=edge_index, edge_type=edge_type)),
        "num_downgraded": 0.0,
        "num_deleted": 0.0,
        "num_small_cycle_breaks": 0.0,
        "num_large_cycle_breaks": 0.0,
    }

    passes = 0
    while passes < int(max_passes):
        passes += 1
        valences = compute_valences(atom_types=atom_types, edge_index=edge_index, edge_type=repaired)
        excess = valences - max_val
        if float(torch.relu(excess).max().item()) <= 1e-6:
            break
        atom_idx = int(torch.argmax(excess).item())
        best_move: tuple[float, int, int] | None = None
        for edge_idx in range(int(repaired.numel())):
            old_t = int(repaired[edge_idx].item())
            if old_t <= 0:
                continue
            u = int(edge_index[0, edge_idx].item())
            v = int(edge_index[1, edge_idx].item())
            if atom_idx not in (u, v):
                continue
            other = v if u == atom_idx else u
            for new_t in _candidate_new_types(old_t):
                reduction = float(BOND_TYPE_ORDER[old_t].item() - BOND_TYPE_ORDER[new_t].item())
                if reduction <= 0:
                    continue
                keep_score = _edge_keep_score(
                    atom_types=atom_types,
                    positions=positions,
                    edge_index=edge_index,
                    edge_type=repaired,
                    edge_probs=probs,
                    edge_idx=edge_idx,
                )
                new_score = _edge_keep_score(
                    atom_types=atom_types,
                    positions=positions,
                    edge_index=edge_index,
                    edge_type=repaired,
                    edge_probs=probs,
                    edge_idx=edge_idx,
                    bond_type=new_t,
                )
                bridge_pen = _bridge_penalty(num_nodes=num_nodes, edge_index=edge_index, edge_type=repaired, edge_idx=edge_idx) if new_t <= 0 else 0.0
                other_excess = max(float(excess[other].item()), 0.0)
                relief = min(float(excess[atom_idx].item()), reduction) + min(other_excess, reduction)
                cost = max(keep_score - new_score, 0.0) + bridge_pen - 0.1 * relief
                key = (cost / max(reduction, 1e-6), edge_idx, new_t)
                if best_move is None or key < best_move:
                    best_move = key
        if best_move is None:
            break
        _, edge_idx, new_t = best_move
        old_t = int(repaired[edge_idx].item())
        repaired[edge_idx] = int(new_t)
        if new_t <= 0:
            stats["num_deleted"] += 1.0
        elif new_t != old_t:
            stats["num_downgraded"] += 1.0

    small_cycle_break_limit = int(max_small_cycle_breaks)
    while passes < int(max_passes):
        passes += 1
        adj = _graph_adj_lists(num_nodes=num_nodes, edge_index=edge_index, edge_type=repaired)
        cycle_candidates: list[tuple[float, int, str]] = []
        for edge_idx in range(int(repaired.numel())):
            if int(repaired[edge_idx].item()) <= 0:
                continue
            u = int(edge_index[0, edge_idx].item())
            v = int(edge_index[1, edge_idx].item())
            path_len = _shortest_path_without_edge(adj=adj, start=u, goal=v, skip_edge_idx=edge_idx)
            if path_len is None:
                continue
            cycle_size = path_len + 1
            is_small_cycle = int(min_ring_size) > 0 and cycle_size < int(min_ring_size)
            is_large_cycle = cycle_size > int(max_ring_size)
            if is_small_cycle and small_cycle_break_limit >= 0 and stats["num_small_cycle_breaks"] >= float(small_cycle_break_limit):
                is_small_cycle = False
            if not is_small_cycle and not is_large_cycle:
                continue
            keep_score = _edge_keep_score(
                atom_types=atom_types,
                positions=positions,
                edge_index=edge_index,
                edge_type=repaired,
                edge_probs=probs,
                edge_idx=edge_idx,
            )
            cycle_kind = "small" if is_small_cycle else "large"
            cycle_candidates.append((keep_score, edge_idx, cycle_kind))
        if not cycle_candidates:
            break
        cycle_candidates.sort()
        _, edge_idx, cycle_kind = cycle_candidates[0]
        repaired[edge_idx] = 0
        stats["num_deleted"] += 1.0
        if cycle_kind == "small":
            stats["num_small_cycle_breaks"] += 1.0
        else:
            stats["num_large_cycle_breaks"] += 1.0

    stats["oversaturated_atom_frac_after"] = oversaturated_atom_fraction(atom_types=atom_types, edge_index=edge_index, edge_type=repaired)
    stats["max_cycle_size_after"] = float(max_cycle_size(num_nodes=num_nodes, edge_index=edge_index, edge_type=repaired))
    return repaired, stats


def repair_generated_batch(
    *,
    x: torch.Tensor,
    h: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    ptr: torch.Tensor,
    edge_probs: torch.Tensor | None = None,
    sample_proj_steps: int = 1,
    sample_proj_strength: float = 0.15,
    ring_aware_projection: bool = False,
    adaptive_short_bond_projection: bool = False,
    adaptive_extra_steps: int = 2,
    adaptive_extra_start_t: int = 60,
    adaptive_short_bond_trigger: float = 0.78,
    adaptive_short_bond_target: float = 0.82,
    long_bond_projection: bool = False,
    long_bond_steps: int = 1,
    long_bond_start_t: int = 20,
    long_bond_strength: float = 0.10,
    long_bond_trigger: float = 1.25,
    long_bond_target: float = 1.22,
    angle_outlier_projection: bool = False,
    angle_outlier_extra_steps: int = 1,
    angle_outlier_start_t: int = 40,
    angle_outlier_strength: float = 0.05,
    angle_outlier_threshold_deg: float = 20.0,
    current_t: torch.Tensor | None = None,
    min_distance_scale: float = 0.8,
    min_ring_size: int = 0,
    max_small_cycle_breaks: int = -1,
    max_ring_size: int = 7,
) -> dict[str, object]:
    x = x.detach().clone()
    h = h.detach().clone()
    edge_index = edge_index.detach().clone()
    edge_type = edge_type.detach().clone()
    ptr = ptr.detach().clone().to(dtype=torch.long)
    probs = edge_probs.detach().clone() if edge_probs is not None else None

    offsets = edge_offsets_from_ptr(ptr)
    graph_stats: list[dict[str, float]] = []

    for gi in range(int(ptr.numel() - 1)):
        start = int(ptr[gi].item())
        end = int(ptr[gi + 1].item())
        if end <= start:
            continue
        e0 = int(offsets[gi])
        e1 = int(offsets[gi + 1])
        local_edge_index = edge_index[:, e0:e1] - start
        local_edge_type = edge_type[e0:e1]
        local_probs = probs[e0:e1] if probs is not None else None
        repaired_local_edge_type, stats = repair_molecule_graph(
            atom_types=h[start:end],
            positions=x[start:end],
            edge_index=local_edge_index,
            edge_type=local_edge_type,
            edge_probs=local_probs,
            min_ring_size=min_ring_size,
            max_small_cycle_breaks=max_small_cycle_breaks,
            max_ring_size=max_ring_size,
        )
        edge_type[e0:e1] = repaired_local_edge_type
        x[start:end] = project_to_chemical_geometry(
            x=x[start:end],
            atom_types=h[start:end],
            edge_index=local_edge_index,
            edge_type=repaired_local_edge_type,
            num_steps=int(sample_proj_steps),
            step_strength=float(sample_proj_strength),
            min_dist_scale=float(min_distance_scale),
            ring_aware=bool(ring_aware_projection),
        )
        graph_t = None
        if current_t is not None and current_t.numel() > 0:
            graph_t = int(current_t[min(gi, int(current_t.numel()) - 1)].item())
        adaptive_enabled = (
            bool(adaptive_short_bond_projection)
            and (graph_t is None or graph_t <= int(adaptive_extra_start_t))
        )
        if adaptive_enabled:
            x[start:end], adaptive_stats = project_short_bonds(
                x=x[start:end],
                atom_types=h[start:end],
                edge_index=local_edge_index,
                edge_type=repaired_local_edge_type,
                num_steps=int(adaptive_extra_steps),
                step_strength=float(sample_proj_strength),
                trigger_ratio=float(adaptive_short_bond_trigger),
                target_ratio=float(adaptive_short_bond_target),
            )
        else:
            adaptive_stats = {
                "adaptive_projection_activated": 0.0,
                "adaptive_short_edges": 0.0,
                "adaptive_min_bond_ratio_before": 1.0,
                "adaptive_min_bond_ratio_after": 1.0,
            }
        stats.update(adaptive_stats)
        long_bond_enabled = (
            bool(long_bond_projection)
            and (graph_t is None or graph_t <= int(long_bond_start_t))
        )
        if long_bond_enabled:
            x[start:end], long_bond_stats = project_long_bonds(
                x=x[start:end],
                atom_types=h[start:end],
                edge_index=local_edge_index,
                edge_type=repaired_local_edge_type,
                num_steps=int(long_bond_steps),
                step_strength=float(long_bond_strength),
                trigger_ratio=float(long_bond_trigger),
                target_ratio=float(long_bond_target),
            )
        else:
            long_bond_stats = {
                "long_bond_projection_activated": 0.0,
                "long_bond_corrected_edges": 0.0,
                "long_bond_max_ratio_before": 1.0,
                "long_bond_max_ratio_after": 1.0,
            }
        stats.update(long_bond_stats)
        angle_enabled = (
            bool(angle_outlier_projection)
            and (graph_t is None or graph_t <= int(angle_outlier_start_t))
        )
        if angle_enabled:
            x[start:end], angle_stats = project_angle_outliers(
                x=x[start:end],
                atom_types=h[start:end],
                edge_index=local_edge_index,
                edge_type=repaired_local_edge_type,
                num_steps=int(angle_outlier_extra_steps),
                step_strength=float(angle_outlier_strength),
                threshold_deg=float(angle_outlier_threshold_deg),
                ring_aware=bool(ring_aware_projection),
            )
        else:
            angle_stats = {
                "angle_outlier_projection_activated": 0.0,
                "angle_outlier_corrected_angles": 0.0,
                "angle_outlier_max_error_deg": 0.0,
            }
        stats.update(angle_stats)
        graph_stats.append(stats)

    summary: dict[str, float] = {}
    if graph_stats:
        for key in graph_stats[0].keys():
            summary[key] = float(sum(float(s.get(key, 0.0)) for s in graph_stats) / max(len(graph_stats), 1))

    return {
        "x": x,
        "h": h,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "ptr": ptr,
        "edge_probs": probs,
        "graph_stats": graph_stats,
        "summary": summary,
    }
