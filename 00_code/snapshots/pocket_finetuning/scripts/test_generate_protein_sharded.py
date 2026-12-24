from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import test_generate as base  # noqa: E402
from edmodel2e.atom_count_regressor import EDAtomCountRegressor  # noqa: E402
from edmodel2e.density_augmentation import augment_log1p_ligand_density  # noqa: E402
from edmodel2e.data import (  # noqa: E402
    _ligand_motif_labels_cached,
    _ligand_property_condition_cached,
    load_protein_atoms_for_item,
    load_protein_atoms_ligand_centered_for_item,
)
from edmodel2e.io import load_density_volume, read_sdf_remove_h, triplets_from_list  # noqa: E402
from edmodel2e.models.pocket_fields import (  # noqa: E402
    apply_protein_atom_rigid_rotation_step,
    compute_protein_atom_rigid_clearance_delta,
    compute_protein_atom_rigid_delta,
)
from edmodel2e.models.geometry import (  # noqa: E402
    project_angle_outliers,
    project_long_bonds,
    project_short_bonds,
    project_to_chemical_geometry,
)
from edmodel2e.postprocess import (  # noqa: E402
    ATOM_COVALENT_RADII,
    BOND_LENGTH_SCALE,
    BOND_TYPE_ORDER,
    MAX_VALENCE,
    compute_valences,
    edge_offsets_from_ptr,
    repair_generated_batch,
)
from edmodel2e.utils import ensure_dir, seed_all  # noqa: E402


@torch.no_grad()
def _apply_final_rigid_pose_head(
    *,
    model,
    final_out: dict[str, torch.Tensor],
    protein_cctbx_batch: torch.Tensor,
    protein_atom_pos_batch: torch.Tensor | None,
    protein_atom_type_batch: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    enable_protein_condition: bool,
    iterations: int,
    strength: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if (
        int(iterations) <= 0
        or float(strength) == 0.0
        or not bool(enable_protein_condition)
        or not bool(getattr(model, "enable_rigid_pose_head", False))
        or not hasattr(model, "rigid_pose_head")
        or protein_atom_pos_batch is None
        or protein_atom_type_batch is None
        or protein_atom_batch is None
        or protein_atom_pos_batch.numel() == 0
    ):
        return final_out, {"enabled": 0.0, "mean_delta_norm": 0.0, "max_delta_norm": 0.0}

    x = final_out["x"]
    h = final_out["h"].to(dtype=torch.long)
    ptr = final_out["ptr"].to(device=x.device, dtype=torch.long)
    num_graphs = int(ptr.numel() - 1)
    if num_graphs <= 0:
        return final_out, {"enabled": 0.0, "mean_delta_norm": 0.0, "max_delta_norm": 0.0}
    batch = torch.repeat_interleave(
        torch.arange(num_graphs, device=x.device, dtype=torch.long),
        ptr[1:] - ptr[:-1],
    )
    _, protein_graph = model._protein_condition_features(protein_cctbx=protein_cctbx_batch.to(device=x.device))
    total_delta = x.new_zeros((num_graphs, 3))
    for _ in range(int(iterations)):
        delta = model.rigid_pose_head(
            ligand_pos=x,
            ligand_atom_state=h,
            ligand_batch=batch,
            protein_atom_pos=protein_atom_pos_batch.to(device=x.device, dtype=x.dtype),
            protein_atom_type=protein_atom_type_batch.to(device=x.device, dtype=torch.long),
            protein_atom_batch=protein_atom_batch.to(device=x.device, dtype=torch.long),
            global_feat=protein_graph,
        )
        delta = delta * float(strength)
        x = x + delta[batch]
        total_delta = total_delta + delta

    out = dict(final_out)
    out["x"] = x
    norms = total_delta.norm(dim=-1)
    return out, {
        "enabled": 1.0,
        "mean_delta_norm": float(norms.mean().item()) if norms.numel() else 0.0,
        "max_delta_norm": float(norms.max().item()) if norms.numel() else 0.0,
    }


@torch.no_grad()
def _apply_final_atom_rigid_guidance(
    *,
    final_out: dict[str, torch.Tensor],
    protein_atom_pos_batch: torch.Tensor | None,
    protein_atom_type_batch: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float,
    max_step: float,
    direction_count: int,
    worst_weight: float,
    iterations: int,
    max_rotation_deg: float,
    clearance_scale: float,
    clearance_max_step: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    local_search_enabled = int(iterations) > 0 and float(max_step) > 0.0
    clearance_enabled = (
        float(clearance_scale) > 0.0
        and float(clearance_max_step) > 0.0
    )
    if (
        not (local_search_enabled or clearance_enabled)
        or protein_atom_pos_batch is None
        or protein_atom_type_batch is None
        or protein_atom_batch is None
        or protein_atom_pos_batch.numel() == 0
    ):
        return final_out, {
            "enabled": 0.0,
            "mean_delta_norm": 0.0,
            "max_delta_norm": 0.0,
            "mean_rotation_deg": 0.0,
            "max_rotation_deg": 0.0,
            "mean_clearance_delta_norm": 0.0,
            "max_clearance_delta_norm": 0.0,
        }

    x = final_out["x"]
    h = final_out["h"].to(dtype=torch.long)
    ptr = final_out["ptr"].to(device=x.device, dtype=torch.long)
    num_graphs = int(ptr.numel() - 1)
    batch = torch.repeat_interleave(
        torch.arange(num_graphs, device=x.device, dtype=torch.long),
        ptr[1:] - ptr[:-1],
    )
    total_delta = x.new_zeros((num_graphs, 3))
    total_rotation_deg = x.new_zeros((num_graphs,))
    for _ in range(int(iterations) if local_search_enabled else 0):
        delta = compute_protein_atom_rigid_delta(
            x_abs=x,
            ligand_atom_types=h,
            batch=batch,
            protein_atom_pos=protein_atom_pos_batch,
            protein_atom_types=protein_atom_type_batch,
            protein_atom_batch=protein_atom_batch,
            margin=float(margin),
            max_step=float(max_step),
            direction_count=int(direction_count),
            worst_weight=float(worst_weight),
        )
        translated = bool((delta.norm(dim=-1) > 1.0e-8).any())
        if translated:
            x = x + delta[batch]
            total_delta = total_delta + delta
        x, rotation_angles, _ = apply_protein_atom_rigid_rotation_step(
            x_abs=x,
            ligand_atom_types=h,
            batch=batch,
            protein_atom_pos=protein_atom_pos_batch,
            protein_atom_types=protein_atom_type_batch,
            protein_atom_batch=protein_atom_batch,
            margin=float(margin),
            max_rotation_deg=float(max_rotation_deg),
            worst_weight=float(worst_weight),
        )
        rotated = bool((rotation_angles.abs() > 1.0e-8).any())
        total_rotation_deg = total_rotation_deg + rotation_angles.abs() * (180.0 / torch.pi)
        if not translated and not rotated:
            break

    clearance_delta = compute_protein_atom_rigid_clearance_delta(
        x_abs=x,
        ligand_atom_types=h,
        batch=batch,
        protein_atom_pos=protein_atom_pos_batch,
        protein_atom_types=protein_atom_type_batch,
        protein_atom_batch=protein_atom_batch,
        clash_scale=float(clearance_scale),
        max_step=float(clearance_max_step),
        direction_count=int(direction_count),
    )
    x = x + clearance_delta[batch]
    total_delta = total_delta + clearance_delta

    out = dict(final_out)
    out["x"] = x
    norms = total_delta.norm(dim=-1)
    clearance_norms = clearance_delta.norm(dim=-1)
    return out, {
        "enabled": 1.0,
        "mean_delta_norm": float(norms.mean().item()) if norms.numel() else 0.0,
        "max_delta_norm": float(norms.max().item()) if norms.numel() else 0.0,
        "mean_rotation_deg": (
            float(total_rotation_deg.mean().item())
            if total_rotation_deg.numel()
            else 0.0
        ),
        "max_rotation_deg": (
            float(total_rotation_deg.max().item())
            if total_rotation_deg.numel()
            else 0.0
        ),
        "mean_clearance_delta_norm": (
            float(clearance_norms.mean().item())
            if clearance_norms.numel()
            else 0.0
        ),
        "max_clearance_delta_norm": (
            float(clearance_norms.max().item())
            if clearance_norms.numel()
            else 0.0
        ),
    }


def _sample_id_from_sdf(path: str) -> str:
    sdf_path = Path(path)
    if sdf_path.name == "ligand.sdf" and len(sdf_path.parents) >= 3:
        leaf_dir = sdf_path.parent.name
        pocket_dir = sdf_path.parent.parent.name
        protein_dir = sdf_path.parent.parent.parent.name
        if leaf_dir == "structures":
            return f"{protein_dir}_{pocket_dir}"
        return f"{protein_dir}_{pocket_dir}_{leaf_dir}"
    return sdf_path.stem


def _load_protein_items(list_path: str, max_items: int | None, item_start: int = 0) -> list:
    items = triplets_from_list(
        list_path=str(list_path),
        sdf_name="structures/ligand.sdf",
        cctbx_name="ed_arrays/ligand_ED.npy",
        list_format="protein",
        path_prefix=None,
    )
    if not items:
        raise RuntimeError(f"No valid protein test samples found in list: {list_path}")
    start = max(int(item_start), 0)
    if start > 0:
        items = items[start:]
    if max_items is not None:
        items = items[: int(max_items)]
    return items


def _load_v119_mask_manifest(path: str, mask_mode: str | None = None) -> dict[str, dict]:
    masks: dict[str, dict] = {}
    mode_filter = str(mask_mode).strip() if mask_mode else ""
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", ""))
            if not sample_id:
                continue
            if mode_filter and str(row.get("mask_mode", "")) != mode_filter:
                continue
            masks[sample_id] = row
    if not masks:
        suffix = f" for mask_mode={mode_filter}" if mode_filter else ""
        raise RuntimeError(f"No V119 masks loaded from {path}{suffix}")
    return masks


def _complete_edge_type_from_adj(adj: torch.Tensor) -> torch.Tensor:
    adj = adj.detach().cpu().to(dtype=torch.long)
    n = int(adj.size(0))
    if n <= 1:
        return torch.zeros((0,), dtype=torch.long)
    values = []
    for i in range(n):
        for j in range(i + 1, n):
            values.append(int(adj[i, j].item()))
    return torch.tensor(values, dtype=torch.long)


def _restore_v119_final_state(
    *,
    final_out: dict[str, torch.Tensor],
    reference_x: torch.Tensor | None,
    reference_h: torch.Tensor | None,
    reference_edge_type: torch.Tensor | None,
    fixed_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    if reference_x is None or reference_h is None or reference_edge_type is None or fixed_mask is None:
        return final_out
    out = dict(final_out)
    device = out["x"].device
    fixed = fixed_mask.to(device=device, dtype=torch.bool)
    ref_x = reference_x.to(device=device, dtype=out["x"].dtype)
    ref_h = reference_h.to(device=device, dtype=out["h"].dtype)
    ref_e = reference_edge_type.to(device=device, dtype=out["edge_type"].dtype)
    if fixed.shape != out["h"].shape:
        raise ValueError(f"V119 fixed mask shape {tuple(fixed.shape)} does not match output h {tuple(out['h'].shape)}")
    x = out["x"].clone()
    h = out["h"].clone()
    x[fixed] = ref_x[fixed]
    h[fixed] = ref_h[fixed]
    out["x"] = x
    out["h"] = h

    edge_index = out["edge_index"].to(device=device, dtype=torch.long)
    edge_type = out["edge_type"].clone()
    if edge_type.shape != ref_e.shape:
        raise ValueError(f"V119 reference edge shape {tuple(ref_e.shape)} does not match output edge_type {tuple(edge_type.shape)}")
    if edge_index.numel():
        edge_restore = fixed[edge_index[0]] | fixed[edge_index[1]]
        edge_type[edge_restore] = ref_e[edge_restore]
        out["edge_type"] = edge_type
        edge_probs = out.get("edge_probs")
        if edge_probs is not None and edge_probs.numel():
            probs = edge_probs.clone()
            classes = int(probs.size(-1))
            forced = torch.nn.functional.one_hot(ref_e.clamp(0, classes - 1), num_classes=classes).to(dtype=probs.dtype, device=device)
            probs[edge_restore] = forced[edge_restore]
            out["edge_probs"] = probs
    return out


def _component_labels(
    *,
    num_nodes: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> tuple[list[int], int]:
    adj: list[list[int]] = [[] for _ in range(int(num_nodes))]
    for edge_idx in range(int(edge_type.numel())):
        if int(edge_type[edge_idx].item()) <= 0:
            continue
        u = int(edge_index[0, edge_idx].item())
        v = int(edge_index[1, edge_idx].item())
        adj[u].append(v)
        adj[v].append(u)
    labels = [-1] * int(num_nodes)
    comp_count = 0
    for start in range(int(num_nodes)):
        if labels[start] >= 0:
            continue
        stack = [start]
        labels[start] = comp_count
        while stack:
            node = stack.pop()
            for nxt in adj[node]:
                if labels[nxt] >= 0:
                    continue
                labels[nxt] = comp_count
                stack.append(nxt)
        comp_count += 1
    return labels, comp_count


def _v119_fragment_connectivity_empty_stats(*, enabled: bool) -> dict[str, object]:
    return {
        "enabled": float(bool(enabled)),
        "summary": {
            "enabled": float(bool(enabled)),
            "graphs": 0.0,
            "disconnected_before": 0.0,
            "disconnected_after": 0.0,
            "added_bonds": 0.0,
            "candidate_edges": 0.0,
            "rejected_probability": 0.0,
            "rejected_geometry": 0.0,
            "rejected_valence": 0.0,
            "rejected_score": 0.0,
        },
        "per_graph": [],
    }


@torch.no_grad()
def _apply_v119_final_fragment_connectivity_repair(
    *,
    final_out: dict[str, torch.Tensor],
    fixed_mask: torch.Tensor | None,
    max_added_bonds: int,
    min_bond_prob: float,
    min_score: float,
    min_distance_ratio: float,
    max_distance_ratio: float,
    bond_mode: str,
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    if (
        fixed_mask is None
        or int(max_added_bonds) <= 0
        or final_out["edge_index"].numel() == 0
        or final_out["edge_type"].numel() == 0
    ):
        return final_out, _v119_fragment_connectivity_empty_stats(enabled=False)

    out = dict(final_out)
    x = out["x"]
    h = out["h"].to(dtype=torch.long)
    ptr = out["ptr"].to(device=x.device, dtype=torch.long)
    edge_index = out["edge_index"].to(device=x.device, dtype=torch.long)
    edge_type = out["edge_type"].clone().to(device=x.device, dtype=torch.long)
    fixed = fixed_mask.to(device=x.device, dtype=torch.bool).view(-1)
    edge_probs = out.get("edge_probs")
    probs = edge_probs.to(device=x.device, dtype=x.dtype) if edge_probs is not None and edge_probs.numel() else None
    if fixed.numel() != h.numel():
        raise ValueError(f"V119 fixed mask has {fixed.numel()} entries for {h.numel()} atoms")

    offsets = edge_offsets_from_ptr(ptr)
    radii = ATOM_COVALENT_RADII.to(device=x.device, dtype=x.dtype)
    scale = BOND_LENGTH_SCALE.to(device=x.device, dtype=x.dtype)
    order = BOND_TYPE_ORDER.to(device=x.device, dtype=x.dtype)
    max_valence = MAX_VALENCE.to(device=x.device, dtype=x.dtype)

    per_graph: list[dict[str, float]] = []
    for graph_idx in range(int(ptr.numel() - 1)):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        e0 = int(offsets[graph_idx])
        e1 = int(offsets[graph_idx + 1])
        n = end - start
        if n <= 1:
            per_graph.append({
                "enabled": 1.0,
                "graph_index": float(graph_idx),
                "disconnected_before": 0.0,
                "disconnected_after": 0.0,
                "added_bonds": 0.0,
                "candidate_edges": 0.0,
                "rejected_probability": 0.0,
                "rejected_geometry": 0.0,
                "rejected_valence": 0.0,
                "rejected_score": 0.0,
            })
            continue

        local_edge_index = edge_index[:, e0:e1] - start
        local_edge_type = edge_type[e0:e1]
        labels, comp_before = _component_labels(
            num_nodes=n,
            edge_index=local_edge_index,
            edge_type=local_edge_type,
        )
        stats = {
            "enabled": 1.0,
            "graph_index": float(graph_idx),
            "disconnected_before": float(comp_before > 1),
            "disconnected_after": float(comp_before > 1),
            "added_bonds": 0.0,
            "candidate_edges": 0.0,
            "rejected_probability": 0.0,
            "rejected_geometry": 0.0,
            "rejected_valence": 0.0,
            "rejected_score": 0.0,
        }
        if comp_before <= 1:
            per_graph.append(stats)
            continue

        gen_mask = ~fixed[start:end]
        if int(gen_mask.sum().item()) <= 1:
            per_graph.append(stats)
            continue

        local_valence = compute_valences(
            atom_types=h[start:end],
            edge_index=local_edge_index,
            edge_type=local_edge_type,
        )
        local_max_valence = max_valence[h[start:end].clamp(min=0, max=max_valence.numel() - 1)]
        added = 0
        while added < int(max_added_bonds):
            labels, comp_count = _component_labels(
                num_nodes=n,
                edge_index=local_edge_index,
                edge_type=edge_type[e0:e1],
            )
            if comp_count <= 1:
                break

            best: tuple[float, int, int, float] | None = None
            for local_edge_idx in range(int(local_edge_index.size(1))):
                global_edge_idx = e0 + local_edge_idx
                if int(edge_type[global_edge_idx].item()) > 0:
                    continue
                u = int(local_edge_index[0, local_edge_idx].item())
                v = int(local_edge_index[1, local_edge_idx].item())
                if not bool(gen_mask[u].item()) or not bool(gen_mask[v].item()):
                    continue
                if labels[u] == labels[v]:
                    continue
                stats["candidate_edges"] += 1.0

                if str(bond_mode) == "model":
                    if probs is None or probs.size(-1) <= 1:
                        bond_type = 1
                        bond_prob = 1.0
                    else:
                        positive = probs[global_edge_idx, 1:]
                        rel_idx = int(torch.argmax(positive).item())
                        bond_type = rel_idx + 1
                        bond_prob = float(positive[rel_idx].item())
                elif str(bond_mode) == "single":
                    bond_type = 1
                    bond_prob = float(probs[global_edge_idx, 1].item()) if probs is not None and probs.size(-1) > 1 else 1.0
                else:
                    raise ValueError(f"Unknown V119 connectivity bond mode: {bond_mode!r}")
                bond_type = min(max(int(bond_type), 1), int(scale.numel()) - 1)
                if bond_prob < float(min_bond_prob):
                    stats["rejected_probability"] += 1.0
                    continue

                dist = torch.norm(x[start + u] - x[start + v]).clamp_min(1.0e-8)
                ref = (radii[h[start + u]] + radii[h[start + v]]) * scale[bond_type]
                ratio = float((dist / ref.clamp_min(1.0e-8)).item())
                if ratio < float(min_distance_ratio) or ratio > float(max_distance_ratio):
                    stats["rejected_geometry"] += 1.0
                    continue

                add_order = order[bond_type]
                if (
                    local_valence[u] + add_order > local_max_valence[u] + 1.0e-6
                    or local_valence[v] + add_order > local_max_valence[v] + 1.0e-6
                ):
                    stats["rejected_valence"] += 1.0
                    continue

                geom = math.exp(-2.5 * abs(ratio - 1.0))
                score = 0.65 * bond_prob + 0.35 * geom
                if score < float(min_score):
                    stats["rejected_score"] += 1.0
                    continue
                key = (float(score), global_edge_idx, int(bond_type), float(add_order.item()))
                if best is None or key > best:
                    best = key

            if best is None:
                break
            _, global_edge_idx, bond_type, add_order = best
            edge_type[global_edge_idx] = int(bond_type)
            u = int(edge_index[0, global_edge_idx].item()) - start
            v = int(edge_index[1, global_edge_idx].item()) - start
            local_valence[u] += float(add_order)
            local_valence[v] += float(add_order)
            added += 1
            stats["added_bonds"] += 1.0

        _, comp_after = _component_labels(
            num_nodes=n,
            edge_index=local_edge_index,
            edge_type=edge_type[e0:e1],
        )
        stats["disconnected_after"] = float(comp_after > 1)
        per_graph.append(stats)

    out["edge_type"] = edge_type
    if probs is not None:
        updated_probs = probs.clone()
        changed = edge_type != final_out["edge_type"].to(device=edge_type.device, dtype=torch.long)
        if bool(changed.any()):
            forced = torch.nn.functional.one_hot(
                edge_type.clamp(0, updated_probs.size(-1) - 1),
                num_classes=updated_probs.size(-1),
            ).to(device=updated_probs.device, dtype=updated_probs.dtype)
            updated_probs[changed] = forced[changed]
        out["edge_probs"] = updated_probs

    summary = _v119_fragment_connectivity_empty_stats(enabled=True)["summary"]
    summary["graphs"] = float(len(per_graph))
    for key in (
        "disconnected_before",
        "disconnected_after",
        "added_bonds",
        "candidate_edges",
        "rejected_probability",
        "rejected_geometry",
        "rejected_valence",
        "rejected_score",
    ):
        summary[key] = float(sum(float(row.get(key, 0.0)) for row in per_graph))
    return out, {"enabled": 1.0, "summary": summary, "per_graph": per_graph}


def _v119_reference_gen_bond_empty_stats(*, enabled: bool) -> dict[str, float]:
    return {
        "enabled": float(bool(enabled)),
        "eligible_edges": 0.0,
        "restored_edges": 0.0,
        "changed_edges": 0.0,
        "positive_bonds_restored": 0.0,
        "no_bonds_restored": 0.0,
    }


@torch.no_grad()
def _apply_v119_reference_generated_bonds(
    *,
    final_out: dict[str, torch.Tensor],
    reference_edge_type: torch.Tensor | None,
    fixed_mask: torch.Tensor | None,
    mode: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if (
        reference_edge_type is None
        or fixed_mask is None
        or final_out["edge_index"].numel() == 0
        or final_out["edge_type"].numel() == 0
    ):
        return final_out, _v119_reference_gen_bond_empty_stats(enabled=False)

    out = dict(final_out)
    device = out["edge_type"].device
    edge_index = out["edge_index"].to(device=device, dtype=torch.long)
    edge_type = out["edge_type"].clone().to(device=device, dtype=torch.long)
    ref_e = reference_edge_type.to(device=device, dtype=edge_type.dtype)
    fixed = fixed_mask.to(device=device, dtype=torch.bool).view(-1)
    if ref_e.shape != edge_type.shape:
        raise ValueError(f"V119 reference edge shape {tuple(ref_e.shape)} does not match output edge_type {tuple(edge_type.shape)}")
    if fixed.numel() != int(out["h"].numel()):
        raise ValueError(f"V119 fixed mask has {fixed.numel()} entries for {out['h'].numel()} atoms")

    gen_gen = (~fixed[edge_index[0]]) & (~fixed[edge_index[1]])
    if str(mode) == "positive_only":
        restore_mask = gen_gen & (ref_e > 0)
    elif str(mode) == "full_generated_subgraph":
        restore_mask = gen_gen
    else:
        raise ValueError(f"Unknown V119 reference generated-bond mode: {mode!r}")

    stats = _v119_reference_gen_bond_empty_stats(enabled=True)
    stats["eligible_edges"] = float(gen_gen.sum().item())
    stats["restored_edges"] = float(restore_mask.sum().item())
    if bool(restore_mask.any()):
        old_edge_type = edge_type.clone()
        edge_type[restore_mask] = ref_e[restore_mask]
        changed = restore_mask & (old_edge_type != edge_type)
        stats["changed_edges"] = float(changed.sum().item())
        stats["positive_bonds_restored"] = float((restore_mask & (ref_e > 0)).sum().item())
        stats["no_bonds_restored"] = float((restore_mask & (ref_e <= 0)).sum().item())
        out["edge_type"] = edge_type
        edge_probs = out.get("edge_probs")
        if edge_probs is not None and edge_probs.numel():
            probs = edge_probs.clone()
            classes = int(probs.size(-1))
            forced = torch.nn.functional.one_hot(
                edge_type.clamp(0, classes - 1),
                num_classes=classes,
            ).to(dtype=probs.dtype, device=device)
            probs[restore_mask] = forced[restore_mask]
            out["edge_probs"] = probs
    return out, stats


def _v119_reference_gen_atom_type_empty_stats(*, enabled: bool) -> dict[str, float]:
    return {
        "enabled": float(bool(enabled)),
        "eligible_atoms": 0.0,
        "restored_atoms": 0.0,
        "changed_atoms": 0.0,
    }


@torch.no_grad()
def _apply_v119_reference_generated_atom_types(
    *,
    final_out: dict[str, torch.Tensor],
    reference_h: torch.Tensor | None,
    fixed_mask: torch.Tensor | None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if reference_h is None or fixed_mask is None or final_out["h"].numel() == 0:
        return final_out, _v119_reference_gen_atom_type_empty_stats(enabled=False)

    out = dict(final_out)
    device = out["h"].device
    h = out["h"].clone().to(device=device, dtype=torch.long)
    ref_h = reference_h.to(device=device, dtype=h.dtype)
    fixed = fixed_mask.to(device=device, dtype=torch.bool).view(-1)
    if ref_h.shape != h.shape:
        raise ValueError(f"V119 reference atom-type shape {tuple(ref_h.shape)} does not match output h {tuple(h.shape)}")
    if fixed.numel() != h.numel():
        raise ValueError(f"V119 fixed mask has {fixed.numel()} entries for {h.numel()} atoms")

    gen_mask = ~fixed
    stats = _v119_reference_gen_atom_type_empty_stats(enabled=True)
    stats["eligible_atoms"] = float(gen_mask.sum().item())
    stats["restored_atoms"] = float(gen_mask.sum().item())
    changed = gen_mask & (h != ref_h)
    stats["changed_atoms"] = float(changed.sum().item())
    h[gen_mask] = ref_h[gen_mask]
    out["h"] = h
    return out, stats


def _v120_post_reference_geometry_relax_empty_stats(*, enabled: bool) -> dict[str, float]:
    return {
        "enabled": float(bool(enabled)),
        "graphs": 0.0,
        "eligible_atoms": 0.0,
        "mean_generated_delta_norm": 0.0,
        "max_generated_delta_norm": 0.0,
        "fixed_max_delta_norm": 0.0,
        "short_projection_activated": 0.0,
        "short_edges": 0.0,
        "long_projection_activated": 0.0,
        "long_edges": 0.0,
        "angle_projection_activated": 0.0,
        "angle_corrected": 0.0,
    }


@torch.no_grad()
def _apply_v120_post_reference_geometry_relax(
    *,
    final_out: dict[str, torch.Tensor],
    fixed_mask: torch.Tensor | None,
    reference_x: torch.Tensor | None,
    steps: int,
    strength: float,
    cycles: int,
    min_distance_scale: float,
    ring_aware: bool,
    short_bond_steps: int,
    short_bond_strength: float,
    short_bond_trigger: float,
    short_bond_target: float,
    long_bond_steps: int,
    long_bond_strength: float,
    long_bond_trigger: float,
    long_bond_target: float,
    angle_steps: int,
    angle_strength: float,
    angle_threshold_deg: float,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    if (
        fixed_mask is None
        or final_out["x"].numel() == 0
        or final_out["edge_index"].numel() == 0
        or int(cycles) <= 0
        or (
            int(steps) <= 0
            and int(short_bond_steps) <= 0
            and int(long_bond_steps) <= 0
            and int(angle_steps) <= 0
        )
    ):
        return final_out, _v120_post_reference_geometry_relax_empty_stats(enabled=False)

    out = dict(final_out)
    x = out["x"].clone()
    h = out["h"].to(device=x.device, dtype=torch.long)
    ptr = out["ptr"].to(device=x.device, dtype=torch.long)
    edge_index = out["edge_index"].to(device=x.device, dtype=torch.long)
    edge_type = out["edge_type"].to(device=x.device, dtype=torch.long)
    fixed = fixed_mask.to(device=x.device, dtype=torch.bool).view(-1)
    if fixed.numel() != int(x.size(0)):
        raise ValueError(f"V120 fixed mask has {fixed.numel()} entries for {x.size(0)} atoms")
    if reference_x is not None and reference_x.shape != x.shape:
        raise ValueError(f"V120 reference x shape {tuple(reference_x.shape)} does not match output x {tuple(x.shape)}")
    ref_x = reference_x.to(device=x.device, dtype=x.dtype) if reference_x is not None else x.detach().clone()
    original_x = x.detach().clone()

    offsets = edge_offsets_from_ptr(ptr)
    stats = _v120_post_reference_geometry_relax_empty_stats(enabled=True)
    for graph_idx in range(int(ptr.numel() - 1)):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        e0 = int(offsets[graph_idx])
        e1 = int(offsets[graph_idx + 1])
        if end <= start:
            continue
        local_edge_index = edge_index[:, e0:e1] - start
        local_edge_type = edge_type[e0:e1]
        local_fixed = fixed[start:end]
        local_x = x[start:end].clone()
        local_ref_x = ref_x[start:end]
        if bool(local_fixed.any()):
            local_x[local_fixed] = local_ref_x[local_fixed]

        for _ in range(int(cycles)):
            if int(steps) > 0 and float(strength) > 0.0:
                local_x = project_to_chemical_geometry(
                    x=local_x,
                    atom_types=h[start:end],
                    edge_index=local_edge_index,
                    edge_type=local_edge_type,
                    num_steps=int(steps),
                    step_strength=float(strength),
                    min_dist_scale=float(min_distance_scale),
                    ring_aware=bool(ring_aware),
                )
                if bool(local_fixed.any()):
                    local_x[local_fixed] = local_ref_x[local_fixed]
            if int(short_bond_steps) > 0 and float(short_bond_strength) > 0.0:
                local_x, short_stats = project_short_bonds(
                    x=local_x,
                    atom_types=h[start:end],
                    edge_index=local_edge_index,
                    edge_type=local_edge_type,
                    num_steps=int(short_bond_steps),
                    step_strength=float(short_bond_strength),
                    trigger_ratio=float(short_bond_trigger),
                    target_ratio=float(short_bond_target),
                )
                stats["short_projection_activated"] += float(short_stats.get("adaptive_projection_activated", 0.0))
                stats["short_edges"] += float(short_stats.get("adaptive_short_edges", 0.0))
                if bool(local_fixed.any()):
                    local_x[local_fixed] = local_ref_x[local_fixed]
            if int(long_bond_steps) > 0 and float(long_bond_strength) > 0.0:
                local_x, long_stats = project_long_bonds(
                    x=local_x,
                    atom_types=h[start:end],
                    edge_index=local_edge_index,
                    edge_type=local_edge_type,
                    num_steps=int(long_bond_steps),
                    step_strength=float(long_bond_strength),
                    trigger_ratio=float(long_bond_trigger),
                    target_ratio=float(long_bond_target),
                )
                stats["long_projection_activated"] += float(long_stats.get("long_bond_projection_activated", 0.0))
                stats["long_edges"] += float(long_stats.get("long_bond_corrected_edges", 0.0))
                if bool(local_fixed.any()):
                    local_x[local_fixed] = local_ref_x[local_fixed]
            if int(angle_steps) > 0 and float(angle_strength) > 0.0:
                local_x, angle_stats = project_angle_outliers(
                    x=local_x,
                    atom_types=h[start:end],
                    edge_index=local_edge_index,
                    edge_type=local_edge_type,
                    num_steps=int(angle_steps),
                    step_strength=float(angle_strength),
                    threshold_deg=float(angle_threshold_deg),
                    ring_aware=bool(ring_aware),
                )
                stats["angle_projection_activated"] += float(angle_stats.get("angle_outlier_projection_activated", 0.0))
                stats["angle_corrected"] += float(angle_stats.get("angle_outlier_corrected_angles", 0.0))
                if bool(local_fixed.any()):
                    local_x[local_fixed] = local_ref_x[local_fixed]

        x[start:end] = local_x
        gen_mask = ~local_fixed
        stats["graphs"] += 1.0
        stats["eligible_atoms"] += float(gen_mask.sum().item())
        if bool(gen_mask.any()):
            delta = torch.norm(local_x[gen_mask] - original_x[start:end][gen_mask], dim=-1)
            stats["mean_generated_delta_norm"] += float(delta.mean().item())
            stats["max_generated_delta_norm"] = max(stats["max_generated_delta_norm"], float(delta.max().item()))
        if bool(local_fixed.any()):
            fixed_delta = torch.norm(local_x[local_fixed] - local_ref_x[local_fixed], dim=-1)
            stats["fixed_max_delta_norm"] = max(stats["fixed_max_delta_norm"], float(fixed_delta.max().item()))

    if stats["graphs"] > 0.0:
        stats["mean_generated_delta_norm"] /= stats["graphs"]
    out["x"] = x
    return out, stats


def _sa_to_good(sa: float) -> float:
    return max(0.0, min(1.0, (10.0 - float(sa)) / 9.0))


def _property_condition_enabled(args, cfg: dict) -> bool:
    model_cfg = cfg.get("model", {}) or {}
    enabled = bool(model_cfg.get("enable_property_condition", False))
    if args.property_condition is not None:
        enabled = bool(args.property_condition)
    return bool(enabled)


def _property_condition_dim(cfg: dict) -> int:
    model_cfg = cfg.get("model", {}) or {}
    return int(model_cfg.get("property_condition_dim", 3))


def _resolve_property_condition_from_sdf(args, cfg: dict) -> bool:
    model_cfg = cfg.get("model", {}) or {}
    from_sdf = bool(model_cfg.get("sample_property_condition_from_sdf", False))
    if args.property_condition_from_sdf is not None:
        from_sdf = bool(args.property_condition_from_sdf)
    if from_sdf and not _property_condition_enabled(args, cfg):
        raise ValueError("SDF-derived property conditioning requires model.enable_property_condition or --property-condition")
    return bool(from_sdf)


def _resolve_property_condition_values(args, cfg: dict) -> list[float] | None:
    model_cfg = cfg.get("model", {}) or {}
    if _resolve_property_condition_from_sdf(args, cfg):
        return None
    if not _property_condition_enabled(args, cfg):
        return None

    values = None
    if args.property_condition_values:
        raw = str(args.property_condition_values).strip()
        if raw.startswith("["):
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                raise ValueError("--property-condition-values JSON payload must be a list")
            values = parsed
        else:
            values = [v for v in raw.replace(";", ",").split(",") if v.strip()]
    if values is None:
        values = model_cfg.get("sample_property_condition")
    if values is None:
        target_qed = float(args.target_qed if args.target_qed is not None else model_cfg.get("sample_target_qed", 0.75))
        target_sa = float(args.target_sa if args.target_sa is not None else model_cfg.get("sample_target_sa", 2.8))
        target_lipinski = float(
            args.target_lipinski
            if args.target_lipinski is not None
            else model_cfg.get("sample_target_lipinski", 1.0)
        )
        values = [target_qed, _sa_to_good(target_sa), target_lipinski]
    values = [float(v) for v in values]
    expected_dim = _property_condition_dim(cfg)
    if len(values) != expected_dim:
        raise ValueError(f"property condition has {len(values)} values but model expects {expected_dim}")
    return values


def _resolve_oracle_motif_condition_from_sdf(args, cfg: dict) -> bool:
    model_cfg = cfg.get("model", {}) or {}
    from_sdf = bool(model_cfg.get("sample_motif_condition_from_sdf", False))
    if args.oracle_motif_condition_from_sdf is not None:
        from_sdf = bool(args.oracle_motif_condition_from_sdf)
    if not from_sdf:
        return False
    if not bool(model_cfg.get("enable_motif_topology_bias", False)):
        raise ValueError("Oracle motif conditioning requires model.enable_motif_topology_bias=True")
    if not bool(model_cfg.get("motif_topology_bias_use_gt_labels", False)):
        raise ValueError("Oracle motif conditioning requires model.motif_topology_bias_use_gt_labels=True")
    if int(model_cfg.get("motif_dim", 0)) <= 0:
        raise ValueError("Oracle motif conditioning requires model.motif_dim > 0")
    if not model_cfg.get("motif_vocab_path"):
        raise ValueError("Oracle motif conditioning requires model.motif_vocab_path")
    return True


def _motif_condition_dim(cfg: dict) -> int:
    model_cfg = cfg.get("model", {}) or {}
    return int(model_cfg.get("motif_dim", 0))


def _motif_vocab_path(cfg: dict) -> str:
    model_cfg = cfg.get("model", {}) or {}
    return str(model_cfg.get("motif_vocab_path") or "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch protein-conditioned generation test.")
    ap.add_argument("--ckpt", required=True, help="Checkpoint path.")
    ap.add_argument("--list", default=None, help="Protein list: protein_density<TAB>ligand_density<TAB>ligand.sdf. Defaults to checkpoint config data.train_list.")
    ap.add_argument("--out", default="results3/test_generate_protein", help="Output directory.")
    ap.add_argument("--item-start", type=int, default=0, help="Start offset into the protein test list, for split/continuation runs.")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap on number of test items.")
    ap.add_argument("--batch-items", type=int, default=1, help="How many protein conditions to merge into one sampling batch.")
    ap.add_argument("--num-mols-per-item", type=int, default=1, help="How many molecules to generate for each protein condition.")
    ap.add_argument("--seed", type=int, default=None, help="Optional sampling seed override; defaults to checkpoint config seed.")
    ap.add_argument("--steps", type=int, default=None, help="Sampling steps.")
    ap.add_argument("--guidance-scale", type=float, default=1.0, help="CFG guidance scale.")
    ap.add_argument("--property-condition", action=argparse.BooleanOptionalAction, default=None, help="Use model-side property conditioning when supported by the checkpoint.")
    ap.add_argument("--property-condition-from-sdf", action=argparse.BooleanOptionalAction, default=None, help="Use each input ligand SDF to build a per-item property condition vector.")
    ap.add_argument("--property-condition-values", type=str, default=None, help="Comma-separated or JSON list property condition vector used when --no-property-condition-from-sdf is set.")
    ap.add_argument("--oracle-motif-condition-from-sdf", action=argparse.BooleanOptionalAction, default=None, help="Use each input ligand SDF motif labels as an oracle motif topology condition.")
    ap.add_argument("--oracle-reference-atom-types-from-sdf", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic: force generated atom-type logits to the input ligand SDF heavy-atom sequence.")
    ap.add_argument("--oracle-reference-bond-topology-from-sdf", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic: force generated bond/topology logits to the input ligand SDF complete-graph bond labels.")
    ap.add_argument("--oracle-reference-discrete-init", choices=["random", "noisy_reference", "reference"], default="noisy_reference", help="Initial discrete state used when oracle atom types or bond topology are enabled.")
    ap.add_argument("--target-qed", type=float, default=None, help="Target QED for property-conditioned sampling.")
    ap.add_argument("--target-sa", type=float, default=None, help="Target SA score for property-conditioned sampling; lower is better.")
    ap.add_argument("--target-lipinski", type=float, default=None, help="Target Lipinski pass flag for property-conditioned sampling.")
    ap.add_argument("--sample-step-mode", choices=["posterior", "renoise_clean"], default=None, help="Sampling update rule. Defaults to checkpoint config.")
    ap.add_argument(
        "--discrete-sample-impl",
        choices=["legacy_buggy_gumbel", "fixed_gumbel"],
        default=None,
        help="Discrete categorical sampler implementation. Defaults to checkpoint config.",
    )
    ap.add_argument(
        "--discrete-init-mode",
        choices=["dense_random", "no_bond_sparse", "no_bond_sparse_matched_rng"],
        default=None,
        help="Discrete initialization mode for the starting edge state. Defaults to checkpoint config.",
    )
    ap.add_argument("--step-schedule", choices=["uniform", "late_dense"], default="uniform", help="Subsampled timestep schedule used when --steps is smaller than the training diffusion horizon.")
    ap.add_argument("--edge-distance-prior-strength", type=float, default=0.0, help="Add distance-based prior to edge logits during sampling.")
    ap.add_argument("--molecule-prior-guidance", action=argparse.BooleanOptionalAction, default=False, help="Apply a lightweight molecule-level prior to late edge logits during sampling.")
    ap.add_argument("--molecule-prior-start-t", type=int, default=80, help="Only apply molecule-prior edge guidance once current timestep is at or below this value.")
    ap.add_argument("--molecule-prior-valence-strength", type=float, default=0.0, help="Penalty strength for valence-violating positive edge logits.")
    ap.add_argument("--molecule-prior-ring-strength", type=float, default=0.0, help="Penalty strength for small/complex ring-closure positive edge logits.")
    ap.add_argument("--molecule-prior-bridge-strength", type=float, default=0.0, help="Penalty strength for bridge/spiro-like ring-closure positive edge logits.")
    ap.add_argument("--molecule-prior-bond-budget-strength", type=float, default=0.0, help="Penalty strength for late graphs with more positive edges than the atom-count-based ring budget.")
    ap.add_argument("--molecule-prior-bond-budget-ring-scale", type=float, default=0.12, help="Target ring budget slope versus heavy atom count for molecule-prior bond budget guidance.")
    ap.add_argument("--molecule-prior-bond-budget-ring-bias", type=float, default=0.10, help="Target ring budget intercept for molecule-prior bond budget guidance.")
    ap.add_argument("--molecule-prior-bond-budget-ring-min", type=float, default=1.0, help="Minimum target ring budget for molecule-prior bond budget guidance.")
    ap.add_argument("--molecule-prior-bond-budget-ring-max", type=float, default=5.0, help="Maximum target ring budget for molecule-prior bond budget guidance.")
    ap.add_argument("--molecule-prior-atom-composition-strength", type=float, default=0.0, help="Strength for train-druglike atom-composition logit guidance during late sampling.")
    ap.add_argument("--molecule-prior-aromatic-strength", type=float, default=0.0, help="Strength for aromatic-bond-fraction logit guidance during late sampling.")
    ap.add_argument("--molecule-prior-aromatic-target-fraction", type=float, default=0.45, help="Target aromatic fraction among positive bonds for aromatic molecule-prior guidance.")
    ap.add_argument("--learned-chemistry-prior", default=None, help="Optional JSON pair/distance prior fitted from real ligand SDFs.")
    ap.add_argument("--learned-chemistry-prior-strength", type=float, default=0.0, help="Strength for learned chemistry prior edge-logit guidance.")
    ap.add_argument("--learned-chemistry-prior-start-t", type=int, default=80, help="Only apply learned chemistry prior once current timestep is at or below this value.")
    ap.add_argument("--learned-chemistry-prior-min-pair-count", type=int, default=3, help="Minimum pair/bond observations before using pair-specific learned statistics.")
    ap.add_argument("--max-radius", type=float, default=None, help="Optional max radius clamp.")
    ap.add_argument("--no-project-center", action="store_true", help="Disable per-step centering.")
    ap.add_argument("--stepwise-repair", action=argparse.BooleanOptionalAction, default=None, help="Enable repair inside renoise_clean unroll. Defaults to on for renoise_clean.")
    ap.add_argument("--stepwise-repair-proj-steps", type=int, default=1, help="Geometry projection steps used inside stepwise renoise_clean repair.")
    ap.add_argument("--stepwise-repair-proj-strength", type=float, default=0.15, help="Geometry projection strength used inside stepwise renoise_clean repair.")
    ap.add_argument("--stepwise-repair-ring-aware", action=argparse.BooleanOptionalAction, default=False, help="Preserve non-aromatic ring reference angles and avoid non-aromatic ring planar torsion updates.")
    ap.add_argument("--stepwise-repair-min-ring-size", type=int, default=0, help="Break predicted cycles smaller than this size during stepwise graph repair; 0 disables small-ring repair.")
    ap.add_argument("--stepwise-repair-min-ring-start-t", type=int, default=40, help="Only apply stepwise small-ring repair once current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-max-small-cycle-breaks", type=int, default=-1, help="Maximum small-cycle edge deletions per graph per stepwise repair call; -1 keeps unlimited behavior.")
    ap.add_argument("--stepwise-repair-adaptive-extra-proj", action=argparse.BooleanOptionalAction, default=False, help="Run extra short-bond-only projection iterations for low-timestep risk graphs.")
    ap.add_argument("--stepwise-repair-extra-proj-steps", type=int, default=2, help="Maximum short-bond-only projection iterations after the base projection.")
    ap.add_argument("--stepwise-repair-extra-proj-start-t", type=int, default=60, help="Only allow adaptive extra projection once the current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-short-bond-trigger", type=float, default=0.78, help="Minimum bonded/reference length ratio that activates adaptive extra projection.")
    ap.add_argument("--stepwise-repair-short-bond-target", type=float, default=0.82, help="Conservative bonded/reference length ratio targeted by adaptive extra projection.")
    ap.add_argument("--stepwise-repair-long-bond-proj", action=argparse.BooleanOptionalAction, default=False, help="Run a late non-ring long-bond-only projection inside stepwise repair.")
    ap.add_argument("--stepwise-repair-long-bond-steps", type=int, default=1, help="Maximum long-bond-only projection iterations.")
    ap.add_argument("--stepwise-repair-long-bond-start-t", type=int, default=20, help="Only allow long-bond projection once current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-long-bond-strength", type=float, default=0.10, help="Endpoint correction strength for long bonds.")
    ap.add_argument("--stepwise-repair-long-bond-trigger", type=float, default=1.25, help="Bonded/reference length ratio that activates long-bond projection.")
    ap.add_argument("--stepwise-repair-long-bond-target", type=float, default=1.22, help="Conservative bonded/reference length ratio targeted for long bonds.")
    ap.add_argument("--stepwise-repair-angle-outlier-proj", action=argparse.BooleanOptionalAction, default=False, help="Run late angle-outlier-only projection inside stepwise renoise_clean repair.")
    ap.add_argument("--stepwise-repair-angle-outlier-steps", type=int, default=1, help="Maximum angle-outlier-only projection iterations after the base/short-bond projection.")
    ap.add_argument("--stepwise-repair-angle-outlier-start-t", type=int, default=40, help="Only allow angle-outlier projection once current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-angle-outlier-strength", type=float, default=0.05, help="Small correction strength for angle-outlier-only projection.")
    ap.add_argument("--stepwise-repair-angle-outlier-threshold-deg", type=float, default=20.0, help="Only correct local bond angles with absolute deviation above this threshold.")
    ap.add_argument("--stepwise-repair-protein-clearance-gate", action=argparse.BooleanOptionalAction, default=False, help="Accept angle-outlier stepwise repair only when protein VDW clearance is not degraded.")
    ap.add_argument("--stepwise-repair-clearance-tolerance", type=float, default=0.02, help="Allowed protein-clearance degradation in Angstrom before gated angle repair is rejected.")
    ap.add_argument("--stepwise-repair-clearance-max-atoms", type=int, default=256, help="Maximum nearest/local protein atoms per graph used by the stepwise angle-clearance gate.")
    ap.add_argument("--stepwise-repair-clearance-radius", type=float, default=6.0, help="Protein atom radius around the ligand used by the stepwise angle-clearance gate before top-k trimming.")
    ap.add_argument("--stepwise-repair-pose-preserving-angle", action=argparse.BooleanOptionalAction, default=False, help="Kabsch-align angle-repair candidates back to the base ligand pose before clearance gating.")
    ap.add_argument("--stepwise-repair-pose-max-center-shift", type=float, default=0.05, help="Maximum accepted candidate-vs-base ligand center shift after pose-preserving angle repair.")
    ap.add_argument("--stepwise-repair-pose-max-kabsch-rmsd", type=float, default=0.25, help="Maximum accepted candidate-vs-base Kabsch-aligned RMSD for pose-preserving angle repair.")
    ap.add_argument("--stepwise-repair-pose-bond-ratio-tolerance", type=float, default=0.02, help="Allowed degradation in minimum bonded/reference length ratio for pose-preserving angle repair.")
    ap.add_argument("--stepwise-repair-start-t", type=int, default=300, help="Only start stepwise repair once current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-every", type=int, default=2, help="Repair cadence in the mid-noise regime once repair is enabled.")
    ap.add_argument("--stepwise-repair-late-threshold-t", type=int, default=80, help="Timesteps at or below this threshold use the late repair cadence.")
    ap.add_argument("--stepwise-repair-late-every", type=int, default=1, help="Repair cadence in the late low-noise regime.")
    ap.add_argument("--pocket-guidance", action=argparse.BooleanOptionalAction, default=False, help="Apply pocket excluded/contact/boundary guidance during sampling.")
    ap.add_argument("--pocket-guidance-start-t", type=int, default=300, help="Only apply pocket guidance once current timestep is at or below this value.")
    ap.add_argument("--pocket-clash-strength", type=float, default=0.0, help="Strength for pushing atoms out of protein excluded volume.")
    ap.add_argument("--pocket-contact-strength", type=float, default=0.0, help="Strength for weak attraction toward pocket contact shell.")
    ap.add_argument("--pocket-boundary-strength", type=float, default=0.0, help="Strength for pulling atoms back inside pocket boundary.")
    ap.add_argument("--clashsafe-guidance", action=argparse.BooleanOptionalAction, default=False, help="Apply ligand-support/protein-clash coordinate projection during sampling.")
    ap.add_argument("--clashsafe-ligand-strength", type=float, default=0.0, help="Strength for pulling low-density tail atoms back into ligand density support.")
    ap.add_argument("--clashsafe-clash-strength", type=float, default=0.0, help="Strength for repelling atoms from protein excluded volume.")
    ap.add_argument("--clashsafe-boundary-strength", type=float, default=0.0, help="Strength for keeping atoms inside the pocket support boundary.")
    ap.add_argument("--clashsafe-anchor-strength", type=float, default=0.0, help="Dampen movement of high ligand-density non-clashing atoms.")
    ap.add_argument("--clashsafe-max-step", type=float, default=0.15, help="Maximum clashsafe coordinate displacement per sampling step in Angstrom.")
    ap.add_argument("--clashsafe-tail-density-threshold", type=float, default=0.20, help="Ligand density threshold below which atoms are treated as tail atoms.")
    ap.add_argument("--atom-clash-projection", action=argparse.BooleanOptionalAction, default=False, help="Project generated atoms out of pocket.cif protein atom VDW clashes during sampling.")
    ap.add_argument("--atom-clash-strength", type=float, default=0.0, help="Strength for atom-level protein clash projection.")
    ap.add_argument("--atom-clash-max-step", type=float, default=0.15, help="Maximum atom-level clash projection displacement per sampling step in Angstrom.")
    ap.add_argument("--atom-clash-margin", type=float, default=0.25, help="Allowed VDW overlap tolerance for atom-level protein clash projection.")
    ap.add_argument("--atom-clash-bond-preserve-strength", type=float, default=0.0, help="Smooth atom-clash displacement across high-confidence bonds.")
    ap.add_argument("--atom-clash-bond-preserve-min-prob", type=float, default=0.35, help="Minimum predicted bond probability for atom-clash bond-preserve smoothing.")
    ap.add_argument("--atom-clash-bond-preserve-rounds", type=int, default=1, help="Number of pre-rigid bond-preserve smoothing rounds.")
    ap.add_argument("--atom-clash-fragment-rigid-strength", type=float, default=0.0, help="Blend active high-confidence bonded fragments toward a shared clash displacement.")
    ap.add_argument("--atom-clash-fragment-rigid-min-prob", type=float, default=0.45, help="Minimum predicted bond probability for active-fragment rigidification.")
    ap.add_argument("--atom-clash-fragment-rigid-mode", choices=["active_component"], default="active_component", help="Fragment-rigid projection mode.")
    ap.add_argument("--atom-clash-fragment-rigid-max-size", type=int, default=6, help="Maximum active fragment size for rigidification.")
    ap.add_argument("--atom-clash-fragment-rigid-min-active-fraction", type=float, default=1.0, help="Minimum active atom fraction inside a rigidified fragment.")
    ap.add_argument("--atom-clash-post-rigid-bond-preserve-strength", type=float, default=0.0, help="Smooth displacement over high-confidence bonds after active-fragment rigidification.")
    ap.add_argument("--atom-clash-post-rigid-bond-preserve-min-prob", type=float, default=0.35, help="Minimum predicted bond probability for post-rigid bond-preserve smoothing.")
    ap.add_argument("--atom-clash-post-rigid-bond-preserve-rounds", type=int, default=1, help="Number of post-rigid bond-preserve smoothing rounds.")
    ap.add_argument("--post-repair-atom-clash-projection", action=argparse.BooleanOptionalAction, default=False, help="Apply a small protein atom clash projection after stepwise repair and before renoise.")
    ap.add_argument("--post-repair-atom-clash-strength", type=float, default=0.0, help="Strength for the post-stepwise-repair protein atom clash projection.")
    ap.add_argument("--post-repair-atom-clash-max-step", type=float, default=0.10, help="Maximum coordinate displacement per post-stepwise-repair clash projection in Angstrom.")
    ap.add_argument("--post-repair-atom-clash-start-t", type=int, default=120, help="Only apply post-stepwise-repair clash projection once current timestep is at or below this value.")
    ap.add_argument("--post-repair-atom-clash-accept-gate", action=argparse.BooleanOptionalAction, default=False, help="Accept post-repair atom clash projection per graph only when geometry and pose proxies do not degrade.")
    ap.add_argument("--post-repair-accept-bond-ratio-tol", type=float, default=0.005, help="Allowed degradation in minimum bonded/reference length ratio for gated post-repair atom clash projection.")
    ap.add_argument("--post-repair-accept-max-bond-ratio-tol", type=float, default=0.010, help="Allowed increase in maximum bonded/reference length ratio for gated post-repair atom clash projection.")
    ap.add_argument("--post-repair-accept-nonbonded-clash-tol", type=float, default=0.0, help="Allowed increase in nonbonded minimum-distance clash proxy for gated post-repair atom clash projection.")
    ap.add_argument("--post-repair-accept-max-center-shift", type=float, default=0.05, help="Maximum accepted ligand center shift for gated post-repair atom clash projection.")
    ap.add_argument("--post-repair-accept-max-kabsch-rmsd", type=float, default=0.25, help="Maximum accepted Kabsch-aligned RMSD for gated post-repair atom clash projection.")
    ap.add_argument("--post-repair-accept-protein-tol", type=float, default=0.0, help="Allowed degradation in protein VDW signed-distance for gated post-repair atom clash projection.")
    ap.add_argument("--renoise-rigid-guidance", action=argparse.BooleanOptionalAction, default=False, help="Apply graph-level rigid pocket guidance inside renoise_clean sampling.")
    ap.add_argument("--renoise-rigid-state-mode", choices=["offset", "center_state"], default="offset", help="Apply rigid guidance as a legacy output offset or write it into the DeCoDe clean center state.")
    ap.add_argument("--renoise-rigid-state-transport-mode", choices=["resample", "rigid_transport"], default="resample", help="Re-noise the guided clean state directly or transport the same next-state center/structure noise through the accepted rigid transform.")
    ap.add_argument("--renoise-rigid-apply-final", action=argparse.BooleanOptionalAction, default=True, help="Allow renoise rigid guidance on the final t=0 clean state.")
    ap.add_argument("--renoise-rigid-guidance-start-t", type=int, default=120, help="Only apply renoise rigid guidance once current timestep is at or below this value.")
    ap.add_argument("--renoise-rigid-ligand-strength", type=float, default=0.0, help="Whole-molecule pull back toward ligand density support during renoise.")
    ap.add_argument("--renoise-rigid-clash-strength", type=float, default=0.0, help="Whole-molecule repulsion from protein excluded volume during renoise.")
    ap.add_argument("--renoise-rigid-boundary-strength", type=float, default=0.0, help="Whole-molecule pull back inside pocket boundary during renoise.")
    ap.add_argument("--renoise-rigid-max-step", type=float, default=0.05, help="Maximum graph-level renoise rigid translation per sampling step in Angstrom.")
    ap.add_argument("--renoise-rigid-tail-density-threshold", type=float, default=0.20, help="Ligand density threshold for graph-level support pullback during renoise.")
    ap.add_argument("--renoise-rigid-atom-clash-strength", type=float, default=0.0, help="Fraction of max-step used by exact protein-atom VDW candidate search.")
    ap.add_argument("--renoise-rigid-atom-clash-margin", type=float, default=0.25, help="Allowed VDW overlap tolerance for rigid atom candidate scoring.")
    ap.add_argument("--renoise-rigid-atom-direction-count", type=int, default=26, help="Number of fixed directions used by rigid atom candidate search.")
    ap.add_argument("--renoise-rigid-atom-worst-weight", type=float, default=1.0, help="Weight on the worst ligand-atom overlap during rigid candidate scoring.")
    ap.add_argument("--renoise-rigid-atom-final-iterations", type=int, default=1, help="Rigid atom candidate iterations applied after the final stepwise repair.")
    ap.add_argument("--renoise-rigid-state-max-rotation-deg", type=float, default=0.0, help="Maximum rigid rotation tested inside each renoise center-state decode update.")
    ap.add_argument("--renoise-rigid-state-rotation-start-t", type=int, default=40, help="Only apply in-loop rigid rotation once the current timestep is at or below this value.")
    ap.add_argument("--renoise-rigid-state-rotation-min-translation", type=float, default=0.0, help="Require this cumulative accepted center translation before enabling in-loop rotation.")
    ap.add_argument("--renoise-rigid-atom-max-rotation-deg", type=float, default=0.0, help="Maximum rigid rotation angle tested per final candidate iteration.")
    ap.add_argument("--renoise-rigid-atom-clearance-scale", type=float, default=0.0, help="Optional exact final VDW clearance target as a fraction of summed PoseBusters radii.")
    ap.add_argument("--renoise-rigid-atom-clearance-max-step", type=float, default=0.0, help="Maximum one-shot rigid translation allowed for exact final clearance.")
    ap.add_argument("--final-atom-rigid-guidance", action=argparse.BooleanOptionalAction, default=True, help="Apply generation-complete atom rigid search/clearance postprocessing.")
    ap.add_argument("--no-repair", action="store_true", help="Disable final topology repair.")
    ap.add_argument("--repair-max-ring-size", type=int, default=7, help="Break repaired rings larger than this size.")
    ap.add_argument("--final-repair-proj-steps", type=int, default=1, help="Geometry projection steps used in final post-sampling repair.")
    ap.add_argument("--final-repair-proj-strength", type=float, default=0.15, help="Geometry projection strength used in final post-sampling repair.")
    ap.add_argument("--final-rigid-pose-head", action=argparse.BooleanOptionalAction, default=False, help="Apply the learned rigid pose head after final repair and before SDF export.")
    ap.add_argument("--final-rigid-pose-iterations", type=int, default=1, help="Number of final learned rigid pose refinement iterations.")
    ap.add_argument("--final-rigid-pose-strength", type=float, default=1.0, help="Multiplier for each final learned rigid pose delta.")
    ap.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=None, help="Load EMA weights when available.")
    ap.add_argument("--enable-protein-condition", action=argparse.BooleanOptionalAction, default=True, help="Use protein density branch during atom-count prediction and sampling.")
    ap.add_argument("--zero-ligand-density", action=argparse.BooleanOptionalAction, default=False, help="Use zero ligand density as model condition while keeping ligand density only for evaluation.")
    ap.add_argument(
        "--ligand-ed-blur-sigma",
        type=float,
        default=0.0,
        help="Fixed Gaussian blur sigma applied only to the ligand ED condition before sampling; 0 keeps clean ED. Units match the training augmentation grid kernel.",
    )
    ap.add_argument("--ligand-pocket-overlap-mask", action=argparse.BooleanOptionalAction, default=False, help="Softly suppress ligand ED where it overlaps strong pocket density before sampling.")
    ap.add_argument("--overlap-mask-protein-threshold", type=float, default=0.10, help="Pocket density threshold for ligand-pocket overlap masking.")
    ap.add_argument("--overlap-mask-ligand-keep-threshold", type=float, default=0.40, help="Do not suppress ligand voxels above this density during overlap masking.")
    ap.add_argument("--overlap-mask-alpha", type=float, default=0.50, help="Suppression strength for ligand-pocket overlap masking.")
    ap.add_argument("--predict-atom-count", action=argparse.BooleanOptionalAction, default=True, help="Predict heavy atom count from ligand/protein condition.")
    ap.add_argument("--use-gt-atom-count", action=argparse.BooleanOptionalAction, default=False, help="Use ground-truth heavy atom count from ligand SDF instead of prediction.")
    ap.add_argument("--atom-count", type=int, default=None, help="Fixed heavy atom count override.")
    ap.add_argument("--atom-count-mode", choices=["argmax", "sample"], default="argmax", help="How to pick atom count from the predicted distribution.")
    ap.add_argument("--atom-count-direct-argmax", action=argparse.BooleanOptionalAction, default=False, help="Use the size-head argmax directly without generating or scoring atom-count candidates.")
    ap.add_argument("--atom-count-direct-expected-floor", action=argparse.BooleanOptionalAction, default=False, help="Use floor of the size-head expected count directly without generating or scoring atom-count candidates.")
    ap.add_argument("--atom-count-temperature", type=float, default=1.0, help="Temperature for atom-count sampling.")
    ap.add_argument("--atom-count-topk", type=int, default=3, help="Evaluate top-k predicted atom counts with chemistry-aware repaired quick samples.")
    ap.add_argument("--atom-count-candidate-samples", type=int, default=2, help="Quick samples per atom-count candidate.")
    ap.add_argument("--atom-count-offset", type=int, default=0, help="Fixed calibration offset applied after predicted atom-count selection.")
    ap.add_argument("--atom-count-calibrator", default=None, help="Optional JSON count calibrator fitted from train/val labels.")
    ap.add_argument("--atom-count-ed-regressor", default=None, help="Optional raw-ED single-count regressor artifact; bypasses size-head candidate selection.")
    ap.add_argument("--atom-count-min", type=int, default=None, help="Optional lower bound for predicted atom count.")
    ap.add_argument("--atom-count-max", type=int, default=None, help="Optional upper bound for predicted atom count.")
    ap.add_argument("--rdkit-metrics", action=argparse.BooleanOptionalAction, default=True, help="Compute RDKit molecular quality metrics.")
    ap.add_argument("--diversity-pairs", type=int, default=2000, help="Number of random fingerprint pairs used for diversity estimation.")
    ap.add_argument("--shuffle-protein-condition", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic only: feed a mismatched protein density/atom condition while evaluating against the original pocket.")
    ap.add_argument("--shuffle-protein-offset", type=int, default=1, help="Deterministic item offset used with --shuffle-protein-condition.")
    ap.add_argument("--mismatched-protein-ed-offset", type=int, default=0, help="Use a mismatched protein ED volume for learned conditioning while retaining true protein coordinates and true-pocket sampler guidance.")
    ap.add_argument("--masked-fragment-generation", action=argparse.BooleanOptionalAction, default=False, help="Enable V119 same-count same-index masked local regeneration.")
    ap.add_argument("--v119-mask-manifest", default=None, help="JSONL mask manifest produced by scripts/build_v119_mask_manifest.py.")
    ap.add_argument("--v119-mask-mode", default=None, help="Optional mask_mode filter for the V119 mask manifest.")
    ap.add_argument("--v119-freeze-fixed-atoms", action=argparse.BooleanOptionalAction, default=True, help="Restore V119 fixed atoms/types and fixed/boundary bonds during sampling and final repair.")
    ap.add_argument("--v119-require-usable-mask", action=argparse.BooleanOptionalAction, default=True, help="Skip samples whose selected V119 mask is not marked usable.")
    ap.add_argument("--v119-inpaint-init-reference", action=argparse.BooleanOptionalAction, default=False, help="Initialize generated V119 atom slots from noised reference fragment instead of the full random prior.")
    ap.add_argument("--v119-inpaint-start-t", type=int, default=None, help="Initial diffusion timestep for V119 reference inpainting; defaults to the model's final timestep.")
    ap.add_argument("--v119-inpaint-discrete-init", choices=["random", "noisy_reference", "reference"], default="noisy_reference", help="How to initialize generated atom and edge categories for V119 reference inpainting.")
    ap.add_argument("--v119-final-fragment-connectivity-repair", action=argparse.BooleanOptionalAction, default=False, help="After final V119 fixed-state restore, add a small number of geometry/probability-gated generated-generated bonds to reconnect disconnected generated fragments.")
    ap.add_argument("--v119-final-fragment-connectivity-max-added-bonds", type=int, default=2, help="Maximum generated-generated bridge bonds added per molecule by the final V119 fragment connectivity repair.")
    ap.add_argument("--v119-final-fragment-connectivity-min-bond-prob", type=float, default=0.10, help="Minimum model probability for a bridge bond candidate.")
    ap.add_argument("--v119-final-fragment-connectivity-min-score", type=float, default=0.18, help="Minimum combined probability/geometry score for a bridge bond candidate.")
    ap.add_argument("--v119-final-fragment-connectivity-min-distance-ratio", type=float, default=0.70, help="Minimum candidate bond length/reference length ratio.")
    ap.add_argument("--v119-final-fragment-connectivity-max-distance-ratio", type=float, default=1.30, help="Maximum candidate bond length/reference length ratio.")
    ap.add_argument("--v119-final-fragment-connectivity-bond-mode", choices=["single", "model"], default="single", help="Use single bonds only or the model's highest-probability positive bond type for final V119 bridge repair.")
    ap.add_argument("--v119-final-reference-gen-atom-types", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic only: restore reference atom types for V119 generated atoms after final fixed-state restore.")
    ap.add_argument("--v119-final-reference-gen-bonds", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic only: restore reference generated-generated bonds after final V119 fixed-state restore.")
    ap.add_argument("--v119-final-reference-gen-bond-mode", choices=["positive_only", "full_generated_subgraph"], default="positive_only", help="Restore only positive reference generated-generated bonds or the full generated-generated reference subgraph.")
    ap.add_argument("--v120-post-reference-geometry-relax", action=argparse.BooleanOptionalAction, default=False, help="Diagnostic only: after reference atom/bond restoration, relax coordinates under chemical geometry while re-freezing V119 fixed atoms.")
    ap.add_argument("--v120-post-reference-geometry-relax-steps", type=int, default=20, help="Chemical geometry projection steps for V120 post-reference coordinate relaxation.")
    ap.add_argument("--v120-post-reference-geometry-relax-strength", type=float, default=0.08, help="Chemical geometry projection strength for V120 post-reference coordinate relaxation.")
    ap.add_argument("--v120-post-reference-geometry-relax-cycles", type=int, default=1, help="Number of V120 post-reference coordinate-relaxation cycles.")
    ap.add_argument("--v120-post-reference-geometry-relax-min-distance-scale", type=float, default=0.80, help="Nonbonded minimum-distance scale for V120 post-reference coordinate relaxation.")
    ap.add_argument("--v120-post-reference-geometry-relax-ring-aware", action=argparse.BooleanOptionalAction, default=True, help="Use ring-aware angle/torsion handling during V120 post-reference coordinate relaxation.")
    ap.add_argument("--v120-post-reference-short-bond-steps", type=int, default=4, help="Extra V120 short-bond correction steps after geometry relaxation.")
    ap.add_argument("--v120-post-reference-short-bond-strength", type=float, default=0.12, help="Extra V120 short-bond correction strength.")
    ap.add_argument("--v120-post-reference-short-bond-trigger", type=float, default=0.78, help="Relative bond length trigger for V120 short-bond correction.")
    ap.add_argument("--v120-post-reference-short-bond-target", type=float, default=0.82, help="Relative bond length target for V120 short-bond correction.")
    ap.add_argument("--v120-post-reference-long-bond-steps", type=int, default=4, help="Extra V120 long-bond correction steps after geometry relaxation.")
    ap.add_argument("--v120-post-reference-long-bond-strength", type=float, default=0.08, help="Extra V120 long-bond correction strength.")
    ap.add_argument("--v120-post-reference-long-bond-trigger", type=float, default=1.18, help="Relative bond length trigger for V120 long-bond correction.")
    ap.add_argument("--v120-post-reference-long-bond-target", type=float, default=1.12, help="Relative bond length target for V120 long-bond correction.")
    ap.add_argument("--v120-post-reference-angle-steps", type=int, default=4, help="Extra V120 angle-outlier correction steps after geometry relaxation.")
    ap.add_argument("--v120-post-reference-angle-strength", type=float, default=0.035, help="Extra V120 angle-outlier correction strength.")
    ap.add_argument("--v120-post-reference-angle-threshold-deg", type=float, default=30.0, help="Angle error threshold for V120 angle-outlier correction.")
    args = ap.parse_args()
    args._atom_count_calibrator = base.AtomCountCalibrator.load(args.atom_count_calibrator) if args.atom_count_calibrator else None
    atom_count_ed_regressor = EDAtomCountRegressor.load(args.atom_count_ed_regressor) if args.atom_count_ed_regressor else None

    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config")
    if cfg is None:
        raise RuntimeError("Checkpoint missing config.")

    list_path = args.list or ((cfg.get("data", {}) or {}).get("train_list"))
    if not list_path:
        raise RuntimeError("No --list provided and checkpoint config has no data.train_list.")

    sampling_seed = int(args.seed) if args.seed is not None else int(cfg.get("seed", 42))
    seed_all(sampling_seed)
    device = torch.device(os.environ.get("EDMODEL_DEVICE", cfg.get("device", "cuda:0")))

    model = base._build_model_from_config(cfg).to(device)
    has_ema = state.get("model_ema") is not None
    use_ema = bool(args.use_ema) if args.use_ema is not None else bool(has_ema)
    model.load_state_dict(state["model_ema"] if use_ema and has_ema else state["model"], strict=False)
    if args.sample_step_mode is not None:
        model.sample_step_mode = str(args.sample_step_mode)
    if args.discrete_sample_impl is not None:
        model.set_discrete_sample_impl(str(args.discrete_sample_impl))
    if args.discrete_init_mode is not None:
        model.set_discrete_init_mode(str(args.discrete_init_mode))
    model.eval()
    # Reset after model construction and checkpoint loading so paired arms are
    # independent of optional modules consuming random draws during init.
    seed_all(sampling_seed)
    print(f"Loaded {'EMA' if use_ema and has_ema else 'raw'} weights from checkpoint")
    print(f"Sample step mode: {model.sample_step_mode}")
    print(f"Discrete sample impl: {model.discrete_sample_impl}")
    print(f"Discrete init mode: {model.discrete_init_mode}")
    print(f"Protein condition: {'on' if args.enable_protein_condition else 'off'}")
    print(f"Zero ligand density condition: {'on' if args.zero_ligand_density else 'off'}")
    property_condition_from_sdf = _resolve_property_condition_from_sdf(args, cfg)
    property_condition_dim = _property_condition_dim(cfg)
    property_condition_values = _resolve_property_condition_values(args, cfg)
    if property_condition_from_sdf:
        print(f"Property condition: from_sdf dim={property_condition_dim}")
    else:
        print(f"Property condition: {property_condition_values if property_condition_values is not None else 'off'}")
    oracle_motif_condition_from_sdf = _resolve_oracle_motif_condition_from_sdf(args, cfg)
    motif_condition_dim = _motif_condition_dim(cfg)
    motif_vocab = _motif_vocab_path(cfg)
    print(
        "Oracle motif condition: "
        f"{'from_sdf' if oracle_motif_condition_from_sdf else 'off'}"
        + (f" dim={motif_condition_dim}" if oracle_motif_condition_from_sdf else "")
    )
    print(
        "Oracle discrete reference: "
        f"atom_types={'on' if args.oracle_reference_atom_types_from_sdf else 'off'} "
        f"bond_topology={'on' if args.oracle_reference_bond_topology_from_sdf else 'off'} "
        f"init={args.oracle_reference_discrete_init}"
    )
    learned_chemistry_prior = None
    if args.learned_chemistry_prior and float(args.learned_chemistry_prior_strength) > 0.0:
        prior_path = Path(args.learned_chemistry_prior)
        learned_chemistry_prior = json.loads(prior_path.read_text())
        print(
            "Learned chemistry prior: "
            f"{prior_path} strength={float(args.learned_chemistry_prior_strength):.3f} "
            f"start_t={int(args.learned_chemistry_prior_start_t)}"
        )
    elif args.learned_chemistry_prior:
        print("Learned chemistry prior: off (strength <= 0)")

    data_cfg = cfg.get("data", {}) or {}
    density_kwargs = {
        "axis_order": str(data_cfg.get("density_axis_order", "dhw")),
        "normalize": bool(data_cfg.get("normalize_density", True)),
        "norm_mode": str(data_cfg.get("density_norm_mode", "sample_max")),
        "global_scale": float(data_cfg.get("density_global_scale", 2.3)),
    }
    print(f"Protein test list: {list_path}")

    v119_masks = None
    if bool(args.masked_fragment_generation):
        if not args.v119_mask_manifest:
            raise RuntimeError("--masked-fragment-generation requires --v119-mask-manifest")
        v119_masks = _load_v119_mask_manifest(str(args.v119_mask_manifest), args.v119_mask_mode)
        all_items = _load_protein_items(str(list_path), None, item_start=int(args.item_start))
        filtered_items = []
        skipped_missing = 0
        skipped_unusable = 0
        for item in all_items:
            mask = v119_masks.get(_sample_id_from_sdf(item.sdf_path))
            if mask is None:
                skipped_missing += 1
                continue
            if bool(args.v119_require_usable_mask) and not bool(mask.get("usable", False)):
                skipped_unusable += 1
                continue
            filtered_items.append(item)
        if args.max_items is not None:
            filtered_items = filtered_items[: int(args.max_items)]
        items = filtered_items
        if not items:
            raise RuntimeError("No protein items remain after V119 mask filtering.")
        print(
            "V119 masked generation: on "
            f"(masks={len(v119_masks)}, selected_items={len(items)}, "
            f"skipped_missing={skipped_missing}, skipped_unusable={skipped_unusable})"
        )
        print("V119 atom count: forced to GT heavy atom count for same-index A0")
    else:
        items = _load_protein_items(str(list_path), args.max_items, item_start=int(args.item_start))
    full_items = _load_protein_items(str(list_path), None) if int(args.mismatched_protein_ed_offset) else None
    protein_condition_items = items
    if bool(args.shuffle_protein_condition):
        if len(items) < 2:
            raise RuntimeError("--shuffle-protein-condition requires at least two items.")
        offset = int(args.shuffle_protein_offset) % len(items)
        if offset == 0:
            offset = 1
        protein_condition_items = items[offset:] + items[:offset]
        print(f"Shuffled protein condition: on (offset={offset})")

    ensure_dir(args.out)
    sdf_dir = os.path.join(args.out, "sdf")
    ensure_dir(sdf_dir)
    sdf_raw_dir = os.path.join(args.out, "sdf_raw")
    if not bool(args.no_repair):
        ensure_dir(sdf_raw_dir)
    summary_path = os.path.join(args.out, "summary.jsonl")
    metrics_path = os.path.join(args.out, "metrics.json")

    rdkit_libs = None
    raw_rdkit_aggregate = None
    repaired_rdkit_aggregate = None
    if args.rdkit_metrics:
        rdkit_libs = base._load_rdkit()
        raw_rdkit_aggregate = base._init_rdkit_aggregate()
        repaired_rdkit_aggregate = base._init_rdkit_aggregate()

    batch_items = max(int(args.batch_items), 1)
    num_mols_per_item = max(int(args.num_mols_per_item), 1)
    raw_density_scores_all: list[float] = []
    repaired_density_scores_all: list[float] = []
    raw_density_best_all: list[float] = []
    repaired_density_best_all: list[float] = []
    final_rigid_mean_delta_norms: list[float] = []
    final_rigid_max_delta_norms: list[float] = []
    v119_fragment_connectivity_graph_stats_all: list[dict[str, float]] = []
    v119_reference_gen_atom_type_stats_all: list[dict[str, float]] = []
    v119_reference_gen_bond_stats_all: list[dict[str, float]] = []
    v120_post_reference_geometry_relax_stats_all: list[dict[str, float]] = []

    with open(summary_path, "w") as summary_file:
        for start_idx in tqdm(range(0, len(items), batch_items), desc="Protein Test Generate", dynamic_ncols=True):
            chunk = items[start_idx : start_idx + batch_items]
            chunk_meta = []
            cond_cctbx_list = []
            eval_ligand_cctbx_list = []
            protein_cctbx_list = []
            protein_guidance_cctbx_list = []
            atom_counts_list = []
            protein_atom_pos_list = []
            rigid_guidance_protein_atom_pos_list = []
            protein_atom_type_list = []
            protein_atom_batch_list = []
            v119_reference_x_list = []
            v119_reference_h_list = []
            v119_reference_edge_type_list = []
            v119_fixed_mask_list = []
            oracle_reference_h_list = []
            oracle_reference_edge_type_list = []
            property_cond_list = []
            motif_cond_list = []

            for item_idx, item in enumerate(chunk, start=start_idx):
                if not item.protein_cctbx_path:
                    raise RuntimeError(f"Protein list item has no protein density path: {item}")
                protein_item = protein_condition_items[item_idx]
                protein_ed_item = protein_item
                if full_items is not None:
                    global_index = int(args.item_start) + int(item_idx)
                    mismatch_index = (global_index + int(args.mismatched_protein_ed_offset)) % len(full_items)
                    protein_ed_item = full_items[mismatch_index]
                if not protein_item.protein_cctbx_path:
                    raise RuntimeError(f"Shuffled protein item has no protein density path: {protein_item}")
                if not protein_ed_item.protein_cctbx_path:
                    raise RuntimeError(f"Mismatched protein ED has no density path: {protein_ed_item}")
                original_ligand_cctbx = load_density_volume(item.cctbx_path, **density_kwargs).to(device)
                condition_ligand_cctbx = original_ligand_cctbx
                if float(args.ligand_ed_blur_sigma) < 0.0:
                    raise ValueError("--ligand-ed-blur-sigma must be >= 0")
                blurred_input_delta = 0.0
                if float(args.ligand_ed_blur_sigma) > 0.0:
                    condition_ligand_cctbx, _ = augment_log1p_ligand_density(
                        condition_ligand_cctbx,
                        probability=1.0,
                        sigma_values=(float(args.ligand_ed_blur_sigma),),
                        sigma_weights=(1.0,),
                        generator=torch.Generator(device=device).manual_seed(0),
                    )
                    blurred_input_delta = float((condition_ligand_cctbx - original_ligand_cctbx).abs().mean().item())
                protein_cctbx = load_density_volume(protein_ed_item.protein_cctbx_path, **density_kwargs).to(device)
                protein_guidance_cctbx = (
                    load_density_volume(item.protein_cctbx_path, **density_kwargs).to(device)
                    if full_items is not None else protein_cctbx
                )
                protein_atom_pos, protein_atom_type = load_protein_atoms_for_item(
                    item,
                    density_shape=tuple(int(v) for v in original_ligand_cctbx.shape[-3:]),
                    grid_extent=float(model.grid_extent),
                    density_axis_order=density_kwargs["axis_order"],
                )
                rigid_guidance_protein_atom_pos, _ = load_protein_atoms_ligand_centered_for_item(
                    item,
                    density_shape=tuple(int(v) for v in original_ligand_cctbx.shape[-3:]),
                    grid_extent=float(model.grid_extent),
                    density_axis_order=density_kwargs["axis_order"],
                )
                protein_atom_pos = protein_atom_pos.to(device)
                rigid_guidance_protein_atom_pos = rigid_guidance_protein_atom_pos.to(device)
                protein_atom_type = protein_atom_type.to(device)
                cond_cctbx = torch.zeros_like(condition_ligand_cctbx) if bool(args.zero_ligand_density) else condition_ligand_cctbx
                if bool(args.ligand_pocket_overlap_mask) and not bool(args.zero_ligand_density):
                    overlap_mask = (
                        (protein_cctbx > float(args.overlap_mask_protein_threshold))
                        & (cond_cctbx < float(args.overlap_mask_ligand_keep_threshold))
                    ).to(dtype=cond_cctbx.dtype)
                    suppress = 1.0 - float(args.overlap_mask_alpha) * overlap_mask
                    cond_cctbx = cond_cctbx * suppress.clamp(0.0, 1.0)
                sample_id = _sample_id_from_sdf(item.sdf_path)
                property_condition_item_values = None
                if property_condition_from_sdf:
                    property_condition_item_values = [
                        float(v)
                        for v in _ligand_property_condition_cached(
                            str(item.sdf_path),
                            int(property_condition_dim),
                        )
                    ]
                motif_condition_item_values = None
                if oracle_motif_condition_from_sdf:
                    motif_condition_item_values = [
                        float(v)
                        for v in _ligand_motif_labels_cached(
                            str(item.sdf_path),
                            motif_vocab,
                            int(motif_condition_dim),
                        )
                    ]

                gt_h, gt_x, gt_adj = read_sdf_remove_h(item.sdf_path)
                gt_atom_count = int(gt_h.numel())
                atom_count_info = None
                oracle_ref_h = gt_h.to(dtype=torch.long) if bool(args.oracle_reference_atom_types_from_sdf) else None
                oracle_ref_edge_type = (
                    _complete_edge_type_from_adj(gt_adj)
                    if bool(args.oracle_reference_bond_topology_from_sdf)
                    else None
                )
                v119_mask = None
                v119_ref_x = None
                v119_ref_h = None
                v119_ref_edge_type = None
                v119_fixed_mask = None
                if oracle_ref_h is not None or oracle_ref_edge_type is not None:
                    selected_n = gt_atom_count
                    atom_count_info = {
                        "selected_n": int(selected_n),
                        "selection_mode": "oracle_discrete_gt_count",
                        "expected_n": float(selected_n),
                        "candidates": [(int(selected_n), 1.0)],
                        "candidate_probs": [1.0],
                        "candidate_scores": [],
                    }
                elif bool(args.masked_fragment_generation):
                    assert v119_masks is not None
                    v119_mask = v119_masks.get(sample_id)
                    if v119_mask is None:
                        raise RuntimeError(f"Missing V119 mask for sample_id={sample_id}")
                    if bool(args.v119_require_usable_mask) and not bool(v119_mask.get("usable", False)):
                        raise RuntimeError(f"V119 mask for sample_id={sample_id} is not usable")
                    if int(v119_mask.get("num_atoms", gt_atom_count)) != gt_atom_count:
                        raise RuntimeError(
                            f"V119 mask atom count {v119_mask.get('num_atoms')} "
                            f"does not match SDF heavy atom count {gt_atom_count} for {sample_id}"
                        )
                    fixed_indices = [int(i) for i in v119_mask.get("fixed_indices", [])]
                    v119_fixed_mask = torch.zeros((gt_atom_count,), dtype=torch.bool)
                    if fixed_indices:
                        v119_fixed_mask[torch.tensor(fixed_indices, dtype=torch.long)] = True
                    if not bool(v119_fixed_mask.any()) or bool(v119_fixed_mask.all()):
                        raise RuntimeError(f"Invalid V119 fixed mask for sample_id={sample_id}")
                    v119_ref_x = gt_x.to(dtype=torch.float32)
                    v119_ref_h = gt_h.to(dtype=torch.long)
                    v119_ref_edge_type = _complete_edge_type_from_adj(gt_adj)
                    selected_n = gt_atom_count
                    atom_count_info = {
                        "selected_n": int(selected_n),
                        "selection_mode": "v119_same_index_gt_count",
                        "expected_n": float(selected_n),
                        "candidates": [(int(selected_n), 1.0)],
                        "candidate_probs": [1.0],
                        "candidate_scores": [],
                    }
                elif args.use_gt_atom_count:
                    selected_n = gt_atom_count
                elif atom_count_ed_regressor is not None:
                    regression = atom_count_ed_regressor.predict_path(item.cctbx_path)
                    selected_n = int(regression["selected_n"])
                    atom_count_info = {
                        "selected_n": selected_n,
                        "selection_mode": "raw_ed_regressor",
                        "expected_n": regression["raw_prediction"],
                        "candidates": [(selected_n, 1.0)],
                        "candidate_probs": [1.0],
                        "candidate_scores": [],
                        "regression": regression,
                    }
                else:
                    selected_n, atom_count_info = base._select_atom_count(
                        model=model,
                        cctbx=cond_cctbx,
                        protein_cctbx=protein_cctbx,
                        protein_atom_pos=protein_atom_pos,
                        protein_atom_type=protein_atom_type,
                        enable_protein_condition=bool(args.enable_protein_condition),
                        args=args,
                    )

                chunk_meta.append(
                    {
                        "item": item,
                        "sample_id": sample_id,
                        "gt_atom_count": gt_atom_count,
                        "selected_n": int(selected_n),
                        "atom_count_info": atom_count_info,
                        "protein_condition_item": protein_ed_item,
                        "protein_guidance_item": item,
                        "ligand_ed_blur_sigma": float(args.ligand_ed_blur_sigma),
                        "ligand_ed_blur_mean_abs_delta": blurred_input_delta,
                        "v119_mask": v119_mask,
                        "oracle_reference_atom_types": bool(oracle_ref_h is not None),
                        "oracle_reference_bond_topology": bool(oracle_ref_edge_type is not None),
                        "property_condition": property_condition_item_values,
                        "motif_condition_active_count": (
                            int(sum(motif_condition_item_values))
                            if motif_condition_item_values is not None
                            else 0
                        ),
                    }
                )
                for _ in range(num_mols_per_item):
                    graph_idx = len(atom_counts_list)
                    cond_cctbx_list.append(cond_cctbx)
                    eval_ligand_cctbx_list.append(original_ligand_cctbx)
                    protein_cctbx_list.append(protein_cctbx)
                    protein_guidance_cctbx_list.append(protein_guidance_cctbx)
                    atom_counts_list.append(int(selected_n))
                    if property_condition_from_sdf:
                        assert property_condition_item_values is not None
                        property_cond_list.append(property_condition_item_values)
                    if oracle_motif_condition_from_sdf:
                        assert motif_condition_item_values is not None
                        motif_cond_list.append(motif_condition_item_values)
                    if oracle_ref_h is not None:
                        oracle_reference_h_list.append(oracle_ref_h.to(device))
                    if oracle_ref_edge_type is not None:
                        oracle_reference_edge_type_list.append(oracle_ref_edge_type.to(device))
                    if protein_atom_pos.numel() > 0:
                        protein_atom_pos_list.append(protein_atom_pos)
                        rigid_guidance_protein_atom_pos_list.append(
                            rigid_guidance_protein_atom_pos
                        )
                        protein_atom_type_list.append(protein_atom_type)
                        protein_atom_batch_list.append(torch.full((int(protein_atom_pos.size(0)),), graph_idx, device=device, dtype=torch.long))
                    if bool(args.masked_fragment_generation):
                        assert v119_ref_x is not None
                        assert v119_ref_h is not None
                        assert v119_ref_edge_type is not None
                        assert v119_fixed_mask is not None
                        v119_reference_x_list.append(v119_ref_x.to(device))
                        v119_reference_h_list.append(v119_ref_h.to(device))
                        v119_reference_edge_type_list.append(v119_ref_edge_type.to(device))
                        v119_fixed_mask_list.append(v119_fixed_mask.to(device))

            cond_cctbx_batch = torch.cat(cond_cctbx_list, dim=0)
            eval_ligand_cctbx_batch = torch.cat(eval_ligand_cctbx_list, dim=0)
            protein_cctbx_batch = torch.cat(protein_cctbx_list, dim=0)
            protein_guidance_cctbx_batch = torch.cat(protein_guidance_cctbx_list, dim=0)
            protein_atom_pos_batch = torch.cat(protein_atom_pos_list, dim=0) if protein_atom_pos_list else None
            rigid_guidance_protein_atom_pos_batch = (
                torch.cat(rigid_guidance_protein_atom_pos_list, dim=0)
                if rigid_guidance_protein_atom_pos_list
                else None
            )
            protein_atom_type_batch = torch.cat(protein_atom_type_list, dim=0) if protein_atom_type_list else None
            protein_atom_batch = torch.cat(protein_atom_batch_list, dim=0) if protein_atom_batch_list else None
            atom_counts = torch.tensor(atom_counts_list, dtype=torch.long, device=device)
            v119_reference_x_batch = torch.cat(v119_reference_x_list, dim=0) if v119_reference_x_list else None
            v119_reference_h_batch = torch.cat(v119_reference_h_list, dim=0) if v119_reference_h_list else None
            v119_reference_edge_type_batch = (
                torch.cat(v119_reference_edge_type_list, dim=0)
                if v119_reference_edge_type_list
                else None
            )
            v119_fixed_mask_batch = torch.cat(v119_fixed_mask_list, dim=0) if v119_fixed_mask_list else None
            oracle_reference_h_batch = torch.cat(oracle_reference_h_list, dim=0) if oracle_reference_h_list else None
            oracle_reference_edge_type_batch = (
                torch.cat(oracle_reference_edge_type_list, dim=0)
                if oracle_reference_edge_type_list
                else None
            )
            property_cond_batch = None
            if property_condition_from_sdf:
                property_cond_batch = torch.tensor(
                    property_cond_list,
                    dtype=torch.float32,
                    device=device,
                ).view(int(atom_counts.numel()), int(property_condition_dim))
            elif property_condition_values is not None:
                property_cond_batch = torch.tensor(
                    property_condition_values,
                    dtype=torch.float32,
                    device=device,
                ).view(1, -1).repeat(int(atom_counts.numel()), 1)
            motif_cond_batch = None
            if oracle_motif_condition_from_sdf:
                motif_cond_batch = torch.tensor(
                    motif_cond_list,
                    dtype=torch.float32,
                    device=device,
                ).view(int(atom_counts.numel()), int(motif_condition_dim))
            # Derive a stable pocket seed from its global list index so shard
            # boundaries do not change the random stream for any pocket.
            seed_all(sampling_seed + 1_000_003 * (int(args.item_start) + start_idx))
            out = model.sample(
                atom_counts=atom_counts,
                cctbx=cond_cctbx_batch,
                protein_cctbx=protein_cctbx_batch,
                protein_guidance_cctbx=protein_guidance_cctbx_batch,
                protein_atom_pos=protein_atom_pos_batch,
                protein_atom_type=protein_atom_type_batch,
                protein_atom_batch=protein_atom_batch,
                rigid_guidance_protein_atom_pos=rigid_guidance_protein_atom_pos_batch,
                property_cond=property_cond_batch,
                motif_cond=motif_cond_batch,
                oracle_reference_h=oracle_reference_h_batch,
                oracle_reference_edge_type=oracle_reference_edge_type_batch,
                oracle_discrete_init=str(args.oracle_reference_discrete_init),
                enable_protein_condition=bool(args.enable_protein_condition),
                steps=args.steps,
                project_center=not bool(args.no_project_center),
                max_radius=args.max_radius,
                guidance_scale=float(args.guidance_scale),
                edge_distance_prior_strength=float(args.edge_distance_prior_strength),
                molecule_prior_guidance=bool(args.molecule_prior_guidance),
                molecule_prior_start_t=int(args.molecule_prior_start_t),
                molecule_prior_valence_strength=float(args.molecule_prior_valence_strength),
                molecule_prior_ring_strength=float(args.molecule_prior_ring_strength),
                molecule_prior_bridge_strength=float(args.molecule_prior_bridge_strength),
                molecule_prior_bond_budget_strength=float(args.molecule_prior_bond_budget_strength),
                molecule_prior_bond_budget_ring_scale=float(args.molecule_prior_bond_budget_ring_scale),
                molecule_prior_bond_budget_ring_bias=float(args.molecule_prior_bond_budget_ring_bias),
                molecule_prior_bond_budget_ring_min=float(args.molecule_prior_bond_budget_ring_min),
                molecule_prior_bond_budget_ring_max=float(args.molecule_prior_bond_budget_ring_max),
                molecule_prior_atom_composition_strength=float(args.molecule_prior_atom_composition_strength),
                molecule_prior_aromatic_strength=float(args.molecule_prior_aromatic_strength),
                molecule_prior_aromatic_target_fraction=float(args.molecule_prior_aromatic_target_fraction),
                learned_chemistry_prior=learned_chemistry_prior,
                learned_chemistry_prior_strength=float(args.learned_chemistry_prior_strength),
                learned_chemistry_prior_start_t=int(args.learned_chemistry_prior_start_t),
                learned_chemistry_prior_min_pair_count=int(args.learned_chemistry_prior_min_pair_count),
                step_schedule=str(args.step_schedule),
                stepwise_repair=args.stepwise_repair,
                stepwise_repair_min_ring_size=int(args.stepwise_repair_min_ring_size),
                stepwise_repair_min_ring_start_t=int(args.stepwise_repair_min_ring_start_t),
                stepwise_repair_max_small_cycle_breaks=int(args.stepwise_repair_max_small_cycle_breaks),
                stepwise_repair_max_ring_size=int(args.repair_max_ring_size),
                stepwise_repair_proj_steps=int(args.stepwise_repair_proj_steps),
                stepwise_repair_proj_strength=float(args.stepwise_repair_proj_strength),
                stepwise_repair_ring_aware=bool(args.stepwise_repair_ring_aware),
                stepwise_repair_adaptive_extra_proj=bool(args.stepwise_repair_adaptive_extra_proj),
                stepwise_repair_extra_proj_steps=int(args.stepwise_repair_extra_proj_steps),
                stepwise_repair_extra_proj_start_t=int(args.stepwise_repair_extra_proj_start_t),
                stepwise_repair_short_bond_trigger=float(args.stepwise_repair_short_bond_trigger),
                stepwise_repair_short_bond_target=float(args.stepwise_repair_short_bond_target),
                stepwise_repair_long_bond_proj=bool(args.stepwise_repair_long_bond_proj),
                stepwise_repair_long_bond_steps=int(args.stepwise_repair_long_bond_steps),
                stepwise_repair_long_bond_start_t=int(args.stepwise_repair_long_bond_start_t),
                stepwise_repair_long_bond_strength=float(args.stepwise_repair_long_bond_strength),
                stepwise_repair_long_bond_trigger=float(args.stepwise_repair_long_bond_trigger),
                stepwise_repair_long_bond_target=float(args.stepwise_repair_long_bond_target),
                stepwise_repair_angle_outlier_proj=bool(args.stepwise_repair_angle_outlier_proj),
                stepwise_repair_angle_outlier_steps=int(args.stepwise_repair_angle_outlier_steps),
                stepwise_repair_angle_outlier_start_t=int(args.stepwise_repair_angle_outlier_start_t),
                stepwise_repair_angle_outlier_strength=float(args.stepwise_repair_angle_outlier_strength),
                stepwise_repair_angle_outlier_threshold_deg=float(args.stepwise_repair_angle_outlier_threshold_deg),
                stepwise_repair_protein_clearance_gate=bool(args.stepwise_repair_protein_clearance_gate),
                stepwise_repair_clearance_tolerance=float(args.stepwise_repair_clearance_tolerance),
                stepwise_repair_clearance_max_atoms=int(args.stepwise_repair_clearance_max_atoms),
                stepwise_repair_clearance_radius=float(args.stepwise_repair_clearance_radius),
                stepwise_repair_pose_preserving_angle=bool(args.stepwise_repair_pose_preserving_angle),
                stepwise_repair_pose_max_center_shift=float(args.stepwise_repair_pose_max_center_shift),
                stepwise_repair_pose_max_kabsch_rmsd=float(args.stepwise_repair_pose_max_kabsch_rmsd),
                stepwise_repair_pose_bond_ratio_tolerance=float(args.stepwise_repair_pose_bond_ratio_tolerance),
                stepwise_repair_start_t=int(args.stepwise_repair_start_t),
                stepwise_repair_every=int(args.stepwise_repair_every),
                stepwise_repair_late_threshold_t=int(args.stepwise_repair_late_threshold_t),
                stepwise_repair_late_every=int(args.stepwise_repair_late_every),
                pocket_guidance=bool(args.pocket_guidance),
                pocket_guidance_start_t=int(args.pocket_guidance_start_t),
                pocket_clash_strength=float(args.pocket_clash_strength),
                pocket_contact_strength=float(args.pocket_contact_strength),
                pocket_boundary_strength=float(args.pocket_boundary_strength),
                clashsafe_guidance=bool(args.clashsafe_guidance),
                clashsafe_ligand_strength=float(args.clashsafe_ligand_strength),
                clashsafe_clash_strength=float(args.clashsafe_clash_strength),
                clashsafe_boundary_strength=float(args.clashsafe_boundary_strength),
                clashsafe_anchor_strength=float(args.clashsafe_anchor_strength),
                clashsafe_max_step=float(args.clashsafe_max_step),
                clashsafe_tail_density_threshold=float(args.clashsafe_tail_density_threshold),
                atom_clash_projection=bool(args.atom_clash_projection),
                atom_clash_strength=float(args.atom_clash_strength),
                atom_clash_max_step=float(args.atom_clash_max_step),
                atom_clash_margin=float(args.atom_clash_margin),
                atom_clash_bond_preserve_strength=float(args.atom_clash_bond_preserve_strength),
                atom_clash_bond_preserve_min_prob=float(args.atom_clash_bond_preserve_min_prob),
                atom_clash_bond_preserve_rounds=int(args.atom_clash_bond_preserve_rounds),
                atom_clash_fragment_rigid_strength=float(args.atom_clash_fragment_rigid_strength),
                atom_clash_fragment_rigid_min_prob=float(args.atom_clash_fragment_rigid_min_prob),
                atom_clash_fragment_rigid_mode=str(args.atom_clash_fragment_rigid_mode),
                atom_clash_fragment_rigid_max_size=int(args.atom_clash_fragment_rigid_max_size),
                atom_clash_fragment_rigid_min_active_fraction=float(args.atom_clash_fragment_rigid_min_active_fraction),
                atom_clash_post_rigid_bond_preserve_strength=float(args.atom_clash_post_rigid_bond_preserve_strength),
                atom_clash_post_rigid_bond_preserve_min_prob=float(args.atom_clash_post_rigid_bond_preserve_min_prob),
                atom_clash_post_rigid_bond_preserve_rounds=int(args.atom_clash_post_rigid_bond_preserve_rounds),
                post_repair_atom_clash_projection=bool(args.post_repair_atom_clash_projection),
                post_repair_atom_clash_strength=float(args.post_repair_atom_clash_strength),
                post_repair_atom_clash_max_step=float(args.post_repair_atom_clash_max_step),
                post_repair_atom_clash_start_t=int(args.post_repair_atom_clash_start_t),
                post_repair_atom_clash_accept_gate=bool(args.post_repair_atom_clash_accept_gate),
                post_repair_accept_bond_ratio_tol=float(args.post_repair_accept_bond_ratio_tol),
                post_repair_accept_max_bond_ratio_tol=float(args.post_repair_accept_max_bond_ratio_tol),
                post_repair_accept_nonbonded_clash_tol=float(args.post_repair_accept_nonbonded_clash_tol),
                post_repair_accept_max_center_shift=float(args.post_repair_accept_max_center_shift),
                post_repair_accept_max_kabsch_rmsd=float(args.post_repair_accept_max_kabsch_rmsd),
                post_repair_accept_protein_tol=float(args.post_repair_accept_protein_tol),
                renoise_rigid_guidance=bool(args.renoise_rigid_guidance),
                renoise_rigid_state_mode=str(args.renoise_rigid_state_mode),
                renoise_rigid_state_transport_mode=str(
                    args.renoise_rigid_state_transport_mode
                ),
                renoise_rigid_apply_final=bool(args.renoise_rigid_apply_final),
                renoise_rigid_guidance_start_t=int(args.renoise_rigid_guidance_start_t),
                renoise_rigid_ligand_strength=float(args.renoise_rigid_ligand_strength),
                renoise_rigid_clash_strength=float(args.renoise_rigid_clash_strength),
                renoise_rigid_boundary_strength=float(args.renoise_rigid_boundary_strength),
                renoise_rigid_max_step=float(args.renoise_rigid_max_step),
                renoise_rigid_tail_density_threshold=float(args.renoise_rigid_tail_density_threshold),
                renoise_rigid_atom_clash_strength=float(args.renoise_rigid_atom_clash_strength),
                renoise_rigid_atom_clash_margin=float(args.renoise_rigid_atom_clash_margin),
                renoise_rigid_atom_direction_count=int(args.renoise_rigid_atom_direction_count),
                renoise_rigid_atom_worst_weight=float(args.renoise_rigid_atom_worst_weight),
                renoise_rigid_atom_final_iterations=int(args.renoise_rigid_atom_final_iterations),
                renoise_rigid_state_max_rotation_deg=float(
                    args.renoise_rigid_state_max_rotation_deg
                ),
                renoise_rigid_state_rotation_start_t=int(
                    args.renoise_rigid_state_rotation_start_t
                ),
                renoise_rigid_state_rotation_min_translation=float(
                    args.renoise_rigid_state_rotation_min_translation
                ),
                v119_masked_fragment_generation=bool(args.masked_fragment_generation),
                v119_reference_x=v119_reference_x_batch,
                v119_reference_h=v119_reference_h_batch,
                v119_reference_edge_type=v119_reference_edge_type_batch,
                v119_fixed_mask=v119_fixed_mask_batch,
                v119_freeze_fixed_atoms=bool(args.v119_freeze_fixed_atoms),
                v119_inpaint_init_reference=bool(args.v119_inpaint_init_reference),
                v119_inpaint_start_t=args.v119_inpaint_start_t,
                v119_inpaint_discrete_init=str(args.v119_inpaint_discrete_init),
            )

            sample_split_raw = base._split_samples(
                x=out["x"],
                h=out["h"],
                edge_index=out["edge_index"],
                edge_type=out["edge_type"],
                ptr=out["ptr"],
            )
            raw_sample_scores = base._score_generated_batch_by_density(
                cctbx=eval_ligand_cctbx_batch,
                x=out["x"],
                ptr=out["ptr"],
                grid_extent=float(model.grid_extent),
            )

            repaired_out = None
            if not bool(args.no_repair):
                repaired_out = repair_generated_batch(
                    x=out["x"],
                    h=out["h"],
                    edge_index=out["edge_index"],
                    edge_type=out["edge_type"],
                    ptr=out["ptr"],
                    edge_probs=out.get("edge_probs"),
                    sample_proj_steps=int(args.final_repair_proj_steps),
                    sample_proj_strength=float(args.final_repair_proj_strength),
                    min_distance_scale=float(model.min_distance_scale),
                    max_ring_size=int(args.repair_max_ring_size),
                )
            final_out = repaired_out if repaired_out is not None else out
            final_out = _restore_v119_final_state(
                final_out=final_out,
                reference_x=v119_reference_x_batch,
                reference_h=v119_reference_h_batch,
                reference_edge_type=v119_reference_edge_type_batch,
                fixed_mask=v119_fixed_mask_batch,
            )
            final_atom_rigid_stats = {
                "enabled": 0.0,
                "mean_delta_norm": 0.0,
                "max_delta_norm": 0.0,
                "mean_rotation_deg": 0.0,
                "max_rotation_deg": 0.0,
                "mean_clearance_delta_norm": 0.0,
                "max_clearance_delta_norm": 0.0,
            }
            if (
                bool(args.final_atom_rigid_guidance)
                and
                bool(args.renoise_rigid_guidance)
                and (
                    float(args.renoise_rigid_atom_clash_strength) > 0.0
                    or (
                        float(args.renoise_rigid_atom_clearance_scale) > 0.0
                        and float(args.renoise_rigid_atom_clearance_max_step) > 0.0
                    )
                )
            ):
                final_out, final_atom_rigid_stats = _apply_final_atom_rigid_guidance(
                    final_out=final_out,
                    protein_atom_pos_batch=rigid_guidance_protein_atom_pos_batch,
                    protein_atom_type_batch=protein_atom_type_batch,
                    protein_atom_batch=protein_atom_batch,
                    margin=float(args.renoise_rigid_atom_clash_margin),
                    max_step=(
                        float(args.renoise_rigid_max_step)
                        * float(args.renoise_rigid_atom_clash_strength)
                    ),
                    direction_count=int(args.renoise_rigid_atom_direction_count),
                    worst_weight=float(args.renoise_rigid_atom_worst_weight),
                    iterations=int(args.renoise_rigid_atom_final_iterations),
                    max_rotation_deg=float(args.renoise_rigid_atom_max_rotation_deg),
                    clearance_scale=float(args.renoise_rigid_atom_clearance_scale),
                    clearance_max_step=float(args.renoise_rigid_atom_clearance_max_step),
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
            final_rigid_stats = {"enabled": 0.0, "mean_delta_norm": 0.0, "max_delta_norm": 0.0}
            if bool(args.final_rigid_pose_head):
                final_out, final_rigid_stats = _apply_final_rigid_pose_head(
                    model=model,
                    final_out=final_out,
                    protein_cctbx_batch=protein_cctbx_batch,
                    protein_atom_pos_batch=protein_atom_pos_batch,
                    protein_atom_type_batch=protein_atom_type_batch,
                    protein_atom_batch=protein_atom_batch,
                    enable_protein_condition=bool(args.enable_protein_condition),
                    iterations=int(args.final_rigid_pose_iterations),
                    strength=float(args.final_rigid_pose_strength),
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                final_rigid_mean_delta_norms.append(float(final_rigid_stats["mean_delta_norm"]))
                final_rigid_max_delta_norms.append(float(final_rigid_stats["max_delta_norm"]))
            v119_reference_gen_atom_type_stats = _v119_reference_gen_atom_type_empty_stats(enabled=False)
            if bool(args.v119_final_reference_gen_atom_types):
                final_out, v119_reference_gen_atom_type_stats = _apply_v119_reference_generated_atom_types(
                    final_out=final_out,
                    reference_h=v119_reference_h_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                v119_reference_gen_atom_type_stats_all.append(dict(v119_reference_gen_atom_type_stats))
            v119_reference_gen_bond_stats = _v119_reference_gen_bond_empty_stats(enabled=False)
            if bool(args.v119_final_reference_gen_bonds):
                final_out, v119_reference_gen_bond_stats = _apply_v119_reference_generated_bonds(
                    final_out=final_out,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                    mode=str(args.v119_final_reference_gen_bond_mode),
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                v119_reference_gen_bond_stats_all.append(dict(v119_reference_gen_bond_stats))
            v120_post_reference_geometry_relax_stats = _v120_post_reference_geometry_relax_empty_stats(enabled=False)
            if bool(args.v120_post_reference_geometry_relax):
                final_out, v120_post_reference_geometry_relax_stats = _apply_v120_post_reference_geometry_relax(
                    final_out=final_out,
                    fixed_mask=v119_fixed_mask_batch,
                    reference_x=v119_reference_x_batch,
                    steps=int(args.v120_post_reference_geometry_relax_steps),
                    strength=float(args.v120_post_reference_geometry_relax_strength),
                    cycles=int(args.v120_post_reference_geometry_relax_cycles),
                    min_distance_scale=float(args.v120_post_reference_geometry_relax_min_distance_scale),
                    ring_aware=bool(args.v120_post_reference_geometry_relax_ring_aware),
                    short_bond_steps=int(args.v120_post_reference_short_bond_steps),
                    short_bond_strength=float(args.v120_post_reference_short_bond_strength),
                    short_bond_trigger=float(args.v120_post_reference_short_bond_trigger),
                    short_bond_target=float(args.v120_post_reference_short_bond_target),
                    long_bond_steps=int(args.v120_post_reference_long_bond_steps),
                    long_bond_strength=float(args.v120_post_reference_long_bond_strength),
                    long_bond_trigger=float(args.v120_post_reference_long_bond_trigger),
                    long_bond_target=float(args.v120_post_reference_long_bond_target),
                    angle_steps=int(args.v120_post_reference_angle_steps),
                    angle_strength=float(args.v120_post_reference_angle_strength),
                    angle_threshold_deg=float(args.v120_post_reference_angle_threshold_deg),
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                v120_post_reference_geometry_relax_stats_all.append(dict(v120_post_reference_geometry_relax_stats))
            v119_fragment_connectivity_stats = _v119_fragment_connectivity_empty_stats(enabled=False)
            if bool(args.v119_final_fragment_connectivity_repair):
                final_out, v119_fragment_connectivity_stats = _apply_v119_final_fragment_connectivity_repair(
                    final_out=final_out,
                    fixed_mask=v119_fixed_mask_batch,
                    max_added_bonds=int(args.v119_final_fragment_connectivity_max_added_bonds),
                    min_bond_prob=float(args.v119_final_fragment_connectivity_min_bond_prob),
                    min_score=float(args.v119_final_fragment_connectivity_min_score),
                    min_distance_ratio=float(args.v119_final_fragment_connectivity_min_distance_ratio),
                    max_distance_ratio=float(args.v119_final_fragment_connectivity_max_distance_ratio),
                    bond_mode=str(args.v119_final_fragment_connectivity_bond_mode),
                )
                final_out = _restore_v119_final_state(
                    final_out=final_out,
                    reference_x=v119_reference_x_batch,
                    reference_h=v119_reference_h_batch,
                    reference_edge_type=v119_reference_edge_type_batch,
                    fixed_mask=v119_fixed_mask_batch,
                )
                v119_fragment_connectivity_graph_stats_all.extend(
                    list(v119_fragment_connectivity_stats.get("per_graph", []))
                )
            sample_split_repaired = base._split_samples(
                x=final_out["x"],
                h=final_out["h"],
                edge_index=final_out["edge_index"],
                edge_type=final_out["edge_type"],
                ptr=final_out["ptr"],
            )
            repaired_sample_scores = base._score_generated_batch_by_density(
                cctbx=eval_ligand_cctbx_batch,
                x=final_out["x"],
                ptr=final_out["ptr"],
                grid_extent=float(model.grid_extent),
            )

            for local_idx, meta in enumerate(chunk_meta):
                start = local_idx * num_mols_per_item
                end = start + num_mols_per_item
                raw_item_samples = sample_split_raw[start:end]
                raw_item_scores = raw_sample_scores[start:end]
                repaired_item_samples = sample_split_repaired[start:end]
                repaired_item_scores = repaired_sample_scores[start:end]
                rigid_offsets = out["renoise_rigid_offset"][start:end]
                rigid_offset_norms = rigid_offsets.norm(dim=-1).detach().cpu().tolist()
                rigid_state_deltas = out["renoise_rigid_state_delta"][start:end]
                rigid_state_delta_norms = rigid_state_deltas.norm(dim=-1).detach().cpu().tolist()
                rigid_state_output_deltas = out[
                    "renoise_rigid_state_output_delta"
                ][start:end]
                rigid_state_output_delta_norms = (
                    rigid_state_output_deltas.norm(dim=-1).detach().cpu().tolist()
                )
                rigid_state_retention = [
                    float(output_norm / state_norm)
                    if float(state_norm) > 1.0e-8
                    else 0.0
                    for state_norm, output_norm in zip(
                        rigid_state_delta_norms,
                        rigid_state_output_delta_norms,
                    )
                ]
                rigid_state_rotation_deg = out[
                    "renoise_rigid_state_rotation_deg"
                ][start:end].detach().cpu().tolist()
                v119_connectivity_per_graph = list(
                    v119_fragment_connectivity_stats.get("per_graph", [])
                )[start:end]
                raw_density_scores_all.extend(raw_item_scores)
                repaired_density_scores_all.extend(repaired_item_scores)
                if raw_item_scores:
                    raw_density_best_all.append(max(raw_item_scores))
                if repaired_item_scores:
                    repaired_density_best_all.append(max(repaired_item_scores))

                stacked = base._stack_samples(repaired_item_samples)
                sdf_path = os.path.join(sdf_dir, f"{meta['sample_id']}.sdf")
                base._write_sdf_from_samples(
                    path=sdf_path,
                    x=stacked["x"],
                    h=stacked["h"],
                    edge_index=stacked["edge_index"],
                    edge_type=stacked["edge_type"],
                    ptr=stacked["ptr"],
                    name_prefix=meta["sample_id"],
                )
                sdf_with_gt_first_path = os.path.join(sdf_dir, f"{meta['sample_id']}_with_gt_first.sdf")
                base._write_combined_sdf_with_gt_first(
                    gt_sdf_path=meta["item"].sdf_path,
                    generated_sdf_path=sdf_path,
                    out_path=sdf_with_gt_first_path,
                )

                raw_sdf_path = None
                if not bool(args.no_repair):
                    raw_stacked = base._stack_samples(raw_item_samples)
                    raw_sdf_path = os.path.join(sdf_raw_dir, f"{meta['sample_id']}.sdf")
                    base._write_sdf_from_samples(
                        path=raw_sdf_path,
                        x=raw_stacked["x"],
                        h=raw_stacked["h"],
                        edge_index=raw_stacked["edge_index"],
                        edge_type=raw_stacked["edge_type"],
                        ptr=raw_stacked["ptr"],
                        name_prefix=f"{meta['sample_id']}_raw",
                    )

                raw_rdkit_metrics_per_sample = None
                repaired_rdkit_metrics_per_sample = None
                if args.rdkit_metrics and rdkit_libs is not None:
                    raw_rdkit_metrics_per_sample, _ = base._compute_rdkit_metrics(
                        generated_samples=raw_item_samples,
                        train_smiles=None,
                        rdkit_libs=rdkit_libs,
                        diversity_pairs=int(args.diversity_pairs),
                    )
                    base._update_rdkit_aggregate(raw_rdkit_aggregate, raw_rdkit_metrics_per_sample)
                    repaired_rdkit_metrics_per_sample, _ = base._compute_rdkit_metrics(
                        generated_samples=repaired_item_samples,
                        train_smiles=None,
                        rdkit_libs=rdkit_libs,
                        diversity_pairs=int(args.diversity_pairs),
                    )
                    base._update_rdkit_aggregate(repaired_rdkit_aggregate, repaired_rdkit_metrics_per_sample)

                record = {
                    "sample_id": meta["sample_id"],
                    "protein_cctbx_path": meta["item"].protein_cctbx_path,
                    "generation_protein_cctbx_path": meta["protein_condition_item"].protein_cctbx_path,
                    "protein_guidance_cctbx_path": meta["protein_guidance_item"].protein_cctbx_path,
                    "mismatched_protein_ed_offset": int(args.mismatched_protein_ed_offset),
                    "shuffle_protein_condition": bool(args.shuffle_protein_condition),
                    "ligand_cctbx_path": meta["item"].cctbx_path,
                    "sdf_path": meta["item"].sdf_path,
                    "generated_sdf": sdf_path,
                    "generated_sdf_with_gt_first": sdf_with_gt_first_path,
                    "generated_sdf_raw": raw_sdf_path,
                    "gt_atom_count": meta["gt_atom_count"],
                    "selected_atom_count": meta["selected_n"],
                    "density_scores": repaired_item_scores,
                    "raw_density_scores": raw_item_scores,
                    "repaired_density_scores": repaired_item_scores,
                    "stepwise_repair_stats": out.get("stepwise_repair_stats", []),
                    "used_ema": bool(use_ema and has_ema),
                    "enable_protein_condition": bool(args.enable_protein_condition),
                    "zero_ligand_density": bool(args.zero_ligand_density),
                    "ligand_pocket_overlap_mask": bool(args.ligand_pocket_overlap_mask),
                    "property_condition": meta["property_condition"] if property_condition_from_sdf else property_condition_values,
                    "property_condition_source": "sdf" if property_condition_from_sdf else ("global" if property_condition_values is not None else "off"),
                    "motif_condition_source": "sdf" if oracle_motif_condition_from_sdf else "off",
                    "motif_condition_active_count": int(meta.get("motif_condition_active_count", 0)),
                    "oracle_reference_atom_types": bool(meta.get("oracle_reference_atom_types", False)),
                    "oracle_reference_bond_topology": bool(meta.get("oracle_reference_bond_topology", False)),
                    "oracle_reference_discrete_init": str(args.oracle_reference_discrete_init),
                    "masked_fragment_generation": bool(args.masked_fragment_generation),
                    "v119_mask_manifest": str(args.v119_mask_manifest) if args.v119_mask_manifest else None,
                    "v119_mask_mode": str((meta.get("v119_mask") or {}).get("mask_mode", args.v119_mask_mode or "")),
                    "v119_mask_usable": bool((meta.get("v119_mask") or {}).get("usable", False)),
                    "v119_fixed_count": int((meta.get("v119_mask") or {}).get("fixed_count", 0)),
                    "v119_generated_count": int((meta.get("v119_mask") or {}).get("generated_count", 0)),
                    "v119_boundary_bond_count": int((meta.get("v119_mask") or {}).get("boundary_bond_count", 0)),
                    "v119_fixed_indices": list((meta.get("v119_mask") or {}).get("fixed_indices", [])),
                    "v119_generated_indices": list((meta.get("v119_mask") or {}).get("generated_indices", [])),
                    "v119_boundary_bonds": list((meta.get("v119_mask") or {}).get("boundary_bonds", [])),
                    "v119_final_fragment_connectivity_repair": bool(args.v119_final_fragment_connectivity_repair),
                    "v119_final_fragment_connectivity_stats": v119_connectivity_per_graph,
                    "v119_final_reference_gen_atom_types": bool(args.v119_final_reference_gen_atom_types),
                    "v119_final_reference_gen_atom_type_stats": v119_reference_gen_atom_type_stats,
                    "v119_final_reference_gen_bonds": bool(args.v119_final_reference_gen_bonds),
                    "v119_final_reference_gen_bond_mode": str(args.v119_final_reference_gen_bond_mode),
                    "v119_final_reference_gen_bond_stats": v119_reference_gen_bond_stats,
                    "v120_post_reference_geometry_relax": bool(args.v120_post_reference_geometry_relax),
                    "v120_post_reference_geometry_relax_stats": v120_post_reference_geometry_relax_stats,
                    "final_rigid_pose_head": bool(args.final_rigid_pose_head),
                    "final_rigid_pose_iterations": int(args.final_rigid_pose_iterations),
                    "final_rigid_pose_strength": float(args.final_rigid_pose_strength),
                    "final_rigid_pose_mean_delta_norm": float(final_rigid_stats["mean_delta_norm"]),
                    "final_rigid_pose_max_delta_norm": float(final_rigid_stats["max_delta_norm"]),
                    "renoise_rigid_guidance": bool(args.renoise_rigid_guidance),
                    "renoise_rigid_state_mode": str(args.renoise_rigid_state_mode),
                    "renoise_rigid_state_transport_mode": str(
                        args.renoise_rigid_state_transport_mode
                    ),
                    "renoise_rigid_apply_final": bool(args.renoise_rigid_apply_final),
                    "renoise_rigid_offset_norms": [float(v) for v in rigid_offset_norms],
                    "renoise_rigid_offset_mean_norm": (
                        float(sum(rigid_offset_norms) / len(rigid_offset_norms))
                        if rigid_offset_norms
                        else 0.0
                    ),
                    "renoise_rigid_offset_max_norm": (
                        float(max(rigid_offset_norms))
                        if rigid_offset_norms
                        else 0.0
                    ),
                    "renoise_rigid_state_delta_norms": [
                        float(v) for v in rigid_state_delta_norms
                    ],
                    "renoise_rigid_state_delta_mean_norm": (
                        float(sum(rigid_state_delta_norms) / len(rigid_state_delta_norms))
                        if rigid_state_delta_norms
                        else 0.0
                    ),
                    "renoise_rigid_state_delta_max_norm": (
                        float(max(rigid_state_delta_norms))
                        if rigid_state_delta_norms
                        else 0.0
                    ),
                    "renoise_rigid_state_output_delta_norms": [
                        float(v) for v in rigid_state_output_delta_norms
                    ],
                    "renoise_rigid_state_retention": [
                        float(v) for v in rigid_state_retention
                    ],
                    "renoise_rigid_state_retention_mean": (
                        float(sum(rigid_state_retention) / len(rigid_state_retention))
                        if rigid_state_retention
                        else 0.0
                    ),
                    "renoise_rigid_state_rotation_deg": [
                        float(v) for v in rigid_state_rotation_deg
                    ],
                    "renoise_rigid_state_rotation_mean_deg": (
                        float(
                            sum(rigid_state_rotation_deg)
                            / len(rigid_state_rotation_deg)
                        )
                        if rigid_state_rotation_deg
                        else 0.0
                    ),
                    "renoise_rigid_state_rotation_max_deg": (
                        float(max(rigid_state_rotation_deg))
                        if rigid_state_rotation_deg
                        else 0.0
                    ),
                    "final_atom_rigid_guidance": bool(args.final_atom_rigid_guidance),
                    "final_atom_rigid_mean_delta_norm": float(
                        final_atom_rigid_stats["mean_delta_norm"]
                    ),
                    "final_atom_rigid_max_delta_norm": float(
                        final_atom_rigid_stats["max_delta_norm"]
                    ),
                    "final_atom_rigid_mean_rotation_deg": float(
                        final_atom_rigid_stats["mean_rotation_deg"]
                    ),
                    "final_atom_rigid_max_rotation_deg": float(
                        final_atom_rigid_stats["max_rotation_deg"]
                    ),
                    "final_atom_rigid_mean_clearance_delta_norm": float(
                        final_atom_rigid_stats["mean_clearance_delta_norm"]
                    ),
                    "final_atom_rigid_max_clearance_delta_norm": float(
                        final_atom_rigid_stats["max_clearance_delta_norm"]
                    ),
                }
                if meta["atom_count_info"] is not None:
                    record["atom_count_prediction"] = {
                        "selected_n": meta["atom_count_info"]["selected_n"],
                        "selection_mode": meta["atom_count_info"].get("selection_mode"),
                        "expected_n": meta["atom_count_info"].get("expected_n"),
                        "candidates": meta["atom_count_info"]["candidates"],
                        "candidate_probs": meta["atom_count_info"].get("candidate_probs"),
                        "candidate_scores": meta["atom_count_info"]["candidate_scores"],
                    }
                    if "calibration" in meta["atom_count_info"]:
                        record["atom_count_prediction"]["calibration"] = meta["atom_count_info"]["calibration"]
                    if "regression" in meta["atom_count_info"]:
                        record["atom_count_prediction"]["regression"] = meta["atom_count_info"]["regression"]
                if raw_rdkit_metrics_per_sample is not None:
                    record["raw_rdkit_metrics"] = raw_rdkit_metrics_per_sample
                if repaired_rdkit_metrics_per_sample is not None:
                    record["repaired_rdkit_metrics"] = repaired_rdkit_metrics_per_sample
                summary_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    overall_metrics = {
        "num_items": len(items),
        "item_start": int(args.item_start),
        "num_mols_per_item": int(args.num_mols_per_item),
        "sampling_seed": int(sampling_seed),
        "predict_atom_count": bool(args.predict_atom_count),
        "use_gt_atom_count": bool(args.use_gt_atom_count),
        "atom_count_direct_argmax": bool(args.atom_count_direct_argmax),
        "atom_count_direct_expected_floor": bool(args.atom_count_direct_expected_floor),
        "atom_count_ed_regressor": str(args.atom_count_ed_regressor) if args.atom_count_ed_regressor else None,
        "guidance_scale": float(args.guidance_scale),
        "molecule_prior_guidance": bool(args.molecule_prior_guidance),
        "molecule_prior_start_t": int(args.molecule_prior_start_t),
        "molecule_prior_valence_strength": float(args.molecule_prior_valence_strength),
        "molecule_prior_ring_strength": float(args.molecule_prior_ring_strength),
        "molecule_prior_bridge_strength": float(args.molecule_prior_bridge_strength),
        "molecule_prior_bond_budget_strength": float(args.molecule_prior_bond_budget_strength),
        "molecule_prior_bond_budget_ring_scale": float(args.molecule_prior_bond_budget_ring_scale),
        "molecule_prior_bond_budget_ring_bias": float(args.molecule_prior_bond_budget_ring_bias),
        "molecule_prior_bond_budget_ring_min": float(args.molecule_prior_bond_budget_ring_min),
        "molecule_prior_bond_budget_ring_max": float(args.molecule_prior_bond_budget_ring_max),
        "molecule_prior_atom_composition_strength": float(args.molecule_prior_atom_composition_strength),
        "molecule_prior_aromatic_strength": float(args.molecule_prior_aromatic_strength),
        "molecule_prior_aromatic_target_fraction": float(args.molecule_prior_aromatic_target_fraction),
        "learned_chemistry_prior": str(args.learned_chemistry_prior) if args.learned_chemistry_prior else None,
        "learned_chemistry_prior_strength": float(args.learned_chemistry_prior_strength),
        "learned_chemistry_prior_start_t": int(args.learned_chemistry_prior_start_t),
        "learned_chemistry_prior_min_pair_count": int(args.learned_chemistry_prior_min_pair_count),
        "used_ema": bool(use_ema and has_ema),
        "repair_enabled": not bool(args.no_repair),
        "stepwise_repair_proj_steps": int(args.stepwise_repair_proj_steps),
        "stepwise_repair_proj_strength": float(args.stepwise_repair_proj_strength),
        "stepwise_repair_ring_aware": bool(args.stepwise_repair_ring_aware),
        "stepwise_repair_min_ring_size": int(args.stepwise_repair_min_ring_size),
        "stepwise_repair_min_ring_start_t": int(args.stepwise_repair_min_ring_start_t),
        "stepwise_repair_max_small_cycle_breaks": int(args.stepwise_repair_max_small_cycle_breaks),
        "stepwise_repair_adaptive_extra_proj": bool(args.stepwise_repair_adaptive_extra_proj),
        "stepwise_repair_extra_proj_steps": int(args.stepwise_repair_extra_proj_steps),
        "stepwise_repair_extra_proj_start_t": int(args.stepwise_repair_extra_proj_start_t),
        "stepwise_repair_short_bond_trigger": float(args.stepwise_repair_short_bond_trigger),
        "stepwise_repair_short_bond_target": float(args.stepwise_repair_short_bond_target),
        "stepwise_repair_long_bond_proj": bool(args.stepwise_repair_long_bond_proj),
        "stepwise_repair_long_bond_steps": int(args.stepwise_repair_long_bond_steps),
        "stepwise_repair_long_bond_start_t": int(args.stepwise_repair_long_bond_start_t),
        "stepwise_repair_long_bond_strength": float(args.stepwise_repair_long_bond_strength),
        "stepwise_repair_long_bond_trigger": float(args.stepwise_repair_long_bond_trigger),
        "stepwise_repair_long_bond_target": float(args.stepwise_repair_long_bond_target),
        "stepwise_repair_angle_outlier_proj": bool(args.stepwise_repair_angle_outlier_proj),
        "stepwise_repair_angle_outlier_steps": int(args.stepwise_repair_angle_outlier_steps),
        "stepwise_repair_angle_outlier_start_t": int(args.stepwise_repair_angle_outlier_start_t),
        "stepwise_repair_angle_outlier_strength": float(args.stepwise_repair_angle_outlier_strength),
        "stepwise_repair_angle_outlier_threshold_deg": float(args.stepwise_repair_angle_outlier_threshold_deg),
        "stepwise_repair_protein_clearance_gate": bool(args.stepwise_repair_protein_clearance_gate),
        "stepwise_repair_clearance_tolerance": float(args.stepwise_repair_clearance_tolerance),
        "stepwise_repair_clearance_max_atoms": int(args.stepwise_repair_clearance_max_atoms),
        "stepwise_repair_clearance_radius": float(args.stepwise_repair_clearance_radius),
        "stepwise_repair_pose_preserving_angle": bool(args.stepwise_repair_pose_preserving_angle),
        "stepwise_repair_pose_max_center_shift": float(args.stepwise_repair_pose_max_center_shift),
        "stepwise_repair_pose_max_kabsch_rmsd": float(args.stepwise_repair_pose_max_kabsch_rmsd),
        "stepwise_repair_pose_bond_ratio_tolerance": float(args.stepwise_repair_pose_bond_ratio_tolerance),
        "final_repair_proj_steps": int(args.final_repair_proj_steps),
        "final_repair_proj_strength": float(args.final_repair_proj_strength),
        "final_rigid_pose_head": bool(args.final_rigid_pose_head),
        "final_rigid_pose_iterations": int(args.final_rigid_pose_iterations),
        "final_rigid_pose_strength": float(args.final_rigid_pose_strength),
        "enable_protein_condition": bool(args.enable_protein_condition),
        "zero_ligand_density": bool(args.zero_ligand_density),
        "ligand_pocket_overlap_mask": bool(args.ligand_pocket_overlap_mask),
        "property_condition": property_condition_values,
        "property_condition_from_sdf": bool(property_condition_from_sdf),
        "property_condition_dim": int(property_condition_dim),
        "oracle_reference_atom_types_from_sdf": bool(args.oracle_reference_atom_types_from_sdf),
        "oracle_reference_bond_topology_from_sdf": bool(args.oracle_reference_bond_topology_from_sdf),
        "oracle_reference_discrete_init": str(args.oracle_reference_discrete_init),
        "overlap_mask_protein_threshold": float(args.overlap_mask_protein_threshold),
        "overlap_mask_ligand_keep_threshold": float(args.overlap_mask_ligand_keep_threshold),
        "overlap_mask_alpha": float(args.overlap_mask_alpha),
        "clashsafe_guidance": bool(args.clashsafe_guidance),
        "clashsafe_ligand_strength": float(args.clashsafe_ligand_strength),
        "clashsafe_clash_strength": float(args.clashsafe_clash_strength),
        "clashsafe_boundary_strength": float(args.clashsafe_boundary_strength),
        "clashsafe_anchor_strength": float(args.clashsafe_anchor_strength),
        "clashsafe_max_step": float(args.clashsafe_max_step),
        "clashsafe_tail_density_threshold": float(args.clashsafe_tail_density_threshold),
        "atom_clash_projection": bool(args.atom_clash_projection),
        "atom_clash_strength": float(args.atom_clash_strength),
        "atom_clash_max_step": float(args.atom_clash_max_step),
        "atom_clash_margin": float(args.atom_clash_margin),
        "atom_clash_bond_preserve_strength": float(args.atom_clash_bond_preserve_strength),
        "atom_clash_bond_preserve_min_prob": float(args.atom_clash_bond_preserve_min_prob),
        "atom_clash_bond_preserve_rounds": int(args.atom_clash_bond_preserve_rounds),
        "atom_clash_fragment_rigid_strength": float(args.atom_clash_fragment_rigid_strength),
        "atom_clash_fragment_rigid_min_prob": float(args.atom_clash_fragment_rigid_min_prob),
        "atom_clash_fragment_rigid_mode": str(args.atom_clash_fragment_rigid_mode),
        "atom_clash_fragment_rigid_max_size": int(args.atom_clash_fragment_rigid_max_size),
        "atom_clash_fragment_rigid_min_active_fraction": float(args.atom_clash_fragment_rigid_min_active_fraction),
        "atom_clash_post_rigid_bond_preserve_strength": float(args.atom_clash_post_rigid_bond_preserve_strength),
        "atom_clash_post_rigid_bond_preserve_min_prob": float(args.atom_clash_post_rigid_bond_preserve_min_prob),
        "atom_clash_post_rigid_bond_preserve_rounds": int(args.atom_clash_post_rigid_bond_preserve_rounds),
        "post_repair_atom_clash_projection": bool(args.post_repair_atom_clash_projection),
        "post_repair_atom_clash_strength": float(args.post_repair_atom_clash_strength),
        "post_repair_atom_clash_max_step": float(args.post_repair_atom_clash_max_step),
        "post_repair_atom_clash_start_t": int(args.post_repair_atom_clash_start_t),
        "post_repair_atom_clash_accept_gate": bool(args.post_repair_atom_clash_accept_gate),
        "post_repair_accept_bond_ratio_tol": float(args.post_repair_accept_bond_ratio_tol),
        "post_repair_accept_max_bond_ratio_tol": float(args.post_repair_accept_max_bond_ratio_tol),
        "post_repair_accept_nonbonded_clash_tol": float(args.post_repair_accept_nonbonded_clash_tol),
        "post_repair_accept_max_center_shift": float(args.post_repair_accept_max_center_shift),
        "post_repair_accept_max_kabsch_rmsd": float(args.post_repair_accept_max_kabsch_rmsd),
        "post_repair_accept_protein_tol": float(args.post_repair_accept_protein_tol),
        "renoise_rigid_guidance": bool(args.renoise_rigid_guidance),
        "renoise_rigid_state_mode": str(args.renoise_rigid_state_mode),
        "renoise_rigid_state_transport_mode": str(
            args.renoise_rigid_state_transport_mode
        ),
        "renoise_rigid_apply_final": bool(args.renoise_rigid_apply_final),
        "renoise_rigid_guidance_start_t": int(args.renoise_rigid_guidance_start_t),
        "renoise_rigid_ligand_strength": float(args.renoise_rigid_ligand_strength),
        "renoise_rigid_clash_strength": float(args.renoise_rigid_clash_strength),
        "renoise_rigid_boundary_strength": float(args.renoise_rigid_boundary_strength),
        "renoise_rigid_max_step": float(args.renoise_rigid_max_step),
        "renoise_rigid_tail_density_threshold": float(args.renoise_rigid_tail_density_threshold),
        "renoise_rigid_atom_clash_strength": float(args.renoise_rigid_atom_clash_strength),
        "renoise_rigid_atom_clash_margin": float(args.renoise_rigid_atom_clash_margin),
        "renoise_rigid_atom_direction_count": int(args.renoise_rigid_atom_direction_count),
        "renoise_rigid_atom_worst_weight": float(args.renoise_rigid_atom_worst_weight),
        "renoise_rigid_atom_final_iterations": int(args.renoise_rigid_atom_final_iterations),
        "renoise_rigid_state_max_rotation_deg": float(
            args.renoise_rigid_state_max_rotation_deg
        ),
        "renoise_rigid_state_rotation_start_t": int(
            args.renoise_rigid_state_rotation_start_t
        ),
        "renoise_rigid_state_rotation_min_translation": float(
            args.renoise_rigid_state_rotation_min_translation
        ),
        "renoise_rigid_atom_max_rotation_deg": float(args.renoise_rigid_atom_max_rotation_deg),
        "renoise_rigid_atom_clearance_scale": float(args.renoise_rigid_atom_clearance_scale),
        "renoise_rigid_atom_clearance_max_step": float(args.renoise_rigid_atom_clearance_max_step),
        "final_atom_rigid_guidance": bool(args.final_atom_rigid_guidance),
        "list_format": "protein",
        "list_path": str(list_path),
        "shuffle_protein_condition": bool(args.shuffle_protein_condition),
        "shuffle_protein_offset": int(args.shuffle_protein_offset),
        "mismatched_protein_ed_offset": int(args.mismatched_protein_ed_offset),
        "masked_fragment_generation": bool(args.masked_fragment_generation),
        "v119_mask_manifest": str(args.v119_mask_manifest) if args.v119_mask_manifest else None,
        "v119_mask_mode": str(args.v119_mask_mode) if args.v119_mask_mode else None,
        "v119_freeze_fixed_atoms": bool(args.v119_freeze_fixed_atoms),
        "v119_require_usable_mask": bool(args.v119_require_usable_mask),
        "v119_inpaint_init_reference": bool(args.v119_inpaint_init_reference),
        "v119_inpaint_start_t": int(args.v119_inpaint_start_t) if args.v119_inpaint_start_t is not None else None,
        "v119_inpaint_discrete_init": str(args.v119_inpaint_discrete_init),
        "v119_final_fragment_connectivity_repair": bool(args.v119_final_fragment_connectivity_repair),
        "v119_final_fragment_connectivity_max_added_bonds": int(args.v119_final_fragment_connectivity_max_added_bonds),
        "v119_final_fragment_connectivity_min_bond_prob": float(args.v119_final_fragment_connectivity_min_bond_prob),
        "v119_final_fragment_connectivity_min_score": float(args.v119_final_fragment_connectivity_min_score),
        "v119_final_fragment_connectivity_min_distance_ratio": float(args.v119_final_fragment_connectivity_min_distance_ratio),
        "v119_final_fragment_connectivity_max_distance_ratio": float(args.v119_final_fragment_connectivity_max_distance_ratio),
        "v119_final_fragment_connectivity_bond_mode": str(args.v119_final_fragment_connectivity_bond_mode),
        "v119_final_reference_gen_atom_types": bool(args.v119_final_reference_gen_atom_types),
        "v119_final_reference_gen_bonds": bool(args.v119_final_reference_gen_bonds),
        "v119_final_reference_gen_bond_mode": str(args.v119_final_reference_gen_bond_mode),
        "v120_post_reference_geometry_relax": bool(args.v120_post_reference_geometry_relax),
        "v120_post_reference_geometry_relax_steps": int(args.v120_post_reference_geometry_relax_steps),
        "v120_post_reference_geometry_relax_strength": float(args.v120_post_reference_geometry_relax_strength),
        "v120_post_reference_geometry_relax_cycles": int(args.v120_post_reference_geometry_relax_cycles),
        "v120_post_reference_geometry_relax_min_distance_scale": float(args.v120_post_reference_geometry_relax_min_distance_scale),
        "v120_post_reference_geometry_relax_ring_aware": bool(args.v120_post_reference_geometry_relax_ring_aware),
        "v120_post_reference_short_bond_steps": int(args.v120_post_reference_short_bond_steps),
        "v120_post_reference_short_bond_strength": float(args.v120_post_reference_short_bond_strength),
        "v120_post_reference_long_bond_steps": int(args.v120_post_reference_long_bond_steps),
        "v120_post_reference_long_bond_strength": float(args.v120_post_reference_long_bond_strength),
        "v120_post_reference_angle_steps": int(args.v120_post_reference_angle_steps),
        "v120_post_reference_angle_strength": float(args.v120_post_reference_angle_strength),
    }
    if v119_reference_gen_atom_type_stats_all:
        overall_metrics["v119_final_reference_gen_atom_type_summary"] = {
            key: float(sum(float(row.get(key, 0.0)) for row in v119_reference_gen_atom_type_stats_all))
            for key in (
                "eligible_atoms",
                "restored_atoms",
                "changed_atoms",
            )
        }
        overall_metrics["v119_final_reference_gen_atom_type_summary"]["chunks"] = float(
            len(v119_reference_gen_atom_type_stats_all)
        )
    if v119_reference_gen_bond_stats_all:
        overall_metrics["v119_final_reference_gen_bond_summary"] = {
            key: float(sum(float(row.get(key, 0.0)) for row in v119_reference_gen_bond_stats_all))
            for key in (
                "eligible_edges",
                "restored_edges",
                "changed_edges",
                "positive_bonds_restored",
                "no_bonds_restored",
            )
        }
        overall_metrics["v119_final_reference_gen_bond_summary"]["chunks"] = float(
            len(v119_reference_gen_bond_stats_all)
        )
    if v120_post_reference_geometry_relax_stats_all:
        overall_metrics["v120_post_reference_geometry_relax_summary"] = {
            key: float(sum(float(row.get(key, 0.0)) for row in v120_post_reference_geometry_relax_stats_all))
            for key in (
                "graphs",
                "eligible_atoms",
                "mean_generated_delta_norm",
                "max_generated_delta_norm",
                "fixed_max_delta_norm",
                "short_projection_activated",
                "short_edges",
                "long_projection_activated",
                "long_edges",
                "angle_projection_activated",
                "angle_corrected",
            )
        }
        overall_metrics["v120_post_reference_geometry_relax_summary"]["chunks"] = float(
            len(v120_post_reference_geometry_relax_stats_all)
        )
    if v119_fragment_connectivity_graph_stats_all:
        overall_metrics["v119_final_fragment_connectivity_summary"] = {
            key: float(sum(float(row.get(key, 0.0)) for row in v119_fragment_connectivity_graph_stats_all))
            for key in (
                "disconnected_before",
                "disconnected_after",
                "added_bonds",
                "candidate_edges",
                "rejected_probability",
                "rejected_geometry",
                "rejected_valence",
                "rejected_score",
            )
        }
        overall_metrics["v119_final_fragment_connectivity_summary"]["graphs"] = float(
            len(v119_fragment_connectivity_graph_stats_all)
        )
    if raw_density_scores_all:
        overall_metrics["raw_density_mean"] = float(sum(raw_density_scores_all) / len(raw_density_scores_all))
        overall_metrics["raw_density_best_mean"] = float(sum(raw_density_best_all) / len(raw_density_best_all)) if raw_density_best_all else None
    if repaired_density_scores_all:
        overall_metrics["repaired_density_mean"] = float(sum(repaired_density_scores_all) / len(repaired_density_scores_all))
        overall_metrics["repaired_density_best_mean"] = float(sum(repaired_density_best_all) / len(repaired_density_best_all)) if repaired_density_best_all else None
        overall_metrics["density_mean"] = overall_metrics["repaired_density_mean"]
        overall_metrics["density_best_mean"] = overall_metrics["repaired_density_best_mean"]
    if final_rigid_mean_delta_norms:
        overall_metrics["final_rigid_pose_mean_delta_norm"] = float(sum(final_rigid_mean_delta_norms) / len(final_rigid_mean_delta_norms))
        overall_metrics["final_rigid_pose_max_delta_norm"] = float(max(final_rigid_max_delta_norms))

    if args.rdkit_metrics and rdkit_libs is not None and raw_rdkit_aggregate is not None and repaired_rdkit_aggregate is not None:
        raw_rdkit_metrics = base._finalize_rdkit_aggregate(
            aggregate=raw_rdkit_aggregate,
            train_smiles=None,
            rdkit_libs=rdkit_libs,
            diversity_pairs=int(args.diversity_pairs),
        )
        repaired_rdkit_metrics = base._finalize_rdkit_aggregate(
            aggregate=repaired_rdkit_aggregate,
            train_smiles=None,
            rdkit_libs=rdkit_libs,
            diversity_pairs=int(args.diversity_pairs),
        )
        overall_metrics.update(repaired_rdkit_metrics)
        overall_metrics.update({f"raw_{k}": v for k, v in raw_rdkit_metrics.items()})
        overall_metrics.update({f"repaired_{k}": v for k, v in repaired_rdkit_metrics.items()})

    with open(metrics_path, "w") as f:
        json.dump(overall_metrics, f, ensure_ascii=False, indent=2)

    print(f"Wrote protein test generation summary to {summary_path}")
    print(f"Wrote aggregate metrics to {metrics_path}")


if __name__ == "__main__":
    main()
