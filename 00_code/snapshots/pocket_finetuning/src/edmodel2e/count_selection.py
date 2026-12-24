from __future__ import annotations

import math

import torch

from .models.density import sample_volume_at_points
from .postprocess import edge_offsets_from_ptr, graph_plausibility_score, largest_component_fraction, repair_generated_batch


def _repeat_condition(vol: torch.Tensor | None, repeat: int) -> torch.Tensor | None:
    if vol is None:
        return None
    if vol.size(0) == int(repeat):
        return vol
    if vol.size(0) == 1:
        return vol.repeat(int(repeat), 1, 1, 1, 1)
    raise ValueError(f"Cannot broadcast condition batch {tuple(vol.shape)} to repeat={repeat}")


def _bounded_count(
    *,
    count: int,
    min_count: int | None,
    max_count: int | None,
) -> int:
    out = int(count)
    if min_count is not None:
        out = max(out, int(min_count))
    if max_count is not None:
        out = min(out, int(max_count))
    return out


def topk_count_candidates(
    *,
    probs: torch.Tensor,
    size_min_n: int,
    topk: int,
    min_count: int | None = None,
    max_count: int | None = None,
) -> list[tuple[int, float]]:
    if probs.dim() != 2 or probs.size(0) < 1:
        raise ValueError(f"Expected probs [B,K], got {tuple(probs.shape)}")
    k = min(max(int(topk), 1), int(probs.size(1)))
    vals, idx = torch.topk(probs[0], k=k, dim=-1)
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for i in range(int(k)):
        n = _bounded_count(
            count=int(idx[i].item()) + int(size_min_n),
            min_count=min_count,
            max_count=max_count,
        )
        if n in seen:
            continue
        seen.add(n)
        out.append((n, float(vals[i].item())))
    return out


def _density_score_for_sample(
    *,
    volume: torch.Tensor,
    points: torch.Tensor,
    grid_extent: float,
) -> float:
    if points.numel() == 0:
        return float("-inf")
    batch = torch.zeros((points.size(0),), device=points.device, dtype=torch.long)
    sampled = sample_volume_at_points(
        volume=volume,
        points_xyz=points,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    if sampled.numel() == 0:
        return float("-inf")
    return float(sampled.mean().item())


def _count_reference_n(
    *,
    probs: torch.Tensor,
    size_min_n: int,
) -> tuple[int, float]:
    support = torch.arange(
        int(size_min_n),
        int(size_min_n) + int(probs.size(-1)),
        device=probs.device,
        dtype=probs.dtype,
    )
    expected_n = float((probs[0] * support).sum().item())
    argmax_n = int(torch.argmax(probs[0]).item()) + int(size_min_n)
    return argmax_n, expected_n


@torch.no_grad()
def select_best_atom_count(
    model,
    *,
    cctbx: torch.Tensor,
    protein_cctbx: torch.Tensor | None,
    protein_atom_pos: torch.Tensor | None = None,
    protein_atom_type: torch.Tensor | None = None,
    enable_protein_condition: bool,
    topk: int,
    candidate_samples: int,
    steps: int | None,
    project_center: bool,
    max_radius: float | None,
    guidance_scale: float,
    temperature: float = 1.0,
    atom_count_min: int | None = None,
    atom_count_max: int | None = None,
    repair_max_ring_size: int = 7,
    score_volume: torch.Tensor | None = None,
    clash_thresh: float = 0.6,
    edge_distance_prior_strength: float = 0.0,
    step_schedule: str = "uniform",
    stepwise_repair: bool | None = None,
    stepwise_repair_start_t: int = 300,
    stepwise_repair_every: int = 2,
    stepwise_repair_late_threshold_t: int = 80,
    stepwise_repair_late_every: int = 1,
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
) -> dict[str, object]:
    logits, probs = model.predict_atom_count_distribution(
        cctbx=cctbx,
        protein_cctbx=protein_cctbx,
        enable_protein_condition=enable_protein_condition,
        num_graphs=1,
        temperature=float(temperature),
    )
    candidates = topk_count_candidates(
        probs=probs,
        size_min_n=int(model.size_min_n),
        topk=int(topk),
        min_count=atom_count_min,
        max_count=atom_count_max,
    )
    argmax_n, expected_n = _count_reference_n(
        probs=probs,
        size_min_n=int(model.size_min_n),
    )
    if not candidates:
        fallback = _bounded_count(
            count=int(logits.argmax(dim=-1)[0].item()) + int(model.size_min_n),
            min_count=atom_count_min,
            max_count=atom_count_max,
        )
        candidates = [(fallback, 1.0)]

    cond_cctbx = _repeat_condition(cctbx, int(candidate_samples))
    cond_protein = _repeat_condition(protein_cctbx, int(candidate_samples))

    best_n = int(candidates[0][0])
    best_score = -float("inf")
    candidate_scores: list[dict[str, float]] = []
    for n, prob in candidates:
        atom_counts = torch.full((int(candidate_samples),), int(n), device=next(model.parameters()).device, dtype=torch.long)
        out = model.sample(
            atom_counts=atom_counts,
            cctbx=cond_cctbx,
            protein_cctbx=cond_protein,
            protein_atom_pos=protein_atom_pos,
            protein_atom_type=protein_atom_type,
            enable_protein_condition=enable_protein_condition,
            steps=steps,
            project_center=project_center,
            max_radius=max_radius,
            guidance_scale=float(guidance_scale),
            edge_distance_prior_strength=float(edge_distance_prior_strength),
            step_schedule=str(step_schedule),
            stepwise_repair=stepwise_repair,
            stepwise_repair_max_ring_size=int(repair_max_ring_size),
            stepwise_repair_start_t=int(stepwise_repair_start_t),
            stepwise_repair_every=int(stepwise_repair_every),
            stepwise_repair_late_threshold_t=int(stepwise_repair_late_threshold_t),
            stepwise_repair_late_every=int(stepwise_repair_late_every),
            pocket_guidance=bool(pocket_guidance),
            pocket_guidance_start_t=int(pocket_guidance_start_t),
            pocket_clash_strength=float(pocket_clash_strength),
            pocket_contact_strength=float(pocket_contact_strength),
            pocket_boundary_strength=float(pocket_boundary_strength),
            clashsafe_guidance=bool(clashsafe_guidance),
            clashsafe_ligand_strength=float(clashsafe_ligand_strength),
            clashsafe_clash_strength=float(clashsafe_clash_strength),
            clashsafe_boundary_strength=float(clashsafe_boundary_strength),
            clashsafe_anchor_strength=float(clashsafe_anchor_strength),
            clashsafe_max_step=float(clashsafe_max_step),
            clashsafe_tail_density_threshold=float(clashsafe_tail_density_threshold),
            atom_clash_projection=bool(atom_clash_projection),
            atom_clash_strength=float(atom_clash_strength),
            atom_clash_max_step=float(atom_clash_max_step),
            atom_clash_margin=float(atom_clash_margin),
            atom_clash_bond_preserve_strength=float(atom_clash_bond_preserve_strength),
            atom_clash_bond_preserve_min_prob=float(atom_clash_bond_preserve_min_prob),
            atom_clash_bond_preserve_rounds=int(atom_clash_bond_preserve_rounds),
            atom_clash_fragment_rigid_strength=float(atom_clash_fragment_rigid_strength),
            atom_clash_fragment_rigid_min_prob=float(atom_clash_fragment_rigid_min_prob),
            atom_clash_fragment_rigid_mode=str(atom_clash_fragment_rigid_mode),
            atom_clash_fragment_rigid_max_size=int(atom_clash_fragment_rigid_max_size),
            atom_clash_fragment_rigid_min_active_fraction=float(atom_clash_fragment_rigid_min_active_fraction),
            atom_clash_post_rigid_bond_preserve_strength=float(atom_clash_post_rigid_bond_preserve_strength),
            atom_clash_post_rigid_bond_preserve_min_prob=float(atom_clash_post_rigid_bond_preserve_min_prob),
            atom_clash_post_rigid_bond_preserve_rounds=int(atom_clash_post_rigid_bond_preserve_rounds),
        )
        repaired = repair_generated_batch(
            x=out["x"],
            h=out["h"],
            edge_index=out["edge_index"],
            edge_type=out["edge_type"],
            ptr=out["ptr"],
            edge_probs=out.get("edge_probs"),
            sample_proj_steps=1,
            sample_proj_strength=0.15,
            min_distance_scale=float(getattr(model, "min_distance_scale", 0.8)),
            max_ring_size=int(repair_max_ring_size),
        )
        ptr = repaired["ptr"]
        edge_offsets = edge_offsets_from_ptr(ptr)
        graph_scores = []
        density_scores = []
        connectivity_scores = []
        deletion_penalties = []
        downgrade_penalties = []
        for graph_idx in range(int(ptr.numel() - 1)):
            start = int(ptr[graph_idx].item())
            end = int(ptr[graph_idx + 1].item())
            e0 = int(edge_offsets[graph_idx])
            e1 = int(edge_offsets[graph_idx + 1])
            local_edge_index = repaired["edge_index"][:, e0:e1] - start
            local_edge_type = repaired["edge_type"][e0:e1]
            score = graph_plausibility_score(
                atom_types=repaired["h"][start:end],
                positions=repaired["x"][start:end],
                edge_index=local_edge_index,
                edge_type=local_edge_type,
                max_ring_size=int(repair_max_ring_size),
                clash_thresh=float(clash_thresh),
            )
            conn = 0.0
            if repaired["h"][start:end].numel() > 0:
                conn = largest_component_fraction(
                    num_nodes=int(repaired["h"][start:end].numel()),
                    edge_index=local_edge_index,
                    edge_type=local_edge_type,
                )
            graph_stat = repaired.get("graph_stats", [])[graph_idx] if repaired.get("graph_stats") else {}
            num_deleted = float(graph_stat.get("num_deleted", 0.0))
            num_downgraded = float(graph_stat.get("num_downgraded", 0.0))
            # Strongly punish fragmented graphs and candidates that need heavy repair.
            score = (
                score
                - 2.5 * max(0.0, 0.85 - float(conn))
                - 0.12 * num_deleted
                - 0.05 * num_downgraded
            )
            if float(conn) < 0.55:
                score -= 1.5
            density_score = 0.0
            if score_volume is not None:
                density_score = _density_score_for_sample(
                    volume=score_volume,
                    points=repaired["x"][start:end],
                    grid_extent=float(model.grid_extent),
                )
                # Keep density influence, but weaker than fragmentation / repair penalties.
                score = score + 0.08 * density_score
            graph_scores.append(float(score))
            density_scores.append(float(density_score))
            connectivity_scores.append(float(conn))
            deletion_penalties.append(num_deleted)
            downgrade_penalties.append(num_downgraded)
        oversize_linear = max(float(n) - float(argmax_n), 0.0)
        oversize_soft = max(float(n) - float(expected_n), 0.0)
        oversize_penalty = 0.25 * oversize_linear + 0.12 * oversize_soft
        total_score = (
            2.0 * math.log(max(float(prob), 1e-8))
            + (sum(graph_scores) / max(len(graph_scores), 1))
            - oversize_penalty
        )
        candidate_scores.append(
            {
                "n": float(n),
                "prob": float(prob),
                "score": float(total_score),
                "mean_graph_score": float(sum(graph_scores) / max(len(graph_scores), 1)),
                "mean_density_score": float(sum(density_scores) / max(len(density_scores), 1)) if density_scores else 0.0,
                "mean_connectivity": float(sum(connectivity_scores) / max(len(connectivity_scores), 1)) if connectivity_scores else 0.0,
                "mean_num_deleted": float(sum(deletion_penalties) / max(len(deletion_penalties), 1)) if deletion_penalties else 0.0,
                "mean_num_downgraded": float(sum(downgrade_penalties) / max(len(downgrade_penalties), 1)) if downgrade_penalties else 0.0,
                "oversize_penalty": float(oversize_penalty),
                "argmax_n": float(argmax_n),
                "expected_n": float(expected_n),
            }
        )
        if total_score > best_score:
            best_score = float(total_score)
            best_n = int(n)

    return {
        "selected_n": int(best_n),
        "logits": logits.detach().cpu(),
        "probs": probs.detach().cpu(),
        "candidates": [(int(n), float(p)) for n, p in candidates],
        "candidate_probs": [float(p) for _, p in candidates],
        "candidate_scores": candidate_scores,
    }
