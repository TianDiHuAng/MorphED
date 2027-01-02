from __future__ import annotations

import torch
import torch.nn.functional as F

from .density import compute_density_center, sample_volume_at_points

VDW_RADII = torch.tensor([1.70, 1.55, 1.52, 1.47, 1.80, 1.80, 1.75, 1.85], dtype=torch.float32)
POSEBUSTERS_VDW_RADII = torch.tensor(
    [1.70, 1.60, 1.55, 1.50, 1.95, 1.80, 1.80, 1.90],
    dtype=torch.float32,
)


def _odd_kernel(radius_vox: int) -> int:
    radius = max(int(radius_vox), 0)
    return 2 * radius + 1


def _dilate_binary(mask: torch.Tensor, radius_vox: int) -> torch.Tensor:
    radius = max(int(radius_vox), 0)
    if radius <= 0:
        return mask
    kernel = _odd_kernel(radius)
    return F.max_pool3d(mask, kernel_size=kernel, stride=1, padding=radius)


def _coords_like_volume(volume: torch.Tensor, *, grid_extent: float) -> torch.Tensor:
    _, _, depth, height, width = volume.shape
    device = volume.device
    dtype = volume.dtype
    xs = torch.linspace(-float(grid_extent) + float(grid_extent) / float(width), float(grid_extent) - float(grid_extent) / float(width), width, device=device, dtype=dtype)
    ys = torch.linspace(-float(grid_extent) + float(grid_extent) / float(height), float(grid_extent) - float(grid_extent) / float(height), height, device=device, dtype=dtype)
    zs = torch.linspace(-float(grid_extent) + float(grid_extent) / float(depth), float(grid_extent) - float(grid_extent) / float(depth), depth, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack([xx, yy, zz], dim=0).unsqueeze(0)  # [1,3,D,H,W]


def _support_radius(
    *,
    protein: torch.Tensor,
    center: torch.Tensor,
    threshold: float,
    grid_extent: float,
    margin: float,
) -> torch.Tensor:
    coords = _coords_like_volume(protein, grid_extent=grid_extent)
    dist = (coords - center.view(center.size(0), 3, 1, 1, 1)).pow(2).sum(dim=1).sqrt()
    support = (protein.mean(dim=1) > float(threshold))
    masked = dist.masked_fill(~support, 0.0).reshape(protein.size(0), -1)
    radius = masked.max(dim=1).values
    fallback = torch.full_like(radius, float(grid_extent) * 0.5)
    radius = torch.where(radius > 1e-6, radius + float(margin), fallback)
    return radius


def _finite_difference_grad(field: torch.Tensor, *, grid_extent: float) -> torch.Tensor:
    _, _, depth, height, width = field.shape
    dx = 2.0 * float(grid_extent) / max(int(width), 1)
    dy = 2.0 * float(grid_extent) / max(int(height), 1)
    dz = 2.0 * float(grid_extent) / max(int(depth), 1)
    grad_x = torch.zeros_like(field)
    grad_y = torch.zeros_like(field)
    grad_z = torch.zeros_like(field)
    if width > 2:
        grad_x[..., :, :, 1:-1] = (field[..., :, :, 2:] - field[..., :, :, :-2]) / (2.0 * dx)
    if height > 2:
        grad_y[..., :, 1:-1, :] = (field[..., :, 2:, :] - field[..., :, :-2, :]) / (2.0 * dy)
    if depth > 2:
        grad_z[..., 1:-1, :, :] = (field[..., 2:, :, :] - field[..., :-2, :, :]) / (2.0 * dz)
    return torch.cat([grad_x, grad_y, grad_z], dim=1)


def build_pocket_fields(
    *,
    protein_cctbx: torch.Tensor,
    grid_extent: float,
    excluded_threshold: float = 0.2,
    excluded_radius_vox: int = 1,
    contact_radius_vox: int = 3,
    boundary_margin: float = 2.0,
) -> dict[str, torch.Tensor]:
    if protein_cctbx.dim() != 5:
        raise ValueError(f"protein_cctbx must be [B,C,D,H,W], got {tuple(protein_cctbx.shape)}")
    protein = protein_cctbx.mean(dim=1, keepdim=True).clamp_min(0.0)
    hard = (protein > float(excluded_threshold)).to(dtype=protein.dtype)
    excluded = _dilate_binary(hard, int(excluded_radius_vox)).clamp(0.0, 1.0)
    outer = _dilate_binary(hard, max(int(contact_radius_vox), int(excluded_radius_vox))).clamp(0.0, 1.0)
    contact = (outer - excluded).clamp(0.0, 1.0)

    center = compute_density_center(volume=protein, grid_extent=float(grid_extent)).to(dtype=protein.dtype)
    radius = _support_radius(
        protein=protein,
        center=center,
        threshold=float(excluded_threshold),
        grid_extent=float(grid_extent),
        margin=float(boundary_margin),
    )
    coords = _coords_like_volume(protein, grid_extent=float(grid_extent))
    dist = (coords - center.view(center.size(0), 3, 1, 1, 1)).pow(2).sum(dim=1, keepdim=True).sqrt()
    boundary = ((dist - radius.view(radius.size(0), 1, 1, 1, 1)) / max(float(boundary_margin), 1e-6)).clamp_min(0.0)

    return {
        "excluded": excluded.detach(),
        "contact": contact.detach(),
        "boundary": boundary.detach(),
        "center": center.detach(),
        "radius": radius.detach(),
        "excluded_grad": _finite_difference_grad(excluded, grid_extent=float(grid_extent)).detach(),
        "contact_grad": _finite_difference_grad(contact, grid_extent=float(grid_extent)).detach(),
    }


def build_ligand_support_fields(
    *,
    ligand_cctbx: torch.Tensor,
    grid_extent: float,
) -> dict[str, torch.Tensor]:
    if ligand_cctbx.dim() != 5:
        raise ValueError(f"ligand_cctbx must be [B,C,D,H,W], got {tuple(ligand_cctbx.shape)}")
    density = ligand_cctbx.mean(dim=1, keepdim=True).clamp_min(0.0)
    return {
        "density": density.detach(),
        "density_grad": _finite_difference_grad(density, grid_extent=float(grid_extent)).detach(),
    }


def sample_volume_at_points_grad(
    *,
    volume: torch.Tensor,
    points_xyz: torch.Tensor,
    batch: torch.Tensor,
    grid_extent: float,
    align_corners: bool = True,
) -> torch.Tensor:
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    if points_xyz.dim() != 2 or points_xyz.size(-1) != 3:
        raise ValueError(f"points_xyz must be [N,3], got {tuple(points_xyz.shape)}")
    if batch.dim() != 1 or batch.numel() != points_xyz.size(0):
        raise ValueError("batch must be [N] matching points_xyz")

    num_graphs, channels, _, _, _ = volume.shape
    num_nodes = int(points_xyz.size(0))
    if num_nodes == 0:
        return volume.new_zeros((0, channels))

    chunks = []
    for graph_idx in range(num_graphs):
        node_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if node_idx.numel() == 0:
            continue
        pts = points_xyz[node_idx]
        grid = (pts / max(float(grid_extent), 1e-6)).clamp(-1.0, 1.0)
        grid = grid.view(1, int(node_idx.numel()), 1, 1, 3)
        sampled = F.grid_sample(volume[graph_idx : graph_idx + 1], grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
        sampled = sampled.squeeze(0).squeeze(-1).squeeze(-1).transpose(0, 1)
        chunks.append((node_idx, sampled))

    out = volume.new_zeros((num_nodes, channels))
    for node_idx, sampled in chunks:
        out[node_idx] = sampled
    return out


def pocket_field_losses(
    *,
    pred_x_abs: torch.Tensor,
    batch: torch.Tensor,
    fields: dict[str, torch.Tensor],
    grid_extent: float,
    clash_tolerance: float = 0.05,
    contact_target: float = 0.15,
    contact_top_fraction: float = 0.25,
) -> dict[str, torch.Tensor]:
    if pred_x_abs.numel() == 0:
        zero = pred_x_abs.new_zeros(())
        return {"clash": zero, "contact": zero, "boundary": zero}

    excluded_v = sample_volume_at_points_grad(
        volume=fields["excluded"].to(device=pred_x_abs.device, dtype=pred_x_abs.dtype),
        points_xyz=pred_x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    ).squeeze(-1)
    contact_v = sample_volume_at_points_grad(
        volume=fields["contact"].to(device=pred_x_abs.device, dtype=pred_x_abs.dtype),
        points_xyz=pred_x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    ).squeeze(-1)
    boundary_v = sample_volume_at_points_grad(
        volume=fields["boundary"].to(device=pred_x_abs.device, dtype=pred_x_abs.dtype),
        points_xyz=pred_x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    ).squeeze(-1)

    clash = (excluded_v - float(clash_tolerance)).clamp_min(0.0).pow(2).mean()
    boundary = boundary_v.pow(2).mean()

    contact_terms = []
    num_graphs = int(fields["excluded"].size(0))
    for graph_idx in range(num_graphs):
        vals = contact_v[batch == graph_idx]
        if vals.numel() == 0:
            continue
        k = max(1, int(round(float(contact_top_fraction) * int(vals.numel()))))
        top_vals = torch.topk(vals, k=min(k, int(vals.numel())), dim=0).values
        contact_terms.append((float(contact_target) - top_vals.mean()).clamp_min(0.0).pow(2))
    contact = torch.stack(contact_terms).mean() if contact_terms else pred_x_abs.new_zeros(())
    return {"clash": clash, "contact": contact, "boundary": boundary}


def apply_pocket_guidance(
    *,
    x_abs: torch.Tensor,
    batch: torch.Tensor,
    fields: dict[str, torch.Tensor],
    grid_extent: float,
    clash_strength: float,
    contact_strength: float,
    boundary_strength: float,
) -> torch.Tensor:
    if x_abs.numel() == 0:
        return x_abs
    dtype = x_abs.dtype
    device = x_abs.device
    excluded = sample_volume_at_points_grad(
        volume=fields["excluded"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    boundary = sample_volume_at_points_grad(
        volume=fields["boundary"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    g_excl = sample_volume_at_points_grad(
        volume=fields["excluded_grad"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    g_contact = sample_volume_at_points_grad(
        volume=fields["contact_grad"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    center = fields["center"].to(device=device, dtype=dtype)
    direction_to_center = center[batch] - x_abs
    direction_to_center = direction_to_center / direction_to_center.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    guided = x_abs
    if float(clash_strength) != 0.0:
        guided = guided - float(clash_strength) * excluded.clamp_min(0.0) * g_excl
    if float(contact_strength) != 0.0:
        guided = guided + float(contact_strength) * g_contact
    if float(boundary_strength) != 0.0:
        guided = guided + float(boundary_strength) * boundary.clamp_min(0.0) * direction_to_center
    return guided


def apply_clashsafe_guidance(
    *,
    x_abs: torch.Tensor,
    batch: torch.Tensor,
    protein_fields: dict[str, torch.Tensor],
    ligand_fields: dict[str, torch.Tensor],
    grid_extent: float,
    ligand_strength: float,
    clash_strength: float,
    boundary_strength: float,
    anchor_strength: float,
    max_step: float,
    tail_density_threshold: float,
) -> torch.Tensor:
    if x_abs.numel() == 0:
        return x_abs

    dtype = x_abs.dtype
    device = x_abs.device
    ligand_density = sample_volume_at_points_grad(
        volume=ligand_fields["density"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    ligand_grad = sample_volume_at_points_grad(
        volume=ligand_fields["density_grad"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    excluded = sample_volume_at_points_grad(
        volume=protein_fields["excluded"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    boundary = sample_volume_at_points_grad(
        volume=protein_fields["boundary"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    excluded_grad = sample_volume_at_points_grad(
        volume=protein_fields["excluded_grad"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )

    center = protein_fields["center"].to(device=device, dtype=dtype)
    direction_to_center = center[batch] - x_abs
    direction_to_center = direction_to_center / direction_to_center.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    direction_from_center = -direction_to_center

    threshold = max(float(tail_density_threshold), 1e-6)
    tail_weight = ((threshold - ligand_density) / threshold).clamp(0.0, 1.0)
    clash_weight = excluded.clamp_min(0.0)

    step = torch.zeros_like(x_abs)
    if float(ligand_strength) != 0.0:
        step = step + float(ligand_strength) * tail_weight * ligand_grad
    if float(clash_strength) != 0.0:
        # The binary excluded field has flat interiors; the radial fallback keeps
        # deeply buried atoms moving even when the sampled gradient is near zero.
        repel = -excluded_grad + 0.25 * direction_from_center
        step = step + float(clash_strength) * clash_weight * repel
    if float(boundary_strength) != 0.0:
        step = step + float(boundary_strength) * boundary.clamp_min(0.0) * direction_to_center

    if float(anchor_strength) > 0.0:
        high_density = ((ligand_density - threshold) / max(1.0 - threshold, 1e-6)).clamp(0.0, 1.0)
        non_clashing = (1.0 - clash_weight.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        anchor_scale = (1.0 - float(anchor_strength) * high_density * non_clashing).clamp(0.2, 1.0)
        step = step * anchor_scale

    if float(max_step) > 0.0:
        norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * torch.minimum(torch.ones_like(norm), torch.full_like(norm, float(max_step)) / norm)

    return x_abs + step


def compute_clashsafe_rigid_delta(
    *,
    x_abs: torch.Tensor,
    batch: torch.Tensor,
    protein_fields: dict[str, torch.Tensor],
    ligand_fields: dict[str, torch.Tensor] | None,
    grid_extent: float,
    ligand_strength: float,
    clash_strength: float,
    boundary_strength: float,
    max_step: float,
    tail_density_threshold: float,
) -> torch.Tensor:
    """Compute one whole-graph translation from pocket/ligand field forces."""
    if x_abs.numel() == 0:
        num_graphs = int(protein_fields["excluded"].size(0))
        return protein_fields["excluded"].new_zeros((num_graphs, 3))

    dtype = x_abs.dtype
    device = x_abs.device
    num_graphs = int(protein_fields["excluded"].size(0))
    excluded = sample_volume_at_points_grad(
        volume=protein_fields["excluded"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    boundary = sample_volume_at_points_grad(
        volume=protein_fields["boundary"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )
    excluded_grad = sample_volume_at_points_grad(
        volume=protein_fields["excluded_grad"].to(device=device, dtype=dtype),
        points_xyz=x_abs,
        batch=batch,
        grid_extent=float(grid_extent),
    )

    center = protein_fields["center"].to(device=device, dtype=dtype)
    direction_to_center = center[batch] - x_abs
    direction_to_center = direction_to_center / direction_to_center.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    direction_from_center = -direction_to_center

    step = torch.zeros_like(x_abs)
    weight = excluded.clamp_min(0.0)
    if float(clash_strength) != 0.0:
        repel = -excluded_grad + 0.25 * direction_from_center
        step = step + float(clash_strength) * weight * repel
    if float(boundary_strength) != 0.0:
        boundary_weight = boundary.clamp_min(0.0)
        step = step + float(boundary_strength) * boundary_weight * direction_to_center
        weight = weight + boundary_weight

    if ligand_fields is not None and float(ligand_strength) != 0.0:
        ligand_density = sample_volume_at_points_grad(
            volume=ligand_fields["density"].to(device=device, dtype=dtype),
            points_xyz=x_abs,
            batch=batch,
            grid_extent=float(grid_extent),
        )
        ligand_grad = sample_volume_at_points_grad(
            volume=ligand_fields["density_grad"].to(device=device, dtype=dtype),
            points_xyz=x_abs,
            batch=batch,
            grid_extent=float(grid_extent),
        )
        threshold = max(float(tail_density_threshold), 1e-6)
        tail_weight = ((threshold - ligand_density) / threshold).clamp(0.0, 1.0)
        step = step + float(ligand_strength) * tail_weight * ligand_grad
        weight = weight + tail_weight

    weighted_step = step * weight.clamp_min(0.0)
    sums = x_abs.new_zeros((num_graphs, 3))
    sums.index_add_(0, batch, weighted_step)
    denom = x_abs.new_zeros((num_graphs, 1))
    denom.index_add_(0, batch, weight.clamp_min(0.0))
    delta = sums / denom.clamp_min(1e-6)
    delta = torch.where(denom > 1e-6, delta, torch.zeros_like(delta))

    if float(max_step) > 0.0:
        norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta = delta * torch.minimum(torch.ones_like(norm), torch.full_like(norm, float(max_step)) / norm)
    return delta


@torch.no_grad()
def compute_protein_atom_rigid_delta(
    *,
    x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float,
    max_step: float,
    direction_count: int = 26,
    worst_weight: float = 1.0,
) -> torch.Tensor:
    """Choose a rigid translation that reduces exact protein-atom clashes."""
    num_graphs = int(batch.max().item() + 1) if batch.numel() else 0
    delta = x_abs.new_zeros((num_graphs, 3))
    if (
        x_abs.numel() == 0
        or protein_atom_pos is None
        or protein_atom_types is None
        or protein_atom_batch is None
        or protein_atom_pos.numel() == 0
        or float(max_step) <= 0.0
    ):
        return delta

    radii = VDW_RADII.to(device=x_abs.device, dtype=x_abs.dtype)
    ligand_types = ligand_atom_types.to(device=x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=x_abs.device, dtype=x_abs.dtype)
    protein_types = protein_atom_types.to(device=x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_batch = protein_atom_batch.to(device=x_abs.device, dtype=torch.long)

    fixed_directions = [
        (dx, dy, dz)
        for dx in (-1.0, 0.0, 1.0)
        for dy in (-1.0, 0.0, 1.0)
        for dz in (-1.0, 0.0, 1.0)
        if not (dx == 0.0 and dy == 0.0 and dz == 0.0)
    ]
    fixed = x_abs.new_tensor(fixed_directions)
    fixed = fixed / fixed.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    fixed = fixed[: max(int(direction_count), 0)]

    for graph_idx in range(num_graphs):
        lig_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            continue

        lig = x_abs[lig_idx]
        lig_types = ligand_types[lig_idx]
        prot = protein_pos[prot_idx]
        prot_types = protein_types[prot_idx]

        lig_center = lig.mean(dim=0)
        lig_radius = (lig - lig_center).norm(dim=-1).max()
        max_allowed = radii[lig_types].max() + radii[prot_types].max() - float(margin)
        local_radius = lig_radius + max_allowed + float(max_step) + 0.5
        local_mask = (prot - lig_center).norm(dim=-1) <= local_radius
        if bool(local_mask.any()):
            prot = prot[local_mask]
            prot_types = prot_types[local_mask]

        base_dist = torch.cdist(lig, prot).clamp_min(1.0e-8)
        allowed = (
            radii[lig_types].view(-1, 1)
            + radii[prot_types].view(1, -1)
            - float(margin)
        )
        base_overlap, nearest_idx = (allowed - base_dist).max(dim=1)
        active = base_overlap > 0.0
        if not bool(active.any()):
            continue

        repel = lig - prot[nearest_idx]
        repel = repel / repel.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        overlap_weight = base_overlap.clamp_min(0.0).pow(2)
        weighted_direction = (repel * overlap_weight.unsqueeze(-1)).sum(dim=0)
        weighted_direction = weighted_direction / weighted_direction.norm().clamp_min(1.0e-8)

        active_idx = active.nonzero(as_tuple=False).view(-1)
        active_idx = active_idx[torch.argsort(base_overlap[active_idx], descending=True)]
        candidate_directions = torch.cat(
            [weighted_direction.view(1, 3), repel[active_idx[:8]], fixed],
            dim=0,
        )
        candidate_directions = candidate_directions[
            candidate_directions.norm(dim=-1) > 1.0e-8
        ]
        candidate_directions = candidate_directions / candidate_directions.norm(
            dim=-1, keepdim=True
        ).clamp_min(1.0e-8)

        candidate_steps = torch.cat(
            [
                lig.new_zeros((1, 3)),
                0.5 * float(max_step) * candidate_directions,
                float(max_step) * candidate_directions,
            ],
            dim=0,
        )
        trial = lig.unsqueeze(0) + candidate_steps.unsqueeze(1)
        trial_dist = torch.linalg.vector_norm(
            trial.unsqueeze(2) - prot.view(1, 1, -1, 3),
            dim=-1,
        ).clamp_min(1.0e-8)
        trial_overlap = (allowed.unsqueeze(0) - trial_dist).clamp_min(0.0).amax(dim=-1)
        score = (
            trial_overlap.pow(2).mean(dim=-1)
            + float(worst_weight) * trial_overlap.amax(dim=-1).pow(2)
        )
        best_idx = int(score.argmin().item())
        if best_idx > 0 and bool(score[best_idx] + 1.0e-8 < score[0]):
            delta[graph_idx] = candidate_steps[best_idx]

    return delta


@torch.no_grad()
def compute_protein_atom_rigid_clearance_delta(
    *,
    x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    clash_scale: float,
    max_step: float,
    direction_count: int = 26,
    clearance_eps: float = 1.0e-3,
) -> torch.Tensor:
    """Find the shortest bounded ray step that exactly clears VDW clashes."""
    num_graphs = int(batch.max().item() + 1) if batch.numel() else 0
    delta = x_abs.new_zeros((num_graphs, 3))
    if (
        x_abs.numel() == 0
        or protein_atom_pos is None
        or protein_atom_types is None
        or protein_atom_batch is None
        or protein_atom_pos.numel() == 0
        or float(clash_scale) <= 0.0
        or float(max_step) <= 0.0
    ):
        return delta

    radii = POSEBUSTERS_VDW_RADII.to(device=x_abs.device, dtype=x_abs.dtype)
    ligand_types = ligand_atom_types.to(
        device=x_abs.device,
        dtype=torch.long,
    ).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=x_abs.device, dtype=x_abs.dtype)
    protein_types = protein_atom_types.to(
        device=x_abs.device,
        dtype=torch.long,
    ).clamp(0, radii.numel() - 1)
    protein_batch = protein_atom_batch.to(device=x_abs.device, dtype=torch.long)

    fixed_directions = [
        (dx, dy, dz)
        for dx in (-1.0, 0.0, 1.0)
        for dy in (-1.0, 0.0, 1.0)
        for dz in (-1.0, 0.0, 1.0)
        if not (dx == 0.0 and dy == 0.0 and dz == 0.0)
    ]
    fixed = x_abs.new_tensor(fixed_directions)
    fixed = fixed / fixed.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    fixed = fixed[: max(int(direction_count), 0)]

    for graph_idx in range(num_graphs):
        lig_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            continue

        lig = x_abs[lig_idx]
        lig_types = ligand_types[lig_idx]
        prot = protein_pos[prot_idx]
        prot_types = protein_types[prot_idx]

        lig_center = lig.mean(dim=0)
        lig_radius = (lig - lig_center).norm(dim=-1).max()
        max_allowed = float(clash_scale) * (
            radii[lig_types].max() + radii[prot_types].max()
        )
        local_radius = lig_radius + max_allowed + float(max_step) + 0.5
        local_mask = (prot - lig_center).norm(dim=-1) <= local_radius
        if bool(local_mask.any()):
            prot = prot[local_mask]
            prot_types = prot_types[local_mask]

        allowed = float(clash_scale) * (
            radii[lig_types].view(-1, 1)
            + radii[prot_types].view(1, -1)
        )
        base_dist = torch.cdist(lig, prot).clamp_min(1.0e-8)
        overlap = allowed - base_dist
        active_pairs = (overlap > 0.0).nonzero(as_tuple=False)
        if active_pairs.numel() == 0:
            continue

        repel = lig[active_pairs[:, 0]] - prot[active_pairs[:, 1]]
        repel = repel / repel.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        weights = overlap[
            active_pairs[:, 0],
            active_pairs[:, 1],
        ].pow(2)
        weighted_direction = (repel * weights.unsqueeze(-1)).sum(dim=0)
        weighted_direction = weighted_direction / weighted_direction.norm().clamp_min(1.0e-8)
        active_order = torch.argsort(weights, descending=True)
        candidate_directions = torch.cat(
            [
                weighted_direction.view(1, 3),
                repel[active_order[:16]],
                fixed,
            ],
            dim=0,
        )
        candidate_directions = candidate_directions[
            candidate_directions.norm(dim=-1) > 1.0e-8
        ]
        candidate_directions = candidate_directions / candidate_directions.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1.0e-8)

        pair_relative = (lig.unsqueeze(1) - prot.unsqueeze(0)).reshape(-1, 3)
        pair_allowed = allowed.reshape(-1)
        pair_relative_sq = pair_relative.pow(2).sum(dim=-1)
        best_step = float("inf")
        best_delta: torch.Tensor | None = None

        for direction in candidate_directions:
            projection = pair_relative @ direction
            discriminant = (
                projection.pow(2)
                - (pair_relative_sq - pair_allowed.pow(2))
            )
            intersects = discriminant > 0.0
            if not bool(intersects.any()):
                continue

            roots = discriminant[intersects].sqrt()
            projected = projection[intersects]
            starts = -projected - roots
            ends = -projected + roots
            forward = ends >= 0.0
            if not bool(forward.any()):
                continue
            starts = starts[forward].clamp_min(0.0)
            ends = ends[forward]
            order = torch.argsort(starts)
            starts = starts[order]
            ends = ends[order]
            cumulative_end = torch.cummax(ends, dim=0).values
            previous_end = torch.cat(
                [cumulative_end.new_zeros((1,)), cumulative_end[:-1]],
                dim=0,
            )
            gaps = starts > previous_end + 1.0e-6
            gap_idx = gaps.nonzero(as_tuple=False).view(-1)
            if gap_idx.numel() and int(gap_idx[0].item()) == 0:
                continue
            component_end_idx = (
                int(gap_idx[0].item()) - 1
                if gap_idx.numel()
                else int(cumulative_end.numel() - 1)
            )
            step = float(cumulative_end[component_end_idx].item()) + float(clearance_eps)
            if step > float(max_step) or step >= best_step:
                continue

            candidate_delta = direction * step
            trial_dist = torch.cdist(
                lig + candidate_delta.view(1, 3),
                prot,
            ).clamp_min(1.0e-8)
            if bool(((allowed - trial_dist) > 1.0e-6).any()):
                continue
            best_step = step
            best_delta = candidate_delta

        if best_delta is not None:
            delta[graph_idx] = best_delta

    return delta


@torch.no_grad()
def apply_protein_atom_rigid_rotation_step(
    *,
    x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float,
    max_rotation_deg: float,
    worst_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one score-improving whole-graph rotation around the ligand center."""
    num_graphs = int(batch.max().item() + 1) if batch.numel() else 0
    angles = x_abs.new_zeros((num_graphs,))
    rotation_matrices = torch.eye(
        3,
        device=x_abs.device,
        dtype=x_abs.dtype,
    ).unsqueeze(0).repeat(num_graphs, 1, 1)
    if (
        x_abs.numel() == 0
        or protein_atom_pos is None
        or protein_atom_types is None
        or protein_atom_batch is None
        or protein_atom_pos.numel() == 0
        or float(max_rotation_deg) <= 0.0
    ):
        return x_abs, angles, rotation_matrices

    out = x_abs.clone()
    radii = VDW_RADII.to(device=x_abs.device, dtype=x_abs.dtype)
    ligand_types = ligand_atom_types.to(device=x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=x_abs.device, dtype=x_abs.dtype)
    protein_types = protein_atom_types.to(device=x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_batch = protein_atom_batch.to(device=x_abs.device, dtype=torch.long)
    fixed_axes = x_abs.new_tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    max_angle = float(max_rotation_deg) * torch.pi / 180.0

    for graph_idx in range(num_graphs):
        lig_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() <= 1 or prot_idx.numel() == 0:
            continue
        lig = out[lig_idx]
        lig_types = ligand_types[lig_idx]
        prot = protein_pos[prot_idx]
        prot_types = protein_types[prot_idx]
        center = lig.mean(dim=0, keepdim=True)
        relative = lig - center

        allowed = (
            radii[lig_types].view(-1, 1)
            + radii[prot_types].view(1, -1)
            - float(margin)
        )
        base_dist = torch.cdist(lig, prot).clamp_min(1.0e-8)
        base_overlap, nearest_idx = (allowed - base_dist).max(dim=1)
        active_idx = (base_overlap > 0.0).nonzero(as_tuple=False).view(-1)
        if active_idx.numel() == 0:
            continue
        active_idx = active_idx[torch.argsort(base_overlap[active_idx], descending=True)]
        active_idx = active_idx[:8]

        repel = lig[active_idx] - prot[nearest_idx[active_idx]]
        repel = repel / repel.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        derived_axes = torch.cross(relative[active_idx], repel, dim=-1)
        derived_axes = derived_axes[
            derived_axes.norm(dim=-1) > 1.0e-8
        ]
        axes = torch.cat([derived_axes, fixed_axes], dim=0)
        axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)

        angle_values = x_abs.new_tensor(
            [-max_angle, -0.5 * max_angle, 0.5 * max_angle, max_angle]
        )
        candidate_axes = axes.repeat_interleave(angle_values.numel(), dim=0)
        candidate_angles = angle_values.repeat(axes.size(0))
        cos_a = candidate_angles.cos().view(-1, 1, 1)
        sin_a = candidate_angles.sin().view(-1, 1, 1)
        axis = candidate_axes.view(-1, 1, 3)
        rel = relative.view(1, -1, 3)
        rotated = (
            rel * cos_a
            + torch.cross(axis.expand(-1, rel.size(1), -1), rel.expand(axis.size(0), -1, -1), dim=-1) * sin_a
            + axis * (rel * axis).sum(dim=-1, keepdim=True) * (1.0 - cos_a)
        )
        trial = torch.cat([lig.unsqueeze(0), center.view(1, 1, 3) + rotated], dim=0)
        trial_dist = torch.linalg.vector_norm(
            trial.unsqueeze(2) - prot.view(1, 1, -1, 3),
            dim=-1,
        ).clamp_min(1.0e-8)
        trial_overlap = (allowed.unsqueeze(0) - trial_dist).clamp_min(0.0).amax(dim=-1)
        score = (
            trial_overlap.pow(2).mean(dim=-1)
            + float(worst_weight) * trial_overlap.amax(dim=-1).pow(2)
        )
        best_idx = int(score.argmin().item())
        if best_idx > 0 and bool(score[best_idx] + 1.0e-8 < score[0]):
            out[lig_idx] = trial[best_idx]
            selected_axis = candidate_axes[best_idx - 1]
            selected_angle = candidate_angles[best_idx - 1]
            angles[graph_idx] = selected_angle
            axis_x, axis_y, axis_z = selected_axis.unbind()
            zero = selected_axis.new_zeros(())
            skew = torch.stack(
                [
                    torch.stack([zero, -axis_z, axis_y]),
                    torch.stack([axis_z, zero, -axis_x]),
                    torch.stack([-axis_y, axis_x, zero]),
                ]
            )
            identity = torch.eye(
                3,
                device=x_abs.device,
                dtype=x_abs.dtype,
            )
            rotation_matrices[graph_idx] = (
                identity * selected_angle.cos()
                + skew * selected_angle.sin()
                + torch.outer(selected_axis, selected_axis)
                * (1.0 - selected_angle.cos())
            )

    return out, angles, rotation_matrices


def protein_atom_clash_loss(
    *,
    ligand_x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    ligand_batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float = 0.25,
) -> torch.Tensor:
    if ligand_x_abs.numel() == 0 or protein_atom_pos is None or protein_atom_types is None or protein_atom_batch is None:
        return ligand_x_abs.new_zeros(())
    if protein_atom_pos.numel() == 0:
        return ligand_x_abs.new_zeros(())

    radii = VDW_RADII.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    ligand_types = ligand_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_types = protein_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    protein_batch = protein_atom_batch.to(device=ligand_x_abs.device, dtype=torch.long)

    losses = []
    num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
    for graph_idx in range(num_graphs):
        lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            continue
        lig = ligand_x_abs[lig_idx]
        prot = protein_pos[prot_idx]
        dist = torch.cdist(lig, prot).clamp_min(1e-6)
        allowed = radii[ligand_types[lig_idx]].view(-1, 1) + radii[protein_types[prot_idx]].view(1, -1) - float(margin)
        overlap = (allowed - dist).clamp_min(0.0)
        # Use the worst protein overlap per ligand atom so the loss is not diluted
        # by many distant protein atoms.
        losses.append(overlap.max(dim=1).values.pow(2).mean())
    return torch.stack(losses).mean() if losses else ligand_x_abs.new_zeros(())


def protein_vdw_signed_distance(
    *,
    ligand_x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    ligand_batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float = 0.25,
) -> torch.Tensor:
    if ligand_x_abs.numel() == 0:
        return ligand_x_abs.new_zeros((0,))
    if protein_atom_pos is None or protein_atom_types is None or protein_atom_batch is None:
        return ligand_x_abs.new_zeros((int(ligand_x_abs.size(0)),))
    if protein_atom_pos.numel() == 0:
        return ligand_x_abs.new_zeros((int(ligand_x_abs.size(0)),))

    radii = VDW_RADII.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    ligand_types = ligand_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_types = protein_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    protein_batch = protein_atom_batch.to(device=ligand_x_abs.device, dtype=torch.long)

    signed_distance = torch.zeros((int(ligand_x_abs.size(0)),), device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
    for graph_idx in range(num_graphs):
        lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0:
            continue
        if prot_idx.numel() == 0:
            signed_distance[lig_idx] = 0.0
            continue
        lig = ligand_x_abs[lig_idx]
        prot = protein_pos[prot_idx]
        dist = torch.cdist(lig, prot).clamp_min(1e-6)
        allowed = radii[ligand_types[lig_idx]].view(-1, 1) + radii[protein_types[prot_idx]].view(1, -1) - float(margin)
        signed_distance[lig_idx] = (dist - allowed).min(dim=1).values
    return signed_distance


def protein_vdw_sdf_clash_loss(
    *,
    ligand_x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    ligand_batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float = 0.25,
    target_distance: float = 0.0,
    power: float = 2.0,
) -> torch.Tensor:
    signed_distance = protein_vdw_signed_distance(
        ligand_x_abs=ligand_x_abs,
        ligand_atom_types=ligand_atom_types,
        ligand_batch=ligand_batch,
        protein_atom_pos=protein_atom_pos,
        protein_atom_types=protein_atom_types,
        protein_atom_batch=protein_atom_batch,
        margin=float(margin),
    )
    if signed_distance.numel() == 0:
        return ligand_x_abs.new_zeros(())
    violation = (float(target_distance) - signed_distance).clamp_min(0.0)
    if float(power) != 2.0:
        violation = violation.pow(float(power))
    else:
        violation = violation.pow(2)
    return violation.mean()


def low_density_protein_atom_clash_loss(
    *,
    ligand_x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    ligand_batch: torch.Tensor,
    ligand_density: torch.Tensor | None,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float = 0.35,
    density_threshold: float = 0.25,
    density_gamma: float = 1.0,
    grid_extent: float = 12.0,
) -> torch.Tensor:
    if (
        ligand_x_abs.numel() == 0
        or ligand_density is None
        or protein_atom_pos is None
        or protein_atom_types is None
        or protein_atom_batch is None
        or protein_atom_pos.numel() == 0
        or float(density_threshold) <= 0.0
    ):
        return ligand_x_abs.new_zeros(())

    radii = VDW_RADII.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    ligand_types = ligand_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_types = protein_atom_types.to(device=ligand_x_abs.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)
    protein_batch = protein_atom_batch.to(device=ligand_x_abs.device, dtype=torch.long)
    ligand_density = ligand_density.to(device=ligand_x_abs.device, dtype=ligand_x_abs.dtype)

    sampled_density = sample_volume_at_points(
        volume=ligand_density,
        points_xyz=ligand_x_abs,
        batch=ligand_batch.to(device=ligand_x_abs.device, dtype=torch.long),
        grid_extent=float(grid_extent),
    ).amax(dim=-1)
    low_density = ((float(density_threshold) - sampled_density) / max(float(density_threshold), 1e-6)).clamp(0.0, 1.0)
    if float(density_gamma) != 1.0:
        low_density = low_density.pow(float(density_gamma))

    losses = []
    num_graphs = int(ligand_batch.max().item() + 1) if ligand_batch.numel() else 0
    for graph_idx in range(num_graphs):
        lig_idx = (ligand_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            continue
        lig = ligand_x_abs[lig_idx]
        prot = protein_pos[prot_idx]
        dist = torch.cdist(lig, prot).clamp_min(1e-6)
        allowed = radii[ligand_types[lig_idx]].view(-1, 1) + radii[protein_types[prot_idx]].view(1, -1) - float(margin)
        overlap = (allowed - dist).clamp_min(0.0).max(dim=1).values
        losses.append(overlap.pow(2) * low_density[lig_idx])
    if not losses:
        return ligand_x_abs.new_zeros(())
    return torch.cat(losses).mean()


def apply_protein_atom_clash_projection(
    *,
    x_abs: torch.Tensor,
    ligand_atom_types: torch.Tensor,
    batch: torch.Tensor,
    protein_atom_pos: torch.Tensor | None,
    protein_atom_types: torch.Tensor | None,
    protein_atom_batch: torch.Tensor | None,
    margin: float,
    strength: float,
    max_step: float,
    edge_index: torch.Tensor | None = None,
    edge_probs: torch.Tensor | None = None,
    bond_preserve_strength: float = 0.0,
    bond_preserve_min_prob: float = 0.35,
    bond_preserve_rounds: int = 1,
    fragment_rigid_strength: float = 0.0,
    fragment_rigid_min_prob: float = 0.45,
    fragment_rigid_mode: str = "active_component",
    fragment_rigid_max_size: int = 6,
    fragment_rigid_min_active_fraction: float = 1.0,
    post_rigid_bond_preserve_strength: float = 0.0,
    post_rigid_bond_preserve_min_prob: float = 0.35,
    post_rigid_bond_preserve_rounds: int = 1,
) -> torch.Tensor:
    if (
        x_abs.numel() == 0
        or protein_atom_pos is None
        or protein_atom_types is None
        or protein_atom_batch is None
        or protein_atom_pos.numel() == 0
        or float(strength) == 0.0
    ):
        return x_abs

    dtype = x_abs.dtype
    device = x_abs.device
    radii = VDW_RADII.to(device=device, dtype=dtype)
    ligand_types = ligand_atom_types.to(device=device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_types = protein_atom_types.to(device=device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_atom_pos.to(device=device, dtype=dtype)
    protein_batch = protein_atom_batch.to(device=device, dtype=torch.long)

    step = torch.zeros_like(x_abs)
    num_graphs = int(batch.max().item() + 1) if batch.numel() else 0
    for graph_idx in range(num_graphs):
        lig_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        prot_idx = (protein_batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            continue
        lig = x_abs[lig_idx]
        prot = protein_pos[prot_idx]
        delta = lig.unsqueeze(1) - prot.unsqueeze(0)
        dist = delta.norm(dim=-1).clamp_min(1e-6)
        allowed = radii[ligand_types[lig_idx]].view(-1, 1) + radii[protein_types[prot_idx]].view(1, -1) - float(margin)
        overlap, nearest = (allowed - dist).clamp_min(0.0).max(dim=1)
        direction = delta[torch.arange(lig_idx.numel(), device=device), nearest]
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        step[lig_idx] = float(strength) * overlap.unsqueeze(-1) * direction

    active_mask = step.norm(dim=-1) > 1e-6

    if float(bond_preserve_strength) > 0.0 and edge_index is not None and edge_probs is not None:
        step = _smooth_bond_displacements(
            step=step,
            edge_index=edge_index,
            edge_probs=edge_probs,
            min_prob=float(bond_preserve_min_prob),
            strength=float(bond_preserve_strength),
            rounds=int(bond_preserve_rounds),
        )

    if float(fragment_rigid_strength) > 0.0 and edge_index is not None and edge_probs is not None:
        step = _rigidify_active_fragments(
            step=step,
            active_mask=active_mask,
            edge_index=edge_index,
            edge_probs=edge_probs,
            batch=batch,
            min_prob=float(fragment_rigid_min_prob),
            strength=float(fragment_rigid_strength),
            mode=str(fragment_rigid_mode),
            max_size=int(fragment_rigid_max_size),
            min_active_fraction=float(fragment_rigid_min_active_fraction),
        )

    if float(post_rigid_bond_preserve_strength) > 0.0 and edge_index is not None and edge_probs is not None:
        step = _smooth_bond_displacements(
            step=step,
            edge_index=edge_index,
            edge_probs=edge_probs,
            min_prob=float(post_rigid_bond_preserve_min_prob),
            strength=float(post_rigid_bond_preserve_strength),
            rounds=int(post_rigid_bond_preserve_rounds),
            active_mask=active_mask,
        )

    if float(max_step) > 0.0:
        norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * torch.minimum(torch.ones_like(norm), torch.full_like(norm, float(max_step)) / norm)
    return x_abs + step


def _bond_mask_from_probs(
    *,
    edge_probs: torch.Tensor,
    min_prob: float,
) -> torch.Tensor:
    if edge_probs.numel() == 0 or edge_probs.size(-1) <= 1:
        return torch.zeros((edge_probs.size(0),), device=edge_probs.device, dtype=torch.bool)
    return edge_probs[:, 1:].amax(dim=-1) >= float(min_prob)


def _smooth_bond_displacements(
    *,
    step: torch.Tensor,
    edge_index: torch.Tensor,
    edge_probs: torch.Tensor,
    min_prob: float,
    strength: float,
    rounds: int,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if step.numel() == 0 or edge_index is None or edge_index.numel() == 0 or int(rounds) <= 0 or float(strength) <= 0.0:
        return step
    out = step
    edge_index = edge_index.to(device=step.device, dtype=torch.long)
    edge_probs = edge_probs.to(device=step.device, dtype=step.dtype)
    mask = _bond_mask_from_probs(edge_probs=edge_probs, min_prob=float(min_prob))
    if active_mask is not None:
        active_mask = active_mask.to(device=step.device, dtype=torch.bool)
        mask = mask & (active_mask[edge_index[0]] | active_mask[edge_index[1]])
    if not mask.any():
        return out
    u = edge_index[0, mask]
    v = edge_index[1, mask]
    alpha = max(0.0, min(float(strength), 1.0))
    for _ in range(int(rounds)):
        accum = torch.zeros_like(out)
        count = torch.zeros((out.size(0), 1), device=out.device, dtype=out.dtype)
        avg = 0.5 * (out[u] + out[v])
        accum.index_add_(0, u, avg)
        accum.index_add_(0, v, avg)
        one = torch.ones((u.numel(), 1), device=out.device, dtype=out.dtype)
        count.index_add_(0, u, one)
        count.index_add_(0, v, one)
        bonded = count.squeeze(-1) > 0
        smoothed = accum / count.clamp_min(1.0)
        out = torch.where(bonded.unsqueeze(-1), (1.0 - alpha) * out + alpha * smoothed, out)
    return out


def _rigidify_active_fragments(
    *,
    step: torch.Tensor,
    active_mask: torch.Tensor,
    edge_index: torch.Tensor,
    edge_probs: torch.Tensor,
    batch: torch.Tensor,
    min_prob: float,
    strength: float,
    mode: str,
    max_size: int,
    min_active_fraction: float,
) -> torch.Tensor:
    if step.numel() == 0 or edge_index is None or edge_index.numel() == 0 or float(strength) <= 0.0:
        return step
    if str(mode) != "active_component":
        return step
    device = step.device
    edge_index = edge_index.to(device=device, dtype=torch.long)
    edge_probs = edge_probs.to(device=device, dtype=step.dtype)
    active_mask = active_mask.to(device=device, dtype=torch.bool)
    batch = batch.to(device=device, dtype=torch.long)
    mask = _bond_mask_from_probs(edge_probs=edge_probs, min_prob=float(min_prob))
    mask = mask & active_mask[edge_index[0]] & active_mask[edge_index[1]]
    if not mask.any():
        return step

    adj: list[list[int]] = [[] for _ in range(int(step.size(0)))]
    for u_raw, v_raw in edge_index[:, mask].t().tolist():
        u = int(u_raw)
        v = int(v_raw)
        if int(batch[u].item()) != int(batch[v].item()):
            continue
        adj[u].append(v)
        adj[v].append(u)

    out = step.clone()
    seen = torch.zeros((step.size(0),), device=device, dtype=torch.bool)
    alpha = max(0.0, min(float(strength), 1.0))
    max_size = max(int(max_size), 1)
    min_active_fraction = max(0.0, min(float(min_active_fraction), 1.0))
    for start in range(int(step.size(0))):
        if seen[start] or not active_mask[start] or not adj[start]:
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
        idx = torch.tensor(component, device=device, dtype=torch.long)
        active_fraction = float(active_mask[idx].float().mean().item()) if idx.numel() else 0.0
        if active_fraction < min_active_fraction:
            continue
        mean_step = out[idx].mean(dim=0, keepdim=True)
        out[idx] = (1.0 - alpha) * out[idx] + alpha * mean_step
    return out
