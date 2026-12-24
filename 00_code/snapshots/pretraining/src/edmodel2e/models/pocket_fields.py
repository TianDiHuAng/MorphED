from __future__ import annotations

import torch
import torch.nn.functional as F

from .density import compute_density_center, sample_volume_at_points

VDW_RADII = torch.tensor([1.70, 1.55, 1.52, 1.47, 1.80, 1.80, 1.75, 1.85], dtype=torch.float32)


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

    if float(max_step) > 0.0:
        norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * torch.minimum(torch.ones_like(norm), torch.full_like(norm, float(max_step)) / norm)
    return x_abs + step
