from __future__ import annotations

import torch

from .pocket_fields import VDW_RADII


def _coords_like_volume(volume: torch.Tensor, *, grid_extent: float) -> torch.Tensor:
    _, _, depth, height, width = volume.shape
    device = volume.device
    dtype = volume.dtype
    xs = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(width),
        float(grid_extent) - float(grid_extent) / float(width),
        int(width),
        device=device,
        dtype=dtype,
    )
    ys = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(height),
        float(grid_extent) - float(grid_extent) / float(height),
        int(height),
        device=device,
        dtype=dtype,
    )
    zs = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(depth),
        float(grid_extent) - float(grid_extent) / float(depth),
        int(depth),
        device=device,
        dtype=dtype,
    )
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)


def _protein_free_mask(
    *,
    coords: torch.Tensor,
    protein_pos: torch.Tensor,
    protein_type: torch.Tensor,
    margin: float,
    chunk_size: int = 4096,
) -> torch.Tensor:
    if coords.numel() == 0 or protein_pos.numel() == 0:
        return torch.ones((coords.size(0),), device=coords.device, dtype=torch.bool)
    radii = VDW_RADII.to(device=coords.device, dtype=coords.dtype)
    protein_type = protein_type.to(device=coords.device, dtype=torch.long).clamp(0, radii.numel() - 1)
    protein_pos = protein_pos.to(device=coords.device, dtype=coords.dtype)
    max_allowed = radii[0] + radii[protein_type].max() - float(margin)
    lower = coords.amin(dim=0) - max_allowed
    upper = coords.amax(dim=0) + max_allowed
    nearby = ((protein_pos >= lower.view(1, 3)) & (protein_pos <= upper.view(1, 3))).all(dim=1)
    if int(nearby.sum().item()) == 0:
        return torch.ones((coords.size(0),), device=coords.device, dtype=torch.bool)
    protein_pos = protein_pos[nearby]
    protein_type = protein_type[nearby]
    protein_r = radii[protein_type]
    carbon_r = radii[0]
    keep_parts = []
    for start in range(0, int(coords.size(0)), int(chunk_size)):
        cur = coords[start : start + int(chunk_size)]
        dist = torch.cdist(cur, protein_pos)
        allowed = carbon_r + protein_r.view(1, -1) - float(margin)
        keep_parts.append((dist > allowed).all(dim=1))
    return torch.cat(keep_parts, dim=0)


def _density_support(
    *,
    volume: torch.Tensor,
    density_threshold: float,
    density_power: float,
    grid_extent: float,
    max_support_voxels: int,
    protein_pos: torch.Tensor | None,
    protein_type: torch.Tensor | None,
    protein_rejection: bool,
    protein_margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    density = volume.mean(dim=1).reshape(-1).clamp_min(0.0)
    coords = _coords_like_volume(volume, grid_extent=float(grid_extent))
    mask = density >= float(density_threshold)
    if int(mask.sum().item()) < 16:
        k = min(max(16, int(0.01 * density.numel())), int(density.numel()))
        top_idx = torch.topk(density, k=k, dim=0).indices
        mask = torch.zeros_like(density, dtype=torch.bool)
        mask[top_idx] = True
    coords = coords[mask]
    weights = density[mask].pow(float(density_power)).clamp_min(1e-8)
    if int(max_support_voxels) > 0 and int(coords.size(0)) > int(max_support_voxels):
        top_idx = torch.topk(weights, k=int(max_support_voxels), dim=0).indices
        coords = coords[top_idx]
        weights = weights[top_idx]
    if (
        bool(protein_rejection)
        and protein_pos is not None
        and protein_type is not None
        and protein_pos.numel() > 0
        and coords.numel() > 0
    ):
        keep = _protein_free_mask(
            coords=coords,
            protein_pos=protein_pos,
            protein_type=protein_type,
            margin=float(protein_margin),
        )
        if int(keep.sum().item()) >= 16:
            coords = coords[keep]
            weights = weights[keep]
    weights = weights / weights.sum().clamp_min(1e-8)
    return coords, weights


def _sample_shape_cloud(
    *,
    support_coords: torch.Tensor,
    support_weights: torch.Tensor,
    density_center: torch.Tensor,
    num_atoms: int,
    jitter_sigma: float,
    min_atom_distance: float,
    rms_clip: float,
    max_attempts: int,
    target_rms: torch.Tensor | None,
) -> torch.Tensor:
    device = support_coords.device
    dtype = support_coords.dtype
    if int(num_atoms) <= 0:
        return torch.zeros((0, 3), device=device, dtype=dtype)
    if support_coords.numel() == 0:
        y = torch.randn((int(num_atoms), 3), device=device, dtype=dtype)
    else:
        proposal_count = max(int(num_atoms) * int(max_attempts), int(num_atoms))
        idx = torch.multinomial(support_weights, num_samples=proposal_count, replacement=True)
        proposals = support_coords[idx]
        if float(jitter_sigma) > 0.0:
            proposals = proposals + float(jitter_sigma) * torch.randn_like(proposals)
        selected: list[torch.Tensor] = []
        for point in proposals:
            if not selected:
                selected.append(point)
            else:
                prev = torch.stack(selected, dim=0)
                if torch.linalg.norm(prev - point.view(1, 3), dim=-1).min() >= float(min_atom_distance):
                    selected.append(point)
            if len(selected) >= int(num_atoms):
                break
        if len(selected) < int(num_atoms):
            fill_idx = torch.multinomial(support_weights, num_samples=int(num_atoms) - len(selected), replacement=True)
            selected.extend([point for point in support_coords[fill_idx]])
        y = torch.stack(selected[: int(num_atoms)], dim=0) - density_center.view(1, 3)

    if target_rms is not None:
        y = y - y.mean(dim=0, keepdim=True)
        y = y / y.pow(2).mean().sqrt().clamp_min(1e-6)
        if float(rms_clip) > 0.0:
            y = y.clamp(-float(rms_clip), float(rms_clip))
            y = y - y.mean(dim=0, keepdim=True)
            y = y / y.pow(2).mean().sqrt().clamp_min(1e-6)
        y = y * target_rms.to(device=device, dtype=dtype).clamp_min(1e-6)
    return y


@torch.no_grad()
def initialize_ed_shape_noise(
    *,
    cctbx: torch.Tensor,
    density_center: torch.Tensor,
    atom_counts: torch.Tensor,
    batch: torch.Tensor,
    reference_noise: torch.Tensor,
    grid_extent: float,
    density_threshold: float = 0.20,
    density_power: float = 1.5,
    jitter_sigma: float = 0.25,
    min_atom_distance: float = 0.8,
    max_support_voxels: int = 4096,
    max_attempts: int = 64,
    rms_clip: float = 1.5,
    protein_rejection: bool = True,
    protein_margin: float = 0.3,
    normalize_to_reference_rms: bool = True,
    protein_atom_pos: torch.Tensor | None = None,
    protein_atom_type: torch.Tensor | None = None,
    protein_atom_batch: torch.Tensor | None = None,
) -> torch.Tensor:
    if cctbx.dim() != 5:
        raise ValueError(f"cctbx must be [B,C,D,H,W], got {tuple(cctbx.shape)}")
    device = cctbx.device
    dtype = cctbx.dtype
    num_graphs = int(atom_counts.numel())
    if num_graphs <= 0:
        return reference_noise.new_zeros((0, 3))
    out = reference_noise.new_zeros(reference_noise.shape)
    protein_atom_pos = protein_atom_pos.to(device=device, dtype=dtype) if protein_atom_pos is not None else None
    protein_atom_type = protein_atom_type.to(device=device, dtype=torch.long) if protein_atom_type is not None else None
    protein_atom_batch = protein_atom_batch.to(device=device, dtype=torch.long) if protein_atom_batch is not None else None
    for graph_idx in range(num_graphs):
        node_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if node_idx.numel() == 0:
            continue
        prot_pos = None
        prot_type = None
        if protein_atom_pos is not None and protein_atom_type is not None and protein_atom_batch is not None:
            prot_idx = (protein_atom_batch == graph_idx).nonzero(as_tuple=False).view(-1)
            if prot_idx.numel() > 0:
                prot_pos = protein_atom_pos[prot_idx]
                prot_type = protein_atom_type[prot_idx]
        support_coords, support_weights = _density_support(
            volume=cctbx[graph_idx : graph_idx + 1],
            density_threshold=float(density_threshold),
            density_power=float(density_power),
            grid_extent=float(grid_extent),
            max_support_voxels=int(max_support_voxels),
            protein_pos=prot_pos,
            protein_type=prot_type,
            protein_rejection=bool(protein_rejection),
            protein_margin=float(protein_margin),
        )
        target_rms = (
            reference_noise[node_idx].pow(2).mean().sqrt()
            if bool(normalize_to_reference_rms)
            else None
        )
        out[node_idx] = _sample_shape_cloud(
            support_coords=support_coords,
            support_weights=support_weights,
            density_center=density_center[graph_idx],
            num_atoms=int(node_idx.numel()),
            jitter_sigma=float(jitter_sigma),
            min_atom_distance=float(min_atom_distance),
            rms_clip=float(rms_clip),
            max_attempts=int(max_attempts),
            target_rms=target_rms,
        )
    return out
