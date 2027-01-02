from __future__ import annotations

import torch


def _density_center(volume: torch.Tensor, grid_extent: float) -> torch.Tensor:
    _, _, depth, height, width = volume.shape
    axes = [
        torch.linspace(-grid_extent + grid_extent / n, grid_extent - grid_extent / n,
                       n, device=volume.device, dtype=volume.dtype)
        for n in (width, height, depth)
    ]
    zz, yy, xx = torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    coords = torch.stack((xx, yy, zz), dim=-1)
    weights = volume.mean(dim=1).clamp_min(0.0)
    weights = weights / weights.flatten(1).sum(1).view(-1, 1, 1, 1).clamp_min(1.0e-8)
    return (weights.unsqueeze(-1) * coords.unsqueeze(0)).flatten(1, 3).sum(1)


@torch.no_grad()
def attenuate_ligand_ed(batch, *, mode: str, grid_extent: float) -> tuple[torch.Tensor, torch.Tensor]:
    volume = batch.cctbx
    graphs, channels, depth, height, width = volume.shape
    if channels != 1 or mode not in {"random", "interface"}:
        raise ValueError(f"Unexpected ED shape or attenuation mode: {volume.shape}, {mode}")
    if not all(hasattr(batch, name) for name in ("protein_atom_pos", "protein_atom_batch")):
        raise ValueError("ED attenuation requires protein atom coordinates")

    center = _density_center(volume, grid_extent)
    ligand = batch.x + center[batch.batch]
    protein_counts = torch.bincount(batch.protein_atom_batch, minlength=graphs)
    ligand_counts = batch.ptr[1:] - batch.ptr[:-1]
    protein_width = int(protein_counts.max().item())
    ligand_width = int(ligand_counts.max().item())
    protein_offsets = protein_counts.cumsum(0) - protein_counts
    protein_col = torch.arange(batch.protein_atom_pos.shape[0], device=volume.device)
    protein_col -= protein_offsets[batch.protein_atom_batch]
    ligand_col = torch.arange(ligand.shape[0], device=volume.device) - batch.ptr[batch.batch]
    padded_protein = volume.new_zeros((graphs, protein_width, 3))
    padded_ligand = volume.new_zeros((graphs, ligand_width, 3))
    padded_protein[batch.protein_atom_batch, protein_col] = batch.protein_atom_pos
    padded_ligand[batch.batch, ligand_col] = ligand
    distances = torch.cdist(padded_ligand, padded_protein)
    protein_padding = torch.arange(protein_width, device=volume.device) >= protein_counts[:, None]
    distances.masked_fill_(protein_padding[:, None, :], float("inf"))
    nearest = distances.amin(dim=-1)

    shape_xyz = volume.new_tensor([width, height, depth])
    spacing = 2 * grid_extent / shape_xyz
    indices = ((padded_ligand + grid_extent) / spacing - 0.5).round().long()
    radius = 2.0
    padding = (radius / spacing).ceil().long()
    interior = ((indices >= padding) & (indices < shape_xyz - padding)).all(dim=-1)
    valid = interior & (torch.arange(ligand_width, device=volume.device) < ligand_counts[:, None])
    interface = valid & (nearest >= 1.8) & (nearest <= 4.5)
    draws = torch.rand((graphs, ligand_width + 1), device=volume.device)
    active = (draws[:, -1] < 0.5) & interface.any(dim=1)
    candidates = interface if mode == "interface" else valid
    selected = draws[:, :-1].masked_fill(~candidates, -1.0).argmax(dim=1)
    graph_index = torch.arange(graphs, device=volume.device)
    anchors = indices[graph_index, selected]

    def axis_distance(size: int, axis: int) -> torch.Tensor:
        steps = torch.arange(size, device=volume.device) - anchors[:, axis, None]
        return (spacing[axis] * steps).square()

    dist_sq = (
        axis_distance(width, 0)[:, None, None, :]
        + axis_distance(height, 1)[:, None, :, None]
        + axis_distance(depth, 2)[:, :, None, None]
    )
    patch = (1.0 - dist_sq / radius**2).clamp_min_(0).square_()
    patch.mul_(active[:, None, None, None])
    altered = volume * (1.0 - 0.7 * patch[:, None])
    mass_fraction = (volume * patch[:, None]).flatten(1).sum(1) / volume.flatten(1).sum(1).clamp_min(1e-8)
    stats = torch.stack((
        active.sum().to(volume.dtype),
        (patch > 0).sum().to(volume.dtype),
        torch.where(active, nearest[graph_index, selected], 0.0).sum(),
        (mass_fraction * active).sum() * 0.7,
    ))
    return altered, stats
