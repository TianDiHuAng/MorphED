from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _kernel(sigma_voxels: float, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if sigma_voxels <= 0:
        return torch.ones((1,), device=device, dtype=dtype)
    radius = max(int(math.ceil(3.0 * sigma_voxels)), 1)
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    weights = torch.exp(-0.5 * (coords / sigma_voxels).square())
    return weights / weights.sum()


def _blur_one_sigma(raw: torch.Tensor, *, sigma_angstrom: float, grid_extent: float) -> torch.Tensor:
    if sigma_angstrom <= 0:
        return raw
    depth, height, width = (int(v) for v in raw.shape[-3:])
    # The model's centered grid spans [-grid_extent, grid_extent] on each axis.
    voxel_xyz = (
        2.0 * grid_extent / max(width, 1),
        2.0 * grid_extent / max(height, 1),
        2.0 * grid_extent / max(depth, 1),
    )
    output = raw
    for axis, sigma_voxels in zip(
        ("x", "y", "z"),
        (sigma_angstrom / voxel_xyz[0], sigma_angstrom / voxel_xyz[1], sigma_angstrom / voxel_xyz[2]),
    ):
        kernel = _kernel(sigma_voxels, device=raw.device, dtype=raw.dtype)
        radius = int(kernel.numel() // 2)
        if axis == "x":
            padding = (radius, radius, 0, 0, 0, 0)
            weight = kernel.view(1, 1, 1, 1, -1)
        elif axis == "y":
            padding = (0, 0, radius, radius, 0, 0)
            weight = kernel.view(1, 1, 1, -1, 1)
        else:
            padding = (0, 0, 0, 0, radius, radius)
            weight = kernel.view(1, 1, -1, 1, 1)
        output = F.conv3d(F.pad(output, padding), weight)
    return output


@torch.no_grad()
def augment_log1p_ligand_density(
    density: torch.Tensor,
    *,
    grid_extent: float = 12.0,
    clean_probability: float = 0.30,
    medium_probability: float = 0.50,
    medium_sigma_angstrom: tuple[float, ...] = (0.35, 0.50, 0.75, 1.00),
    heavy_sigma_angstrom: tuple[float, ...] = (1.25, 1.50, 1.75, 2.00),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply per-sample, mass-preserving ED blur; sigma values are in Angstrom."""
    if density.ndim != 5:
        raise ValueError(f"Expected [B,C,D,H,W], got {tuple(density.shape)}")
    clean_probability = float(clean_probability)
    medium_probability = float(medium_probability)
    if not (0.0 <= clean_probability <= 1.0 and 0.0 <= medium_probability <= 1.0):
        raise ValueError("clean_probability and medium_probability must be in [0,1]")
    if clean_probability + medium_probability > 1.0:
        raise ValueError("clean_probability + medium_probability must be <= 1")
    medium = tuple(float(v) for v in medium_sigma_angstrom)
    heavy = tuple(float(v) for v in heavy_sigma_angstrom)
    if not medium or not heavy or any(not math.isfinite(v) or v <= 0 for v in medium + heavy):
        raise ValueError("Blur sigma choices must be finite positive Angstrom values")

    batch_size = int(density.shape[0])
    device = density.device
    category_draw = torch.rand(batch_size, device=device, generator=generator)
    sigma_values = torch.zeros(batch_size, device=device, dtype=torch.float32)
    medium_mask = (category_draw >= clean_probability) & (
        category_draw < clean_probability + medium_probability
    )
    heavy_mask = category_draw >= clean_probability + medium_probability
    for mask, choices in ((medium_mask, medium), (heavy_mask, heavy)):
        count = int(mask.sum().item())
        if count:
            choice_index = torch.randint(len(choices), (count,), device=device, generator=generator)
            choice_table = torch.tensor(choices, device=device, dtype=torch.float32)
            sigma_values[mask] = choice_table[choice_index]

    raw = torch.expm1(density.clamp_min(0.0))
    augmented = raw.clone()
    sigma_counts: dict[str, int] = {}
    for sigma in torch.unique(sigma_values).tolist():
        sigma = float(sigma)
        sigma_mask = sigma_values == sigma
        indices = torch.nonzero(sigma_mask, as_tuple=False).flatten()
        sigma_counts[f"{sigma:g}"] = int(indices.numel())
        if sigma <= 0 or indices.numel() == 0:
            continue
        source = raw.index_select(0, indices)
        blurred = _blur_one_sigma(source, sigma_angstrom=sigma, grid_extent=float(grid_extent))
        source_mass = source.sum(dim=(1, 2, 3, 4), keepdim=True)
        blurred_mass = blurred.sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
        augmented.index_copy_(0, indices, blurred * (source_mass / blurred_mass))

    result = torch.log1p(augmented.clamp_min(0.0))
    stats = {
        "num_items": batch_size,
        "clean": int((sigma_values == 0).sum().item()),
        "medium": int(medium_mask.sum().item()),
        "heavy": int(heavy_mask.sum().item()),
        "sigma_angstrom_counts": sigma_counts,
    }
    return result, stats
