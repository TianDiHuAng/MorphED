from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


REPRESENTATIONS = ("cctbx", "coordinate_gaussian", "element_weighted_gaussian", "pharmacophore")
ATOM_NUMBERS = np.asarray((6, 7, 8, 9, 15, 16, 17, 35), dtype=np.float32)
PHARMACOPHORE_SIGMA_ANGSTROM = 0.75


def _scatter_trilinear(
    field: np.ndarray,
    xyz: np.ndarray,
    values: np.ndarray,
    *,
    grid_extent: float,
) -> None:
    depth, height, width = field.shape
    voxel = np.asarray((2.0 * grid_extent / width, 2.0 * grid_extent / height, 2.0 * grid_extent / depth), dtype=np.float32)
    # Coordinates are relative to the field center; voxel centers are half a voxel inside the grid boundary.
    index = (xyz + float(grid_extent)) / voxel[None, :] - 0.5
    base = np.floor(index).astype(np.int32)
    frac = index - base
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ix, iy, iz = base[:, 0] + dx, base[:, 1] + dy, base[:, 2] + dz
                weight = values.copy()
                weight *= frac[:, 0] if dx else (1.0 - frac[:, 0])
                weight *= frac[:, 1] if dy else (1.0 - frac[:, 1])
                weight *= frac[:, 2] if dz else (1.0 - frac[:, 2])
                inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height) & (iz >= 0) & (iz < depth)
                np.add.at(field, (iz[inside], iy[inside], ix[inside]), weight[inside])


def build_ligand_field(
    atom_types: torch.Tensor,
    coordinates: torch.Tensor,
    pharmacophore_weights: torch.Tensor,
    *,
    shape: tuple[int, int, int],
    representation: str,
    grid_extent: float = 12.0,
    density_global_scale: float = 2.3,
) -> torch.Tensor:
    """Build a one-channel scalar condition from the input ligand structure."""
    mode = str(representation).strip().lower()
    if mode not in REPRESENTATIONS:
        raise ValueError(f"Unknown input representation {representation!r}; expected one of {REPRESENTATIONS}")
    if mode == "cctbx":
        raise ValueError("CCTBX is loaded from the source volume, not rebuilt from coordinates")
    xyz = coordinates.detach().cpu().numpy().astype(np.float32)
    atom = atom_types.detach().cpu().numpy().astype(np.int64)
    pharma = pharmacophore_weights.detach().cpu().numpy().astype(np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) != len(atom) or len(xyz) != len(pharma):
        raise ValueError("Atom types, coordinates, and pharmacophore weights must have the same atom count")
    if np.any(atom < 0) or np.any(atom >= len(ATOM_NUMBERS)):
        raise ValueError(f"Atom type outside supported map: {atom.tolist()}")

    field = np.zeros(shape, dtype=np.float32)
    if mode == "coordinate_gaussian":
        values = np.ones(len(xyz), dtype=np.float32)
        sigma = 0.55
    elif mode == "element_weighted_gaussian":
        values = ATOM_NUMBERS[atom].copy()
        sigma = 0.55
    else:
        values = pharma
        sigma = PHARMACOPHORE_SIGMA_ANGSTROM
    _scatter_trilinear(field, xyz, values, grid_extent=float(grid_extent))
    voxel_size = 2.0 * float(grid_extent) / max(int(shape[-1]), 1)
    field = gaussian_filter(field, sigma=float(sigma) / voxel_size, mode="constant", truncate=3.0)
    field = np.log1p(np.maximum(field, 0.0)) / max(float(density_global_scale), 1e-6)
    return torch.from_numpy(field).unsqueeze(0).unsqueeze(0)
