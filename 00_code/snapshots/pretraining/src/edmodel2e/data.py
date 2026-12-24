from __future__ import annotations

import random
import shlex
from pathlib import Path
from typing import List
import json
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from .io import ATOM_MAP, TripletPaths, load_density_volume, read_sdf_remove_h
from .representations import build_ligand_field

DEFAULT_GRID_EXTENT = 12.0


def _coords_from_ligand_voxel(
    *,
    ligand_coords: torch.Tensor,
    grid_coords: torch.Tensor,
    ligand_center: torch.Tensor | None = None,
    grid_size: float | None = None,
    spacing: float | None = None,
) -> torch.Tensor:
    """
    Restore ligand coordinates saved in ED preprocessing.

    For the current chembl data, `ligand_coords.npy` is stored in a density-grid
    centered coordinate system, so the correct restoration is:

      xyz ~= ligand_coords - (grid_size / spacing) + ligand_center

    Older datasets may instead store voxel indices, in which case we fall back to
    the previous grid min/max based conversion.
    """
    lc = ligand_coords.to(dtype=torch.float32)

    if ligand_center is not None and grid_size is not None and spacing is not None and float(spacing) > 0:
        shift = float(grid_size) / float(spacing)
        return lc - shift + ligand_center.to(dtype=torch.float32).view(1, 3)

    gc = grid_coords.to(dtype=torch.float32)
    mn = gc.amin(dim=0)
    mx = gc.amax(dim=0)
    step = (mx - mn) / 48.0
    return mn.view(1, 3) + lc * step.view(1, 3)


def _find_aux_array_dir(item: TripletPaths) -> Path | None:
    candidates = [
        Path(item.cctbx_path).parent,
        Path(item.sdf_path).parent / "ed_arrays",
        Path(item.sdf_path).parent.parent / "ed_arrays",
    ]
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / "ligand_coords.npy").exists() and (candidate / "grid_coords.npy").exists():
            return candidate
    return None


def _load_ligand_grid_metadata(item: TripletPaths, aux_dir: Path | None) -> tuple[torch.Tensor | None, float | None, float | None]:
    candidates = []
    if aux_dir is not None:
        candidates.append(aux_dir.parent / "metadata.json")
    sdf_path = Path(item.sdf_path)
    candidates.extend(
        [
            sdf_path.parent / "metadata.json",
            sdf_path.parent.parent / "metadata.json",
            sdf_path.parent.parent.parent / "metadata.json",
        ]
    )
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if not candidate.exists():
            continue
        try:
            meta = json.loads(candidate.read_text())
            center = meta.get("ligand_center", None)
            grid_size = meta.get("grid_size", None)
            spacing = meta.get("spacing", None)
            if center is None or grid_size is None or spacing is None:
                continue
            center_t = torch.tensor(center, dtype=torch.float32)
            if center_t.numel() != 3:
                continue
            return center_t.view(3), float(grid_size), float(spacing)
        except Exception:
            continue
    return None, None, None


def _centered_grid_coords(*, shape: tuple[int, int, int], grid_extent: float) -> np.ndarray:
    depth, height, width = shape
    xs = np.linspace(
        -float(grid_extent) + float(grid_extent) / float(width),
        float(grid_extent) - float(grid_extent) / float(width),
        int(width),
        dtype=np.float32,
    )
    ys = np.linspace(
        -float(grid_extent) + float(grid_extent) / float(height),
        float(grid_extent) - float(grid_extent) / float(height),
        int(height),
        dtype=np.float32,
    )
    zs = np.linspace(
        -float(grid_extent) + float(grid_extent) / float(depth),
        float(grid_extent) - float(grid_extent) / float(depth),
        int(depth),
        dtype=np.float32,
    )
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)


def _fit_centered_to_abs_affine(*, grid_coords: np.ndarray, density_shape: tuple[int, int, int], grid_extent: float) -> tuple[np.ndarray, np.ndarray]:
    abs_grid = np.asarray(grid_coords, dtype=np.float32).reshape(-1, 3)
    centered = _centered_grid_coords(shape=density_shape, grid_extent=float(grid_extent))
    if centered.shape != abs_grid.shape:
        raise ValueError(f"grid_coords shape {abs_grid.shape} does not match density grid {centered.shape}")

    max_fit_points = 4096
    if centered.shape[0] > max_fit_points:
        stride = max(int(centered.shape[0] // max_fit_points), 1)
        centered_fit = centered[::stride]
        abs_fit = abs_grid[::stride]
    else:
        centered_fit = centered
        abs_fit = abs_grid
    design = np.concatenate([centered_fit, np.ones((centered_fit.shape[0], 1), dtype=np.float32)], axis=1)
    coef, *_ = np.linalg.lstsq(design.astype(np.float64), abs_fit.astype(np.float64), rcond=None)
    affine = coef[:3, :].astype(np.float32)
    offset = coef[3, :].astype(np.float32)
    return affine, offset


def _abs_to_centered_coords(*, xyz_abs: np.ndarray, affine: np.ndarray, offset: np.ndarray) -> np.ndarray:
    inv_affine = np.linalg.pinv(affine.astype(np.float64))
    return ((np.asarray(xyz_abs, dtype=np.float64) - offset.astype(np.float64)) @ inv_affine).astype(np.float32)


def _pocket_cif_path_from_item(item: TripletPaths) -> Path:
    return Path(item.sdf_path).parent / "pocket.cif"


def _protein_atom_type(symbol: str) -> int:
    return ATOM_MAP.get(str(symbol).strip(), ATOM_MAP.get(str(symbol).strip().capitalize(), 0))


@lru_cache(maxsize=8192)
def _load_protein_atoms_centered_cached(
    pocket_cif_path: str,
    grid_coords_path: str,
    density_shape: tuple[int, int, int],
    grid_extent: float,
) -> tuple[np.ndarray, np.ndarray]:
    pocket_path = Path(pocket_cif_path)
    grid_path = Path(grid_coords_path)
    if not pocket_path.exists() or not grid_path.exists():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    fields: list[str] = []
    rows: list[list[str]] = []
    in_loop = False
    atom_loop = False
    for raw in pocket_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if atom_loop and rows and (line == "loop_" or line.startswith("_")):
            break
        if line == "loop_":
            in_loop = True
            atom_loop = False
            fields = []
            rows = []
            continue
        if in_loop and line.startswith("_atom_site."):
            atom_loop = True
            fields.append(line)
            continue
        if atom_loop:
            if line.startswith("_"):
                break
            rows.append(line.split())

    idx = {field: i for i, field in enumerate(fields)}

    def get(row: list[str], key: str, default: str = "") -> str:
        col = idx.get("_atom_site." + key)
        if col is None or col >= len(row):
            return default
        return row[col].strip("\"'")

    coords: list[list[float]] = []
    atom_types: list[int] = []
    for row in rows:
        symbol = get(row, "type_symbol", "")
        atom_name = get(row, "auth_atom_id", "") or get(row, "label_atom_id", "")
        symbol = symbol or (atom_name[:1] if atom_name else "C")
        symbol = symbol.strip()
        if symbol.upper() in {"H", "D"}:
            continue
        try:
            coords.append([float(get(row, "Cartn_x")), float(get(row, "Cartn_y")), float(get(row, "Cartn_z"))])
            atom_types.append(_protein_atom_type(symbol))
        except Exception:
            continue

    if not coords:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    grid_coords = np.load(grid_path).astype(np.float32)
    affine, offset = _fit_centered_to_abs_affine(
        grid_coords=grid_coords,
        density_shape=tuple(int(x) for x in density_shape),
        grid_extent=float(grid_extent),
    )
    centered = _abs_to_centered_coords(
        xyz_abs=np.asarray(coords, dtype=np.float32),
        affine=affine,
        offset=offset,
    )
    return centered.astype(np.float32), np.asarray(atom_types, dtype=np.int64)


def load_protein_atoms_for_item(
    item: TripletPaths,
    *,
    density_shape: tuple[int, int, int],
    grid_extent: float = DEFAULT_GRID_EXTENT,
) -> tuple[torch.Tensor, torch.Tensor]:
    aux_dir = _find_aux_array_dir(item)
    if aux_dir is None:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    pos, atom_type = _load_protein_atoms_centered_cached(
        str(_pocket_cif_path_from_item(item)),
        str(aux_dir / "grid_coords.npy"),
        tuple(int(x) for x in density_shape),
        float(grid_extent),
    )
    return torch.from_numpy(pos), torch.from_numpy(atom_type).to(dtype=torch.long)


def _load_triplet(
    item: TripletPaths,
    *,
    prefer_ligand_coords: bool,
    normalize_density: bool,
    density_axis_order: str = "dhw",
    density_norm_mode: str = "sample_max",
    density_global_scale: float = 2.3,
    input_representation: str = "cctbx",
) -> Data:
    coords_all = None
    if prefer_ligand_coords:
        aux_dir = _find_aux_array_dir(item)
        if aux_dir is not None:
            lig = torch.from_numpy(np.load(aux_dir / "ligand_coords.npy"))
            grid = torch.from_numpy(np.load(aux_dir / "grid_coords.npy"))
            ligand_center, grid_size, spacing = _load_ligand_grid_metadata(item, aux_dir)
            coords_all = _coords_from_ligand_voxel(
                ligand_coords=lig,
                grid_coords=grid,
                ligand_center=ligand_center,
                grid_size=grid_size,
                spacing=spacing,
            ).numpy()

    h, x, adj, pharmacophore_weights = read_sdf_remove_h(
        item.sdf_path,
        coords_all=coords_all,
        include_pharmacophore=True,
    )
    cctbx = load_density_volume(
        item.cctbx_path,
        axis_order=density_axis_order,
        normalize=normalize_density,
        norm_mode=density_norm_mode,
        global_scale=density_global_scale,
    )
    if str(input_representation).strip().lower() != "cctbx":
        cctbx = build_ligand_field(
            h,
            x,
            pharmacophore_weights,
            shape=tuple(int(v) for v in cctbx.shape[-3:]),
            representation=input_representation,
            grid_extent=DEFAULT_GRID_EXTENT,
            density_global_scale=density_global_scale,
        )
    data = Data(h=h, x=x, cctbx=cctbx, adj=adj)
    if item.protein_cctbx_path:
        protein_cctbx = load_density_volume(
            item.protein_cctbx_path,
            axis_order=density_axis_order,
            normalize=normalize_density,
            norm_mode=density_norm_mode,
            global_scale=density_global_scale,
        )
        data.protein_cctbx = protein_cctbx
        protein_atom_pos, protein_atom_type = load_protein_atoms_for_item(
            item,
            density_shape=tuple(int(v) for v in cctbx.shape[-3:]),
            grid_extent=DEFAULT_GRID_EXTENT,
        )
        data.protein_atom_pos = protein_atom_pos
        data.protein_atom_type = protein_atom_type
    return data


def build_filtered_line_offsets(*, list_path: str, path_prefix: str | None = None) -> list[int]:
    offsets: list[int] = []
    prefix = str(path_prefix).rstrip("/") if path_prefix else None
    with open(list_path, "rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped or stripped.startswith(b"#"):
                continue
            first = stripped.split(maxsplit=1)[0].decode("utf-8", errors="ignore")
            if prefix and not first.startswith(prefix):
                continue
            offsets.append(offset)
    return offsets


class DensityTripletDataset(Dataset):
    def __init__(
        self,
        items: List[TripletPaths],
        *,
        seed: int = 42,
        prefer_ligand_coords: bool = True,
        normalize_density: bool = True,
        density_axis_order: str = "dhw",
        density_norm_mode: str = "sample_max",
        density_global_scale: float = 2.3,
        input_representation: str = "cctbx",
    ):
        self.items = list(items)
        self.rng = random.Random(int(seed))
        self.prefer_ligand_coords = bool(prefer_ligand_coords)
        self.normalize_density = bool(normalize_density)
        self.density_axis_order = str(density_axis_order)
        self.density_norm_mode = str(density_norm_mode)
        self.density_global_scale = float(density_global_scale)
        self.input_representation = str(input_representation)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Data:
        for _ in range(5):
            item = self.items[idx % len(self.items)]
            try:
                return _load_triplet(
                    item,
                    prefer_ligand_coords=self.prefer_ligand_coords,
                    normalize_density=self.normalize_density,
                    density_axis_order=self.density_axis_order,
                    density_norm_mode=self.density_norm_mode,
                    density_global_scale=self.density_global_scale,
                    input_representation=self.input_representation,
                )
            except Exception:
                idx = (idx + 1 + self.rng.randint(0, 7)) % len(self.items)
        raise RuntimeError("Failed to load item after retries; please check dataset integrity.")


class DensityListDataset(Dataset):
    def __init__(
        self,
        *,
        list_path: str,
        offsets: list[int],
        sdf_name: str,
        cctbx_name: str,
        list_format: str = "dir",
        seed: int = 42,
        prefer_ligand_coords: bool = True,
        normalize_density: bool = True,
        density_axis_order: str = "dhw",
        density_norm_mode: str = "sample_max",
        density_global_scale: float = 2.3,
        input_representation: str = "cctbx",
    ):
        self.list_path = str(list_path)
        self.offsets = list(offsets)
        self.sdf_name = str(sdf_name)
        self.cctbx_name = str(cctbx_name)
        self.list_format = str(list_format or "dir").lower()
        self.rng = random.Random(int(seed))
        self.prefer_ligand_coords = bool(prefer_ligand_coords)
        self.normalize_density = bool(normalize_density)
        self.density_axis_order = str(density_axis_order)
        self.density_norm_mode = str(density_norm_mode)
        self.density_global_scale = float(density_global_scale)
        self.input_representation = str(input_representation)
        self._handle = None

    def __len__(self) -> int:
        return len(self.offsets)

    def _get_handle(self):
        if self._handle is None:
            self._handle = open(self.list_path, "r")
        return self._handle

    def _triplet_from_offset(self, idx: int) -> TripletPaths:
        handle = self._get_handle()
        handle.seek(self.offsets[idx])
        line = handle.readline().strip()
        parts = shlex.split(line, comments=True)
        if not parts:
            raise ValueError(f"Empty line at offset {self.offsets[idx]}")
        if self.list_format == "dir":
            sample_dir = Path(parts[0])
            return TripletPaths(
                sdf_path=str(sample_dir / self.sdf_name),
                cctbx_path=str(sample_dir / self.cctbx_name),
            )
        if self.list_format == "protein":
            if len(parts) < 3:
                raise ValueError(f"Expected 3 columns for protein list format, got {len(parts)}")
            return TripletPaths(
                sdf_path=str(Path(parts[2])),
                cctbx_path=str(Path(parts[1])),
                protein_cctbx_path=str(Path(parts[0])),
            )
        raise ValueError(f"Unknown list_format: {self.list_format}")

    def __getitem__(self, idx: int) -> Data:
        for _ in range(5):
            try:
                item = self._triplet_from_offset(idx % len(self.offsets))
                return _load_triplet(
                    item,
                    prefer_ligand_coords=self.prefer_ligand_coords,
                    normalize_density=self.normalize_density,
                    density_axis_order=self.density_axis_order,
                    density_norm_mode=self.density_norm_mode,
                    density_global_scale=self.density_global_scale,
                    input_representation=self.input_representation,
                )
            except Exception:
                idx = (idx + 1 + self.rng.randint(0, 7)) % len(self.offsets)
        raise RuntimeError("Failed to load item after retries; please check dataset integrity.")


def collate_with_adj(batch: List[Data]) -> Batch:
    clean: List[Data] = []
    adjs: List[torch.Tensor] = []
    protein_pos: list[torch.Tensor] = []
    protein_type: list[torch.Tensor] = []
    protein_batch: list[torch.Tensor] = []
    for data in batch:
        item = data.clone()
        adjs.append(item.adj)
        del item.adj
        if hasattr(item, "protein_atom_pos") and hasattr(item, "protein_atom_type"):
            pos = item.protein_atom_pos
            typ = item.protein_atom_type
            if pos.numel() > 0 and typ.numel() > 0:
                protein_pos.append(pos)
                protein_type.append(typ)
                protein_batch.append(torch.full((int(pos.size(0)),), len(clean), dtype=torch.long))
            del item.protein_atom_pos
            del item.protein_atom_type
        clean.append(item)
    packed = Batch.from_data_list(clean)
    packed.adj = adjs
    if protein_pos:
        packed.protein_atom_pos = torch.cat(protein_pos, dim=0)
        packed.protein_atom_type = torch.cat(protein_type, dim=0)
        packed.protein_atom_batch = torch.cat(protein_batch, dim=0)
    return packed
