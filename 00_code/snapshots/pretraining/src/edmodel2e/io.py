from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from rdkit import Chem
from functools import lru_cache
from scipy.optimize import linear_sum_assignment


ATOM_MAP = {"C": 0, "N": 1, "O": 2, "F": 3, "P": 4, "S": 5, "Cl": 6, "Br": 7}

BOND_MAP = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}

COORD_ATOM_MATCH_TOLERANCE = 0.1


@lru_cache(maxsize=1)
def _pharmacophore_factory():
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    return ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))


def _pharmacophore_atom_weights(mol: Chem.Mol) -> torch.Tensor:
    """One scalar support weight per heavy atom from standard RDKit feature families."""
    family_weights = {
        "Donor": 1.0,
        "Acceptor": 1.0,
        "Aromatic": 0.8,
        "Hydrophobe": 0.6,
        "PosIonizable": 1.0,
        "NegIonizable": 1.0,
    }
    weights = np.zeros(mol.GetNumAtoms(), dtype=np.float32)
    for feature in _pharmacophore_factory().GetFeaturesForMol(mol):
        value = family_weights.get(feature.GetFamily())
        if value is None:
            continue
        for atom_idx in feature.GetAtomIds():
            weights[int(atom_idx)] = max(weights[int(atom_idx)], value)
    return torch.from_numpy(weights)


@dataclass(frozen=True)
class TripletPaths:
    sdf_path: str
    cctbx_path: str
    protein_cctbx_path: str | None = None


def scan_triplets(
    root_dir: str,
    *,
    sdf_name: str,
    cctbx_name: str,
    protein_cctbx_name: str | None = None,
) -> List[TripletPaths]:
    out: List[TripletPaths] = []
    for root in Path(root_dir).rglob("*"):
        if not root.is_dir():
            continue
        sdf_path = root / sdf_name
        cctbx_path = root / cctbx_name
        if sdf_path.exists() and cctbx_path.exists():
            protein_cctbx_path = None
            if protein_cctbx_name:
                protein_path = root / protein_cctbx_name
                protein_cctbx_path = str(protein_path) if protein_path.exists() else None
            out.append(
                TripletPaths(
                    sdf_path=str(sdf_path),
                    cctbx_path=str(cctbx_path),
                    protein_cctbx_path=protein_cctbx_path,
                )
            )
    return out


def triplets_from_list(
    *,
    list_path: str,
    sdf_name: str,
    cctbx_name: str,
    list_format: str = "dir",
    path_prefix: str | None = None,
) -> List[TripletPaths]:
    out: List[TripletPaths] = []
    prefix = str(path_prefix).rstrip("/") if path_prefix else None
    fmt = str(list_format or "dir").lower()
    with open(list_path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = shlex.split(line, comments=True)
            if not parts:
                continue
            if fmt == "dir":
                sample_path = Path(parts[0])
                if prefix and not str(sample_path).startswith(prefix):
                    continue
                sample_dir = sample_path if sample_path.is_dir() else sample_path.parent
                sdf_path = sample_dir / sdf_name
                cctbx_path = sample_dir / cctbx_name
                if not sdf_path.exists() or not cctbx_path.exists():
                    continue
                out.append(TripletPaths(sdf_path=str(sdf_path), cctbx_path=str(cctbx_path)))
            elif fmt == "protein":
                if len(parts) < 3:
                    raise ValueError(f"Expected 3 columns for protein list format, got {len(parts)}: {line}")
                protein_cctbx_path = Path(parts[0])
                ligand_cctbx_path = Path(parts[1])
                sdf_path = Path(parts[2])
                if not protein_cctbx_path.exists() or not ligand_cctbx_path.exists() or not sdf_path.exists():
                    continue
                out.append(
                    TripletPaths(
                        sdf_path=str(sdf_path),
                        cctbx_path=str(ligand_cctbx_path),
                        protein_cctbx_path=str(protein_cctbx_path),
                    )
                )
            else:
                raise ValueError(f"Unknown list_format: {list_format}")
    return out


def _reorder_density_axes(arr: np.ndarray, axis_order: str) -> np.ndarray:
    order = str(axis_order or "dhw").strip().lower()
    if order in {"dhw", "zyx", "as_is", "asis", "none"}:
        return arr
    if order in {"whd", "xyz", "whd_to_dhw", "xyz_to_zyx"}:
        if arr.ndim < 3:
            raise ValueError(f"Density array must have at least 3 dims for axis_order={axis_order!r}, got {arr.shape}")
        axes = list(range(arr.ndim))
        axes[-3:] = [axes[-1], axes[-2], axes[-3]]
        return np.transpose(arr, axes)
    raise ValueError(f"Unknown density axis_order: {axis_order!r}")


def load_npy_5d(path: str, *, axis_order: str = "dhw") -> torch.Tensor:
    arr = np.load(path).astype(np.float32)
    arr = _reorder_density_axes(arr, axis_order=axis_order)
    tensor = torch.from_numpy(arr)
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 4:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() != 5:
        raise ValueError(f"Unexpected npy shape {tuple(tensor.shape)} for {path}")
    return tensor


def normalize_density_volume(
    vol: torch.Tensor,
    *,
    mode: str = "sample_max",
    global_scale: float = 2.3,
) -> torch.Tensor:
    vol = vol.to(dtype=torch.float32).clamp_min(0.0)
    vol = torch.log1p(vol)
    norm_mode = str(mode or "sample_max").strip().lower()
    if norm_mode in {"sample_max", "per_sample_max", "max"}:
        return vol / torch.amax(vol).clamp_min(1e-6)
    if norm_mode in {"global_scale", "global", "fixed"}:
        return (vol / max(float(global_scale), 1e-6)).clamp(0.0, 1.0)
    if norm_mode in {"log1p", "none"}:
        return vol
    raise ValueError(f"Unknown density normalization mode: {mode!r}")


def load_density_volume(
    path: str,
    *,
    axis_order: str = "dhw",
    normalize: bool = True,
    norm_mode: str = "sample_max",
    global_scale: float = 2.3,
) -> torch.Tensor:
    vol = load_npy_5d(path, axis_order=axis_order)
    if normalize:
        vol = normalize_density_volume(vol, mode=norm_mode, global_scale=global_scale)
    return vol


def _coords_in_sdf_atom_order(*, mol: Chem.Mol, coords_all: np.ndarray, path: str) -> np.ndarray:
    """Map preprocessing coordinates onto the atom indices of a rebuilt SDF."""
    coords = np.asarray(coords_all, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords_all must be [num_atoms,3], got {coords.shape}")
    if coords.shape[0] != mol.GetNumAtoms():
        raise ValueError(f"coords_all has {coords.shape[0]} rows but mol has {mol.GetNumAtoms()} atoms for {path}")

    conf = mol.GetConformer()
    sdf_coords = np.asarray(
        [
            [
                float(conf.GetAtomPosition(i).x),
                float(conf.GetAtomPosition(i).y),
                float(conf.GetAtomPosition(i).z),
            ]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=np.float32,
    )
    direct_distances = np.linalg.norm(sdf_coords - coords, axis=1)
    if float(direct_distances.max(initial=0.0)) <= COORD_ATOM_MATCH_TOLERANCE:
        return coords

    distances = np.linalg.norm(sdf_coords[:, None, :] - coords[None, :, :], axis=-1)
    sdf_indices, coord_indices = linear_sum_assignment(distances)
    matched_distances = distances[sdf_indices, coord_indices]
    max_distance = float(matched_distances.max(initial=0.0))
    if max_distance > COORD_ATOM_MATCH_TOLERANCE:
        raise ValueError(
            "Cannot map coords_all rows one-to-one to SDF atom indices for "
            f"{path}: max_assignment_distance={max_distance:.4f} A, "
            f"tolerance={COORD_ATOM_MATCH_TOLERANCE:.4f} A"
        )
    ordered_coords = np.empty_like(coords)
    ordered_coords[sdf_indices] = coords[coord_indices]
    return ordered_coords


def read_sdf_remove_h(
    path: str,
    *,
    coords_all: np.ndarray | None = None,
    include_pharmacophore: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    suppl = Chem.SDMolSupplier(path, removeHs=False, sanitize=False)
    mol = next(iter(suppl), None)
    if mol is None:
        raise ValueError(f"Failed to read SDF: {path}")

    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass

    conf = mol.GetConformer()
    atoms: List[int] = []
    pos: List[List[float]] = []
    valid_idx_map: dict[int, int] = {}

    if coords_all is not None:
        coords_all = _coords_in_sdf_atom_order(mol=mol, coords_all=coords_all, path=path)
        mean_all = coords_all.mean(axis=0)
    else:
        all_pos = []
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            all_pos.append([float(p.x), float(p.y), float(p.z)])
        if not all_pos:
            raise ValueError(f"No atoms in SDF: {path}")
        mean_all = np.asarray(all_pos, dtype=np.float32).mean(axis=0)

    cur = 0
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        if sym == "H":
            continue
        atoms.append(ATOM_MAP.get(sym, 0))
        if coords_all is not None:
            p = coords_all[i]
            pos.append([float(p[0] - mean_all[0]), float(p[1] - mean_all[1]), float(p[2] - mean_all[2])])
        else:
            p = conf.GetAtomPosition(i)
            pos.append([float(p.x - mean_all[0]), float(p.y - mean_all[1]), float(p.z - mean_all[2])])
        valid_idx_map[i] = cur
        cur += 1

    if not atoms:
        raise ValueError(f"No heavy atoms in SDF: {path}")

    n = len(atoms)
    adj = torch.zeros((n, n), dtype=torch.long)
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u in valid_idx_map and v in valid_idx_map:
            uu = valid_idx_map[u]
            vv = valid_idx_map[v]
            b = BOND_MAP.get(bond.GetBondType(), 1)
            adj[uu, vv] = b
            adj[vv, uu] = b

    out = (
        torch.tensor(atoms, dtype=torch.long),
        torch.tensor(pos, dtype=torch.float32),
        adj,
    )
    if not include_pharmacophore:
        return out
    all_feature_weights = _pharmacophore_atom_weights(mol)
    heavy_weights = torch.tensor(
        [float(all_feature_weights[i]) for i, atom in enumerate(mol.GetAtoms()) if atom.GetSymbol() != "H"],
        dtype=torch.float32,
    )
    return (*out, heavy_weights)
