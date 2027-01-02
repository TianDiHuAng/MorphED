from __future__ import annotations

import random
import shlex
from pathlib import Path
from typing import List
import json
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from .io import ATOM_MAP, TripletPaths, _reorder_density_axes, load_density_volume, read_sdf_remove_h

DEFAULT_GRID_EXTENT = 12.0


@lru_cache(maxsize=1)
def _load_sa_scorer():
    try:
        import os
        import sys

        from rdkit import RDConfig

        sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        import sascorer  # type: ignore

        return sascorer
    except Exception:
        return None


def _property_condition_zeros(dim: int) -> tuple[float, ...]:
    return tuple(0.0 for _ in range(max(int(dim), 0)))


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _motif_condition_zeros(dim: int) -> tuple[float, ...]:
    return tuple(0.0 for _ in range(max(int(dim), 0)))


@lru_cache(maxsize=16)
def _load_motif_vocab_cached(vocab_path: str) -> tuple[tuple[str, str, str], ...]:
    payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    raw_tokens = payload.get("tokens", [])
    tokens: list[tuple[str, str, str]] = []
    for item in raw_tokens:
        if isinstance(item, str):
            tokens.append(("brics", item, item))
            continue
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "brics")).strip().lower()
        name = str(item.get("name") or item.get("token") or item.get("pattern") or "").strip()
        pattern = str(item.get("pattern") or item.get("smarts") or item.get("token") or name).strip()
        if name and pattern:
            tokens.append((kind, name, pattern))
    return tuple(tokens)


@lru_cache(maxsize=8192)
def _ligand_motif_labels_cached(sdf_path: str, vocab_path: str, dim: int = 0) -> tuple[float, ...]:
    tokens = _load_motif_vocab_cached(str(vocab_path))
    if dim <= 0:
        dim = len(tokens)
    dim = max(int(dim), 0)
    if dim == 0:
        return ()
    labels = [0.0 for _ in range(dim)]
    if not tokens:
        return tuple(labels)
    try:
        from rdkit.Chem import BRICS

        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
        mol = next((m for m in supplier if m is not None), None)
        if mol is None:
            return tuple(labels)
        brics_fragments = set(BRICS.BRICSDecompose(mol, keepNonLeafNodes=False))
        smarts_cache: dict[str, Chem.Mol | None] = {}
        ring_info = mol.GetRingInfo()
        atom_rings = tuple(ring_info.AtomRings())
        for idx, (kind, _name, pattern) in enumerate(tokens[:dim]):
            if kind == "brics":
                labels[idx] = 1.0 if pattern in brics_fragments else 0.0
            elif kind == "smarts":
                query = smarts_cache.get(pattern)
                if pattern not in smarts_cache:
                    query = Chem.MolFromSmarts(pattern)
                    smarts_cache[pattern] = query
                labels[idx] = 1.0 if query is not None and mol.HasSubstructMatch(query) else 0.0
            elif kind == "ring_size":
                try:
                    size = int(pattern)
                except ValueError:
                    size = 0
                labels[idx] = 1.0 if any(len(ring) == size for ring in atom_rings) else 0.0
            elif kind == "aromatic_ring":
                labels[idx] = 1.0 if any(all(mol.GetAtomWithIdx(int(a)).GetIsAromatic() for a in ring) for ring in atom_rings) else 0.0
            elif kind == "hetero_aromatic_ring":
                labels[idx] = 1.0 if any(
                    all(mol.GetAtomWithIdx(int(a)).GetIsAromatic() for a in ring)
                    and any(mol.GetAtomWithIdx(int(a)).GetAtomicNum() not in (1, 6) for a in ring)
                    for ring in atom_rings
                ) else 0.0
        return tuple(float(v) for v in labels)
    except Exception:
        return _motif_condition_zeros(dim)


def _mask_adjacency(mol: Chem.Mol) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(mol.GetNumAtoms())]
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        adj[u].append(v)
        adj[v].append(u)
    return adj


def _mask_components(indices: set[int], adj: list[list[int]]) -> list[set[int]]:
    seen: set[int] = set()
    components: list[set[int]] = []
    for start in sorted(indices):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: set[int] = set()
        while stack:
            node = stack.pop()
            comp.add(node)
            for nxt in adj[node]:
                if nxt in indices and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(comp)
    return components


def _boundary_count_for_generated(mol: Chem.Mol, generated: set[int]) -> int:
    count = 0
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        if (u in generated) != (v in generated):
            count += 1
    return count


def _load_heavy_mol_for_mask(sdf_path: str) -> Chem.Mol | None:
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=True)
    if mol is not None and mol.GetNumAtoms() > 0:
        return mol
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if mol is None or mol.GetNumAtoms() <= 0:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
        mol = Chem.RemoveHs(mol, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
    except Exception:
        return None
    return mol if mol.GetNumAtoms() > 0 else None


def _murcko_fixed_indices_for_mask(mol: Chem.Mol) -> set[int]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() <= 0:
        return set()
    matches = mol.GetSubstructMatches(scaffold, uniquify=False)
    if not matches:
        return set()
    return set(int(i) for i in max(matches, key=len))


def _attachment_sidechain_fixed_indices_for_mask(mol: Chem.Mol) -> set[int]:
    n = mol.GetNumAtoms()
    scaffold_fixed = _murcko_fixed_indices_for_mask(mol)
    if not scaffold_fixed or len(scaffold_fixed) >= n:
        return set()
    adj = _mask_adjacency(mol)
    peripheral = set(range(n)) - set(scaffold_fixed)
    components = _mask_components(peripheral, adj)
    if not components:
        return set()

    target_gen = min(max(int(round(0.25 * n)), 3), 10)
    scored: list[tuple[float, set[int]]] = []
    for comp in components:
        boundary_count = _boundary_count_for_generated(mol, comp)
        if boundary_count <= 0:
            continue
        size = len(comp)
        size_penalty = abs(size - target_gen)
        if size < 2:
            size_penalty += 4.0
        if size > 12:
            size_penalty += float(size - 12) * 2.0
        boundary_penalty = max(0, boundary_count - 2) * 2.0
        scored.append((float(size_penalty) + float(boundary_penalty), comp))
    if not scored:
        return set()
    generated = min(scored, key=lambda item: item[0])[1]
    return set(range(n)) - set(generated)


@lru_cache(maxsize=8192)
def _ligand_fixed_mask_indices_cached(sdf_path: str, mask_mode: str) -> tuple[int, ...]:
    mol = _load_heavy_mol_for_mask(str(sdf_path))
    if mol is None:
        return ()
    mode = str(mask_mode or "attachment_sidechain_fixed").strip().lower()
    if mode == "murcko_fixed":
        fixed = _murcko_fixed_indices_for_mask(mol)
    elif mode == "attachment_sidechain_fixed":
        fixed = _attachment_sidechain_fixed_indices_for_mask(mol)
    else:
        raise ValueError(f"Unknown masked fragment training mask mode: {mask_mode!r}")

    n = mol.GetNumAtoms()
    fixed = {int(i) for i in fixed if 0 <= int(i) < n}
    gen = set(range(n)) - fixed
    if not fixed or not gen:
        return ()
    if len(gen) < 2 or len(gen) > 16:
        return ()
    if _boundary_count_for_generated(mol, gen) <= 0:
        return ()
    return tuple(sorted(fixed))


@lru_cache(maxsize=8192)
def _ligand_graph_fragment_labels_cached(
    sdf_path: str,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    mol = _load_heavy_mol_for_mask(str(sdf_path))
    if mol is None:
        return (), (), ()
    n = int(mol.GetNumAtoms())
    if n <= 0:
        return (), (), ()

    ring_atoms: set[int] = set()
    try:
        for ring in mol.GetRingInfo().AtomRings():
            ring_atoms.update(int(i) for i in ring)
    except Exception:
        ring_atoms = set()
    scaffold_atoms = _murcko_fixed_indices_for_mask(mol)
    if not scaffold_atoms:
        scaffold_atoms = set(ring_atoms)
    scaffold_atoms = {int(i) for i in scaffold_atoms if 0 <= int(i) < n}
    ring_atoms = {int(i) for i in ring_atoms if 0 <= int(i) < n}
    aromatic_atoms = {
        int(atom.GetIdx())
        for atom in mol.GetAtoms()
        if 0 <= int(atom.GetIdx()) < n and bool(atom.GetIsAromatic())
    }
    scaffold = tuple(1.0 if i in scaffold_atoms else 0.0 for i in range(n))
    ring = tuple(1.0 if i in ring_atoms else 0.0 for i in range(n))
    aromatic = tuple(1.0 if i in aromatic_atoms else 0.0 for i in range(n))
    return scaffold, ring, aromatic


@lru_cache(maxsize=65536)
def _ligand_property_condition_cached(sdf_path: str, dim: int = 3) -> tuple[float, ...]:
    dim = max(int(dim), 0)
    if dim == 0:
        return ()
    try:
        from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors

        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=True)
        mol = next((m for m in supplier if m is not None), None)
        if mol is None:
            return _property_condition_zeros(dim)

        qed = float(QED.qed(mol))
        sascorer = _load_sa_scorer()
        if sascorer is not None:
            sa = float(sascorer.calculateScore(mol))
        else:
            sa = 5.0
        sa_good = max(0.0, min(1.0, (10.0 - sa) / 9.0))

        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        lipinski = float((mw <= 500.0) and (logp <= 5.0) and (hbd <= 5) and (hba <= 10))

        values = [_clip01(qed), sa_good, lipinski]
        if dim >= 4:
            params = FilterCatalog.FilterCatalogParams()
            params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
            catalog = FilterCatalog.FilterCatalog(params)
            values.append(0.0 if catalog.HasMatch(mol) else 1.0)
        if dim >= 5:
            rings = mol.GetRingInfo().AtomRings()
            values.append(0.0 if any(len(ring) <= 4 for ring in rings) else 1.0)
        if dim >= 17:
            heavy_atoms = max(int(mol.GetNumHeavyAtoms()), 1)
            atoms = list(mol.GetAtoms())
            bonds = list(mol.GetBonds())
            hetero_atoms = sum(1 for atom in atoms if int(atom.GetAtomicNum()) not in (1, 6))
            carbon_atoms = sum(1 for atom in atoms if int(atom.GetAtomicNum()) == 6)
            aromatic_atoms = sum(1 for atom in atoms if bool(atom.GetIsAromatic()))
            heavy_bonds = max(len(bonds), 1)
            aromatic_bonds = sum(1 for bond in bonds if bool(bond.GetIsAromatic()))
            ring_info = mol.GetRingInfo()
            ring_count = int(ring_info.NumRings())
            atom_rings = tuple(ring_info.AtomRings())
            max_ring_size = max((len(ring) for ring in atom_rings), default=0)
            spiro_atoms = int(rdMolDescriptors.CalcNumSpiroAtoms(mol))
            bridgehead_atoms = int(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
            logp_good = 1.0 if -1.0 <= logp <= 5.0 else 0.0
            mw_good = 1.0 if 150.0 <= mw <= 550.0 else 0.0
            low_ring_complexity = float(
                ring_count <= 4
                and max_ring_size <= 8
                and spiro_atoms == 0
                and bridgehead_atoms == 0
            )
            values.extend(
                [
                    _clip01((float(heavy_atoms) - 16.0) / 24.0),
                    _clip01(float(hetero_atoms) / float(heavy_atoms)),
                    _clip01(float(aromatic_atoms) / float(heavy_atoms)),
                    _clip01(float(aromatic_bonds) / float(heavy_bonds)),
                    _clip01(float(ring_count) / 6.0),
                    1.0 if spiro_atoms == 0 else 0.0,
                    1.0 if bridgehead_atoms == 0 else 0.0,
                    low_ring_complexity,
                    _clip01(float(carbon_atoms) / float(heavy_atoms)),
                    _clip01(float(hba) / 10.0),
                    _clip01(float(hbd) / 5.0),
                    0.5 * (logp_good + mw_good),
                ]
            )
        while len(values) < dim:
            values.append(0.0)
        return tuple(float(v) for v in values[:dim])
    except Exception:
        return _property_condition_zeros(dim)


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


def _find_grid_array_dir(item: TripletPaths) -> Path | None:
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
        if (candidate / "grid_coords.npy").exists():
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


def _grid_coords_in_density_order(grid_coords: np.ndarray, density_shape: tuple[int, int, int], density_axis_order: str) -> np.ndarray:
    """Reorder grid indices without permuting the XYZ components at each voxel."""
    raw_shape = _reorder_density_axes(np.broadcast_to(0, density_shape), density_axis_order).shape
    components = np.moveaxis(grid_coords.reshape(*raw_shape, 3), -1, 0)
    return np.moveaxis(_reorder_density_axes(components, density_axis_order), 0, -1).reshape(-1, 3)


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
    density_axis_order: str,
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
        grid_coords=_grid_coords_in_density_order(grid_coords, density_shape, density_axis_order),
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
    density_axis_order: str = "dhw",
) -> tuple[torch.Tensor, torch.Tensor]:
    grid_dir = _find_grid_array_dir(item)
    if grid_dir is None:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    pos, atom_type = _load_protein_atoms_centered_cached(
        str(_pocket_cif_path_from_item(item)),
        str(grid_dir / "grid_coords.npy"),
        tuple(int(x) for x in density_shape),
        float(grid_extent),
        density_axis_order,
    )
    return torch.from_numpy(pos), torch.from_numpy(atom_type).to(dtype=torch.long)


@lru_cache(maxsize=8192)
def _ligand_heavy_atom_com_cached(sdf_path: str) -> np.ndarray:
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not load ligand for heavy-atom COM: {sdf_path}")
    conf = mol.GetConformer()
    coords = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        point = conf.GetAtomPosition(atom.GetIdx())
        coords.append([float(point.x), float(point.y), float(point.z)])
    if not coords:
        raise ValueError(f"Ligand has no heavy atoms: {sdf_path}")
    return np.asarray(coords, dtype=np.float32).mean(axis=0)


@lru_cache(maxsize=8192)
def _ligand_all_atom_center_cached(sdf_path: str) -> np.ndarray:
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not load ligand for all-atom center: {sdf_path}")
    conf = mol.GetConformer()
    coords = []
    for atom in mol.GetAtoms():
        point = conf.GetAtomPosition(atom.GetIdx())
        coords.append([float(point.x), float(point.y), float(point.z)])
    if not coords:
        raise ValueError(f"Ligand has no atoms: {sdf_path}")
    return np.asarray(coords, dtype=np.float32).mean(axis=0)


def _protein_grid_centered_to_abs(
    item: TripletPaths,
    *,
    protein_grid_pos: torch.Tensor,
    density_shape: tuple[int, int, int],
    grid_extent: float,
    density_axis_order: str,
) -> np.ndarray:
    grid_dir = _find_grid_array_dir(item)
    if grid_dir is None:
        return np.zeros((0, 3), dtype=np.float32)
    grid_coords = np.load(grid_dir / "grid_coords.npy").astype(np.float32)
    affine, offset = _fit_centered_to_abs_affine(
        grid_coords=_grid_coords_in_density_order(grid_coords, density_shape, density_axis_order),
        density_shape=tuple(int(x) for x in density_shape),
        grid_extent=float(grid_extent),
    )
    return protein_grid_pos.numpy().astype(np.float32) @ affine + offset.reshape(1, 3)


def load_protein_atoms_ligand_centered_for_item(
    item: TripletPaths,
    *,
    density_shape: tuple[int, int, int],
    grid_extent: float = DEFAULT_GRID_EXTENT,
    density_axis_order: str = "dhw",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load protein atoms in physical XYZ centered on the ligand heavy-atom COM."""
    grid_dir = _find_grid_array_dir(item)
    if grid_dir is None:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)
    grid_pos, atom_type = load_protein_atoms_for_item(
        item,
        density_shape=density_shape,
        grid_extent=float(grid_extent),
        density_axis_order=density_axis_order,
    )
    if grid_pos.numel() == 0:
        return grid_pos, atom_type
    abs_pos = _protein_grid_centered_to_abs(
        item,
        protein_grid_pos=grid_pos,
        density_shape=density_shape,
        grid_extent=float(grid_extent),
        density_axis_order=density_axis_order,
    )
    ligand_com = _ligand_heavy_atom_com_cached(str(item.sdf_path))
    centered = abs_pos - ligand_com.reshape(1, 3)
    return torch.from_numpy(centered.astype(np.float32)), atom_type


def load_protein_atoms_sdf_centered_for_item(
    item: TripletPaths,
    *,
    density_shape: tuple[int, int, int],
    grid_extent: float = DEFAULT_GRID_EXTENT,
    density_axis_order: str = "dhw",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load protein atoms centered the same way read_sdf_remove_h centers default ligand x."""
    grid_pos, atom_type = load_protein_atoms_for_item(
        item,
        density_shape=density_shape,
        grid_extent=float(grid_extent),
        density_axis_order=density_axis_order,
    )
    if grid_pos.numel() == 0:
        return grid_pos, atom_type
    abs_pos = _protein_grid_centered_to_abs(
        item,
        protein_grid_pos=grid_pos,
        density_shape=density_shape,
        grid_extent=float(grid_extent),
        density_axis_order=density_axis_order,
    )
    ligand_center = _ligand_all_atom_center_cached(str(item.sdf_path))
    centered = abs_pos - ligand_center.reshape(1, 3)
    return torch.from_numpy(centered.astype(np.float32)), atom_type


def _density_center_from_volume(volume: torch.Tensor, *, grid_extent: float) -> torch.Tensor:
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    batch_size, _, depth, height, width = volume.shape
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
    coords = torch.stack([xx, yy, zz], dim=-1)
    weights = volume.mean(dim=1).clamp_min(0.0)
    denom = weights.reshape(batch_size, -1).sum(dim=1, keepdim=True).clamp_min(1.0e-8)
    centers = (weights.unsqueeze(-1) * coords.unsqueeze(0)).reshape(batch_size, -1, 3).sum(dim=1) / denom
    return centers


def _load_protein_atoms_for_frame(
    item: TripletPaths,
    *,
    density_shape: tuple[int, int, int],
    grid_extent: float,
    protein_atom_coord_frame: str,
    density_axis_order: str,
    density_center: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    frame = str(protein_atom_coord_frame or "grid_centered").strip().lower()
    if frame in {"grid", "grid_centered", "density_grid_centered"}:
        return load_protein_atoms_for_item(
            item,
            density_shape=density_shape,
            grid_extent=float(grid_extent),
            density_axis_order=density_axis_order,
        )
    if frame in {"sdf", "sdf_centered", "ligand_sdf_centered", "ligand_all_atom_centered"}:
        return load_protein_atoms_sdf_centered_for_item(
            item,
            density_shape=density_shape,
            grid_extent=float(grid_extent),
            density_axis_order=density_axis_order,
        )
    if frame in {"model", "model_centered", "sdf_plus_density_center", "ligand_sdf_plus_density_center"}:
        pos, atom_type = load_protein_atoms_sdf_centered_for_item(
            item,
            density_shape=density_shape,
            grid_extent=float(grid_extent),
            density_axis_order=density_axis_order,
        )
        if pos.numel() == 0:
            return pos, atom_type
        if density_center is None:
            raise ValueError("density_center is required for protein_atom_coord_frame='model_centered'")
        center = density_center.to(dtype=pos.dtype).view(-1, 3)
        if center.size(0) != 1:
            raise ValueError(f"Expected one density center for one sample, got {tuple(center.shape)}")
        return pos + center[0].view(1, 3), atom_type
    if frame in {"ligand", "ligand_centered", "ligand_heavy_com_centered", "heavy_com_centered"}:
        return load_protein_atoms_ligand_centered_for_item(
            item,
            density_shape=density_shape,
            grid_extent=float(grid_extent),
            density_axis_order=density_axis_order,
        )
    raise ValueError(f"Unknown protein_atom_coord_frame: {protein_atom_coord_frame!r}")


def _load_triplet(
    item: TripletPaths,
    *,
    prefer_ligand_coords: bool,
    normalize_density: bool,
    density_axis_order: str = "dhw",
    density_norm_mode: str = "sample_max",
    density_global_scale: float = 2.3,
    enable_property_condition: bool = False,
    property_condition_dim: int = 3,
    enable_motif_labels: bool = False,
    motif_vocab_path: str | None = None,
    motif_dim: int = 0,
    enable_graph_fragment_labels: bool = False,
    aromatic_bond_labels_from_rdkit: bool = False,
    enable_masked_fragment_training: bool = False,
    masked_fragment_mask_mode: str = "attachment_sidechain_fixed",
    protein_atom_coord_frame: str = "grid_centered",
    protein_grid_axis_order: str | None = None,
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

    h, x, adj = read_sdf_remove_h(
        item.sdf_path,
        coords_all=coords_all,
        aromatic_bond_labels_from_rdkit=aromatic_bond_labels_from_rdkit,
    )
    cctbx = load_density_volume(
        item.cctbx_path,
        axis_order=density_axis_order,
        normalize=normalize_density,
        norm_mode=density_norm_mode,
        global_scale=density_global_scale,
    )
    data = Data(h=h, x=x, cctbx=cctbx, adj=adj)
    if bool(enable_masked_fragment_training):
        n = int(h.numel())
        fixed_indices = _ligand_fixed_mask_indices_cached(
            str(item.sdf_path),
            str(masked_fragment_mask_mode),
        )
        fixed_mask = torch.zeros((n,), dtype=torch.bool)
        if fixed_indices:
            idx = torch.tensor([int(i) for i in fixed_indices if 0 <= int(i) < n], dtype=torch.long)
            if idx.numel() > 0:
                fixed_mask[idx] = True
        gen_mask = ~fixed_mask
        active = bool(fixed_mask.any()) and bool(gen_mask.any())
        if not active:
            fixed_mask = torch.zeros((n,), dtype=torch.bool)
            gen_mask = torch.ones((n,), dtype=torch.bool)
        data.ligand_fixed_mask = fixed_mask
        data.ligand_gen_mask = gen_mask
        data.ligand_mask_active = torch.tensor([1.0 if active else 0.0], dtype=torch.float32)
    if bool(enable_property_condition):
        data.property_cond = torch.tensor(
            _ligand_property_condition_cached(str(item.sdf_path), int(property_condition_dim)),
            dtype=torch.float32,
        ).view(1, -1)
    if bool(enable_motif_labels):
        if not motif_vocab_path:
            raise ValueError("motif_vocab_path is required when enable_motif_labels=True")
        labels = _ligand_motif_labels_cached(
            str(item.sdf_path),
            str(motif_vocab_path),
            int(motif_dim),
        )
        data.motif_labels = torch.tensor(labels, dtype=torch.float32).view(1, -1)
    if bool(enable_graph_fragment_labels):
        scaffold_labels, ring_labels, aromatic_labels = _ligand_graph_fragment_labels_cached(str(item.sdf_path))
        n = int(h.numel())
        if len(scaffold_labels) != n:
            scaffold_labels = tuple(0.0 for _ in range(n))
        if len(ring_labels) != n:
            ring_labels = tuple(0.0 for _ in range(n))
        if len(aromatic_labels) != n:
            aromatic_labels = tuple(0.0 for _ in range(n))
        data.ligand_scaffold_atom_mask = torch.tensor(scaffold_labels, dtype=torch.bool)
        data.ligand_ring_atom_mask = torch.tensor(ring_labels, dtype=torch.bool)
        data.ligand_aromatic_atom_mask = torch.tensor(aromatic_labels, dtype=torch.bool)
    if item.protein_cctbx_path:
        protein_cctbx = load_density_volume(
            item.protein_cctbx_path,
            axis_order=density_axis_order,
            normalize=normalize_density,
            norm_mode=density_norm_mode,
            global_scale=density_global_scale,
        )
        data.protein_cctbx = protein_cctbx
        protein_atom_pos, protein_atom_type = _load_protein_atoms_for_frame(
            item,
            density_shape=tuple(int(v) for v in cctbx.shape[-3:]),
            grid_extent=DEFAULT_GRID_EXTENT,
            protein_atom_coord_frame=str(protein_atom_coord_frame),
            density_axis_order=protein_grid_axis_order or density_axis_order,
            density_center=_density_center_from_volume(cctbx, grid_extent=DEFAULT_GRID_EXTENT),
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
        enable_property_condition: bool = False,
        property_condition_dim: int = 3,
        enable_motif_labels: bool = False,
        motif_vocab_path: str | None = None,
        motif_dim: int = 0,
        enable_graph_fragment_labels: bool = False,
        aromatic_bond_labels_from_rdkit: bool = False,
        enable_masked_fragment_training: bool = False,
        masked_fragment_mask_mode: str = "attachment_sidechain_fixed",
        protein_atom_coord_frame: str = "grid_centered",
    ):
        self.items = list(items)
        self.rng = random.Random(int(seed))
        self.prefer_ligand_coords = bool(prefer_ligand_coords)
        self.normalize_density = bool(normalize_density)
        self.density_axis_order = str(density_axis_order)
        self.density_norm_mode = str(density_norm_mode)
        self.density_global_scale = float(density_global_scale)
        self.enable_property_condition = bool(enable_property_condition)
        self.property_condition_dim = int(property_condition_dim)
        self.enable_motif_labels = bool(enable_motif_labels)
        self.motif_vocab_path = str(motif_vocab_path) if motif_vocab_path else None
        self.motif_dim = int(motif_dim)
        self.enable_graph_fragment_labels = bool(enable_graph_fragment_labels)
        self.aromatic_bond_labels_from_rdkit = bool(aromatic_bond_labels_from_rdkit)
        self.enable_masked_fragment_training = bool(enable_masked_fragment_training)
        self.masked_fragment_mask_mode = str(masked_fragment_mask_mode)
        self.protein_atom_coord_frame = str(protein_atom_coord_frame)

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
                    enable_property_condition=self.enable_property_condition,
                    property_condition_dim=self.property_condition_dim,
                    enable_motif_labels=self.enable_motif_labels,
                    motif_vocab_path=self.motif_vocab_path,
                    motif_dim=self.motif_dim,
                    enable_graph_fragment_labels=self.enable_graph_fragment_labels,
                    aromatic_bond_labels_from_rdkit=self.aromatic_bond_labels_from_rdkit,
                    enable_masked_fragment_training=self.enable_masked_fragment_training,
                    masked_fragment_mask_mode=self.masked_fragment_mask_mode,
                    protein_atom_coord_frame=self.protein_atom_coord_frame,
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
        enable_property_condition: bool = False,
        property_condition_dim: int = 3,
        enable_motif_labels: bool = False,
        motif_vocab_path: str | None = None,
        motif_dim: int = 0,
        enable_graph_fragment_labels: bool = False,
        aromatic_bond_labels_from_rdkit: bool = False,
        enable_masked_fragment_training: bool = False,
        masked_fragment_mask_mode: str = "attachment_sidechain_fixed",
        protein_atom_coord_frame: str = "grid_centered",
        protein_grid_axis_order: str | None = None,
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
        self.enable_property_condition = bool(enable_property_condition)
        self.property_condition_dim = int(property_condition_dim)
        self.enable_motif_labels = bool(enable_motif_labels)
        self.motif_vocab_path = str(motif_vocab_path) if motif_vocab_path else None
        self.motif_dim = int(motif_dim)
        self.enable_graph_fragment_labels = bool(enable_graph_fragment_labels)
        self.aromatic_bond_labels_from_rdkit = bool(aromatic_bond_labels_from_rdkit)
        self.enable_masked_fragment_training = bool(enable_masked_fragment_training)
        self.masked_fragment_mask_mode = str(masked_fragment_mask_mode)
        self.protein_atom_coord_frame = str(protein_atom_coord_frame)
        self.protein_grid_axis_order = protein_grid_axis_order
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
                    enable_property_condition=self.enable_property_condition,
                    property_condition_dim=self.property_condition_dim,
                    enable_motif_labels=self.enable_motif_labels,
                    motif_vocab_path=self.motif_vocab_path,
                    motif_dim=self.motif_dim,
                    enable_graph_fragment_labels=self.enable_graph_fragment_labels,
                    aromatic_bond_labels_from_rdkit=self.aromatic_bond_labels_from_rdkit,
                    enable_masked_fragment_training=self.enable_masked_fragment_training,
                    masked_fragment_mask_mode=self.masked_fragment_mask_mode,
                    protein_atom_coord_frame=self.protein_atom_coord_frame,
                    protein_grid_axis_order=self.protein_grid_axis_order,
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
