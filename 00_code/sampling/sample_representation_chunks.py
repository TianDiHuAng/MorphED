from __future__ import annotations

import argparse
import json
import os
import sys
import random
from pathlib import Path

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edmodel2e.count_selection import select_best_atom_count  # noqa: E402
from edmodel2e.data import _load_triplet  # noqa: E402
from edmodel2e.io import load_density_volume, read_sdf_remove_h, triplets_from_list  # noqa: E402
from edmodel2e.models.density import compute_density_center, sample_volume_at_points  # noqa: E402
from edmodel2e.models.hybrid import HybridEDDiffusion  # noqa: E402
from edmodel2e.postprocess import repair_generated_batch  # noqa: E402
from edmodel2e.utils import ensure_dir, seed_all  # noqa: E402


ATOM_SYMBOLS = ["C", "N", "O", "F", "P", "S", "Cl", "Br"]
BOND_TYPES = {1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "AROMATIC"}


def _sample_id_from_sdf_path(path: str) -> str:
    sdf_path = Path(path)
    if sdf_path.name == "ligand.sdf" and len(sdf_path.parents) >= 3:
        return f"{sdf_path.parents[2].name}_{sdf_path.parents[1].name}"
    if sdf_path.name == "ligand.sdf" and len(sdf_path.parents) >= 2:
        return sdf_path.parents[1].name
    return sdf_path.stem


def _load_rdkit():
    try:
        from rdkit import Chem, DataStructs, RDConfig
        from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED
    except Exception as e:  # pragma: no cover
        raise RuntimeError("RDKit is required for RDKit-based test metrics.") from e

    sascorer = None
    try:
        sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
        import sascorer as _sascorer  # type: ignore
        sascorer = _sascorer
    except Exception:
        sascorer = None

    return {
        "Chem": Chem,
        "DataStructs": DataStructs,
        "AllChem": AllChem,
        "Crippen": Crippen,
        "Descriptors": Descriptors,
        "Lipinski": Lipinski,
        "QED": QED,
        "sascorer": sascorer,
    }


def _format_counts_line(n_atoms: int, n_bonds: int) -> str:
    return f"{n_atoms:3d}{n_bonds:3d}  0  0  0  0  0  0  0  0999 V2000"


def _format_atom_line(xyz: torch.Tensor, sym: str) -> str:
    x, y, z = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
    return f"{x:10.4f}{y:10.4f}{z:10.4f} {sym:<3} 0  0  0  0  0  0  0  0  0  0  0  0"


def _format_bond_line(a1: int, a2: int, bond_type: int) -> str:
    return f"{a1:3d}{a2:3d}{bond_type:3d}{0:3d}"


def _write_sdf_from_samples(
    *,
    path: str,
    x: torch.Tensor,
    h: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    ptr: torch.Tensor,
    name_prefix: str,
) -> None:
    x = x.detach().cpu()
    h = h.detach().cpu()
    edge_index = edge_index.detach().cpu()
    edge_type = edge_type.detach().cpu()
    ptr = ptr.detach().cpu().to(dtype=torch.long)

    atom_counts = (ptr[1:] - ptr[:-1]).tolist()
    edge_offsets = [0]
    for count in atom_counts:
        edge_offsets.append(edge_offsets[-1] + (count * (count - 1)) // 2)

    lines: list[str] = []
    for graph_idx, n_atoms in enumerate(atom_counts):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        edge_start = int(edge_offsets[graph_idx])
        edge_end = int(edge_offsets[graph_idx + 1])

        bonds: list[tuple[int, int, int]] = []
        if n_atoms > 1 and edge_end > edge_start:
            local_edges = edge_index[:, edge_start:edge_end] - start
            local_types = edge_type[edge_start:edge_end]
            for idx in range(local_types.numel()):
                bond_type = int(local_types[idx].item())
                if bond_type <= 0:
                    continue
                a = int(local_edges[0, idx].item()) + 1
                b = int(local_edges[1, idx].item()) + 1
                if a > b:
                    a, b = b, a
                bonds.append((a, b, min(bond_type, 4)))

        lines.append(f"{name_prefix}_{graph_idx}")
        lines.append("edmodel3          3D")
        lines.append("")
        lines.append(_format_counts_line(n_atoms=n_atoms, n_bonds=len(bonds)))

        for atom_idx in range(start, end):
            atom_type = int(h[atom_idx].item())
            symbol = ATOM_SYMBOLS[atom_type] if 0 <= atom_type < len(ATOM_SYMBOLS) else "C"
            lines.append(_format_atom_line(x[atom_idx], symbol))

        for a, b, bond_type in bonds:
            lines.append(_format_bond_line(a, b, bond_type))
        lines.append("M  END")
        lines.append("$$$$")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _write_combined_sdf_with_gt_first(
    *,
    gt_sdf_path: str,
    generated_sdf_path: str,
    out_path: str,
) -> None:
    with open(gt_sdf_path, "r") as f:
        gt_text = f.read().rstrip()
    with open(generated_sdf_path, "r") as f:
        generated_text = f.read().lstrip()
    with open(out_path, "w") as f:
        f.write(gt_text + "\n")
        if generated_text:
            f.write(generated_text)
            if not generated_text.endswith("\n"):
                f.write("\n")


def _load_grid_coords(path: str) -> torch.Tensor:
    arr = torch.from_numpy(__import__("numpy").load(path).astype("float32"))
    if arr.dim() != 2 or arr.size(-1) != 3:
        raise ValueError(f"grid_coords must be [D*H*W,3], got {tuple(arr.shape)}")
    return arr


def _compute_absolute_density_center(
    *,
    cctbx: torch.Tensor,
    grid_coords: torch.Tensor,
) -> torch.Tensor:
    vol = cctbx.squeeze(0).squeeze(0)
    weights = vol.reshape(-1).clamp_min(0.0)
    denom = weights.sum().clamp_min(1e-8)
    return (grid_coords.to(device=weights.device, dtype=weights.dtype) * weights.unsqueeze(1)).sum(dim=0) / denom


def _split_samples(
    *,
    x: torch.Tensor,
    h: torch.Tensor,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    ptr: torch.Tensor,
) -> list[dict[str, torch.Tensor]]:
    samples: list[dict[str, torch.Tensor]] = []
    ptr_cpu = ptr.detach().cpu().to(dtype=torch.long)
    edge_offsets = [0]
    atom_counts = (ptr_cpu[1:] - ptr_cpu[:-1]).tolist()
    for count in atom_counts:
        edge_offsets.append(edge_offsets[-1] + (count * (count - 1)) // 2)
    for graph_idx, count in enumerate(atom_counts):
        start = int(ptr_cpu[graph_idx].item())
        end = int(ptr_cpu[graph_idx + 1].item())
        edge_start = int(edge_offsets[graph_idx])
        edge_end = int(edge_offsets[graph_idx + 1])
        samples.append(
            {
                "x": x[start:end].detach().cpu(),
                "h": h[start:end].detach().cpu(),
                "edge_index": (edge_index[:, edge_start:edge_end] - start).detach().cpu(),
                "edge_type": edge_type[edge_start:edge_end].detach().cpu(),
            }
        )
    return samples


def _stack_samples(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    x_parts = []
    h_parts = []
    edge_index_parts = []
    edge_type_parts = []
    ptr = [0]
    node_offset = 0
    for sample in samples:
        x_parts.append(sample["x"])
        h_parts.append(sample["h"])
        edge_index_parts.append(sample["edge_index"] + node_offset)
        edge_type_parts.append(sample["edge_type"])
        node_offset += int(sample["x"].size(0))
        ptr.append(node_offset)
    return {
        "x": torch.cat(x_parts, dim=0) if x_parts else torch.zeros((0, 3), dtype=torch.float32),
        "h": torch.cat(h_parts, dim=0) if h_parts else torch.zeros((0,), dtype=torch.long),
        "edge_index": torch.cat(edge_index_parts, dim=1) if edge_index_parts else torch.zeros((2, 0), dtype=torch.long),
        "edge_type": torch.cat(edge_type_parts, dim=0) if edge_type_parts else torch.zeros((0,), dtype=torch.long),
        "ptr": torch.tensor(ptr, dtype=torch.long),
    }


def _rdkit_bond_type(code: int, chem):
    if code == 1:
        return chem.rdchem.BondType.SINGLE
    if code == 2:
        return chem.rdchem.BondType.DOUBLE
    if code == 3:
        return chem.rdchem.BondType.TRIPLE
    if code == 4:
        return chem.rdchem.BondType.AROMATIC
    return None


def _mol_from_sample(sample: dict[str, torch.Tensor], rdkit_libs: dict) -> tuple[object | None, str | None, bool]:
    Chem = rdkit_libs["Chem"]
    rw_mol = Chem.RWMol()
    for atom_idx in sample["h"].tolist():
        symbol = ATOM_SYMBOLS[int(atom_idx)] if 0 <= int(atom_idx) < len(ATOM_SYMBOLS) else "C"
        atom = Chem.Atom(symbol)
        rw_mol.AddAtom(atom)

    edge_index = sample["edge_index"]
    edge_type = sample["edge_type"]
    for idx in range(edge_type.numel()):
        bond_code = int(edge_type[idx].item())
        if bond_code <= 0:
            continue
        u = int(edge_index[0, idx].item())
        v = int(edge_index[1, idx].item())
        bond_type = _rdkit_bond_type(bond_code, Chem)
        if bond_type is None or u == v:
            continue
        if rw_mol.GetBondBetweenAtoms(u, v) is None:
            rw_mol.AddBond(u, v, bond_type)

    mol = rw_mol.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx, xyz in enumerate(sample["x"].tolist()):
        conf.SetAtomPosition(idx, xyz)
    mol.AddConformer(conf, assignId=True)

    try:
        Chem.SanitizeMol(mol)
        smiles = Chem.MolToSmiles(mol, canonical=True)
        return mol, smiles, True
    except Exception:
        return None, None, False


def _load_train_smiles_for_novelty(
    *,
    train_list: str,
    cache_path: str | None = None,
) -> set[str]:
    if cache_path and os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu")
        return set(payload.get("smiles", []))

    smiles: set[str] = set()
    with open(train_list, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3 and parts[2].strip():
                smiles.add(parts[2].strip())

    if cache_path:
        ensure_dir(str(Path(cache_path).resolve().parent))
        torch.save({"smiles": list(smiles)}, cache_path)
    return smiles


def _compute_rdkit_metrics(
    *,
    generated_samples: list[dict[str, torch.Tensor]],
    train_smiles: set[str] | None,
    rdkit_libs: dict,
    diversity_pairs: int,
) -> tuple[list[dict], dict[str, float | int | None]]:
    Chem = rdkit_libs["Chem"]
    DataStructs = rdkit_libs["DataStructs"]
    AllChem = rdkit_libs["AllChem"]
    Crippen = rdkit_libs["Crippen"]
    Descriptors = rdkit_libs["Descriptors"]
    Lipinski = rdkit_libs["Lipinski"]
    QED = rdkit_libs["QED"]
    sascorer = rdkit_libs["sascorer"]

    per_mol: list[dict] = []
    valid_smiles: list[str] = []
    valid_mols: list[object] = []
    connectivity_hits = 0

    for sample in generated_samples:
        mol, smiles, is_valid = _mol_from_sample(sample, rdkit_libs)
        record = {
            "valid": bool(is_valid),
            "connected": False,
            "smiles": smiles,
            "qed": None,
            "sa": None,
            "logp": None,
            "lipinski": None,
        }
        if is_valid and mol is not None and smiles is not None:
            valid_smiles.append(smiles)
            valid_mols.append(mol)
            num_frags = len(Chem.GetMolFrags(mol))
            connected = num_frags == 1
            if connected:
                connectivity_hits += 1
            record["connected"] = connected
            record["qed"] = float(QED.qed(mol))
            record["logp"] = float(Crippen.MolLogP(mol))
            mw = float(Descriptors.MolWt(mol))
            hbd = int(Lipinski.NumHDonors(mol))
            hba = int(Lipinski.NumHAcceptors(mol))
            lipinski_pass = int((mw <= 500.0) and (record["logp"] <= 5.0) and (hbd <= 5) and (hba <= 10))
            record["lipinski"] = lipinski_pass
            if sascorer is not None:
                try:
                    record["sa"] = float(sascorer.calculateScore(mol))
                except Exception:
                    record["sa"] = None
        per_mol.append(record)

    num_generated = len(generated_samples)
    num_valid = len(valid_mols)
    unique_smiles = set(valid_smiles)
    validity = float(num_valid / num_generated) if num_generated > 0 else 0.0
    connectivity = float(connectivity_hits / num_valid) if num_valid > 0 else 0.0
    uniqueness = float(len(unique_smiles) / num_valid) if num_valid > 0 else 0.0

    novelty = None
    if train_smiles is not None and len(unique_smiles) > 0:
        novelty_hits = sum(1 for smiles in unique_smiles if smiles not in train_smiles)
        novelty = float(novelty_hits / len(unique_smiles))

    qed_values = [record["qed"] for record in per_mol if record["qed"] is not None]
    sa_values = [record["sa"] for record in per_mol if record["sa"] is not None]
    logp_values = [record["logp"] for record in per_mol if record["logp"] is not None]
    lipinski_values = [record["lipinski"] for record in per_mol if record["lipinski"] is not None]

    diversity = None
    if len(unique_smiles) >= 2:
        fps = []
        smiles_to_mol = []
        for smiles in unique_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                smiles_to_mol.append(mol)
        for mol in smiles_to_mol:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        if len(fps) >= 2:
            pairs = []
            max_pairs = max(int(diversity_pairs), 1)
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    pairs.append((i, j))
            if len(pairs) > max_pairs:
                random.shuffle(pairs)
                pairs = pairs[:max_pairs]
            sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in pairs]
            diversity = float(sum(1.0 - sim for sim in sims) / max(len(sims), 1))

    metrics = {
        "num_generated": num_generated,
        "num_valid": num_valid,
        "validity": validity,
        "connectivity": connectivity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "qed_mean": (float(sum(qed_values) / len(qed_values)) if qed_values else None),
        "sa_mean": (float(sum(sa_values) / len(sa_values)) if sa_values else None),
        "logp_mean": (float(sum(logp_values) / len(logp_values)) if logp_values else None),
        "lipinski_mean": (float(sum(lipinski_values) / len(lipinski_values)) if lipinski_values else None),
        "diversity": diversity,
    }
    return per_mol, metrics


def _init_rdkit_aggregate() -> dict:
    return {
        "num_generated": 0,
        "num_valid": 0,
        "connectivity_hits": 0,
        "valid_smiles": [],
        "qed_values": [],
        "sa_values": [],
        "logp_values": [],
        "lipinski_values": [],
    }


def _update_rdkit_aggregate(aggregate: dict, per_mol: list[dict]) -> None:
    for record in per_mol:
        aggregate["num_generated"] += 1
        if record.get("valid"):
            aggregate["num_valid"] += 1
            if record.get("connected"):
                aggregate["connectivity_hits"] += 1
            if record.get("smiles") is not None:
                aggregate["valid_smiles"].append(record["smiles"])
            if record.get("qed") is not None:
                aggregate["qed_values"].append(float(record["qed"]))
            if record.get("sa") is not None:
                aggregate["sa_values"].append(float(record["sa"]))
            if record.get("logp") is not None:
                aggregate["logp_values"].append(float(record["logp"]))
            if record.get("lipinski") is not None:
                aggregate["lipinski_values"].append(float(record["lipinski"]))


def _finalize_rdkit_aggregate(
    *,
    aggregate: dict,
    train_smiles: set[str] | None,
    rdkit_libs: dict,
    diversity_pairs: int,
) -> dict[str, float | int | None]:
    Chem = rdkit_libs["Chem"]
    DataStructs = rdkit_libs["DataStructs"]
    AllChem = rdkit_libs["AllChem"]

    num_generated = int(aggregate["num_generated"])
    num_valid = int(aggregate["num_valid"])
    validity = float(num_valid / num_generated) if num_generated > 0 else 0.0
    connectivity = float(aggregate["connectivity_hits"] / num_valid) if num_valid > 0 else 0.0
    unique_smiles = set(aggregate["valid_smiles"])
    uniqueness = float(len(unique_smiles) / num_valid) if num_valid > 0 else 0.0

    novelty = None
    if train_smiles is not None and len(unique_smiles) > 0:
        novelty_hits = sum(1 for smiles in unique_smiles if smiles not in train_smiles)
        novelty = float(novelty_hits / len(unique_smiles))

    diversity = None
    if len(unique_smiles) >= 2:
        fps = []
        for smiles in unique_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        if len(fps) >= 2:
            pairs = []
            max_pairs = max(int(diversity_pairs), 1)
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    pairs.append((i, j))
            if len(pairs) > max_pairs:
                random.shuffle(pairs)
                pairs = pairs[:max_pairs]
            sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in pairs]
            diversity = float(sum(1.0 - sim for sim in sims) / max(len(sims), 1))

    qed_values = aggregate["qed_values"]
    sa_values = aggregate["sa_values"]
    logp_values = aggregate["logp_values"]
    lipinski_values = aggregate["lipinski_values"]

    return {
        "num_generated": num_generated,
        "num_valid": num_valid,
        "validity": validity,
        "connectivity": connectivity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "qed_mean": (float(sum(qed_values) / len(qed_values)) if qed_values else None),
        "sa_mean": (float(sum(sa_values) / len(sa_values)) if sa_values else None),
        "logp_mean": (float(sum(logp_values) / len(logp_values)) if logp_values else None),
        "lipinski_mean": (float(sum(lipinski_values) / len(lipinski_values)) if lipinski_values else None),
        "diversity": diversity,
    }


def _build_model_from_config(cfg: dict) -> HybridEDDiffusion:
    model_cfg = cfg["model"]
    return HybridEDDiffusion(
        node_dim=int(model_cfg.get("node_dim", 8)),
        bond_dim=int(model_cfg.get("bond_dim", 5)),
        num_timesteps=int(model_cfg.get("num_timesteps", 1000)),
        beta_schedule=str(model_cfg.get("beta_schedule", "cosine")),
        v_beta_schedule=str(model_cfg.get("v_beta_schedule", "cosine")),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        num_layers=int(model_cfg.get("num_layers", 8)),
        cutoff=float(model_cfg.get("cutoff", 5.0)),
        density_dim=int(model_cfg.get("density_dim", 128)),
        protein_density_dim=int(model_cfg.get("protein_density_dim", model_cfg.get("density_dim", 128))),
        size_min_n=int(model_cfg.get("size_min_n", 1)),
        size_max_n=int(model_cfg.get("size_max_n", 128)),
        local_density_radii=list(model_cfg.get("local_density_radii", [1.5, 3.0, 4.5])),
        local_density_num_directions=int(model_cfg.get("local_density_num_directions", 14)),
        cfg_dropout_prob=float(model_cfg.get("cfg_dropout_prob", 0.0)),
        grid_extent=float(model_cfg.get("grid_extent", 12.0)),
        min_distance_scale=float(model_cfg.get("min_distance_scale", 0.8)),
        sample_step_mode=str(model_cfg.get("sample_step_mode", "posterior")),
        discrete_sample_impl=str(model_cfg.get("discrete_sample_impl", "legacy_buggy_gumbel")),
        discrete_init_mode=str(model_cfg.get("discrete_init_mode", "dense_random")),
        enable_pocket_adapter=bool(model_cfg.get("enable_pocket_adapter", False)),
        enable_pocket_control_branch=bool(model_cfg.get("enable_pocket_control_branch", False)),
        pocket_control_zero_init=bool(model_cfg.get("pocket_control_zero_init", True)),
        pocket_gate_init=float(model_cfg.get("pocket_gate_init", -5.0)),
        pocket_excluded_threshold=float(model_cfg.get("pocket_excluded_threshold", 0.2)),
        pocket_excluded_radius_vox=int(model_cfg.get("pocket_excluded_radius_vox", 1)),
        pocket_contact_radius_vox=int(model_cfg.get("pocket_contact_radius_vox", 3)),
        pocket_boundary_margin=float(model_cfg.get("pocket_boundary_margin", 2.0)),
        enable_count_ed_features=bool(model_cfg.get("enable_count_ed_features", model_cfg.get("count_ed_features", False))),
    )


def _score_generated_batch_by_density(
    *,
    cctbx: torch.Tensor,
    x: torch.Tensor,
    ptr: torch.Tensor,
    grid_extent: float,
) -> list[float]:
    num_graphs = int(ptr.numel() - 1)
    if num_graphs <= 0:
        return []
    if cctbx.size(0) == 1 and num_graphs > 1:
        cctbx = cctbx.repeat(num_graphs, 1, 1, 1, 1)
    batch = torch.repeat_interleave(
        torch.arange(num_graphs, device=x.device, dtype=torch.long),
        ptr[1:] - ptr[:-1],
    )
    sampled = sample_volume_at_points(
        volume=cctbx,
        points_xyz=x,
        batch=batch,
        grid_extent=grid_extent,
    )
    scores: list[float] = []
    for graph_idx in range(num_graphs):
        start = int(ptr[graph_idx].item())
        end = int(ptr[graph_idx + 1].item())
        if end <= start:
            scores.append(float("-inf"))
            continue
        scores.append(float(sampled[start:end].mean().item()))
    return scores


def _select_atom_count(
    *,
    model: HybridEDDiffusion,
    cctbx: torch.Tensor,
    protein_cctbx: torch.Tensor | None,
    enable_protein_condition: bool,
    args,
) -> tuple[int, dict | None]:
    if args.use_gt_atom_count:
        raise RuntimeError("GT atom count must be provided by caller.")

    if not args.predict_atom_count:
        if args.atom_count is None:
            raise RuntimeError("One of --atom-count, --predict-atom-count, or --use-gt-atom-count must be set.")
        return int(args.atom_count), None

    topk = max(1, int(args.atom_count_topk))
    if topk > 1 or args.atom_count_mode == "argmax":
        payload = select_best_atom_count(
            model,
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            topk=topk,
            candidate_samples=max(int(args.atom_count_candidate_samples), 1),
            steps=args.steps,
            project_center=not bool(args.no_project_center),
            max_radius=args.max_radius,
            guidance_scale=float(args.guidance_scale),
            temperature=float(args.atom_count_temperature),
            atom_count_min=(int(args.atom_count_min) if args.atom_count_min is not None else None),
            atom_count_max=(int(args.atom_count_max) if args.atom_count_max is not None else None),
            repair_max_ring_size=int(args.repair_max_ring_size),
            score_volume=cctbx,
            edge_distance_prior_strength=float(args.edge_distance_prior_strength),
            step_schedule=str(args.step_schedule),
            stepwise_repair=args.stepwise_repair,
            stepwise_repair_start_t=int(args.stepwise_repair_start_t),
            stepwise_repair_every=int(args.stepwise_repair_every),
            stepwise_repair_late_threshold_t=int(args.stepwise_repair_late_threshold_t),
            stepwise_repair_late_every=int(args.stepwise_repair_late_every),
            pocket_guidance=bool(getattr(args, "pocket_guidance", False)),
            pocket_guidance_start_t=int(getattr(args, "pocket_guidance_start_t", 300)),
            pocket_clash_strength=float(getattr(args, "pocket_clash_strength", 0.0)),
            pocket_contact_strength=float(getattr(args, "pocket_contact_strength", 0.0)),
            pocket_boundary_strength=float(getattr(args, "pocket_boundary_strength", 0.0)),
            clashsafe_guidance=bool(getattr(args, "clashsafe_guidance", False)),
            clashsafe_ligand_strength=float(getattr(args, "clashsafe_ligand_strength", 0.0)),
            clashsafe_clash_strength=float(getattr(args, "clashsafe_clash_strength", 0.0)),
            clashsafe_boundary_strength=float(getattr(args, "clashsafe_boundary_strength", 0.0)),
            clashsafe_anchor_strength=float(getattr(args, "clashsafe_anchor_strength", 0.0)),
            clashsafe_max_step=float(getattr(args, "clashsafe_max_step", 0.15)),
            clashsafe_tail_density_threshold=float(getattr(args, "clashsafe_tail_density_threshold", 0.20)),
        )
        return int(payload["selected_n"]), payload
    else:
        logits, probs = model.predict_atom_count_distribution(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            num_graphs=1,
            temperature=float(args.atom_count_temperature),
        )
        sampled_n = model.predict_atom_counts(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            num_graphs=1,
            mode="sample",
            temperature=float(args.atom_count_temperature),
        )[0].item()
        selected_n = int(sampled_n)
        selected_idx = max(min(selected_n - model.size_min_n, probs.size(-1) - 1), 0)
        payload = {
            "selected_n": int(selected_n),
            "candidates": [(int(selected_n), float(probs[0, selected_idx].item()))],
            "candidate_probs": [float(probs[0, selected_idx].item())],
            "candidate_scores": [],
            "logits": logits.detach().cpu(),
            "probs": probs.detach().cpu(),
        }
        return int(selected_n), payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Checkpoint path.")
    ap.add_argument("--list", required=True, help="Test list file.")
    ap.add_argument("--list-format", choices=["dir", "protein"], default="dir", help="Input list format. protein means: protein_density ligand_density ligand.sdf.")
    ap.add_argument("--path-prefix", default="", help="Optional path prefix filter for dir-format lists. Use empty string to disable.")
    ap.add_argument("--sdf-name", default="structures/ligand.sdf", help="SDF path relative to each sample dir for dir-format lists.")
    ap.add_argument("--cctbx-name", default="ed_arrays/cctbx_ED.npy", help="Density path relative to each sample dir for dir-format lists.")
    ap.add_argument("--grid-coords", default=None, help="Optional grid_coords.npy used to export absolute-coordinate SDFs.")
    ap.add_argument("--train-smiles-list", default=None, help="Optional training list used for novelty computation.")
    ap.add_argument("--train-smiles-cache", default=None, help="Optional cache path for training smiles used in novelty computation.")
    ap.add_argument("--out", default="results/test_generation", help="Output directory.")
    ap.add_argument("--item-start", type=int, default=0, help="Start offset into the resolved test list for a non-overlapping shard.")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap on number of test items.")
    ap.add_argument("--seed", type=int, default=None, help="Base sampling seed; per-item seeds are derived from the global list index.")
    ap.add_argument("--batch-items", type=int, default=1, help="How many test conditions to merge into one final sampling batch.")
    ap.add_argument("--num-mols-per-item", type=int, default=1, help="How many molecules to generate for each test condition.")
    ap.add_argument("--steps", type=int, default=None, help="Sampling steps.")
    ap.add_argument("--guidance-scale", type=float, default=1.0, help="CFG guidance scale.")
    ap.add_argument("--sample-step-mode", choices=["posterior", "renoise_clean"], default=None, help="Sampling update rule. Defaults to checkpoint config.")
    ap.add_argument(
        "--discrete-sample-impl",
        choices=["legacy_buggy_gumbel", "fixed_gumbel"],
        default=None,
        help="Discrete categorical sampler implementation. Defaults to checkpoint config.",
    )
    ap.add_argument(
        "--discrete-init-mode",
        choices=["dense_random", "no_bond_sparse"],
        default=None,
        help="Discrete initialization mode for the starting edge state. Defaults to checkpoint config.",
    )
    ap.add_argument("--step-schedule", choices=["uniform", "late_dense"], default="uniform", help="Subsampled timestep schedule used when --steps is smaller than the training diffusion horizon.")
    ap.add_argument("--edge-distance-prior-strength", type=float, default=0.0, help="Add distance-based prior to edge logits during sampling.")
    ap.add_argument("--max-radius", type=float, default=None, help="Optional max radius clamp.")
    ap.add_argument("--no-project-center", action="store_true", help="Disable per-step centering.")
    ap.add_argument("--stepwise-repair", action=argparse.BooleanOptionalAction, default=None, help="Enable repair inside renoise_clean unroll. Defaults to on for renoise_clean.")
    ap.add_argument("--stepwise-repair-start-t", type=int, default=300, help="Only start stepwise repair once the current timestep is at or below this value.")
    ap.add_argument("--stepwise-repair-every", type=int, default=2, help="Repair cadence in the mid-noise regime once repair is enabled.")
    ap.add_argument("--stepwise-repair-late-threshold-t", type=int, default=80, help="Timesteps at or below this threshold use the late repair cadence.")
    ap.add_argument("--stepwise-repair-late-every", type=int, default=1, help="Repair cadence in the late low-noise regime.")
    ap.add_argument("--pocket-guidance", action=argparse.BooleanOptionalAction, default=False, help="Apply pocket excluded/contact/boundary guidance during sampling.")
    ap.add_argument("--pocket-guidance-start-t", type=int, default=300, help="Only apply pocket guidance once current timestep is at or below this value.")
    ap.add_argument("--pocket-clash-strength", type=float, default=0.0, help="Strength for pushing atoms out of protein excluded volume.")
    ap.add_argument("--pocket-contact-strength", type=float, default=0.0, help="Strength for weak attraction toward pocket contact shell.")
    ap.add_argument("--pocket-boundary-strength", type=float, default=0.0, help="Strength for pulling atoms back inside pocket boundary.")
    ap.add_argument("--no-repair", action="store_true", help="Disable topology repair on generated batches.")
    ap.add_argument("--repair-max-ring-size", type=int, default=7, help="Break repaired rings larger than this size.")
    ap.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=None, help="Load EMA weights when available.")
    ap.add_argument("--predict-atom-count", action=argparse.BooleanOptionalAction, default=True, help="Predict heavy atom count from the density.")
    ap.add_argument("--use-gt-atom-count", action=argparse.BooleanOptionalAction, default=False, help="Use ground-truth heavy atom count from the SDF instead of prediction.")
    ap.add_argument("--atom-count", type=int, default=None, help="Fixed heavy atom count override.")
    ap.add_argument("--atom-count-mode", choices=["argmax", "sample"], default="argmax", help="How to pick atom count from the predicted distribution.")
    ap.add_argument("--atom-count-temperature", type=float, default=1.0, help="Temperature for atom-count sampling.")
    ap.add_argument("--atom-count-topk", type=int, default=3, help="Evaluate top-k predicted atom counts with chemistry-aware repaired quick samples.")
    ap.add_argument("--atom-count-candidate-samples", type=int, default=2, help="Quick samples per atom-count candidate.")
    ap.add_argument("--atom-count-min", type=int, default=None, help="Optional lower bound for predicted atom count.")
    ap.add_argument("--atom-count-max", type=int, default=None, help="Optional upper bound for predicted atom count.")
    ap.add_argument("--rdkit-metrics", action=argparse.BooleanOptionalAction, default=True, help="Compute RDKit molecular quality metrics.")
    ap.add_argument("--compute-novelty", action=argparse.BooleanOptionalAction, default=False, help="Compute novelty against a training smiles list.")
    ap.add_argument("--diversity-pairs", type=int, default=2000, help="Number of random fingerprint pairs used for diversity estimation.")
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config")
    if cfg is None:
        raise RuntimeError("Checkpoint missing config.")

    sampling_seed = int(args.seed) if args.seed is not None else int(cfg.get("seed", 42))
    seed_all(sampling_seed)
    device = torch.device(os.environ.get("EDMODEL_DEVICE", cfg.get("device", "cuda:0")))

    model = _build_model_from_config(cfg).to(device)
    has_ema = state.get("model_ema") is not None
    use_ema = bool(args.use_ema) if args.use_ema is not None else bool(has_ema)
    model.load_state_dict(state["model_ema"] if use_ema and has_ema else state["model"], strict=False)
    if args.sample_step_mode is not None:
        model.sample_step_mode = str(args.sample_step_mode)
    if args.discrete_sample_impl is not None:
        model.set_discrete_sample_impl(str(args.discrete_sample_impl))
    if args.discrete_init_mode is not None:
        model.set_discrete_init_mode(str(args.discrete_init_mode))
    model.eval()
    # Reset after construction and checkpoint loading so paired arms are not
    # affected by optional modules consuming random draws during initialization.
    seed_all(sampling_seed)
    print(f"Loaded {'EMA' if use_ema and has_ema else 'raw'} weights from checkpoint")
    print(f"Sample step mode: {model.sample_step_mode}")
    print(f"Discrete sample impl: {model.discrete_sample_impl}")
    print(f"Discrete init mode: {model.discrete_init_mode}")

    data_cfg = cfg.get("data", {}) or {}
    density_kwargs = {
        "axis_order": str(data_cfg.get("density_axis_order", "dhw")),
        "normalize": bool(data_cfg.get("normalize_density", True)),
        "norm_mode": str(data_cfg.get("density_norm_mode", "sample_max")),
        "global_scale": float(data_cfg.get("density_global_scale", 2.3)),
    }
    input_representation = str(data_cfg.get("input_representation", "cctbx"))

    items = triplets_from_list(
        list_path=str(args.list),
        sdf_name=str(args.sdf_name),
        cctbx_name=str(args.cctbx_name),
        list_format=str(args.list_format),
        path_prefix=(str(args.path_prefix) if str(args.path_prefix).strip() else None),
    )
    if not items:
        raise RuntimeError("No valid test samples found in list.")
    item_start = max(int(args.item_start), 0)
    items = items[item_start:]
    if args.max_items is not None:
        items = items[: int(args.max_items)]
    if not items:
        raise RuntimeError("No test samples remain after applying item-start/max-items.")

    ensure_dir(args.out)
    sdf_dir = os.path.join(args.out, "sdf")
    ensure_dir(sdf_dir)
    sdf_abs_dir = os.path.join(args.out, "sdf_abs")
    if args.grid_coords:
        ensure_dir(sdf_abs_dir)
    summary_path = os.path.join(args.out, "summary.jsonl")
    metrics_path = os.path.join(args.out, "metrics.json")
    grid_coords = _load_grid_coords(args.grid_coords) if args.grid_coords else None

    rdkit_libs = None
    train_smiles = None
    raw_rdkit_aggregate = None
    repaired_rdkit_aggregate = None
    if args.rdkit_metrics:
        rdkit_libs = _load_rdkit()
        raw_rdkit_aggregate = _init_rdkit_aggregate()
        repaired_rdkit_aggregate = _init_rdkit_aggregate()
        if args.compute_novelty:
            train_smiles_list = args.train_smiles_list
            if not train_smiles_list:
                ap.error("Novelty evaluation requires --train-smiles-list")
            cache_path = args.train_smiles_cache or os.path.join(args.out, "train_smiles_cache.pt")
            print(f"Loading train smiles for novelty from {train_smiles_list}")
            train_smiles = _load_train_smiles_for_novelty(
                train_list=str(train_smiles_list),
                cache_path=str(cache_path),
            )
            print(f"Loaded {len(train_smiles)} train smiles for novelty comparison")

    batch_items = max(int(args.batch_items), 1)
    num_mols_per_item = max(int(args.num_mols_per_item), 1)
    raw_density_scores_all: list[float] = []
    repaired_density_scores_all: list[float] = []
    raw_density_best_all: list[float] = []
    repaired_density_best_all: list[float] = []
    sdf_raw_dir = os.path.join(args.out, "sdf_raw")
    if not bool(args.no_repair):
        ensure_dir(sdf_raw_dir)
    with open(summary_path, "w") as summary_file:
        for start_idx in tqdm(range(0, len(items), batch_items), desc="Test Generate", dynamic_ncols=True):
            # A fixed seed per global pocket index makes shard boundaries
            # irrelevant and keeps paired arms on the same random schedule.
            global_item_index = item_start + start_idx
            seed_all(sampling_seed + 1_000_003 * global_item_index)
            chunk = items[start_idx : start_idx + batch_items]
            chunk_meta = []
            cond_cctbx = []
            atom_counts_list = []

            for item in chunk:
                loaded_item = _load_triplet(
                    item,
                    prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
                    normalize_density=bool(data_cfg.get("normalize_density", True)),
                    density_axis_order=density_kwargs["axis_order"],
                    density_norm_mode=density_kwargs["norm_mode"],
                    density_global_scale=density_kwargs["global_scale"],
                    input_representation=input_representation,
                )
                cctbx = loaded_item.cctbx.to(device)
                protein_cctbx = load_density_volume(item.protein_cctbx_path, **density_kwargs).to(device) if item.protein_cctbx_path else None
                sample_id = _sample_id_from_sdf_path(item.sdf_path)

                gt_h = loaded_item.h
                gt_atom_count = int(gt_h.numel())
                atom_count_info = None
                if args.use_gt_atom_count:
                    selected_n = gt_atom_count
                else:
                    selected_n, atom_count_info = _select_atom_count(
                        model=model,
                        cctbx=cctbx,
                        protein_cctbx=protein_cctbx,
                        enable_protein_condition=False,
                        args=args,
                    )

                chunk_meta.append(
                    {
                        "item": item,
                        "sample_id": sample_id,
                        "gt_atom_count": gt_atom_count,
                        "selected_n": int(selected_n),
                        "atom_count_info": atom_count_info,
                        "cctbx": cctbx,
                    }
                )
                for _ in range(num_mols_per_item):
                    cond_cctbx.append(cctbx)
                    atom_counts_list.append(int(selected_n))

            cctbx_batch = torch.cat(cond_cctbx, dim=0)
            atom_counts = torch.tensor(atom_counts_list, dtype=torch.long, device=device)
            out = sample_in_ten_molecule_chunks(model,
                atom_counts=atom_counts,
                cctbx=cctbx_batch,
                protein_cctbx=None,
                enable_protein_condition=False,
                steps=args.steps,
                project_center=not bool(args.no_project_center),
                max_radius=args.max_radius,
                guidance_scale=float(args.guidance_scale),
                edge_distance_prior_strength=float(args.edge_distance_prior_strength),
                step_schedule=str(args.step_schedule),
                stepwise_repair=args.stepwise_repair,
                stepwise_repair_max_ring_size=int(args.repair_max_ring_size),
                stepwise_repair_start_t=int(args.stepwise_repair_start_t),
                stepwise_repair_every=int(args.stepwise_repair_every),
                stepwise_repair_late_threshold_t=int(args.stepwise_repair_late_threshold_t),
                stepwise_repair_late_every=int(args.stepwise_repair_late_every),
                pocket_guidance=bool(args.pocket_guidance),
                pocket_guidance_start_t=int(args.pocket_guidance_start_t),
                pocket_clash_strength=float(args.pocket_clash_strength),
                pocket_contact_strength=float(args.pocket_contact_strength),
                pocket_boundary_strength=float(args.pocket_boundary_strength),
            )
            sample_split_raw = _split_samples(
                x=out["x"],
                h=out["h"],
                edge_index=out["edge_index"],
                edge_type=out["edge_type"],
                ptr=out["ptr"],
            )
            raw_sample_scores = _score_generated_batch_by_density(
                cctbx=cctbx_batch,
                x=out["x"],
                ptr=out["ptr"],
                grid_extent=float(model.grid_extent),
            )
            repaired_out = None
            if not bool(args.no_repair):
                repaired_out = repair_generated_batch(
                    x=out["x"],
                    h=out["h"],
                    edge_index=out["edge_index"],
                    edge_type=out["edge_type"],
                    ptr=out["ptr"],
                    edge_probs=out.get("edge_probs"),
                    sample_proj_steps=1,
                    sample_proj_strength=0.15,
                    min_distance_scale=float(model.min_distance_scale),
                    max_ring_size=int(args.repair_max_ring_size),
                )
            final_out = repaired_out if repaired_out is not None else out
            sample_split_repaired = _split_samples(
                x=final_out["x"],
                h=final_out["h"],
                edge_index=final_out["edge_index"],
                edge_type=final_out["edge_type"],
                ptr=final_out["ptr"],
            )
            repaired_sample_scores = _score_generated_batch_by_density(
                cctbx=cctbx_batch,
                x=final_out["x"],
                ptr=final_out["ptr"],
                grid_extent=float(model.grid_extent),
            )

            for local_idx, meta in enumerate(chunk_meta):
                start = local_idx * num_mols_per_item
                end = start + num_mols_per_item
                raw_item_samples = sample_split_raw[start:end]
                raw_item_scores = raw_sample_scores[start:end]
                repaired_item_samples = sample_split_repaired[start:end]
                repaired_item_scores = repaired_sample_scores[start:end]
                raw_density_scores_all.extend(raw_item_scores)
                repaired_density_scores_all.extend(repaired_item_scores)
                if raw_item_scores:
                    raw_density_best_all.append(max(raw_item_scores))
                if repaired_item_scores:
                    repaired_density_best_all.append(max(repaired_item_scores))

                stacked = _stack_samples(repaired_item_samples)
                sdf_path = os.path.join(sdf_dir, f"{meta['sample_id']}.sdf")
                _write_sdf_from_samples(
                    path=sdf_path,
                    x=stacked["x"],
                    h=stacked["h"],
                    edge_index=stacked["edge_index"],
                    edge_type=stacked["edge_type"],
                    ptr=stacked["ptr"],
                    name_prefix=meta["sample_id"],
                )
                sdf_with_gt_first_path = os.path.join(sdf_dir, f"{meta['sample_id']}_with_gt_first.sdf")
                _write_combined_sdf_with_gt_first(
                    gt_sdf_path=meta["item"].sdf_path,
                    generated_sdf_path=sdf_path,
                    out_path=sdf_with_gt_first_path,
                )
                raw_sdf_path = None
                if not bool(args.no_repair):
                    raw_stacked = _stack_samples(raw_item_samples)
                    raw_sdf_path = os.path.join(sdf_raw_dir, f"{meta['sample_id']}.sdf")
                    _write_sdf_from_samples(
                        path=raw_sdf_path,
                        x=raw_stacked["x"],
                        h=raw_stacked["h"],
                        edge_index=raw_stacked["edge_index"],
                        edge_type=raw_stacked["edge_type"],
                        ptr=raw_stacked["ptr"],
                        name_prefix=f"{meta['sample_id']}_raw",
                    )
                abs_sdf_path = None
                abs_sdf_with_gt_first_path = None
                if grid_coords is not None:
                    centered_density_com = compute_density_center(volume=meta["cctbx"], grid_extent=float(model.grid_extent))[0]
                    absolute_density_com = _compute_absolute_density_center(cctbx=meta["cctbx"], grid_coords=grid_coords)
                    shift = (absolute_density_com - centered_density_com).detach().cpu().to(dtype=stacked["x"].dtype)
                    abs_sdf_path = os.path.join(sdf_abs_dir, f"{meta['sample_id']}.sdf")
                    _write_sdf_from_samples(
                        path=abs_sdf_path,
                        x=stacked["x"] + shift.unsqueeze(0),
                        h=stacked["h"],
                        edge_index=stacked["edge_index"],
                        edge_type=stacked["edge_type"],
                        ptr=stacked["ptr"],
                        name_prefix=meta["sample_id"],
                    )
                    abs_sdf_with_gt_first_path = os.path.join(sdf_abs_dir, f"{meta['sample_id']}_with_gt_first.sdf")
                    _write_combined_sdf_with_gt_first(
                        gt_sdf_path=meta["item"].sdf_path,
                        generated_sdf_path=abs_sdf_path,
                        out_path=abs_sdf_with_gt_first_path,
                    )

                raw_rdkit_metrics_per_sample = None
                repaired_rdkit_metrics_per_sample = None
                if args.rdkit_metrics and rdkit_libs is not None:
                    raw_rdkit_metrics_per_sample, _ = _compute_rdkit_metrics(
                        generated_samples=raw_item_samples,
                        train_smiles=None,
                        rdkit_libs=rdkit_libs,
                        diversity_pairs=int(args.diversity_pairs),
                    )
                    _update_rdkit_aggregate(raw_rdkit_aggregate, raw_rdkit_metrics_per_sample)
                    repaired_rdkit_metrics_per_sample, _ = _compute_rdkit_metrics(
                        generated_samples=repaired_item_samples,
                        train_smiles=None,
                        rdkit_libs=rdkit_libs,
                        diversity_pairs=int(args.diversity_pairs),
                    )
                    _update_rdkit_aggregate(repaired_rdkit_aggregate, repaired_rdkit_metrics_per_sample)

                record = {
                    "sample_id": meta["sample_id"],
                    "sdf_path": meta["item"].sdf_path,
                    "cctbx_path": meta["item"].cctbx_path,
                    "generated_sdf": sdf_path,
                    "generated_sdf_with_gt_first": sdf_with_gt_first_path,
                    "generated_sdf_raw": raw_sdf_path,
                    "generated_sdf_abs": abs_sdf_path,
                    "generated_sdf_abs_with_gt_first": abs_sdf_with_gt_first_path,
                    "gt_atom_count": meta["gt_atom_count"],
                    "selected_atom_count": meta["selected_n"],
                    "density_scores": repaired_item_scores,
                    "raw_density_scores": raw_item_scores,
                    "repaired_density_scores": repaired_item_scores,
                    "used_ema": bool(use_ema and has_ema),
                }
                if meta["atom_count_info"] is not None:
                    record["atom_count_prediction"] = {
                        "selected_n": meta["atom_count_info"]["selected_n"],
                        "candidates": meta["atom_count_info"]["candidates"],
                        "candidate_probs": meta["atom_count_info"].get("candidate_probs"),
                        "candidate_scores": meta["atom_count_info"]["candidate_scores"],
                    }
                if raw_rdkit_metrics_per_sample is not None:
                    record["raw_rdkit_metrics"] = raw_rdkit_metrics_per_sample
                if repaired_rdkit_metrics_per_sample is not None:
                    record["repaired_rdkit_metrics"] = repaired_rdkit_metrics_per_sample
                summary_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    overall_metrics = {
        "num_items": len(items),
        "num_mols_per_item": int(args.num_mols_per_item),
        "predict_atom_count": bool(args.predict_atom_count),
        "use_gt_atom_count": bool(args.use_gt_atom_count),
        "guidance_scale": float(args.guidance_scale),
        "used_ema": bool(use_ema and has_ema),
        "repair_enabled": not bool(args.no_repair),
    }
    if raw_density_scores_all:
        overall_metrics["raw_density_mean"] = float(sum(raw_density_scores_all) / len(raw_density_scores_all))
        overall_metrics["raw_density_best_mean"] = float(sum(raw_density_best_all) / len(raw_density_best_all)) if raw_density_best_all else None
    if repaired_density_scores_all:
        overall_metrics["repaired_density_mean"] = float(sum(repaired_density_scores_all) / len(repaired_density_scores_all))
        overall_metrics["repaired_density_best_mean"] = float(sum(repaired_density_best_all) / len(repaired_density_best_all)) if repaired_density_best_all else None
        overall_metrics["density_mean"] = overall_metrics["repaired_density_mean"]
        overall_metrics["density_best_mean"] = overall_metrics["repaired_density_best_mean"]

    if args.rdkit_metrics and rdkit_libs is not None and raw_rdkit_aggregate is not None and repaired_rdkit_aggregate is not None:
        raw_rdkit_metrics = _finalize_rdkit_aggregate(
            aggregate=raw_rdkit_aggregate,
            train_smiles=train_smiles,
            rdkit_libs=rdkit_libs,
            diversity_pairs=int(args.diversity_pairs),
        )
        repaired_rdkit_metrics = _finalize_rdkit_aggregate(
            aggregate=repaired_rdkit_aggregate,
            train_smiles=train_smiles,
            rdkit_libs=rdkit_libs,
            diversity_pairs=int(args.diversity_pairs),
        )
        overall_metrics.update(repaired_rdkit_metrics)
        overall_metrics.update({f"raw_{k}": v for k, v in raw_rdkit_metrics.items()})
        overall_metrics.update({f"repaired_{k}": v for k, v in repaired_rdkit_metrics.items()})
    with open(metrics_path, "w") as f:
        json.dump(overall_metrics, f, ensure_ascii=False, indent=2)

    print(f"Wrote test generation summary to {summary_path}")
    print(f"Wrote aggregate metrics to {metrics_path}")



def sample_in_ten_molecule_chunks(model, *, atom_counts, cctbx, **kwargs):
    """Retain the archived sampling settings while bounding the batch size."""
    groups = {key: [] for key in ("x", "h", "edge_index", "edge_type", "ptr")}
    offset = 0
    for start in range(0, len(atom_counts), 10):
        window = slice(start, start + 10)
        block = model.sample(atom_counts=atom_counts[window], cctbx=cctbx[window], **kwargs)
        for key in ("x", "h", "edge_type"):
            groups[key].append(block[key])
        groups["edge_index"].append(block["edge_index"] + offset)
        groups["ptr"].append(block["ptr"][1:] + offset)
        offset += len(block["h"])
    result = {key: torch.cat(values, dim=1 if key == "edge_index" else 0) for key, values in groups.items()}
    result["ptr"] = torch.cat((result["ptr"].new_zeros(1), result["ptr"]))
    return result


if __name__ == "__main__":
    main()
