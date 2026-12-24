from __future__ import annotations

import argparse
import copy
from collections import deque
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm

try:
    import yaml
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyYAML is required to run training.") from e

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edmodel2e.data import DensityListDataset, DensityTripletDataset, build_filtered_line_offsets, collate_with_adj  # noqa: E402
from edmodel2e.density_augmentation import augment_log1p_ligand_density  # noqa: E402
from edmodel2e.io import scan_triplets  # noqa: E402
from edmodel2e.count_selection import select_best_atom_count  # noqa: E402
from edmodel2e.models.hybrid import HybridEDDiffusion  # noqa: E402
from edmodel2e.postprocess import repair_generated_batch  # noqa: E402
from edmodel2e.utils import ensure_dir, flatten_dict, seed_all  # noqa: E402


ATOM_SYMBOLS = ["C", "N", "O", "F", "P", "S", "Cl", "Br"]


class _TrainStepForward(torch.nn.Module):
    """Expose the model's custom train step through DDP's forward hook."""

    def __init__(self, model: HybridEDDiffusion) -> None:
        super().__init__()
        self.model = model

    def forward(self, *, batch, **kwargs):
        return self.model.forward_train_step(batch=batch, **kwargs)


def _format_duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _extract_swanlab_state(sw_run) -> dict[str, Any] | None:
    if sw_run is None:
        return None
    run_id = getattr(sw_run, "id", None)
    if run_id is None:
        return None
    return {"id": run_id}


def _maybe_init_swanlab(
    *,
    enabled: bool,
    cfg: dict[str, Any],
    out_dir: str,
    resume_ckpt_state: dict[str, Any] | None = None,
    resume: bool = False,
):
    if not enabled:
        return None
    try:
        import swanlab  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("SwanLab is enabled but not installed.") from e

    swan_kwargs: dict[str, Any] = {
        "project": str(cfg.get("project", "edmodel3")),
        "experiment_name": str(cfg.get("exp_name", "debug")),
        "config": flatten_dict(cfg),
        "logdir": os.path.join(out_dir, "swanlab"),
    }

    if resume and resume_ckpt_state is not None:
        sw_meta = resume_ckpt_state.get("swanlab", {}) if isinstance(resume_ckpt_state.get("swanlab", {}), dict) else {}
        run_id = sw_meta.get("id", None)
        if not run_id:
            swanlab_dir = os.path.join(out_dir, "swanlab")
            if os.path.isdir(swanlab_dir):
                run_dirs = [d for d in os.listdir(swanlab_dir) if d.startswith("run-")]
                if run_dirs:
                    run_dirs.sort()
                    latest_run = run_dirs[-1]
                    parts = latest_run.split("-")
                    if len(parts) >= 3:
                        run_id = parts[-1]
                        print(f"[SwanLab] Found previous run id from directory: {run_id}")
        if run_id:
            swan_kwargs["id"] = run_id
            swan_kwargs["resume"] = True

    return swanlab.init(**swan_kwargs)


def _batch_to_device(batch, device: torch.device):
    batch = batch.to(device)
    batch.adj = [adj.to(device) for adj in batch.adj]
    return batch


def _zero_ligand_density_in_batch(batch):
    batch.cctbx = torch.zeros_like(batch.cctbx)
    return batch


def _sample_id_from_sdf_path(path: str) -> str:
    sdf_path = Path(path)
    if sdf_path.name == "ligand.sdf" and len(sdf_path.parents) >= 3:
        return f"{sdf_path.parents[2].name}_{sdf_path.parents[1].name}"
    if sdf_path.name == "ligand.sdf" and len(sdf_path.parents) >= 2:
        return sdf_path.parents[1].name
    return sdf_path.stem


def _split_sequence(seq, *, val_size: int, seed: int):
    total = len(seq)
    if total <= 1:
        raise RuntimeError("Need at least 2 samples to create train/validation split.")
    val_size = int(val_size)
    if val_size <= 0:
        raise ValueError(f"val_size must be > 0, got {val_size}")
    if val_size >= total:
        raise ValueError(f"val_size={val_size} must be smaller than total samples={total}")

    rng = random.Random(int(seed))
    val_indices = set(rng.sample(range(total), val_size))
    train_seq = []
    val_seq = []
    for idx, item in enumerate(seq):
        if idx in val_indices:
            val_seq.append(item)
        else:
            train_seq.append(item)
    return train_seq, val_seq


def _make_loader(
    *,
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    sampler=None,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle) if sampler is None else False,
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=True,
        collate_fn=collate_with_adj,
        drop_last=bool(drop_last),
    )


def _build_loaders(
    cfg: dict[str, Any],
    seed: int,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, DataLoader, int, int]:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    global_batch_size = int(train_cfg.get("batch_size", 32))
    if global_batch_size % int(world_size) != 0:
        raise ValueError(
            f"train.batch_size is the global batch size and must be divisible by world_size; "
            f"got {global_batch_size} and {world_size}."
        )
    batch_size = global_batch_size // int(world_size)
    num_workers = int(data_cfg.get("num_workers", 4))
    val_split_size = int(train_cfg.get("val_split_size", 20000))

    train_list = data_cfg.get("train_list")
    val_list = data_cfg.get("val_list")
    list_format = str(data_cfg.get("list_format", "dir"))
    density_kwargs = {
        "density_axis_order": str(data_cfg.get("density_axis_order", "dhw")),
        "density_norm_mode": str(data_cfg.get("density_norm_mode", "sample_max")),
        "density_global_scale": float(data_cfg.get("density_global_scale", 2.3)),
        "input_representation": str(data_cfg.get("input_representation", "cctbx")),
    }
    if train_list:
        path_prefix = str(data_cfg.get("path_prefix")) if list_format == "dir" and data_cfg.get("path_prefix") else None
        train_offsets = build_filtered_line_offsets(
            list_path=str(train_list),
            path_prefix=path_prefix,
        )
        if not train_offsets:
            raise RuntimeError("No valid training samples were found.")
        if val_list:
            val_offsets = build_filtered_line_offsets(
                list_path=str(val_list),
                path_prefix=path_prefix,
            )
            if not val_offsets:
                raise RuntimeError("No valid validation samples were found.")
            train_dataset = DensityListDataset(
                list_path=str(train_list),
                offsets=train_offsets,
                sdf_name=str(data_cfg.get("sdf_name", "structures/ligand.sdf")),
                cctbx_name=str(data_cfg.get("cctbx_name", "ed_arrays/cctbx_ED.npy")),
                list_format=list_format,
                seed=seed,
                prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
                normalize_density=bool(data_cfg.get("normalize_density", True)),
                **density_kwargs,
            )
            val_dataset = DensityListDataset(
                list_path=str(val_list),
                offsets=val_offsets,
                sdf_name=str(data_cfg.get("sdf_name", "structures/ligand.sdf")),
                cctbx_name=str(data_cfg.get("cctbx_name", "ed_arrays/cctbx_ED.npy")),
                list_format=list_format,
                seed=seed + 1,
                prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
                normalize_density=bool(data_cfg.get("normalize_density", True)),
                **density_kwargs,
            )
            num_train_items = len(train_offsets)
            num_val_items = len(val_offsets)
        else:
            train_offsets, val_offsets = _split_sequence(train_offsets, val_size=val_split_size, seed=seed)
            train_dataset = DensityListDataset(
                list_path=str(train_list),
                offsets=train_offsets,
                sdf_name=str(data_cfg.get("sdf_name", "structures/ligand.sdf")),
                cctbx_name=str(data_cfg.get("cctbx_name", "ed_arrays/cctbx_ED.npy")),
                list_format=list_format,
                seed=seed,
                prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
                normalize_density=bool(data_cfg.get("normalize_density", True)),
                **density_kwargs,
            )
            val_dataset = DensityListDataset(
                list_path=str(train_list),
                offsets=val_offsets,
                sdf_name=str(data_cfg.get("sdf_name", "structures/ligand.sdf")),
                cctbx_name=str(data_cfg.get("cctbx_name", "ed_arrays/cctbx_ED.npy")),
                list_format=list_format,
                seed=seed + 1,
                prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
                normalize_density=bool(data_cfg.get("normalize_density", True)),
                **density_kwargs,
            )
            num_train_items = len(train_offsets)
            num_val_items = len(val_offsets)
    else:
        data_root = data_cfg.get("data_root")
        if not data_root:
            raise RuntimeError("Either data.train_list or data.data_root must be provided.")
        items = scan_triplets(
            root_dir=str(data_root),
            sdf_name=str(data_cfg.get("sdf_name", "structures/ligand.sdf")),
            cctbx_name=str(data_cfg.get("cctbx_name", "ed_arrays/cctbx_ED.npy")),
            protein_cctbx_name=(str(data_cfg.get("protein_cctbx_name")) if data_cfg.get("protein_cctbx_name") else None),
        )
        if not items:
            raise RuntimeError("No valid training samples were found.")
        train_items, val_items = _split_sequence(items, val_size=val_split_size, seed=seed)
        train_dataset = DensityTripletDataset(
            train_items,
            seed=seed,
            prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
            normalize_density=bool(data_cfg.get("normalize_density", True)),
            **density_kwargs,
        )
        val_dataset = DensityTripletDataset(
            val_items,
            seed=seed + 1,
            prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
            normalize_density=bool(data_cfg.get("normalize_density", True)),
            **density_kwargs,
        )
        num_train_items = len(train_items)
        num_val_items = len(val_items)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=int(world_size),
            rank=int(rank),
            shuffle=True,
            seed=int(seed),
            drop_last=True,
        )
        if int(world_size) > 1
        else None
    )
    train_loader = _make_loader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        sampler=train_sampler,
        drop_last=int(world_size) > 1,
    )
    val_loader = _make_loader(
        dataset=val_dataset,
        batch_size=global_batch_size,
        num_workers=num_workers,
        shuffle=False,
    )
    return train_loader, val_loader, num_train_items, num_val_items


def _build_model(cfg: dict[str, Any]) -> HybridEDDiffusion:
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


def _build_ema_model(model: HybridEDDiffusion) -> HybridEDDiffusion:
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    return ema_model


@torch.no_grad()
def _update_ema_model(*, ema_model: HybridEDDiffusion, model: HybridEDDiffusion, decay: float) -> None:
    ema_state = ema_model.state_dict()
    model_state = model.state_dict()
    for key, ema_value in ema_state.items():
        model_value = model_state[key].detach()
        if ema_value.is_floating_point():
            ema_value.mul_(float(decay)).add_(model_value, alpha=1.0 - float(decay))
        else:
            ema_value.copy_(model_value)


def _save_checkpoint(
    *,
    path: str,
    model: HybridEDDiffusion,
    ema_model: HybridEDDiffusion | None,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, Any],
    best_val_loss: float | None = None,
    ema_decay: float | None = None,
    swanlab_state: dict[str, Any] | None = None,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "model_ema": (ema_model.state_dict() if ema_model is not None else None),
            "opt": optimizer.state_dict(),
            "epoch": int(epoch),
            "config": config,
            "best_val_loss": best_val_loss,
            "ema_decay": ema_decay,
            "swanlab": swanlab_state,
        },
        path,
    )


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
    for graph_idx, _ in enumerate(atom_counts):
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


def _dataset_triplet_for_index(dataset, idx: int):
    if hasattr(dataset, "_triplet_from_offset"):
        return dataset._triplet_from_offset(int(idx))
    if hasattr(dataset, "items"):
        return dataset.items[int(idx)]
    return None


@torch.no_grad()
def _score_generated_batch_by_density(
    *,
    cctbx: torch.Tensor,
    x: torch.Tensor,
    ptr: torch.Tensor,
    grid_extent: float,
) -> list[float]:
    from edmodel2e.models.density import sample_volume_at_points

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


@torch.no_grad()
def _score_gt_density(
    *,
    cctbx: torch.Tensor,
    x_gt: torch.Tensor,
    grid_extent: float,
) -> float:
    from edmodel2e.models.density import sample_volume_at_points

    batch = torch.zeros((x_gt.size(0),), device=x_gt.device, dtype=torch.long)
    sampled = sample_volume_at_points(
        volume=cctbx,
        points_xyz=x_gt,
        batch=batch,
        grid_extent=grid_extent,
    )
    return float(sampled.mean().item())


@torch.no_grad()
def _select_atom_count_for_sampling(
    *,
    model: HybridEDDiffusion,
    cctbx: torch.Tensor,
    protein_cctbx: torch.Tensor | None,
    protein_atom_pos: torch.Tensor | None = None,
    protein_atom_type: torch.Tensor | None = None,
    enable_protein_condition: bool,
    use_gt_atom_count: bool,
    gt_atom_count: int,
    atom_count_mode: str,
    atom_count_temperature: float,
    atom_count_topk: int,
    atom_count_candidate_samples: int,
    atom_count_min: int | None,
    atom_count_max: int | None,
    steps: int | None,
    project_center: bool,
    max_radius: float | None,
    guidance_scale: float,
    pocket_guidance: bool = False,
    pocket_guidance_start_t: int = 300,
    pocket_clash_strength: float = 0.0,
    pocket_contact_strength: float = 0.0,
    pocket_boundary_strength: float = 0.0,
    clashsafe_guidance: bool = False,
    clashsafe_ligand_strength: float = 0.0,
    clashsafe_clash_strength: float = 0.0,
    clashsafe_boundary_strength: float = 0.0,
    clashsafe_anchor_strength: float = 0.0,
    clashsafe_max_step: float = 0.15,
    clashsafe_tail_density_threshold: float = 0.20,
    atom_clash_projection: bool = False,
    atom_clash_strength: float = 0.0,
    atom_clash_max_step: float = 0.15,
    atom_clash_margin: float = 0.25,
) -> tuple[int, dict | None]:
    if use_gt_atom_count:
        return int(gt_atom_count), None

    topk = max(1, int(atom_count_topk))
    if topk > 1 or atom_count_mode == "argmax":
        payload = select_best_atom_count(
            model,
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            protein_atom_pos=protein_atom_pos,
            protein_atom_type=protein_atom_type,
            enable_protein_condition=enable_protein_condition,
            topk=topk,
            candidate_samples=max(int(atom_count_candidate_samples), 1),
            steps=steps,
            project_center=project_center,
            max_radius=max_radius,
            guidance_scale=guidance_scale,
            temperature=float(atom_count_temperature),
            atom_count_min=atom_count_min,
            atom_count_max=atom_count_max,
            repair_max_ring_size=7,
            score_volume=cctbx,
            pocket_guidance=bool(pocket_guidance),
            pocket_guidance_start_t=int(pocket_guidance_start_t),
            pocket_clash_strength=float(pocket_clash_strength),
            pocket_contact_strength=float(pocket_contact_strength),
            pocket_boundary_strength=float(pocket_boundary_strength),
            clashsafe_guidance=bool(clashsafe_guidance),
            clashsafe_ligand_strength=float(clashsafe_ligand_strength),
            clashsafe_clash_strength=float(clashsafe_clash_strength),
            clashsafe_boundary_strength=float(clashsafe_boundary_strength),
            clashsafe_anchor_strength=float(clashsafe_anchor_strength),
            clashsafe_max_step=float(clashsafe_max_step),
            clashsafe_tail_density_threshold=float(clashsafe_tail_density_threshold),
            atom_clash_projection=bool(atom_clash_projection),
            atom_clash_strength=float(atom_clash_strength),
            atom_clash_max_step=float(atom_clash_max_step),
            atom_clash_margin=float(atom_clash_margin),
        )
        return int(payload["selected_n"]), payload
    else:
        logits, probs = model.predict_atom_count_distribution(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            num_graphs=1,
            temperature=float(atom_count_temperature),
        )
        sampled_n = model.predict_atom_counts(
            cctbx=cctbx,
            protein_cctbx=protein_cctbx,
            enable_protein_condition=enable_protein_condition,
            num_graphs=1,
            mode="sample",
            temperature=float(atom_count_temperature),
        )[0].item()
        selected_n = int(sampled_n)
        selected_idx = max(min(selected_n - model.size_min_n, probs.size(-1) - 1), 0)
        payload = {
            "selected_n": int(selected_n),
            "candidates": [(int(selected_n), float(probs[0, selected_idx].item()))],
            "candidate_probs": [float(probs[0, selected_idx].item())],
            "candidate_scores": [],
        }
        return int(selected_n), payload


@torch.no_grad()
def _run_validation(
    *,
    model: HybridEDDiffusion,
    loader: DataLoader,
    device: torch.device,
    w_pos: float,
    w_node: float,
    w_edge: float,
    w_edge_dist: float,
    w_min_dist: float,
    w_valence: float,
    w_bond_budget: float,
    w_size: float,
    w_pocket_clash: float,
    w_pocket_contact: float,
    w_pocket_boundary: float,
    w_atom_protein_clash: float,
    w_tail_atom_protein_clash: float,
    pocket_clash_tolerance: float,
    pocket_contact_target: float,
    pocket_contact_top_fraction: float,
    atom_protein_clash_margin: float,
    tail_clash_density_threshold: float,
    tail_clash_density_gamma: float,
    tail_clash_margin: float,
    edge_focal_alpha: list[float] | None,
    edge_focal_gamma: float,
    enable_protein_condition: bool,
    zero_ligand_density: bool,
    disc_mode: str,
    disc_w_min: float,
    disc_w_max: float,
    count_topk: int,
    epoch: int,
    epochs: int,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    pos_sum = 0.0
    node_sum = 0.0
    edge_sum = 0.0
    edge_dist_sum = 0.0
    min_dist_sum = 0.0
    valence_sum = 0.0
    bond_budget_sum = 0.0
    pocket_clash_sum = 0.0
    pocket_contact_sum = 0.0
    pocket_boundary_sum = 0.0
    atom_protein_clash_sum = 0.0
    tail_atom_protein_clash_sum = 0.0
    size_sum = 0.0
    size_active_sum = 0.0
    count_abs_sum = 0.0
    count_acc_sum = 0.0
    count_topk_hit_sum = 0.0
    graph_total = 0
    steps = len(loader)
    val_start = time.time()

    progress = tqdm(
        loader,
        total=steps,
        desc=f"Val {epoch}/{epochs}",
        dynamic_ncols=True,
        leave=False,
    )
    for step, batch in enumerate(progress, start=1):
        batch = _batch_to_device(batch, device)
        if bool(zero_ligand_density):
            batch = _zero_ligand_density_in_batch(batch)
        out = model.forward_train_step(
            batch=batch,
            w_pos=w_pos,
            w_node=w_node,
            w_edge=w_edge,
            w_edge_dist=w_edge_dist,
            w_min_dist=w_min_dist,
            w_valence=w_valence,
            w_bond_budget=w_bond_budget,
            w_size=w_size,
            w_pocket_clash=w_pocket_clash,
            w_pocket_contact=w_pocket_contact,
            w_pocket_boundary=w_pocket_boundary,
            w_atom_protein_clash=w_atom_protein_clash,
            w_tail_atom_protein_clash=w_tail_atom_protein_clash,
            pocket_clash_tolerance=pocket_clash_tolerance,
            pocket_contact_target=pocket_contact_target,
            pocket_contact_top_fraction=pocket_contact_top_fraction,
            atom_protein_clash_margin=atom_protein_clash_margin,
            tail_clash_density_threshold=tail_clash_density_threshold,
            tail_clash_density_gamma=tail_clash_density_gamma,
            tail_clash_margin=tail_clash_margin,
            edge_focal_alpha=edge_focal_alpha,
            edge_focal_gamma=edge_focal_gamma,
            enable_protein_condition=enable_protein_condition,
            disc_time_weight_mode=disc_mode,
            disc_w_min=disc_w_min,
            disc_w_max=disc_w_max,
        )
        loss_sum += float(out["loss"].item())
        pos_sum += float(out["loss_pos"].item())
        node_sum += float(out["loss_node"].item())
        edge_sum += float(out["loss_edge"].item())
        edge_dist_sum += float(out["reg/edge_dist"].item())
        min_dist_sum += float(out["reg/min_dist"].item())
        valence_sum += float(out["reg/valence"].item())
        bond_budget_sum += float(out["reg/bond_budget"].item())
        pocket_clash_sum += float(out["reg/pocket_clash"].item())
        pocket_contact_sum += float(out["reg/pocket_contact"].item())
        pocket_boundary_sum += float(out["reg/pocket_boundary"].item())
        atom_protein_clash_sum += float(out["reg/atom_protein_clash"].item())
        tail_atom_protein_clash_sum += float(out["reg/tail_atom_protein_clash"].item())
        size_sum += float(out["loss_size"].item())
        size_active_sum += float(out["diag/size_loss_active"].item())
        counts = (batch.ptr[1:] - batch.ptr[:-1]).to(device=device, dtype=torch.long)
        logits, probs = model.predict_atom_count_distribution(
            cctbx=batch.cctbx,
            protein_cctbx=getattr(batch, "protein_cctbx", None),
            enable_protein_condition=enable_protein_condition,
            num_graphs=int(counts.numel()),
            temperature=1.0,
        )
        pred_counts = logits.argmax(dim=-1).to(dtype=torch.long) + model.size_min_n
        count_abs_sum += (pred_counts - counts).abs().sum().item()
        count_acc_sum += (pred_counts == counts).float().sum().item()
        topk = min(max(int(count_topk), 1), probs.size(-1))
        top_idx = torch.topk(probs, k=topk, dim=-1).indices.to(dtype=torch.long) + model.size_min_n
        count_topk_hit_sum += (top_idx == counts.unsqueeze(-1)).any(dim=-1).float().sum().item()
        graph_total += int(counts.numel())

        avg_loss = loss_sum / step
        avg_pos = pos_sum / step
        avg_node = node_sum / step
        avg_edge = edge_sum / step
        avg_edge_dist = edge_dist_sum / step
        avg_min_dist = min_dist_sum / step
        avg_valence = valence_sum / step
        avg_bond_budget = bond_budget_sum / step
        avg_pocket_clash = pocket_clash_sum / step
        avg_pocket_contact = pocket_contact_sum / step
        avg_pocket_boundary = pocket_boundary_sum / step
        avg_atom_protein_clash = atom_protein_clash_sum / step
        avg_tail_atom_protein_clash = tail_atom_protein_clash_sum / step
        avg_size = size_sum / step
        elapsed = time.time() - val_start
        eta = (elapsed / max(step, 1)) * max(steps - step, 0)
        progress.set_postfix(
            loss=f"{avg_loss:.4f}",
            pos=f"{avg_pos:.4f}",
            node=f"{avg_node:.4f}",
            edge=f"{avg_edge:.4f}",
            edist=f"{avg_edge_dist:.4f}",
            mind=f"{avg_min_dist:.4f}",
            val=f"{avg_valence:.4f}",
            bb=f"{avg_bond_budget:.4f}",
            pclash=f"{avg_pocket_clash:.4f}",
            pcont=f"{avg_pocket_contact:.4f}",
            pbound=f"{avg_pocket_boundary:.4f}",
            aclash=f"{avg_atom_protein_clash:.4f}",
            tclash=f"{avg_tail_atom_protein_clash:.4f}",
            size=f"{avg_size:.4f}",
            eta=_format_duration(eta),
        )
    progress.close()

    denom = max(steps, 1)
    return {
        "loss": loss_sum / denom,
        "loss_pos": pos_sum / denom,
        "loss_node": node_sum / denom,
        "loss_edge": edge_sum / denom,
        "edge_dist_loss": edge_dist_sum / denom,
        "min_dist_loss": min_dist_sum / denom,
        "valence_loss": valence_sum / denom,
        "bond_budget_loss": bond_budget_sum / denom,
        "pocket_clash_loss": pocket_clash_sum / denom,
        "pocket_contact_loss": pocket_contact_sum / denom,
        "pocket_boundary_loss": pocket_boundary_sum / denom,
        "atom_protein_clash_loss": atom_protein_clash_sum / denom,
        "tail_atom_protein_clash_loss": tail_atom_protein_clash_sum / denom,
        "loss_size": size_sum / denom,
        "size_loss_active": size_active_sum / denom,
        "count_mae": count_abs_sum / max(graph_total, 1),
        "count_acc": count_acc_sum / max(graph_total, 1),
        "count_topk_hit": count_topk_hit_sum / max(graph_total, 1),
        "time_s": time.time() - val_start,
    }


@torch.no_grad()
def _run_validation_sampling(
    *,
    model: HybridEDDiffusion,
    dataset,
    device: torch.device,
    enable_protein_condition: bool,
    zero_ligand_density: bool,
    num_items: int,
    num_mols_per_item: int,
    use_gt_atom_count: bool,
    atom_count_mode: str,
    atom_count_temperature: float,
    atom_count_topk: int,
    atom_count_candidate_samples: int,
    atom_count_min: int | None,
    atom_count_max: int | None,
    steps: int | None,
    project_center: bool,
    max_radius: float | None,
    guidance_scale: float,
    pocket_guidance: bool = False,
    pocket_guidance_start_t: int = 300,
    pocket_clash_strength: float = 0.0,
    pocket_contact_strength: float = 0.0,
    pocket_boundary_strength: float = 0.0,
    clashsafe_guidance: bool = False,
    clashsafe_ligand_strength: float = 0.0,
    clashsafe_clash_strength: float = 0.0,
    clashsafe_boundary_strength: float = 0.0,
    clashsafe_anchor_strength: float = 0.0,
    clashsafe_max_step: float = 0.15,
    clashsafe_tail_density_threshold: float = 0.20,
    atom_clash_projection: bool = False,
    atom_clash_strength: float = 0.0,
    atom_clash_max_step: float = 0.15,
    atom_clash_margin: float = 0.25,
    sample_step_mode: str | None = None,
    save_dir: str | None = None,
    save_raw: bool = True,
) -> dict[str, float]:
    model.eval()
    restore_sample_step_mode = None
    if sample_step_mode is not None:
        normalized_sample_step_mode = str(sample_step_mode).strip().lower()
        if normalized_sample_step_mode == "renoise":
            normalized_sample_step_mode = "renoise_clean"
        if normalized_sample_step_mode not in {"posterior", "renoise_clean"}:
            raise ValueError(
                "val_sample_step_mode must be one of: posterior, renoise_clean, renoise"
            )
        restore_sample_step_mode = model.sample_step_mode
        model.sample_step_mode = normalized_sample_step_mode
    total_items = min(int(num_items), len(dataset))
    try:
        if total_items <= 0:
            return {
                "density_mean": 0.0,
                "density_best": 0.0,
                "gt_density_mean": 0.0,
                "count_mae": 0.0,
                "count_topk_hit": 0.0,
            }

        density_mean_sum = 0.0
        density_best_sum = 0.0
        gt_density_sum = 0.0
        count_abs_sum = 0.0
        count_topk_hit_sum = 0.0
        summary_file = None
        sdf_dir = None
        sdf_raw_dir = None
        if save_dir is not None:
            ensure_dir(save_dir)
            sdf_dir = os.path.join(save_dir, "sdf")
            ensure_dir(sdf_dir)
            if bool(save_raw):
                sdf_raw_dir = os.path.join(save_dir, "sdf_raw")
                ensure_dir(sdf_raw_dir)
            summary_file = open(os.path.join(save_dir, "summary.jsonl"), "w")

        progress = tqdm(
            range(total_items),
            total=total_items,
            desc="Val Sample",
            dynamic_ncols=True,
            leave=False,
        )
        try:
            for idx in progress:
                item = dataset[idx]
                cctbx = item.cctbx.to(device)
                if bool(zero_ligand_density):
                    cctbx = torch.zeros_like(cctbx)
                protein_cctbx = getattr(item, "protein_cctbx", None)
                if protein_cctbx is not None:
                    protein_cctbx = protein_cctbx.to(device)
                protein_atom_pos = getattr(item, "protein_atom_pos", None)
                protein_atom_type = getattr(item, "protein_atom_type", None)
                if protein_atom_pos is not None:
                    protein_atom_pos = protein_atom_pos.to(device)
                if protein_atom_type is not None:
                    protein_atom_type = protein_atom_type.to(device)
                gt_atom_count = int(item.h.numel())
                selected_n, count_payload = _select_atom_count_for_sampling(
                    model=model,
                    cctbx=cctbx,
                    protein_cctbx=protein_cctbx,
                    protein_atom_pos=protein_atom_pos,
                    protein_atom_type=protein_atom_type,
                    enable_protein_condition=enable_protein_condition,
                    use_gt_atom_count=use_gt_atom_count,
                    gt_atom_count=gt_atom_count,
                    atom_count_mode=atom_count_mode,
                    atom_count_temperature=atom_count_temperature,
                    atom_count_topk=atom_count_topk,
                    atom_count_candidate_samples=atom_count_candidate_samples,
                    atom_count_min=atom_count_min,
                    atom_count_max=atom_count_max,
                    steps=steps,
                    project_center=project_center,
                    max_radius=max_radius,
                    guidance_scale=guidance_scale,
                    pocket_guidance=bool(pocket_guidance),
                    pocket_guidance_start_t=int(pocket_guidance_start_t),
                    pocket_clash_strength=float(pocket_clash_strength),
                    pocket_contact_strength=float(pocket_contact_strength),
                    pocket_boundary_strength=float(pocket_boundary_strength),
                    clashsafe_guidance=bool(clashsafe_guidance),
                    clashsafe_ligand_strength=float(clashsafe_ligand_strength),
                    clashsafe_clash_strength=float(clashsafe_clash_strength),
                    clashsafe_boundary_strength=float(clashsafe_boundary_strength),
                    clashsafe_anchor_strength=float(clashsafe_anchor_strength),
                    clashsafe_max_step=float(clashsafe_max_step),
                    clashsafe_tail_density_threshold=float(clashsafe_tail_density_threshold),
                    atom_clash_projection=bool(atom_clash_projection),
                    atom_clash_strength=float(atom_clash_strength),
                    atom_clash_max_step=float(atom_clash_max_step),
                    atom_clash_margin=float(atom_clash_margin),
                )
                atom_counts = torch.full(
                    (max(int(num_mols_per_item), 1),),
                    int(selected_n),
                    dtype=torch.long,
                    device=device,
                )
                out = model.sample(
                    atom_counts=atom_counts,
                    cctbx=cctbx,
                    protein_cctbx=protein_cctbx,
                    protein_atom_pos=protein_atom_pos,
                    protein_atom_type=protein_atom_type,
                    enable_protein_condition=enable_protein_condition,
                    steps=steps,
                    project_center=project_center,
                    max_radius=max_radius,
                    guidance_scale=guidance_scale,
                    pocket_guidance=bool(pocket_guidance),
                    pocket_guidance_start_t=int(pocket_guidance_start_t),
                    pocket_clash_strength=float(pocket_clash_strength),
                    pocket_contact_strength=float(pocket_contact_strength),
                    pocket_boundary_strength=float(pocket_boundary_strength),
                    clashsafe_guidance=bool(clashsafe_guidance),
                    clashsafe_ligand_strength=float(clashsafe_ligand_strength),
                    clashsafe_clash_strength=float(clashsafe_clash_strength),
                    clashsafe_boundary_strength=float(clashsafe_boundary_strength),
                    clashsafe_anchor_strength=float(clashsafe_anchor_strength),
                    clashsafe_max_step=float(clashsafe_max_step),
                    clashsafe_tail_density_threshold=float(clashsafe_tail_density_threshold),
                    atom_clash_projection=bool(atom_clash_projection),
                    atom_clash_strength=float(atom_clash_strength),
                    atom_clash_max_step=float(atom_clash_max_step),
                    atom_clash_margin=float(atom_clash_margin),
                )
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
                    max_ring_size=7,
                )
                scores = _score_generated_batch_by_density(
                    cctbx=cctbx,
                    x=out["x"],
                    ptr=out["ptr"],
                    grid_extent=float(model.grid_extent),
                )
                repaired_scores = _score_generated_batch_by_density(
                    cctbx=cctbx,
                    x=repaired_out["x"],
                    ptr=repaired_out["ptr"],
                    grid_extent=float(model.grid_extent),
                )
                density_mean = sum(scores) / max(len(scores), 1)
                density_best = max(scores) if scores else float("-inf")
                gt_density = _score_gt_density(
                    cctbx=cctbx,
                    x_gt=item.x.to(device),
                    grid_extent=float(model.grid_extent),
                )
                density_mean_sum += density_mean
                density_best_sum += density_best
                gt_density_sum += gt_density
                count_abs_sum += abs(int(selected_n) - gt_atom_count)
                if count_payload is not None:
                    candidates = count_payload["candidates"]
                    candidate_ns = [int(c[0]) if isinstance(c, (list, tuple)) else int(c) for c in candidates]
                    count_topk_hit_sum += 1.0 if gt_atom_count in candidate_ns else 0.0
                else:
                    count_topk_hit_sum += 1.0 if int(selected_n) == gt_atom_count else 0.0
                progress.set_postfix(
                    dens=f"{density_mean_sum / (idx + 1):.4f}",
                    gt=f"{gt_density_sum / (idx + 1):.4f}",
                    cmae=f"{count_abs_sum / (idx + 1):.3f}",
                )
                if summary_file is not None and sdf_dir is not None:
                    triplet = _dataset_triplet_for_index(dataset, idx)
                    if triplet is not None:
                        sample_id = _sample_id_from_sdf_path(triplet.sdf_path)
                    else:
                        sample_id = f"val_{idx:04d}"
                    raw_samples = _split_samples(
                        x=out["x"],
                        h=out["h"],
                        edge_index=out["edge_index"],
                        edge_type=out["edge_type"],
                        ptr=out["ptr"],
                    )
                    repaired_samples = _split_samples(
                        x=repaired_out["x"],
                        h=repaired_out["h"],
                        edge_index=repaired_out["edge_index"],
                        edge_type=repaired_out["edge_type"],
                        ptr=repaired_out["ptr"],
                    )
                    repaired_stacked = _stack_samples(repaired_samples)
                    _write_sdf_from_samples(
                        path=os.path.join(sdf_dir, f"{sample_id}.sdf"),
                        x=repaired_stacked["x"],
                        h=repaired_stacked["h"],
                        edge_index=repaired_stacked["edge_index"],
                        edge_type=repaired_stacked["edge_type"],
                        ptr=repaired_stacked["ptr"],
                        name_prefix=sample_id,
                    )
                    raw_sdf_path = None
                    if bool(save_raw) and sdf_raw_dir is not None:
                        raw_stacked = _stack_samples(raw_samples)
                        raw_sdf_path = os.path.join(sdf_raw_dir, f"{sample_id}.sdf")
                        _write_sdf_from_samples(
                            path=raw_sdf_path,
                            x=raw_stacked["x"],
                            h=raw_stacked["h"],
                            edge_index=raw_stacked["edge_index"],
                            edge_type=raw_stacked["edge_type"],
                            ptr=raw_stacked["ptr"],
                            name_prefix=f"{sample_id}_raw",
                        )
                    record = {
                        "sample_id": sample_id,
                        "sdf_path": (triplet.sdf_path if triplet is not None else None),
                        "cctbx_path": (triplet.cctbx_path if triplet is not None else None),
                        "generated_sdf": os.path.join(sdf_dir, f"{sample_id}.sdf"),
                        "generated_sdf_raw": raw_sdf_path,
                        "gt_atom_count": gt_atom_count,
                        "selected_atom_count": int(selected_n),
                        "raw_density_scores": scores,
                        "repaired_density_scores": repaired_scores,
                        "repair_summary": repaired_out.get("summary", {}),
                    }
                    if count_payload is not None:
                        record["atom_count_prediction"] = {
                            "selected_n": count_payload.get("selected_n"),
                            "candidates": count_payload.get("candidates"),
                            "candidate_probs": count_payload.get("candidate_probs"),
                            "candidate_scores": count_payload.get("candidate_scores"),
                        }
                    summary_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        finally:
            progress.close()
            if summary_file is not None:
                summary_file.close()

        denom = float(total_items)
        return {
            "density_mean": density_mean_sum / denom,
            "density_best": density_best_sum / denom,
            "gt_density_mean": gt_density_sum / denom,
            "count_mae": count_abs_sum / denom,
            "count_topk_hit": count_topk_hit_sum / denom,
        }
    finally:
        if restore_sample_step_mode is not None:
            model.sample_step_mode = restore_sample_step_mode


def run(
    *,
    config_path: str,
    out_root: str,
    resume_ckpt: str | None,
    enable_swanlab: bool,
    swanlab_resume: bool = True,
) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    is_main_process = rank == 0
    cfg.setdefault("runtime", {}).update(
        {
            "distributed": distributed,
            "world_size": world_size,
            "global_batch_size": int(cfg.get("train", {}).get("batch_size", 32)),
            "per_rank_batch_size": int(cfg.get("train", {}).get("batch_size", 32)) // world_size,
            "local_rank": local_rank,
            "rank": rank,
        }
    )
    requested_device = torch.device(cfg.get("device", "cuda:0"))
    if distributed and requested_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for distributed training but is unavailable.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend="nccl")
    elif distributed:
        device = requested_device
        dist.init_process_group(backend="gloo")
    else:
        device = requested_device

    seed_all(seed)

    loader, val_loader, num_train_items, num_val_items = _build_loaders(
        cfg,
        seed,
        rank=rank,
        world_size=world_size,
    )
    model = _build_model(cfg).to(device)
    ema_model = _build_ema_model(model).to(device)

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    trainable_keywords = train_cfg.get("trainable_param_keywords", None)
    if trainable_keywords:
        keywords = [str(v) for v in trainable_keywords]
        num_trainable = 0
        num_frozen = 0
        for name, param in model.named_parameters():
            is_trainable = any(keyword in name for keyword in keywords)
            param.requires_grad_(is_trainable)
            if is_trainable:
                num_trainable += int(param.numel())
            else:
                num_frozen += int(param.numel())
        if is_main_process:
            print(f"Trainable parameter filter active | keywords={keywords} | trainable={num_trainable} | frozen={num_frozen}")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    out_dir = os.path.join(out_root, str(cfg.get("exp_name", "debug")))
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    ensure_dir(ckpt_dir)

    start_epoch = 1
    best_val_loss = float("inf")
    ema_decay = float(model_cfg.get("ema_decay", 0.999))
    resume_state = None
    if resume_ckpt:
        resume_state = torch.load(resume_ckpt, map_location="cpu")
        model.load_state_dict(resume_state["model"], strict=False)
        if resume_state.get("model_ema") is not None:
            ema_model.load_state_dict(resume_state["model_ema"], strict=False)
        else:
            ema_model.load_state_dict(resume_state["model"], strict=False)
        resume_exp_name = ((resume_state.get("config") or {}).get("exp_name") if isinstance(resume_state.get("config"), dict) else None)
        current_exp_name = str(cfg.get("exp_name", "debug"))
        reset_resume_state = bool(train_cfg.get("reset_resume_state", False)) and str(resume_exp_name) != current_exp_name
        if (not reset_resume_state) and "opt" in resume_state:
            try:
                optimizer.load_state_dict(resume_state["opt"])
            except ValueError as exc:
                print(f"Warning: skipped optimizer state from resume checkpoint because parameter groups changed: {exc}")
        if not reset_resume_state:
            start_epoch = int(resume_state.get("epoch", 0)) + 1
            best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        else:
            print("Reset resume training state: optimizer/epoch/best_val_loss are not inherited.")

    ddp_train_model = None
    if distributed:
        ddp_kwargs = {
            "find_unused_parameters": bool(train_cfg.get("ddp_find_unused_parameters", True)),
        }
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        ddp_train_model = DistributedDataParallel(_TrainStepForward(model), **ddp_kwargs)
        # Keep model initialization identical across ranks, then give each rank
        # independent diffusion, augmentation, and worker randomness.
        seed_all(seed + rank)

    sw_run = (
        _maybe_init_swanlab(
            enabled=enable_swanlab,
            cfg=cfg,
            out_dir=out_dir,
            resume_ckpt_state=resume_state,
            resume=bool(resume_ckpt and swanlab_resume),
        )
        if is_main_process
        else None
    )
    if is_main_process:
        print(f"Loaded {num_train_items} training samples")
        print(f"Loaded {num_val_items} validation samples")
        print(f"Training on device {device}")

    epochs = int(train_cfg.get("epochs", 20))
    steps_per_epoch = len(loader)
    val_steps = len(val_loader)
    batch_size = int(train_cfg.get("batch_size", 32))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = max(int(train_cfg.get("log_every_steps", 100)), 1)
    log_window = max(int(train_cfg.get("log_window_steps", log_every)), 1)
    val_every = max(int(train_cfg.get("val_every", 1)), 1)
    val_sample_every = max(int(train_cfg.get("val_sample_every", 5)), 1)
    val_sample_items = max(int(train_cfg.get("val_sample_items", 32)), 1)
    val_sample_num_mols = max(int(train_cfg.get("val_sample_num_mols", 1)), 1)
    count_topk_metric = max(int(train_cfg.get("count_topk_metric", 3)), 1)
    val_sample_use_gt_atom_count = bool(train_cfg.get("val_sample_use_gt_atom_count", False))
    val_sample_atom_count_mode = str(train_cfg.get("val_sample_atom_count_mode", "argmax"))
    val_sample_atom_count_temperature = float(train_cfg.get("val_sample_atom_count_temperature", 1.0))
    val_sample_atom_count_topk = max(int(train_cfg.get("val_sample_atom_count_topk", 3)), 1)
    val_sample_atom_count_candidate_samples = max(int(train_cfg.get("val_sample_atom_count_candidate_samples", 2)), 1)
    val_sample_atom_count_min = train_cfg.get("val_sample_atom_count_min", None)
    val_sample_atom_count_max = train_cfg.get("val_sample_atom_count_max", None)
    val_sample_steps = train_cfg.get("val_sample_steps", None)
    val_sample_step_mode = train_cfg.get("val_sample_step_mode", None)
    if val_sample_step_mode is not None:
        val_sample_step_mode = str(val_sample_step_mode).strip() or None
    val_sample_guidance_scale = float(train_cfg.get("val_sample_guidance_scale", 1.0))
    val_sample_pocket_guidance = bool(train_cfg.get("val_sample_pocket_guidance", False))
    val_sample_pocket_guidance_start_t = int(train_cfg.get("val_sample_pocket_guidance_start_t", 300))
    val_sample_pocket_clash_strength = float(train_cfg.get("val_sample_pocket_clash_strength", 0.0))
    val_sample_pocket_contact_strength = float(train_cfg.get("val_sample_pocket_contact_strength", 0.0))
    val_sample_pocket_boundary_strength = float(train_cfg.get("val_sample_pocket_boundary_strength", 0.0))
    val_sample_clashsafe_guidance = bool(train_cfg.get("val_sample_clashsafe_guidance", False))
    val_sample_clashsafe_ligand_strength = float(train_cfg.get("val_sample_clashsafe_ligand_strength", 0.0))
    val_sample_clashsafe_clash_strength = float(train_cfg.get("val_sample_clashsafe_clash_strength", 0.0))
    val_sample_clashsafe_boundary_strength = float(train_cfg.get("val_sample_clashsafe_boundary_strength", 0.0))
    val_sample_clashsafe_anchor_strength = float(train_cfg.get("val_sample_clashsafe_anchor_strength", 0.0))
    val_sample_clashsafe_max_step = float(train_cfg.get("val_sample_clashsafe_max_step", 0.15))
    val_sample_clashsafe_tail_density_threshold = float(train_cfg.get("val_sample_clashsafe_tail_density_threshold", 0.20))
    val_sample_atom_clash_projection = bool(train_cfg.get("val_sample_atom_clash_projection", False))
    val_sample_atom_clash_strength = float(train_cfg.get("val_sample_atom_clash_strength", 0.0))
    val_sample_atom_clash_max_step = float(train_cfg.get("val_sample_atom_clash_max_step", 0.15))
    val_sample_atom_clash_margin = float(train_cfg.get("val_sample_atom_clash_margin", model_cfg.get("atom_protein_clash_margin", 0.25)))
    val_sample_save_outputs = bool(train_cfg.get("val_sample_save_outputs", True))
    val_sample_save_raw = bool(train_cfg.get("val_sample_save_raw", True))
    checkpoint_every = max(int(train_cfg.get("checkpoint_every", 1)), 1)
    save_last = bool(train_cfg.get("checkpoint_save_last", True))

    w_pos = float(model_cfg.get("w_pos", 1.0))
    w_node = float(model_cfg.get("w_node", 5.0))
    w_edge = float(model_cfg.get("w_edge", 30.0))
    w_edge_dist = float(model_cfg.get("w_edge_dist", 0.0))
    w_min_dist = float(model_cfg.get("w_min_dist", 0.0))
    w_valence = float(model_cfg.get("w_valence", 0.0))
    w_bond_budget = float(model_cfg.get("w_bond_budget", 0.0))
    w_size = float(model_cfg.get("w_size", 1.0))
    w_pocket_clash = float(model_cfg.get("w_pocket_clash", 0.0))
    w_pocket_contact = float(model_cfg.get("w_pocket_contact", 0.0))
    w_pocket_boundary = float(model_cfg.get("w_pocket_boundary", 0.0))
    w_atom_protein_clash = float(model_cfg.get("w_atom_protein_clash", 0.0))
    w_tail_atom_protein_clash = float(model_cfg.get("w_tail_atom_protein_clash", 0.0))
    pocket_clash_tolerance = float(model_cfg.get("pocket_clash_tolerance", 0.05))
    pocket_contact_target = float(model_cfg.get("pocket_contact_target", 0.15))
    pocket_contact_top_fraction = float(model_cfg.get("pocket_contact_top_fraction", 0.25))
    atom_protein_clash_margin = float(model_cfg.get("atom_protein_clash_margin", 0.25))
    tail_clash_density_threshold = float(model_cfg.get("tail_clash_density_threshold", 0.25))
    tail_clash_density_gamma = float(model_cfg.get("tail_clash_density_gamma", 1.0))
    tail_clash_margin = float(model_cfg.get("tail_clash_margin", 0.35))
    edge_focal_alpha = model_cfg.get("edge_focal_alpha", None)
    edge_focal_gamma = float(model_cfg.get("edge_focal_gamma", 0.0))
    disc_mode = str(model_cfg.get("disc_loss_time_weight", "linear"))
    disc_w_min = float(model_cfg.get("disc_loss_time_weight_min", 0.2))
    disc_w_max = float(model_cfg.get("disc_loss_time_weight_max", 1.0))
    enable_protein_condition = bool(train_cfg.get("enable_protein_condition", False))
    zero_ligand_density = bool(train_cfg.get("zero_ligand_density", False))
    enable_ligand_ed_blur = bool(train_cfg.get("ligand_ed_blur_enabled", False))
    ligand_ed_blur_grid_extent = float(model_cfg.get("grid_extent", 12.0))
    ligand_ed_blur_clean_probability = float(train_cfg.get("ligand_ed_blur_clean_probability", 0.30))
    ligand_ed_blur_medium_probability = float(train_cfg.get("ligand_ed_blur_medium_probability", 0.50))
    ligand_ed_blur_medium_sigma_angstrom = tuple(
        float(v) for v in train_cfg.get("ligand_ed_blur_medium_sigma_angstrom", [0.35, 0.50, 0.75, 1.00])
    )
    ligand_ed_blur_heavy_sigma_angstrom = tuple(
        float(v) for v in train_cfg.get("ligand_ed_blur_heavy_sigma_angstrom", [1.25, 1.50, 1.75, 2.00])
    )
    ligand_ed_blur_generator = None
    if enable_ligand_ed_blur:
        ligand_ed_blur_generator = torch.Generator(device=device)
        ligand_ed_blur_generator.manual_seed(seed + 52021 + rank)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        "Run config "
        f"| epochs={epochs} "
        f"| steps_per_epoch={steps_per_epoch} "
        f"| val_steps={val_steps} "
        f"| global_batch_size={batch_size} "
        f"| per_rank_batch_size={batch_size // world_size} "
        f"| world_size={world_size} "
        f"| log_window={log_window} "
        f"| val_sample_every={val_sample_every} "
        f"| lr={optimizer.param_groups[0]['lr']:.2e} "
        f"| w_size={w_size:.2f} "
        f"| w_edge_dist={w_edge_dist:.2f} "
        f"| w_min_dist={w_min_dist:.2f} "
        f"| w_valence={w_valence:.2f} "
        f"| w_bond_budget={w_bond_budget:.2f} "
        f"| w_pocket_clash={w_pocket_clash:.2f} "
        f"| w_pocket_contact={w_pocket_contact:.2f} "
        f"| w_pocket_boundary={w_pocket_boundary:.2f} "
        f"| w_atom_protein_clash={w_atom_protein_clash:.2f} "
        f"| w_tail_atom_protein_clash={w_tail_atom_protein_clash:.2f} "
        f"| tail_clash_density_threshold={tail_clash_density_threshold:.2f} "
        f"| tail_clash_margin={tail_clash_margin:.2f} "
        f"| edge_focal_gamma={edge_focal_gamma:.2f} "
        f"| edge_focal_alpha={'set' if edge_focal_alpha is not None else 'dynamic_inv_freq'} "
        f"| local_radii={model_cfg.get('local_density_radii', [1.5, 3.0, 4.5])} "
        f"| ema_decay={ema_decay:.4f} "
        f"| cfg_dropout={float(model_cfg.get('cfg_dropout_prob', 0.0)):.2f} "
        f"| sample_mode={model.sample_step_mode} "
        f"| val_sample_mode={(val_sample_step_mode or model.sample_step_mode)} "
        f"| protein_condition={'on' if enable_protein_condition else 'off'} "
        f"| pocket_adapter={'on' if bool(model_cfg.get('enable_pocket_adapter', False)) else 'off'} "
        f"| pocket_control={'on' if bool(model_cfg.get('enable_pocket_control_branch', False)) else 'off'} "
        f"| zero_ligand_density={'on' if zero_ligand_density else 'off'}"
    ) if is_main_process else None

    global_step = 0
    total_train_start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        if distributed and isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        pos_sum = 0.0
        node_sum = 0.0
        edge_sum = 0.0
        edge_dist_sum = 0.0
        min_dist_sum = 0.0
        valence_sum = 0.0
        bond_budget_sum = 0.0
        pocket_clash_sum = 0.0
        pocket_contact_sum = 0.0
        pocket_boundary_sum = 0.0
        atom_protein_clash_sum = 0.0
        tail_atom_protein_clash_sum = 0.0
        size_sum = 0.0
        size_active_sum = 0.0
        epoch_start = time.time()
        loss_window = deque(maxlen=log_window)
        pos_window = deque(maxlen=log_window)
        node_window = deque(maxlen=log_window)
        edge_window = deque(maxlen=log_window)
        edge_dist_window = deque(maxlen=log_window)
        min_dist_window = deque(maxlen=log_window)
        valence_window = deque(maxlen=log_window)
        bond_budget_window = deque(maxlen=log_window)
        pocket_clash_window = deque(maxlen=log_window)
        pocket_contact_window = deque(maxlen=log_window)
        pocket_boundary_window = deque(maxlen=log_window)
        atom_protein_clash_window = deque(maxlen=log_window)
        tail_atom_protein_clash_window = deque(maxlen=log_window)
        size_window = deque(maxlen=log_window)

        progress = (
            tqdm(
                loader,
                total=steps_per_epoch,
                desc=f"Epoch {epoch}/{epochs}",
                dynamic_ncols=True,
                leave=True,
            )
            if is_main_process
            else loader
        )

        for step, batch in enumerate(progress, start=1):
            global_step += 1
            batch = _batch_to_device(batch, device)
            if bool(zero_ligand_density):
                batch = _zero_ligand_density_in_batch(batch)
            if enable_ligand_ed_blur and hasattr(batch, "cctbx"):
                batch.cctbx, blur_stats = augment_log1p_ligand_density(
                    batch.cctbx,
                    grid_extent=ligand_ed_blur_grid_extent,
                    clean_probability=ligand_ed_blur_clean_probability,
                    medium_probability=ligand_ed_blur_medium_probability,
                    medium_sigma_angstrom=ligand_ed_blur_medium_sigma_angstrom,
                    heavy_sigma_angstrom=ligand_ed_blur_heavy_sigma_angstrom,
                    generator=ligand_ed_blur_generator,
                )
                if step == 1 and is_main_process:
                    tqdm.write(f"Ligand ED blur counts: {blur_stats}")
            optimizer.zero_grad(set_to_none=True)

            train_step = ddp_train_model if ddp_train_model is not None else None
            train_step_kwargs = dict(
                batch=batch,
                w_pos=w_pos,
                w_node=w_node,
                w_edge=w_edge,
                w_edge_dist=w_edge_dist,
                w_min_dist=w_min_dist,
                w_valence=w_valence,
                w_bond_budget=w_bond_budget,
                w_size=w_size,
                w_pocket_clash=w_pocket_clash,
                w_pocket_contact=w_pocket_contact,
                w_pocket_boundary=w_pocket_boundary,
                w_atom_protein_clash=w_atom_protein_clash,
                w_tail_atom_protein_clash=w_tail_atom_protein_clash,
                pocket_clash_tolerance=pocket_clash_tolerance,
                pocket_contact_target=pocket_contact_target,
                pocket_contact_top_fraction=pocket_contact_top_fraction,
                atom_protein_clash_margin=atom_protein_clash_margin,
                tail_clash_density_threshold=tail_clash_density_threshold,
                tail_clash_density_gamma=tail_clash_density_gamma,
                tail_clash_margin=tail_clash_margin,
                edge_focal_alpha=edge_focal_alpha,
                edge_focal_gamma=edge_focal_gamma,
                enable_protein_condition=enable_protein_condition,
                disc_time_weight_mode=disc_mode,
                disc_w_min=disc_w_min,
                disc_w_max=disc_w_max,
            )
            out = (
                train_step(**train_step_kwargs)
                if train_step is not None
                else model.forward_train_step(**train_step_kwargs)
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            _update_ema_model(ema_model=ema_model, model=model, decay=ema_decay)

            loss_sum += float(out["loss"].item())
            pos_sum += float(out["loss_pos"].item())
            node_sum += float(out["loss_node"].item())
            edge_sum += float(out["loss_edge"].item())
            edge_dist_sum += float(out["reg/edge_dist"].item())
            min_dist_sum += float(out["reg/min_dist"].item())
            valence_sum += float(out["reg/valence"].item())
            bond_budget_sum += float(out["reg/bond_budget"].item())
            pocket_clash_sum += float(out["reg/pocket_clash"].item())
            pocket_contact_sum += float(out["reg/pocket_contact"].item())
            pocket_boundary_sum += float(out["reg/pocket_boundary"].item())
            atom_protein_clash_sum += float(out["reg/atom_protein_clash"].item())
            tail_atom_protein_clash_sum += float(out["reg/tail_atom_protein_clash"].item())
            size_sum += float(out["loss_size"].item())
            size_active_sum += float(out["diag/size_loss_active"].item())
            loss_window.append(float(out["loss"].item()))
            pos_window.append(float(out["loss_pos"].item()))
            node_window.append(float(out["loss_node"].item()))
            edge_window.append(float(out["loss_edge"].item()))
            edge_dist_window.append(float(out["reg/edge_dist"].item()))
            min_dist_window.append(float(out["reg/min_dist"].item()))
            valence_window.append(float(out["reg/valence"].item()))
            bond_budget_window.append(float(out["reg/bond_budget"].item()))
            pocket_clash_window.append(float(out["reg/pocket_clash"].item()))
            pocket_contact_window.append(float(out["reg/pocket_contact"].item()))
            pocket_boundary_window.append(float(out["reg/pocket_boundary"].item()))
            atom_protein_clash_window.append(float(out["reg/atom_protein_clash"].item()))
            tail_atom_protein_clash_window.append(float(out["reg/tail_atom_protein_clash"].item()))
            size_window.append(float(out["loss_size"].item()))

            avg_loss = loss_sum / step
            avg_pos = pos_sum / step
            avg_node = node_sum / step
            avg_edge = edge_sum / step
            avg_edge_dist = edge_dist_sum / step
            avg_min_dist = min_dist_sum / step
            avg_valence = valence_sum / step
            avg_bond_budget = bond_budget_sum / step
            avg_pocket_clash = pocket_clash_sum / step
            avg_pocket_contact = pocket_contact_sum / step
            avg_pocket_boundary = pocket_boundary_sum / step
            avg_atom_protein_clash = atom_protein_clash_sum / step
            avg_tail_atom_protein_clash = tail_atom_protein_clash_sum / step
            avg_size = size_sum / step
            inst_loss = float(out["loss"].item())
            inst_pos = float(out["loss_pos"].item())
            inst_node = float(out["loss_node"].item())
            inst_edge = float(out["loss_edge"].item())
            inst_edge_dist = float(out["reg/edge_dist"].item())
            inst_min_dist = float(out["reg/min_dist"].item())
            inst_valence = float(out["reg/valence"].item())
            inst_bond_budget = float(out["reg/bond_budget"].item())
            inst_pocket_clash = float(out["reg/pocket_clash"].item())
            inst_pocket_contact = float(out["reg/pocket_contact"].item())
            inst_pocket_boundary = float(out["reg/pocket_boundary"].item())
            inst_atom_protein_clash = float(out["reg/atom_protein_clash"].item())
            inst_tail_atom_protein_clash = float(out["reg/tail_atom_protein_clash"].item())
            inst_size = float(out["loss_size"].item())
            win_loss = sum(loss_window) / max(len(loss_window), 1)
            win_pos = sum(pos_window) / max(len(pos_window), 1)
            win_node = sum(node_window) / max(len(node_window), 1)
            win_edge = sum(edge_window) / max(len(edge_window), 1)
            win_edge_dist = sum(edge_dist_window) / max(len(edge_dist_window), 1)
            win_min_dist = sum(min_dist_window) / max(len(min_dist_window), 1)
            win_valence = sum(valence_window) / max(len(valence_window), 1)
            win_bond_budget = sum(bond_budget_window) / max(len(bond_budget_window), 1)
            win_pocket_clash = sum(pocket_clash_window) / max(len(pocket_clash_window), 1)
            win_pocket_contact = sum(pocket_contact_window) / max(len(pocket_contact_window), 1)
            win_pocket_boundary = sum(pocket_boundary_window) / max(len(pocket_boundary_window), 1)
            win_atom_protein_clash = sum(atom_protein_clash_window) / max(len(atom_protein_clash_window), 1)
            win_tail_atom_protein_clash = sum(tail_atom_protein_clash_window) / max(len(tail_atom_protein_clash_window), 1)
            win_size = sum(size_window) / max(len(size_window), 1)
            epoch_elapsed = time.time() - epoch_start
            epoch_eta = (epoch_elapsed / max(step, 1)) * max(steps_per_epoch - step, 0)
            total_elapsed = time.time() - total_train_start
            done_epochs = epoch - start_epoch
            done_steps_total = done_epochs * steps_per_epoch + step
            remain_steps_total = (epochs - epoch) * steps_per_epoch + max(steps_per_epoch - step, 0)
            total_eta = (total_elapsed / max(done_steps_total, 1)) * remain_steps_total

            if is_main_process:
                progress.set_postfix(
                    loss=f"{inst_loss:.4f}",
                    wloss=f"{win_loss:.4f}",
                    pos=f"{inst_pos:.4f}",
                    node=f"{inst_node:.4f}",
                    edge=f"{inst_edge:.4f}",
                    edist=f"{inst_edge_dist:.4f}",
                    mind=f"{inst_min_dist:.4f}",
                    val=f"{inst_valence:.4f}",
                    bb=f"{inst_bond_budget:.4f}",
                    pclash=f"{inst_pocket_clash:.4f}",
                    pcont=f"{inst_pocket_contact:.4f}",
                    pbound=f"{inst_pocket_boundary:.4f}",
                    aclash=f"{inst_atom_protein_clash:.4f}",
                    tclash=f"{inst_tail_atom_protein_clash:.4f}",
                    size=f"{inst_size:.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                    ep_eta=_format_duration(epoch_eta),
                    total_eta=_format_duration(total_eta),
                    elapsed=_format_duration(total_elapsed),
                )

            if step % log_every == 0 or step == steps_per_epoch:
                if sw_run is not None:
                    sw_run.log(
                        {
                            "train/loss": inst_loss,
                            "train/loss_pos": inst_pos,
                            "train/loss_node": inst_node,
                            "train/loss_edge": inst_edge,
                            "train/reg_edge_dist": inst_edge_dist,
                            "train/reg_min_dist": inst_min_dist,
                            "train/reg_valence": inst_valence,
                            "train/reg_bond_budget": inst_bond_budget,
                            "train/reg_pocket_clash": inst_pocket_clash,
                            "train/reg_pocket_contact": inst_pocket_contact,
                            "train/reg_pocket_boundary": inst_pocket_boundary,
                            "train/reg_atom_protein_clash": inst_atom_protein_clash,
                            "train/reg_tail_atom_protein_clash": inst_tail_atom_protein_clash,
                            "train_window/loss": win_loss,
                            "train_window/loss_pos": win_pos,
                            "train_window/loss_node": win_node,
                            "train_window/loss_edge": win_edge,
                            "train_window/reg_edge_dist": win_edge_dist,
                            "train_window/reg_min_dist": win_min_dist,
                            "train_window/reg_valence": win_valence,
                            "train_window/reg_bond_budget": win_bond_budget,
                            "train_window/reg_pocket_clash": win_pocket_clash,
                            "train_window/reg_pocket_contact": win_pocket_contact,
                            "train_window/reg_pocket_boundary": win_pocket_boundary,
                            "train_window/reg_atom_protein_clash": win_atom_protein_clash,
                            "train_window/reg_tail_atom_protein_clash": win_tail_atom_protein_clash,
                            "train_cum/loss": avg_loss,
                            "train_cum/loss_pos": avg_pos,
                            "train_cum/loss_node": avg_node,
                            "train_cum/loss_edge": avg_edge,
                            "train_cum/reg_edge_dist": avg_edge_dist,
                            "train_cum/reg_min_dist": avg_min_dist,
                            "train_cum/reg_valence": avg_valence,
                            "train_cum/reg_bond_budget": avg_bond_budget,
                            "train_cum/reg_pocket_clash": avg_pocket_clash,
                            "train_cum/reg_pocket_contact": avg_pocket_contact,
                            "train_cum/reg_pocket_boundary": avg_pocket_boundary,
                            "train_cum/reg_atom_protein_clash": avg_atom_protein_clash,
                            "train_cum/reg_tail_atom_protein_clash": avg_tail_atom_protein_clash,
                            "count/train_loss": inst_size,
                            "count/train_window_loss": win_size,
                            "count/train_cum_loss": avg_size,
                            "count/train_size_loss_active": size_active_sum / step,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/epoch": epoch,
                            "train/step": global_step,
                        }
                    )

        if is_main_process:
            progress.close()

        metric_sums = torch.tensor(
            [
                loss_sum,
                pos_sum,
                node_sum,
                edge_sum,
                edge_dist_sum,
                min_dist_sum,
                valence_sum,
                bond_budget_sum,
                pocket_clash_sum,
                pocket_contact_sum,
                pocket_boundary_sum,
                atom_protein_clash_sum,
                tail_atom_protein_clash_sum,
                size_sum,
                size_active_sum,
            ],
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            dist.all_reduce(metric_sums, op=dist.ReduceOp.SUM)
            metric_denom = float(steps_per_epoch * world_size)
        else:
            metric_denom = float(steps_per_epoch)

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - total_train_start
        remaining_epochs = max(epochs - epoch, 0)
        avg_epoch_time = total_elapsed / max(epoch - start_epoch + 1, 1)
        total_eta = avg_epoch_time * remaining_epochs
        epoch_loss = float(metric_sums[0].item()) / max(metric_denom, 1.0)
        epoch_pos = float(metric_sums[1].item()) / max(metric_denom, 1.0)
        epoch_node = float(metric_sums[2].item()) / max(metric_denom, 1.0)
        epoch_edge = float(metric_sums[3].item()) / max(metric_denom, 1.0)
        epoch_edge_dist = float(metric_sums[4].item()) / max(metric_denom, 1.0)
        epoch_min_dist = float(metric_sums[5].item()) / max(metric_denom, 1.0)
        epoch_valence = float(metric_sums[6].item()) / max(metric_denom, 1.0)
        epoch_bond_budget = float(metric_sums[7].item()) / max(metric_denom, 1.0)
        epoch_pocket_clash = float(metric_sums[8].item()) / max(metric_denom, 1.0)
        epoch_pocket_contact = float(metric_sums[9].item()) / max(metric_denom, 1.0)
        epoch_pocket_boundary = float(metric_sums[10].item()) / max(metric_denom, 1.0)
        epoch_atom_protein_clash = float(metric_sums[11].item()) / max(metric_denom, 1.0)
        epoch_tail_atom_protein_clash = float(metric_sums[12].item()) / max(metric_denom, 1.0)
        epoch_size = float(metric_sums[13].item()) / max(metric_denom, 1.0)
        epoch_size_active = float(metric_sums[14].item()) / max(metric_denom, 1.0)

        if is_main_process:
            tqdm.write(
            f"Epoch {epoch}/{epochs} done "
            f"| loss={epoch_loss:.4f} "
            f"| pos={epoch_pos:.4f} "
            f"| node={epoch_node:.4f} "
            f"| edge={epoch_edge:.4f} "
            f"| edge_dist={epoch_edge_dist:.4f} "
            f"| min_dist={epoch_min_dist:.4f} "
            f"| valence={epoch_valence:.4f} "
            f"| bond_budget={epoch_bond_budget:.4f} "
            f"| pocket_clash={epoch_pocket_clash:.4f} "
            f"| pocket_contact={epoch_pocket_contact:.4f} "
            f"| pocket_boundary={epoch_pocket_boundary:.4f} "
            f"| atom_clash={epoch_atom_protein_clash:.4f} "
            f"| tail_clash={epoch_tail_atom_protein_clash:.4f} "
            f"| size={epoch_size:.4f} "
            f"| epoch_time={_format_duration(epoch_time)} "
            f"| total_elapsed={_format_duration(total_elapsed)} "
            f"| total_eta={_format_duration(total_eta)} "
            f"| est_total={_format_duration(total_elapsed + total_eta)}"
            )

        if is_main_process and sw_run is not None:
            sw_run.log(
                {
                    "train_epoch/loss": epoch_loss,
                    "train_epoch/loss_pos": epoch_pos,
                    "train_epoch/loss_node": epoch_node,
                    "train_epoch/loss_edge": epoch_edge,
                    "train_epoch/reg_edge_dist": epoch_edge_dist,
                    "train_epoch/reg_min_dist": epoch_min_dist,
                    "train_epoch/reg_valence": epoch_valence,
                    "train_epoch/reg_bond_budget": epoch_bond_budget,
                    "train_epoch/reg_pocket_clash": epoch_pocket_clash,
                    "train_epoch/reg_pocket_contact": epoch_pocket_contact,
                    "train_epoch/reg_pocket_boundary": epoch_pocket_boundary,
                    "train_epoch/reg_atom_protein_clash": epoch_atom_protein_clash,
                    "train_epoch/reg_tail_atom_protein_clash": epoch_tail_atom_protein_clash,
                    "count/train_epoch_loss": epoch_size,
                    "count/train_epoch_size_loss_active": epoch_size_active,
                    "train_epoch/epoch_time_s": epoch_time,
                    "train_epoch/epoch": epoch,
                }
            )

        if is_main_process and epoch % val_every == 0:
            val_metrics = _run_validation(
                model=ema_model,
                loader=val_loader,
                device=device,
                w_pos=w_pos,
                w_node=w_node,
                w_edge=w_edge,
                w_edge_dist=w_edge_dist,
                w_min_dist=w_min_dist,
                w_valence=w_valence,
                w_bond_budget=w_bond_budget,
                w_size=w_size,
                w_pocket_clash=w_pocket_clash,
                w_pocket_contact=w_pocket_contact,
                w_pocket_boundary=w_pocket_boundary,
                w_atom_protein_clash=w_atom_protein_clash,
                w_tail_atom_protein_clash=w_tail_atom_protein_clash,
                pocket_clash_tolerance=pocket_clash_tolerance,
                pocket_contact_target=pocket_contact_target,
                pocket_contact_top_fraction=pocket_contact_top_fraction,
                atom_protein_clash_margin=atom_protein_clash_margin,
                tail_clash_density_threshold=tail_clash_density_threshold,
                tail_clash_density_gamma=tail_clash_density_gamma,
                tail_clash_margin=tail_clash_margin,
                edge_focal_alpha=edge_focal_alpha,
                edge_focal_gamma=edge_focal_gamma,
                enable_protein_condition=enable_protein_condition,
                zero_ligand_density=zero_ligand_density,
                disc_mode=disc_mode,
                disc_w_min=disc_w_min,
                disc_w_max=disc_w_max,
                count_topk=count_topk_metric,
                epoch=epoch,
                epochs=epochs,
            )
            tqdm.write(
                f"Val {epoch}/{epochs} "
                f"| loss={val_metrics['loss']:.4f} "
                f"| pos={val_metrics['loss_pos']:.4f} "
                f"| node={val_metrics['loss_node']:.4f} "
                f"| edge={val_metrics['loss_edge']:.4f} "
                f"| edge_dist={val_metrics['edge_dist_loss']:.4f} "
                f"| min_dist={val_metrics['min_dist_loss']:.4f} "
                f"| valence={val_metrics['valence_loss']:.4f} "
                f"| bond_budget={val_metrics['bond_budget_loss']:.4f} "
                f"| pocket_clash={val_metrics['pocket_clash_loss']:.4f} "
                f"| pocket_contact={val_metrics['pocket_contact_loss']:.4f} "
                f"| pocket_boundary={val_metrics['pocket_boundary_loss']:.4f} "
                f"| atom_clash={val_metrics['atom_protein_clash_loss']:.4f} "
                f"| tail_clash={val_metrics['tail_atom_protein_clash_loss']:.4f} "
                f"| size={val_metrics['loss_size']:.4f} "
                f"| time={_format_duration(val_metrics['time_s'])}"
            )
            if sw_run is not None:
                sw_run.log(
                    {
                        "val/loss": val_metrics["loss"],
                        "val/loss_pos": val_metrics["loss_pos"],
                        "val/loss_node": val_metrics["loss_node"],
                        "val/loss_edge": val_metrics["loss_edge"],
                        "val/reg_edge_dist": val_metrics["edge_dist_loss"],
                        "val/reg_min_dist": val_metrics["min_dist_loss"],
                        "val/reg_valence": val_metrics["valence_loss"],
                        "val/reg_bond_budget": val_metrics["bond_budget_loss"],
                        "val/reg_pocket_clash": val_metrics["pocket_clash_loss"],
                        "val/reg_pocket_contact": val_metrics["pocket_contact_loss"],
                        "val/reg_pocket_boundary": val_metrics["pocket_boundary_loss"],
                        "val/reg_atom_protein_clash": val_metrics["atom_protein_clash_loss"],
                        "val/reg_tail_atom_protein_clash": val_metrics["tail_atom_protein_clash_loss"],
                        "count/val_loss": val_metrics["loss_size"],
                        "count/val_size_loss_active": val_metrics["size_loss_active"],
                        "count/val_mae": val_metrics["count_mae"],
                        "count/val_acc": val_metrics["count_acc"],
                        "count/val_topk_hit": val_metrics["count_topk_hit"],
                        "val/time_s": val_metrics["time_s"],
                        "val/epoch": epoch,
                    }
                )
            tqdm.write(
                f"Count Val {epoch}/{epochs} "
                f"| mae={val_metrics['count_mae']:.3f} "
                f"| acc={val_metrics['count_acc']:.3f} "
                f"| topk={val_metrics['count_topk_hit']:.3f}"
            )
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                _save_checkpoint(
                    path=os.path.join(ckpt_dir, "ckpt_best.pt"),
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    epoch=epoch,
                    config=cfg,
                    best_val_loss=best_val_loss,
                    ema_decay=ema_decay,
                    swanlab_state=_extract_swanlab_state(sw_run),
                )
                tqdm.write(f"Saved new best checkpoint: val_loss={best_val_loss:.4f}")

        if is_main_process and epoch % val_sample_every == 0:
            sample_metrics = _run_validation_sampling(
                model=ema_model,
                dataset=val_loader.dataset,
                device=device,
                enable_protein_condition=enable_protein_condition,
                zero_ligand_density=zero_ligand_density,
                num_items=val_sample_items,
                num_mols_per_item=val_sample_num_mols,
                use_gt_atom_count=val_sample_use_gt_atom_count,
                atom_count_mode=val_sample_atom_count_mode,
                atom_count_temperature=val_sample_atom_count_temperature,
                atom_count_topk=val_sample_atom_count_topk,
                atom_count_candidate_samples=val_sample_atom_count_candidate_samples,
                atom_count_min=(int(val_sample_atom_count_min) if val_sample_atom_count_min is not None else None),
                atom_count_max=(int(val_sample_atom_count_max) if val_sample_atom_count_max is not None else None),
                steps=(int(val_sample_steps) if val_sample_steps is not None else None),
                project_center=True,
                max_radius=None,
                guidance_scale=val_sample_guidance_scale,
                pocket_guidance=val_sample_pocket_guidance,
                pocket_guidance_start_t=val_sample_pocket_guidance_start_t,
                pocket_clash_strength=val_sample_pocket_clash_strength,
                pocket_contact_strength=val_sample_pocket_contact_strength,
                pocket_boundary_strength=val_sample_pocket_boundary_strength,
                clashsafe_guidance=val_sample_clashsafe_guidance,
                clashsafe_ligand_strength=val_sample_clashsafe_ligand_strength,
                clashsafe_clash_strength=val_sample_clashsafe_clash_strength,
                clashsafe_boundary_strength=val_sample_clashsafe_boundary_strength,
                clashsafe_anchor_strength=val_sample_clashsafe_anchor_strength,
                clashsafe_max_step=val_sample_clashsafe_max_step,
                clashsafe_tail_density_threshold=val_sample_clashsafe_tail_density_threshold,
                atom_clash_projection=val_sample_atom_clash_projection,
                atom_clash_strength=val_sample_atom_clash_strength,
                atom_clash_max_step=val_sample_atom_clash_max_step,
                atom_clash_margin=val_sample_atom_clash_margin,
                sample_step_mode=val_sample_step_mode,
                save_dir=(
                    os.path.join(out_dir, "val_samples", f"epoch_{epoch:04d}")
                    if val_sample_save_outputs
                    else None
                ),
                save_raw=val_sample_save_raw,
            )
            tqdm.write(
                f"Val Sample {epoch}/{epochs} "
                f"| dens={sample_metrics['density_mean']:.4f} "
                f"| best={sample_metrics['density_best']:.4f} "
                f"| gt={sample_metrics['gt_density_mean']:.4f} "
                f"| cmae={sample_metrics['count_mae']:.3f} "
                f"| topk={sample_metrics['count_topk_hit']:.3f}"
            )
            if sw_run is not None:
                sw_run.log(
                    {
                        "val_sample/density_mean": sample_metrics["density_mean"],
                        "val_sample/density_best": sample_metrics["density_best"],
                        "val_sample/gt_density_mean": sample_metrics["gt_density_mean"],
                        "val_sample/count_mae": sample_metrics["count_mae"],
                        "val_sample/count_topk_hit": sample_metrics["count_topk_hit"],
                        "val_sample/epoch": epoch,
                    }
                )

        if is_main_process and epoch % checkpoint_every == 0:
            _save_checkpoint(
                path=os.path.join(ckpt_dir, f"ckpt_epoch_{epoch}.pt"),
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                epoch=epoch,
                config=cfg,
                best_val_loss=best_val_loss,
                ema_decay=ema_decay,
                swanlab_state=_extract_swanlab_state(sw_run),
            )
        if is_main_process and save_last:
            _save_checkpoint(
                path=os.path.join(ckpt_dir, "ckpt_last.pt"),
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                epoch=epoch,
                config=cfg,
                best_val_loss=best_val_loss,
                ema_decay=ema_decay,
                swanlab_state=_extract_swanlab_state(sw_run),
            )

        if distributed:
            dist.barrier()

    if distributed:
        local_runtime = {
            "rank": rank,
            "local_rank": local_rank,
            "device": str(device),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
        }
        rank_runtime = [None for _ in range(world_size)]
        dist.all_gather_object(rank_runtime, local_runtime)
        if is_main_process:
            ensure_dir(out_dir)
            with open(os.path.join(out_dir, "runtime_summary.json"), "w") as f:
                json.dump(
                    {
                        "distributed": True,
                        "world_size": world_size,
                        "global_batch_size": batch_size,
                        "per_rank_batch_size": batch_size // world_size,
                        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "ranks": rank_runtime,
                    },
                    f,
                    indent=2,
                )
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML config path.")
    ap.add_argument("--out", default="results", help="Output root directory.")
    ap.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    ap.add_argument("--swanlab", action="store_true", help="Enable SwanLab logging.")
    ap.add_argument("--swanlab-no-resume", action="store_true", help="When resuming training, start a new SwanLab run instead of resuming the previous one.")
    args = ap.parse_args()

    run(
        config_path=args.config,
        out_root=args.out,
        resume_ckpt=args.resume,
        enable_swanlab=bool(args.swanlab),
        swanlab_resume=not bool(args.swanlab_no_resume),
    )


if __name__ == "__main__":
    main()
