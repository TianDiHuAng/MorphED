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
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    import yaml
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyYAML is required to run training.") from e

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edmodel2e.data import DensityListDataset, DensityTripletDataset, build_filtered_line_offsets, collate_with_adj  # noqa: E402
from edmodel2e.io import scan_triplets  # noqa: E402
from edmodel2e.count_selection import select_best_atom_count  # noqa: E402
from edmodel2e.density_augmentation import (  # noqa: E402
    augment_log1p_ligand_density,
    augment_log1p_ligand_density_predstyle,
    epoch_schedule_value,
)
from edmodel2e.models.hybrid import HybridEDDiffusion, complete_graph_undirected_from_ptr  # noqa: E402
from edmodel2e.postprocess import repair_generated_batch  # noqa: E402
from edmodel2e.utils import ensure_dir, flatten_dict, seed_all  # noqa: E402


ATOM_SYMBOLS = ["C", "N", "O", "F", "P", "S", "Cl", "Br"]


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
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int | None,
) -> DataLoader:
    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "collate_fn": collate_with_adj,
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)


def _build_loaders(cfg: dict[str, Any], seed: int) -> tuple[DataLoader, DataLoader, int, int]:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", True))
    persistent_workers = bool(data_cfg.get("persistent_workers", num_workers > 0))
    prefetch_factor = data_cfg.get("prefetch_factor", None)
    if prefetch_factor is not None:
        prefetch_factor = max(int(prefetch_factor), 1)
    val_split_size = int(train_cfg.get("val_split_size", 20000))

    train_list = data_cfg.get("train_list")
    val_list = data_cfg.get("val_list")
    list_format = str(data_cfg.get("list_format", "dir"))
    density_kwargs = {
        "density_axis_order": str(data_cfg.get("density_axis_order", "dhw")),
        "density_norm_mode": str(data_cfg.get("density_norm_mode", "sample_max")),
        "density_global_scale": float(data_cfg.get("density_global_scale", 2.3)),
        "enable_property_condition": bool(data_cfg.get("enable_property_condition", False)),
        "property_condition_dim": int(
            data_cfg.get(
                "property_condition_dim",
                (cfg.get("model", {}) or {}).get("property_condition_dim", 3),
            )
        ),
        "enable_motif_labels": bool(data_cfg.get("enable_motif_labels", False)),
        "motif_vocab_path": data_cfg.get("motif_vocab_path", (cfg.get("model", {}) or {}).get("motif_vocab_path")),
        "motif_dim": int(
            data_cfg.get(
                "motif_dim",
                (cfg.get("model", {}) or {}).get("motif_dim", 0),
            )
        ),
        "enable_graph_fragment_labels": bool(data_cfg.get("enable_graph_fragment_labels", False)),
        "aromatic_bond_labels_from_rdkit": bool(data_cfg.get("aromatic_bond_labels_from_rdkit", False)),
        "enable_masked_fragment_training": bool(data_cfg.get("enable_masked_fragment_training", False)),
        "masked_fragment_mask_mode": str(data_cfg.get("masked_fragment_mask_mode", "attachment_sidechain_fixed")),
        "protein_atom_coord_frame": str(data_cfg.get("protein_atom_coord_frame", "grid_centered")),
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
                protein_grid_axis_order=data_cfg.get("training_protein_grid_axis_order"),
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
    train_loader = _make_loader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_loader = _make_loader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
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
        enable_decoupled_pos_diffusion=bool(model_cfg.get("enable_decoupled_pos_diffusion", False)),
        center_beta_schedule=str(model_cfg.get("center_beta_schedule", "decode_center_half_advance")),
        structure_beta_schedule=str(model_cfg.get("structure_beta_schedule", "decode_structure_advance")),
        decode_guidance_center_mode=str(model_cfg.get("decode_guidance_center_mode", "mean")),
        decode_guidance_center_weight_power=float(model_cfg.get("decode_guidance_center_weight_power", 1.0)),
        decode_guidance_center_mix=float(model_cfg.get("decode_guidance_center_mix", 0.5)),
        decode_guidance_structure_scale=float(model_cfg.get("decode_guidance_structure_scale", 0.15)),
        decode_guidance_structure_start_t=int(model_cfg.get("decode_guidance_structure_start_t", 220)),
        decode_guidance_structure_full_t=int(model_cfg.get("decode_guidance_structure_full_t", 80)),
        discrete_sample_impl=str(model_cfg.get("discrete_sample_impl", "legacy_buggy_gumbel")),
        discrete_init_mode=str(model_cfg.get("discrete_init_mode", "dense_random")),
        discrete_train_fixed_prob=float(model_cfg.get("discrete_train_fixed_prob", 0.0)),
        discrete_train_no_bond_edge_prob=float(model_cfg.get("discrete_train_no_bond_edge_prob", 0.0)),
        discrete_train_no_bond_edge_min_t=int(model_cfg.get("discrete_train_no_bond_edge_min_t", 0)),
        discrete_train_no_bond_edge_max_t=(
            None
            if model_cfg.get("discrete_train_no_bond_edge_max_t", None) is None
            else int(model_cfg.get("discrete_train_no_bond_edge_max_t"))
        ),
        discrete_train_self_condition_prob=float(model_cfg.get("discrete_train_self_condition_prob", 0.0)),
        discrete_train_self_condition_min_t=int(model_cfg.get("discrete_train_self_condition_min_t", 0)),
        discrete_train_self_condition_max_t=(
            None
            if model_cfg.get("discrete_train_self_condition_max_t", None) is None
            else int(model_cfg.get("discrete_train_self_condition_max_t"))
        ),
        discrete_train_self_condition_edges_only=bool(
            model_cfg.get("discrete_train_self_condition_edges_only", False)
        ),
        enable_pocket_adapter=bool(model_cfg.get("enable_pocket_adapter", False)),
        enable_pocket_control_branch=bool(model_cfg.get("enable_pocket_control_branch", False)),
        enable_pocket_rbf_control=bool(model_cfg.get("enable_pocket_rbf_control", False)),
        enable_pocket_rbf_coord_control=bool(model_cfg.get("enable_pocket_rbf_coord_control", False)),
        enable_pocket_rbf_layerwise_coord_control=bool(model_cfg.get("enable_pocket_rbf_layerwise_coord_control", False)),
        enable_rigid_pose_head=bool(model_cfg.get("enable_rigid_pose_head", False)),
        enable_protein_sdf_condition=bool(model_cfg.get("enable_protein_sdf_condition", False)),
        enable_atom_count_adapter=bool(model_cfg.get("enable_atom_count_adapter", False)),
        enable_topology_refiner=bool(model_cfg.get("enable_topology_refiner", False)),
        topology_refiner_hidden_dim=(
            None
            if model_cfg.get("topology_refiner_hidden_dim", None) is None
            else int(model_cfg.get("topology_refiner_hidden_dim"))
        ),
        topology_refiner_gate_init=float(model_cfg.get("topology_refiner_gate_init", -4.0)),
        topology_refiner_max_delta=float(model_cfg.get("topology_refiner_max_delta", 3.0)),
        enable_graph_prior_logit_adapter=bool(model_cfg.get("enable_graph_prior_logit_adapter", False)),
        graph_prior_logit_adapter_hidden_dim=(
            None
            if model_cfg.get("graph_prior_logit_adapter_hidden_dim", None) is None
            else int(model_cfg.get("graph_prior_logit_adapter_hidden_dim"))
        ),
        graph_prior_logit_adapter_gate_init=float(model_cfg.get("graph_prior_logit_adapter_gate_init", -5.0)),
        graph_prior_logit_adapter_max_delta=float(model_cfg.get("graph_prior_logit_adapter_max_delta", 1.5)),
        graph_prior_logit_adapter_start_t=int(model_cfg.get("graph_prior_logit_adapter_start_t", 340)),
        graph_prior_logit_adapter_full_t=int(model_cfg.get("graph_prior_logit_adapter_full_t", 0)),
        graph_prior_logit_adapter_enable_node=bool(model_cfg.get("graph_prior_logit_adapter_enable_node", True)),
        graph_prior_logit_adapter_enable_edge=bool(model_cfg.get("graph_prior_logit_adapter_enable_edge", True)),
        enable_aromatic_logit_adapter=bool(model_cfg.get("enable_aromatic_logit_adapter", False)),
        aromatic_logit_adapter_hidden_dim=(
            None
            if model_cfg.get("aromatic_logit_adapter_hidden_dim", None) is None
            else int(model_cfg.get("aromatic_logit_adapter_hidden_dim"))
        ),
        aromatic_logit_adapter_gate_init=float(model_cfg.get("aromatic_logit_adapter_gate_init", 0.0)),
        aromatic_logit_adapter_max_delta=float(model_cfg.get("aromatic_logit_adapter_max_delta", 12.0)),
        aromatic_logit_adapter_start_t=int(model_cfg.get("aromatic_logit_adapter_start_t", 360)),
        aromatic_logit_adapter_full_t=int(model_cfg.get("aromatic_logit_adapter_full_t", 0)),
        pocket_control_zero_init=bool(model_cfg.get("pocket_control_zero_init", True)),
        pocket_rbf_control_zero_init=bool(model_cfg.get("pocket_rbf_control_zero_init", True)),
        pocket_rbf_radius=float(model_cfg.get("pocket_rbf_radius", 5.0)),
        pocket_rbf_topk=int(model_cfg.get("pocket_rbf_topk", 32)),
        pocket_rbf_bins=int(model_cfg.get("pocket_rbf_bins", 32)),
        pocket_rbf_gate_init=float(model_cfg.get("pocket_rbf_gate_init", -5.0)),
        pocket_rbf_coord_gate_init=float(model_cfg.get("pocket_rbf_coord_gate_init", -6.0)),
        pocket_rbf_coord_max_delta=float(model_cfg.get("pocket_rbf_coord_max_delta", 0.12)),
        pocket_rbf_coord_base_clash_strength=float(model_cfg.get("pocket_rbf_coord_base_clash_strength", 0.0)),
        pocket_rbf_coord_clash_margin=float(model_cfg.get("pocket_rbf_coord_clash_margin", 0.45)),
        pocket_rbf_coord_bond_preserve_strength=float(model_cfg.get("pocket_rbf_coord_bond_preserve_strength", 0.0)),
        pocket_rbf_coord_bond_preserve_min_prob=float(model_cfg.get("pocket_rbf_coord_bond_preserve_min_prob", 0.35)),
        pocket_rbf_coord_bond_preserve_rounds=int(model_cfg.get("pocket_rbf_coord_bond_preserve_rounds", 1)),
        pocket_rbf_coord_fragment_rigid_strength=float(model_cfg.get("pocket_rbf_coord_fragment_rigid_strength", 0.0)),
        pocket_rbf_coord_fragment_rigid_min_prob=float(model_cfg.get("pocket_rbf_coord_fragment_rigid_min_prob", 0.35)),
        pocket_rbf_coord_fragment_rigid_max_size=int(model_cfg.get("pocket_rbf_coord_fragment_rigid_max_size", 8)),
        pocket_rbf_coord_fragment_rigid_min_active_fraction=float(model_cfg.get("pocket_rbf_coord_fragment_rigid_min_active_fraction", 0.25)),
        rigid_pose_gate_init=float(model_cfg.get("rigid_pose_gate_init", -3.0)),
        rigid_pose_max_delta=float(model_cfg.get("rigid_pose_max_delta", 0.44)),
        rigid_pose_start_t=int(model_cfg.get("rigid_pose_start_t", 220)),
        rigid_pose_full_t=int(model_cfg.get("rigid_pose_full_t", 80)),
        atom_count_adapter_gate_init=float(model_cfg.get("atom_count_adapter_gate_init", -2.0)),
        pocket_gate_init=float(model_cfg.get("pocket_gate_init", -5.0)),
        pocket_excluded_threshold=float(model_cfg.get("pocket_excluded_threshold", 0.2)),
        pocket_excluded_radius_vox=int(model_cfg.get("pocket_excluded_radius_vox", 1)),
        pocket_contact_radius_vox=int(model_cfg.get("pocket_contact_radius_vox", 3)),
        pocket_boundary_margin=float(model_cfg.get("pocket_boundary_margin", 2.0)),
        enable_property_condition=bool(model_cfg.get("enable_property_condition", False)),
        property_condition_dim=int(model_cfg.get("property_condition_dim", 3)),
        property_condition_gate_init=float(model_cfg.get("property_condition_gate_init", -2.0)),
        property_condition_dropout_prob=float(model_cfg.get("property_condition_dropout_prob", 0.0)),
        enable_motif_prediction=bool(model_cfg.get("enable_motif_prediction", False)),
        motif_dim=int(model_cfg.get("motif_dim", 0)),
        motif_hidden_dim=(
            None
            if model_cfg.get("motif_hidden_dim", None) is None
            else int(model_cfg.get("motif_hidden_dim"))
        ),
        motif_condition_dropout_prob=float(model_cfg.get("motif_condition_dropout_prob", 0.0)),
        enable_motif_topology_bias=bool(model_cfg.get("enable_motif_topology_bias", False)),
        motif_bias_gate_init=float(model_cfg.get("motif_bias_gate_init", -4.0)),
        motif_bias_max_delta=float(model_cfg.get("motif_bias_max_delta", 1.0)),
        motif_bias_start_t=int(model_cfg.get("motif_bias_start_t", 220)),
        motif_bias_full_t=int(model_cfg.get("motif_bias_full_t", 0)),
        motif_topology_bias_use_gt_labels=bool(model_cfg.get("motif_topology_bias_use_gt_labels", False)),
    )


def _build_ema_model(model: HybridEDDiffusion) -> HybridEDDiffusion:
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    return ema_model


def _load_state_dict_allow_shape_extension(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
    model_state = model.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    skipped: list[str] = []
    for key, target in model_state.items():
        if key not in state_dict:
            missing.append(key)
            continue
        src = state_dict[key]
        if src.shape == target.shape:
            loaded[key] = src
            continue
        if (
            src.ndim == target.ndim == 2
            and src.shape[0] == target.shape[0]
            and src.shape[1] < target.shape[1]
        ):
            patched = target.clone()
            patched.zero_()
            patched[:, : src.shape[1]] = src
            loaded[key] = patched
            continue
        if (
            src.ndim == target.ndim == 1
            and src.shape[0] < target.shape[0]
        ):
            patched = target.clone()
            patched.zero_()
            patched[: src.shape[0]] = src
            loaded[key] = patched
            continue
        skipped.append(key)
    model.load_state_dict(loaded, strict=False)
    return missing, skipped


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


def _prepare_masked_fragment_reference(
    *,
    item,
    atom_counts: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    fixed_mask = getattr(item, "ligand_fixed_mask", None)
    if fixed_mask is None:
        return None
    fixed_mask = fixed_mask.to(device=device, dtype=torch.bool).view(-1)
    n_ref = int(item.h.numel())
    if fixed_mask.numel() != n_ref or not bool(fixed_mask.any()) or bool(fixed_mask.all()):
        return None
    if not bool(torch.all(atom_counts.to(device=device, dtype=torch.long) == n_ref)):
        return None

    num_graphs = int(atom_counts.numel())
    reference_x = item.x.to(device=device, dtype=torch.float32).repeat(num_graphs, 1)
    reference_h = item.h.to(device=device, dtype=torch.long).repeat(num_graphs)
    reference_fixed_mask = fixed_mask.repeat(num_graphs)

    ptr = torch.zeros(num_graphs + 1, device=device, dtype=torch.long)
    ptr[1:] = torch.cumsum(atom_counts.to(device=device, dtype=torch.long), dim=0)
    edge_index = complete_graph_undirected_from_ptr(ptr)
    reference_edge_type = torch.zeros((int(edge_index.size(1)),), device=device, dtype=torch.long)
    adj = item.adj.to(device=device, dtype=torch.long)
    edge_offset = 0
    for graph_idx in range(num_graphs):
        start = int(ptr[graph_idx].item())
        n = int(atom_counts[graph_idx].item())
        num_edges = n * (n - 1) // 2
        if num_edges <= 0:
            continue
        local_edges = edge_index[:, edge_offset : edge_offset + num_edges] - start
        reference_edge_type[edge_offset : edge_offset + num_edges] = adj[local_edges[0], local_edges[1]]
        edge_offset += num_edges

    return {
        "reference_x": reference_x,
        "reference_h": reference_h,
        "reference_edge_type": reference_edge_type,
        "fixed_mask": reference_fixed_mask,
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
    edge_dist_backprop_to_coords: bool,
    w_min_dist: float,
    w_valence: float,
    w_bond_budget: float,
    w_global_graph_distribution: float,
    global_graph_hetero_weight: float,
    global_graph_aromatic_bond_weight: float,
    global_graph_single_bond_weight: float,
    global_graph_ring_excess_weight: float,
    global_graph_hetero_target: float,
    global_graph_aromatic_bond_target: float,
    global_graph_single_bond_target: float,
    global_graph_ring_excess_min: float,
    global_graph_ring_excess_max: float,
    w_bond_length_geometry: float,
    bond_length_geometry_rel_tol: float,
    bond_length_geometry_abs_tol: float,
    bond_length_geometry_min_prob: float,
    bond_length_geometry_use_true_bonds: bool,
    bond_length_geometry_short_weight: float,
    bond_length_geometry_long_weight: float,
    bond_geometry_t_gate_start_t: int,
    bond_geometry_t_gate_full_t: int,
    bond_geometry_t_gate_min_weight: float,
    w_local_pair_geometry: float,
    local_pair_geometry_hops: int,
    local_pair_geometry_rel_tol: float,
    local_pair_geometry_abs_tol: float,
    local_pair_geometry_max_pairs_per_graph: int,
    local_pair_geometry_t_gate_start_t: int,
    local_pair_geometry_t_gate_full_t: int,
    local_pair_geometry_t_gate_min_weight: float,
    w_size: float,
    w_size_oversize: float,
    w_size_distance: float,
    size_oversize_margin: float,
    size_distance_power: float,
    size_distance_over_weight: float,
    size_distance_under_weight: float,
    w_motif_prediction: float,
    w_pocket_clash: float,
    w_pocket_contact: float,
    w_pocket_boundary: float,
    w_atom_protein_clash: float,
    w_tail_atom_protein_clash: float,
    w_protein_vdw_sdf_clash: float,
    pocket_clash_tolerance: float,
    pocket_contact_target: float,
    pocket_contact_top_fraction: float,
    atom_protein_clash_margin: float,
    protein_vdw_sdf_target_distance: float,
    protein_vdw_sdf_power: float,
    tail_clash_density_threshold: float,
    tail_clash_density_gamma: float,
    tail_clash_margin: float,
    node_focal_alpha: list[float] | None,
    node_focal_gamma: float,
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
    global_graph_distribution_sum = 0.0
    bond_length_geometry_sum = 0.0
    local_pair_geometry_sum = 0.0
    pocket_clash_sum = 0.0
    pocket_contact_sum = 0.0
    pocket_boundary_sum = 0.0
    atom_protein_clash_sum = 0.0
    tail_atom_protein_clash_sum = 0.0
    protein_vdw_sdf_clash_sum = 0.0
    size_oversize_sum = 0.0
    size_distance_sum = 0.0
    size_sum = 0.0
    size_active_sum = 0.0
    count_abs_sum = 0.0
    count_acc_sum = 0.0
    count_pm1_sum = 0.0
    count_pm2_sum = 0.0
    count_bias_sum = 0.0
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
            edge_dist_backprop_to_coords=edge_dist_backprop_to_coords,
            w_min_dist=w_min_dist,
            w_valence=w_valence,
            w_bond_budget=w_bond_budget,
            w_global_graph_distribution=w_global_graph_distribution,
            global_graph_hetero_weight=global_graph_hetero_weight,
            global_graph_aromatic_bond_weight=global_graph_aromatic_bond_weight,
            global_graph_single_bond_weight=global_graph_single_bond_weight,
            global_graph_ring_excess_weight=global_graph_ring_excess_weight,
            global_graph_hetero_target=global_graph_hetero_target,
            global_graph_aromatic_bond_target=global_graph_aromatic_bond_target,
            global_graph_single_bond_target=global_graph_single_bond_target,
            global_graph_ring_excess_min=global_graph_ring_excess_min,
            global_graph_ring_excess_max=global_graph_ring_excess_max,
            w_bond_length_geometry=w_bond_length_geometry,
            bond_length_geometry_rel_tol=bond_length_geometry_rel_tol,
            bond_length_geometry_abs_tol=bond_length_geometry_abs_tol,
            bond_length_geometry_min_prob=bond_length_geometry_min_prob,
            bond_length_geometry_use_true_bonds=bond_length_geometry_use_true_bonds,
            bond_length_geometry_short_weight=bond_length_geometry_short_weight,
            bond_length_geometry_long_weight=bond_length_geometry_long_weight,
            bond_geometry_t_gate_start_t=bond_geometry_t_gate_start_t,
            bond_geometry_t_gate_full_t=bond_geometry_t_gate_full_t,
            bond_geometry_t_gate_min_weight=bond_geometry_t_gate_min_weight,
            w_local_pair_geometry=w_local_pair_geometry,
            local_pair_geometry_hops=local_pair_geometry_hops,
            local_pair_geometry_rel_tol=local_pair_geometry_rel_tol,
            local_pair_geometry_abs_tol=local_pair_geometry_abs_tol,
            local_pair_geometry_max_pairs_per_graph=local_pair_geometry_max_pairs_per_graph,
            local_pair_geometry_t_gate_start_t=local_pair_geometry_t_gate_start_t,
            local_pair_geometry_t_gate_full_t=local_pair_geometry_t_gate_full_t,
            local_pair_geometry_t_gate_min_weight=local_pair_geometry_t_gate_min_weight,
            w_size=w_size,
            w_size_oversize=w_size_oversize,
            w_size_distance=w_size_distance,
            size_oversize_margin=size_oversize_margin,
            size_distance_power=size_distance_power,
            size_distance_over_weight=size_distance_over_weight,
            size_distance_under_weight=size_distance_under_weight,
            w_motif_prediction=w_motif_prediction,
            w_pocket_clash=w_pocket_clash,
            w_pocket_contact=w_pocket_contact,
            w_pocket_boundary=w_pocket_boundary,
            w_atom_protein_clash=w_atom_protein_clash,
            w_tail_atom_protein_clash=w_tail_atom_protein_clash,
            w_protein_vdw_sdf_clash=w_protein_vdw_sdf_clash,
            pocket_clash_tolerance=pocket_clash_tolerance,
            pocket_contact_target=pocket_contact_target,
            pocket_contact_top_fraction=pocket_contact_top_fraction,
            atom_protein_clash_margin=atom_protein_clash_margin,
            protein_vdw_sdf_target_distance=protein_vdw_sdf_target_distance,
            protein_vdw_sdf_power=protein_vdw_sdf_power,
            tail_clash_density_threshold=tail_clash_density_threshold,
            tail_clash_density_gamma=tail_clash_density_gamma,
            tail_clash_margin=tail_clash_margin,
            node_focal_alpha=node_focal_alpha,
            node_focal_gamma=node_focal_gamma,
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
        global_graph_distribution_sum += float(out["reg/global_graph_distribution"].item())
        bond_length_geometry_sum += float(out["reg/bond_length_geometry"].item())
        local_pair_geometry_sum += float(out["reg/local_pair_geometry"].item())
        pocket_clash_sum += float(out["reg/pocket_clash"].item())
        pocket_contact_sum += float(out["reg/pocket_contact"].item())
        pocket_boundary_sum += float(out["reg/pocket_boundary"].item())
        atom_protein_clash_sum += float(out["reg/atom_protein_clash"].item())
        tail_atom_protein_clash_sum += float(out["reg/tail_atom_protein_clash"].item())
        protein_vdw_sdf_clash_sum += float(out["reg/protein_vdw_sdf_clash"].item())
        size_oversize_sum += float(out["reg/size_oversize"].item())
        size_distance_sum += float(out["reg/size_distance"].item())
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
        count_diff = pred_counts - counts
        count_abs_sum += count_diff.abs().sum().item()
        count_bias_sum += count_diff.sum().item()
        count_acc_sum += (pred_counts == counts).float().sum().item()
        count_pm1_sum += (count_diff.abs() <= 1).float().sum().item()
        count_pm2_sum += (count_diff.abs() <= 2).float().sum().item()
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
        avg_global_graph_distribution = global_graph_distribution_sum / step
        avg_bond_length_geometry = bond_length_geometry_sum / step
        avg_local_pair_geometry = local_pair_geometry_sum / step
        avg_pocket_clash = pocket_clash_sum / step
        avg_pocket_contact = pocket_contact_sum / step
        avg_pocket_boundary = pocket_boundary_sum / step
        avg_atom_protein_clash = atom_protein_clash_sum / step
        avg_tail_atom_protein_clash = tail_atom_protein_clash_sum / step
        avg_protein_vdw_sdf_clash = protein_vdw_sdf_clash_sum / step
        avg_size_oversize = size_oversize_sum / step
        avg_size_distance = size_distance_sum / step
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
            ggraph=f"{avg_global_graph_distribution:.4f}",
            blen=f"{avg_bond_length_geometry:.4f}",
            lpair=f"{avg_local_pair_geometry:.4f}",
            pclash=f"{avg_pocket_clash:.4f}",
            pcont=f"{avg_pocket_contact:.4f}",
            pbound=f"{avg_pocket_boundary:.4f}",
            aclash=f"{avg_atom_protein_clash:.4f}",
            tclash=f"{avg_tail_atom_protein_clash:.4f}",
            sdfcl=f"{avg_protein_vdw_sdf_clash:.4f}",
            sover=f"{avg_size_oversize:.4f}",
            sdist=f"{avg_size_distance:.4f}",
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
        "global_graph_distribution_loss": global_graph_distribution_sum / denom,
        "bond_length_geometry_loss": bond_length_geometry_sum / denom,
        "local_pair_geometry_loss": local_pair_geometry_sum / denom,
        "pocket_clash_loss": pocket_clash_sum / denom,
        "pocket_contact_loss": pocket_contact_sum / denom,
        "pocket_boundary_loss": pocket_boundary_sum / denom,
        "atom_protein_clash_loss": atom_protein_clash_sum / denom,
        "tail_atom_protein_clash_loss": tail_atom_protein_clash_sum / denom,
        "protein_vdw_sdf_clash_loss": protein_vdw_sdf_clash_sum / denom,
        "size_oversize_loss": size_oversize_sum / denom,
        "size_distance_loss": size_distance_sum / denom,
        "loss_size": size_sum / denom,
        "size_loss_active": size_active_sum / denom,
        "count_mae": count_abs_sum / max(graph_total, 1),
        "count_bias": count_bias_sum / max(graph_total, 1),
        "count_acc": count_acc_sum / max(graph_total, 1),
        "count_pm1": count_pm1_sum / max(graph_total, 1),
        "count_pm2": count_pm2_sum / max(graph_total, 1),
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
    masked_fragment_generation: bool = False,
    masked_restore_boundary_edges: bool = True,
    masked_inpaint_init_reference: bool = False,
    masked_inpaint_start_t: int | None = None,
    masked_inpaint_discrete_init: str = "noisy_reference",
    sample_start_t: int | None = None,
    ed_shape_init: str = "none",
    ed_shape_init_rho: float = 0.0,
    ed_shape_density_threshold: float = 0.20,
    ed_shape_density_power: float = 1.5,
    ed_shape_jitter_sigma: float = 0.25,
    ed_shape_min_atom_distance: float = 0.8,
    ed_shape_max_support_voxels: int = 4096,
    ed_shape_max_attempts: int = 64,
    ed_shape_rms_clip: float = 1.5,
    ed_shape_protein_rejection: bool = True,
    ed_shape_protein_margin: float = 0.3,
    ed_shape_reject_fixed_atoms: bool = True,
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
                masked_reference = None
                if bool(masked_fragment_generation):
                    masked_reference = _prepare_masked_fragment_reference(
                        item=item,
                        atom_counts=atom_counts,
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
                    sample_start_t=sample_start_t,
                    ed_shape_init=str(ed_shape_init),
                    ed_shape_init_rho=float(ed_shape_init_rho),
                    ed_shape_density_threshold=float(ed_shape_density_threshold),
                    ed_shape_density_power=float(ed_shape_density_power),
                    ed_shape_jitter_sigma=float(ed_shape_jitter_sigma),
                    ed_shape_min_atom_distance=float(ed_shape_min_atom_distance),
                    ed_shape_max_support_voxels=int(ed_shape_max_support_voxels),
                    ed_shape_max_attempts=int(ed_shape_max_attempts),
                    ed_shape_rms_clip=float(ed_shape_rms_clip),
                    ed_shape_protein_rejection=bool(ed_shape_protein_rejection),
                    ed_shape_protein_margin=float(ed_shape_protein_margin),
                    ed_shape_reject_fixed_atoms=bool(ed_shape_reject_fixed_atoms),
                    v119_masked_fragment_generation=masked_reference is not None,
                    v119_reference_x=(None if masked_reference is None else masked_reference["reference_x"]),
                    v119_reference_h=(None if masked_reference is None else masked_reference["reference_h"]),
                    v119_reference_edge_type=(None if masked_reference is None else masked_reference["reference_edge_type"]),
                    v119_fixed_mask=(None if masked_reference is None else masked_reference["fixed_mask"]),
                    v119_restore_boundary_edges=bool(masked_restore_boundary_edges),
                    v119_inpaint_init_reference=bool(masked_inpaint_init_reference),
                    v119_inpaint_start_t=masked_inpaint_start_t,
                    v119_inpaint_discrete_init=str(masked_inpaint_discrete_init),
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


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _assert_route_isolation(cfg: dict[str, Any]) -> None:
    """Fail fast for clean-route configs if legacy experiment switches are enabled."""
    route = str(cfg.get("route_isolation", "")).strip().lower()
    if route not in {"v310_true_ed_scaffold_clean", "v310_clean"}:
        return

    data_cfg = cfg.get("data", {}) or {}
    model_cfg = cfg.get("model", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    errors: list[str] = []

    def forbid_bool(section_name: str, section: dict[str, Any], key: str) -> None:
        if _as_bool(section.get(key, False)):
            errors.append(f"{section_name}.{key} must be false for {route}")

    def require_bool(section_name: str, section: dict[str, Any], key: str, expected: bool) -> None:
        if _as_bool(section.get(key, False)) is not bool(expected):
            errors.append(f"{section_name}.{key} must be {expected} for {route}")

    def forbid_nonzero(section_name: str, section: dict[str, Any], key: str) -> None:
        value = section.get(key, 0.0)
        if value is None:
            return
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            errors.append(f"{section_name}.{key} must be numeric zero for {route}; got {value!r}")
            return
        if abs(numeric) > 1.0e-12:
            errors.append(f"{section_name}.{key} must be 0 for {route}; got {numeric}")

    def require_value(section_name: str, section: dict[str, Any], key: str, expected: Any) -> None:
        value = section.get(key)
        if str(value).strip().lower() != str(expected).strip().lower():
            errors.append(f"{section_name}.{key} must be {expected!r} for {route}; got {value!r}")

    require_bool("data", data_cfg, "enable_masked_fragment_training", True)
    require_value("data", data_cfg, "masked_fragment_mask_mode", "murcko_fixed")
    require_value("data", data_cfg, "protein_atom_coord_frame", "model_centered")
    for key in (
        "enable_property_condition",
        "enable_motif_labels",
        "enable_graph_fragment_labels",
        "aromatic_bond_labels_from_rdkit",
    ):
        forbid_bool("data", data_cfg, key)

    for key in (
        "enable_atom_count_adapter",
        "enable_topology_refiner",
        "enable_graph_prior_logit_adapter",
        "enable_aromatic_logit_adapter",
        "enable_property_condition",
        "enable_motif_prediction",
        "enable_motif_topology_bias",
        "enable_pocket_control_branch",
        "enable_pocket_rbf_control",
        "enable_pocket_rbf_coord_control",
        "enable_pocket_rbf_layerwise_coord_control",
        "enable_rigid_pose_head",
    ):
        forbid_bool("model", model_cfg, key)
    require_value("model", model_cfg, "sample_step_mode", "posterior")
    require_value("model", model_cfg, "discrete_sample_impl", "fixed_gumbel")
    for key in (
        "ed_shape_noise_aug_prob",
        "clash_biased_noising_prob",
        "discrete_train_fixed_prob",
        "discrete_train_no_bond_edge_prob",
        "discrete_train_self_condition_prob",
        "w_tail_atom_protein_clash",
        "w_atom_protein_projection_consistency",
        "w_fragment_scaffold_node_ce",
        "w_fragment_scaffold_bond_ce",
        "w_fragment_aromatic_bond_ce",
        "w_aromatic_vs_single_margin",
        "w_hetero_vs_carbon_margin",
        "w_aromatic_positive_bce",
        "w_aromatic_full_graph_bce",
        "w_motif_prediction",
        "w_global_graph_distribution",
    ):
        forbid_nonzero("model", model_cfg, key)

    require_bool("train", train_cfg, "enable_protein_condition", True)
    require_bool("train", train_cfg, "zero_ligand_density", False)
    require_bool("train", train_cfg, "val_sample_save_raw", True)
    require_bool("train", train_cfg, "val_sample_masked_fragment_generation", True)
    require_bool("train", train_cfg, "val_sample_masked_restore_boundary_edges", False)
    require_bool("train", train_cfg, "val_sample_masked_inpaint_init_reference", False)
    require_value("train", train_cfg, "val_sample_masked_inpaint_discrete_init", "random")
    require_value("train", train_cfg, "val_sample_ed_shape_init", "none")
    require_value("train", train_cfg, "val_sample_step_mode", "posterior")
    for key in (
        "val_sample_pocket_guidance",
        "val_sample_clashsafe_guidance",
        "val_sample_atom_clash_projection",
    ):
        forbid_bool("train", train_cfg, key)
    forbid_nonzero("train", train_cfg, "val_sample_edge_distance_prior_strength")

    trainable_keywords = train_cfg.get("trainable_param_keywords", None)
    if trainable_keywords not in (None, [], ""):
        errors.append("train.trainable_param_keywords must be empty/null for clean full-route finetuning")

    if errors:
        detail = "\n  - ".join(errors)
        raise ValueError(f"Route isolation check failed for {route}:\n  - {detail}")
    print(f"Route isolation check passed: {route}")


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

    _assert_route_isolation(cfg)

    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    device = torch.device(cfg.get("device", "cuda:0"))

    loader, val_loader, num_train_items, num_val_items = _build_loaders(cfg, seed)
    model = _build_model(cfg).to(device)
    ema_model = _build_ema_model(model).to(device)

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    data_cfg = cfg.get("data", {}) or {}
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
        print(f"Trainable parameter filter active | keywords={keywords} | trainable={num_trainable} | frozen={num_frozen}")
    lr_overrides = train_cfg.get("param_group_lr_overrides", None) or {}
    base_lr = float(train_cfg.get("lr", 1e-4))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    if lr_overrides:
        grouped: dict[float, list[torch.nn.Parameter]] = {}
        grouped_counts: dict[float, int] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            matched_lr = base_lr
            for kw, ov_lr in lr_overrides.items():
                if str(kw) in name:
                    matched_lr = float(ov_lr)
                    break
            grouped.setdefault(matched_lr, []).append(param)
            grouped_counts[matched_lr] = grouped_counts.get(matched_lr, 0) + int(param.numel())
        param_groups = [{"params": ps, "lr": glr} for glr, ps in grouped.items()]
        print(f"Differential LR groups active | { {f'{k:.2e}': v for k, v in grouped_counts.items()} }", flush=True)
        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=base_lr,
            weight_decay=wd,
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
        resume_model_from_ema = bool(train_cfg.get("resume_model_from_ema", False))
        resume_model_state = (
            resume_state["model_ema"]
            if resume_model_from_ema and resume_state.get("model_ema") is not None
            else resume_state["model"]
        )
        missing_model, skipped_model = _load_state_dict_allow_shape_extension(model, resume_model_state)
        if bool(train_cfg.get("audit_v12_resume", False)):
            assert resume_model_from_ema and resume_state.get("model_ema") is not None
            assert not skipped_model, skipped_model
            exact = extended = 0
            for name, parameter in model.named_parameters():
                if name not in resume_model_state:
                    if name.startswith(("atom_count_adapter", "atom_count_stats_proj.")) and not model.enable_atom_count_adapter:
                        assert not parameter.requires_grad, name
                        continue
                    assert name.startswith(("pocket_", "protein_", "denoiser.pocket_")) or not parameter.requires_grad, name
                    continue
                source = resume_model_state[name].to(parameter.device, parameter.dtype)
                if source.shape == parameter.shape:
                    assert torch.equal(source, parameter), name
                    exact += 1
                else:
                    slices = tuple(slice(0, extent) for extent in source.shape)
                    assert torch.equal(parameter[slices], source), name
                    assert int(torch.count_nonzero(parameter)) == int(torch.count_nonzero(source)), name
                    extended += 1
            assert exact > 0
            assert model.discrete_train_fixed_prob == 1.0
            assert all(diffuser.sample_impl == "fixed_gumbel" for diffuser in (model.node_diffuser, model.edge_diffuser))
            print(f"V12 EMA parameter audit | exact={exact} extended={extended} new={missing_model}", flush=True)
        if missing_model or skipped_model:
            print(f"Resume model load | missing={len(missing_model)} skipped={len(skipped_model)}")
        if bool(train_cfg.get("init_protein_enc_from_density_enc", False)):
            model.protein_enc.load_state_dict(model.density_enc.state_dict(), strict=True)
            print("V2 init: copied pretrained density_enc weights into protein_enc.", flush=True)
        if bool(train_cfg.get("zero_init_pocket_fusion_out", False)):
            with torch.no_grad():
                last_conv = None
                for mod in model.pocket_fusion.modules():
                    if isinstance(mod, torch.nn.Conv3d):
                        last_conv = mod
                if last_conv is not None:
                    last_conv.weight.zero_()
                    if last_conv.bias is not None:
                        last_conv.bias.zero_()
                    print("V2 init: zero-initialized pocket_fusion output Conv3d (ControlNet Step-0 identity).", flush=True)
        if train_cfg.get("reset_pocket_gate_value", None) is not None and hasattr(model, "pocket_gate"):
            gate_v = float(train_cfg["reset_pocket_gate_value"])
            with torch.no_grad():
                model.pocket_gate.fill_(gate_v)
            print(f"V2 init: reset pocket_gate to {gate_v}.", flush=True)
        if train_cfg.get("reset_v3_branch_gates", None) is not None:
            gmap = dict(train_cfg["reset_v3_branch_gates"])
            with torch.no_grad():
                if "pocket_rbf_control" in gmap and hasattr(model, "pocket_rbf_control"):
                    model.pocket_rbf_control.gate.fill_(float(gmap["pocket_rbf_control"]))
                    for lyr in model.pocket_rbf_control.node_layers:
                        lyr.weight.zero_()
                        if lyr.bias is not None:
                            lyr.bias.zero_()
                    print(f"V3 init: reset pocket_rbf_control.gate={gmap['pocket_rbf_control']} + zero-init node_layers.", flush=True)
                if "rigid_pose_head" in gmap and hasattr(model, "rigid_pose_head"):
                    model.rigid_pose_head.gate.fill_(float(gmap["rigid_pose_head"]))
                    model.rigid_pose_head.graph_mlp[-1].weight.zero_()
                    model.rigid_pose_head.graph_mlp[-1].bias.zero_()
                    print(f"V3 init: reset rigid_pose_head.gate={gmap['rigid_pose_head']} + zero-init output.", flush=True)
                if "pocket_rbf_layerwise_coord_control" in gmap and hasattr(model, "pocket_rbf_layerwise_coord_control"):
                    model.pocket_rbf_layerwise_coord_control.gate.fill_(float(gmap["pocket_rbf_layerwise_coord_control"]))
                    print(f"V3 init: reset pocket_rbf_layerwise_coord_control.gate={gmap['pocket_rbf_layerwise_coord_control']}.", flush=True)
                if "pocket_rbf_coord_control" in gmap and hasattr(model, "pocket_rbf_coord_control"):
                    model.pocket_rbf_coord_control.gate.fill_(float(gmap["pocket_rbf_coord_control"]))
                    print(f"V3 init: reset pocket_rbf_coord_control.gate={gmap['pocket_rbf_coord_control']}.", flush=True)
        if resume_model_from_ema:
            ema_model.load_state_dict(model.state_dict(), strict=True)
            print("Initialized trainable model from resume checkpoint EMA weights and copied it to EMA.")
        elif resume_state.get("model_ema") is not None:
            missing_ema, skipped_ema = _load_state_dict_allow_shape_extension(ema_model, resume_state["model_ema"])
            if missing_ema or skipped_ema:
                print(f"Resume EMA load | missing={len(missing_ema)} skipped={len(skipped_ema)}")
        else:
            missing_ema, skipped_ema = _load_state_dict_allow_shape_extension(ema_model, resume_state["model"])
            if missing_ema or skipped_ema:
                print(f"Resume EMA load-from-model | missing={len(missing_ema)} skipped={len(skipped_ema)}")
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

    lr_scheduler = None
    if str(train_cfg.get("lr_schedule", "constant")).lower() == "cosine":
        total_epochs_cfg = int(train_cfg.get("epochs", 15))
        steps_per_ep = max(1, len(loader))
        total_steps = max(1, total_epochs_cfg * steps_per_ep)
        warmup_steps = max(1, int(float(train_cfg.get("lr_warmup_epochs", 1.0)) * steps_per_ep))
        min_ratio = float(train_cfg.get("lr_min_ratio", 0.05))
        import math as _math
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + _math.cos(_math.pi * prog))
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        print(f"V2 cosine LR scheduler enabled | total_steps={total_steps} warmup_steps={warmup_steps} min_ratio={min_ratio}", flush=True)

    sw_run = _maybe_init_swanlab(
        enabled=enable_swanlab,
        cfg=cfg,
        out_dir=out_dir,
        resume_ckpt_state=resume_state,
        resume=bool(resume_ckpt and swanlab_resume),
    )
    print(f"Loaded {num_train_items} training samples")
    print(f"Loaded {num_val_items} validation samples")
    print(f"Training on device {device}")

    epochs = int(train_cfg.get("epochs", 20))
    steps_per_epoch = len(loader)
    val_steps = len(val_loader)
    batch_size = int(train_cfg.get("batch_size", 32))
    loader_num_workers = int(data_cfg.get("num_workers", 4))
    loader_pin_memory = bool(data_cfg.get("pin_memory", True))
    loader_persistent_workers = bool(data_cfg.get("persistent_workers", loader_num_workers > 0))
    loader_prefetch_factor = data_cfg.get("prefetch_factor", None)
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
    val_sample_masked_fragment_generation = bool(train_cfg.get("val_sample_masked_fragment_generation", False))
    val_sample_masked_restore_boundary_edges = bool(train_cfg.get("val_sample_masked_restore_boundary_edges", True))
    val_sample_masked_inpaint_init_reference = bool(train_cfg.get("val_sample_masked_inpaint_init_reference", False))
    val_sample_masked_inpaint_start_t = train_cfg.get("val_sample_masked_inpaint_start_t", None)
    val_sample_masked_inpaint_discrete_init = str(train_cfg.get("val_sample_masked_inpaint_discrete_init", "noisy_reference"))
    val_sample_start_t = train_cfg.get("val_sample_start_t", None)
    val_sample_ed_shape_init = str(train_cfg.get("val_sample_ed_shape_init", "none"))
    val_sample_ed_shape_init_rho = float(train_cfg.get("val_sample_ed_shape_init_rho", 0.0))
    val_sample_ed_shape_density_threshold = float(train_cfg.get("val_sample_ed_shape_density_threshold", model_cfg.get("ed_shape_noise_aug_density_threshold", 0.20)))
    val_sample_ed_shape_density_power = float(train_cfg.get("val_sample_ed_shape_density_power", model_cfg.get("ed_shape_noise_aug_density_power", 1.5)))
    val_sample_ed_shape_jitter_sigma = float(train_cfg.get("val_sample_ed_shape_jitter_sigma", model_cfg.get("ed_shape_noise_aug_jitter_sigma", 0.25)))
    val_sample_ed_shape_min_atom_distance = float(train_cfg.get("val_sample_ed_shape_min_atom_distance", model_cfg.get("ed_shape_noise_aug_min_atom_distance", 0.8)))
    val_sample_ed_shape_max_support_voxels = int(train_cfg.get("val_sample_ed_shape_max_support_voxels", model_cfg.get("ed_shape_noise_aug_max_support_voxels", 4096)))
    val_sample_ed_shape_max_attempts = int(train_cfg.get("val_sample_ed_shape_max_attempts", model_cfg.get("ed_shape_noise_aug_max_attempts", 64)))
    val_sample_ed_shape_rms_clip = float(train_cfg.get("val_sample_ed_shape_rms_clip", model_cfg.get("ed_shape_noise_aug_rms_clip", 1.5)))
    val_sample_ed_shape_protein_rejection = bool(train_cfg.get("val_sample_ed_shape_protein_rejection", model_cfg.get("ed_shape_noise_aug_protein_rejection", True)))
    val_sample_ed_shape_protein_margin = float(train_cfg.get("val_sample_ed_shape_protein_margin", model_cfg.get("ed_shape_noise_aug_protein_margin", 0.3)))
    val_sample_ed_shape_reject_fixed_atoms = bool(train_cfg.get("val_sample_ed_shape_reject_fixed_atoms", True))
    checkpoint_every = max(int(train_cfg.get("checkpoint_every", 1)), 1)
    save_last = bool(train_cfg.get("checkpoint_save_last", True))

    w_pos = float(model_cfg.get("w_pos", 1.0))
    w_node = float(model_cfg.get("w_node", 5.0))
    w_edge = float(model_cfg.get("w_edge", 30.0))
    w_edge_dist = float(model_cfg.get("w_edge_dist", 0.0))
    edge_dist_backprop_to_coords = bool(model_cfg.get("edge_dist_backprop_to_coords", False))
    w_min_dist = float(model_cfg.get("w_min_dist", 0.0))
    w_valence = float(model_cfg.get("w_valence", 0.0))
    w_bond_budget = float(model_cfg.get("w_bond_budget", 0.0))
    w_global_graph_distribution = float(model_cfg.get("w_global_graph_distribution", 0.0))
    global_graph_hetero_weight = float(model_cfg.get("global_graph_hetero_weight", 1.0))
    global_graph_aromatic_bond_weight = float(model_cfg.get("global_graph_aromatic_bond_weight", 2.0))
    global_graph_single_bond_weight = float(model_cfg.get("global_graph_single_bond_weight", 1.0))
    global_graph_ring_excess_weight = float(model_cfg.get("global_graph_ring_excess_weight", 0.5))
    global_graph_hetero_target = float(model_cfg.get("global_graph_hetero_target", 0.30))
    global_graph_aromatic_bond_target = float(model_cfg.get("global_graph_aromatic_bond_target", 0.40))
    global_graph_single_bond_target = float(model_cfg.get("global_graph_single_bond_target", 0.52))
    global_graph_ring_excess_min = float(model_cfg.get("global_graph_ring_excess_min", 0.04))
    global_graph_ring_excess_max = float(model_cfg.get("global_graph_ring_excess_max", 0.22))
    w_bond_length_geometry = float(model_cfg.get("w_bond_length_geometry", 0.0))
    bond_length_geometry_rel_tol = float(model_cfg.get("bond_length_geometry_rel_tol", 0.12))
    bond_length_geometry_abs_tol = float(model_cfg.get("bond_length_geometry_abs_tol", 0.08))
    bond_length_geometry_min_prob = float(model_cfg.get("bond_length_geometry_min_prob", 0.0))
    bond_length_geometry_use_true_bonds = bool(model_cfg.get("bond_length_geometry_use_true_bonds", True))
    bond_length_geometry_short_weight = float(model_cfg.get("bond_length_geometry_short_weight", 2.0))
    bond_length_geometry_long_weight = float(model_cfg.get("bond_length_geometry_long_weight", 1.0))
    bond_geometry_t_gate_start_t = int(model_cfg.get("bond_geometry_t_gate_start_t", 700))
    bond_geometry_t_gate_full_t = int(model_cfg.get("bond_geometry_t_gate_full_t", 250))
    bond_geometry_t_gate_min_weight = float(model_cfg.get("bond_geometry_t_gate_min_weight", 0.20))
    w_local_pair_geometry = float(model_cfg.get("w_local_pair_geometry", 0.0))
    local_pair_geometry_hops = int(model_cfg.get("local_pair_geometry_hops", 2))
    local_pair_geometry_rel_tol = float(model_cfg.get("local_pair_geometry_rel_tol", 0.08))
    local_pair_geometry_abs_tol = float(model_cfg.get("local_pair_geometry_abs_tol", 0.05))
    local_pair_geometry_max_pairs_per_graph = int(model_cfg.get("local_pair_geometry_max_pairs_per_graph", 512))
    local_pair_geometry_t_gate_start_t = int(model_cfg.get("local_pair_geometry_t_gate_start_t", 700))
    local_pair_geometry_t_gate_full_t = int(model_cfg.get("local_pair_geometry_t_gate_full_t", 150))
    local_pair_geometry_t_gate_min_weight = float(model_cfg.get("local_pair_geometry_t_gate_min_weight", 0.20))
    w_single_like_double = float(model_cfg.get("w_single_like_double", 0.0))
    single_like_double_margin = float(model_cfg.get("single_like_double_margin", 0.04))
    single_like_double_temperature = float(model_cfg.get("single_like_double_temperature", 0.03))
    single_like_double_include_cn = bool(model_cfg.get("single_like_double_include_cn", True))
    single_like_double_backprop_to_coords = bool(model_cfg.get("single_like_double_backprop_to_coords", False))
    single_like_double_t_gate_start_t = int(model_cfg.get("single_like_double_t_gate_start_t", 300))
    single_like_double_t_gate_full_t = int(model_cfg.get("single_like_double_t_gate_full_t", 0))
    single_like_double_t_gate_min_weight = float(model_cfg.get("single_like_double_t_gate_min_weight", 0.0))
    w_generated_true_bond_ce = float(model_cfg.get("w_generated_true_bond_ce", 0.0))
    w_boundary_true_bond_ce = float(model_cfg.get("w_boundary_true_bond_ce", 0.0))
    w_generated_degree_recall = float(model_cfg.get("w_generated_degree_recall", 0.0))
    w_true_positive_bond_ce = float(model_cfg.get("w_true_positive_bond_ce", 0.0))
    true_positive_bond_ce_alpha = model_cfg.get("true_positive_bond_ce_alpha", None)
    true_positive_bond_ce_t_gate_start_t = int(model_cfg.get("true_positive_bond_ce_t_gate_start_t", 300))
    true_positive_bond_ce_t_gate_full_t = int(model_cfg.get("true_positive_bond_ce_t_gate_full_t", 0))
    true_positive_bond_ce_t_gate_min_weight = float(
        model_cfg.get("true_positive_bond_ce_t_gate_min_weight", 0.0)
    )
    w_true_hetero_node_ce = float(model_cfg.get("w_true_hetero_node_ce", 0.0))
    true_hetero_node_ce_alpha = model_cfg.get("true_hetero_node_ce_alpha", None)
    true_hetero_node_ce_t_gate_start_t = int(model_cfg.get("true_hetero_node_ce_t_gate_start_t", 300))
    true_hetero_node_ce_t_gate_full_t = int(model_cfg.get("true_hetero_node_ce_t_gate_full_t", 0))
    true_hetero_node_ce_t_gate_min_weight = float(
        model_cfg.get("true_hetero_node_ce_t_gate_min_weight", 0.0)
    )
    w_aromatic_vs_single_margin = float(model_cfg.get("w_aromatic_vs_single_margin", 0.0))
    aromatic_vs_single_margin = float(model_cfg.get("aromatic_vs_single_margin", 1.0))
    aromatic_margin_t_gate_start_t = int(model_cfg.get("aromatic_margin_t_gate_start_t", 320))
    aromatic_margin_t_gate_full_t = int(model_cfg.get("aromatic_margin_t_gate_full_t", 0))
    aromatic_margin_t_gate_min_weight = float(model_cfg.get("aromatic_margin_t_gate_min_weight", 0.0))
    w_hetero_vs_carbon_margin = float(model_cfg.get("w_hetero_vs_carbon_margin", 0.0))
    hetero_vs_carbon_margin = float(model_cfg.get("hetero_vs_carbon_margin", 1.0))
    hetero_margin_t_gate_start_t = int(model_cfg.get("hetero_margin_t_gate_start_t", 320))
    hetero_margin_t_gate_full_t = int(model_cfg.get("hetero_margin_t_gate_full_t", 0))
    hetero_margin_t_gate_min_weight = float(model_cfg.get("hetero_margin_t_gate_min_weight", 0.0))
    w_aromatic_positive_bce = float(model_cfg.get("w_aromatic_positive_bce", 0.0))
    aromatic_positive_bce_pos_weight = float(model_cfg.get("aromatic_positive_bce_pos_weight", 8.0))
    aromatic_positive_bce_t_gate_start_t = int(model_cfg.get("aromatic_positive_bce_t_gate_start_t", 360))
    aromatic_positive_bce_t_gate_full_t = int(model_cfg.get("aromatic_positive_bce_t_gate_full_t", 0))
    aromatic_positive_bce_t_gate_min_weight = float(
        model_cfg.get("aromatic_positive_bce_t_gate_min_weight", 0.0)
    )
    w_aromatic_full_graph_bce = float(model_cfg.get("w_aromatic_full_graph_bce", 0.0))
    aromatic_full_graph_bce_pos_weight = float(model_cfg.get("aromatic_full_graph_bce_pos_weight", 6.0))
    aromatic_full_graph_bce_neg_pos_ratio = float(model_cfg.get("aromatic_full_graph_bce_neg_pos_ratio", 16.0))
    aromatic_full_graph_bce_negative_min_prob = float(
        model_cfg.get("aromatic_full_graph_bce_negative_min_prob", 0.01)
    )
    aromatic_full_graph_bce_negative_mask_mode = str(
        model_cfg.get("aromatic_full_graph_bce_negative_mask_mode", "outside_aromatic_atom_pair")
    )
    aromatic_full_graph_bce_t_gate_start_t = int(model_cfg.get("aromatic_full_graph_bce_t_gate_start_t", 360))
    aromatic_full_graph_bce_t_gate_full_t = int(model_cfg.get("aromatic_full_graph_bce_t_gate_full_t", 0))
    aromatic_full_graph_bce_t_gate_min_weight = float(
        model_cfg.get("aromatic_full_graph_bce_t_gate_min_weight", 0.0)
    )
    w_true_degree_recall = float(model_cfg.get("w_true_degree_recall", 0.0))
    true_degree_recall_t_gate_start_t = int(model_cfg.get("true_degree_recall_t_gate_start_t", 300))
    true_degree_recall_t_gate_full_t = int(model_cfg.get("true_degree_recall_t_gate_full_t", 0))
    true_degree_recall_t_gate_min_weight = float(
        model_cfg.get("true_degree_recall_t_gate_min_weight", 0.0)
    )
    w_fragment_scaffold_node_ce = float(model_cfg.get("w_fragment_scaffold_node_ce", 0.0))
    w_fragment_scaffold_bond_ce = float(model_cfg.get("w_fragment_scaffold_bond_ce", 0.0))
    w_fragment_aromatic_bond_ce = float(model_cfg.get("w_fragment_aromatic_bond_ce", 0.0))
    fragment_aromatic_bond_mask_mode = str(model_cfg.get("fragment_aromatic_bond_mask_mode", "label4"))
    fragment_aux_t_gate_start_t = int(model_cfg.get("fragment_aux_t_gate_start_t", 260))
    fragment_aux_t_gate_full_t = int(model_cfg.get("fragment_aux_t_gate_full_t", 0))
    fragment_aux_t_gate_min_weight = float(model_cfg.get("fragment_aux_t_gate_min_weight", 0.05))
    w_pred_cycle_aromaticity = float(model_cfg.get("w_pred_cycle_aromaticity", 0.0))
    pred_cycle_aromaticity_target = float(model_cfg.get("pred_cycle_aromaticity_target", 0.55))
    pred_cycle_aromaticity_min_bond_prob = float(
        model_cfg.get("pred_cycle_aromaticity_min_bond_prob", 0.35)
    )
    pred_cycle_aromaticity_min_cycle_size = int(model_cfg.get("pred_cycle_aromaticity_min_cycle_size", 5))
    pred_cycle_aromaticity_max_cycle_size = int(model_cfg.get("pred_cycle_aromaticity_max_cycle_size", 6))
    pred_cycle_aromaticity_max_path_len = int(model_cfg.get("pred_cycle_aromaticity_max_path_len", 6))
    pred_cycle_aromaticity_t_gate_start_t = int(
        model_cfg.get("pred_cycle_aromaticity_t_gate_start_t", 300)
    )
    pred_cycle_aromaticity_t_gate_full_t = int(model_cfg.get("pred_cycle_aromaticity_t_gate_full_t", 0))
    pred_cycle_aromaticity_t_gate_min_weight = float(
        model_cfg.get("pred_cycle_aromaticity_t_gate_min_weight", 0.05)
    )
    w_size = float(model_cfg.get("w_size", 1.0))
    w_size_oversize = float(model_cfg.get("w_size_oversize", 0.0))
    w_size_distance = float(model_cfg.get("w_size_distance", 0.0))
    size_oversize_margin = float(model_cfg.get("size_oversize_margin", 0.0))
    size_distance_power = float(model_cfg.get("size_distance_power", 1.0))
    size_distance_over_weight = float(model_cfg.get("size_distance_over_weight", 1.0))
    size_distance_under_weight = float(model_cfg.get("size_distance_under_weight", 1.0))
    w_motif_prediction = float(model_cfg.get("w_motif_prediction", 0.0))
    w_pocket_clash = float(model_cfg.get("w_pocket_clash", 0.0))
    w_pocket_contact = float(model_cfg.get("w_pocket_contact", 0.0))
    w_pocket_boundary = float(model_cfg.get("w_pocket_boundary", 0.0))
    w_atom_protein_clash = float(model_cfg.get("w_atom_protein_clash", 0.0))
    w_tail_atom_protein_clash = float(model_cfg.get("w_tail_atom_protein_clash", 0.0))
    w_protein_vdw_sdf_clash = float(model_cfg.get("w_protein_vdw_sdf_clash", 0.0))
    pocket_clash_tolerance = float(model_cfg.get("pocket_clash_tolerance", 0.05))
    pocket_contact_target = float(model_cfg.get("pocket_contact_target", 0.15))
    pocket_contact_top_fraction = float(model_cfg.get("pocket_contact_top_fraction", 0.25))
    atom_protein_clash_margin = float(model_cfg.get("atom_protein_clash_margin", 0.25))
    protein_vdw_sdf_target_distance = float(model_cfg.get("protein_vdw_sdf_target_distance", 0.0))
    protein_vdw_sdf_power = float(model_cfg.get("protein_vdw_sdf_power", 2.0))
    clash_biased_noising_prob = float(model_cfg.get("clash_biased_noising_prob", 0.0))
    clash_biased_noising_min_t = int(model_cfg.get("clash_biased_noising_min_t", 50))
    clash_biased_noising_max_t = int(model_cfg.get("clash_biased_noising_max_t", 450))
    clash_biased_noising_atom_fraction = float(model_cfg.get("clash_biased_noising_atom_fraction", 0.30))
    clash_biased_noising_neighbor_hops = int(model_cfg.get("clash_biased_noising_neighbor_hops", 1))
    clash_biased_noising_push_distance = float(model_cfg.get("clash_biased_noising_push_distance", 0.65))
    clash_biased_noising_jitter_sigma = float(model_cfg.get("clash_biased_noising_jitter_sigma", 0.05))
    clash_biased_noising_margin = float(model_cfg.get("clash_biased_noising_margin", atom_protein_clash_margin))
    decoupled_pos_loss = bool(model_cfg.get("decoupled_pos_loss", False))
    decoupled_pos_noising = bool(model_cfg.get("decoupled_pos_noising", False))
    decoupled_center_noise_scale = float(model_cfg.get("decoupled_center_noise_scale", 1.0))
    decoupled_structure_noise_scale = float(model_cfg.get("decoupled_structure_noise_scale", 1.0))
    center_shift_noising_prob = float(model_cfg.get("center_shift_noising_prob", 0.0))
    center_shift_noising_sigma = float(model_cfg.get("center_shift_noising_sigma", 0.0))
    center_shift_noising_min_t = int(model_cfg.get("center_shift_noising_min_t", 0))
    center_shift_noising_max_t = model_cfg.get("center_shift_noising_max_t", None)
    center_shift_noising_max_t = int(center_shift_noising_max_t) if center_shift_noising_max_t is not None else None
    rigid_pose_noising_prob = float(model_cfg.get("rigid_pose_noising_prob", 0.0))
    rigid_pose_noising_translate_sigma = float(model_cfg.get("rigid_pose_noising_translate_sigma", 0.0))
    rigid_pose_noising_rotate_deg = float(model_cfg.get("rigid_pose_noising_rotate_deg", 0.0))
    rigid_pose_noising_min_t = int(model_cfg.get("rigid_pose_noising_min_t", 0))
    rigid_pose_noising_max_t = model_cfg.get("rigid_pose_noising_max_t", None)
    rigid_pose_noising_max_t = int(rigid_pose_noising_max_t) if rigid_pose_noising_max_t is not None else None
    w_center_pos = float(model_cfg.get("w_center_pos", 1.0))
    w_structure_pos = float(model_cfg.get("w_structure_pos", 1.0))
    renoise_recovery_prob = float(model_cfg.get("renoise_recovery_prob", 0.0))
    renoise_recovery_min_t = int(model_cfg.get("renoise_recovery_min_t", 0))
    renoise_recovery_max_t = int(model_cfg.get("renoise_recovery_max_t", 180))
    renoise_recovery_whole_pose_prob = float(model_cfg.get("renoise_recovery_whole_pose_prob", 0.35))
    renoise_recovery_atom_fraction = float(model_cfg.get("renoise_recovery_atom_fraction", 0.25))
    renoise_recovery_neighbor_hops = int(model_cfg.get("renoise_recovery_neighbor_hops", 1))
    renoise_recovery_inward_distance = float(model_cfg.get("renoise_recovery_inward_distance", 0.35))
    renoise_recovery_local_push_distance = float(model_cfg.get("renoise_recovery_local_push_distance", 0.45))
    renoise_recovery_jitter_sigma = float(model_cfg.get("renoise_recovery_jitter_sigma", 0.03))
    renoise_recovery_margin = float(model_cfg.get("renoise_recovery_margin", atom_protein_clash_margin))
    tail_clash_density_threshold = float(model_cfg.get("tail_clash_density_threshold", 0.25))
    tail_clash_density_gamma = float(model_cfg.get("tail_clash_density_gamma", 1.0))
    tail_clash_margin = float(model_cfg.get("tail_clash_margin", 0.35))
    node_focal_alpha = model_cfg.get("node_focal_alpha", None)
    node_focal_gamma = float(model_cfg.get("node_focal_gamma", 0.0))
    edge_focal_alpha = model_cfg.get("edge_focal_alpha", None)
    edge_focal_gamma = float(model_cfg.get("edge_focal_gamma", 0.0))
    disc_mode = str(model_cfg.get("disc_loss_time_weight", "linear"))
    disc_w_min = float(model_cfg.get("disc_loss_time_weight_min", 0.2))
    disc_w_max = float(model_cfg.get("disc_loss_time_weight_max", 1.0))
    timestep_sampling = str(model_cfg.get("train_timestep_sampling", "uniform"))
    timestep_low_prob = float(model_cfg.get("train_timestep_low_prob", 0.0))
    timestep_low_min_t = int(model_cfg.get("train_timestep_low_min_t", 0))
    timestep_low_max_t = model_cfg.get("train_timestep_low_max_t", None)
    timestep_low_max_t = int(timestep_low_max_t) if timestep_low_max_t is not None else None
    enable_protein_condition = bool(train_cfg.get("enable_protein_condition", False))
    zero_ligand_density = bool(train_cfg.get("zero_ligand_density", False))
    ligand_ed_blur_aug_enabled = bool(train_cfg.get("ligand_ed_blur_aug_enabled", False))
    ligand_ed_blur_aug_epoch_probs = [
        float(value) for value in train_cfg.get("ligand_ed_blur_aug_epoch_probs", [0.0])
    ]
    ligand_ed_blur_aug_sigma_values = [
        float(value) for value in train_cfg.get("ligand_ed_blur_aug_sigma_values", [1.5])
    ]
    ligand_ed_blur_aug_sigma_weights = [
        float(value) for value in train_cfg.get("ligand_ed_blur_aug_sigma_weights", [1.0])
    ]
    ligand_ed_predstyle_aug_enabled = bool(train_cfg.get("ligand_ed_predstyle_aug_enabled", False))
    ligand_ed_predstyle_aug_epoch_probs = [
        float(value) for value in train_cfg.get("ligand_ed_predstyle_aug_epoch_probs", [0.0])
    ]
    ligand_ed_predstyle_aug_threshold_percentiles = [
        float(value) for value in train_cfg.get("ligand_ed_predstyle_aug_threshold_percentiles", [97.0])
    ]
    ligand_ed_predstyle_aug_threshold_weights_raw = train_cfg.get(
        "ligand_ed_predstyle_aug_threshold_weights", None
    )
    ligand_ed_predstyle_aug_threshold_weights = (
        None
        if ligand_ed_predstyle_aug_threshold_weights_raw is None
        else [float(value) for value in ligand_ed_predstyle_aug_threshold_weights_raw]
    )
    ligand_ed_predstyle_aug_gamma_values = [
        float(value) for value in train_cfg.get("ligand_ed_predstyle_aug_gamma_values", [1.5])
    ]
    ligand_ed_predstyle_aug_gamma_weights_raw = train_cfg.get("ligand_ed_predstyle_aug_gamma_weights", None)
    ligand_ed_predstyle_aug_gamma_weights = (
        None
        if ligand_ed_predstyle_aug_gamma_weights_raw is None
        else [float(value) for value in ligand_ed_predstyle_aug_gamma_weights_raw]
    )
    ligand_ed_predstyle_aug_mix_values = [
        float(value) for value in train_cfg.get("ligand_ed_predstyle_aug_mix_values", [0.5])
    ]
    ligand_ed_predstyle_aug_mix_weights_raw = train_cfg.get("ligand_ed_predstyle_aug_mix_weights", None)
    ligand_ed_predstyle_aug_mix_weights = (
        None
        if ligand_ed_predstyle_aug_mix_weights_raw is None
        else [float(value) for value in ligand_ed_predstyle_aug_mix_weights_raw]
    )
    if ligand_ed_blur_aug_enabled:
        density_norm_mode = str(cfg["data"].get("density_norm_mode", "sample_max")).strip().lower()
        if density_norm_mode not in {"log1p", "none"}:
            raise ValueError("ligand ED blur augmentation requires density_norm_mode=log1p")
        if zero_ligand_density:
            raise ValueError("ligand ED blur augmentation conflicts with zero_ligand_density")
        if len(ligand_ed_blur_aug_sigma_values) != len(ligand_ed_blur_aug_sigma_weights):
            raise ValueError("ligand ED blur sigma values and weights must have equal length")
    if ligand_ed_predstyle_aug_enabled:
        density_norm_mode = str(cfg["data"].get("density_norm_mode", "sample_max")).strip().lower()
        if density_norm_mode not in {"log1p", "none"}:
            raise ValueError("ligand ED predicted-style augmentation requires density_norm_mode=log1p")
        if zero_ligand_density:
            raise ValueError("ligand ED predicted-style augmentation conflicts with zero_ligand_density")
    ligand_ed_blur_generator = torch.Generator(device=device)
    ligand_ed_blur_generator.manual_seed(seed + 100_003)
    ligand_ed_predstyle_generator = torch.Generator(device=device)
    ligand_ed_predstyle_generator.manual_seed(seed + 100_019)

    print(
        "Run config "
        f"| epochs={epochs} "
        f"| steps_per_epoch={steps_per_epoch} "
        f"| val_steps={val_steps} "
        f"| batch_size={batch_size} "
        f"| num_workers={loader_num_workers} "
        f"| pin_memory={loader_pin_memory} "
        f"| persistent_workers={loader_persistent_workers} "
        f"| prefetch_factor={loader_prefetch_factor} "
        f"| log_window={log_window} "
        f"| val_sample_every={val_sample_every} "
        f"| lr={optimizer.param_groups[0]['lr']:.2e} "
        f"| w_size={w_size:.2f} "
        f"| w_size_oversize={w_size_oversize:.2f} "
        f"| size_oversize_margin={size_oversize_margin:.2f} "
        f"| w_size_distance={w_size_distance:.2f} "
        f"| size_distance_power={size_distance_power:.2f} "
        f"| w_motif_prediction={w_motif_prediction:.2f} "
        f"| w_edge_dist={w_edge_dist:.2f} "
        f"| edge_dist_coord_grad={edge_dist_backprop_to_coords} "
        f"| w_min_dist={w_min_dist:.2f} "
        f"| w_valence={w_valence:.2f} "
        f"| w_bond_budget={w_bond_budget:.2f} "
        f"| w_global_graph_distribution={w_global_graph_distribution:.2f} "
        f"| w_bond_length_geometry={w_bond_length_geometry:.2f} "
        f"| w_local_pair_geometry={w_local_pair_geometry:.2f} "
        f"| w_single_like_double={w_single_like_double:.2f} "
        f"| w_generated_true_bond_ce={w_generated_true_bond_ce:.2f} "
        f"| w_boundary_true_bond_ce={w_boundary_true_bond_ce:.2f} "
        f"| w_generated_degree_recall={w_generated_degree_recall:.2f} "
        f"| w_true_positive_bond_ce={w_true_positive_bond_ce:.2f} "
        f"| w_true_hetero_node_ce={w_true_hetero_node_ce:.2f} "
        f"| w_aromatic_vs_single_margin={w_aromatic_vs_single_margin:.2f} "
        f"| w_hetero_vs_carbon_margin={w_hetero_vs_carbon_margin:.2f} "
        f"| w_aromatic_positive_bce={w_aromatic_positive_bce:.2f} "
        f"| w_aromatic_full_graph_bce={w_aromatic_full_graph_bce:.2f} "
        f"| aromatic_full_graph_bce_negative_mask_mode={aromatic_full_graph_bce_negative_mask_mode} "
        f"| w_true_degree_recall={w_true_degree_recall:.2f} "
        f"| w_fragment_scaffold_node_ce={w_fragment_scaffold_node_ce:.2f} "
        f"| w_fragment_scaffold_bond_ce={w_fragment_scaffold_bond_ce:.2f} "
        f"| w_fragment_aromatic_bond_ce={w_fragment_aromatic_bond_ce:.2f} "
        f"| fragment_aromatic_bond_mask_mode={fragment_aromatic_bond_mask_mode} "
        f"| w_pred_cycle_aromaticity={w_pred_cycle_aromaticity:.2f} "
        f"| w_pocket_clash={w_pocket_clash:.2f} "
        f"| w_pocket_contact={w_pocket_contact:.2f} "
        f"| w_pocket_boundary={w_pocket_boundary:.2f} "
        f"| w_atom_protein_clash={w_atom_protein_clash:.2f} "
        f"| w_tail_atom_protein_clash={w_tail_atom_protein_clash:.2f} "
        f"| w_protein_vdw_sdf_clash={w_protein_vdw_sdf_clash:.2f} "
        f"| sdf_target={protein_vdw_sdf_target_distance:.2f} "
        f"| clash_biased_noising={clash_biased_noising_prob:.2f} "
        f"| decoupled_pos={decoupled_pos_loss} "
        f"| decoupled_noising={decoupled_pos_noising} "
        f"| center_noise={decoupled_center_noise_scale:.2f} "
        f"| structure_noise={decoupled_structure_noise_scale:.2f} "
        f"| center_shift_noise={center_shift_noising_prob:.2f}@{center_shift_noising_sigma:.2f} "
        f"| rigid_pose_noise={rigid_pose_noising_prob:.2f}@{rigid_pose_noising_translate_sigma:.2f}/{rigid_pose_noising_rotate_deg:.1f}deg "
        f"| w_center_pos={w_center_pos:.2f} "
        f"| w_structure_pos={w_structure_pos:.2f} "
        f"| renoise_recovery={renoise_recovery_prob:.2f} "
        f"| t_sampling={timestep_sampling} "
        f"| t_low_prob={timestep_low_prob:.2f} "
        f"| t_low_range={timestep_low_min_t}-{timestep_low_max_t if timestep_low_max_t is not None else model.num_timesteps - 1} "
        f"| disc_self_condition={model.discrete_train_self_condition_prob:.2f}@"
        f"{model.discrete_train_self_condition_min_t}-"
        f"{model.discrete_train_self_condition_max_t if model.discrete_train_self_condition_max_t is not None else model.num_timesteps - 1} "
        f"| tail_clash_density_threshold={tail_clash_density_threshold:.2f} "
        f"| tail_clash_margin={tail_clash_margin:.2f} "
        f"| node_focal_gamma={node_focal_gamma:.2f} "
        f"| node_focal_alpha={'set' if node_focal_alpha is not None else 'none'} "
        f"| edge_focal_gamma={edge_focal_gamma:.2f} "
        f"| edge_focal_alpha={'set' if edge_focal_alpha is not None else 'dynamic_inv_freq'} "
        f"| local_radii={model_cfg.get('local_density_radii', [1.5, 3.0, 4.5])} "
        f"| ema_decay={ema_decay:.4f} "
        f"| cfg_dropout={float(model_cfg.get('cfg_dropout_prob', 0.0)):.2f} "
        f"| sample_mode={model.sample_step_mode} "
        f"| val_sample_mode={(val_sample_step_mode or model.sample_step_mode)} "
        f"| decode_pos={'on' if model.enable_decoupled_pos_diffusion else 'off'} "
        f"| decode_schedules={model.center_beta_schedule}/{model.structure_beta_schedule} "
        f"| decode_guidance_center={model.decode_guidance_center_mode}@{model.decode_guidance_center_mix:.2f} "
        f"| decode_guidance_struct={model.decode_guidance_structure_scale:.2f} "
        f"| protein_condition={'on' if enable_protein_condition else 'off'} "
        f"| pocket_adapter={'on' if bool(model_cfg.get('enable_pocket_adapter', False)) else 'off'} "
        f"| pocket_control={'on' if bool(model_cfg.get('enable_pocket_control_branch', False)) else 'off'} "
        f"| pocket_rbf={'on' if bool(model_cfg.get('enable_pocket_rbf_control', False)) else 'off'} "
        f"| pocket_rbf_coord={'on' if bool(model_cfg.get('enable_pocket_rbf_coord_control', False)) else 'off'} "
        f"| pocket_rbf_layercoord={'on' if bool(model_cfg.get('enable_pocket_rbf_layerwise_coord_control', False)) else 'off'} "
        f"| ligand_ed_blur={'on' if ligand_ed_blur_aug_enabled else 'off'} "
        f"| ligand_ed_blur_probs={ligand_ed_blur_aug_epoch_probs} "
        f"| ligand_ed_blur_sigmas={ligand_ed_blur_aug_sigma_values} "
        f"| ligand_ed_predstyle={'on' if ligand_ed_predstyle_aug_enabled else 'off'} "
        f"| ligand_ed_predstyle_probs={ligand_ed_predstyle_aug_epoch_probs} "
        f"| ligand_ed_predstyle_percentiles={ligand_ed_predstyle_aug_threshold_percentiles} "
        f"| ligand_ed_predstyle_gammas={ligand_ed_predstyle_aug_gamma_values} "
        f"| ligand_ed_predstyle_mixes={ligand_ed_predstyle_aug_mix_values} "
        f"| zero_ligand_density={'on' if zero_ligand_density else 'off'}"
    )

    global_step = 0
    total_train_start = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        ligand_ed_blur_probability = (
            epoch_schedule_value(epoch, ligand_ed_blur_aug_epoch_probs) if ligand_ed_blur_aug_enabled else 0.0
        )
        ligand_ed_predstyle_probability = (
            epoch_schedule_value(epoch, ligand_ed_predstyle_aug_epoch_probs)
            if ligand_ed_predstyle_aug_enabled
            else 0.0
        )
        ligand_ed_blur_items = 0
        ligand_ed_total_items = 0
        ligand_ed_predstyle_items = 0
        ligand_ed_predstyle_total_items = 0
        loss_sum = 0.0
        pos_sum = 0.0
        node_sum = 0.0
        edge_sum = 0.0
        edge_dist_sum = 0.0
        min_dist_sum = 0.0
        valence_sum = 0.0
        bond_budget_sum = 0.0
        global_graph_distribution_sum = 0.0
        bond_length_geometry_sum = 0.0
        local_pair_geometry_sum = 0.0
        pocket_clash_sum = 0.0
        pocket_contact_sum = 0.0
        pocket_boundary_sum = 0.0
        atom_protein_clash_sum = 0.0
        tail_atom_protein_clash_sum = 0.0
        protein_vdw_sdf_clash_sum = 0.0
        size_oversize_sum = 0.0
        size_distance_sum = 0.0
        size_sum = 0.0
        size_active_sum = 0.0
        discrete_fixed_sum = 0.0
        discrete_no_bond_edge_sum = 0.0
        epoch_start = time.time()
        loss_window = deque(maxlen=log_window)
        pos_window = deque(maxlen=log_window)
        node_window = deque(maxlen=log_window)
        edge_window = deque(maxlen=log_window)
        edge_dist_window = deque(maxlen=log_window)
        min_dist_window = deque(maxlen=log_window)
        valence_window = deque(maxlen=log_window)
        bond_budget_window = deque(maxlen=log_window)
        global_graph_distribution_window = deque(maxlen=log_window)
        bond_length_geometry_window = deque(maxlen=log_window)
        local_pair_geometry_window = deque(maxlen=log_window)
        pocket_clash_window = deque(maxlen=log_window)
        pocket_contact_window = deque(maxlen=log_window)
        pocket_boundary_window = deque(maxlen=log_window)
        atom_protein_clash_window = deque(maxlen=log_window)
        tail_atom_protein_clash_window = deque(maxlen=log_window)
        protein_vdw_sdf_clash_window = deque(maxlen=log_window)
        size_oversize_window = deque(maxlen=log_window)
        size_distance_window = deque(maxlen=log_window)
        size_window = deque(maxlen=log_window)
        discrete_fixed_window = deque(maxlen=log_window)
        discrete_no_bond_edge_window = deque(maxlen=log_window)

        progress = tqdm(
            loader,
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{epochs}",
            dynamic_ncols=True,
            leave=True,
        )

        for step, batch in enumerate(progress, start=1):
            global_step += 1
            batch = _batch_to_device(batch, device)
            if bool(zero_ligand_density):
                batch = _zero_ligand_density_in_batch(batch)
            if ligand_ed_blur_aug_enabled:
                batch.cctbx, blur_stats = augment_log1p_ligand_density(
                    batch.cctbx,
                    probability=ligand_ed_blur_probability,
                    sigma_values=ligand_ed_blur_aug_sigma_values,
                    sigma_weights=ligand_ed_blur_aug_sigma_weights,
                    generator=ligand_ed_blur_generator,
                )
                ligand_ed_blur_items += int(blur_stats["num_blurred"])
                ligand_ed_total_items += int(blur_stats["num_items"])
            if ligand_ed_predstyle_aug_enabled:
                batch.cctbx, predstyle_stats = augment_log1p_ligand_density_predstyle(
                    batch.cctbx,
                    probability=ligand_ed_predstyle_probability,
                    threshold_percentiles=ligand_ed_predstyle_aug_threshold_percentiles,
                    threshold_weights=ligand_ed_predstyle_aug_threshold_weights,
                    gamma_values=ligand_ed_predstyle_aug_gamma_values,
                    gamma_weights=ligand_ed_predstyle_aug_gamma_weights,
                    mix_values=ligand_ed_predstyle_aug_mix_values,
                    mix_weights=ligand_ed_predstyle_aug_mix_weights,
                    generator=ligand_ed_predstyle_generator,
                )
                ligand_ed_predstyle_items += int(predstyle_stats["num_predstyle"])
                ligand_ed_predstyle_total_items += int(predstyle_stats["num_items"])
            optimizer.zero_grad(set_to_none=True)

            out = model.forward_train_step(
                batch=batch,
                ligand_ed_attenuation=str(train_cfg.get("ligand_ed_attenuation", "none")),
                w_pos=w_pos,
                w_node=w_node,
                w_edge=w_edge,
                w_edge_dist=w_edge_dist,
                edge_dist_backprop_to_coords=edge_dist_backprop_to_coords,
                w_min_dist=w_min_dist,
                w_valence=w_valence,
                w_bond_budget=w_bond_budget,
                w_global_graph_distribution=w_global_graph_distribution,
                global_graph_hetero_weight=global_graph_hetero_weight,
                global_graph_aromatic_bond_weight=global_graph_aromatic_bond_weight,
                global_graph_single_bond_weight=global_graph_single_bond_weight,
                global_graph_ring_excess_weight=global_graph_ring_excess_weight,
                global_graph_hetero_target=global_graph_hetero_target,
                global_graph_aromatic_bond_target=global_graph_aromatic_bond_target,
                global_graph_single_bond_target=global_graph_single_bond_target,
                global_graph_ring_excess_min=global_graph_ring_excess_min,
                global_graph_ring_excess_max=global_graph_ring_excess_max,
                w_bond_length_geometry=w_bond_length_geometry,
                bond_length_geometry_rel_tol=bond_length_geometry_rel_tol,
                bond_length_geometry_abs_tol=bond_length_geometry_abs_tol,
                bond_length_geometry_min_prob=bond_length_geometry_min_prob,
                bond_length_geometry_use_true_bonds=bond_length_geometry_use_true_bonds,
                bond_length_geometry_short_weight=bond_length_geometry_short_weight,
                bond_length_geometry_long_weight=bond_length_geometry_long_weight,
                bond_geometry_t_gate_start_t=bond_geometry_t_gate_start_t,
                bond_geometry_t_gate_full_t=bond_geometry_t_gate_full_t,
                bond_geometry_t_gate_min_weight=bond_geometry_t_gate_min_weight,
                w_local_pair_geometry=w_local_pair_geometry,
                local_pair_geometry_hops=local_pair_geometry_hops,
                local_pair_geometry_rel_tol=local_pair_geometry_rel_tol,
                local_pair_geometry_abs_tol=local_pair_geometry_abs_tol,
                local_pair_geometry_max_pairs_per_graph=local_pair_geometry_max_pairs_per_graph,
                local_pair_geometry_t_gate_start_t=local_pair_geometry_t_gate_start_t,
                local_pair_geometry_t_gate_full_t=local_pair_geometry_t_gate_full_t,
                local_pair_geometry_t_gate_min_weight=local_pair_geometry_t_gate_min_weight,
                w_single_like_double=w_single_like_double,
                single_like_double_margin=single_like_double_margin,
                single_like_double_temperature=single_like_double_temperature,
                single_like_double_include_cn=single_like_double_include_cn,
                single_like_double_backprop_to_coords=single_like_double_backprop_to_coords,
                single_like_double_t_gate_start_t=single_like_double_t_gate_start_t,
                single_like_double_t_gate_full_t=single_like_double_t_gate_full_t,
                single_like_double_t_gate_min_weight=single_like_double_t_gate_min_weight,
                w_generated_true_bond_ce=w_generated_true_bond_ce,
                w_boundary_true_bond_ce=w_boundary_true_bond_ce,
                w_generated_degree_recall=w_generated_degree_recall,
                w_true_positive_bond_ce=w_true_positive_bond_ce,
                true_positive_bond_ce_alpha=true_positive_bond_ce_alpha,
                true_positive_bond_ce_t_gate_start_t=true_positive_bond_ce_t_gate_start_t,
                true_positive_bond_ce_t_gate_full_t=true_positive_bond_ce_t_gate_full_t,
                true_positive_bond_ce_t_gate_min_weight=true_positive_bond_ce_t_gate_min_weight,
                w_true_hetero_node_ce=w_true_hetero_node_ce,
                true_hetero_node_ce_alpha=true_hetero_node_ce_alpha,
                true_hetero_node_ce_t_gate_start_t=true_hetero_node_ce_t_gate_start_t,
                true_hetero_node_ce_t_gate_full_t=true_hetero_node_ce_t_gate_full_t,
                true_hetero_node_ce_t_gate_min_weight=true_hetero_node_ce_t_gate_min_weight,
                w_aromatic_vs_single_margin=w_aromatic_vs_single_margin,
                aromatic_vs_single_margin=aromatic_vs_single_margin,
                aromatic_margin_t_gate_start_t=aromatic_margin_t_gate_start_t,
                aromatic_margin_t_gate_full_t=aromatic_margin_t_gate_full_t,
                aromatic_margin_t_gate_min_weight=aromatic_margin_t_gate_min_weight,
                w_hetero_vs_carbon_margin=w_hetero_vs_carbon_margin,
                hetero_vs_carbon_margin=hetero_vs_carbon_margin,
                hetero_margin_t_gate_start_t=hetero_margin_t_gate_start_t,
                hetero_margin_t_gate_full_t=hetero_margin_t_gate_full_t,
                hetero_margin_t_gate_min_weight=hetero_margin_t_gate_min_weight,
                w_aromatic_positive_bce=w_aromatic_positive_bce,
                aromatic_positive_bce_pos_weight=aromatic_positive_bce_pos_weight,
                aromatic_positive_bce_t_gate_start_t=aromatic_positive_bce_t_gate_start_t,
                aromatic_positive_bce_t_gate_full_t=aromatic_positive_bce_t_gate_full_t,
                aromatic_positive_bce_t_gate_min_weight=aromatic_positive_bce_t_gate_min_weight,
                w_aromatic_full_graph_bce=w_aromatic_full_graph_bce,
                aromatic_full_graph_bce_pos_weight=aromatic_full_graph_bce_pos_weight,
                aromatic_full_graph_bce_neg_pos_ratio=aromatic_full_graph_bce_neg_pos_ratio,
                aromatic_full_graph_bce_negative_min_prob=aromatic_full_graph_bce_negative_min_prob,
                aromatic_full_graph_bce_negative_mask_mode=aromatic_full_graph_bce_negative_mask_mode,
                aromatic_full_graph_bce_t_gate_start_t=aromatic_full_graph_bce_t_gate_start_t,
                aromatic_full_graph_bce_t_gate_full_t=aromatic_full_graph_bce_t_gate_full_t,
                aromatic_full_graph_bce_t_gate_min_weight=aromatic_full_graph_bce_t_gate_min_weight,
                w_true_degree_recall=w_true_degree_recall,
                true_degree_recall_t_gate_start_t=true_degree_recall_t_gate_start_t,
                true_degree_recall_t_gate_full_t=true_degree_recall_t_gate_full_t,
                true_degree_recall_t_gate_min_weight=true_degree_recall_t_gate_min_weight,
                w_fragment_scaffold_node_ce=w_fragment_scaffold_node_ce,
                w_fragment_scaffold_bond_ce=w_fragment_scaffold_bond_ce,
                w_fragment_aromatic_bond_ce=w_fragment_aromatic_bond_ce,
                fragment_aromatic_bond_mask_mode=fragment_aromatic_bond_mask_mode,
                fragment_aux_t_gate_start_t=fragment_aux_t_gate_start_t,
                fragment_aux_t_gate_full_t=fragment_aux_t_gate_full_t,
                fragment_aux_t_gate_min_weight=fragment_aux_t_gate_min_weight,
                w_pred_cycle_aromaticity=w_pred_cycle_aromaticity,
                pred_cycle_aromaticity_target=pred_cycle_aromaticity_target,
                pred_cycle_aromaticity_min_bond_prob=pred_cycle_aromaticity_min_bond_prob,
                pred_cycle_aromaticity_min_cycle_size=pred_cycle_aromaticity_min_cycle_size,
                pred_cycle_aromaticity_max_cycle_size=pred_cycle_aromaticity_max_cycle_size,
                pred_cycle_aromaticity_max_path_len=pred_cycle_aromaticity_max_path_len,
                pred_cycle_aromaticity_t_gate_start_t=pred_cycle_aromaticity_t_gate_start_t,
                pred_cycle_aromaticity_t_gate_full_t=pred_cycle_aromaticity_t_gate_full_t,
                pred_cycle_aromaticity_t_gate_min_weight=pred_cycle_aromaticity_t_gate_min_weight,
                w_size=w_size,
                w_size_oversize=w_size_oversize,
                w_size_distance=w_size_distance,
                size_oversize_margin=size_oversize_margin,
                size_distance_power=size_distance_power,
                size_distance_over_weight=size_distance_over_weight,
                size_distance_under_weight=size_distance_under_weight,
                w_motif_prediction=w_motif_prediction,
                w_pocket_clash=w_pocket_clash,
                w_pocket_contact=w_pocket_contact,
                w_pocket_boundary=w_pocket_boundary,
                w_atom_protein_clash=w_atom_protein_clash,
                w_tail_atom_protein_clash=w_tail_atom_protein_clash,
                w_protein_vdw_sdf_clash=w_protein_vdw_sdf_clash,
                pocket_clash_tolerance=pocket_clash_tolerance,
                pocket_contact_target=pocket_contact_target,
                pocket_contact_top_fraction=pocket_contact_top_fraction,
                atom_protein_clash_margin=atom_protein_clash_margin,
                protein_vdw_sdf_target_distance=protein_vdw_sdf_target_distance,
                protein_vdw_sdf_power=protein_vdw_sdf_power,
                clash_biased_noising_prob=clash_biased_noising_prob,
                clash_biased_noising_min_t=clash_biased_noising_min_t,
                clash_biased_noising_max_t=clash_biased_noising_max_t,
                clash_biased_noising_atom_fraction=clash_biased_noising_atom_fraction,
                clash_biased_noising_neighbor_hops=clash_biased_noising_neighbor_hops,
                clash_biased_noising_push_distance=clash_biased_noising_push_distance,
                clash_biased_noising_jitter_sigma=clash_biased_noising_jitter_sigma,
                clash_biased_noising_margin=clash_biased_noising_margin,
                decoupled_pos_loss=decoupled_pos_loss,
                decoupled_pos_noising=decoupled_pos_noising,
                decoupled_center_noise_scale=decoupled_center_noise_scale,
                decoupled_structure_noise_scale=decoupled_structure_noise_scale,
                center_shift_noising_prob=center_shift_noising_prob,
                center_shift_noising_sigma=center_shift_noising_sigma,
                center_shift_noising_min_t=center_shift_noising_min_t,
                center_shift_noising_max_t=center_shift_noising_max_t,
                rigid_pose_noising_prob=rigid_pose_noising_prob,
                rigid_pose_noising_translate_sigma=rigid_pose_noising_translate_sigma,
                rigid_pose_noising_rotate_deg=rigid_pose_noising_rotate_deg,
                rigid_pose_noising_min_t=rigid_pose_noising_min_t,
                rigid_pose_noising_max_t=rigid_pose_noising_max_t,
                w_center_pos=w_center_pos,
                w_structure_pos=w_structure_pos,
                renoise_recovery_prob=renoise_recovery_prob,
                renoise_recovery_min_t=renoise_recovery_min_t,
                renoise_recovery_max_t=renoise_recovery_max_t,
                renoise_recovery_whole_pose_prob=renoise_recovery_whole_pose_prob,
                renoise_recovery_atom_fraction=renoise_recovery_atom_fraction,
                renoise_recovery_neighbor_hops=renoise_recovery_neighbor_hops,
                renoise_recovery_inward_distance=renoise_recovery_inward_distance,
                renoise_recovery_local_push_distance=renoise_recovery_local_push_distance,
                renoise_recovery_jitter_sigma=renoise_recovery_jitter_sigma,
                renoise_recovery_margin=renoise_recovery_margin,
                tail_clash_density_threshold=tail_clash_density_threshold,
                tail_clash_density_gamma=tail_clash_density_gamma,
                tail_clash_margin=tail_clash_margin,
                node_focal_alpha=node_focal_alpha,
                node_focal_gamma=node_focal_gamma,
                edge_focal_alpha=edge_focal_alpha,
                edge_focal_gamma=edge_focal_gamma,
                enable_protein_condition=enable_protein_condition,
                disc_time_weight_mode=disc_mode,
                disc_w_min=disc_w_min,
                disc_w_max=disc_w_max,
                timestep_sampling=timestep_sampling,
                timestep_low_prob=timestep_low_prob,
                timestep_low_min_t=timestep_low_min_t,
                timestep_low_max_t=timestep_low_max_t,
            )
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            _update_ema_model(ema_model=ema_model, model=model, decay=ema_decay)

            loss_sum += float(out["loss"].item())
            pos_sum += float(out["loss_pos"].item())
            node_sum += float(out["loss_node"].item())
            edge_sum += float(out["loss_edge"].item())
            edge_dist_sum += float(out["reg/edge_dist"].item())
            min_dist_sum += float(out["reg/min_dist"].item())
            valence_sum += float(out["reg/valence"].item())
            bond_budget_sum += float(out["reg/bond_budget"].item())
            global_graph_distribution_sum += float(out["reg/global_graph_distribution"].item())
            bond_length_geometry_sum += float(out["reg/bond_length_geometry"].item())
            local_pair_geometry_sum += float(out["reg/local_pair_geometry"].item())
            pocket_clash_sum += float(out["reg/pocket_clash"].item())
            pocket_contact_sum += float(out["reg/pocket_contact"].item())
            pocket_boundary_sum += float(out["reg/pocket_boundary"].item())
            atom_protein_clash_sum += float(out["reg/atom_protein_clash"].item())
            tail_atom_protein_clash_sum += float(out["reg/tail_atom_protein_clash"].item())
            protein_vdw_sdf_clash_sum += float(out["reg/protein_vdw_sdf_clash"].item())
            size_oversize_sum += float(out["reg/size_oversize"].item())
            size_distance_sum += float(out["reg/size_distance"].item())
            size_sum += float(out["loss_size"].item())
            size_active_sum += float(out["diag/size_loss_active"].item())
            inst_discrete_fixed = float(out["diag/discrete_fixed_noise_graph_fraction"].item())
            inst_discrete_no_bond_edge = float(out["diag/discrete_no_bond_edge_graph_fraction"].item())
            discrete_fixed_sum += inst_discrete_fixed
            discrete_no_bond_edge_sum += inst_discrete_no_bond_edge
            loss_window.append(float(out["loss"].item()))
            pos_window.append(float(out["loss_pos"].item()))
            node_window.append(float(out["loss_node"].item()))
            edge_window.append(float(out["loss_edge"].item()))
            edge_dist_window.append(float(out["reg/edge_dist"].item()))
            min_dist_window.append(float(out["reg/min_dist"].item()))
            valence_window.append(float(out["reg/valence"].item()))
            bond_budget_window.append(float(out["reg/bond_budget"].item()))
            global_graph_distribution_window.append(float(out["reg/global_graph_distribution"].item()))
            bond_length_geometry_window.append(float(out["reg/bond_length_geometry"].item()))
            local_pair_geometry_window.append(float(out["reg/local_pair_geometry"].item()))
            pocket_clash_window.append(float(out["reg/pocket_clash"].item()))
            pocket_contact_window.append(float(out["reg/pocket_contact"].item()))
            pocket_boundary_window.append(float(out["reg/pocket_boundary"].item()))
            atom_protein_clash_window.append(float(out["reg/atom_protein_clash"].item()))
            tail_atom_protein_clash_window.append(float(out["reg/tail_atom_protein_clash"].item()))
            protein_vdw_sdf_clash_window.append(float(out["reg/protein_vdw_sdf_clash"].item()))
            size_oversize_window.append(float(out["reg/size_oversize"].item()))
            size_distance_window.append(float(out["reg/size_distance"].item()))
            size_window.append(float(out["loss_size"].item()))
            discrete_fixed_window.append(inst_discrete_fixed)
            discrete_no_bond_edge_window.append(inst_discrete_no_bond_edge)

            avg_loss = loss_sum / step
            avg_pos = pos_sum / step
            avg_node = node_sum / step
            avg_edge = edge_sum / step
            avg_edge_dist = edge_dist_sum / step
            avg_min_dist = min_dist_sum / step
            avg_valence = valence_sum / step
            avg_bond_budget = bond_budget_sum / step
            avg_global_graph_distribution = global_graph_distribution_sum / step
            avg_bond_length_geometry = bond_length_geometry_sum / step
            avg_local_pair_geometry = local_pair_geometry_sum / step
            avg_pocket_clash = pocket_clash_sum / step
            avg_pocket_contact = pocket_contact_sum / step
            avg_pocket_boundary = pocket_boundary_sum / step
            avg_atom_protein_clash = atom_protein_clash_sum / step
            avg_tail_atom_protein_clash = tail_atom_protein_clash_sum / step
            avg_protein_vdw_sdf_clash = protein_vdw_sdf_clash_sum / step
            avg_size_oversize = size_oversize_sum / step
            avg_size_distance = size_distance_sum / step
            avg_size = size_sum / step
            avg_discrete_fixed = discrete_fixed_sum / step
            avg_discrete_no_bond_edge = discrete_no_bond_edge_sum / step
            inst_loss = float(out["loss"].item())
            inst_pos = float(out["loss_pos"].item())
            inst_node = float(out["loss_node"].item())
            inst_edge = float(out["loss_edge"].item())
            inst_edge_dist = float(out["reg/edge_dist"].item())
            inst_min_dist = float(out["reg/min_dist"].item())
            inst_valence = float(out["reg/valence"].item())
            inst_bond_budget = float(out["reg/bond_budget"].item())
            inst_global_graph_distribution = float(out["reg/global_graph_distribution"].item())
            inst_bond_length_geometry = float(out["reg/bond_length_geometry"].item())
            inst_local_pair_geometry = float(out["reg/local_pair_geometry"].item())
            inst_pocket_clash = float(out["reg/pocket_clash"].item())
            inst_pocket_contact = float(out["reg/pocket_contact"].item())
            inst_pocket_boundary = float(out["reg/pocket_boundary"].item())
            inst_atom_protein_clash = float(out["reg/atom_protein_clash"].item())
            inst_tail_atom_protein_clash = float(out["reg/tail_atom_protein_clash"].item())
            inst_protein_vdw_sdf_clash = float(out["reg/protein_vdw_sdf_clash"].item())
            inst_size_oversize = float(out["reg/size_oversize"].item())
            inst_size_distance = float(out["reg/size_distance"].item())
            inst_size = float(out["loss_size"].item())
            win_loss = sum(loss_window) / max(len(loss_window), 1)
            win_pos = sum(pos_window) / max(len(pos_window), 1)
            win_node = sum(node_window) / max(len(node_window), 1)
            win_edge = sum(edge_window) / max(len(edge_window), 1)
            win_edge_dist = sum(edge_dist_window) / max(len(edge_dist_window), 1)
            win_min_dist = sum(min_dist_window) / max(len(min_dist_window), 1)
            win_valence = sum(valence_window) / max(len(valence_window), 1)
            win_bond_budget = sum(bond_budget_window) / max(len(bond_budget_window), 1)
            win_global_graph_distribution = sum(global_graph_distribution_window) / max(len(global_graph_distribution_window), 1)
            win_bond_length_geometry = sum(bond_length_geometry_window) / max(len(bond_length_geometry_window), 1)
            win_local_pair_geometry = sum(local_pair_geometry_window) / max(len(local_pair_geometry_window), 1)
            win_pocket_clash = sum(pocket_clash_window) / max(len(pocket_clash_window), 1)
            win_pocket_contact = sum(pocket_contact_window) / max(len(pocket_contact_window), 1)
            win_pocket_boundary = sum(pocket_boundary_window) / max(len(pocket_boundary_window), 1)
            win_atom_protein_clash = sum(atom_protein_clash_window) / max(len(atom_protein_clash_window), 1)
            win_tail_atom_protein_clash = sum(tail_atom_protein_clash_window) / max(len(tail_atom_protein_clash_window), 1)
            win_protein_vdw_sdf_clash = sum(protein_vdw_sdf_clash_window) / max(len(protein_vdw_sdf_clash_window), 1)
            win_size_oversize = sum(size_oversize_window) / max(len(size_oversize_window), 1)
            win_size_distance = sum(size_distance_window) / max(len(size_distance_window), 1)
            win_size = sum(size_window) / max(len(size_window), 1)
            win_discrete_fixed = sum(discrete_fixed_window) / max(len(discrete_fixed_window), 1)
            win_discrete_no_bond_edge = sum(discrete_no_bond_edge_window) / max(len(discrete_no_bond_edge_window), 1)
            epoch_elapsed = time.time() - epoch_start
            epoch_eta = (epoch_elapsed / max(step, 1)) * max(steps_per_epoch - step, 0)
            total_elapsed = time.time() - total_train_start
            done_epochs = epoch - start_epoch
            done_steps_total = done_epochs * steps_per_epoch + step
            remain_steps_total = (epochs - epoch) * steps_per_epoch + max(steps_per_epoch - step, 0)
            total_eta = (total_elapsed / max(done_steps_total, 1)) * remain_steps_total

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
                ggraph=f"{inst_global_graph_distribution:.4f}",
                blen=f"{inst_bond_length_geometry:.4f}",
                lpair=f"{inst_local_pair_geometry:.4f}",
                pclash=f"{inst_pocket_clash:.4f}",
                pcont=f"{inst_pocket_contact:.4f}",
                pbound=f"{inst_pocket_boundary:.4f}",
                aclash=f"{inst_atom_protein_clash:.4f}",
                tclash=f"{inst_tail_atom_protein_clash:.4f}",
                sdfcl=f"{inst_protein_vdw_sdf_clash:.4f}",
                sover=f"{inst_size_oversize:.4f}",
                sdist=f"{inst_size_distance:.4f}",
                size=f"{inst_size:.4f}",
                nbond=f"{inst_discrete_no_bond_edge:.3f}",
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
                            "train/reg_global_graph_distribution": inst_global_graph_distribution,
                            "train/reg_bond_length_geometry": inst_bond_length_geometry,
                            "train/reg_local_pair_geometry": inst_local_pair_geometry,
                            "train/reg_pocket_clash": inst_pocket_clash,
                            "train/reg_pocket_contact": inst_pocket_contact,
                            "train/reg_pocket_boundary": inst_pocket_boundary,
                            "train/reg_atom_protein_clash": inst_atom_protein_clash,
                            "train/reg_tail_atom_protein_clash": inst_tail_atom_protein_clash,
                            "train/reg_protein_vdw_sdf_clash": inst_protein_vdw_sdf_clash,
                            "train/reg_size_oversize": inst_size_oversize,
                            "train/reg_size_distance": inst_size_distance,
                            "train/diag_discrete_fixed_graph_fraction": inst_discrete_fixed,
                            "train/diag_discrete_no_bond_edge_graph_fraction": inst_discrete_no_bond_edge,
                            "train_window/loss": win_loss,
                            "train_window/loss_pos": win_pos,
                            "train_window/loss_node": win_node,
                            "train_window/loss_edge": win_edge,
                            "train_window/reg_edge_dist": win_edge_dist,
                            "train_window/reg_min_dist": win_min_dist,
                            "train_window/reg_valence": win_valence,
                            "train_window/reg_bond_budget": win_bond_budget,
                            "train_window/reg_global_graph_distribution": win_global_graph_distribution,
                            "train_window/reg_bond_length_geometry": win_bond_length_geometry,
                            "train_window/reg_local_pair_geometry": win_local_pair_geometry,
                            "train_window/reg_pocket_clash": win_pocket_clash,
                            "train_window/reg_pocket_contact": win_pocket_contact,
                            "train_window/reg_pocket_boundary": win_pocket_boundary,
                            "train_window/reg_atom_protein_clash": win_atom_protein_clash,
                            "train_window/reg_tail_atom_protein_clash": win_tail_atom_protein_clash,
                            "train_window/reg_protein_vdw_sdf_clash": win_protein_vdw_sdf_clash,
                            "train_window/reg_size_oversize": win_size_oversize,
                            "train_window/reg_size_distance": win_size_distance,
                            "train_window/diag_discrete_fixed_graph_fraction": win_discrete_fixed,
                            "train_window/diag_discrete_no_bond_edge_graph_fraction": win_discrete_no_bond_edge,
                            "train_cum/loss": avg_loss,
                            "train_cum/loss_pos": avg_pos,
                            "train_cum/loss_node": avg_node,
                            "train_cum/loss_edge": avg_edge,
                            "train_cum/reg_edge_dist": avg_edge_dist,
                            "train_cum/reg_min_dist": avg_min_dist,
                            "train_cum/reg_valence": avg_valence,
                            "train_cum/reg_bond_budget": avg_bond_budget,
                            "train_cum/reg_global_graph_distribution": avg_global_graph_distribution,
                            "train_cum/reg_bond_length_geometry": avg_bond_length_geometry,
                            "train_cum/reg_local_pair_geometry": avg_local_pair_geometry,
                            "train_cum/reg_pocket_clash": avg_pocket_clash,
                            "train_cum/reg_pocket_contact": avg_pocket_contact,
                            "train_cum/reg_pocket_boundary": avg_pocket_boundary,
                            "train_cum/reg_atom_protein_clash": avg_atom_protein_clash,
                            "train_cum/reg_tail_atom_protein_clash": avg_tail_atom_protein_clash,
                            "train_cum/reg_protein_vdw_sdf_clash": avg_protein_vdw_sdf_clash,
                            "train_cum/reg_size_oversize": avg_size_oversize,
                            "train_cum/reg_size_distance": avg_size_distance,
                            "train_cum/diag_discrete_fixed_graph_fraction": avg_discrete_fixed,
                            "train_cum/diag_discrete_no_bond_edge_graph_fraction": avg_discrete_no_bond_edge,
                            "count/train_loss": inst_size,
                            "count/train_window_loss": win_size,
                            "count/train_cum_loss": avg_size,
                            "count/train_size_loss_active": size_active_sum / step,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/epoch": epoch,
                            "train/step": global_step,
                        }
                    )

        progress.close()

        epoch_time = time.time() - epoch_start
        total_elapsed = time.time() - total_train_start
        remaining_epochs = max(epochs - epoch, 0)
        avg_epoch_time = total_elapsed / max(epoch - start_epoch + 1, 1)
        total_eta = avg_epoch_time * remaining_epochs
        epoch_loss = loss_sum / max(steps_per_epoch, 1)
        epoch_pos = pos_sum / max(steps_per_epoch, 1)
        epoch_node = node_sum / max(steps_per_epoch, 1)
        epoch_edge = edge_sum / max(steps_per_epoch, 1)
        epoch_edge_dist = edge_dist_sum / max(steps_per_epoch, 1)
        epoch_min_dist = min_dist_sum / max(steps_per_epoch, 1)
        epoch_valence = valence_sum / max(steps_per_epoch, 1)
        epoch_bond_budget = bond_budget_sum / max(steps_per_epoch, 1)
        epoch_global_graph_distribution = global_graph_distribution_sum / max(steps_per_epoch, 1)
        epoch_bond_length_geometry = bond_length_geometry_sum / max(steps_per_epoch, 1)
        epoch_local_pair_geometry = local_pair_geometry_sum / max(steps_per_epoch, 1)
        epoch_pocket_clash = pocket_clash_sum / max(steps_per_epoch, 1)
        epoch_pocket_contact = pocket_contact_sum / max(steps_per_epoch, 1)
        epoch_pocket_boundary = pocket_boundary_sum / max(steps_per_epoch, 1)
        epoch_atom_protein_clash = atom_protein_clash_sum / max(steps_per_epoch, 1)
        epoch_tail_atom_protein_clash = tail_atom_protein_clash_sum / max(steps_per_epoch, 1)
        epoch_protein_vdw_sdf_clash = protein_vdw_sdf_clash_sum / max(steps_per_epoch, 1)
        epoch_size_oversize = size_oversize_sum / max(steps_per_epoch, 1)
        epoch_size_distance = size_distance_sum / max(steps_per_epoch, 1)
        epoch_size = size_sum / max(steps_per_epoch, 1)
        epoch_size_active = size_active_sum / max(steps_per_epoch, 1)
        epoch_discrete_fixed = discrete_fixed_sum / max(steps_per_epoch, 1)
        epoch_discrete_no_bond_edge = discrete_no_bond_edge_sum / max(steps_per_epoch, 1)
        epoch_ligand_ed_blur_fraction = ligand_ed_blur_items / max(ligand_ed_total_items, 1)
        epoch_ligand_ed_predstyle_fraction = ligand_ed_predstyle_items / max(ligand_ed_predstyle_total_items, 1)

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
            f"| global_graph={epoch_global_graph_distribution:.4f} "
            f"| bond_len_geom={epoch_bond_length_geometry:.4f} "
            f"| local_pair_geom={epoch_local_pair_geometry:.4f} "
            f"| pocket_clash={epoch_pocket_clash:.4f} "
            f"| pocket_contact={epoch_pocket_contact:.4f} "
            f"| pocket_boundary={epoch_pocket_boundary:.4f} "
            f"| atom_clash={epoch_atom_protein_clash:.4f} "
            f"| tail_clash={epoch_tail_atom_protein_clash:.4f} "
            f"| sdf_clash={epoch_protein_vdw_sdf_clash:.4f} "
            f"| size_oversize={epoch_size_oversize:.4f} "
            f"| size_distance={epoch_size_distance:.4f} "
            f"| size={epoch_size:.4f} "
            f"| disc_fixed={epoch_discrete_fixed:.3f} "
            f"| disc_no_bond_edge={epoch_discrete_no_bond_edge:.3f} "
            f"| ed_blur={epoch_ligand_ed_blur_fraction:.3f}@{ligand_ed_blur_probability:.3f} "
            f"| ed_predstyle={epoch_ligand_ed_predstyle_fraction:.3f}@{ligand_ed_predstyle_probability:.3f} "
            f"| epoch_time={_format_duration(epoch_time)} "
            f"| total_elapsed={_format_duration(total_elapsed)} "
            f"| total_eta={_format_duration(total_eta)} "
            f"| est_total={_format_duration(total_elapsed + total_eta)}"
        )

        if sw_run is not None:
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
                    "train_epoch/reg_global_graph_distribution": epoch_global_graph_distribution,
                    "train_epoch/reg_bond_length_geometry": epoch_bond_length_geometry,
                    "train_epoch/reg_local_pair_geometry": epoch_local_pair_geometry,
                    "train_epoch/reg_pocket_clash": epoch_pocket_clash,
                    "train_epoch/reg_pocket_contact": epoch_pocket_contact,
                    "train_epoch/reg_pocket_boundary": epoch_pocket_boundary,
                    "train_epoch/reg_atom_protein_clash": epoch_atom_protein_clash,
                    "train_epoch/reg_tail_atom_protein_clash": epoch_tail_atom_protein_clash,
                    "train_epoch/reg_protein_vdw_sdf_clash": epoch_protein_vdw_sdf_clash,
                    "train_epoch/reg_size_oversize": epoch_size_oversize,
                    "train_epoch/reg_size_distance": epoch_size_distance,
                    "train_epoch/diag_discrete_fixed_graph_fraction": epoch_discrete_fixed,
                    "train_epoch/diag_discrete_no_bond_edge_graph_fraction": epoch_discrete_no_bond_edge,
                    "count/train_epoch_loss": epoch_size,
                    "count/train_epoch_size_loss_active": epoch_size_active,
                    "train_epoch/ligand_ed_blur_probability": ligand_ed_blur_probability,
                    "train_epoch/ligand_ed_blur_fraction": epoch_ligand_ed_blur_fraction,
                    "train_epoch/ligand_ed_predstyle_probability": ligand_ed_predstyle_probability,
                    "train_epoch/ligand_ed_predstyle_fraction": epoch_ligand_ed_predstyle_fraction,
                    "train_epoch/epoch_time_s": epoch_time,
                    "train_epoch/epoch": epoch,
                }
            )

        if epoch % val_every == 0:
            val_metrics = _run_validation(
                model=ema_model,
                loader=val_loader,
                device=device,
                w_pos=w_pos,
                w_node=w_node,
                w_edge=w_edge,
                w_edge_dist=w_edge_dist,
                edge_dist_backprop_to_coords=edge_dist_backprop_to_coords,
                w_min_dist=w_min_dist,
                w_valence=w_valence,
                w_bond_budget=w_bond_budget,
                w_global_graph_distribution=w_global_graph_distribution,
                global_graph_hetero_weight=global_graph_hetero_weight,
                global_graph_aromatic_bond_weight=global_graph_aromatic_bond_weight,
                global_graph_single_bond_weight=global_graph_single_bond_weight,
                global_graph_ring_excess_weight=global_graph_ring_excess_weight,
                global_graph_hetero_target=global_graph_hetero_target,
                global_graph_aromatic_bond_target=global_graph_aromatic_bond_target,
                global_graph_single_bond_target=global_graph_single_bond_target,
                global_graph_ring_excess_min=global_graph_ring_excess_min,
                global_graph_ring_excess_max=global_graph_ring_excess_max,
                w_bond_length_geometry=w_bond_length_geometry,
                bond_length_geometry_rel_tol=bond_length_geometry_rel_tol,
                bond_length_geometry_abs_tol=bond_length_geometry_abs_tol,
                bond_length_geometry_min_prob=bond_length_geometry_min_prob,
                bond_length_geometry_use_true_bonds=bond_length_geometry_use_true_bonds,
                bond_length_geometry_short_weight=bond_length_geometry_short_weight,
                bond_length_geometry_long_weight=bond_length_geometry_long_weight,
                bond_geometry_t_gate_start_t=bond_geometry_t_gate_start_t,
                bond_geometry_t_gate_full_t=bond_geometry_t_gate_full_t,
                bond_geometry_t_gate_min_weight=bond_geometry_t_gate_min_weight,
                w_local_pair_geometry=w_local_pair_geometry,
                local_pair_geometry_hops=local_pair_geometry_hops,
                local_pair_geometry_rel_tol=local_pair_geometry_rel_tol,
                local_pair_geometry_abs_tol=local_pair_geometry_abs_tol,
                local_pair_geometry_max_pairs_per_graph=local_pair_geometry_max_pairs_per_graph,
                local_pair_geometry_t_gate_start_t=local_pair_geometry_t_gate_start_t,
                local_pair_geometry_t_gate_full_t=local_pair_geometry_t_gate_full_t,
                local_pair_geometry_t_gate_min_weight=local_pair_geometry_t_gate_min_weight,
                w_size=w_size,
                w_size_oversize=w_size_oversize,
                w_size_distance=w_size_distance,
                size_oversize_margin=size_oversize_margin,
                size_distance_power=size_distance_power,
                size_distance_over_weight=size_distance_over_weight,
                size_distance_under_weight=size_distance_under_weight,
                w_motif_prediction=w_motif_prediction,
                w_pocket_clash=w_pocket_clash,
                w_pocket_contact=w_pocket_contact,
                w_pocket_boundary=w_pocket_boundary,
                w_atom_protein_clash=w_atom_protein_clash,
                w_tail_atom_protein_clash=w_tail_atom_protein_clash,
                w_protein_vdw_sdf_clash=w_protein_vdw_sdf_clash,
                pocket_clash_tolerance=pocket_clash_tolerance,
                pocket_contact_target=pocket_contact_target,
                pocket_contact_top_fraction=pocket_contact_top_fraction,
                atom_protein_clash_margin=atom_protein_clash_margin,
                protein_vdw_sdf_target_distance=protein_vdw_sdf_target_distance,
                protein_vdw_sdf_power=protein_vdw_sdf_power,
                tail_clash_density_threshold=tail_clash_density_threshold,
                tail_clash_density_gamma=tail_clash_density_gamma,
                tail_clash_margin=tail_clash_margin,
                node_focal_alpha=node_focal_alpha,
                node_focal_gamma=node_focal_gamma,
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
                f"| global_graph={val_metrics['global_graph_distribution_loss']:.4f} "
                f"| bond_len_geom={val_metrics['bond_length_geometry_loss']:.4f} "
                f"| local_pair_geom={val_metrics['local_pair_geometry_loss']:.4f} "
                f"| pocket_clash={val_metrics['pocket_clash_loss']:.4f} "
                f"| pocket_contact={val_metrics['pocket_contact_loss']:.4f} "
                f"| pocket_boundary={val_metrics['pocket_boundary_loss']:.4f} "
                f"| atom_clash={val_metrics['atom_protein_clash_loss']:.4f} "
                f"| tail_clash={val_metrics['tail_atom_protein_clash_loss']:.4f} "
                f"| size_oversize={val_metrics['size_oversize_loss']:.4f} "
                f"| size_distance={val_metrics['size_distance_loss']:.4f} "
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
                        "val/reg_global_graph_distribution": val_metrics["global_graph_distribution_loss"],
                        "val/reg_bond_length_geometry": val_metrics["bond_length_geometry_loss"],
                        "val/reg_local_pair_geometry": val_metrics["local_pair_geometry_loss"],
                        "val/reg_pocket_clash": val_metrics["pocket_clash_loss"],
                        "val/reg_pocket_contact": val_metrics["pocket_contact_loss"],
                        "val/reg_pocket_boundary": val_metrics["pocket_boundary_loss"],
                        "val/reg_atom_protein_clash": val_metrics["atom_protein_clash_loss"],
                        "val/reg_tail_atom_protein_clash": val_metrics["tail_atom_protein_clash_loss"],
                        "val/reg_size_oversize": val_metrics["size_oversize_loss"],
                        "val/reg_size_distance": val_metrics["size_distance_loss"],
                        "count/val_loss": val_metrics["loss_size"],
                        "count/val_size_loss_active": val_metrics["size_loss_active"],
                        "count/val_mae": val_metrics["count_mae"],
                        "count/val_bias": val_metrics["count_bias"],
                        "count/val_acc": val_metrics["count_acc"],
                        "count/val_pm1": val_metrics["count_pm1"],
                        "count/val_pm2": val_metrics["count_pm2"],
                        "count/val_topk_hit": val_metrics["count_topk_hit"],
                        "val/time_s": val_metrics["time_s"],
                        "val/epoch": epoch,
                    }
                )
            tqdm.write(
                f"Count Val {epoch}/{epochs} "
                f"| mae={val_metrics['count_mae']:.3f} "
                f"| bias={val_metrics['count_bias']:.3f} "
                f"| acc={val_metrics['count_acc']:.3f} "
                f"| pm1={val_metrics['count_pm1']:.3f} "
                f"| pm2={val_metrics['count_pm2']:.3f} "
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

        if epoch % val_sample_every == 0:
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
                masked_fragment_generation=val_sample_masked_fragment_generation,
                masked_restore_boundary_edges=val_sample_masked_restore_boundary_edges,
                masked_inpaint_init_reference=val_sample_masked_inpaint_init_reference,
                masked_inpaint_start_t=(
                    int(val_sample_masked_inpaint_start_t)
                    if val_sample_masked_inpaint_start_t is not None
                    else None
                ),
                masked_inpaint_discrete_init=val_sample_masked_inpaint_discrete_init,
                sample_start_t=(
                    int(val_sample_start_t)
                    if val_sample_start_t is not None
                    else None
                ),
                ed_shape_init=val_sample_ed_shape_init,
                ed_shape_init_rho=val_sample_ed_shape_init_rho,
                ed_shape_density_threshold=val_sample_ed_shape_density_threshold,
                ed_shape_density_power=val_sample_ed_shape_density_power,
                ed_shape_jitter_sigma=val_sample_ed_shape_jitter_sigma,
                ed_shape_min_atom_distance=val_sample_ed_shape_min_atom_distance,
                ed_shape_max_support_voxels=val_sample_ed_shape_max_support_voxels,
                ed_shape_max_attempts=val_sample_ed_shape_max_attempts,
                ed_shape_rms_clip=val_sample_ed_shape_rms_clip,
                ed_shape_protein_rejection=val_sample_ed_shape_protein_rejection,
                ed_shape_protein_margin=val_sample_ed_shape_protein_margin,
                ed_shape_reject_fixed_atoms=val_sample_ed_shape_reject_fixed_atoms,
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

        if epoch % checkpoint_every == 0:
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
        if save_last:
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
