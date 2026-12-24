from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DataConfig:
    train_list: str
    list_format: str = "dir"
    path_prefix: str | None = None
    data_root: str | None = None
    sdf_name: str = "structures/ligand.sdf"
    cctbx_name: str = "ed_arrays/cctbx_ED.npy"
    protein_cctbx_name: str | None = None
    num_workers: int = 4
    prefer_ligand_coords: bool = True
    normalize_density: bool = True
    density_axis_order: str = "dhw"
    density_norm_mode: str = "sample_max"
    density_global_scale: float = 2.3


@dataclass
class ModelConfig:
    node_dim: int = 8
    bond_dim: int = 5
    hidden_dim: int = 256
    num_layers: int = 8
    num_timesteps: int = 1000
    beta_schedule: str = "cosine"
    v_beta_schedule: str = "cosine"
    density_dim: int = 128
    protein_density_dim: int = 128
    cutoff: float = 5.0
    grid_extent: float = 12.0
    min_distance_scale: float = 0.8
    sample_step_mode: str = "posterior"
    enable_decoupled_pos_diffusion: bool = False
    center_beta_schedule: str = "decode_center_half_advance"
    structure_beta_schedule: str = "decode_structure_advance"
    decode_guidance_center_mode: str = "mean"
    decode_guidance_center_weight_power: float = 1.0
    decode_guidance_center_mix: float = 0.5
    decode_guidance_structure_scale: float = 0.15
    decode_guidance_structure_start_t: int = 220
    decode_guidance_structure_full_t: int = 80
    discrete_sample_impl: str = "legacy_buggy_gumbel"
    discrete_init_mode: str = "dense_random"
    discrete_train_fixed_prob: float = 0.0
    discrete_train_no_bond_edge_prob: float = 0.0
    discrete_train_no_bond_edge_min_t: int = 0
    discrete_train_no_bond_edge_max_t: int | None = None
    discrete_train_self_condition_prob: float = 0.0
    discrete_train_self_condition_min_t: int = 0
    discrete_train_self_condition_max_t: int | None = None
    discrete_train_self_condition_edges_only: bool = False
    disc_loss_time_weight: str = "linear"
    disc_loss_time_weight_min: float = 0.2
    disc_loss_time_weight_max: float = 1.0
    w_pos: float = 1.0
    w_node: float = 5.0
    w_edge: float = 30.0
    w_edge_dist: float = 0.0
    edge_dist_backprop_to_coords: bool = False
    w_min_dist: float = 0.0
    w_valence: float = 0.0
    w_bond_budget: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    log_every_steps: int = 100
    checkpoint_every: int = 5
    checkpoint_save_last: bool = True
    enable_protein_condition: bool = False


@dataclass
class ExperimentConfig:
    project: str = "edmodel3"
    exp_name: str = "chembl_pure_diffusion"
    seed: int = 42
    device: str = "cuda:0"
    data: DataConfig | None = None
    model: ModelConfig | None = None
    train: TrainConfig | None = None


def _asdict(obj: Any) -> dict:
    if hasattr(obj, "__dict__"):
        return {k: _asdict(v) for k, v in obj.__dict__.items()}
    return obj


def to_dict(cfg: ExperimentConfig) -> dict:
    return _asdict(cfg)
