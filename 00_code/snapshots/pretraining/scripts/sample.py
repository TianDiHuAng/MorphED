from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edmodel2e.count_selection import select_best_atom_count  # noqa: E402
from edmodel2e.io import load_density_volume  # noqa: E402
from edmodel2e.models.density import compute_density_center, sample_volume_at_points  # noqa: E402
from edmodel2e.models.hybrid import HybridEDDiffusion  # noqa: E402
from edmodel2e.postprocess import repair_generated_batch  # noqa: E402
from edmodel2e.utils import ensure_dir, seed_all  # noqa: E402


ATOM_SYMBOLS = ["C", "N", "O", "F", "P", "S", "Cl", "Br"]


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
    name_prefix: str = "mol",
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


def _save_raw_snapshots(
    *,
    out_dir: str,
    snapshots: list[dict[str, object]],
    subdir: str = "raw_snapshots",
) -> None:
    if not snapshots:
        return
    snap_dir = os.path.join(out_dir, subdir)
    ensure_dir(snap_dir)
    summary: list[dict[str, object]] = []
    for snap in snapshots:
        point_idx = int(snap["snapshot_id"])
        stage = str(snap["stage"])
        step = int(snap["step"])
        stem = f"state_{point_idx:02d}_{stage}_t{step:04d}"
        sdf_path = os.path.join(snap_dir, f"{stem}.sdf")
        _write_sdf_from_samples(
            path=sdf_path,
            x=snap["x"],
            h=snap["h"],
            edge_index=snap["edge_index"],
            edge_type=snap["edge_type"],
            ptr=snap["ptr"],
            name_prefix=stem,
        )
        summary.append(
            {
                "point_idx": point_idx,
                "stage": stage,
                "step": step,
                "num_bonds": int(snap["num_bonds"]),
                "sdf_path": sdf_path,
            }
        )
    with open(os.path.join(snap_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Checkpoint path.")
    ap.add_argument("--cctbx", required=True, help="Condition density path.")
    ap.add_argument("--grid-coords", default=None, help="Optional grid_coords.npy used to export absolute-coordinate SDF.")
    ap.add_argument("--protein-cctbx", default=None, help="Optional protein pocket density path.")
    ap.add_argument("--out", default="results/inference", help="Output directory.")
    ap.add_argument("--num-mols", type=int, default=1, help="Number of molecules to sample.")
    ap.add_argument("--atom-count", type=int, default=None, help="Fixed heavy atom count for every sample.")
    ap.add_argument(
        "--predict-atom-count",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Predict heavy atom count from the conditioning density.",
    )
    ap.add_argument("--atom-count-mode", choices=["argmax", "sample"], default="argmax", help="How to pick atom count from the predicted distribution.")
    ap.add_argument("--atom-count-temperature", type=float, default=1.0, help="Temperature used for atom-count sampling.")
    ap.add_argument("--atom-count-topk", type=int, default=1, help="Evaluate top-k predicted atom counts and choose the best one with chemistry-aware repaired quick samples.")
    ap.add_argument("--atom-count-candidate-samples", type=int, default=2, help="How many quick samples to score for each atom-count candidate.")
    ap.add_argument("--atom-count-min", type=int, default=None, help="Optional lower bound for predicted atom count.")
    ap.add_argument("--atom-count-max", type=int, default=None, help="Optional upper bound for predicted atom count.")
    ap.add_argument("--steps", type=int, default=None, help="Sampling steps.")
    ap.add_argument("--guidance-scale", type=float, default=1.0, help="CFG guidance scale. 1.0 disables CFG.")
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
    ap.add_argument("--save-raw-snapshots", action=argparse.BooleanOptionalAction, default=False, help="Save a few raw intermediate sampling states into the output directory.")
    ap.add_argument("--raw-snapshot-count", type=int, default=5, help="How many raw intermediate states to retain when --save-raw-snapshots is enabled.")
    ap.add_argument("--raw-snapshot-mode", choices=["uniform", "late_dense"], default="uniform", help="How to distribute raw snapshots along the reverse trajectory.")
    ap.add_argument(
        "--enable-protein-condition",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable protein conditioning branch.",
    )
    ap.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load EMA weights when available. Defaults to true if checkpoint contains EMA.",
    )
    ap.add_argument("--no-repair", action="store_true", help="Disable topology repair on the final sampled batch.")
    ap.add_argument("--repair-max-ring-size", type=int, default=7, help="Break repaired rings larger than this size.")
    ap.add_argument("--sdf", default=None, help="Optional output SDF path.")
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu")
    cfg = state.get("config")
    if cfg is None:
        raise RuntimeError("Checkpoint missing config.")

    seed_all(int(cfg.get("seed", 42)))
    device = torch.device(cfg.get("device", "cuda:0"))

    model = _build_model_from_config(cfg).to(device)
    has_ema = state.get("model_ema") is not None
    use_ema = bool(args.use_ema) if args.use_ema is not None else bool(has_ema)
    weights = state["model_ema"] if use_ema and has_ema else state["model"]
    model.load_state_dict(weights, strict=False)
    if args.sample_step_mode is not None:
        model.sample_step_mode = str(args.sample_step_mode)
    if args.discrete_sample_impl is not None:
        model.set_discrete_sample_impl(str(args.discrete_sample_impl))
    if args.discrete_init_mode is not None:
        model.set_discrete_init_mode(str(args.discrete_init_mode))
    model.eval()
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
    cctbx = load_density_volume(args.cctbx, **density_kwargs).to(device)
    protein_cctbx = load_density_volume(args.protein_cctbx, **density_kwargs).to(device) if args.protein_cctbx else None
    grid_coords = _load_grid_coords(args.grid_coords) if args.grid_coords else None
    enable_protein_condition = (
        bool(args.enable_protein_condition)
        if args.enable_protein_condition is not None
        else bool((cfg.get("train", {}) or {}).get("enable_protein_condition", False))
    )
    atom_count_payload = None
    if bool(args.predict_atom_count):
        topk = max(1, int(args.atom_count_topk))
        if topk > 1 or args.atom_count_mode == "argmax":
            atom_count_payload = select_best_atom_count(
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
            )
            selected_n = int(atom_count_payload["selected_n"])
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
            atom_count_payload = {
                "selected_n": int(selected_n),
                "candidates": [(int(selected_n), float(probs[0, selected_idx].item()))],
                "candidate_probs": [float(probs[0, selected_idx].item())],
                "candidate_scores": [],
                "logits": logits.detach().cpu(),
                "probs": probs.detach().cpu(),
            }

        if args.atom_count_min is not None:
            selected_n = max(int(args.atom_count_min), selected_n)
        if args.atom_count_max is not None:
            selected_n = min(int(args.atom_count_max), selected_n)

        atom_counts = torch.full((int(args.num_mols),), int(selected_n), dtype=torch.long, device=device)
        print(f"Predicted atom count: {selected_n} (top-k={topk})")
    else:
        if args.atom_count is None:
            raise RuntimeError("Either --atom-count or --predict-atom-count must be provided.")
        atom_counts = torch.full((int(args.num_mols),), int(args.atom_count), dtype=torch.long, device=device)

    out = model.sample(
        atom_counts=atom_counts,
        cctbx=cctbx,
        protein_cctbx=protein_cctbx,
        enable_protein_condition=enable_protein_condition,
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
        raw_snapshot_count=(int(args.raw_snapshot_count) if bool(args.save_raw_snapshots) else 0),
        raw_snapshot_mode=str(args.raw_snapshot_mode),
        pocket_guidance=bool(args.pocket_guidance),
        pocket_guidance_start_t=int(args.pocket_guidance_start_t),
        pocket_clash_strength=float(args.pocket_clash_strength),
        pocket_contact_strength=float(args.pocket_contact_strength),
        pocket_boundary_strength=float(args.pocket_boundary_strength),
    )

    repaired = None
    if not bool(args.no_repair):
        repaired = repair_generated_batch(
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

    ensure_dir(args.out)
    payload_path = os.path.join(args.out, "samples.pt")
    raw_x_cpu = out["x"].detach().cpu()
    raw_h_cpu = out["h"].detach().cpu()
    raw_edge_index_cpu = out["edge_index"].detach().cpu()
    raw_edge_type_cpu = out["edge_type"].detach().cpu()
    raw_ptr_cpu = out["ptr"].detach().cpu()
    raw_edge_probs_cpu = out["edge_probs"].detach().cpu() if "edge_probs" in out else None

    if repaired is not None:
        x_cpu = repaired["x"].detach().cpu()
        h_cpu = repaired["h"].detach().cpu()
        edge_index_cpu = repaired["edge_index"].detach().cpu()
        edge_type_cpu = repaired["edge_type"].detach().cpu()
        ptr_cpu = repaired["ptr"].detach().cpu()
        edge_probs_cpu = repaired["edge_probs"].detach().cpu() if repaired.get("edge_probs") is not None else raw_edge_probs_cpu
    else:
        x_cpu = raw_x_cpu
        h_cpu = raw_h_cpu
        edge_index_cpu = raw_edge_index_cpu
        edge_type_cpu = raw_edge_type_cpu
        ptr_cpu = raw_ptr_cpu
        edge_probs_cpu = raw_edge_probs_cpu

    payload = {
        "x": x_cpu,
        "h": h_cpu,
        "edge_index": edge_index_cpu,
        "edge_type": edge_type_cpu,
        "ptr": ptr_cpu,
        "atom_counts": atom_counts.detach().cpu(),
        "raw_x": raw_x_cpu,
        "raw_h": raw_h_cpu,
        "raw_edge_index": raw_edge_index_cpu,
        "raw_edge_type": raw_edge_type_cpu,
        "raw_ptr": raw_ptr_cpu,
    }
    if edge_probs_cpu is not None:
        payload["edge_probs"] = edge_probs_cpu
    if raw_edge_probs_cpu is not None:
        payload["raw_edge_probs"] = raw_edge_probs_cpu
    if repaired is not None:
        payload["repair_summary"] = repaired.get("summary", {})
        payload["repair_graph_stats"] = repaired.get("graph_stats", [])
    if atom_count_payload is not None:
        payload["atom_count_prediction"] = atom_count_payload
    if out.get("raw_snapshots"):
        payload["raw_snapshots"] = out["raw_snapshots"]
    torch.save(payload, payload_path)
    print(f"Saved samples to {payload_path}")
    if bool(args.save_raw_snapshots):
        _save_raw_snapshots(out_dir=args.out, snapshots=list(out.get("raw_snapshots", [])), subdir="raw_snapshots")
        print(f"Saved raw snapshots to {os.path.join(args.out, 'raw_snapshots')}")
        _save_raw_snapshots(out_dir=args.out, snapshots=list(out.get("clean_snapshots", [])), subdir="clean_snapshots")
        print(f"Saved clean snapshots to {os.path.join(args.out, 'clean_snapshots')}")

    if args.sdf:
        sdf_parent = str(Path(args.sdf).resolve().parent)
        ensure_dir(sdf_parent)
        _write_sdf_from_samples(
            path=args.sdf,
            x=x_cpu,
            h=h_cpu,
            edge_index=edge_index_cpu,
            edge_type=edge_type_cpu,
            ptr=ptr_cpu,
        )
        print(f"Wrote SDF to {args.sdf}")
        if repaired is not None:
            raw_sdf_path = str(Path(args.sdf).with_name(f"{Path(args.sdf).stem}_raw{Path(args.sdf).suffix}"))
            _write_sdf_from_samples(
                path=raw_sdf_path,
                x=raw_x_cpu,
                h=raw_h_cpu,
                edge_index=raw_edge_index_cpu,
                edge_type=raw_edge_type_cpu,
                ptr=raw_ptr_cpu,
            )
            print(f"Wrote raw SDF to {raw_sdf_path}")
        if grid_coords is not None:
            centered_density_com = compute_density_center(volume=cctbx, grid_extent=float(model.grid_extent))[0]
            absolute_density_com = _compute_absolute_density_center(cctbx=cctbx, grid_coords=grid_coords)
            shift = (absolute_density_com - centered_density_com).detach().cpu().to(dtype=x_cpu.dtype)
            abs_sdf_path = str(Path(args.sdf).with_name(f"{Path(args.sdf).stem}_abs{Path(args.sdf).suffix}"))
            _write_sdf_from_samples(
                path=abs_sdf_path,
                x=x_cpu + shift.unsqueeze(0),
                h=h_cpu,
                edge_index=edge_index_cpu,
                edge_type=edge_type_cpu,
                ptr=ptr_cpu,
            )
            print(f"Wrote absolute-coordinate SDF to {abs_sdf_path}")
            if repaired is not None:
                raw_abs_sdf_path = str(Path(args.sdf).with_name(f"{Path(args.sdf).stem}_raw_abs{Path(args.sdf).suffix}"))
                _write_sdf_from_samples(
                    path=raw_abs_sdf_path,
                    x=raw_x_cpu + shift.unsqueeze(0),
                    h=raw_h_cpu,
                    edge_index=raw_edge_index_cpu,
                    edge_type=raw_edge_type_cpu,
                    ptr=raw_ptr_cpu,
                )
                print(f"Wrote raw absolute-coordinate SDF to {raw_abs_sdf_path}")


if __name__ == "__main__":
    main()
