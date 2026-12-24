from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1] / "snapshots" / "pretraining"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from edmodel2e.data import _load_triplet  # noqa: E402
from edmodel2e.density_augmentation import _blur_one_sigma  # noqa: E402
from edmodel2e.io import TripletPaths  # noqa: E402
from edmodel2e.models.hybrid import HybridEDDiffusion  # noqa: E402
from edmodel2e.utils import seed_all  # noqa: E402
from sample import _write_sdf_from_samples  # noqa: E402
from train import _build_model  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_id(sdf_path: Path) -> str:
    if sdf_path.name == "ligand.sdf" and sdf_path.parent.name == "structures":
        return f"{sdf_path.parent.parent.parent.name}_{sdf_path.parent.parent.name}"
    return sdf_path.stem


def _load_item(row: list[str], data_cfg: dict) -> tuple[object, TripletPaths]:
    if len(row) != 3:
        raise ValueError(f"Protein triplet rows require exactly 3 columns, got {len(row)}")
    paths = TripletPaths(sdf_path=row[2], cctbx_path=row[1], protein_cctbx_path=row[0])
    data = _load_triplet(
        paths,
        prefer_ligand_coords=bool(data_cfg.get("prefer_ligand_coords", True)),
        normalize_density=bool(data_cfg.get("normalize_density", True)),
        density_axis_order=str(data_cfg.get("density_axis_order", "dhw")),
        density_norm_mode=str(data_cfg.get("density_norm_mode", "sample_max")),
        density_global_scale=float(data_cfg.get("density_global_scale", 2.3)),
        input_representation=str(data_cfg.get("input_representation", "cctbx")),
    )
    return data, paths


def main() -> None:
    parser = argparse.ArgumentParser(description="300-step Renoise-guided ED-only sampling shard.")
    parser.add_argument("--registry", default="configs/full_atom_trueed_baseline_v12_eval.yaml")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--list", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--num-mols", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--global-start-index", type=int, default=0)
    parser.add_argument("--allow-unregistered-checkpoint", action="store_true")
    parser.add_argument("--blur-sigma", type=float, required=True, help="Fixed ligand ED Gaussian sigma in Angstrom.")
    parser.add_argument("--sample-chunk-size", type=int, default=None, help="Generate a large pocket batch in bounded sequential sub-batches.")
    args = parser.parse_args()

    registry_path = (PROJECT_ROOT / args.registry).resolve()
    registry = yaml.safe_load(registry_path.read_text())
    baseline = registry["baseline"]
    eval_cfg = registry["evaluation"]
    enable_protein_condition = bool(
        eval_cfg.get("enable_protein_condition", baseline.get("protein_condition_during_evaluation", False))
    )
    ckpt_arg = Path(args.ckpt or baseline["checkpoint"])
    ckpt_path = (ckpt_arg if ckpt_arg.is_absolute() else PROJECT_ROOT / ckpt_arg).resolve()
    list_arg = Path(args.list or eval_cfg["list"])
    list_path = (list_arg if list_arg.is_absolute() else PROJECT_ROOT / list_arg).resolve()
    out_arg = Path(args.out)
    out_dir = (out_arg if out_arg.is_absolute() else PROJECT_ROOT / out_arg).resolve()
    if out_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    if args.resume and not out_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume; output directory does not exist: {out_dir}")
    if not ckpt_path.is_file() or not list_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint or evaluation list: {ckpt_path} ; {list_path}")

    expected_sha = str(baseline["checkpoint_sha256"])
    actual_sha = _sha256(ckpt_path)
    if actual_sha != expected_sha and not args.allow_unregistered_checkpoint:
        raise RuntimeError(f"Checkpoint checksum mismatch: expected {expected_sha}, got {actual_sha}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" not in checkpoint or "model_ema" not in checkpoint:
        raise RuntimeError("Baseline checkpoint must contain embedded config and model_ema weights")
    cfg = checkpoint["config"]
    data_cfg = cfg.get("data", {}) or {}
    weights = checkpoint["model_ema"]
    model: HybridEDDiffusion = _build_model(cfg).to(torch.device(args.device))
    # This epoch-20 clean checkpoint predates a zero-initialized count-ED projection.
    # Permit only those four absent parameters; any other state mismatch remains fatal.
    incompatible = model.load_state_dict(weights, strict=False)
    allowed_missing = {
        "count_ed_feature_proj.0.weight",
        "count_ed_feature_proj.0.bias",
        "count_ed_feature_proj.2.weight",
        "count_ed_feature_proj.2.bias",
    }
    if set(incompatible.missing_keys) - allowed_missing or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint load produced incompatibilities: {incompatible}")
    model.sample_step_mode = str(eval_cfg["sample_step_mode"])
    model.eval()

    rows = [line.split("\t") for line in list_path.read_text().splitlines() if line.strip()]
    if any(len(row) != 3 for row in rows):
        raise ValueError("Evaluation list contains a row that is not a 3-column protein triplet")
    item_count = min(len(rows), int(args.max_items or eval_cfg["selection_count"]))
    if args.global_start_index < 0:
        raise ValueError("global-start-index must be nonnegative")
    rows = rows[:item_count]
    num_mols = int(args.num_mols or eval_cfg["samples_per_pocket"])
    seed = int(eval_cfg["seed"])
    steps = int(eval_cfg["steps"])
    if steps != 300 or model.sample_step_mode != "renoise_clean":
        raise ValueError("Registered formal sampling contract requires 300 renoise_clean steps")

    if not args.resume:
        out_dir.mkdir(parents=True)
    sdf_dir = out_dir / "sdf_guided"
    sdf_dir.mkdir(exist_ok=bool(args.resume))
    manifest = {
        "status": "running",
        "baseline_id": baseline["id"],
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": actual_sha,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "weights": "model_ema",
        "evaluation_list": str(list_path),
        "evaluation_list_sha256": _sha256(list_path),
        "selection": "fixed shard rows in original list order",
        "global_start_index": int(args.global_start_index),
        "num_items": item_count,
        "num_mols_per_item": num_mols,
        "steps": steps,
        "sample_step_mode": model.sample_step_mode,
        "step_schedule": str(eval_cfg.get("step_schedule", "uniform")),
        "seed": seed,
        "raw_only": False,
        "renoise_guided": True,
        "renoise_geometry_projection": True,
        "protein_conditioning": False,
        "pocket_guidance": False,
        "final_repair_filtering": False,
        "enable_protein_condition": enable_protein_condition,
        "prefer_ligand_coords_for_sampling": False,
        "device": str(args.device),
        "rows_completed": 0,
        "ligand_ed_blur_sigma_angstrom": float(args.blur_sigma),
        "blur_method": "training augmentation implementation: expm1(log1p ED), separable Gaussian, mass preserve, log1p",
    }
    if args.resume:
        previous_manifest_path = out_dir / "manifest.json"
        previous_manifest = json.loads(previous_manifest_path.read_text())
        invariant_keys = (
            "baseline_id",
            "checkpoint_sha256",
            "evaluation_list_sha256",
            "num_items",
            "num_mols_per_item",
            "steps",
            "sample_step_mode",
            "step_schedule",
            "seed",
            "raw_only",
            "renoise_guided",
            "enable_protein_condition",
        )
        for key in invariant_keys:
            if previous_manifest.get(key) != manifest.get(key):
                raise RuntimeError(
                    f"Resume manifest mismatch for {key}: "
                    f"existing={previous_manifest.get(key)!r}, requested={manifest.get(key)!r}"
                )
        completed = int(previous_manifest.get("rows_completed", 0))
        existing_rows = [
            json.loads(line)
            for line in (out_dir / "summary.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if len(existing_rows) != completed or completed > item_count:
            raise RuntimeError(
                f"Resume row count mismatch: manifest={completed}, summary={len(existing_rows)}, "
                f"requested={item_count}"
            )
        expected_ids = [_sample_id(Path(row[2])) for row in rows[:completed]]
        actual_ids = [str(row.get("sample_id")) for row in existing_rows]
        if actual_ids != expected_ids:
            raise RuntimeError("Existing summary rows do not match the registered list prefix")
        manifest["rows_completed"] = completed
        manifest["status"] = "running"
    else:
        completed = 0
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary_path = out_dir / "summary.jsonl"
    started = time.time()
    with summary_path.open("a" if args.resume else "w") as summary:
        for item_idx, row in enumerate(rows[completed:], start=completed):
            item_started = time.time()
            # Reference coordinates are not a generation condition. Some
            # pockets have stale ligand_coords.npy caches that do not match
            # the reference SDF atom count, so load the canonical SDF only.
            sampling_data_cfg = {**data_cfg, "prefer_ligand_coords": False}
            data, paths = _load_item(row, sampling_data_cfg)
            atom_count = int(data.h.numel())
            raw_density = torch.expm1(data.cctbx.clamp_min(0.0))
            blurred_density = _blur_one_sigma(raw_density, sigma_angstrom=float(args.blur_sigma), grid_extent=float(model.grid_extent))
            source_mass = raw_density.sum(dim=(1, 2, 3, 4), keepdim=True)
            blurred_mass = blurred_density.sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
            data.cctbx = torch.log1p((blurred_density * (source_mass / blurred_mass)).clamp_min(0.0))
            seed_all(seed + int(args.global_start_index) + item_idx)
            device = torch.device(args.device)
            chunk_size = int(args.sample_chunk_size or num_mols)
            if chunk_size <= 0:
                raise ValueError("sample-chunk-size must be positive")
            result_parts = []
            counts = []
            for chunk_start in range(0, num_mols, chunk_size):
                chunk_count = min(chunk_size, num_mols - chunk_start)
                with torch.no_grad():
                    part = model.sample(
                        atom_counts=torch.full((chunk_count,), atom_count, dtype=torch.long, device=device),
                        cctbx=data.cctbx.to(device),
                        protein_cctbx=(data.protein_cctbx.to(device) if hasattr(data, "protein_cctbx") else None),
                        enable_protein_condition=enable_protein_condition,
                        steps=steps,
                        step_schedule=str(eval_cfg.get("step_schedule", "uniform")),
                        stepwise_repair=True,
                        stepwise_repair_start_t=300,
                        pocket_guidance=False,
                        raw_snapshot_count=0,
                    )
                part_counts = (part["ptr"][1:] - part["ptr"][:-1]).detach().cpu().tolist()
                if len(part_counts) != chunk_count or any(int(count) != atom_count for count in part_counts):
                    raise RuntimeError(
                        f"Unexpected generated atom counts at row {item_idx}: {part_counts}, expected {atom_count}"
                    )
                counts.extend(int(count) for count in part_counts)
                node_offset = chunk_start * atom_count
                result_parts.append({
                    "x": part["x"].detach().cpu(),
                    "h": part["h"].detach().cpu(),
                    "edge_index": part["edge_index"].detach().cpu() + node_offset,
                    "edge_type": part["edge_type"].detach().cpu(),
                })
                del part
            result = {
                "x": torch.cat([part["x"] for part in result_parts], dim=0),
                "h": torch.cat([part["h"] for part in result_parts], dim=0),
                "edge_index": torch.cat([part["edge_index"] for part in result_parts], dim=1),
                "edge_type": torch.cat([part["edge_type"] for part in result_parts], dim=0),
                "ptr": torch.arange(num_mols + 1, dtype=torch.long) * atom_count,
            }
            if len(counts) != num_mols:
                raise RuntimeError(f"Generated {len(counts)} samples, expected {num_mols}")
            sample_id = _sample_id(Path(paths.sdf_path))
            sdf_path = sdf_dir / f"{sample_id}.sdf"
            _write_sdf_from_samples(
                path=str(sdf_path),
                x=result["x"],
                h=result["h"],
                edge_index=result["edge_index"],
                edge_type=result["edge_type"],
                ptr=result["ptr"],
                name_prefix=sample_id,
            )
            record = {
                "sample_id": sample_id,
                "sdf_path": paths.sdf_path,
                "ligand_cctbx_path": paths.cctbx_path,
                "protein_cctbx_path": paths.protein_cctbx_path,
                "generated_sdf_guided": str(sdf_path),
                "expected_num_mols_per_item": num_mols,
                "num_selected": num_mols,
                "gt_atom_count": atom_count,
                "raw_atom_counts": [int(value) for value in counts],
                "final_atom_counts": [int(value) for value in counts],
                "ligand_ed_blur_sigma_angstrom": float(args.blur_sigma),
            }
            summary.write(json.dumps(record) + "\n")
            summary.flush()
            manifest["rows_completed"] = item_idx + 1
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(
                f"[{item_idx + 1}/{item_count}] {sample_id} atoms={atom_count} "
                f"mols={num_mols} sec={time.time() - item_started:.1f}",
                flush=True,
            )

    manifest["status"] = "completed"
    manifest["elapsed_seconds"] = round(time.time() - started, 3)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Completed {item_count} pockets x {num_mols} Renoise-guided molecules: {out_dir}")


if __name__ == "__main__":
    main()
