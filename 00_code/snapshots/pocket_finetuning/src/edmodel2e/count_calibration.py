from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def density_count_stats(cctbx: torch.Tensor) -> dict[str, float]:
    flat = cctbx.detach().float().flatten().clamp_min(0.0)
    if flat.numel() == 0:
        return {
            "density_mean": 0.0,
            "density_std": 0.0,
            "density_max": 0.0,
            "density_mass_log": 0.0,
            "density_frac_005": 0.0,
            "density_frac_010": 0.0,
            "density_frac_020": 0.0,
            "density_frac_040": 0.0,
        }
    return {
        "density_mean": float(flat.mean().item()),
        "density_std": float(flat.std(unbiased=False).item()),
        "density_max": float(flat.max().item()),
        "density_mass_log": float(torch.log1p(flat.sum()).item()),
        "density_frac_005": float((flat > 0.05).float().mean().item()),
        "density_frac_010": float((flat > 0.10).float().mean().item()),
        "density_frac_020": float((flat > 0.20).float().mean().item()),
        "density_frac_040": float((flat > 0.40).float().mean().item()),
    }


def count_distribution_features(
    *,
    probs: torch.Tensor,
    size_min_n: int,
    selected_n: int | None = None,
) -> dict[str, float | int]:
    p = probs.detach().float()
    if p.dim() == 2:
        p = p[0]
    if p.numel() == 0:
        return {
            "pred_n": int(selected_n or size_min_n),
            "expected_n": float(selected_n or size_min_n),
            "top1_prob": 0.0,
            "top2_prob": 0.0,
            "top_margin": 0.0,
            "entropy": 0.0,
        }
    vals, idx = torch.topk(p, k=min(2, int(p.numel())), dim=-1)
    pred_n = int(idx[0].item()) + int(size_min_n)
    support = torch.arange(int(size_min_n), int(size_min_n) + int(p.numel()), device=p.device, dtype=p.dtype)
    expected_n = float((p * support).sum().item())
    top1 = float(vals[0].item())
    top2 = float(vals[1].item()) if vals.numel() > 1 else 0.0
    entropy = float((-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum()).item())
    return {
        "pred_n": int(selected_n if selected_n is not None else pred_n),
        "argmax_n": int(pred_n),
        "expected_n": expected_n,
        "top1_prob": top1,
        "top2_prob": top2,
        "top_margin": top1 - top2,
        "entropy": entropy,
    }


def _bucket_value(value: float, edges: list[float]) -> int:
    out = 0
    for edge in edges:
        if float(value) >= float(edge):
            out += 1
        else:
            break
    return out


def _count_bin(count: int, width: int) -> int:
    width = max(int(width), 1)
    return int(count) // width


class AtomCountCalibrator:
    def __init__(self, payload: dict[str, Any]):
        self.payload = dict(payload)
        self.count_bin_width = int(self.payload.get("count_bin_width", 4))
        self.margin_edges = [float(v) for v in self.payload.get("margin_edges", [])]
        self.mass_edges = [float(v) for v in self.payload.get("mass_edges", [])]
        self.min_count = self.payload.get("min_count")
        self.max_count = self.payload.get("max_count")

    @classmethod
    def load(cls, path: str | Path) -> "AtomCountCalibrator":
        with Path(path).open("r") as f:
            return cls(json.load(f))

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(self.payload, f, indent=2, sort_keys=True)

    def _lookup_offset(self, *, pred_n: int, margin: float, mass_log: float) -> tuple[int, str]:
        count_bin = _count_bin(int(pred_n), self.count_bin_width)
        margin_bin = _bucket_value(float(margin), self.margin_edges)
        mass_bin = _bucket_value(float(mass_log), self.mass_edges)
        tables = self.payload.get("tables", {}) or {}

        key = f"{count_bin}:{margin_bin}:{mass_bin}"
        if key in tables.get("count_margin_mass", {}):
            return int(tables["count_margin_mass"][key]["offset"]), f"count_margin_mass:{key}"

        key = f"{count_bin}:{margin_bin}"
        if key in tables.get("count_margin", {}):
            return int(tables["count_margin"][key]["offset"]), f"count_margin:{key}"

        key = str(count_bin)
        if key in tables.get("count", {}):
            return int(tables["count"][key]["offset"]), f"count:{key}"

        return int(self.payload.get("global_offset", 0)), "global"

    def apply(
        self,
        *,
        selected_n: int,
        probs: torch.Tensor,
        cctbx: torch.Tensor,
        size_min_n: int,
        model_min_n: int,
        model_max_n: int,
        atom_count_min: int | None = None,
        atom_count_max: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        dist = count_distribution_features(probs=probs, size_min_n=int(size_min_n), selected_n=int(selected_n))
        dens = density_count_stats(cctbx)
        offset, rule = self._lookup_offset(
            pred_n=int(dist["pred_n"]),
            margin=float(dist["top_margin"]),
            mass_log=float(dens["density_mass_log"]),
        )
        calibrated = int(selected_n) + int(offset)
        lower = int(model_min_n)
        upper = int(model_max_n)
        if self.min_count is not None:
            lower = max(lower, int(self.min_count))
        if self.max_count is not None:
            upper = min(upper, int(self.max_count))
        if atom_count_min is not None:
            lower = max(lower, int(atom_count_min))
        if atom_count_max is not None:
            upper = min(upper, int(atom_count_max))
        calibrated = max(lower, min(upper, calibrated))
        return calibrated, {
            "raw_selected_n": int(selected_n),
            "selected_n": int(calibrated),
            "offset": int(offset),
            "rule": rule,
            "features": {**dist, **dens},
        }
