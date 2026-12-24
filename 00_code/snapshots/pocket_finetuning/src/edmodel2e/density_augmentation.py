from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F


def epoch_schedule_value(epoch: int, values: Sequence[float]) -> float:
    if int(epoch) < 1:
        raise ValueError(f"epoch must be >= 1, got {epoch}")
    if not values:
        raise ValueError("schedule values must not be empty")
    return float(values[min(int(epoch) - 1, len(values) - 1)])


def _gaussian_kernel1d(*, sigma: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    radius = max(int(math.ceil(3.0 * float(sigma))), 1)
    coordinates = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel = torch.exp(-0.5 * (coordinates / float(sigma)).square())
    return kernel / kernel.sum()


def gaussian_blur_3d(volume: torch.Tensor, *, sigma: float) -> torch.Tensor:
    if volume.ndim != 5:
        raise ValueError(f"Expected [B,C,D,H,W] volume, got {tuple(volume.shape)}")
    kernel = _gaussian_kernel1d(sigma=float(sigma), dtype=volume.dtype, device=volume.device)
    radius = kernel.numel() // 2
    channels = int(volume.shape[1])
    output = volume
    for padding, shape in (
        ((radius, radius, 0, 0, 0, 0), (1, 1, 1, 1, kernel.numel())),
        ((0, 0, radius, radius, 0, 0), (1, 1, 1, kernel.numel(), 1)),
        ((0, 0, 0, 0, radius, radius), (1, 1, kernel.numel(), 1, 1)),
    ):
        weight = kernel.view(shape).expand(channels, 1, *shape[2:])
        output = F.conv3d(F.pad(output, padding), weight, groups=channels)
    return output


@torch.no_grad()
def augment_log1p_ligand_density(
    density: torch.Tensor,
    *,
    probability: float,
    sigma_values: Sequence[float],
    sigma_weights: Sequence[float] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if density.ndim != 5:
        raise ValueError(f"Expected [B,C,D,H,W] density, got {tuple(density.shape)}")
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0,1], got {probability}")
    sigmas = [float(value) for value in sigma_values]
    if not sigmas or any(not math.isfinite(value) or value <= 0.0 for value in sigmas):
        raise ValueError("sigma_values must contain finite positive values")
    weights = [1.0] * len(sigmas) if sigma_weights is None else [float(value) for value in sigma_weights]
    if len(weights) != len(sigmas) or any(not math.isfinite(value) or value < 0.0 for value in weights):
        raise ValueError("sigma_weights must match sigma_values and be finite nonnegative values")
    if sum(weights) <= 0.0:
        raise ValueError("sigma_weights must have positive total weight")

    batch_size = int(density.shape[0])
    selected = torch.rand(batch_size, device=density.device, generator=generator) < probability
    num_selected = int(selected.sum().item())
    stats: dict[str, Any] = {
        "num_items": batch_size,
        "num_blurred": num_selected,
        "probability": probability,
        "sigma_counts": {f"{sigma:g}": 0 for sigma in sigmas},
    }
    if num_selected == 0:
        return density, stats

    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=density.device)
    sigma_indices = torch.multinomial(
        weight_tensor,
        num_samples=batch_size,
        replacement=True,
        generator=generator,
    )
    raw_density = torch.expm1(density.clamp_min(0.0))
    augmented_raw = raw_density.clone()
    for sigma_index, sigma in enumerate(sigmas):
        group_mask = selected & (sigma_indices == sigma_index)
        group_size = int(group_mask.sum().item())
        if group_size == 0:
            continue
        source = raw_density[group_mask]
        blurred = gaussian_blur_3d(source, sigma=sigma)
        source_mass = source.sum(dim=(1, 2, 3, 4), keepdim=True)
        blurred_mass = blurred.sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-12)
        augmented_raw[group_mask] = blurred * (source_mass / blurred_mass)
        stats["sigma_counts"][f"{sigma:g}"] = group_size

    return torch.log1p(augmented_raw.clamp_min(0.0)), stats


def _validate_weighted_values(
    *,
    name: str,
    values: Sequence[float],
    weights: Sequence[float] | None,
    min_value: float | None = None,
    max_value: float | None = None,
) -> tuple[list[float], list[float]]:
    parsed_values = [float(value) for value in values]
    if not parsed_values:
        raise ValueError(f"{name} must not be empty")
    for value in parsed_values:
        if not math.isfinite(value):
            raise ValueError(f"{name} values must be finite")
        if min_value is not None and value < float(min_value):
            raise ValueError(f"{name} values must be >= {min_value}")
        if max_value is not None and value > float(max_value):
            raise ValueError(f"{name} values must be <= {max_value}")

    parsed_weights = [1.0] * len(parsed_values) if weights is None else [float(weight) for weight in weights]
    if len(parsed_weights) != len(parsed_values):
        raise ValueError(f"{name} weights must match values")
    if any(not math.isfinite(weight) or weight < 0.0 for weight in parsed_weights):
        raise ValueError(f"{name} weights must be finite nonnegative values")
    if sum(parsed_weights) <= 0.0:
        raise ValueError(f"{name} weights must have positive total weight")
    return parsed_values, parsed_weights


@torch.no_grad()
def augment_log1p_ligand_density_predstyle(
    density: torch.Tensor,
    *,
    probability: float,
    threshold_percentiles: Sequence[float],
    gamma_values: Sequence[float],
    mix_values: Sequence[float],
    threshold_weights: Sequence[float] | None = None,
    gamma_weights: Sequence[float] | None = None,
    mix_weights: Sequence[float] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply a conservative predicted-ED style transform to log1p ligand density.

    The transform sharpens high-density support with a per-sample percentile and
    gamma, preserves raw density mass, then mixes it back with the original map.
    Keeping the original component avoids the hard A1 calibration failure mode
    where QED dropped sharply despite improved geometry.
    """
    if density.ndim != 5:
        raise ValueError(f"Expected [B,C,D,H,W] density, got {tuple(density.shape)}")
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0,1], got {probability}")
    percentiles, percentile_weights = _validate_weighted_values(
        name="threshold_percentiles",
        values=threshold_percentiles,
        weights=threshold_weights,
        min_value=0.0,
        max_value=100.0,
    )
    gammas, parsed_gamma_weights = _validate_weighted_values(
        name="gamma_values",
        values=gamma_values,
        weights=gamma_weights,
        min_value=1e-6,
    )
    mixes, parsed_mix_weights = _validate_weighted_values(
        name="mix_values",
        values=mix_values,
        weights=mix_weights,
        min_value=0.0,
        max_value=1.0,
    )

    batch_size = int(density.shape[0])
    selected = torch.rand(batch_size, device=density.device, generator=generator) < probability
    selected_indices = torch.nonzero(selected, as_tuple=False).flatten()
    num_selected = int(selected_indices.numel())
    stats: dict[str, Any] = {
        "num_items": batch_size,
        "num_predstyle": num_selected,
        "probability": probability,
        "threshold_counts": {f"{value:g}": 0 for value in percentiles},
        "gamma_counts": {f"{value:g}": 0 for value in gammas},
        "mix_counts": {f"{value:g}": 0 for value in mixes},
    }
    if num_selected == 0:
        return density, stats

    percentile_index = torch.multinomial(
        torch.tensor(percentile_weights, dtype=torch.float32, device=density.device),
        num_samples=num_selected,
        replacement=True,
        generator=generator,
    )
    gamma_index = torch.multinomial(
        torch.tensor(parsed_gamma_weights, dtype=torch.float32, device=density.device),
        num_samples=num_selected,
        replacement=True,
        generator=generator,
    )
    mix_index = torch.multinomial(
        torch.tensor(parsed_mix_weights, dtype=torch.float32, device=density.device),
        num_samples=num_selected,
        replacement=True,
        generator=generator,
    )

    raw_density = torch.expm1(density.clamp_min(0.0))
    augmented_raw = raw_density.clone()
    eps = torch.finfo(raw_density.dtype).eps
    for offset, batch_index in enumerate(selected_indices.tolist()):
        percentile = float(percentiles[int(percentile_index[offset].item())])
        gamma = float(gammas[int(gamma_index[offset].item())])
        mix = float(mixes[int(mix_index[offset].item())])
        stats["threshold_counts"][f"{percentile:g}"] += 1
        stats["gamma_counts"][f"{gamma:g}"] += 1
        stats["mix_counts"][f"{mix:g}"] += 1

        source = raw_density[batch_index : batch_index + 1]
        source_mass = source.sum()
        if float(source_mass.item()) <= 0.0:
            continue
        threshold = torch.quantile(source.flatten(), percentile / 100.0)
        peak = source.max()
        denom = (peak - threshold).clamp_min(eps)
        support = ((source - threshold).clamp_min(0.0) / denom).pow(gamma) * peak
        support_mass = support.sum()
        if float(support_mass.item()) <= 0.0:
            continue
        support = support * (source_mass / support_mass.clamp_min(eps))
        augmented_raw[batch_index : batch_index + 1] = ((1.0 - mix) * source) + (mix * support)

    return torch.log1p(augmented_raw.clamp_min(0.0)), stats
