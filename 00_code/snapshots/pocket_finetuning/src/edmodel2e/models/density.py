from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityEncoder3D(nn.Module):
    def __init__(self, *, in_channels: int = 1, out_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.AvgPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.AvgPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv3d(128, out_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if x.dim() != 5:
            raise ValueError(f"DensityEncoder3D expects 4D/5D input, got {tuple(x.shape)}")
        return self.encoder(x)


@torch.no_grad()
def sample_volume_at_points(
    *,
    volume: torch.Tensor,
    points_xyz: torch.Tensor,
    batch: torch.Tensor,
    grid_extent: float,
    align_corners: bool = True,
) -> torch.Tensor:
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    if points_xyz.dim() != 2 or points_xyz.size(-1) != 3:
        raise ValueError(f"points_xyz must be [N,3], got {tuple(points_xyz.shape)}")
    if batch.dim() != 1 or batch.numel() != points_xyz.size(0):
        raise ValueError("batch must be [N] matching points_xyz")

    num_graphs, channels, _, _, _ = volume.shape
    num_nodes = int(points_xyz.size(0))
    if num_nodes == 0:
        return volume.new_zeros((0, channels))

    counts = torch.bincount(batch, minlength=num_graphs)
    max_nodes = int(counts.max().item()) if counts.numel() else 0
    if max_nodes <= 0:
        return volume.new_zeros((num_nodes, channels))

    padded_points = volume.new_zeros((num_graphs, max_nodes, 3))
    for graph_idx in range(num_graphs):
        node_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if node_idx.numel() == 0:
            continue
        padded_points[graph_idx, : node_idx.numel()] = points_xyz[node_idx]

    grid = (padded_points / max(float(grid_extent), 1e-6)).clamp(-1.0, 1.0)
    grid = grid.view(num_graphs, max_nodes, 1, 1, 3)
    sampled = F.grid_sample(volume, grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
    sampled = sampled.squeeze(-1).squeeze(-1).transpose(1, 2)

    out = volume.new_zeros((num_nodes, channels))
    for graph_idx in range(num_graphs):
        node_idx = (batch == graph_idx).nonzero(as_tuple=False).view(-1)
        if node_idx.numel() == 0:
            continue
        out[node_idx] = sampled[graph_idx, : node_idx.numel()]
    return out


def _fibonacci_sphere(*, num_samples: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")
    idx = torch.arange(num_samples, device=device, dtype=dtype)
    phi = torch.acos(1 - 2 * (idx + 0.5) / float(num_samples))
    theta = torch.pi * (1 + 5 ** 0.5) * idx
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)
    return torch.stack([x, y, z], dim=-1)


@torch.no_grad()
def sample_volume_shell_features(
    *,
    volume: torch.Tensor,
    centers_xyz: torch.Tensor,
    batch: torch.Tensor,
    radii: list[float],
    grid_extent: float,
    num_directions: int = 14,
) -> torch.Tensor:
    """
    Returns concatenated shell-mean features for each center:
      [N, C * (1 + len(radii))]
    The first block is the center-point feature.
    """
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    if centers_xyz.dim() != 2 or centers_xyz.size(-1) != 3:
        raise ValueError(f"centers_xyz must be [N,3], got {tuple(centers_xyz.shape)}")
    if batch.dim() != 1 or batch.numel() != centers_xyz.size(0):
        raise ValueError("batch must be [N] matching centers_xyz")

    center_feat = sample_volume_at_points(
        volume=volume,
        points_xyz=centers_xyz,
        batch=batch,
        grid_extent=grid_extent,
    )
    if centers_xyz.numel() == 0:
        return center_feat

    directions = _fibonacci_sphere(
        num_samples=int(num_directions),
        device=centers_xyz.device,
        dtype=centers_xyz.dtype,
    )  # [S,3]

    feats = [center_feat]
    for radius in radii:
        shell_points = centers_xyz.unsqueeze(1) + float(radius) * directions.unsqueeze(0)  # [N,S,3]
        shell_points_flat = shell_points.reshape(-1, 3)
        shell_batch = batch.unsqueeze(1).expand(-1, directions.size(0)).reshape(-1)
        shell_feat = sample_volume_at_points(
            volume=volume,
            points_xyz=shell_points_flat,
            batch=shell_batch,
            grid_extent=grid_extent,
        )
        shell_feat = shell_feat.view(centers_xyz.size(0), directions.size(0), -1).mean(dim=1)
        feats.append(shell_feat)
    return torch.cat(feats, dim=-1)


@torch.no_grad()
def sample_volume_directional_shell_features(
    *,
    volume: torch.Tensor,
    centers_xyz: torch.Tensor,
    batch: torch.Tensor,
    radii: list[float],
    grid_extent: float,
    num_directions: int = 14,
) -> torch.Tensor:
    """
    Returns directional density features without averaging over directions:
      [N, C * (1 + len(radii) * num_directions)]
    This preserves anisotropic shape information.
    """
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")
    if centers_xyz.dim() != 2 or centers_xyz.size(-1) != 3:
        raise ValueError(f"centers_xyz must be [N,3], got {tuple(centers_xyz.shape)}")
    if batch.dim() != 1 or batch.numel() != centers_xyz.size(0):
        raise ValueError("batch must be [N] matching centers_xyz")

    center_feat = sample_volume_at_points(
        volume=volume,
        points_xyz=centers_xyz,
        batch=batch,
        grid_extent=grid_extent,
    )
    if centers_xyz.numel() == 0:
        return center_feat

    directions = _fibonacci_sphere(
        num_samples=int(num_directions),
        device=centers_xyz.device,
        dtype=centers_xyz.dtype,
    )

    feats = [center_feat]
    for radius in radii:
        shell_points = centers_xyz.unsqueeze(1) + float(radius) * directions.unsqueeze(0)  # [N,S,3]
        shell_points_flat = shell_points.reshape(-1, 3)
        shell_batch = batch.unsqueeze(1).expand(-1, directions.size(0)).reshape(-1)
        shell_feat = sample_volume_at_points(
            volume=volume,
            points_xyz=shell_points_flat,
            batch=shell_batch,
            grid_extent=grid_extent,
        )
        shell_feat = shell_feat.view(centers_xyz.size(0), directions.size(0), -1).reshape(centers_xyz.size(0), -1)
        feats.append(shell_feat)
    return torch.cat(feats, dim=-1)


@torch.no_grad()
def compute_density_center(
    *,
    volume: torch.Tensor,  # [B,C,D,H,W]
    grid_extent: float,
) -> torch.Tensor:
    """
    Estimate density center-of-mass in the same coordinate frame used by the grid.
    Returns [B,3].
    """
    if volume.dim() != 5:
        raise ValueError(f"volume must be [B,C,D,H,W], got {tuple(volume.shape)}")

    batch_size, _, depth, height, width = volume.shape
    device = volume.device
    dtype = volume.dtype

    xs = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(width),
        float(grid_extent) - float(grid_extent) / float(width),
        width,
        device=device,
        dtype=dtype,
    )
    ys = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(height),
        float(grid_extent) - float(grid_extent) / float(height),
        height,
        device=device,
        dtype=dtype,
    )
    zs = torch.linspace(
        -float(grid_extent) + float(grid_extent) / float(depth),
        float(grid_extent) - float(grid_extent) / float(depth),
        depth,
        device=device,
        dtype=dtype,
    )
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    coords = torch.stack([xx, yy, zz], dim=-1)  # [D,H,W,3]

    weights = volume.mean(dim=1).clamp_min(0.0)  # [B,D,H,W]
    denom = weights.reshape(batch_size, -1).sum(dim=1, keepdim=True).clamp_min(1e-8)
    centers = (weights.unsqueeze(-1) * coords.unsqueeze(0)).reshape(batch_size, -1, 3).sum(dim=1) / denom
    return centers
