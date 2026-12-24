from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import torch


@dataclass
class GeoCouplingSample:
    s: torch.Tensor
    t_pos: torch.Tensor
    t_node: torch.Tensor
    t_edge: torch.Tensor
    mode: str


class GeoCoupling3D:
    """Online intrinsic geodesic coupling over (coordinate, atom, bond) progress."""

    def __init__(
        self,
        *,
        warmup_steps: int = 200,
        buffer_size: int = 1000,
        outer_update_interval: int = 100,
        grid_res: int = 24,
        path_points: int = 64,
        trust_prob: float = 0.5,
        tube_sigma: float = 0.05,
        ema_decay: float = 0.9,
        min_buffer: int = 64,
        max_fit_points: int = 512,
        transition_length_weight: bool = True,
        optimize_surrogate: bool = False,
        max_modal_spread: float | None = None,
        seed: int = 42,
    ) -> None:
        if grid_res < 2:
            raise ValueError("grid_res must be >= 2")
        if path_points < 2:
            raise ValueError("path_points must be >= 2")
        self.warmup_steps = int(warmup_steps)
        self.buffer_size = int(buffer_size)
        self.outer_update_interval = int(outer_update_interval)
        self.grid_res = int(grid_res)
        self.path_points = int(path_points)
        self.trust_prob = float(trust_prob)
        self.tube_sigma = float(tube_sigma)
        self.ema_decay = float(ema_decay)
        self.min_buffer = int(min_buffer)
        self.max_fit_points = int(max_fit_points)
        self.transition_length_weight = bool(transition_length_weight)
        self.optimize_surrogate = bool(optimize_surrogate)
        self.max_modal_spread = None if max_modal_spread is None else float(max_modal_spread)
        if self.max_modal_spread is not None and self.max_modal_spread < 0.0:
            raise ValueError("max_modal_spread must be non-negative")
        self.rng = np.random.default_rng(int(seed))
        self.buffer: deque[tuple[np.ndarray, float]] = deque(maxlen=self.buffer_size)
        self.path = self._initial_path()
        self.num_updates = 0
        self.last_update_step = 0
        self.last_update_status = "init"
        self.last_sample_mode = "init"

    @classmethod
    def from_config(cls, cfg: dict[str, Any], *, seed: int = 42) -> "GeoCoupling3D":
        return cls(
            warmup_steps=int(cfg.get("warmup_steps", 200)),
            buffer_size=int(cfg.get("buffer_size", 1000)),
            outer_update_interval=int(cfg.get("outer_update_interval", 100)),
            grid_res=int(cfg.get("grid_res", 24)),
            path_points=int(cfg.get("path_points", 64)),
            trust_prob=float(cfg.get("trust_prob", 0.5)),
            tube_sigma=float(cfg.get("tube_sigma", 0.05)),
            ema_decay=float(cfg.get("ema_decay", 0.9)),
            min_buffer=int(cfg.get("min_buffer", 64)),
            max_fit_points=int(cfg.get("max_fit_points", 512)),
            transition_length_weight=bool(cfg.get("transition_length_weight", True)),
            optimize_surrogate=bool(cfg.get("optimize_surrogate", False)),
            max_modal_spread=(float(cfg["max_modal_spread"]) if cfg.get("max_modal_spread") is not None else None),
            seed=int(cfg.get("seed", seed)),
        )

    def _initial_path(self) -> np.ndarray:
        s = np.linspace(0.0, 1.0, self.path_points, dtype=np.float64)
        return np.stack([s, s, s], axis=1)

    def sample(
        self,
        *,
        device: torch.device,
        num_graphs: int,
        num_timesteps: int,
        global_step: int,
    ) -> GeoCouplingSample:
        if global_step <= self.warmup_steps or len(self.buffer) < self.min_buffer:
            s_np = self.rng.random(3)
            mode = "warmup"
        elif random.random() < self.trust_prob:
            idx = int(self.rng.integers(0, self.path.shape[0]))
            s_np = self.path[idx] + self.rng.normal(0.0, self.tube_sigma, size=3)
            s_np = np.clip(s_np, 0.0, 1.0)
            mode = "trust"
        else:
            s_np = self.rng.random(3)
            mode = "explore"
        self.last_sample_mode = mode
        s = torch.tensor(s_np, dtype=torch.float32, device=device)
        t = ((1.0 - s) * float(max(int(num_timesteps) - 1, 1))).round().to(dtype=torch.long)
        t = t.clamp_(0, max(int(num_timesteps) - 1, 0))
        return GeoCouplingSample(
            s=s,
            t_pos=t[0].repeat(int(num_graphs)),
            t_node=t[1].repeat(int(num_graphs)),
            t_edge=t[2].repeat(int(num_graphs)),
            mode=mode,
        )

    def add_observation(self, *, s: torch.Tensor | np.ndarray, cost: float) -> None:
        if isinstance(s, torch.Tensor):
            s_np = s.detach().float().cpu().numpy()
        else:
            s_np = np.asarray(s, dtype=np.float64)
        if s_np.shape != (3,):
            raise ValueError(f"GeoCoupling observation progress must have shape (3,), got {s_np.shape}")
        cost_value = float(cost)
        if not math.isfinite(cost_value):
            return
        self.buffer.append((np.clip(s_np.astype(np.float64), 0.0, 1.0), cost_value))

    def maybe_update(self, *, global_step: int) -> bool:
        if len(self.buffer) < self.min_buffer:
            self.last_update_status = "waiting_buffer"
            return False
        if global_step <= self.warmup_steps:
            self.last_update_status = "waiting_warmup"
            return False
        if self.outer_update_interval > 0 and (global_step - self.last_update_step) < self.outer_update_interval:
            self.last_update_status = "waiting_interval"
            return False
        self.update_path()
        self.last_update_step = int(global_step)
        self.num_updates += 1
        self.last_update_status = "updated"
        return True

    def update_path(self) -> None:
        X, y = self._fit_data()
        grid = self._grid_points()
        cost = self._predict_cost_grid(X, y, grid).reshape(self.grid_res, self.grid_res, self.grid_res)
        new_path = self._dp_path(cost)
        new_path = self._resample_path(new_path, self.path_points)
        self.path = self._smooth_path(new_path)

    def _fit_data(self) -> tuple[np.ndarray, np.ndarray]:
        items = list(self.buffer)
        if self.max_fit_points > 0 and len(items) > self.max_fit_points:
            items = items[-self.max_fit_points :]
        X = np.stack([v[0] for v in items], axis=0).astype(np.float64)
        y = np.asarray([v[1] for v in items], dtype=np.float64)
        lo, hi = np.percentile(y, [5.0, 95.0]) if y.size >= 8 else (float(np.min(y)), float(np.max(y)))
        if hi > lo:
            y = np.clip(y, lo, hi)
        return X, y

    def _grid_points(self) -> np.ndarray:
        axis = np.linspace(0.0, 1.0, self.grid_res, dtype=np.float64)
        mesh = np.meshgrid(axis, axis, axis, indexing="ij")
        return np.stack([m.reshape(-1) for m in mesh], axis=1)

    def _predict_cost_grid(self, X: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, WhiteKernel

            kernel = RBF(length_scale=np.array([0.25, 0.25, 0.25]), length_scale_bounds=(0.03, 2.0)) + WhiteKernel(
                noise_level=1e-3,
                noise_level_bounds=(1e-6, 1.0),
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                alpha=1e-6,
                optimizer=("fmin_l_bfgs_b" if self.optimize_surrogate else None),
                n_restarts_optimizer=0,
                random_state=0,
            )
            gp.fit(X, y)
            pred = gp.predict(grid)
        except Exception:
            pred = self._rbf_fallback(X, y, grid)
            self.last_update_status = "updated_rbf_fallback"
        pred = np.asarray(pred, dtype=np.float64)
        pred = np.nan_to_num(pred, nan=float(np.nanmean(pred)), posinf=float(np.nanmax(pred)), neginf=float(np.nanmin(pred)))
        min_pred = float(np.min(pred))
        return pred - min_pred + 1e-6

    def _rbf_fallback(self, X: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
        length = 0.25
        chunks = []
        for start in range(0, grid.shape[0], 4096):
            G = grid[start : start + 4096]
            dist2 = ((G[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
            w = np.exp(-0.5 * dist2 / (length * length))
            chunks.append((w @ y) / np.maximum(w.sum(axis=1), 1e-8))
        return np.concatenate(chunks, axis=0)

    def _dp_path(self, cost: np.ndarray) -> np.ndarray:
        r = self.grid_res
        dp = np.full((r, r, r), np.inf, dtype=np.float64)
        prev = np.full((r, r, r, 3), -1, dtype=np.int16)
        moves = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        dp[0, 0, 0] = float(cost[0, 0, 0])
        for i in range(r):
            for j in range(r):
                for k in range(r):
                    base = dp[i, j, k]
                    if not math.isfinite(float(base)):
                        continue
                    for move in moves:
                        ni, nj, nk = i + move[0], j + move[1], k + move[2]
                        if ni >= r or nj >= r or nk >= r:
                            continue
                        length = math.sqrt(float(sum(v * v for v in move))) if self.transition_length_weight else 1.0
                        step_cost = 0.5 * (float(cost[i, j, k]) + float(cost[ni, nj, nk])) * length
                        candidate = base + step_cost
                        if candidate < dp[ni, nj, nk]:
                            dp[ni, nj, nk] = candidate
                            prev[ni, nj, nk] = (i, j, k)
        cells: list[tuple[int, int, int]] = []
        cur = (r - 1, r - 1, r - 1)
        while min(cur) >= 0:
            cells.append(cur)
            if cur == (0, 0, 0):
                break
            p = prev[cur[0], cur[1], cur[2]]
            cur = (int(p[0]), int(p[1]), int(p[2]))
        cells.reverse()
        return np.asarray(cells, dtype=np.float64) / float(max(r - 1, 1))

    def _resample_path(self, path: np.ndarray, n_points: int) -> np.ndarray:
        if path.shape[0] == n_points:
            return path
        if path.shape[0] <= 1:
            return self._initial_path()
        seg = np.linalg.norm(path[1:] - path[:-1], axis=1)
        dist = np.concatenate([[0.0], np.cumsum(seg)])
        if float(dist[-1]) <= 0.0:
            return self._initial_path()
        target = np.linspace(0.0, float(dist[-1]), n_points)
        out = np.stack([np.interp(target, dist, path[:, d]) for d in range(3)], axis=1)
        out[0] = 0.0
        out[-1] = 1.0
        return out

    def _smooth_path(self, new_path: np.ndarray) -> np.ndarray:
        smoothed = self.ema_decay * self.path + (1.0 - self.ema_decay) * new_path
        smoothed = self._limit_modal_spread(smoothed)
        smoothed = np.maximum.accumulate(smoothed, axis=0)
        smoothed = np.clip(smoothed, 0.0, 1.0)
        smoothed[0] = 0.0
        smoothed[-1] = 1.0
        return smoothed

    def _limit_modal_spread(self, path: np.ndarray) -> np.ndarray:
        if self.max_modal_spread is None:
            return path
        limit = float(self.max_modal_spread)
        if limit >= 1.0:
            return path
        center = path.mean(axis=1, keepdims=True)
        delta = path - center
        spread = path.max(axis=1, keepdims=True) - path.min(axis=1, keepdims=True)
        scale = np.minimum(1.0, limit / np.maximum(spread, 1e-12))
        return center + delta * scale

    def diagnostics(self) -> dict[str, float]:
        return {
            "buffer_size": float(len(self.buffer)),
            "updates": float(self.num_updates),
            "last_update_step": float(self.last_update_step),
            "path_mid_x": float(self.path[self.path.shape[0] // 2, 0]),
            "path_mid_h": float(self.path[self.path.shape[0] // 2, 1]),
            "path_mid_e": float(self.path[self.path.shape[0] // 2, 2]),
            "path_mean_spread": float(np.mean(self.path.max(axis=1) - self.path.min(axis=1))),
            "path_max_spread": float(np.max(self.path.max(axis=1) - self.path.min(axis=1))),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffer": [(s.tolist(), cost) for s, cost in self.buffer],
            "path": self.path.tolist(),
            "num_updates": self.num_updates,
            "last_update_step": self.last_update_step,
            "last_update_status": self.last_update_status,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buffer.clear()
        for s, cost in state.get("buffer", []):
            self.buffer.append((np.asarray(s, dtype=np.float64), float(cost)))
        path = np.asarray(state.get("path", self.path), dtype=np.float64)
        if path.shape == self.path.shape:
            self.path = np.clip(path, 0.0, 1.0)
        self.num_updates = int(state.get("num_updates", 0))
        self.last_update_step = int(state.get("last_update_step", 0))
        self.last_update_status = str(state.get("last_update_status", "loaded"))
