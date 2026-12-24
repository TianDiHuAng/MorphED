from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, steps, steps)
    alphas_cumprod = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1]).clamp(0.001, 0.999)
    return 1.0 - alphas


@dataclass
class ContinuousSchedule:
    betas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor


def get_schedule(timesteps: int, schedule: str = "cosine", beta_start: float = 1e-4, beta_end: float = 2e-2) -> ContinuousSchedule:
    if schedule == "cosine":
        betas = cosine_beta_schedule(timesteps)
    elif schedule == "linear":
        betas = torch.linspace(beta_start, beta_end, timesteps)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]], dim=0)
    return ContinuousSchedule(betas=betas, alphas_cumprod=alphas_cumprod, alphas_cumprod_prev=alphas_cumprod_prev)


class GaussianDiffuser:
    """
    Continuous DDPM diffuser for 3D coordinates. We keep the same "predict x0" style used in edmodel2D,
    which is compatible with DiffSBDD's normalized l2 objective, but we expose the schedule terms.
    """

    def __init__(self, timesteps: int, schedule: str = "cosine"):
        sch = get_schedule(timesteps, schedule=schedule)
        self.timesteps = int(timesteps)

        self.betas = sch.betas
        self.alphas_cumprod = sch.alphas_cumprod
        self.alphas_cumprod_prev = sch.alphas_cumprod_prev

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        # The first entry (t=0) is unused for KL training branch; keep it stable.
        self.posterior_logvar = torch.log(torch.cat([posterior_variance[1:2], posterior_variance[1:]]))
        self.posterior_mean_c0_coef = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_ct_coef = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(1.0 - self.betas) / (1.0 - self.alphas_cumprod)

    def to(self, device: torch.device) -> "GaussianDiffuser":
        for name in [
            "betas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "sqrt_alphas_cumprod",
            "sqrt_one_minus_alphas_cumprod",
            "posterior_logvar",
            "posterior_mean_c0_coef",
            "posterior_mean_ct_coef",
        ]:
            setattr(self, name, getattr(self, name).to(device))
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.sqrt_alphas_cumprod[t][batch].unsqueeze(-1)
        am1 = self.sqrt_one_minus_alphas_cumprod[t][batch].unsqueeze(-1)
        eps = torch.randn_like(x0)
        return a * x0 + am1 * eps, eps

    def q_posterior_mean(self, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        c0 = self.posterior_mean_c0_coef[t][batch].unsqueeze(-1)
        ct = self.posterior_mean_ct_coef[t][batch].unsqueeze(-1)
        return c0 * x0 + ct * xt

    def sample_from_x0(self, x0: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        xt, _ = self.q_sample(x0, t, batch)
        return xt

    def pos_loss(self, pred_x0: torch.Tensor, xt: torch.Tensor, x0: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Simple MSE loss for position prediction.
        This is consistent with DiffSBDD, DiffMCGen, and NucleusDiff.
        """
        return ((pred_x0 - x0) ** 2).sum(dim=-1)

    def pos_loss_kl(self, pred_x0: torch.Tensor, xt: torch.Tensor, x0: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        KL divergence loss (original VLB-style).
        Kept for reference, but not recommended due to small loss values at high noise levels.
        """
        mean_true = self.q_posterior_mean(x0, xt, t, batch)
        mean_pred = self.q_posterior_mean(pred_x0, xt, t, batch)
        log_var = self.posterior_logvar[t][batch].unsqueeze(-1)
        var = torch.exp(log_var)
        kl = 0.5 * ((mean_true - mean_pred) ** 2 / (var + 1e-8)).sum(dim=-1)
        mask0 = (t == 0).float()[batch]
        mse0 = ((x0 - pred_x0) ** 2).sum(dim=-1)
        return mask0 * mse0 + (1.0 - mask0) * kl
