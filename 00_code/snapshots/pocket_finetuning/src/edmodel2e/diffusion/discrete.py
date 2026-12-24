from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

DISCRETE_SAMPLE_IMPLS = ("legacy_buggy_gumbel", "fixed_gumbel")


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, steps, steps)
    alphas_cumprod = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1]).clamp(0.001, 0.999)
    return 1.0 - alphas


def index_to_log_onehot(x: torch.Tensor, num_classes: int) -> torch.Tensor:
    x_onehot = F.one_hot(x, num_classes).float()
    return torch.log(x_onehot.clamp_min(1e-30))


def log_add_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m = torch.maximum(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def categorical_kl(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def log_categorical(log_x_start: torch.Tensor, log_prob: torch.Tensor) -> torch.Tensor:
    return (log_x_start.exp() * log_prob).sum(dim=-1)


def _log_sample_categorical_legacy_buggy_gumbel(logits: torch.Tensor) -> torch.Tensor:
    # Intentionally preserves the historical implementation used by older
    # experiments. The expression below is numerically wrong and can collapse
    # to class 0, but we keep it for exact reproducibility.
    g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-30)).clamp_min(1e-30))
    return (g + logits).argmax(dim=-1)


def _log_sample_categorical_fixed_gumbel(logits: torch.Tensor) -> torch.Tensor:
    # Standard Gumbel-max sampling on log-probabilities:
    #   sample = argmax(logits + g),  g = -log(-log(U)),  U ~ Uniform(0,1).
    # Clamp away from {0,1} to avoid inf / nan in the nested logs.
    u = torch.rand_like(logits).clamp_(min=1e-10, max=1.0 - 1e-10)
    g = -torch.log(-torch.log(u))
    return (g + logits).argmax(dim=-1)


def log_sample_categorical(logits: torch.Tensor, *, impl: str = "legacy_buggy_gumbel") -> torch.Tensor:
    if impl == "legacy_buggy_gumbel":
        return _log_sample_categorical_legacy_buggy_gumbel(logits)
    if impl == "fixed_gumbel":
        return _log_sample_categorical_fixed_gumbel(logits)
    raise ValueError(f"Unknown discrete sample impl: {impl!r} (expected one of {DISCRETE_SAMPLE_IMPLS})")


@dataclass
class DiscreteSchedule:
    log_alphas: torch.Tensor
    log_one_minus_alphas: torch.Tensor
    log_alphas_cumprod: torch.Tensor
    log_one_minus_alphas_cumprod: torch.Tensor


class CategoricalDiffuser(nn.Module):
    """
    Discrete diffusion for categorical variables.

    Forward kernel:
      q(v_t | v_{t-1}) = alpha_t * onehot(v_{t-1}) + (1-alpha_t) * m
    where m is uniform or a fixed marginal distribution.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        timesteps: int,
        schedule: str = "cosine",
        v_beta_s: float = 0.008,
        marginals: Optional[torch.Tensor] = None,
        sample_impl: str = "legacy_buggy_gumbel",
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_timesteps = int(timesteps)
        self.sample_impl = str(sample_impl)

        if schedule != "cosine":
            raise NotImplementedError("Only cosine schedule is implemented for discrete.")
        if self.sample_impl not in DISCRETE_SAMPLE_IMPLS:
            raise ValueError(
                f"sample_impl must be one of {DISCRETE_SAMPLE_IMPLS}, got {self.sample_impl!r}"
            )

        betas = cosine_beta_schedule(self.num_timesteps, s=float(v_beta_s))
        alphas = 1.0 - betas
        log_alphas = torch.log(alphas)
        log_alphas_cumprod = torch.cumsum(log_alphas, dim=0)

        self.register_buffer("log_alphas", log_alphas)
        self.register_buffer("log_one_minus_alphas", torch.log1p(-alphas).clamp_min(-50.0))
        self.register_buffer("log_alphas_cumprod", log_alphas_cumprod)
        self.register_buffer("log_one_minus_alphas_cumprod", torch.log1p(-log_alphas_cumprod.exp()).clamp_min(-50.0))

        if marginals is None:
            log_m = torch.full((self.num_classes,), -math.log(self.num_classes), dtype=torch.float32)
        else:
            m = torch.as_tensor(marginals, dtype=torch.float32).view(-1)
            if m.numel() != self.num_classes:
                raise ValueError(f"marginals must have shape [{self.num_classes}], got {tuple(m.shape)}")
            m = (m / m.sum().clamp_min(1e-12)).clamp_min(1e-12)
            log_m = torch.log(m)
        self.register_buffer("log_marginals", log_m)

    def set_marginals(self, marginals: torch.Tensor) -> None:
        m = torch.as_tensor(marginals, dtype=self.log_marginals.dtype, device=self.log_marginals.device).view(-1)
        if m.numel() != self.num_classes:
            raise ValueError(f"marginals must have shape [{self.num_classes}], got {tuple(m.shape)}")
        m = (m / m.sum().clamp_min(1e-12)).clamp_min(1e-12)
        self.log_marginals.data.copy_(torch.log(m))

    def set_sample_impl(self, sample_impl: str) -> None:
        sample_impl = str(sample_impl)
        if sample_impl not in DISCRETE_SAMPLE_IMPLS:
            raise ValueError(
                f"sample_impl must be one of {DISCRETE_SAMPLE_IMPLS}, got {sample_impl!r}"
            )
        self.sample_impl = sample_impl

    def _extract(self, a: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        out = a[t]
        if out.dim() == 1:
            out = out.view(-1, 1)
        return out[batch]

    def q_pred(self, log_v0: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        log_cumprod_alpha = self._extract(self.log_alphas_cumprod, t, batch)
        log_1m_cumprod_alpha = self._extract(self.log_one_minus_alphas_cumprod, t, batch)
        log_m = self.log_marginals.view(1, -1)
        return log_add_exp(log_v0 + log_cumprod_alpha, log_1m_cumprod_alpha + log_m)

    def q_sample(
        self,
        log_v0: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        *,
        impl: str | None = None,
    ) -> torch.Tensor:
        log_q = self.q_pred(log_v0, t, batch)
        return log_sample_categorical(log_q, impl=self.sample_impl if impl is None else str(impl))

    def q_pred_one_timestep(self, log_v_prev: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        log_alpha = self._extract(self.log_alphas, t, batch)
        log_1m_alpha = self._extract(self.log_one_minus_alphas, t, batch)
        log_m = self.log_marginals.view(1, -1)
        return log_add_exp(log_v_prev + log_alpha, log_1m_alpha + log_m)

    def q_posterior(self, log_v0: torch.Tensor, log_vt: torch.Tensor, t: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        t_minus_1 = (t - 1).clamp_min(0)
        log_q_vtm1_v0 = self.q_pred(log_v0, t_minus_1, batch)
        unnormed = log_q_vtm1_v0 + self.q_pred_one_timestep(log_vt, t, batch)
        return unnormed - torch.logsumexp(unnormed, dim=-1, keepdim=True)

    def disc_loss(
        self,
        *,
        pred_logits: torch.Tensor,
        vt: torch.Tensor,
        v0: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        time_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Cross-entropy loss for discrete diffusion (DiffMCGen-style).

        Directly compares model's prediction of v0 with ground truth v0,
        instead of computing KL divergence between posterior distributions.
        This produces loss values in a similar range as position loss (~0.5-3.0).
        """
        # Direct cross-entropy: -log p(v0 | pred_logits)
        raw = F.cross_entropy(pred_logits, v0, reduction='none')
        if time_weight is not None:
            raw = raw * time_weight
        return raw

    def prior_kl(
        self,
        *,
        v0: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute KL divergence between q(v_T|v_0) and prior p(v_T).

        This is the "normalization correction" term for a complete VLB.
        For uniform marginals, p(v_T) = uniform = marginals.

        Args:
            v0: [N] ground truth categories
            batch: [N] batch indices

        Returns:
            [N] prior KL divergence per item
        """
        log_v0 = index_to_log_onehot(v0, self.num_classes)
        # q(v_T|v_0) at final timestep T
        t_final = torch.full((batch.max().item() + 1,), self.num_timesteps - 1,
                            device=v0.device, dtype=torch.long)
        log_q_vT = self.q_pred(log_v0, t_final, batch)
        # Prior p(v_T) = marginals
        log_prior = self.log_marginals.view(1, -1)
        # KL(q(v_T|v_0) || p(v_T))
        return categorical_kl(log_q_vT, log_prior)

    @torch.no_grad()
    def sample_from_v0(
        self,
        *,
        pred_logits: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        log_v0_hat = F.log_softmax(pred_logits, dim=-1)
        log_q = self.q_pred(log_v0_hat, t, batch)
        return log_sample_categorical(log_q, impl=self.sample_impl)

    @torch.no_grad()
    def p_sample(
        self,
        *,
        pred_logits: torch.Tensor,
        vt: torch.Tensor,
        t: torch.Tensor,
        batch: torch.Tensor,
        final_argmax: bool = True,
    ) -> torch.Tensor:
        """
        Sample v_{t-1} from q(v_{t-1} | v_t, v0_hat), where v0_hat comes from model logits.
        - pred_logits: [N,K]
        - vt: [N]
        - t: [B] per-graph timesteps (int)
        - batch: [N] maps each item to a graph index
        """
        log_vt = index_to_log_onehot(vt, self.num_classes)
        log_v0_hat = F.log_softmax(pred_logits, dim=-1)
        log_post = self.q_posterior(log_v0_hat, log_vt, t, batch)
        if final_argmax:
            is0 = (t == 0).float()[batch].view(-1, 1)
            v_argmax = log_v0_hat.argmax(dim=-1)
            v_samp = log_sample_categorical(log_post, impl=self.sample_impl)
            return torch.where(is0.squeeze(-1) > 0.5, v_argmax, v_samp)
        return log_sample_categorical(log_post, impl=self.sample_impl)
