"""Capturable Muon optimizer, decoupled optimizer builder, and EMA weights."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
from torch.optim._muon import (
  DEFAULT_A,
  DEFAULT_B,
  DEFAULT_C,
  DEFAULT_NS_STEPS,
  EPS,
  _adjust_lr,
  _zeropower_via_newtonschulz,
)

from smpl_mimic.actors.base import default_muon_parameters


class CapturableMuon(torch.optim.Optimizer):
  """Muon optimizer supporting a 0-D tensor ``lr`` and branchless CUDA-graph ``keep`` mask.

  Matches :class:`torch.optim.Muon` numerics while letting callers update ``lr``
  in-place and skip poisoned steps (preserving both parameters and momentum
  buffers) without triggering CPU<->GPU synchronization.
  """

  def __init__(
    self,
    params: Iterable[torch.Tensor],
    lr: float | torch.Tensor = 1e-3,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_coefficients: tuple[float, float, float] = (DEFAULT_A, DEFAULT_B, DEFAULT_C),
    eps: float = EPS,
    ns_steps: int = DEFAULT_NS_STEPS,
    adjust_lr_fn: str | None = "match_rms_adamw",
  ) -> None:
    if isinstance(lr, torch.Tensor) and lr.numel() != 1:
      raise ValueError("Tensor lr must be 1-element")
    defaults = {
      "lr": lr,
      "weight_decay": float(weight_decay),
      "momentum": float(momentum),
      "nesterov": bool(nesterov),
      "ns_coefficients": ns_coefficients,
      "eps": float(eps),
      "ns_steps": int(ns_steps),
      "adjust_lr_fn": adjust_lr_fn,
    }
    super().__init__(params, defaults)
    for group in self.param_groups:
      for p in group["params"]:
        if p.ndim != 2:
          raise ValueError(f"CapturableMuon requires 2D params, got {tuple(p.shape)}")

  @torch.no_grad()
  def step(  # type: ignore[override]
    self,
    closure=None,
    *,
    keep: torch.Tensor | None = None,
  ):
    """Apply one Muon step; when ``keep`` is False, leave params and momentum unchanged."""
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()

    for group in self.param_groups:
      lr = group["lr"]
      wd = group["weight_decay"]
      momentum = group["momentum"]
      nesterov = group["nesterov"]
      ns_coeff = group["ns_coefficients"]
      ns_steps = group["ns_steps"]
      eps = group["eps"]
      adjust_lr_fn = group["adjust_lr_fn"]

      for p in group["params"]:
        if p.grad is None:
          continue
        grad = p.grad
        state = self.state[p]
        if "momentum_buffer" not in state:
          state["momentum_buffer"] = torch.zeros_like(
            grad, memory_format=torch.preserve_format
          )
        buf = state["momentum_buffer"]

        new_buf = buf.lerp(grad, 1.0 - momentum)
        update = grad.lerp(new_buf, momentum) if nesterov else new_buf
        ortho = _zeropower_via_newtonschulz(update, ns_coeff, ns_steps, eps).to(
          p.dtype
        )

        ratio = _adjust_lr(1.0, adjust_lr_fn, p.shape)
        if keep is not None:
          buf.copy_(torch.where(keep, new_buf, buf))
          eff_lr = (
            lr * keep.to(lr.dtype)
            if torch.is_tensor(lr)
            else (keep.to(p.dtype) * float(lr))
          )
        else:
          buf.copy_(new_buf)
          eff_lr = lr

        if wd != 0.0:
          if torch.is_tensor(eff_lr):
            p.mul_(1.0 - eff_lr * wd)
          else:
            p.mul_(1.0 - float(eff_lr) * wd)
        if torch.is_tensor(eff_lr):
          p.add_(ortho * (-eff_lr * ratio))
        else:
          p.add_(ortho, alpha=-float(eff_lr) * ratio)

    return loss


def split_muon_and_adam_params(
  modules: Sequence[nn.Module],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
  """Split 2D Muon parameters from remaining Adam parameters across ``modules``.

  Respects custom :meth:`BaseTrackerActor.muon_parameters` hooks when present,
  falling back to :func:`default_muon_parameters` otherwise.
  """
  muon_candidates: list[torch.Tensor] = []
  for module in modules:
    hook = getattr(module, "muon_parameters", None)
    selected = hook() if callable(hook) else default_muon_parameters(module)
    for p in selected:
      if p.requires_grad and p.ndim == 2:
        muon_candidates.append(p)

  seen_muon: set[int] = set()
  muon_params: list[torch.Tensor] = []
  for p in muon_candidates:
    if id(p) not in seen_muon:
      seen_muon.add(id(p))
      muon_params.append(p)

  seen_adam: set[int] = set()
  adam_params: list[torch.Tensor] = []
  for module in modules:
    for p in module.parameters():
      if p.requires_grad and id(p) not in seen_muon and id(p) not in seen_adam:
        seen_adam.add(id(p))
        adam_params.append(p)

  return adam_params, muon_params


def build_capturable_optimizers(
  modules: Sequence[nn.Module],
  lr_tensor: torch.Tensor,
  betas: tuple[float, float] = (0.9, 0.999),
  device: str = "cpu",
) -> tuple[torch.optim.Adam | None, CapturableMuon | None, list[torch.Tensor]]:
  """Build capturable ``(Adam | None, CapturableMuon | None, adam_params)``."""
  adam_params, muon_params = split_muon_and_adam_params(modules)
  is_cuda = torch.device(device).type == "cuda"
  adam = (
    torch.optim.Adam(
      adam_params,
      lr=lr_tensor,
      betas=betas,
      fused=is_cuda,
      capturable=is_cuda,
    )
    if adam_params
    else None
  )
  muon = (
    CapturableMuon(muon_params, lr=lr_tensor, adjust_lr_fn="match_rms_adamw")
    if muon_params
    else None
  )
  return adam, muon, adam_params


def compute_cosine_lr(
  step: int,
  max_iterations: int,
  base_lr: float,
  *,
  schedule: str = "cosine",
  min_ratio: float = 0.25,
  decay_start_frac: float = 0.3,
) -> float:
  """Compute scalar LR at ``step``: constant warmup plateau then cosine annealing."""
  if schedule == "constant" or max_iterations <= 1 or min_ratio >= 1.0:
    return float(base_lr)
  start_step = int(max_iterations * decay_start_frac)
  if step <= start_step:
    return float(base_lr)
  span = max(1, max_iterations - 1 - start_step)
  progress = min(1.0, max(0.0, (step - start_step) / span))
  cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
  factor = min_ratio + (1.0 - min_ratio) * cosine
  return float(base_lr) * factor


class ModelEMA:
  """Exponential Moving Average copy of an actor (params EMA, buffers copied verbatim)."""

  def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
    self.module = copy.deepcopy(model).eval()
    self.module.requires_grad_(False)
    self.decay = float(decay)
    self.num_updates = 0

  @torch.no_grad()
  def update(self, model: nn.Module) -> None:
    self.num_updates += 1
    d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
    for ema_p, p in zip(self.module.parameters(), model.parameters(), strict=True):
      if ema_p.is_floating_point():
        ema_p.lerp_(p.detach(), 1.0 - d)
      else:
        ema_p.copy_(p.detach())
    for ema_b, b in zip(self.module.buffers(), model.buffers(), strict=True):
      ema_b.copy_(b.detach())

  def state_dict(self) -> dict[str, torch.Tensor]:
    return self.module.state_dict()
