"""GPC / ProtoMotions-style Finite Scalar Quantization (FSQ) & Tanh bottleneck actor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
from tensordict import TensorDict

from smpl_mimic.actors.base import ActorSpec, BaseActorCfg, BaseTrackerActor, build_mlp
from smpl_mimic.actors.registry import register_actor


class FiniteScalarQuantizer(nn.Module):
  """Fixed-codebook scalar quantizer (Mentzer et al. 2023 / GPC / ProtoMotions).

  Each latent scalar is bounded via ``tanh`` and rounded with a straight-through
  estimator (STE) to one of ``num_fsq_levels`` odd integer levels centered at 0.
  """

  def __init__(
    self, num_fsq_levels: int = 9, num_fsq_scalars: int = 64, eps: float = 1e-4
  ) -> None:
    super().__init__()
    if num_fsq_levels < 3 or num_fsq_levels % 2 == 0:
      raise ValueError(
        f"FSQ requires an odd number of levels >= 3, got {num_fsq_levels}"
      )
    levels = torch.full((num_fsq_scalars,), num_fsq_levels, dtype=torch.float32)
    half_width = (levels.long() // 2).to(torch.float32)
    half_l = (levels - 1) * (1.0 - eps) / 2.0

    self.num_fsq_levels = num_fsq_levels
    self.num_fsq_scalars = num_fsq_scalars
    self.register_buffer("half_width", half_width, persistent=False)
    self.register_buffer("half_L", 0.5 * levels * (half_l / half_width), persistent=False)
    self.register_buffer(
      "level_ids", torch.arange(num_fsq_levels, dtype=torch.long), persistent=False
    )

  def bound(self, z: torch.Tensor) -> torch.Tensor:
    return z.tanh() * self.half_L.to(z.device)

  @staticmethod
  def round_ste(z: torch.Tensor) -> torch.Tensor:
    zhat = z.round()
    return z + (zhat - z).detach()

  def quantize(self, z: torch.Tensor) -> torch.Tensor:
    return self.round_ste(self.bound(z))

  def codes_to_indices(self, codes: torch.Tensor) -> torch.Tensor:
    shifted = codes + self.half_width.to(codes.device)
    return torch.round(shifted).long().clamp(0, self.num_fsq_levels - 1)

  def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
    return indices.float() - self.half_width.to(indices.device)

  @torch.no_grad()
  def calculate_perplexity(self, codes: torch.Tensor) -> torch.Tensor:
    """Mean per-scalar codebook perplexity without ``bincount`` (CUDA-graph safe)."""
    indices = self.codes_to_indices(codes.reshape(-1, self.num_fsq_scalars))
    probs = (indices.unsqueeze(-1) == self.level_ids.to(indices.device)).float().mean(0)
    entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
    return torch.exp(entropy).mean()


class BottleneckActorAE(BaseTrackerActor):
  """Goal encoder -> FSQ/Tanh bottleneck -> proprio-conditioned decoder.

  Parameter names match ``MultiEncoderAE`` (``obs_normalizer``, ``goal_normalizers``,
  ``encoders``, ``decoder``, ``quantizer``) so checkpoints remain clean and portable.
  """

  def __init__(
    self,
    spec: ActorSpec,
    *,
    bottleneck: Literal["fsq", "tanh"] = "fsq",
    latent_dim: int = 64,
    num_fsq_levels: int = 9,
    hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
    slot_mix: dict[str, float] | None = None,
    latent_bc_weight: float = 0.1,
  ) -> None:
    super().__init__(spec, init_normalizers=True)
    if bottleneck not in ("tanh", "fsq"):
      raise ValueError(f"Unknown bottleneck {bottleneck!r}; expected 'tanh' or 'fsq'")

    self.obs_dim = spec.obs_dim
    self.history_length = spec.history_length
    self.latent_dim = latent_dim
    self.bottleneck = bottleneck
    self.latent_bc_weight = float(latent_bc_weight)
    self._task_names = [ts.name for ts in self.task_specs]
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)

    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=latent_dim)
        for ts in self.task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + spec.flat_history_dim,
      hidden_dims,
      output_dim=spec.action_dim,
    )
    self.quantizer: FiniteScalarQuantizer | None = (
      FiniteScalarQuantizer(num_fsq_levels=num_fsq_levels, num_fsq_scalars=latent_dim)
      if bottleneck == "fsq"
      else None
    )
    self.set_slot_mix(slot_mix or {self._anchor: 1.0})

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def bottleneck_transform(self, raw_latent: torch.Tensor) -> torch.Tensor:
    if self.quantizer is not None:
      return self.quantizer.quantize(raw_latent)
    return torch.tanh(raw_latent)

  def encode(self, obs_td: TensorDict) -> torch.Tensor:
    assert self.goal_normalizers is not None
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))
    self._aux_loss = self._compute_aux_loss(obs_td, slots)
    return torch.cat([self.bottleneck_transform(eo) for eo in enc_outs], dim=0)

  def decode(self, latent: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    assert self.obs_normalizer is not None
    history_n = self.obs_normalizer(history)
    return self.decoder(torch.cat([latent, history_n.flatten(start_dim=1)], dim=-1))

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    z = self.encode(obs_td)
    return self.decode(z, obs_td["history"])

  def _compute_aux_loss(
    self, obs_td: TensorDict, slots: list[tuple[int, int]]
  ) -> torch.Tensor:
    assert self.goal_normalizers is not None
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if not self.training or self.latent_bc_weight == 0.0:
      return out
    anchor = self._anchor
    anchor_goal_d = self.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      goal_n_d = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
      z = self.bottleneck_transform(self.encoders[name](goal_n_d))
      with torch.no_grad():
        z_anchor = self.bottleneck_transform(
          self.encoders[anchor](anchor_goal_d[lo:hi])
        )
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}

  @torch.no_grad()
  def diagnostics(self, obs_td: TensorDict) -> dict[str, torch.Tensor]:
    if self.quantizer is None:
      return {}
    was_training = self.training
    self.eval()
    try:
      codes = self.encode(obs_td)
      return {"FSQ/perplexity": self.quantizer.calculate_perplexity(codes)}
    finally:
      if was_training:
        self.train()


@register_actor("fsq_ae")
@dataclass
class BottleneckActorAECfg(BaseActorCfg):
  """Configuration for GPC-style FSQ / Tanh bottleneck autoencoder actor."""

  bottleneck: Literal["fsq", "tanh"] = "fsq"
  latent_dim: int = 64
  num_fsq_levels: int = 9
  hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  slot_mix: dict[str, float] = field(default_factory=lambda: {"motion": 1.0})
  latent_bc_weight: float = 0.1

  def build(self, spec: ActorSpec) -> BottleneckActorAE:
    return BottleneckActorAE(
      spec,
      bottleneck=self.bottleneck,
      latent_dim=self.latent_dim,
      num_fsq_levels=self.num_fsq_levels,
      hidden_dims=self.hidden_dims,
      slot_mix=self.slot_mix,
      latent_bc_weight=self.latent_bc_weight,
    )
