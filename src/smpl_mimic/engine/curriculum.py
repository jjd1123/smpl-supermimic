"""Metric-gated smooth cosine curriculum with closed-loop WM noise damping."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _clamp(val: float, lo: float, hi: float) -> float:
  return lo if val < lo else (hi if val > hi else val)


def _cos_interp(v0: float, v1: float, t: float) -> float:
  u = _clamp(t, 0.0, 1.0)
  return v0 + (v1 - v0) * 0.5 * (1.0 - math.cos(math.pi * u))


def _log_cos_interp(v0: float, v1: float, t: float) -> float:
  if v0 <= 0.0 or v1 <= 0.0:
    return _cos_interp(v0, v1, t)
  return math.exp(_cos_interp(math.log(v0), math.log(v1), t))


@dataclass
class TrackerCurriculumCfg:
  """Configuration for single-run from-scratch adaptive tracker curriculum."""

  enabled: bool = False
  warmup_end_frac: float = 0.15
  tighten_end_frac: float = 0.80
  max_progress_rate_per_ksteps: float = 0.030
  ema_alpha: float = 0.08

  gate_a_wm_loss: float = 0.0082
  gate_a_ep_len: float = 120.0
  gate_b_cap: float = 0.55
  gate_b_wm_loss: float = 0.0055
  gate_b_ep_len: float = 130.0
  gate_b_uniform_ret: float = 0.50
  freeze_wm_ratio: float = 1.25
  spike_cooldown_steps: int = 20

  noise_init: float = 0.10
  noise_final: float = 0.016
  wm_osc_ratio_start: float = 1.12
  wm_osc_noise_gain: float = 0.04
  wm_osc_noise_max: float = 0.015

  actor_lr_init: float = 2.0e-4
  actor_lr_mid: float = 3.5e-5
  actor_lr_final: float = 1.2e-5

  critic_lr_init: float = 2.0e-4
  critic_lr_mid: float = 6.0e-5
  critic_lr_final: float = 3.0e-5

  wm_lr_init: float = 2.0e-4
  wm_lr_mid: float = 4.5e-5
  wm_lr_final: float = 2.5e-5

  pos_sharp_init: float = 100.0
  pos_sharp_final: float = 350.0
  pos_wide_init: float = 10.0
  pos_wide_final: float = 45.0
  pos_anchor_coef: float = 4.0
  pos_anchor_weight_init: float = 0.05
  pos_anchor_weight_final: float = 0.0

  rot_sharp_init: float = 10.0
  rot_sharp_final: float = 25.0
  rot_wide_init: float = 1.0
  rot_wide_final: float = 2.5

  action_rate_init: float = 0.10
  action_rate_final: float = 0.02

  explore_init: float = 0.55
  explore_mid: float = 0.35
  explore_final: float = 0.55


@dataclass(frozen=True)
class CurriculumState:
  """Instantaneous parameter values produced by :class:`TrackerCurriculumController`."""

  progress: float
  frozen: bool
  action_noise_std: float
  actor_lr: float
  critic_lr: float
  wm_lr: float
  pos_sharp_coef: float
  pos_wide_coef: float
  pos_anchor_coef: float
  pos_anchor_weight: float
  rot_sharp_coef: float
  rot_wide_coef: float
  action_rate_weight: float
  sampler_explore: float


class TrackerCurriculumController:
  """Hybrid metric-gated + smooth cosine curriculum controller."""

  def __init__(self, cfg: TrackerCurriculumCfg, max_iterations: int) -> None:
    self.cfg = cfg
    self.max_iterations = max(2, int(max_iterations))
    self.progress: float = 0.0
    self.wm_ema: float | None = None
    self.ep_len_ema: float | None = None
    self.uniform_ret_ema: float | None = None
    self.best_wm_ema: float | None = None
    self._spike_cooldown: int = 0
    self._last_step: int = 0

  def _sched_progress(self, step: int) -> float:
    frac = _clamp(step / max(1, self.max_iterations - 1), 0.0, 1.0)
    if frac <= self.cfg.warmup_end_frac:
      return 0.0
    if frac >= self.cfg.tighten_end_frac:
      return 1.0
    span = max(1e-6, self.cfg.tighten_end_frac - self.cfg.warmup_end_frac)
    return _cos_interp(0.0, 1.0, (frac - self.cfg.warmup_end_frac) / span)

  def _gate_ceiling(self, step: int) -> float:
    frac = _clamp(step / max(1, self.max_iterations - 1), 0.0, 1.0)
    if self.wm_ema is None or self.ep_len_ema is None:
      return 0.0
    gate_a = (
      self.wm_ema <= self.cfg.gate_a_wm_loss
      and self.ep_len_ema >= self.cfg.gate_a_ep_len
    ) or (
      frac >= 0.30 and self.wm_ema <= 0.0095 and self.ep_len_ema >= 100.0
    )
    if not gate_a:
      return 0.0
    ret_ok = (
      self.uniform_ret_ema is None
      or self.uniform_ret_ema >= self.cfg.gate_b_uniform_ret
    )
    gate_b = (
      self.wm_ema <= self.cfg.gate_b_wm_loss
      and self.ep_len_ema >= self.cfg.gate_b_ep_len
      and ret_ok
    ) or (
      frac >= 0.58 and self.wm_ema <= 0.0065 and self.ep_len_ema >= 115.0
    )
    return 1.0 if gate_b else self.cfg.gate_b_cap

  def observe(
    self,
    step: int,
    *,
    wm_loss: float | None,
    ep_len: float | None,
    uniform_ret: float | None = None,
    spike_skipped: float = 0.0,
  ) -> CurriculumState:
    a = self.cfg.ema_alpha
    if wm_loss is not None and math.isfinite(wm_loss):
      self.wm_ema = (
        wm_loss if self.wm_ema is None else (1.0 - a) * self.wm_ema + a * wm_loss
      )
      if step >= 1000:
        self.best_wm_ema = (
          self.wm_ema
          if self.best_wm_ema is None
          else min(self.best_wm_ema, self.wm_ema)
        )
    if ep_len is not None and math.isfinite(ep_len):
      self.ep_len_ema = (
        ep_len if self.ep_len_ema is None else (1.0 - a) * self.ep_len_ema + a * ep_len
      )
    if uniform_ret is not None and math.isfinite(uniform_ret):
      self.uniform_ret_ema = (
        uniform_ret
        if self.uniform_ret_ema is None
        else (1.0 - a) * self.uniform_ret_ema + a * uniform_ret
      )

    if spike_skipped > 0.0:
      self._spike_cooldown = self.cfg.spike_cooldown_steps
    elif self._spike_cooldown > 0:
      self._spike_cooldown = max(
        0, self._spike_cooldown - max(1, step - self._last_step)
      )

    wm_spike = (
      self.best_wm_ema is not None
      and self.wm_ema is not None
      and self.wm_ema > self.cfg.freeze_wm_ratio * max(self.best_wm_ema, 0.0028)
    )
    frozen = (self._spike_cooldown > 0) or wm_spike

    delta_steps = max(0, step - self._last_step)
    self._last_step = step
    if not frozen and delta_steps > 0:
      target = min(self._sched_progress(step), self._gate_ceiling(step))
      max_delta = self.cfg.max_progress_rate_per_ksteps * (delta_steps / 1000.0)
      self.progress = min(
        1.0, self.progress + _clamp(target - self.progress, 0.0, max_delta)
      )

    return self.state(step, frozen=frozen)

  def state(self, step: int = 0, *, frozen: bool = False) -> CurriculumState:
    c = self.cfg
    u = self.progress
    frac = _clamp(step / max(1, self.max_iterations - 1), 0.0, 1.0)
    u_sched = self._sched_progress(step)

    base_noise = _cos_interp(c.noise_init, c.noise_final, u)
    cushion = 0.0
    if self.best_wm_ema is not None and self.wm_ema is not None:
      wm_ratio = self.wm_ema / max(self.best_wm_ema, 0.0028)
      if wm_ratio > c.wm_osc_ratio_start:
        cushion = _clamp(
          c.wm_osc_noise_gain * (wm_ratio - c.wm_osc_ratio_start),
          0.0,
          c.wm_osc_noise_max,
        )
    action_noise_std = min(c.noise_init, base_noise + cushion)

    def _lr_val(lr0: float, lrm: float, lrf: float) -> float:
      eff_u = max(u, 0.5 * u_sched)
      mid_lr = _log_cos_interp(lr0, lrm, eff_u)
      if frac <= c.tighten_end_frac:
        return mid_lr
      tail_t = (frac - c.tighten_end_frac) / max(1e-6, 1.0 - c.tighten_end_frac)
      return _log_cos_interp(mid_lr, lrf, tail_t)

    if u <= 0.5:
      explore = _cos_interp(c.explore_init, c.explore_mid, u / 0.5)
    else:
      explore = _cos_interp(c.explore_mid, c.explore_final, (u - 0.5) / 0.5)

    return CurriculumState(
      progress=u,
      frozen=frozen,
      action_noise_std=action_noise_std,
      actor_lr=_lr_val(c.actor_lr_init, c.actor_lr_mid, c.actor_lr_final),
      critic_lr=_lr_val(c.critic_lr_init, c.critic_lr_mid, c.critic_lr_final),
      wm_lr=_lr_val(c.wm_lr_init, c.wm_lr_mid, c.wm_lr_final),
      pos_sharp_coef=_cos_interp(c.pos_sharp_init, c.pos_sharp_final, u),
      pos_wide_coef=_cos_interp(c.pos_wide_init, c.pos_wide_final, u),
      pos_anchor_coef=c.pos_anchor_coef,
      pos_anchor_weight=_cos_interp(
        c.pos_anchor_weight_init, c.pos_anchor_weight_final, u
      ),
      rot_sharp_coef=_cos_interp(c.rot_sharp_init, c.rot_sharp_final, u),
      rot_wide_coef=_cos_interp(c.rot_wide_init, c.rot_wide_final, u),
      action_rate_weight=_cos_interp(c.action_rate_init, c.action_rate_final, u),
      sampler_explore=explore,
    )
