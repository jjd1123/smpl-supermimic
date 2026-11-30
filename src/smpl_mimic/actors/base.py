"""Base contracts and CUDA-graph-safe building blocks for custom SMPL tracker actors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import TaskSpec
from tensordict import TensorDict

# Re-export CUDA-graph-compatible empirical normalizer and MLP builder for custom actors.
CudaGraphNorm = _CudaGraphNormalization

__all__ = [
  "ActorSpec",
  "BaseActorCfg",
  "BaseTrackerActor",
  "CudaGraphNorm",
  "build_mlp",
  "default_muon_parameters",
]


@dataclass(frozen=True)
class ActorSpec:
  """Environment and task dimensions passed to every actor constructor."""

  obs_dim: int
  history_length: int
  action_dim: int
  task_specs: tuple[TaskSpec, ...]

  @property
  def goal_dims(self) -> dict[str, int]:
    return {ts.name: ts.goal_dim for ts in self.task_specs}

  @property
  def motion_goal_dim(self) -> int:
    return self.goal_dims["motion"]

  @property
  def flat_history_dim(self) -> int:
    return self.history_length * self.obs_dim


def default_muon_parameters(module: nn.Module) -> list[torch.Tensor]:
  """Select internal 2D ``nn.Linear`` weights inside ``nn.Sequential`` blocks for Muon.

  Input and output projection layers stay on Adam; hidden 2D matrices use Muon.
  Custom actors not built with ``nn.Sequential`` can override
  :meth:`BaseTrackerActor.muon_parameters` to customize or disable Muon splitting.
  """
  return [
    linear.weight
    for seq in module.modules()
    if isinstance(seq, nn.Sequential)
    for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
  ]


class BaseTrackerActor(nn.Module, ABC):
  """Abstract base class for SMPL motion-tracking actors trained with SuperMimic.

  Subclasses only need to implement :meth:`forward` mapping ``obs_td`` to raw
  joint actions ``(B, action_dim)``. All other hooks provide CUDA-graph-safe
  defaults compatible with 32-step imagined BPTT rollouts and ``torch.compile``.

  Input ``obs_td`` keys:
    - ``obs_td["history"]``: ``(B, history_length, obs_dim)`` sensor/state history
    - ``obs_td["goal_motion"]``: ``(B, motion_goal_dim)`` reference motion goal
    - ``obs_td[f"goal_{name}"]``: optional auxiliary task goals if configured
  """

  def __init__(
    self,
    spec: ActorSpec,
    *,
    init_normalizers: bool = True,
  ) -> None:
    super().__init__()
    if not spec.task_specs:
      raise ValueError("ActorSpec.task_specs must be non-empty")
    self.spec = spec
    self.task_specs: list[TaskSpec] = list(spec.task_specs)

    if init_normalizers:
      self.obs_normalizer: CudaGraphNorm | None = CudaGraphNorm(spec.obs_dim)
      self.goal_normalizers: nn.ModuleDict | None = nn.ModuleDict(
        {ts.name: CudaGraphNorm(ts.goal_dim) for ts in spec.task_specs}
      )
    else:
      self.obs_normalizer = None
      self.goal_normalizers = None

  def normalize_history(self, obs_td: TensorDict) -> torch.Tensor:
    """Normalize ``obs_td["history"]`` -> ``(B, history_length, obs_dim)``."""
    hist = obs_td["history"]
    return self.obs_normalizer(hist) if self.obs_normalizer is not None else hist

  def normalize_goal(self, obs_td: TensorDict, task_name: str = "motion") -> torch.Tensor:
    """Normalize ``obs_td[f"goal_{task_name}"]`` -> ``(B, goal_dim)``."""
    goal = obs_td[f"goal_{task_name}"]
    if self.goal_normalizers is not None and task_name in self.goal_normalizers:
      return self.goal_normalizers[task_name](goal)
    return goal

  @abstractmethod
  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    """Compute raw actions of shape ``(B, spec.action_dim)`` from ``obs_td``."""

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    """Update running observation and goal statistics outside ``inference_mode``."""
    if self.obs_normalizer is not None:
      self.obs_normalizer.update(obs_td["history"][:, -1])
    if self.goal_normalizers is not None:
      for ts, (lo, hi) in zip(
        self.task_specs, self.slot_ranges(obs_td.shape[0]), strict=True
      ):
        if lo < hi and ts.name in self.goal_normalizers:
          self.goal_normalizers[ts.name].update(obs_td[f"goal_{ts.name}"][lo:hi])

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    """Batch slice ``(lo, hi)`` per task spec; single-task actors use the full batch."""
    ranges = [(0, batch_size)]
    ranges.extend((batch_size, batch_size) for _ in self.task_specs[1:])
    return ranges

  def auxiliary_loss(self) -> torch.Tensor | float:
    """Optional per-step scalar/per-env auxiliary loss added during imagined BPTT."""
    return 0.0

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    """Optional CUDA-graph-safe tensor metrics logged under ``Policy/*``."""
    return {}

  @torch.no_grad()
  def diagnostics(self, obs_td: TensorDict) -> dict[str, torch.Tensor]:
    """Optional logging/evaluation metrics (e.g. codebook perplexity, entropy)."""
    del obs_td
    return {}

  def muon_parameters(self) -> Sequence[torch.Tensor]:
    """2D hidden weight tensors optimized via CapturableMuon (rest use Adam)."""
    return default_muon_parameters(self)


@dataclass
class BaseActorCfg(ABC):
  """Base configuration dataclass for registered SMPL tracker actors."""

  @abstractmethod
  def build(self, spec: ActorSpec) -> BaseTrackerActor:
    """Instantiate the actor module for ``spec``."""
