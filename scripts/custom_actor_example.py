"""Minimal example showing how to define and register a custom SMPL tracker actor.

Usage with the standard training CLI (zero edits to ``src/smpl_mimic``):

  MUJOCO_GL=egl .venv/bin/python scripts/train.py \\
    --actor-plugin scripts/custom_actor_example.py \\
    --actor-type custom_res_mlp \\
    --actor.hidden-dim 1024 --actor.num-blocks 4 \\
    --runner.run-name exp-custom-resmlp

Evaluation automatically reloads the plugin and config from ``meta.json``:

  MUJOCO_GL=egl .venv/bin/python scripts/eval.py \\
    --ckpts results/runs/exp-custom-resmlp/<timestamp>/actor_ema.pt
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from smpl_mimic.actors import ActorSpec, BaseActorCfg, BaseTrackerActor, register_actor


class _ResidualBlock(nn.Module):
  def __init__(self, dim: int) -> None:
    super().__init__()
    self.fc1 = nn.Linear(dim, dim)
    self.ln1 = nn.LayerNorm(dim)
    self.act = nn.SiLU()
    self.fc2 = nn.Linear(dim, dim)
    self.ln2 = nn.LayerNorm(dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.act(self.ln1(self.fc1(x)))
    return x + self.ln2(self.fc2(h))


class CustomResidualActor(BaseTrackerActor):
  """Example custom actor: gated residual MLP over normalized (history, motion_goal)."""

  def __init__(self, spec: ActorSpec, *, hidden_dim: int = 1024, num_blocks: int = 3) -> None:
    super().__init__(spec, init_normalizers=True)
    in_dim = spec.flat_history_dim + spec.motion_goal_dim
    self.in_proj = nn.Sequential(
      nn.Linear(in_dim, hidden_dim),
      nn.LayerNorm(hidden_dim),
      nn.SiLU(),
    )
    self.blocks = nn.ModuleList([_ResidualBlock(hidden_dim) for _ in range(num_blocks)])
    self.head = nn.Linear(hidden_dim, spec.action_dim)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    hist = self.normalize_history(obs_td).flatten(start_dim=1)
    goal = self.normalize_goal(obs_td, "motion")
    h = self.in_proj(torch.cat([hist, goal], dim=-1))
    for block in self.blocks:
      h = block(h)
    return self.head(h)

  def muon_parameters(self) -> list[torch.Tensor]:
    # Route hidden 2D residual weights to CapturableMuon; input/head/LN stay on Adam.
    params: list[torch.Tensor] = []
    for block in self.blocks:
      params.extend([block.fc1.weight, block.fc2.weight])
    return params


@register_actor("custom_res_mlp")
@dataclass
class CustomResidualActorCfg(BaseActorCfg):
  """Hyperparameters exposed automatically to ``tyro`` CLI."""

  hidden_dim: int = 1024
  num_blocks: int = 3

  def build(self, spec: ActorSpec) -> CustomResidualActor:
    return CustomResidualActor(
      spec,
      hidden_dim=self.hidden_dim,
      num_blocks=self.num_blocks,
    )
