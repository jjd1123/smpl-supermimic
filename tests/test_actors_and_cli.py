"""Tests for pluggable actor interface, FSQ/Tanh actor, external plugins, and CLI parsing."""

from __future__ import annotations

from dataclasses import asdict

import torch
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

from smpl_mimic import config
from smpl_mimic.actors import (
  ActorSpec,
  BottleneckActorAECfg,
  FiniteScalarQuantizer,
  actor_cfg_from_dict,
  actor_type_name,
  load_actor_plugin,
)
from smpl_mimic.cli.train import parse_train_args
from smpl_mimic.engine.optim import split_muon_and_adam_params


def _dummy_spec(obs_dim: int = 32, goal_dim: int = 128, action_dim: int = 69) -> ActorSpec:
  task = TaskSpec(
    name="motion",
    goal_dim=goal_dim,
    extract_training_goal=lambda m, t, a: torch.zeros(t.shape[0], goal_dim),
  )
  return ActorSpec(
    obs_dim=obs_dim,
    history_length=1,
    action_dim=action_dim,
    task_specs=(task,),
  )


def test_fsq_and_bottleneck_actor() -> None:
  fsq = FiniteScalarQuantizer(num_fsq_levels=9, num_fsq_scalars=40)
  raw = torch.randn(16, 40, requires_grad=True)
  q = fsq.quantize(raw)
  assert q.shape == (16, 40)
  assert torch.allclose(q, q.round())
  assert float(q.detach().abs().max()) <= 4.0
  q.sum().backward()
  assert raw.grad is not None and float(raw.grad.abs().sum()) > 0.0

  spec = _dummy_spec()
  for bottleneck in ("fsq", "tanh"):
    cfg = BottleneckActorAECfg(
      bottleneck=bottleneck,
      latent_dim=40,
      num_fsq_levels=9,
      hidden_dims=(64, 64, 32),
      latent_bc_weight=0.0,
    )
    actor = cfg.build(spec)
    obs_td = build_actor_obs_td({"motion": torch.randn(8, 128)}, torch.randn(8, 1, 32))
    actor.update_normalization(obs_td)
    actions = actor(obs_td)
    assert actions.shape == (8, 69)
    diag = actor.diagnostics(obs_td)
    if bottleneck == "fsq":
      assert "FSQ/perplexity" in diag
      assert 1.0 <= float(diag["FSQ/perplexity"]) <= 9.0
    else:
      assert diag == {}

    adam_p, muon_p = split_muon_and_adam_params([actor])
    assert len(muon_p) == 4  # 2 middle Linear layers in encoder + 2 in decoder
    assert len(adam_p) > 0


def test_external_actor_plugin_and_cli_parsing() -> None:
  # 1. Default CLI invocation without plugin
  args_default = parse_train_args(
    ["--runner.run-name", "unit-default", "--actor.latent-dim", "40"]
  )
  assert isinstance(args_default.runner.actor, BottleneckActorAECfg)
  assert args_default.runner.actor.latent_dim == 40
  assert actor_type_name(args_default.runner.actor) == "fsq_ae"

  # 2. External plugin CLI invocation
  plugin_file = str(config.ROOT / "scripts" / "custom_actor_example.py")
  args_plugin = parse_train_args(
    [
      "--actor-plugin",
      plugin_file,
      "--actor-type",
      "custom_res_mlp",
      "--runner.run-name",
      "unit-plugin",
      "--actor.hidden-dim",
      "128",
      "--actor.num-blocks",
      "2",
    ]
  )
  assert actor_type_name(args_plugin.runner.actor) == "custom_res_mlp"
  assert args_plugin.runner.actor_plugin == plugin_file

  # Round-trip JSON metadata reconstruction
  reconstructed = actor_cfg_from_dict(
    "custom_res_mlp", asdict(args_plugin.runner.actor)
  )
  spec = _dummy_spec()
  custom_actor = reconstructed.build(spec)
  obs_td = build_actor_obs_td({"motion": torch.randn(6, 128)}, torch.randn(6, 1, 32))
  custom_actor.update_normalization(obs_td)
  out = custom_actor(obs_td)
  assert out.shape == (6, 69)
  out.square().mean().backward()

  adam_p, muon_p = split_muon_and_adam_params([custom_actor])
  # 2 residual blocks * 2 Linear matrices per block = 4 Muon 2D weight tensors
  assert len(muon_p) == 4
  assert len(adam_p) > 0

  # Verify load_actor_plugin with :Symbol syntax
  cls = load_actor_plugin(f"{plugin_file}:CustomResidualActorCfg")
  assert cls is type(reconstructed)
