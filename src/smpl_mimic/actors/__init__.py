"""Pluggable actor interface, registry, and built-in GPC-style FSQ/Tanh actor."""

from smpl_mimic.actors.base import (
  ActorSpec,
  BaseActorCfg,
  BaseTrackerActor,
  CudaGraphNorm,
  build_mlp,
  default_muon_parameters,
)
from smpl_mimic.actors.fsq_ae import (
  BottleneckActorAE,
  BottleneckActorAECfg,
  FiniteScalarQuantizer,
)
from smpl_mimic.actors.registry import (
  actor_cfg_from_dict,
  actor_type_name,
  build_actor_from_cfg,
  get_actor_cfg_cls,
  load_actor_plugin,
  register_actor,
  registered_actors,
)

__all__ = [
  "ActorSpec",
  "BaseActorCfg",
  "BaseTrackerActor",
  "BottleneckActorAE",
  "BottleneckActorAECfg",
  "CudaGraphNorm",
  "FiniteScalarQuantizer",
  "actor_cfg_from_dict",
  "actor_type_name",
  "build_actor_from_cfg",
  "build_mlp",
  "default_muon_parameters",
  "get_actor_cfg_cls",
  "load_actor_plugin",
  "register_actor",
  "registered_actors",
]
