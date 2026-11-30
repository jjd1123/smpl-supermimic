"""Actor registry and dynamic external plugin loader."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, TypeVar

from smpl_mimic.actors.base import ActorSpec, BaseActorCfg, BaseTrackerActor

CfgT = TypeVar("CfgT", bound=BaseActorCfg)

_ACTOR_CFG_REGISTRY: dict[str, type[BaseActorCfg]] = {}
_CFG_TO_NAME: dict[type[BaseActorCfg], str] = {}


def register_actor(name: str):
  """Class decorator registering a :class:`BaseActorCfg` subclass under ``name``."""
  key = name.strip().lower()
  if not key:
    raise ValueError("Actor registration name must be non-empty")

  def decorator(cfg_cls: type[CfgT]) -> type[CfgT]:
    if not issubclass(cfg_cls, BaseActorCfg):
      raise TypeError(f"{cfg_cls.__name__} must inherit from BaseActorCfg")
    _ACTOR_CFG_REGISTRY[key] = cfg_cls
    _CFG_TO_NAME[cfg_cls] = key
    return cfg_cls

  return decorator


def registered_actors() -> dict[str, type[BaseActorCfg]]:
  """Return a shallow copy of all currently registered actor config classes."""
  return dict(_ACTOR_CFG_REGISTRY)


def actor_type_name(cfg: BaseActorCfg) -> str:
  """Return the registered string key for ``cfg`` (or its class qualname)."""
  return _CFG_TO_NAME.get(type(cfg), type(cfg).__qualname__)


def get_actor_cfg_cls(name: str) -> type[BaseActorCfg]:
  """Look up a registered :class:`BaseActorCfg` subclass by name."""
  key = name.strip().lower()
  if key not in _ACTOR_CFG_REGISTRY:
    available = ", ".join(sorted(_ACTOR_CFG_REGISTRY)) or "<none>"
    raise KeyError(
      f"Unknown actor type {name!r}. Registered actors: {available}. "
      "If using a custom actor, pass --actor-plugin path/to/module.py."
    )
  return _ACTOR_CFG_REGISTRY[key]


def load_actor_plugin(plugin_spec: str) -> type[BaseActorCfg] | None:
  """Import a Python file or module to register custom actors, optionally returning a symbol.

  Supported formats:
    - ``"path/to/custom_actor.py"`` (executes ``@register_actor(...)`` decorators)
    - ``"path/to/custom_actor.py:MyActorCfg"`` (also returns ``MyActorCfg``)
    - ``"my_pkg.custom_actor"`` or ``"my_pkg.custom_actor:MyActorCfg"``
  """
  target_mod, _, attr_name = plugin_spec.partition(":")
  path_candidate = Path(target_mod)
  if path_candidate.suffix == ".py" or path_candidate.is_file():
    resolved = path_candidate.resolve()
    if not resolved.is_file():
      raise FileNotFoundError(f"Actor plugin file not found: {resolved}")
    mod_name = f"_smpl_mimic_plugin_{resolved.stem}_{abs(hash(str(resolved))) % 100000}"
    if mod_name in sys.modules:
      module = sys.modules[mod_name]
    else:
      spec = importlib.util.spec_from_file_location(mod_name, resolved)
      if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec from {resolved}")
      module = importlib.util.module_from_spec(spec)
      sys.modules[mod_name] = module
      spec.loader.exec_module(module)
  else:
    module = importlib.import_module(target_mod)

  if not attr_name:
    return None
  symbol = getattr(module, attr_name)
  if not isinstance(symbol, type) or not issubclass(symbol, BaseActorCfg):
    raise TypeError(f"{plugin_spec!r} must resolve to a BaseActorCfg subclass")
  return symbol


def _coerce_field_value(field_type: Any, value: Any) -> Any:
  if isinstance(value, list) and (
    field_type is tuple or str(field_type).startswith("tuple[")
  ):
    return tuple(value)
  return value


def actor_cfg_from_dict(actor_type: str, data: dict[str, Any]) -> BaseActorCfg:
  """Reconstruct a registered :class:`BaseActorCfg` instance from JSON metadata."""
  cfg_cls = get_actor_cfg_cls(actor_type)
  valid_fields = {f.name: f.type for f in dataclasses.fields(cfg_cls)}
  kwargs = {
    k: _coerce_field_value(valid_fields[k], v)
    for k, v in data.items()
    if k in valid_fields
  }
  return cfg_cls(**kwargs)


def build_actor_from_cfg(
  cfg: BaseActorCfg, spec: ActorSpec, device: str | object
) -> BaseTrackerActor:
  """Instantiate ``cfg.build(spec)`` and move it to ``device``."""
  return cfg.build(spec).to(device)  # type: ignore[arg-type]
