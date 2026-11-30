"""Evaluate SMPL tracker checkpoints on the 138-clip AMASS test set."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import tyro

from smpl_mimic import config
from smpl_mimic.eval.amass_eval import evaluate_checkpoints


@dataclass
class EvalArgs:
  ckpts: list[Path]
  labels: list[str] | None = None
  actor_plugin: str | None = None
  motion_dir: Path = config.AMASS_SMPL_DIR / "mjlab_test"
  num_envs: int = 46
  max_clips: int | None = None
  out: Path = config.RESULTS_DIR / "eval_138.json"
  append: bool = False


def main(argv: list[str] | None = None) -> None:
  args = tyro.cli(EvalArgs, args=argv)
  evaluate_checkpoints(
    args.ckpts,
    args.labels,
    motion_dir=args.motion_dir,
    num_envs=args.num_envs,
    max_clips=args.max_clips,
    out=args.out,
    append=args.append,
    actor_plugin=args.actor_plugin,
  )


if __name__ == "__main__":
  main()
