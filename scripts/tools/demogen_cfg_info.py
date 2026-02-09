#!/usr/bin/env python3
"""Print key fields from a DemoGen hydra config as shell-friendly key=value lines.

Usage:
  python3 demogen_cfg_info.py --config-name beat_block_hammer_loop_1

Output:
  source_name=...
  mask_object=...
  mask_target=...
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import shlex

from omegaconf import OmegaConf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", required=True, help="Config base name without extension, e.g. beat_block_hammer_loop_1")
    args = ap.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_root = repo_root / "demo-generation"
    if str(src_root) not in sys.path:
      sys.path.insert(0, str(src_root))

    cfg_dir = src_root / "config"
    cfg_path = pathlib.Path(cfg_dir) / f"{args.config_name}.yaml"
    if not cfg_path.exists():
        cfg_path = cfg_dir / f"{args.config_name}.yml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_dir}/{args.config_name}.yaml")

    cfg = OmegaConf.load(cfg_path)

    source_name = cfg.get("source_name") or args.config_name
    mask_names = cfg.get("mask_names") or {}
    mask_object = mask_names.get("object", "object")
    mask_target = mask_names.get("target", "target")

    mask_prompts = cfg.get("mask_prompts") or cfg.get("mask_texts") or {}
    mask_object_prompt = mask_prompts.get("object") or mask_prompts.get("obj") or mask_object
    mask_target_prompt = mask_prompts.get("target") or mask_prompts.get("tar") or mask_target

    def emit(key: str, value: str) -> None:
      print(f"{key}={shlex.quote(str(value))}")

    emit("source_name", source_name)
    emit("mask_object", mask_object)
    emit("mask_target", mask_target)
    emit("mask_object_prompt", mask_object_prompt)
    emit("mask_target_prompt", mask_target_prompt)


if __name__ == "__main__":
    main()
