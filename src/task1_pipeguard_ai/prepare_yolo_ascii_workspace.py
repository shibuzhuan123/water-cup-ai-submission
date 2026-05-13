"""Prepare an ASCII-only YOLO dataset workspace for Ultralytics.

Ultralytics can mis-handle non-ASCII project paths on some Windows setups.
This script mirrors the already exported YOLO dataset into C:/tmp and writes a
YAML file with ASCII-only absolute paths.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            copy_tree(item, target)
        else:
            shutil.copy2(item, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("vision_task/yolo_dataset/pipeguard_lf"))
    parser.add_argument("--dst", type=Path, default=Path("C:/tmp/pipeguard_yolo_lf"))
    args = parser.parse_args()

    src = args.src.resolve()
    dst = args.dst.resolve()
    for rel in ["images/train", "images/val", "labels/train", "labels/val"]:
        copy_tree(src / rel, dst / rel)

    yaml_text = f"""# PipeGuard-AI YOLO dataset mirror with ASCII-only paths
path: {dst.as_posix()}
train: images/train
val: images/val
names:
  0: Pipeline
"""
    (dst / "pipeguard_ascii.yaml").write_text(yaml_text, encoding="utf-8")

    stats = json.loads((src / "dataset_stats.json").read_text(encoding="utf-8"))
    stats["ascii_dataset_yaml"] = str(dst / "pipeguard_ascii.yaml")
    (dst / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
