"""Run the reproducible PipeGuard-AI Task 1 pipeline.

This intentionally keeps YOLO training out of the default path because local
pretrained weights are not available yet. It regenerates all deterministic
artifacts needed for the current Task 1 submission.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(command: list[str], cwd: Path) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--skip-model", action="store_true", help="Skip HOG+SVM inference regeneration.")
    parser.add_argument("--skip-segmentation", action="store_true", help="Skip auxiliary segmentation alarm regeneration.")
    parser.add_argument("--skip-yolo-export", action="store_true", help="Skip YOLO-format dataset export.")
    parser.add_argument("--skip-word", action="store_true", help="Skip Word material regeneration.")
    args = parser.parse_args()

    root = args.workspace.resolve()
    python = sys.executable

    if not args.skip_model:
        run([python, "vision_task/src/pipeline_vision_alarm.py"], root)

    if not args.skip_yolo_export:
        run([python, "vision_task/src/export_yolo_dataset.py"], root)

    if not args.skip_segmentation:
        run(
            [
                python,
                "vision_task/src/segmentation_alarm.py",
                "--eval-limit",
                "40",
                "--train-limit",
                "8",
                "--scale",
                "0.04",
                "--per-class",
                "120",
                "--auto-threshold",
            ],
            root,
        )

    run([python, "vision_task/src/build_vision_dashboard.py"], root)

    if not args.skip_word:
        run(
            [
                python,
                "aeration_task/src/markdown_to_word.py",
                "--input-dir",
                "vision_task/submission",
                "--output-dir",
                "vision_task/submission/word",
                "--combined-name",
                "TASK1_ALL_MATERIALS.docx",
            ],
            root,
        )

    print("Task 1 pipeline completed.")


if __name__ == "__main__":
    main()
