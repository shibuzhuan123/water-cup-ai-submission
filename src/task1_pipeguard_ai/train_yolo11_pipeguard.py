"""Train/evaluate YOLO11 for PipeGuard-AI with local weights.

This wrapper avoids the system `yolo.exe` ambiguity and keeps Ultralytics
runtime config inside the workspace instead of AppData.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("vision_task/yolo_dataset/pipeguard_lf/pipeguard.yaml"))
    parser.add_argument("--project", type=Path, default=Path("vision_task/runs"))
    parser.add_argument("--name", default="pipeguard_yolo11n")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    config_dir = Path("vision_task/.ultralytics").resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    project_dir = args.project.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    train_results = model.train(
        data=str(args.data),
        project=str(project_dir),
        name=args.name,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        exist_ok=True,
    )
    metrics = model.val(
        data=str(args.data),
        project=str(project_dir),
        name=f"{args.name}_val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        exist_ok=True,
    )

    train_save_dir = Path(getattr(train_results, "save_dir", project_dir / args.name))
    out_dir = project_dir / args.name
    summary = {
        "weights_name": args.weights.name,
        "data_name": args.data.name,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "run_name": args.name,
        "train_save_dir_name": train_save_dir.name,
        "metrics_box_map50": float(metrics.box.map50),
        "metrics_box_map50_95": float(metrics.box.map),
        "metrics_box_precision": float(metrics.box.mp),
        "metrics_box_recall": float(metrics.box.mr),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipeguard_yolo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
