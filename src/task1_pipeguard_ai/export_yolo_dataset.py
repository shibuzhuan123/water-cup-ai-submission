"""Export SubPipeMini Pipeline COCO annotations to an Ultralytics YOLO dataset.

This prepares Task 1 for a stronger YOLO/RT-DETR detector without changing the
current HOG+SVM baseline. Images are converted from PBM to JPEG because that is
the most compatible path for common training tools.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def convert_bbox_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    cx = (x + w / 2.0) / width
    cy = (y + h / 2.0) / height
    return cx, cy, w / width, h / height


def write_yaml(path: Path, dataset_root: Path) -> None:
    text = f"""# PipeGuard-AI YOLO dataset generated from SubPipeMini
path: .
train: images/train
val: images/val
names:
  0: Pipeline
"""
    path.write_text(text, encoding="utf-8")


def export_dataset(data_root: Path, stream: str, out_dir: Path, val_ratio: float = 0.2) -> dict:
    stream_root = data_root / stream
    image_dir = stream_root / "Image"
    coco_path = stream_root / "COCO_Annotation" / "coco_format.json"
    coco = json.loads(coco_path.read_text(encoding="utf-8"))

    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    images = sorted(coco.get("images", []), key=lambda item: item["file_name"])
    split = int(len(images) * (1.0 - val_ratio))
    subsets = [("train", images[:split]), ("val", images[split:])]

    for subset, _ in subsets:
        (out_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)

    copied = 0
    labelled = 0
    empty = 0

    for subset, subset_images in subsets:
        for info in subset_images:
            src = image_dir / info["file_name"]
            image = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(src)
            height, width = image.shape[:2]

            stem = Path(info["file_name"]).stem
            dst_image = out_dir / "images" / subset / f"{stem}.jpg"
            cv2.imwrite(str(dst_image), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            copied += 1

            anns = annotations_by_image.get(int(info["id"]), [])
            label_path = out_dir / "labels" / subset / f"{stem}.txt"
            lines = []
            for ann in anns:
                cx, cy, bw, bh = convert_bbox_to_yolo(ann["bbox"], width, height)
                lines.append(f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            labelled += 1 if lines else 0
            empty += 0 if lines else 1

    write_yaml(out_dir / "pipeguard.yaml", out_dir)
    stats = {
        "stream": stream,
        "images": copied,
        "labelled_images": labelled,
        "empty_images": empty,
        "train_images": len(subsets[0][1]),
        "val_images": len(subsets[1][1]),
        "dataset_yaml": str(out_dir / "pipeguard.yaml"),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("SubPipeMini/SubPipeMini/DATA"))
    parser.add_argument("--stream", choices=["SSS_LF_images", "SSS_HF_images"], default="SSS_LF_images")
    parser.add_argument("--out-dir", type=Path, default=Path("vision_task/yolo_dataset/pipeguard_lf"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    stats = export_dataset(args.data_root, args.stream, args.out_dir, args.val_ratio)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
