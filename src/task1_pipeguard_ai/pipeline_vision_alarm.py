"""Task 1 AI image recognition baseline for SubPipeMini.

This script trains a lightweight HOG + linear SVM detector on the local
side-scan-sonar Pipeline annotations, then simulates real-time recognition and
alarm output over the image sequence.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass
class CocoData:
    images: list[dict]
    annotations_by_image: dict[int, list[dict]]


def load_coco(path: Path) -> CocoData:
    data = json.loads(path.read_text(encoding="utf-8"))
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    images = sorted(data.get("images", []), key=lambda x: x["file_name"])
    return CocoData(images=images, annotations_by_image=annotations_by_image)


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def bbox_to_xyxy(bbox: list[float]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter + 1e-9)


def make_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=(64, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def crop_strip(image: np.ndarray, x1: int, x2: int) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 2, x1))
    x2 = max(x1 + 1, min(w, x2))
    crop = image[:, x1:x2]
    return cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)


def feature(hog: cv2.HOGDescriptor, strip: np.ndarray) -> np.ndarray:
    return hog.compute(strip).reshape(-1)


def sample_training_data(
    coco: CocoData,
    image_dir: Path,
    train_images: list[dict],
    window_width: int,
    negatives_per_image: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    hog = make_hog()
    x_features: list[np.ndarray] = []
    y: list[int] = []
    rng = np.random.default_rng(42)

    for image_info in train_images:
        image = read_gray(image_dir / image_info["file_name"])
        h, w = image.shape[:2]
        anns = coco.annotations_by_image.get(int(image_info["id"]), [])
        gt_boxes = [bbox_to_xyxy(ann["bbox"]) for ann in anns]

        for box in gt_boxes:
            x1, _, x2, _ = box
            pad = max(4, int(0.2 * (x2 - x1)))
            strip = crop_strip(image, x1 - pad, x2 + pad)
            x_features.append(feature(hog, strip))
            y.append(1)

        candidate_x = list(range(0, max(1, w - window_width), max(12, window_width // 2)))
        rng.shuffle(candidate_x)
        added = 0
        for x1 in candidate_x:
            box = (x1, 0, min(w, x1 + window_width), h)
            if all(iou(box, gt) < 0.05 for gt in gt_boxes):
                x_features.append(feature(hog, crop_strip(image, box[0], box[2])))
                y.append(0)
                added += 1
            if added >= negatives_per_image:
                break

    return np.vstack(x_features), np.array(y, dtype=int)


def train_detector(features: np.ndarray, labels: np.ndarray):
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=0.08, class_weight="balanced", random_state=42, max_iter=5000),
    )
    model.fit(features, labels)
    return model


def sigmoid(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, score))))


def detect_pipeline(model, image: np.ndarray, window_width: int, step: int = 24) -> dict:
    hog = make_hog()
    h, w = image.shape[:2]
    xs = list(range(0, max(1, w - window_width), step))
    if xs[-1] != w - window_width:
        xs.append(max(0, w - window_width))
    features = np.vstack([feature(hog, crop_strip(image, x, x + window_width)) for x in xs])
    scores = model.decision_function(features)
    best_idx = int(np.argmax(scores))
    best_x = int(xs[best_idx])
    score = float(scores[best_idx])
    return {
        "bbox": (best_x, 0, min(w, best_x + window_width), h),
        "score": score,
        "confidence": sigmoid(score),
    }


def alarm_from_detection(image: np.ndarray, detection: dict, score_threshold: float) -> dict:
    h, w = image.shape[:2]
    x1, _, x2, _ = detection["bbox"]
    center = (x1 + x2) / 2.0
    offset_ratio = (center - w / 2.0) / (w / 2.0)

    if detection["score"] < score_threshold:
        status = "pipeline_lost"
        level = "high"
        message = "管线置信度低，疑似丢失目标，建议减速并重新定位。"
    elif abs(offset_ratio) > 0.20:
        status = "pipeline_offset"
        level = "medium"
        direction = "左侧" if offset_ratio < 0 else "右侧"
        message = f"管线偏离视野中心，偏向{direction}，建议调整航向。"
    else:
        status = "normal_tracking"
        level = "normal"
        message = "管线稳定可见，保持当前巡检姿态。"

    return {
        "status": status,
        "alarm_level": level,
        "lateral_offset_ratio": float(offset_ratio),
        "message": message,
    }


def select_score_threshold(coco: CocoData, image_dir: Path, model, images: list[dict], window_width: int) -> float:
    scores = []
    labels = []
    for image_info in images:
        image = read_gray(image_dir / image_info["file_name"])
        detection = detect_pipeline(model, image, window_width)
        scores.append(detection["score"])
        labels.append(1 if coco.annotations_by_image.get(int(image_info["id"]), []) else 0)

    candidates = np.quantile(scores, np.linspace(0.05, 0.95, 91))
    best_threshold = float(np.median(scores))
    best_key = (-1.0, -1.0)
    for threshold in candidates:
        pred = np.array(scores) >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, average="binary", zero_division=0)
        if recall >= 0.88:
            key = (float(f1), float(precision))
            if key > best_key:
                best_key = key
                best_threshold = float(threshold)
    return best_threshold


def evaluate_sequence(
    coco: CocoData,
    image_dir: Path,
    model,
    images: list[dict],
    window_width: int,
    score_threshold: float,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    y_true = []
    y_pred = []
    scores = []
    center_errors = []
    ious = []

    for image_info in images:
        image_path = image_dir / image_info["file_name"]
        image = read_gray(image_path)
        detection = detect_pipeline(model, image, window_width)
        detection["confidence"] = sigmoid(detection["score"] - score_threshold)
        alarm = alarm_from_detection(image, detection, score_threshold=score_threshold)
        anns = coco.annotations_by_image.get(int(image_info["id"]), [])
        has_gt = bool(anns)
        gt_box = bbox_to_xyxy(anns[0]["bbox"]) if has_gt else None
        pred_box = detection["bbox"]
        pred_has = detection["score"] >= score_threshold

        if has_gt:
            gt_center = (gt_box[0] + gt_box[2]) / 2.0
            pred_center = (pred_box[0] + pred_box[2]) / 2.0
            center_errors.append(abs(pred_center - gt_center))
            ious.append(iou(pred_box, gt_box))

        y_true.append(1 if has_gt else 0)
        y_pred.append(1 if pred_has else 0)
        scores.append(detection["confidence"])

        rows.append(
            {
                "file_name": image_info["file_name"],
                "timestamp": Path(image_info["file_name"]).stem,
                "has_gt_pipeline": int(has_gt),
                "pred_pipeline": int(pred_has),
                "confidence": detection["confidence"],
                "score": detection["score"],
                "pred_x1": pred_box[0],
                "pred_x2": pred_box[2],
                "gt_x1": gt_box[0] if gt_box else "",
                "gt_x2": gt_box[2] if gt_box else "",
                "iou": iou(pred_box, gt_box) if gt_box else "",
                "center_error_px": abs(((pred_box[0] + pred_box[2]) / 2.0) - ((gt_box[0] + gt_box[2]) / 2.0)) if gt_box else "",
                **alarm,
            }
        )

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    metrics = {
        "frames": len(images),
        "pipeline_frames": int(sum(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision_score(y_true, scores)) if len(set(y_true)) > 1 else 1.0,
        "mean_center_error_px": float(np.mean(center_errors)) if center_errors else None,
        "median_center_error_px": float(np.median(center_errors)) if center_errors else None,
        "mean_iou": float(np.mean(ious)) if ious else None,
        "score_threshold": float(score_threshold),
    }
    return pd.DataFrame(rows), metrics


def draw_detection(image_path: Path, row: pd.Series, out_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, _ = image.shape[:2]
    x1, x2 = int(row["pred_x1"]), int(row["pred_x2"])
    color = (40, 190, 70) if row["alarm_level"] == "normal" else (30, 150, 230) if row["alarm_level"] == "medium" else (40, 40, 220)
    cv2.rectangle(canvas, (x1, 0), (x2, h - 1), color, 3)
    if row["gt_x1"] != "":
        cv2.rectangle(canvas, (int(row["gt_x1"]), 0), (int(row["gt_x2"]), h - 1), (255, 200, 50), 2)
    label = f"{row['status']} conf={row['confidence']:.2f}"
    cv2.rectangle(canvas, (20, 20), (780, 78), (0, 0, 0), -1)
    cv2.putText(canvas, label, (32, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def save_plots(results: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    sample = results.tail(180).copy()
    ax.plot(sample["timestamp"], sample["confidence"], color="#2563A9", linewidth=1.8)
    ax.axhline(0.50, color="#C43D32", linestyle="--", linewidth=1.2)
    ax.set_title("Pipeline recognition confidence over recent frames")
    ax.set_ylabel("confidence")
    ax.set_xlabel("frame")
    ax.set_xticks([])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "confidence_timeline.png", dpi=180)
    plt.close(fig)

    counts = results["alarm_level"].value_counts().reindex(["normal", "medium", "high"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=["#36825D", "#B77B1F", "#C43D32"])
    ax.set_title("Alarm level distribution")
    ax.set_ylabel("frames")
    fig.tight_layout()
    fig.savefig(fig_dir / "alarm_distribution.png", dpi=180)
    plt.close(fig)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def write_report(metrics: dict, out_dir: Path, source: str) -> None:
    report = f"""# Task 1 AI Image Recognition Baseline

## Scenario

The local SubPipeMini dataset contains side-scan-sonar images with `Pipeline` annotations. We map Task 1 to a practical water-infrastructure inspection problem:

> During underwater / pipeline inspection, AI recognizes whether the pipeline is visible in real time, estimates its lateral position, and raises alarms when the target is lost or significantly off-center.

## Source

- Sensor stream: `{source}`
- Target class: `Pipeline`
- Model: HOG feature extractor + linear SVM classifier
- Inference: sliding vertical strip scan over each sonar frame
- Score threshold: {metrics['score_threshold']:.3f}

## Output

For every frame, the system outputs:

- pipeline detection confidence,
- predicted horizontal position,
- tracking status,
- alarm level,
- operator-readable alarm message.

## Metrics

- Frames: {metrics['frames']}
- Pipeline frames: {metrics['pipeline_frames']}
- Accuracy: {metrics['accuracy']:.3f}
- Precision: {metrics['precision']:.3f}
- Recall: {metrics['recall']:.3f}
- F1: {metrics['f1']:.3f}
- Average precision: {metrics['average_precision']:.3f}
- Mean center error: {metrics['mean_center_error_px']:.2f} px
- Mean IoU: {metrics['mean_iou']:.3f}

## Competition Framing

This is the first runnable Task 1 prototype. It demonstrates the required loop:

```text
simulated operating frames -> AI recognition -> real-time result -> alarm signal
```

The next step is to upgrade the detector to YOLO/RT-DETR or segmentation and connect it with the Task 4 aeration controller as an integrated water-plant intelligent perception and control system.
"""
    (out_dir / "TASK1_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("SubPipeMini/SubPipeMini/DATA"))
    parser.add_argument("--stream", choices=["SSS_LF_images", "SSS_HF_images"], default="SSS_LF_images")
    parser.add_argument("--output-dir", type=Path, default=Path("vision_task/outputs"))
    args = parser.parse_args()

    stream_root = args.data_root / args.stream
    image_dir = stream_root / "Image"
    coco_path = stream_root / "COCO_Annotation" / "coco_format.json"
    coco = load_coco(coco_path)

    bbox_widths = [ann["bbox"][2] for anns in coco.annotations_by_image.values() for ann in anns]
    window_width = int(round(float(np.median(bbox_widths))))
    split = int(len(coco.images) * 0.8)
    train_images = coco.images[:split]
    test_images = coco.images[split:]

    features, labels = sample_training_data(coco, image_dir, train_images, window_width=window_width)
    model = train_detector(features, labels)
    score_threshold = select_score_threshold(coco, image_dir, model, train_images, window_width=window_width)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "pipeline_hog_svm.pkl").open("wb") as f:
        pickle.dump(
            {"model": model, "window_width": window_width, "stream": args.stream, "score_threshold": score_threshold},
            f,
        )

    results, metrics = evaluate_sequence(
        coco,
        image_dir,
        model,
        coco.images,
        window_width=window_width,
        score_threshold=score_threshold,
    )
    results.to_csv(args.output_dir / "realtime_alarm_output.csv", index=False, encoding="utf-8-sig")
    save_plots(results, metrics, args.output_dir)
    write_report(metrics, args.output_dir, args.stream)

    sample_dir = args.output_dir / "annotated_samples"
    selected = pd.concat(
        [
            results[results["alarm_level"] == "normal"].head(3),
            results[results["alarm_level"] == "medium"].head(3),
            results[results["alarm_level"] == "high"].head(3),
        ],
        ignore_index=True,
    )
    for _, row in selected.iterrows():
        draw_detection(image_dir / row["file_name"], row, sample_dir / f"{Path(row['file_name']).stem}.jpg")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
