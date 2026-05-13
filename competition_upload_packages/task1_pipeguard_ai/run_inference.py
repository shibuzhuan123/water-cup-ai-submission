from __future__ import annotations

import argparse
import json
import math
import pickle
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support


def make_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=(64, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def crop_strip(image: np.ndarray, x1: int, x2: int) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 2, int(x1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    return cv2.resize(image[:, x1:x2], (64, 128), interpolation=cv2.INTER_AREA)


def feature(hog: cv2.HOGDescriptor, strip: np.ndarray) -> np.ndarray:
    return hog.compute(strip).reshape(-1)


def sigmoid(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, score))))


def detect_pipeline(model, image: np.ndarray, window_width: int, step: int = 24) -> dict:
    hog = make_hog()
    h, w = image.shape[:2]
    xs = list(range(0, max(1, w - window_width), step))
    if not xs or xs[-1] != w - window_width:
        xs.append(max(0, w - window_width))
    features = np.vstack([feature(hog, crop_strip(image, x, x + window_width)) for x in xs])
    scores = model.decision_function(features)
    best_idx = int(np.argmax(scores))
    best_x = int(xs[best_idx])
    score = float(scores[best_idx])
    return {
        "bbox": (best_x, 0, min(w, best_x + window_width), h),
        "score": score,
    }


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


def alarm_from_detection(image: np.ndarray, detection: dict, threshold: float) -> dict:
    h, w = image.shape[:2]
    x1, _, x2, _ = detection["bbox"]
    center = (x1 + x2) / 2.0
    offset_ratio = (center - w / 2.0) / (w / 2.0)
    if detection["score"] < threshold:
        return {
            "status": "pipeline_lost",
            "alarm_level": "high",
            "lateral_offset_ratio": float(offset_ratio),
            "message": "管线目标置信度低，触发高等级丢失报警。",
        }
    if abs(offset_ratio) > 0.20:
        direction = "left" if offset_ratio < 0 else "right"
        return {
            "status": "pipeline_offset",
            "alarm_level": "medium",
            "lateral_offset_ratio": float(offset_ratio),
            "message": f"管线偏离画面中心，方向={direction}，建议调整巡检姿态。",
        }
    return {
        "status": "normal_tracking",
        "alarm_level": "normal",
        "lateral_offset_ratio": float(offset_ratio),
        "message": "管线稳定可见，巡检状态正常。",
    }


def extract_data(zip_path: Path, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    marker = work_dir / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work_dir)
        marker.write_text("ok", encoding="utf-8")
    image_dir = work_dir / "sample_images"
    if not image_dir.exists():
        raise FileNotFoundError(f"zip 内未找到 sample_images: {zip_path}")
    return image_dir


def load_annotations(work_dir: Path) -> dict[str, tuple[int, int, int, int]]:
    ann_path = work_dir / "coco_format_sample.json"
    if not ann_path.exists():
        return {}
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    id_to_name = {int(img["id"]): img["file_name"] for img in data.get("images", [])}
    out = {}
    for ann in data.get("annotations", []):
        name = id_to_name.get(int(ann["image_id"]))
        if not name:
            continue
        x, y, w, h = ann["bbox"]
        out[name] = (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="PipeGuard-AI Task 1 inference")
    parser.add_argument("--model", type=Path, default=Path("model_pipeline_hog_svm.pkl"))
    parser.add_argument("--data", type=Path, default=Path("data_task1_sample.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_input_data"
    image_dir = extract_data(args.data, work_dir)
    annotations = load_annotations(work_dir)

    with args.model.open("rb") as f:
        package = pickle.load(f)
    model = package["model"]
    window_width = int(package["window_width"])
    threshold = float(package["score_threshold"])

    rows = []
    y_true, y_pred, scores, ious, center_errors = [], [], [], [], []
    for image_path in sorted(image_dir.glob("*.pbm")):
        image = read_gray(image_path)
        detection = detect_pipeline(model, image, window_width)
        confidence = sigmoid(detection["score"] - threshold)
        alarm = alarm_from_detection(image, detection, threshold)
        pred_box = detection["bbox"]
        gt_box = annotations.get(image_path.name)
        pred_has = detection["score"] >= threshold
        if gt_box is not None:
            gt_center = (gt_box[0] + gt_box[2]) / 2.0
            pred_center = (pred_box[0] + pred_box[2]) / 2.0
            ious.append(iou(pred_box, gt_box))
            center_errors.append(abs(pred_center - gt_center))
            y_true.append(1)
            y_pred.append(1 if pred_has else 0)
            scores.append(confidence)
        rows.append(
            {
                "file_name": image_path.name,
                "pred_pipeline": int(pred_has),
                "confidence": confidence,
                "score": detection["score"],
                "pred_x1": pred_box[0],
                "pred_x2": pred_box[2],
                "gt_x1": gt_box[0] if gt_box else "",
                "gt_x2": gt_box[2] if gt_box else "",
                "iou": iou(pred_box, gt_box) if gt_box else "",
                "center_error_px": center_errors[-1] if gt_box else "",
                **alarm,
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "realtime_alarm_output.csv", index=False, encoding="utf-8-sig")

    metrics = {"frames": int(len(result)), "score_threshold": threshold}
    if y_true:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        metrics.update(
            {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "average_precision": float(average_precision_score(y_true, scores))
                if len(set(y_true)) > 1
                else 1.0,
                "mean_iou": float(np.mean(ious)),
                "median_center_error_px": float(np.median(center_errors)),
            }
        )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
