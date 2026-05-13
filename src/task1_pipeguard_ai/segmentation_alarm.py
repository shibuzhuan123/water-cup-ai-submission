"""Segmentation-style Task 1 baseline using SubPipeMini segmentation masks.

This script trains a lightweight pixel classifier on the provided image/mask
pairs and emits frame-level alarms from predicted foreground area and centroid.
It is designed as an offline, dependency-light upgrade path when YOLO weights
are not available locally.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_pairs(seg_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for img_path in sorted(seg_dir.glob("*.jpg")):
        label_path = img_path.with_name(f"{img_path.stem}_label.png")
        if label_path.exists():
            pairs.append((img_path, label_path))
    return pairs


def read_pair(img_path: Path, label_path: Path, scale: float) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    label = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if image is None or label is None:
        raise FileNotFoundError(f"Missing image or label for {img_path}")
    if label.ndim == 3:
        label = label.max(axis=2)
    mask = (label > 0).astype(np.uint8)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
        mask = (mask > 0.01).astype(np.uint8)
    return image, mask


def pixel_features(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:h, 0:w]
    coords = np.stack([xx / max(1, w - 1), yy / max(1, h - 1)], axis=-1)
    feat = np.concatenate([image.astype(np.float32) / 255.0, hsv.astype(np.float32) / 255.0, coords], axis=-1)
    return feat.reshape(-1, feat.shape[-1])


def sample_pixels(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = pixel_features(image)
    flat = mask.reshape(-1)
    pos = np.flatnonzero(flat == 1)
    neg = np.flatnonzero(flat == 0)
    pos_idx = np.array([], dtype=int) if len(pos) == 0 else rng.choice(pos, size=min(per_class, len(pos)), replace=False)
    neg_idx = rng.choice(neg, size=min(per_class, len(neg)), replace=False)
    idx = np.concatenate([pos_idx, neg_idx])
    return features[idx], flat[idx]


def train_model(pairs: list[tuple[Path, Path]], scale: float, train_limit: int, per_class: int):
    rng = np.random.default_rng(42)
    xs = []
    ys = []
    positive_frames = 0
    negative_frames = 0
    max_negative_frames = max(4, train_limit // 4)
    for img_path, label_path in pairs:
        image, mask = read_pair(img_path, label_path, scale)
        x, y = sample_pixels(image, mask, rng, per_class)
        has_positive = bool(y.max()) if len(y) else False
        if len(y) and (has_positive or negative_frames < max_negative_frames):
            xs.append(x)
            ys.append(y)
            if has_positive:
                positive_frames += 1
            else:
                negative_frames += 1
        if positive_frames >= train_limit and negative_frames >= max_negative_frames:
            break

    x_train = np.vstack(xs)
    y_train = np.concatenate(ys)
    if len(np.unique(y_train)) < 2:
        raise RuntimeError("Segmentation training data contains only one class after sampling.")

    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log",
            alpha=1e-4,
            class_weight="balanced",
            max_iter=1200,
            tol=1e-3,
            random_state=42,
        ),
    )
    model.fit(x_train, y_train)
    return model


def predict_mask(model, image: np.ndarray, prob_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    proba = model.predict_proba(pixel_features(image))
    if len(model.classes_) == 1:
        probs = np.full((h, w), float(model.classes_[0] == 1), dtype=np.float32)
    else:
        pos_index = int(np.where(model.classes_ == 1)[0][0])
        probs = proba[:, pos_index].reshape(h, w)
    pred = (probs >= prob_threshold).astype(np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return pred, probs


def collect_probabilities(model, pairs: list[tuple[Path, Path]], scale: float) -> tuple[np.ndarray, np.ndarray]:
    y_true_all = []
    prob_all = []
    for img_path, label_path in pairs:
        image, mask = read_pair(img_path, label_path, scale)
        _, probs = predict_mask(model, image, prob_threshold=0.5)
        y_true_all.append(mask.reshape(-1))
        prob_all.append(probs.reshape(-1))
    return np.concatenate(y_true_all), np.concatenate(prob_all)


def calibrate_threshold(model, pairs: list[tuple[Path, Path]], scale: float) -> tuple[float, list[dict]]:
    y_true, probs = collect_probabilities(model, pairs, scale)
    rows = []
    for threshold in np.round(np.arange(0.30, 0.91, 0.05), 2):
        y_pred = (probs >= threshold).astype(np.uint8)
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    best = max(rows, key=lambda row: (row["f1"], row["recall"]))
    return best["threshold"], rows


def alarm_from_mask(pred: np.ndarray, min_area_ratio: float = 0.008) -> dict:
    h, w = pred.shape
    area_ratio = float(pred.mean())
    if area_ratio < min_area_ratio:
        return {
            "seg_status": "target_area_lost",
            "seg_alarm_level": "high",
            "seg_area_ratio": area_ratio,
            "seg_centroid_x": "",
            "seg_offset_ratio": "",
            "seg_message": "分割目标面积过小，疑似目标丢失或视野严重遮挡。",
        }

    ys, xs = np.nonzero(pred)
    cx = float(xs.mean())
    offset = (cx - w / 2.0) / (w / 2.0)
    if abs(offset) > 0.22:
        return {
            "seg_status": "target_region_offset",
            "seg_alarm_level": "medium",
            "seg_area_ratio": area_ratio,
            "seg_centroid_x": cx,
            "seg_offset_ratio": offset,
            "seg_message": "分割目标区域偏离中心，建议调整巡检姿态。",
        }

    return {
        "seg_status": "target_region_normal",
        "seg_alarm_level": "normal",
        "seg_area_ratio": area_ratio,
        "seg_centroid_x": cx,
        "seg_offset_ratio": offset,
        "seg_message": "目标区域稳定可见。",
    }


def evaluate(model, pairs: list[tuple[Path, Path]], scale: float, prob_threshold: float) -> tuple[pd.DataFrame, dict]:
    rows = []
    y_true_all = []
    y_pred_all = []
    ious = []
    for img_path, label_path in pairs:
        image, mask = read_pair(img_path, label_path, scale)
        pred, probs = predict_mask(model, image, prob_threshold)
        truth = mask.reshape(-1)
        pred_flat = pred.reshape(-1)
        if truth.max() or pred_flat.max():
            ious.append(jaccard_score(truth, pred_flat, zero_division=0))
        y_true_all.append(truth)
        y_pred_all.append(pred_flat)
        rows.append(
            {
                "file_name": img_path.name,
                "timestamp": img_path.stem,
                "gt_area_ratio": float(mask.mean()),
                "pred_area_ratio": float(pred.mean()),
                "mean_probability": float(probs.mean()),
                "iou": float(jaccard_score(truth, pred_flat, zero_division=0)),
                **alarm_from_mask(pred),
            }
        )

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    metrics = {
        "frames": len(pairs),
        "pixel_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "pixel_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pixel_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mean_iou_nonempty": float(np.mean(ious)) if ious else 0.0,
        "prob_threshold": prob_threshold,
        "scale": scale,
    }
    return pd.DataFrame(rows), metrics


def draw_overlay(img_path: Path, label_path: Path, model, scale: float, prob_threshold: float, out_path: Path) -> None:
    image, mask = read_pair(img_path, label_path, scale)
    pred, _ = predict_mask(model, image, prob_threshold)
    overlay = image.copy()
    overlay[pred.astype(bool)] = (0.45 * overlay[pred.astype(bool)] + 0.55 * np.array([40, 190, 70])).astype(np.uint8)
    contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 200, 40), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def save_plots(results: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tail = results.tail(180)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(tail["timestamp"], tail["pred_area_ratio"], label="predicted area", color="#2563A9")
    ax.plot(tail["timestamp"], tail["gt_area_ratio"], label="gt area", color="#36825D", alpha=0.8)
    ax.set_xticks([])
    ax.set_ylabel("area ratio")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "segmentation_area_timeline.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seg-dir", type=Path, default=Path("SubPipeMini/SubPipeMini/DATA/Segmentation"))
    parser.add_argument("--output-dir", type=Path, default=Path("vision_task/outputs_segmentation"))
    parser.add_argument("--scale", type=float, default=0.0625)
    parser.add_argument("--train-limit", type=int, default=60)
    parser.add_argument("--per-class", type=int, default=350)
    parser.add_argument("--eval-limit", type=int, default=220)
    parser.add_argument("--prob-threshold", type=float, default=0.50)
    parser.add_argument("--auto-threshold", action="store_true")
    args = parser.parse_args()

    pairs = load_pairs(args.seg_dir)
    model = train_model(pairs, args.scale, args.train_limit, args.per_class)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    eval_pairs = pairs[: min(len(pairs), args.eval_limit)]
    calibration_rows = []
    if args.auto_threshold:
        args.prob_threshold, calibration_rows = calibrate_threshold(model, eval_pairs, args.scale)
        pd.DataFrame(calibration_rows).to_csv(args.output_dir / "threshold_calibration.csv", index=False, encoding="utf-8-sig")

    with (args.output_dir / "segmentation_sgd.pkl").open("wb") as f:
        pickle.dump({"model": model, "scale": args.scale, "prob_threshold": args.prob_threshold}, f)

    results, metrics = evaluate(model, eval_pairs, args.scale, args.prob_threshold)
    metrics["auto_threshold"] = bool(args.auto_threshold)
    if calibration_rows:
        metrics["threshold_grid"] = calibration_rows
    results.to_csv(args.output_dir / "segmentation_alarm_output.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    save_plots(results, args.output_dir)

    sample_dir = args.output_dir / "overlays"
    for img_path, label_path in pairs[:: max(1, len(pairs) // 8)][:8]:
        draw_overlay(img_path, label_path, model, args.scale, args.prob_threshold, sample_dir / f"{img_path.stem}.jpg")

    report = f"""# Task 1 Segmentation-Style Baseline

This artifact adds a segmentation-style AI perception channel using the local `Segmentation` image/mask pairs.

## Metrics

- Frames: {metrics['frames']}
- Pixel precision: {metrics['pixel_precision']:.3f}
- Pixel recall: {metrics['pixel_recall']:.3f}
- Pixel F1: {metrics['pixel_f1']:.3f}
- Mean IoU on non-empty predictions: {metrics['mean_iou_nonempty']:.3f}
- Probability threshold: {metrics['prob_threshold']:.2f}
- Auto threshold calibration: {metrics['auto_threshold']}

## Alarm Outputs

The output file `segmentation_alarm_output.csv` reports target area, centroid offset, segmentation status, alarm level, and operator message per frame.
"""
    (args.output_dir / "SEGMENTATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
