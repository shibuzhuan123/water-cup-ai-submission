from __future__ import annotations

import csv
import importlib.metadata
import json
import pickle
import shutil
import sys
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FINAL_ROOT = ROOT / "最终附件上传包"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def installed_version(module_name: str, package_name: str | None = None) -> str:
    package_name = package_name or module_name
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def requirements_lines(items: list[tuple[str, str]]) -> str:
    lines = []
    for package, dist_name in items:
        version = installed_version(package, dist_name)
        lines.append(f"{dist_name}=={version}" if version else dist_name)
    return "\n".join(lines) + "\n"


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def make_task1_script(path: Path) -> None:
    write_text(
        path,
        r'''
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
        ''',
    )


def make_task4_script(path: Path) -> None:
    write_text(
        path,
        r'''
        from __future__ import annotations

        import argparse
        import json
        import pickle
        import zipfile
        from pathlib import Path

        import numpy as np
        import pandas as pd
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


        def rate_limit(values: pd.Series, max_delta: float = 8.0) -> pd.Series:
            limited = values.to_numpy(dtype=float).copy()
            for i in range(1, len(limited)):
                delta = np.clip(limited[i] - limited[i - 1], -max_delta, max_delta)
                limited[i] = limited[i - 1] + delta
            return pd.Series(limited, index=values.index)


        def add_control_output(df: pd.DataFrame, pred_kla4: np.ndarray) -> pd.DataFrame:
            out = df.copy()
            out["raw_pred_kla4_d"] = np.clip(pred_kla4, 50.0, 240.0)
            out["raw_pred_kla4_d"] = out["raw_pred_kla4_d"].rolling(3, min_periods=1).mean()

            nh_risk = ((out["SNH"].rolling(4, min_periods=1).mean() - 18.0) / 18.0).clip(0.0, 1.0)
            shock_risk = (out["load_shock_index"] / out["load_shock_index"].quantile(0.98)).clip(0.0, 1.0)
            compliance_floor = 70.0 + 92.0 * out["demand_index"] + 28.0 * nh_risk + 18.0 * shock_risk
            out["compliance_floor_kla4_d"] = compliance_floor.clip(55.0, 225.0)

            out["constrained_kla4_d"] = np.maximum(out["raw_pred_kla4_d"], out["compliance_floor_kla4_d"])
            smooth_limited = rate_limit(out["constrained_kla4_d"], max_delta=8.0).rolling(3, min_periods=1).mean()
            out["pred_kla4_d"] = np.maximum(smooth_limited, out["compliance_floor_kla4_d"])
            out["pred_kla3_d"] = out["pred_kla4_d"]
            out["pred_kla5_d"] = out["pred_kla4_d"] / 2.0
            out["airflow_index_pct"] = 100.0 * (out["pred_kla4_d"] - 50.0) / (240.0 - 50.0)
            out["delta_kla4_d"] = out["pred_kla4_d"].diff().fillna(0.0)
            out["control_action"] = np.select(
                [out["delta_kla4_d"] > 3.0, out["delta_kla4_d"] < -3.0],
                ["increase", "decrease"],
                default="hold",
            )

            high_load = out["demand_index"] >= 0.82
            high_nh = out["SNH"] >= out["SNH"].quantile(0.85)
            high_shock = out["load_shock_index"] >= out["load_shock_index"].quantile(0.95)
            out["risk_level"] = np.select(
                [(high_load & high_nh) | (high_nh & high_shock), high_load | high_nh | high_shock],
                ["high", "medium"],
                default="normal",
            )
            out["constraint_status"] = np.where(
                out["constrained_kla4_d"] > out["raw_pred_kla4_d"] + 1e-6,
                "safety_floor_active",
                "model_direct",
            )
            out["dominant_reason"] = np.select(
                [
                    high_nh & high_shock,
                    high_nh,
                    high_shock,
                    high_load,
                    out["control_action"] == "decrease",
                ],
                [
                    "ammonia_and_load_shock",
                    "ammonia_risk",
                    "load_shock",
                    "high_oxygen_demand",
                    "energy_saving_window",
                ],
                default="stable_operation",
            )
            return out


        def extract_data(zip_path: Path, work_dir: Path) -> Path:
            work_dir.mkdir(parents=True, exist_ok=True)
            marker = work_dir / ".extracted"
            if not marker.exists():
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(work_dir)
                marker.write_text("ok", encoding="utf-8")
            csv_path = work_dir / "sample_processed_bsm2.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"zip 内未找到 sample_processed_bsm2.csv: {zip_path}")
            return csv_path


        def main() -> None:
            parser = argparse.ArgumentParser(description="SafeAir-AI Task 4 inference")
            parser.add_argument("--model", type=Path, default=Path("model_safeair.pkl"))
            parser.add_argument("--data", type=Path, default=Path("data_task4_sample.zip"))
            parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
            args = parser.parse_args()

            args.output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = extract_data(args.data, args.output_dir / "_input_data")
            df = pd.read_csv(csv_path)

            with args.model.open("rb") as f:
                package = pickle.load(f)
            model = package["model"]
            features = package["features"]
            missing = [col for col in features if col not in df.columns]
            if missing:
                raise ValueError(f"输入数据缺少模型特征列: {missing[:8]}")

            pred = model.predict(df[features])
            output = add_control_output(df, pred)
            output_cols = [
                "time_d",
                "Q",
                "T",
                "COD",
                "BOD5",
                "SNH",
                "oxygen_demand_kg_d",
                "demand_index",
                "load_shock_index",
                "target_kla4_d",
                "raw_pred_kla4_d",
                "compliance_floor_kla4_d",
                "pred_kla3_d",
                "pred_kla4_d",
                "pred_kla5_d",
                "airflow_index_pct",
                "control_action",
                "risk_level",
                "constraint_status",
                "dominant_reason",
            ]
            output[output_cols].to_csv(args.output_dir / "aeration_control_output.csv", index=False, encoding="utf-8-sig")

            metrics = {"rows": int(len(output))}
            if "target_kla4_d" in output.columns:
                metrics.update(
                    {
                        "mae_kla4_d": float(mean_absolute_error(output["target_kla4_d"], output["pred_kla4_d"])),
                        "rmse_kla4_d": float(mean_squared_error(output["target_kla4_d"], output["pred_kla4_d"], squared=False)),
                        "r2": float(r2_score(output["target_kla4_d"], output["pred_kla4_d"])),
                    }
                )
            high_risk = output["risk_level"].isin(["medium", "high"])
            floor_gap = output["pred_kla4_d"] - output["compliance_floor_kla4_d"]
            metrics.update(
                {
                    "risk_rows": int(high_risk.sum()),
                    "risk_floor_violation_rows": int((high_risk & (floor_gap < -1e-6)).sum()),
                    "safety_floor_active_pct": float(100.0 * (output["constraint_status"] == "safety_floor_active").mean()),
                    "p95_abs_control_delta_kla4_d": float(output["delta_kla4_d"].abs().quantile(0.95)),
                }
            )
            (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(metrics, ensure_ascii=False, indent=2))


        if __name__ == "__main__":
            main()
        ''',
    )


def build_task1_package() -> dict:
    pkg = FINAL_ROOT / "任务一_PipeGuard-AI_AI图像识别"
    pkg.mkdir(parents=True, exist_ok=True)

    metrics = read_json(ROOT / "vision_task" / "outputs" / "metrics.json")
    model_src = ROOT / "vision_task" / "outputs" / "pipeline_hog_svm.pkl"
    model_dst = pkg / "model_pipeline_hog_svm.pkl"
    copy_if_exists(model_src, model_dst)

    data_root = ROOT / "SubPipeMini" / "SubPipeMini" / "DATA" / "SSS_LF_images"
    image_dir = data_root / "Image"
    coco_path = data_root / "COCO_Annotation" / "coco_format.json"
    coco = read_json(coco_path)
    sample_images = coco["images"][:30]
    image_ids = {int(img["id"]) for img in sample_images}
    sample_coco = dict(coco)
    sample_coco["images"] = sample_images
    sample_coco["annotations"] = [ann for ann in coco.get("annotations", []) if int(ann["image_id"]) in image_ids]

    zip_path = pkg / "data_task1_sample.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("coco_format_sample.json", json.dumps(sample_coco, ensure_ascii=False, indent=2))
        for img in sample_images:
            src = image_dir / img["file_name"]
            if src.exists():
                zf.write(src, f"sample_images/{img['file_name']}")

    (pkg / "requirements.txt").write_text(
        requirements_lines(
            [
                ("numpy", "numpy"),
                ("pandas", "pandas"),
                ("cv2", "opencv-python"),
                ("sklearn", "scikit-learn"),
            ]
        ),
        encoding="utf-8",
    )
    make_task1_script(pkg / "run_inference.py")

    write_text(
        pkg / "README.md",
        f"""
        # 任务一：PipeGuard-AI AI 图像识别附件包

        ## 模型功能

        PipeGuard-AI 面向水下管线/水务设施巡检场景，使用侧扫声呐图像识别管线目标是否可见、估计横向位置，并在工况变化时输出实时报警信号。主模型为 `HOG 特征 + Linear SVM`，模型文件为 `model_pipeline_hog_svm.pkl`。

        ## 文件组成

        - `README.md`：模型功能、使用方法、输入输出格式及预期结果。
        - `requirements.txt`：运行依赖及版本。
        - `model_pipeline_hog_svm.pkl`：训练好的管线识别模型。
        - `data_task1_sample.zip`：可直接运行的样例输入数据，包含 `sample_images/*.pbm` 和 `coco_format_sample.json`。
        - `run_inference.py`：加载模型、处理样例图像并输出识别与报警结果。

        ## 使用方法

        ```bash
        pip install -r requirements.txt
        python run_inference.py
        ```

        也可以显式指定路径：

        ```bash
        python run_inference.py --model model_pipeline_hog_svm.pkl --data data_task1_sample.zip --output-dir outputs
        ```

        ## 输入格式

        `data_task1_sample.zip` 内部结构如下：

        ```text
        sample_images/*.pbm
        coco_format_sample.json
        ```

        其中 `.pbm` 为灰度声呐图像；`coco_format_sample.json` 为可选标注文件，用于样例指标复核。

        ## 输出格式

        执行后生成：

        - `outputs/realtime_alarm_output.csv`：逐帧识别结果，包含 `pred_pipeline`、`confidence`、`pred_x1`、`pred_x2`、`status`、`alarm_level`、`message` 等字段。
        - `outputs/metrics.json`：样例数据上的复核指标。

        ## 预期结果

        全量验证集指标：Accuracy={metrics['accuracy']:.3f}，Precision={metrics['precision']:.3f}，Recall={metrics['recall']:.3f}，F1={metrics['f1']:.3f}，AP={metrics['average_precision']:.3f}，Mean IoU={metrics['mean_iou']:.3f}。运行样例包时会得到逐帧报警 CSV，并在管线丢失或偏离中心时输出 `medium/high` 报警等级。
        """,
    )

    return {"package": str(pkg), "model": model_dst.exists(), "data": zip_path.exists()}


def ensure_task4_model(model_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "aeration_task" / "src"))
    import aeration_control

    data_path = ROOT / "aeration_task" / "dyninfluent_bsm2" / "dyninfluent_bsm2.txt"
    df = aeration_control.load_bsm2(data_path)
    df = aeration_control.add_process_features(df)
    df = aeration_control.build_aeration_baseline(df)
    model, metrics, features, split = aeration_control.train_model(df)
    package = {
        "model": model,
        "features": features,
        "metadata": {
            "task": "Task 4 AI aeration control",
            "model_type": "HistGradientBoostingRegressor",
            "target": "target_kla4_d",
            "train_rows": int(split),
            "test_rows": int(len(df) - split),
            "metrics": metrics,
            "control_rule": "risk-constrained KLa4 with KLa3=KLa4 and KLa5=KLa4/2",
        },
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(package, f)


def build_task4_package() -> dict:
    pkg = FINAL_ROOT / "任务四_SafeAir-AI_AI曝气量控制"
    pkg.mkdir(parents=True, exist_ok=True)

    metrics = read_json(ROOT / "aeration_task" / "outputs" / "metrics.json")
    model_dst = pkg / "model_safeair.pkl"
    ensure_task4_model(model_dst)

    processed_path = ROOT / "aeration_task" / "outputs" / "processed_bsm2_influent.csv"
    sample_csv = pkg / "_sample_processed_bsm2.csv"
    with processed_path.open("r", encoding="utf-8-sig", newline="") as src, sample_csv.open(
        "w", encoding="utf-8-sig", newline=""
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader)
        writer.writerow(header)
        for idx, row in enumerate(reader):
            if idx >= 1200:
                break
            writer.writerow(row)

    zip_path = pkg / "data_task4_sample.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sample_csv, "sample_processed_bsm2.csv")
    sample_csv.unlink()

    (pkg / "requirements.txt").write_text(
        requirements_lines(
            [
                ("numpy", "numpy"),
                ("pandas", "pandas"),
                ("sklearn", "scikit-learn"),
            ]
        ),
        encoding="utf-8",
    )
    make_task4_script(pkg / "run_inference.py")

    write_text(
        pkg / "README.md",
        f"""
        # 任务四：SafeAir-AI AI 曝气量控制附件包

        ## 模型功能

        SafeAir-AI 面向污水处理厂曝气控制，基于 BSM2 动态进水数据构造有机负荷、氨氮负荷、温度修正、短中期波动等特征，输出按时间变化的曝气调控建议。模型文件为 `model_safeair.pkl`，内部包含 `HistGradientBoostingRegressor`、特征列清单和训练元数据。

        ## 文件组成

        - `README.md`：模型功能、使用方法、输入输出格式及预期结果。
        - `requirements.txt`：运行依赖及版本。
        - `model_safeair.pkl`：训练好的曝气量控制模型。
        - `data_task4_sample.zip`：可直接运行的样例输入数据，包含 `sample_processed_bsm2.csv`。
        - `run_inference.py`：加载模型、处理样例数据并输出曝气控制结果。

        ## 使用方法

        ```bash
        pip install -r requirements.txt
        python run_inference.py
        ```

        也可以显式指定路径：

        ```bash
        python run_inference.py --model model_safeair.pkl --data data_task4_sample.zip --output-dir outputs
        ```

        ## 输入格式

        `sample_processed_bsm2.csv` 为特征化后的时间序列表，主要字段包括 `time_d`、`Q`、`T`、`COD`、`BOD5`、`SNH`、`demand_index`、`load_shock_index` 以及模型所需的滚动窗口特征。

        ## 输出格式

        执行后生成：

        - `outputs/aeration_control_output.csv`：按时间输出的曝气调控结果，包含 `pred_kla3_d`、`pred_kla4_d`、`pred_kla5_d`、`airflow_index_pct`、`control_action`、`risk_level`、`constraint_status`、`dominant_reason` 等字段。
        - `outputs/metrics.json`：样例数据上的误差、安全约束和调节平滑性指标。

        ## 预期结果

        全量测试指标：MAE={metrics['mae_kla4_d']:.3f} d^-1，RMSE={metrics['rmse_kla4_d']:.3f} d^-1，R2={metrics['r2']:.4f}；高风险工况安全底线违规为 {metrics['risk_floor_violation_rows']} / {metrics['risk_rows']}；安全底线激活比例为 {metrics['safety_floor_active_pct']:.2f}%。运行样例包时会输出可执行的 KLa3/KLa4/KLa5 曝气调控建议和风险解释。
        """,
    )

    return {"package": str(pkg), "model": model_dst.exists(), "data": zip_path.exists()}


def write_index(results: list[dict]) -> None:
    write_text(
        FINAL_ROOT / "提交包说明.md",
        f"""
        # 水务杯最终附件上传包说明

        本目录按照《附件上传格式参考》的五项要求整理，每个任务均包含：

        1. `README.md`
        2. `requirements.txt`
        3. 模型文件
        4. 数据文件 `.zip`
        5. 执行脚本 `.py`

        ## 任务目录

        - `任务一_PipeGuard-AI_AI图像识别`：AI 图像识别与实时报警。
        - `任务四_SafeAir-AI_AI曝气量控制`：AI 曝气量控制与风险约束输出。

        ## 验证方式

        分别进入两个任务目录后运行：

        ```bash
        pip install -r requirements.txt
        python run_inference.py
        ```

        运行结果会写入各自目录下的 `outputs/`。
        """,
    )


def main() -> None:
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    results = [build_task1_package(), build_task4_package()]
    write_index(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
