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
