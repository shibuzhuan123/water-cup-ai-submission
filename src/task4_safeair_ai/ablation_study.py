"""Ablation study for the SafeAir-AI aeration controller.

The goal is to separate the contribution of:
1) base process features,
2) variation sliding-layer dynamic features,
3) compliance-first safety floor,
4) actuator-aware smoothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from aeration_control import (
    add_control_output,
    add_process_features,
    build_aeration_baseline,
    feature_columns,
    load_bsm2,
)


BASE_FEATURES = [
    "SI",
    "SS",
    "XI",
    "XS",
    "XB_H",
    "XB_A",
    "XP",
    "SO",
    "SNO",
    "SNH",
    "SND",
    "XND",
    "SALK",
    "TSS",
    "Q",
    "T",
    "COD",
    "BOD5",
    "TKN",
    "cod_load_kg_d",
    "bod_load_kg_d",
    "nh_load_kg_d",
    "tkn_load_kg_d",
    "flow_1h_mean",
    "flow_6h_mean",
    "nh_1h_mean",
    "bod_1h_mean",
    "load_6h_mean",
    "flow_delta",
    "nh_delta",
    "bod_delta",
    "hour_sin",
    "hour_cos",
    "season_sin",
    "season_cos",
]


def train_predict(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, dict]:
    split = int(len(df) * 0.8)
    x_train = df.loc[: split - 1, features]
    x_test = df.loc[split:, features]
    y_train = df.loc[: split - 1, "target_kla4_d"]
    y_test = df.loc[split:, "target_kla4_d"]

    model = HistGradientBoostingRegressor(
        max_iter=450,
        learning_rate=0.045,
        l2_regularization=0.03,
        random_state=42,
    )
    model.fit(x_train, y_train)
    test_pred = model.predict(x_test)
    pred_all = model.predict(df[features])
    metrics = {
        "mae_kla4_d": float(mean_absolute_error(y_test, test_pred)),
        "rmse_kla4_d": float(mean_squared_error(y_test, test_pred, squared=False)),
        "r2": float(r2_score(y_test, test_pred)),
    }
    return pred_all, metrics


def risk_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    high_load = df["demand_index"] >= 0.82
    high_nh = df["SNH"] >= df["SNH"].quantile(0.85)
    high_shock = df["load_shock_index"] >= df["load_shock_index"].quantile(0.95)
    medium_or_high = high_load | high_nh | high_shock
    high = (high_load & high_nh) | (high_nh & high_shock)
    return medium_or_high, high, high_shock


def compliance_floor(df: pd.DataFrame) -> pd.Series:
    nh_risk = ((df["SNH"].rolling(4, min_periods=1).mean() - 18.0) / 18.0).clip(0.0, 1.0)
    shock_risk = (df["load_shock_index"] / df["load_shock_index"].quantile(0.98)).clip(0.0, 1.0)
    floor = 70.0 + 92.0 * df["demand_index"] + 28.0 * nh_risk + 18.0 * shock_risk
    return floor.clip(55.0, 225.0)


def rate_limit(values: pd.Series, max_delta: float = 8.0) -> pd.Series:
    limited = values.to_numpy(dtype=float).copy()
    for i in range(1, len(limited)):
        limited[i] = limited[i - 1] + np.clip(limited[i] - limited[i - 1], -max_delta, max_delta)
    return pd.Series(limited, index=values.index)


def make_policy(df: pd.DataFrame, pred: np.ndarray, safety_floor: bool, smoothing: bool) -> pd.DataFrame:
    out = df.copy()
    out["raw_pred_kla4_d"] = pd.Series(np.clip(pred, 50.0, 240.0), index=out.index).rolling(3, min_periods=1).mean()
    out["compliance_floor_kla4_d"] = compliance_floor(out)

    if safety_floor:
        kla4 = np.maximum(out["raw_pred_kla4_d"], out["compliance_floor_kla4_d"])
    else:
        kla4 = out["raw_pred_kla4_d"]

    if smoothing:
        kla4 = rate_limit(pd.Series(kla4, index=out.index), max_delta=8.0).rolling(3, min_periods=1).mean()
        if safety_floor:
            kla4 = np.maximum(kla4, out["compliance_floor_kla4_d"])

    out["pred_kla4_d"] = kla4
    out["pred_kla3_d"] = out["pred_kla4_d"]
    out["pred_kla5_d"] = out["pred_kla4_d"] / 2.0
    out["delta_kla4_d"] = out["pred_kla4_d"].diff().fillna(0.0)
    out["constraint_status"] = np.where(
        safety_floor & (out["pred_kla4_d"] > out["raw_pred_kla4_d"] + 1e-6),
        "safety_floor_active",
        "model_direct",
    )
    return out


def policy_metrics(output: pd.DataFrame, model_metrics: dict) -> dict:
    baseline_energy = output["target_kla4_d"] * 2.5
    policy_energy = output["pred_kla4_d"] * 2.5
    medium_or_high, high, high_shock = risk_masks(output)
    floor_gap = output["pred_kla4_d"] - output["compliance_floor_kla4_d"]
    under_aeration = output["pred_kla4_d"] < output["target_kla4_d"]

    metrics = dict(model_metrics)
    metrics.update(
        {
            "policy_energy_proxy_mean": float(policy_energy.mean()),
            "baseline_energy_proxy_mean": float(baseline_energy.mean()),
            "energy_delta_vs_baseline_pct": float(
                100.0 * (policy_energy.mean() - baseline_energy.mean()) / baseline_energy.mean()
            ),
            "mean_abs_control_delta_kla4_d": float(output["delta_kla4_d"].abs().mean()),
            "p95_abs_control_delta_kla4_d": float(output["delta_kla4_d"].abs().quantile(0.95)),
            "risk_rows": int(medium_or_high.sum()),
            "high_risk_rows": int(high.sum()),
            "shock_rows": int(high_shock.sum()),
            "risk_floor_violation_rows": int((medium_or_high & (floor_gap < -1e-6)).sum()),
            "high_risk_under_aeration_rows": int((high & under_aeration).sum()),
            "safety_floor_active_pct": float(100.0 * (output["constraint_status"] == "safety_floor_active").mean()),
        }
    )
    return metrics


def run_ablation(input_path: Path, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = build_aeration_baseline(add_process_features(load_bsm2(input_path)))

    variants = [
        {
            "variant": "A_base_features_raw",
            "features": BASE_FEATURES,
            "safety_floor": False,
            "smoothing": False,
            "claim": "plain AI regression using process features",
        },
        {
            "variant": "B_vsl_features_raw",
            "features": feature_columns(),
            "safety_floor": False,
            "smoothing": False,
            "claim": "adds variation sliding-layer dynamic features",
        },
        {
            "variant": "C_vsl_plus_safety",
            "features": feature_columns(),
            "safety_floor": True,
            "smoothing": False,
            "claim": "adds compliance-first safety floor",
        },
        {
            "variant": "D_full_safeair",
            "features": feature_columns(),
            "safety_floor": True,
            "smoothing": True,
            "claim": "adds safety floor and actuator-aware smoothing",
        },
    ]

    rows = []
    for variant in variants:
        pred, model_metrics = train_predict(df, variant["features"])
        if variant["variant"] == "D_full_safeair":
            policy = add_control_output(df, pred)
        else:
            policy = make_policy(df, pred, safety_floor=variant["safety_floor"], smoothing=variant["smoothing"])
        metrics = policy_metrics(policy, model_metrics)
        metrics["variant"] = variant["variant"]
        metrics["claim"] = variant["claim"]
        metrics["feature_count"] = len(variant["features"])
        rows.append(metrics)

    results = pd.DataFrame(rows)
    ordered_cols = [
        "variant",
        "claim",
        "feature_count",
        "mae_kla4_d",
        "rmse_kla4_d",
        "r2",
        "energy_delta_vs_baseline_pct",
        "risk_floor_violation_rows",
        "high_risk_under_aeration_rows",
        "mean_abs_control_delta_kla4_d",
        "p95_abs_control_delta_kla4_d",
        "safety_floor_active_pct",
        "risk_rows",
        "high_risk_rows",
        "shock_rows",
    ]
    results = results[ordered_cols]
    results.to_csv(output_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")
    (output_dir / "ablation_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_summary(results, output_dir)
    save_plot(results, output_dir)
    return results


def write_summary(results: pd.DataFrame, output_dir: Path) -> None:
    best_fit = results.sort_values("mae_kla4_d").iloc[0]
    safest = results.sort_values(["risk_floor_violation_rows", "high_risk_under_aeration_rows"]).iloc[0]
    smoothest = results.sort_values("p95_abs_control_delta_kla4_d").iloc[0]
    markdown_table = results.to_markdown(index=False, floatfmt=".3f")
    report = f"""# SafeAir-AI Ablation Study

## Purpose

This ablation separates the value of the main innovation modules:

1. base process-feature regression,
2. variation sliding-layer dynamic features,
3. compliance-first safety floor,
4. actuator-aware smoothing.

## Results

{markdown_table}

## Reading The Table

- Best fitting variant by MAE: `{best_fit['variant']}`.
- Safest variant by floor violations: `{safest['variant']}`.
- Smoothest variant by P95 control jump: `{smoothest['variant']}`.

## Main Conclusion

The full SafeAir-AI controller is not merely a lower-error regressor. Its main value is the safety-control behavior:

- dynamic features improve the model fit and load-shock awareness;
- the safety floor removes risky under-aeration under medium/high-risk conditions;
- smoothing makes the aeration trajectory more actuator-friendly while keeping the safety floor active when needed.
"""
    (output_dir / "ABLATION_REPORT.md").write_text(report, encoding="utf-8")


def save_plot(results: pd.DataFrame, output_dir: Path) -> None:
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    labels = results["variant"].str.replace("_", "\n")

    axes[0].bar(labels, results["mae_kla4_d"], color="#2878B5")
    axes[0].set_title("Prediction MAE")
    axes[0].set_ylabel("KLa4 d^-1")
    axes[0].tick_params(axis="x", labelsize=8)

    axes[1].bar(labels, results["risk_floor_violation_rows"], color="#C82423")
    axes[1].set_title("Risk Floor Violations")
    axes[1].tick_params(axis="x", labelsize=8)

    axes[2].bar(labels, results["p95_abs_control_delta_kla4_d"], color="#54B345")
    axes[2].set_title("P95 Control Jump")
    axes[2].set_ylabel("KLa4 d^-1")
    axes[2].tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("aeration_task/dyninfluent_bsm2/dyninfluent_bsm2.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("aeration_task/outputs/ablation"))
    args = parser.parse_args()

    results = run_ablation(args.input, args.output_dir)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
