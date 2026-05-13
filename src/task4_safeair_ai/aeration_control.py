"""Task 4: AI aeration control baseline for the BSM2 influent data.

The local data package contains the BSM2 dynamic influent file rather than a
measured aeration label. This script therefore builds a reproducible control
baseline from influent organic/nitrogen load, trains an AI regressor to mimic
that baseline, and exports time-indexed aeration recommendations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BSM2_COLUMNS = [
    "time_d",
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
    "dummy1",
    "dummy2",
    "dummy3",
    "dummy4",
    "dummy5",
]


def load_bsm2(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=BSM2_COLUMNS)
    df = df.sort_values("time_d").reset_index(drop=True)
    return df


def add_process_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # ASM1/BSM convention constants used for load-derived indicators.
    f_p = 0.08
    i_xb = 0.086
    i_xp = 0.06

    out["hour"] = (out["time_d"] * 24.0) % 24.0
    out["day_index"] = np.floor(out["time_d"]).astype(int)
    out["season_day"] = out["time_d"] % 365.0
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["season_sin"] = np.sin(2 * np.pi * out["season_day"] / 365.0)
    out["season_cos"] = np.cos(2 * np.pi * out["season_day"] / 365.0)

    out["COD"] = out[["SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"]].sum(axis=1)
    out["BOD5"] = 0.65 * (out["SS"] + out["XS"] + (1 - f_p) * (out["XB_H"] + out["XB_A"]))
    out["TKN"] = out["SNH"] + out["SND"] + out["XND"] + i_xb * (out["XB_H"] + out["XB_A"]) + i_xp * (
        out["XP"] + out["XI"]
    )
    out["cod_load_kg_d"] = out["Q"] * out["COD"] / 1000.0
    out["bod_load_kg_d"] = out["Q"] * out["BOD5"] / 1000.0
    out["nh_load_kg_d"] = out["Q"] * out["SNH"] / 1000.0
    out["tkn_load_kg_d"] = out["Q"] * out["TKN"] / 1000.0

    out["flow_1h_mean"] = out["Q"].rolling(4, min_periods=1).mean()
    out["flow_6h_mean"] = out["Q"].rolling(24, min_periods=1).mean()
    out["nh_1h_mean"] = out["SNH"].rolling(4, min_periods=1).mean()
    out["bod_1h_mean"] = out["BOD5"].rolling(4, min_periods=1).mean()
    out["load_6h_mean"] = out["bod_load_kg_d"].rolling(24, min_periods=1).mean()
    out["flow_delta"] = out["Q"].diff().fillna(0.0)
    out["nh_delta"] = out["SNH"].diff().fillna(0.0)
    out["bod_delta"] = out["BOD5"].diff().fillna(0.0)

    # Variation sliding-layer style dynamic features: short and medium horizon
    # changes expose load shocks better than raw values alone.
    for col in ["Q", "SNH", "BOD5", "TSS", "bod_load_kg_d", "nh_load_kg_d"]:
        for window, label in [(4, "1h"), (12, "3h"), (24, "6h")]:
            roll = out[col].rolling(window, min_periods=2)
            mean = roll.mean()
            out[f"{col}_{label}_std"] = roll.std().fillna(0.0)
            out[f"{col}_{label}_range"] = (roll.max() - roll.min()).fillna(0.0)
            out[f"{col}_{label}_rel_change"] = ((out[col] - mean) / (mean.abs() + 1e-6)).fillna(0.0)

    out["load_shock_index"] = (
        out["bod_load_kg_d_3h_rel_change"].clip(lower=0.0)
        + out["nh_load_kg_d_3h_rel_change"].clip(lower=0.0)
        + 0.5 * out["Q_3h_rel_change"].abs()
    )

    return out


def build_aeration_baseline(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Approximate oxygen demand: carbonaceous load plus nitrification load.
    carbon_oxygen_kg_d = 0.62 * out["bod_load_kg_d"]
    nitrification_oxygen_kg_d = 4.57 * out["nh_load_kg_d"]
    temperature_factor = np.power(1.024, np.clip(out["T"] - 15.0, -10.0, 15.0))
    oxygen_demand = (carbon_oxygen_kg_d + nitrification_oxygen_kg_d) / temperature_factor

    smooth_demand = oxygen_demand.rolling(8, min_periods=1).mean()
    q05, q95 = smooth_demand.quantile([0.05, 0.95])
    demand_index = ((smooth_demand - q05) / (q95 - q05)).clip(0.0, 1.0)

    # BSM2 default is KLa3=KLa4 and KLa5=KLa4/2. We keep a conservative
    # operating band around the report's nominal values: KLa4 ~= 120 d^-1.
    kla4_baseline = 70.0 + 140.0 * demand_index

    # Add a gentle ammonia-risk trim so the control output reacts before peaks.
    nh_risk = ((out["SNH"].rolling(4, min_periods=1).mean() - 18.0) / 18.0).clip(0.0, 1.0)
    shock_risk = (out["load_shock_index"] / out["load_shock_index"].quantile(0.98)).clip(0.0, 1.0)
    kla4_baseline = (kla4_baseline + 25.0 * nh_risk + 15.0 * shock_risk).clip(50.0, 240.0)
    kla4_baseline = kla4_baseline.rolling(3, min_periods=1).mean()

    out["oxygen_demand_kg_d"] = oxygen_demand
    out["demand_index"] = demand_index
    out["target_kla4_d"] = kla4_baseline
    out["target_kla3_d"] = out["target_kla4_d"]
    out["target_kla5_d"] = out["target_kla4_d"] / 2.0
    out["target_airflow_index"] = 100.0 * (out["target_kla4_d"] - 50.0) / (240.0 - 50.0)
    return out


def feature_columns() -> list[str]:
    base = [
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
    vsl = []
    for col in ["Q", "SNH", "BOD5", "TSS", "bod_load_kg_d", "nh_load_kg_d"]:
        for label in ["1h", "3h", "6h"]:
            vsl.extend([f"{col}_{label}_std", f"{col}_{label}_range", f"{col}_{label}_rel_change"])
    return base + vsl + ["load_shock_index"]


def train_model(df: pd.DataFrame, use_random_forest: bool = False):
    features = feature_columns()
    x = df[features]
    y = df["target_kla4_d"]
    split = int(len(df) * 0.8)
    x_train, x_test = x.iloc[:split], x.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    if use_random_forest:
        model = RandomForestRegressor(
            n_estimators=160,
            max_depth=18,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=450,
            learning_rate=0.045,
            l2_regularization=0.03,
            random_state=42,
        )

    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {
        "test_rows": int(len(y_test)),
        "mae_kla4_d": float(mean_absolute_error(y_test, pred)),
        "rmse_kla4_d": float(mean_squared_error(y_test, pred, squared=False)),
        "r2": float(r2_score(y_test, pred)),
    }
    return model, metrics, features, split


def _rate_limit(values: pd.Series, max_delta: float = 8.0) -> pd.Series:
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
    smooth_limited = _rate_limit(out["constrained_kla4_d"], max_delta=8.0).rolling(3, min_periods=1).mean()
    out["pred_kla4_d"] = np.maximum(smooth_limited, out["compliance_floor_kla4_d"])
    out["pred_kla3_d"] = out["pred_kla4_d"]
    out["pred_kla5_d"] = out["pred_kla4_d"] / 2.0
    out["airflow_index_pct"] = 100.0 * (out["pred_kla4_d"] - 50.0) / (240.0 - 50.0)
    out["delta_kla4_d"] = out["pred_kla4_d"].diff().fillna(0.0)

    conditions = [
        out["delta_kla4_d"] > 3.0,
        out["delta_kla4_d"] < -3.0,
    ]
    out["control_action"] = np.select(conditions, ["increase", "decrease"], default="hold")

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


def add_policy_metrics(output: pd.DataFrame, metrics: dict) -> dict:
    baseline_energy = output["target_kla3_d"] + output["target_kla4_d"] + output["target_kla5_d"]
    policy_energy = output["pred_kla3_d"] + output["pred_kla4_d"] + output["pred_kla5_d"]
    raw_energy = output["raw_pred_kla4_d"] * 2.5

    high_risk = output["risk_level"].isin(["medium", "high"])
    floor_gap = output["pred_kla4_d"] - output["compliance_floor_kla4_d"]
    metrics.update(
        {
            "policy_energy_proxy_mean": float(policy_energy.mean()),
            "baseline_energy_proxy_mean": float(baseline_energy.mean()),
            "raw_model_energy_proxy_mean": float(raw_energy.mean()),
            "policy_vs_baseline_energy_delta_pct": float(
                100.0 * (policy_energy.mean() - baseline_energy.mean()) / baseline_energy.mean()
            ),
            "policy_vs_raw_energy_delta_pct": float(100.0 * (policy_energy.mean() - raw_energy.mean()) / raw_energy.mean()),
            "mean_abs_control_delta_kla4_d": float(output["delta_kla4_d"].abs().mean()),
            "p95_abs_control_delta_kla4_d": float(output["delta_kla4_d"].abs().quantile(0.95)),
            "risk_rows": int(high_risk.sum()),
            "risk_floor_violation_rows": int((high_risk & (floor_gap < -1e-6)).sum()),
            "safety_floor_active_pct": float(100.0 * (output["constraint_status"] == "safety_floor_active").mean()),
        }
    )
    return metrics


def save_plots(df: pd.DataFrame, metrics: dict, features: list[str], model, out_dir: Path) -> dict:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    last_days = df[df["time_d"] >= df["time_d"].max() - 14].copy()
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax1.plot(last_days["time_d"], last_days["target_kla4_d"], label="baseline KLa4", color="#2878B5", linewidth=1.8)
    ax1.plot(last_days["time_d"], last_days["pred_kla4_d"], label="AI output KLa4", color="#C82423", linewidth=1.4)
    ax1.set_xlabel("time (d)")
    ax1.set_ylabel("KLa4 (d^-1)")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(last_days["time_d"], last_days["SNH"], label="influent SNH", color="#54B345", alpha=0.35)
    ax2.set_ylabel("SNH (gN/m3)")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")
    fig.tight_layout()
    control_plot = fig_dir / "aeration_control_last14d.png"
    fig.savefig(control_plot, dpi=180)
    plt.close(fig)

    # Permutation importance is model-agnostic and works for both supported estimators.
    sample = df.iloc[-min(3000, len(df)) :].copy()
    result = permutation_importance(
        model,
        sample[features],
        sample["target_kla4_d"],
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    importance = (
        pd.DataFrame({"feature": features, "importance": result.importances_mean})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    importance.to_csv(out_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance["feature"][::-1], importance["importance"][::-1], color="#2878B5")
    ax.set_title("Top feature importance")
    ax.set_xlabel("permutation importance")
    fig.tight_layout()
    importance_plot = fig_dir / "feature_importance.png"
    fig.savefig(importance_plot, dpi=180)
    plt.close(fig)

    metrics["control_plot"] = str(control_plot)
    metrics["feature_importance_plot"] = str(importance_plot)
    return metrics


def write_report(df: pd.DataFrame, metrics: dict, out_dir: Path) -> None:
    report = f"""# AI Aeration Control - Task 4 Baseline

## Data

- Source file: `dyninfluent_bsm2.txt`
- Rows: {len(df)}
- Time span: {df['time_d'].min():.2f} to {df['time_d'].max():.2f} days
- Sampling interval: about 15 minutes
- Field order follows the BSM2 technical report: `time, SI, SS, XI, XS, XB_H, XB_A, XP, SO, SNO, SNH, SND, XND, SALK, TSS, Q, T` plus five dummy states.

## Control Target

The local package does not include a measured aeration target column. To make the task executable, this baseline derives a compliant aeration control signal from influent oxygen demand:

- carbon demand from biodegradable organic load
- nitrification demand from ammonia nitrogen load
- temperature correction
- smoothed and clipped KLa4 setpoint

The BSM2 default controller relationship is preserved:

- `KLa3 = KLa4`
- `KLa5 = KLa4 / 2`

## Model

- Regressor: HistGradientBoostingRegressor
- Train/test split: first 80% of time series for training, last 20% for testing
- Target: derived `target_kla4_d`

## Innovation Layer

- Variation sliding-layer features: multi-window changes, ranges, and volatility for flow, ammonia, BOD5, TSS, and pollutant loads.
- Risk-constrained post-processing: a compliance floor increases aeration under ammonia risk or load-shock risk.
- Actuator-aware smoothing: the final KLa4 output is rate-limited to avoid unrealistic blower oscillation.
- Explainable control output: every timestamp includes risk level, constraint status, and dominant reason.

## Validation

- MAE: {metrics['mae_kla4_d']:.3f} d^-1
- RMSE: {metrics['rmse_kla4_d']:.3f} d^-1
- R2: {metrics['r2']:.4f}
- Mean absolute control delta: {metrics['mean_abs_control_delta_kla4_d']:.3f} d^-1
- P95 absolute control delta: {metrics['p95_abs_control_delta_kla4_d']:.3f} d^-1
- Safety-floor active ratio: {metrics['safety_floor_active_pct']:.2f}%
- Risk floor violations: {metrics['risk_floor_violation_rows']} / {metrics['risk_rows']}

## Outputs

- `aeration_control_output.csv`: time-indexed control output
- `processed_bsm2_influent.csv`: named and feature-augmented data
- `metrics.json`: validation metrics
- `figures/aeration_control_last14d.png`: latest 14-day control curve
- `feature_importance.csv` and `figures/feature_importance.png`: model explanation

## Competition Framing

This is a first runnable version for Task 4. When the organizing committee provides real baseline plant data with measured aeration/airflow labels, replace the derived target with the measured target and keep the same feature engineering, temporal split, model training, and output format.
"""
    (out_dir / "TASK4_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("aeration_task/dyninfluent_bsm2/dyninfluent_bsm2.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("aeration_task/outputs"))
    parser.add_argument("--random-forest", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_bsm2(args.input)
    df = add_process_features(df)
    df = build_aeration_baseline(df)

    model, metrics, features, _split = train_model(df, use_random_forest=args.random_forest)
    pred_all = model.predict(df[features])
    output = add_control_output(df, pred_all)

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
    output.drop(columns=["dummy1", "dummy2", "dummy3", "dummy4", "dummy5"]).to_csv(
        args.output_dir / "processed_bsm2_influent.csv", index=False, encoding="utf-8-sig"
    )

    metrics = add_policy_metrics(output, metrics)
    metrics = save_plots(output, metrics, features, model, args.output_dir)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output, metrics, args.output_dir)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
