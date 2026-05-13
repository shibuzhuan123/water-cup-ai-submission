# Top-Journal-Inspired Innovation Plan for Task 4

## Competition Task

Task 4 asks us to use committee-provided compliant baseline plant data and output time-indexed aeration control recommendations.

Our first runnable version turns the local BSM2 influent file into an AI aeration-control pipeline. The innovation version upgrades it from simple regression into:

> Risk-constrained, actuator-aware, explainable AI aeration control.

## Literature Signals Used

1. Wang et al., 2023, Water Research, "Machine learning framework for intelligent aeration control in wastewater treatment plants: Automatic feature engineering based on variation sliding layer."
   - Inspiration: dynamic feature extraction is important for intelligent aeration control.
   - What we adopted: multi-window variation features for flow, ammonia, BOD5, TSS, and pollutant loads.
   - Link: https://doi.org/10.1016/j.watres.2023.120676

2. Dai et al., 2025, Water Research, "Integrated real-time intelligent control for wastewater treatment plants: Data-driven modeling for enhanced prediction and regulatory strategies."
   - Inspiration: real-time regulation benefits from dynamic time-series features and cost-effective data-driven control.
   - What we adopted: low-cost dynamic features and direct time-indexed control outputs.
   - Link: https://doi.org/10.1016/j.watres.2025.123099

3. Croll et al., 2023, Environmental Science & Technology, "Systematic Performance Evaluation of Reinforcement Learning Algorithms Applied to Wastewater Treatment Control Optimization."
   - Inspiration: control optimization must minimize energy while maintaining effluent compliance; robustness matters.
   - What we adopted: compliance-first safety layer rather than unconstrained energy minimization.
   - Link: https://doi.org/10.1021/acs.est.3c00353

4. Li et al., 2024, Water Research, "A multi-subsystem collaborative Bi-LSTM-based adaptive soft sensor for global prediction of ammonia-nitrogen concentration in wastewater treatment processes."
   - Inspiration: ammonia nitrogen is a key signal for stable operation and dynamic moving windows improve robustness.
   - What we adopted: ammonia-risk features and moving-window shock detection.
   - Link: https://doi.org/10.1016/j.watres.2024.121347

5. Revollar et al., 2024, Chemical Engineering Journal, "A model-based framework for controlling activated sludge plants."
   - Inspiration: predictive control should respect sensors, actuators, and flexible operating goals.
   - What we adopted: actuator-aware smoothing and explicit control actions.
   - Link: https://doi.org/10.1016/j.cej.2024.150750

## Implemented Innovation Modules

### 1. Variation Sliding-Layer Features

Instead of relying only on raw instantaneous values, the model now includes 1-hour, 3-hour, and 6-hour dynamic descriptors:

- standard deviation
- range
- relative change

These are computed for:

- flow `Q`
- ammonia `SNH`
- `BOD5`
- `TSS`
- BOD load
- ammonia load

This lets the model react to sudden influent shocks, not just average operating states.

### 2. Load-Shock Risk Index

The code now builds a `load_shock_index` from short-term positive changes in organic load, ammonia load, and flow. This represents storm/rain/influent-impact style disturbances.

### 3. Compliance-First Safety Floor

The AI model first predicts aeration demand. Then a safety layer checks whether ammonia risk or load-shock risk is present.

If risk is high, the final control output cannot go below a dynamically calculated `compliance_floor_kla4_d`.

This is the key practical claim:

> The controller is not just accurate; it is constrained to protect effluent compliance under risky influent conditions.

### 4. Actuator-Aware Smoothing

The final `KLa4` output is rate-limited to avoid unrealistic blower oscillation. The output still respects the safety floor under risk.

This makes the result more plant-operable than a raw model prediction.

### 5. Explainable Control Output

Each timestamp now includes:

- `control_action`: increase, decrease, hold
- `risk_level`: normal, medium, high
- `constraint_status`: model direct or safety floor active
- `dominant_reason`: ammonia risk, load shock, high oxygen demand, energy-saving window, or stable operation

This gives operators and judges a clear answer to: "Why did the model recommend this aeration action?"

## Current Metrics

Latest run:

- KLa4 MAE: `1.53 d^-1`
- KLa4 RMSE: `2.46 d^-1`
- R2: `0.997`
- Safety-floor active ratio: `13.47%`
- Risk floor violations: `0 / 12530`
- Mean absolute control delta: `4.08 d^-1`
- P95 absolute control delta: `9.65 d^-1`
- Policy energy proxy vs baseline: `+0.72%`

Interpretation:

The new controller is slightly more conservative than the baseline on average because it enforces zero safety-floor violations during medium/high-risk periods. This is a good competition story: we prioritize compliance during risky operating conditions, then use smoothing and data-driven prediction to keep the policy stable.

## Ablation Evidence

The ablation script compares four variants:

| Variant | Meaning | MAE | Risk floor violations | P95 control jump | Energy delta |
|---|---|---:|---:|---:|---:|
| A_base_features_raw | plain AI regression using process features | 2.088 | 4110 | 12.975 | +0.003% |
| B_vsl_features_raw | adds variation sliding-layer dynamic features | 1.527 | 4087 | 13.038 | +0.009% |
| C_vsl_plus_safety | adds compliance-first safety floor | 1.527 | 0 | 11.807 | +1.070% |
| D_full_safeair | adds safety floor and actuator-aware smoothing | 1.527 | 0 | 9.652 | +0.720% |

This gives us a clean competition argument:

1. Dynamic features improve prediction accuracy: MAE drops from `2.088` to `1.527`.
2. Safety floor improves control safety: risk violations drop from `4087` to `0`.
3. Actuator-aware smoothing improves deployability: P95 control jump drops from `11.807` to `9.652`.
4. The full controller keeps safety while reducing the extra conservatism introduced by the safety-only variant.

Generated ablation files:

- `outputs/ablation/ablation_results.csv`
- `outputs/ablation/ABLATION_REPORT.md`
- `outputs/ablation/figures/ablation_comparison.png`

## Suggested Project Name

**SafeAir-AI: Risk-Constrained Explainable Aeration Control for Wastewater Treatment**

## Suggested Core Claims

1. **Dynamic perception claim**: multi-window load-variation features improve recognition of influent shocks.
2. **Control safety claim**: a compliance-first safety floor prevents risky under-aeration.
3. **Deployment claim**: actuator-aware smoothing makes the output more suitable for real blower control.
4. **Explainability claim**: every action is paired with an interpretable reason.

## Next Code Improvements

1. Add a small dashboard:
   - time-series control curve
   - risk timeline
   - feature importance
   - action log

2. If real committee labels arrive:
   - replace derived target with measured aeration/airflow
   - keep dynamic features, safety floor, smoothing, and explanation layer
