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

全量测试指标：MAE=1.527 d^-1，RMSE=2.456 d^-1，R2=0.9972；高风险工况安全底线违规为 0 / 12530；安全底线激活比例为 13.47%。运行样例包时会输出可执行的 KLa3/KLa4/KLa5 曝气调控建议和风险解释。
