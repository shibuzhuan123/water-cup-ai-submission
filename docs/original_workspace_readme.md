# 水务杯智能机器人赛道交付说明

本工作区包含两个已完成的赛题方向：

- 任务一：AI 图像识别，方案名 `PipeGuard-AI`
- 任务四：AI 曝气量控制，方案名 `SafeAir-AI`

整体叙事为：`AI 视觉感知 + AI 曝气调控` 的一体化水务智能运维系统，形成“感知-预警-调控”闭环。

## 快速入口

| 内容 | 路径 |
|---|---|
| 一体化演示入口 | `integrated_demo/index.html` |
| 双任务联合答辩总口径 | `delivery_materials/COMBINED_DEFENSE_GUIDE.md` |
| 双任务联合答辩 Word | `delivery_materials/word/COMBINED_DEFENSE_GUIDE.docx` |
| 任务一视觉看板 | `vision_task/dashboard/index.html` |
| 任务四曝气看板 | `aeration_task/dashboard/index.html` |
| 任务一 Word 总材料 | `vision_task/submission/word/TASK1_ALL_MATERIALS.docx` |
| 任务四 Word 总材料 | `aeration_task/submission/word/TASK4_ALL_MATERIALS.docx` |
| 任务一提交包 Markdown | `vision_task/submission/TASK1_SUBMISSION_PACKAGE.md` |
| 任务四提交包 Markdown | `aeration_task/submission/TASK4_SUBMISSION_PACKAGE.md` |

## 任务一：PipeGuard-AI

任务要求：模拟工况发生变化，AI 给出实时识别结果并发出报警信号，解决实际业务问题。

当前实现：

- 基于 `SubPipeMini` 侧扫声呐数据识别水下管线。
- 主检测器采用 HOG + Linear SVM，输出逐帧置信度、管线位置、横向偏移和报警等级。
- 额外补充分割式辅助报警通道，用于输出区域面积、中心偏移和目标丢失证据。
- 已导出 YOLO 格式数据集，并使用本地 `yolo11n.pt` 打通 YOLO11 训练链路；当前短训结果未超过 HOG + SVM，因此 YOLO11 作为升级实验保留。

核心指标：

| 指标 | 数值 |
|---|---:|
| Accuracy | 0.827 |
| Precision | 0.895 |
| Recall | 0.901 |
| F1 | 0.898 |
| Average Precision | 0.836 |
| Mean IoU | 0.634 |
| Median Center Error | 13.5 px |

分割辅助通道：

| 指标 | 数值 |
|---|---:|
| Pixel Precision | 0.322 |
| Pixel Recall | 0.950 |
| Pixel F1 | 0.481 |
| Mean IoU | 0.355 |
| Calibrated Threshold | 0.90 |

一键复现：

```powershell
python .\vision_task\src\run_task1_pipeline.py
```

快速复现提交材料与看板，不重新训练主模型：

```powershell
python .\vision_task\src\run_task1_pipeline.py --skip-model
```

## 任务四：SafeAir-AI

任务要求：基于组委会提供的运行基线达标水厂数据，利用 AI 分析技术按时间做曝气量调控输出。

当前实现：

- 基于 BSM2 动态进水数据构建可复现曝气控制目标。
- 输出 `KLa3 / KLa4 / KLa5`、风量指数、控制动作、风险等级和可解释原因。
- 采用变化滑动层特征、安全地板和执行器平滑，兼顾达标风险和控制稳定性。
- 已完成消融实验，能解释每个创新模块的作用。

核心指标：

| 指标 | 数值 |
|---|---:|
| MAE | 1.527 d^-1 |
| RMSE | 2.456 d^-1 |
| R2 | 0.997 |
| Risk Floor Violations | 0 / 12530 |
| Safety Active Ratio | 13.47% |
| P95 Control Jump | 9.652 d^-1 |
| Energy Proxy vs Baseline | +0.720% |

一键运行主模型：

```powershell
python .\aeration_task\src\aeration_control.py
python .\aeration_task\src\ablation_study.py
python .\aeration_task\src\build_dashboard.py
```

## 答辩主线

1. 任务一负责“看见异常”：识别水下管线是否可见、是否偏移、是否丢失，并输出报警。
2. 任务四负责“调控运行”：根据进水负荷、温度和风险状态输出分时曝气建议。
3. 两者组合为“感知-预警-调控闭环”：视觉报警可以触发更保守的控制策略或运维提示。

## 当前限制

- 任务一 YOLO11 已验证可训练，但当前短训指标暂未超过 HOG + SVM，提交版仍采用 HOG + SVM 主检测器。
- 任务四当前数据没有真实曝气标签，因此采用基于 BSM2 机理和达标风险的可复现目标构造；若后续拿到组委会真实曝气量标签，只需替换目标列即可复用同一套输出格式。
