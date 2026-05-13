# SafeAir-AI 项目总览

## 项目定位

SafeAir-AI 对应任务四：AI 曝气量控制。

赛题要求是基于运行基线达标水厂数据，利用 AI 分析技术按时间输出曝气量调控结果。本项目将任务四定义为“达标优先、风险感知、风机友好、可解释”的分时曝气调控系统。

## 当前结论

SafeAir-AI 已完成：

- 主模型训练与分时控制输出
- 安全地板和风险约束
- 风机友好平滑控制
- 消融实验
- 离线看板
- Word 提交材料和答辩材料

## 核心指标

| 指标 | 数值 |
|---|---:|
| MAE | 1.527 d^-1 |
| RMSE | 2.456 d^-1 |
| R2 | 0.997 |
| 风险下限违规 | 0 / 12530 |
| 安全地板触发比例 | 13.47% |
| P95 控制跳变 | 9.652 d^-1 |
| 能耗代理相对基线 | +0.720% |

## 消融结论

| 方案 | MAE | 风险违规 | P95 跳变 | 作用 |
|---|---:|---:|---:|---|
| 基础过程特征 | 2.088 | 4110 | 12.975 | 基础模型 |
| 动态滑动层特征 | 1.527 | 4087 | 13.038 | 提升预测精度 |
| 安全地板 | 1.527 | 0 | 11.807 | 风险违规清零 |
| 完整 SafeAir-AI | 1.527 | 0 | 9.652 | 提升工程可执行性 |

## 关键文件

| 类型 | 路径 |
|---|---|
| 离线看板 | `dashboard/index.html` |
| 主控制输出 | `outputs/aeration_control_output.csv` |
| 主模型指标 | `outputs/metrics.json` |
| 特征重要性 | `outputs/feature_importance.csv` |
| 消融结果 | `outputs/ablation/ablation_results.csv` |
| 消融报告 | `outputs/ablation/ABLATION_REPORT.md` |
| 提交包 | `submission/TASK4_SUBMISSION_PACKAGE.md` |
| 答辩问答 | `submission/DEFENSE_QA.md` |
| Word 总包 | `submission/word/TASK4_ALL_MATERIALS.docx` |
| 顶刊启发说明 | `TOP_JOURNAL_INNOVATION.md` |

## 复现命令

运行主模型：

```powershell
python .\aeration_task\src\aeration_control.py
```

运行消融实验：

```powershell
python .\aeration_task\src\ablation_study.py
```

生成看板：

```powershell
python .\aeration_task\src\build_dashboard.py
```

重新生成 Word 材料：

```powershell
python .\aeration_task\src\markdown_to_word.py --input-dir .\aeration_task\submission --output-dir .\aeration_task\submission\word --combined-name TASK4_ALL_MATERIALS.docx
```

## 答辩口径

1. SafeAir-AI 不是单纯预测曝气量，而是输出可执行控制策略。
2. 当前数据没有真实曝气标签，因此采用 BSM2 机理和达标风险构造可复现目标。
3. 动态滑动层特征提升预测精度，安全地板保证达标风险，平滑控制降低风机跳变。
4. 能耗代理略升是达标优先策略的结果，换来风险违规为 0。
5. 如果后续拿到组委会真实曝气标签，只需替换目标列，保留特征工程、安全约束、平滑控制和看板输出。
