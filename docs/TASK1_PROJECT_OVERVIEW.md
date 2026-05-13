# PipeGuard-AI 项目总览

## 项目定位

PipeGuard-AI 对应任务一：AI 图像识别。

赛题要求是模拟工况变化，AI 给出实时识别结果并发出报警信号，解决实际业务问题。本项目基于 `SubPipeMini` 水下/侧扫声呐数据，构建水下管线实时识别与报警系统。

## 当前结论

提交版采用：

- 主模型：HOG + Linear SVM
- 辅助通道：分割式区域报警
- 升级实验：YOLO11 已打通训练链路，但当前短训不替换主模型

## 核心指标

### 主检测器

| 指标 | 数值 |
|---|---:|
| Accuracy | 0.827 |
| Precision | 0.895 |
| Recall | 0.901 |
| F1 | 0.898 |
| Average Precision | 0.836 |
| Mean IoU | 0.634 |
| Median Center Error | 13.5 px |

### 分割辅助通道

| 指标 | 数值 |
|---|---:|
| Pixel Precision | 0.322 |
| Pixel Recall | 0.950 |
| Pixel F1 | 0.481 |
| Mean IoU | 0.355 |
| Calibrated Threshold | 0.90 |

### YOLO11 升级实验

| 指标 | 数值 |
|---|---:|
| Run | `pipeguard_yolo11n_e20` |
| Precision | 0.150 |
| Recall | 0.263 |
| mAP50 | 0.085 |
| mAP50-95 | 0.026 |

## 关键文件

| 类型 | 路径 |
|---|---|
| 离线看板 | `dashboard/index.html` |
| 主检测输出 | `outputs/realtime_alarm_output.csv` |
| 主检测指标 | `outputs/metrics.json` |
| 分割辅助输出 | `outputs_segmentation/segmentation_alarm_output.csv` |
| 分割辅助指标 | `outputs_segmentation/metrics.json` |
| YOLO11 最佳权重 | `runs/pipeguard_yolo11n_e20/weights/best.pt` |
| YOLO 升级说明 | `YOLO_UPGRADE.md` |
| 提交包 | `submission/TASK1_SUBMISSION_PACKAGE.md` |
| 答辩问答 | `submission/DEFENSE_QA.md` |
| Word 总包 | `submission/word/TASK1_ALL_MATERIALS.docx` |

## 复现命令

完整复现当前任务一材料：

```powershell
python .\vision_task\src\run_task1_pipeline.py
```

快速复现看板和 Word，不重新训练主模型：

```powershell
python .\vision_task\src\run_task1_pipeline.py --skip-model
```

YOLO11 训练链路：

```powershell
python .\vision_task\src\prepare_yolo_ascii_workspace.py
python .\vision_task\src\train_yolo11_pipeguard.py --weights "C:\path\to\yolo11n.pt" --data "C:\tmp\pipeguard_yolo_lf\pipeguard_ascii.yaml" --project "vision_task\runs" --epochs 20 --batch 8 --imgsz 640 --name pipeguard_yolo11n_e20 --workers 0 --device 0
```

## 答辩口径

1. 任务一不是做普通图像分类，而是做水下巡检中的实时识别和报警。
2. HOG + SVM 是稳定可复现主模型，当前指标高于短训 YOLO11。
3. 分割通道负责补充低漏检区域证据，不替代主模型。
4. YOLO11 已经打通训练链路，后续可通过更长训练、更高分辨率、重划分验证集继续提升。
5. 与任务四联动时，视觉报警可转化为风险信号，触发更保守的曝气控制策略。
