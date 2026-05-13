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

全量验证集指标：Accuracy=0.827，Precision=0.895，Recall=0.901，F1=0.898，AP=0.836，Mean IoU=0.634。运行样例包时会得到逐帧报警 CSV，并在管线丢失或偏离中心时输出 `medium/high` 报警等级。
