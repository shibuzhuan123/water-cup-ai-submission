# PipeGuard-AI YOLO Upgrade Path

## Current Status

The Task 1 baseline is HOG + linear SVM. It is lightweight and already produces:

- Precision: 0.895
- Recall: 0.901
- F1: 0.898
- Mean IoU: 0.634

To prepare a stronger detector, the SubPipeMini COCO annotations have been exported into Ultralytics YOLO format.

On 2026-05-11, a local `yolo11n.pt` weight file was provided and the YOLO11 training path was verified on CUDA. The YOLO11 run is kept as an upgrade experiment rather than the current submission model because the short training result has not yet exceeded the HOG + SVM baseline.

## Generated YOLO Dataset

Dataset root:

`vision_task/yolo_dataset/pipeguard_lf`

Files:

- `pipeguard.yaml`
- `images/train/*.jpg`
- `images/val/*.jpg`
- `labels/train/*.txt`
- `labels/val/*.txt`
- `dataset_stats.json`

Dataset statistics:

- stream: `SSS_LF_images`
- total images: 539
- labelled images: 455
- empty images: 84
- train images: 431
- val images: 108
- class: `Pipeline`

## Training Command

If YOLO weights are available locally:

```powershell
python .\vision_task\src\prepare_yolo_ascii_workspace.py
python .\vision_task\src\train_yolo11_pipeguard.py --weights "C:\path\to\yolo11n.pt" --data "C:\tmp\pipeguard_yolo_lf\pipeguard_ascii.yaml" --project "vision_task\runs" --epochs 60 --batch 8 --imgsz 640 --name pipeguard_yolo11n_e60 --workers 0 --device 0
```

The ASCII workspace step avoids Windows path issues caused by the Chinese workspace path.

If no pretrained weights are available and network is unavailable, either:

1. place a local `yolo11n.pt` / `yolov8n.pt` weight file in the workspace, or
2. train from a YAML architecture file if the environment supports it.

## Completed YOLO11 Check

Environment:

- `ultralytics`: 8.4.38
- `torch`: 2.6.0+cu124
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU
- Local weight: `yolo11n.pt`

Smoke test:

- Run: `vision_task/runs/pipeguard_yolo11n_smoke`
- Result: training and validation pipeline completed.

Short formal run:

- Run: `vision_task/runs/pipeguard_yolo11n_e20`
- Epoch setting: 20, early-stopped at 10 epochs
- Precision: 0.150
- Recall: 0.263
- mAP50: 0.085
- mAP50-95: 0.026

Conclusion:

> YOLO11 training is technically connected and reproducible, but the current short run is not strong enough to replace the HOG + SVM submission baseline. The best current competition strategy is to present HOG + SVM as the stable main detector, segmentation as an auxiliary low-miss alarm channel, and YOLO11 as a verified upgrade path.

## Next Step

To make YOLO11 competitive, try:

1. Train longer with lower augmentation and no early stopping.
2. Rebalance validation split because the current validation set contains many background frames.
3. Use `imgsz=960` if GPU memory allows, since pipe structures are thin.
4. Consider YOLO11-seg or a segmentation model if masks are the stronger supervision signal.
