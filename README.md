# Water Cup AI Submission: PipeGuard-AI and SafeAir-AI

This repository contains two open-source AI prototypes prepared for the water competition attachment format.

## Projects

- `PipeGuard-AI`: Task 1 AI image recognition. It detects pipeline targets in side-scan-sonar frames and emits real-time alarm signals.
- `SafeAir-AI`: Task 4 AI aeration control. It predicts time-indexed aeration control outputs with risk-constrained post-processing.

## Competition Upload Packages

The strict five-file upload packages are under:

- `competition_upload_packages/task1_pipeguard_ai`
- `competition_upload_packages/task4_safeair_ai`

Each package contains exactly:

1. `README.md`
2. `requirements.txt`
3. model file
4. data file
5. Python execution script

Ready-to-upload zip files are under `release_zips/`.

## Quick Test

Task 1:

```bash
cd competition_upload_packages/task1_pipeguard_ai
pip install -r requirements.txt
python run_inference.py
```

Task 4:

```bash
cd competition_upload_packages/task4_safeair_ai
pip install -r requirements.txt
python run_inference.py
```

Outputs are written to each package's `outputs/` directory.

## Notes

Large raw datasets, training caches, and temporary experiment outputs are not included in this repository. The bundled sample data is sufficient to run the submitted models and verify the expected input/output flow.
