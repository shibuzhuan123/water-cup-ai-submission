from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FINAL_ROOT = ROOT / "最终附件上传包"


PACKAGES = {
    "任务一_PipeGuard-AI_AI图像识别": [
        "README.md",
        "requirements.txt",
        "model_pipeline_hog_svm.pkl",
        "data_task1_sample.zip",
        "run_inference.py",
    ],
    "任务四_SafeAir-AI_AI曝气量控制": [
        "README.md",
        "requirements.txt",
        "model_safeair.pkl",
        "data_task4_sample.zip",
        "run_inference.py",
    ],
}


BAD_MARKERS = [
    "鍒",
    "鐩",
    "浠",
    "璇",
    "姘",
    "涓",
    "乱码",
    "ï¼",
    "â‚¬",
    "é”",
    "ç»",
]


def scan_text(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [marker for marker in BAD_MARKERS if marker in text]


def make_zip(package_dir: Path, required_files: list[str]) -> Path:
    zip_path = FINAL_ROOT / f"{package_dir.name}_附件上传包.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in required_files:
            zf.write(package_dir / name, name)
    return zip_path


def main() -> None:
    report: dict[str, dict] = {}
    for package_name, required_files in PACKAGES.items():
        package_dir = FINAL_ROOT / package_name
        missing = [name for name in required_files if not (package_dir / name).exists()]
        mojibake: dict[str, list[str]] = {}
        for name in required_files:
            path = package_dir / name
            if path.suffix.lower() in {".md", ".txt", ".py"} and path.exists():
                hits = scan_text(path)
                if hits:
                    mojibake[name] = hits
        zip_path = make_zip(package_dir, required_files) if not missing else None
        report[package_name] = {
            "missing": missing,
            "mojibake_markers": mojibake,
            "zip": str(zip_path) if zip_path else "",
            "zip_size_bytes": zip_path.stat().st_size if zip_path else 0,
        }

    report_path = FINAL_ROOT / "附件包校验结果.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
