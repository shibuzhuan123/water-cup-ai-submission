"""Build a standalone Task 1 AI vision dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _image_paths(folder: Path, base: str, limit: int) -> list[str]:
    return [f"{base}/{path.name}" for path in sorted(folder.glob("*.jpg"))[:limit]]


def prepare_payload(outputs_dir: Path, segmentation_dir: Path | None = None) -> dict:
    results = pd.read_csv(outputs_dir / "realtime_alarm_output.csv")
    metrics = json.loads((outputs_dir / "metrics.json").read_text(encoding="utf-8"))

    step = max(1, len(results) // 360)
    timeline = results.iloc[::step][
        ["timestamp", "confidence", "lateral_offset_ratio", "status", "alarm_level"]
    ].round(4)

    counts = results["alarm_level"].value_counts().reindex(["normal", "medium", "high"], fill_value=0).to_dict()
    status_counts = results["status"].value_counts().to_dict()
    recent_alerts = (
        results[results["alarm_level"].isin(["medium", "high"])]
        .tail(12)[["timestamp", "confidence", "status", "alarm_level", "lateral_offset_ratio", "message"]]
        .round(4)
        .to_dict(orient="records")
    )

    cards = [
        {"label": "Frames", "value": str(metrics["frames"]), "unit": ""},
        {"label": "Precision", "value": f"{metrics['precision']:.3f}", "unit": ""},
        {"label": "Recall", "value": f"{metrics['recall']:.3f}", "unit": ""},
        {"label": "F1", "value": f"{metrics['f1']:.3f}", "unit": ""},
        {"label": "Mean IoU", "value": f"{metrics['mean_iou']:.3f}", "unit": ""},
        {"label": "Median Error", "value": f"{metrics['median_center_error_px']:.1f}", "unit": "px"},
    ]

    segmentation = None
    if segmentation_dir and (segmentation_dir / "metrics.json").exists():
        seg_metrics = json.loads((segmentation_dir / "metrics.json").read_text(encoding="utf-8"))
        seg_results = pd.read_csv(segmentation_dir / "segmentation_alarm_output.csv")
        calibration_path = segmentation_dir / "threshold_calibration.csv"
        calibration = (
            pd.read_csv(calibration_path).round(4).to_dict(orient="records")
            if calibration_path.exists()
            else []
        )
        segmentation = {
            "metrics": seg_metrics,
            "alarmCounts": seg_results["seg_alarm_level"].value_counts().reindex(["normal", "medium", "high"], fill_value=0).to_dict(),
            "statusCounts": seg_results["seg_status"].value_counts().to_dict(),
            "overlays": _image_paths(segmentation_dir / "overlays", "../outputs_segmentation/overlays", 6),
            "calibration": calibration,
        }

    return {
        "cards": cards,
        "timeline": timeline.to_dict(orient="records"),
        "alarmCounts": counts,
        "statusCounts": status_counts,
        "recentAlerts": recent_alerts,
        "samples": _image_paths(outputs_dir / "annotated_samples", "../outputs/annotated_samples", 6),
        "metrics": metrics,
        "segmentation": segmentation,
    }


def template(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PipeGuard-AI Task 1 Dashboard</title>
  <style>
    :root {
      --bg: #f6f8fb;
      --panel: #ffffff;
      --ink: #17202a;
      --muted: #637083;
      --line: #d9e1ea;
      --blue: #2563a9;
      --red: #c43d32;
      --green: #36825d;
      --amber: #b77b1f;
      --teal: #177e89;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--ink); font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }
    header { padding: 20px 28px; background: #fff; border-bottom: 1px solid var(--line); }
    h1 { margin: 0; font-size: 24px; }
    .sub { color: var(--muted); margin-top: 6px; font-size: 13px; }
    main { max-width: 1420px; margin: 0 auto; padding: 18px 24px 32px; }
    .metrics { display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 10px; margin-bottom: 14px; }
    .metric { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
    .metric .label { color: var(--muted); font-size: 12px; }
    .metric .value { margin-top: 8px; font-size: 26px; font-weight: 700; }
    .metric .unit { color: var(--muted); font-size: 12px; margin-left: 4px; }
    .grid { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(340px, .9fr); gap: 14px; }
    section { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; min-width: 0; }
    h2 { margin: 0 0 10px; font-size: 15px; }
    h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted); }
    canvas { width: 100%; height: 300px; display: block; }
    .small { height: 220px; }
    .stack { display: grid; gap: 14px; }
    .wide { margin-top: 14px; }
    .samples { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .samples img { width: 100%; border-radius: 6px; border: 1px solid var(--line); display: block; background: #f8fafc; }
    .split { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; }
    .seg-cards { display: grid; grid-template-columns: repeat(5, minmax(90px, 1fr)); gap: 8px; margin-bottom: 12px; }
    .seg-card { border: 1px solid var(--line); border-radius: 8px; padding: 10px; background: #fbfdff; }
    .seg-card .label { color: var(--muted); font-size: 12px; }
    .seg-card .value { font-size: 20px; font-weight: 700; margin-top: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { border-bottom: 1px solid var(--line); text-align: left; padding: 7px 8px; vertical-align: top; }
    th { background: #f8fafc; color: var(--muted); }
    .normal { color: var(--green); }
    .medium { color: var(--amber); }
    .high { color: var(--red); }
    @media (max-width: 1000px) {
      .metrics { grid-template-columns: repeat(3, 1fr); }
      .grid, .split { grid-template-columns: 1fr; }
      .samples { grid-template-columns: repeat(2, 1fr); }
      .seg-cards { grid-template-columns: repeat(2, 1fr); }
    }
  </style>
</head>
<body>
  <header>
    <h1>任务一 AI 图像识别：管线实时识别与报警</h1>
    <div class="sub">SubPipeMini 侧扫声呐流 · Pipeline detection · HOG+SVM 主检测 + 分割式辅助报警</div>
  </header>
  <main>
    <div id="metrics" class="metrics"></div>
    <div class="grid">
      <section>
        <h2>识别置信度与横向偏移</h2>
        <canvas id="timeline" width="980" height="300"></canvas>
      </section>
      <div class="stack">
        <section>
          <h2>报警等级分布</h2>
          <canvas id="alarms" class="small" width="460" height="220"></canvas>
        </section>
        <section>
          <h2>跟踪状态分布</h2>
          <canvas id="status" class="small" width="460" height="220"></canvas>
        </section>
      </div>
    </div>

    <section id="seg-section" class="wide"></section>

    <section class="wide">
      <h2>主检测标注样例</h2>
      <div id="samples" class="samples"></div>
    </section>
    <section class="wide">
      <h2>最近异常报警日志</h2>
      <div id="alerts"></div>
    </section>
  </main>
  <script>
    const data = __DATA__;
    const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

    document.getElementById('metrics').innerHTML = data.cards.map(c => `
      <div class="metric"><div class="label">${c.label}</div><div><span class="value">${c.value}</span><span class="unit">${c.unit}</span></div></div>
    `).join('');

    function scale(values, minPx, maxPx) {
      const min = Math.min(...values), max = Math.max(...values), pad = (max - min || 1) * .08;
      return v => maxPx - ((v - min + pad) / (max - min + 2 * pad)) * (maxPx - minPx);
    }
    function lineChart() {
      const c = document.getElementById('timeline'), ctx = c.getContext('2d'), w = c.width, h = c.height;
      const m = {l: 54, r: 30, t: 18, b: 30};
      ctx.clearRect(0,0,w,h);
      for (let i=0;i<=5;i++) {
        const y=m.t+i*(h-m.t-m.b)/5; ctx.strokeStyle=css('--line'); ctx.beginPath(); ctx.moveTo(m.l,y); ctx.lineTo(w-m.r,y); ctx.stroke();
      }
      const x = i => m.l + i/(data.timeline.length-1 || 1)*(w-m.l-m.r);
      const yConf = scale(data.timeline.map(d=>d.confidence), m.t, h-m.b);
      const yOff = scale(data.timeline.map(d=>d.lateral_offset_ratio), m.t, h-m.b);
      function draw(key, yfn, color) {
        ctx.strokeStyle=color; ctx.lineWidth=2; ctx.beginPath();
        data.timeline.forEach((d,i)=>{ const px=x(i), py=yfn(d[key]); if(i===0) ctx.moveTo(px,py); else ctx.lineTo(px,py); });
        ctx.stroke();
      }
      draw('confidence', yConf, css('--blue'));
      draw('lateral_offset_ratio', yOff, css('--amber'));
      ctx.fillStyle=css('--muted'); ctx.font='12px Segoe UI';
      ctx.fillText('蓝线：置信度；黄线：横向偏移', 12, 18);
    }
    function bars(id, values) {
      const c=document.getElementById(id), ctx=c.getContext('2d'), entries=Object.entries(values), w=c.width, h=c.height;
      const max=Math.max(...entries.map(e=>e[1]), 1), left=130, row=(h-24)/Math.max(entries.length, 1);
      ctx.clearRect(0,0,w,h); ctx.font='12px Segoe UI';
      entries.forEach(([k,v],i)=>{ const y=14+i*row; const bw=(w-left-20)*v/max; ctx.fillStyle=css('--muted'); ctx.fillText(k,8,y+13); ctx.fillStyle=k==='high'?css('--red'):k==='medium'?css('--amber'):css('--green'); ctx.fillRect(left,y,bw,14); ctx.fillStyle=css('--ink'); ctx.fillText(String(v),left+bw+6,y+12); });
    }
    function calibrationChart(canvasId, rows) {
      const c=document.getElementById(canvasId), ctx=c.getContext('2d'), w=c.width, h=c.height;
      const m={l:40,r:20,t:18,b:28};
      ctx.clearRect(0,0,w,h);
      if (!rows.length) return;
      for (let i=0;i<=4;i++) { const y=m.t+i*(h-m.t-m.b)/4; ctx.strokeStyle=css('--line'); ctx.beginPath(); ctx.moveTo(m.l,y); ctx.lineTo(w-m.r,y); ctx.stroke(); }
      const x=i=>m.l+i/(rows.length-1||1)*(w-m.l-m.r);
      const y=v=>h-m.b-v*(h-m.t-m.b);
      function draw(key,color) {
        ctx.strokeStyle=color; ctx.lineWidth=2; ctx.beginPath();
        rows.forEach((d,i)=>{ const px=x(i), py=y(d[key]); if(i===0) ctx.moveTo(px,py); else ctx.lineTo(px,py); });
        ctx.stroke();
      }
      draw('precision', css('--blue')); draw('recall', css('--green')); draw('f1', css('--teal'));
      ctx.fillStyle=css('--muted'); ctx.font='12px Segoe UI'; ctx.fillText('Precision / Recall / F1 阈值扫描', 12, 16);
    }
    function table(headers, rows) {
      return `<table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    }
    function renderSegmentation() {
      const root = document.getElementById('seg-section');
      if (!data.segmentation) { root.style.display='none'; return; }
      const m = data.segmentation.metrics;
      root.innerHTML = `
        <h2>分割式辅助报警通道</h2>
        <div class="seg-cards">
          <div class="seg-card"><div class="label">Frames</div><div class="value">${m.frames}</div></div>
          <div class="seg-card"><div class="label">Pixel Precision</div><div class="value">${m.pixel_precision.toFixed(3)}</div></div>
          <div class="seg-card"><div class="label">Pixel Recall</div><div class="value">${m.pixel_recall.toFixed(3)}</div></div>
          <div class="seg-card"><div class="label">Pixel F1</div><div class="value">${m.pixel_f1.toFixed(3)}</div></div>
          <div class="seg-card"><div class="label">Threshold</div><div class="value">${m.prob_threshold.toFixed(2)}</div></div>
        </div>
        <div class="split">
          <div>
            <h3>阈值校准曲线</h3>
            <canvas id="seg-calibration" class="small" width="600" height="220"></canvas>
          </div>
          <div>
            <h3>分割叠加样例</h3>
            <div class="samples">${data.segmentation.overlays.map(src => `<img src="${src}" />`).join('')}</div>
          </div>
        </div>
      `;
      calibrationChart('seg-calibration', data.segmentation.calibration || []);
    }

    document.getElementById('samples').innerHTML = data.samples.map(src => `<img src="${src}" />`).join('');
    document.getElementById('alerts').innerHTML = table(['时间','置信度','状态','等级','偏移','报警信息'], data.recentAlerts.map(d=>[
      d.timestamp, Number(d.confidence).toFixed(3), d.status, `<span class="${d.alarm_level}">${d.alarm_level}</span>`, Number(d.lateral_offset_ratio).toFixed(3), d.message
    ]));
    lineChart(); bars('alarms', data.alarmCounts); bars('status', data.statusCounts); renderSegmentation();
  </script>
</body>
</html>
"""
    return html.replace("__DATA__", data_json)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("vision_task/outputs"))
    parser.add_argument("--segmentation-dir", type=Path, default=Path("vision_task/outputs_segmentation"))
    parser.add_argument("--dashboard-dir", type=Path, default=Path("vision_task/dashboard"))
    args = parser.parse_args()
    args.dashboard_dir.mkdir(parents=True, exist_ok=True)
    html = template(prepare_payload(args.outputs_dir, args.segmentation_dir))
    out = args.dashboard_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
