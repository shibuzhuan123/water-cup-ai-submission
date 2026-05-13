"""Build a standalone SafeAir-AI dashboard HTML file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def f3(value: float) -> str:
    return f"{value:.3f}"


def prepare_payload(outputs_dir: Path) -> dict:
    control = pd.read_csv(outputs_dir / "aeration_control_output.csv")
    metrics = json.loads((outputs_dir / "metrics.json").read_text(encoding="utf-8"))
    ablation = pd.read_csv(outputs_dir / "ablation" / "ablation_results.csv")

    recent = control[control["time_d"] >= control["time_d"].max() - 14].copy()
    step = max(1, len(recent) // 520)
    recent = recent.iloc[::step].copy()

    timeline_cols = [
        "time_d",
        "target_kla4_d",
        "raw_pred_kla4_d",
        "compliance_floor_kla4_d",
        "pred_kla4_d",
        "SNH",
        "load_shock_index",
        "risk_level",
        "control_action",
        "dominant_reason",
    ]
    timeline = recent[timeline_cols].round(4).to_dict(orient="records")

    action_log = (
        control[control["risk_level"].isin(["medium", "high"])]
        .tail(16)[
            [
                "time_d",
                "SNH",
                "load_shock_index",
                "pred_kla4_d",
                "control_action",
                "risk_level",
                "constraint_status",
                "dominant_reason",
            ]
        ]
        .round(4)
        .to_dict(orient="records")
    )

    risk_counts = control["risk_level"].value_counts().reindex(["normal", "medium", "high"], fill_value=0).to_dict()
    action_counts = (
        control["control_action"].value_counts().reindex(["increase", "hold", "decrease"], fill_value=0).to_dict()
    )
    reason_counts = control["dominant_reason"].value_counts().head(8).to_dict()

    cards = [
        {"label": "KLa4 MAE", "value": f3(metrics["mae_kla4_d"]), "unit": "d^-1"},
        {"label": "R2", "value": f"{metrics['r2']:.4f}", "unit": ""},
        {"label": "Risk Violations", "value": str(metrics["risk_floor_violation_rows"]), "unit": f"/ {metrics['risk_rows']}"},
        {"label": "Safety Active", "value": f"{metrics['safety_floor_active_pct']:.2f}", "unit": "%"},
        {"label": "P95 Jump", "value": f3(metrics["p95_abs_control_delta_kla4_d"]), "unit": "d^-1"},
        {"label": "Energy Delta", "value": f"{metrics['policy_vs_baseline_energy_delta_pct']:+.2f}", "unit": "%"},
    ]

    return {
        "cards": cards,
        "timeline": timeline,
        "actionLog": action_log,
        "riskCounts": risk_counts,
        "actionCounts": action_counts,
        "reasonCounts": reason_counts,
        "ablation": ablation.round(4).to_dict(orient="records"),
    }


def html_template(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SafeAir-AI Dashboard</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --ink: #17202a;
      --muted: #637083;
      --line: #d9e1ea;
      --panel: #ffffff;
      --blue: #2563a9;
      --red: #c43d32;
      --green: #36825d;
      --amber: #b77b1f;
      --violet: #6f5aa8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      letter-spacing: 0;
    }}
    header {{
      padding: 20px 28px 16px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }}
    h1 {{
      margin: 0;
      font-size: 24px;
      font-weight: 650;
    }}
    .sub {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 13px;
    }}
    main {{
      max-width: 1420px;
      margin: 0 auto;
      padding: 18px 24px 32px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(6, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .metric {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px 14px;
      min-height: 78px;
    }}
    .metric .label {{
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }}
    .metric .value {{
      margin-top: 8px;
      font-size: 26px;
      font-weight: 700;
      line-height: 1;
    }}
    .metric .unit {{
      margin-left: 4px;
      color: var(--muted);
      font-size: 12px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.8fr) minmax(340px, 0.9fr);
      gap: 14px;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }}
    section h2 {{
      margin: 0 0 10px;
      font-size: 15px;
      font-weight: 650;
    }}
    canvas {{
      width: 100%;
      height: 340px;
      display: block;
    }}
    .small-canvas {{ height: 218px; }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .key {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }}
    .swatch {{
      width: 18px;
      height: 3px;
      border-radius: 2px;
      display: inline-block;
    }}
    .stack {{
      display: grid;
      gap: 14px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 7px 8px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      background: #f8fafc;
    }}
    .wide {{
      margin-top: 14px;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: #f8fafc;
      white-space: nowrap;
    }}
    .high {{ color: var(--red); }}
    .medium {{ color: var(--amber); }}
    .normal {{ color: var(--green); }}
    @media (max-width: 1100px) {{
      .metrics {{ grid-template-columns: repeat(3, 1fr); }}
      .grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 640px) {{
      main {{ padding: 12px; }}
      header {{ padding: 16px; }}
      .metrics {{ grid-template-columns: repeat(2, 1fr); }}
      h1 {{ font-size: 20px; }}
      canvas {{ height: 280px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>SafeAir-AI Aeration Control</h1>
    <div class="sub">Risk-constrained explainable aeration control for Task 4</div>
  </header>
  <main>
    <div class="metrics" id="metrics"></div>
    <div class="grid">
      <section>
        <h2>Latest 14-Day KLa4 Control</h2>
        <canvas id="lineChart" width="1000" height="340"></canvas>
        <div class="legend">
          <span class="key"><span class="swatch" style="background:var(--blue)"></span>baseline</span>
          <span class="key"><span class="swatch" style="background:var(--red)"></span>SafeAir output</span>
          <span class="key"><span class="swatch" style="background:var(--amber)"></span>safety floor</span>
          <span class="key"><span class="swatch" style="background:var(--green)"></span>SNH</span>
        </div>
      </section>
      <div class="stack">
        <section>
          <h2>Risk And Actions</h2>
          <canvas id="barChart" class="small-canvas" width="480" height="220"></canvas>
        </section>
        <section>
          <h2>Decision Reasons</h2>
          <canvas id="reasonChart" class="small-canvas" width="480" height="220"></canvas>
        </section>
      </div>
    </div>
    <section class="wide">
      <h2>Ablation Summary</h2>
      <div id="ablationTable"></div>
    </section>
    <section class="wide">
      <h2>Recent Risk Action Log</h2>
      <div id="actionLog"></div>
    </section>
  </main>
  <script>
    const data = {data_json};

    function css(name) {{
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }}

    function drawMetrics() {{
      const root = document.getElementById('metrics');
      root.innerHTML = data.cards.map(card => `
        <div class="metric">
          <div class="label">${{card.label}}</div>
          <div><span class="value">${{card.value}}</span><span class="unit">${{card.unit}}</span></div>
        </div>`).join('');
    }}

    function scale(values, minPx, maxPx) {{
      const min = Math.min(...values);
      const max = Math.max(...values);
      const pad = (max - min || 1) * 0.08;
      return v => maxPx - ((v - min + pad) / (max - min + 2 * pad)) * (maxPx - minPx);
    }}

    function drawLineChart() {{
      const c = document.getElementById('lineChart');
      const ctx = c.getContext('2d');
      const w = c.width, h = c.height;
      ctx.clearRect(0, 0, w, h);
      const margin = {{left: 58, right: 44, top: 18, bottom: 34}};
      const xs = data.timeline.map(d => d.time_d);
      const allKla = data.timeline.flatMap(d => [d.target_kla4_d, d.pred_kla4_d, d.compliance_floor_kla4_d]);
      const allSnh = data.timeline.map(d => d.SNH);
      const yKla = scale(allKla, margin.top, h - margin.bottom);
      const ySnh = scale(allSnh, margin.top, h - margin.bottom);
      const xMin = Math.min(...xs), xMax = Math.max(...xs);
      const x = v => margin.left + ((v - xMin) / (xMax - xMin || 1)) * (w - margin.left - margin.right);

      ctx.strokeStyle = '#d9e1ea';
      ctx.lineWidth = 1;
      ctx.font = '12px Segoe UI, Arial';
      ctx.fillStyle = css('--muted');
      for (let i = 0; i <= 5; i++) {{
        const yy = margin.top + i * (h - margin.top - margin.bottom) / 5;
        ctx.beginPath(); ctx.moveTo(margin.left, yy); ctx.lineTo(w - margin.right, yy); ctx.stroke();
      }}

      function path(key, color, yfn, width = 2) {{
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        data.timeline.forEach((d, i) => {{
          const px = x(d.time_d), py = yfn(d[key]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }});
        ctx.stroke();
      }}
      path('target_kla4_d', css('--blue'), yKla, 2);
      path('pred_kla4_d', css('--red'), yKla, 2.2);
      path('compliance_floor_kla4_d', css('--amber'), yKla, 1.6);
      path('SNH', css('--green'), ySnh, 1.4);

      ctx.fillStyle = css('--muted');
      ctx.fillText('KLa4 d^-1', 8, 18);
      ctx.fillText('time (d)', w - 94, h - 10);
    }}

    function drawBars(canvasId, values, colorMap) {{
      const c = document.getElementById(canvasId);
      const ctx = c.getContext('2d');
      const entries = Object.entries(values);
      const w = c.width, h = c.height;
      ctx.clearRect(0, 0, w, h);
      const max = Math.max(...entries.map(e => e[1]), 1);
      const left = 132, right = 18, top = 14;
      const row = Math.max(22, (h - 28) / entries.length);
      ctx.font = '12px Segoe UI, Arial';
      entries.forEach(([label, value], i) => {{
        const y = top + i * row + 4;
        const bw = (w - left - right) * value / max;
        ctx.fillStyle = css('--muted');
        ctx.fillText(label, 8, y + 13);
        ctx.fillStyle = colorMap[label] || css('--blue');
        ctx.fillRect(left, y, bw, 14);
        ctx.fillStyle = css('--ink');
        ctx.fillText(String(value), left + bw + 6, y + 12);
      }});
    }}

    function table(headers, rows) {{
      return `<table><thead><tr>${{headers.map(h => `<th>${{h}}</th>`).join('')}}</tr></thead><tbody>${{
        rows.map(row => `<tr>${{row.map(v => `<td>${{v}}</td>`).join('')}}</tr>`).join('')
      }}</tbody></table>`;
    }}

    function drawTables() {{
      const abRows = data.ablation.map(d => [
        d.variant,
        Number(d.mae_kla4_d).toFixed(3),
        Number(d.risk_floor_violation_rows).toFixed(0),
        Number(d.p95_abs_control_delta_kla4_d).toFixed(3),
        `${{Number(d.energy_delta_vs_baseline_pct).toFixed(3)}}%`
      ]);
      document.getElementById('ablationTable').innerHTML = table(
        ['Variant', 'MAE', 'Risk violations', 'P95 jump', 'Energy delta'], abRows
      );

      const logRows = data.actionLog.map(d => [
        Number(d.time_d).toFixed(2),
        Number(d.SNH).toFixed(2),
        Number(d.load_shock_index).toFixed(3),
        Number(d.pred_kla4_d).toFixed(2),
        `<span class="badge">${{d.control_action}}</span>`,
        `<span class="${{d.risk_level}}">${{d.risk_level}}</span>`,
        d.constraint_status,
        d.dominant_reason
      ]);
      document.getElementById('actionLog').innerHTML = table(
        ['Time', 'SNH', 'Shock', 'KLa4', 'Action', 'Risk', 'Constraint', 'Reason'], logRows
      );
    }}

    drawMetrics();
    drawLineChart();
    drawBars('barChart', data.riskCounts, {{normal: css('--green'), medium: css('--amber'), high: css('--red')}});
    drawBars('reasonChart', data.reasonCounts, {{}});
    drawTables();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("aeration_task/outputs"))
    parser.add_argument("--dashboard-dir", type=Path, default=Path("aeration_task/dashboard"))
    args = parser.parse_args()

    args.dashboard_dir.mkdir(parents=True, exist_ok=True)
    payload = prepare_payload(args.outputs_dir)
    html = html_template(payload)
    out_path = args.dashboard_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(out_path.resolve())


if __name__ == "__main__":
    main()
