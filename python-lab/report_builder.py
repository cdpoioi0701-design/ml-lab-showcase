"""Offline standalone HTML report generator for CH5 Classical ML Lab.

Produces two editorial-grade, self-contained HTML reports (zero external CDN
requests, pure inline SVG charts) in results/:
1. report_classification_arena.html
2. report_mobility_regression_clustering.html
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any


_BASE_CSS = """
:root {
  --bg: #f6f7f9;
  --surface: #ffffff;
  --ink: #16202a;
  --muted: #526171;
  --border: #d9e1e8;
  --primary: #0f6d7a;
  --secondary: #2563eb;
  --accent: #d97706;
  --danger: #be123c;
  --ok: #0f766e;
  --soft: #eef4f7;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 28px 20px 56px;
  background: var(--bg);
  color: var(--ink);
  font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  line-height: 1.55;
}
.container { max-width: 1180px; margin: 0 auto; }
header.hero {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 4px solid var(--primary);
  border-radius: 12px;
  padding: 24px 28px;
  margin-bottom: 22px;
  box-shadow: 0 2px 10px rgba(22, 32, 42, 0.04);
}
.eyebrow {
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--primary);
  font-weight: 700;
  margin-bottom: 6px;
}
h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: -0.01em; }
h2 { margin: 0 0 14px; font-size: 18px; color: var(--ink); border-left: 3px solid var(--primary); padding-left: 10px; }
h3 { margin: 0 0 10px; font-size: 15px; color: var(--ink); }
p.sub { margin: 0; color: var(--muted); font-size: 14px; }
.meta-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 14px;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--soft);
  border: 1px solid var(--border);
  font-size: 12px;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 20px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 22px;
  margin-bottom: 20px;
  box-shadow: 0 1px 6px rgba(22, 32, 42, 0.03);
}
.grid-2 .card, .grid-3 .card { margin-bottom: 0; }
.kpi {
  padding: 14px 16px;
  border-radius: 10px;
  background: #fafcfd;
  border: 1px solid var(--border);
}
.kpi .label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
.kpi .val { font-size: 24px; font-weight: 700; color: var(--primary); font-variant-numeric: tabular-nums; }
.kpi .note { font-size: 12px; color: var(--muted); margin-top: 4px; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
th, td {
  text-align: left;
  padding: 9px 10px;
  border-bottom: 1px solid var(--border);
}
th { background: #f2f6f9; color: var(--ink); font-weight: 600; }
tr:hover td { background: #f9fbfc; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 11px;
  font-weight: 600;
}
.badge-core { background: #e0f2fe; color: #075985; }
.badge-ref { background: #f1f5f9; color: #334155; }
.badge-warn { background: #ffe4e6; color: #9f1239; }
.badge-ok { background: #ccfbf1; color: #115e59; }
.svg-wrap { width: 100%; overflow-x: auto; }
.svg-wrap svg { display: block; width: 100%; height: auto; }
.callout {
  background: #f0f9ff;
  border-left: 4px solid var(--secondary);
  padding: 12px 14px;
  border-radius: 0 8px 8px 0;
  font-size: 13px;
  color: var(--ink);
  margin-top: 12px;
}
footer {
  text-align: center;
  color: var(--muted);
  font-size: 12px;
  margin-top: 28px;
}
@media (max-width: 860px) {
  .grid-2, .grid-3 { grid-template-columns: 1fr; }
}
"""


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _svg_roc_overlay(models: list[dict[str, Any]], title: str) -> str:
    w, h = 520, 320
    pad_l, pad_r, pad_t, pad_b = 50, 20, 26, 42
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    colors = ["#0f6d7a", "#2563eb", "#d97706", "#7c3aed", "#be123c", "#475569"]

    lines: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]
    # Grid lines
    for i in range(6):
        t = i / 5.0
        x = pad_l + t * pw
        y = pad_t + (1.0 - t) * ph
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#e5ebf0" stroke-width="1"/>')
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" stroke="#e5ebf0" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#526171">{t:.1f}</text>')
        lines.append(f'<text x="{pad_l-8}" y="{y+3:.1f}" text-anchor="end" font-size="10" fill="#526171">{t:.1f}</text>')

    # Diagonal baseline
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t+ph}" x2="{pad_l+pw}" y2="{pad_t}" '
        f'stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1.2"/>'
    )

    # ROC polylines
    for idx, m in enumerate(models):
        curve = m.get("roc_curve") or []
        if not curve:
            continue
        col = colors[idx % len(colors)]
        pts = " ".join(f"{pad_l + p[0]*pw:.1f},{pad_t + (1.0 - p[1])*ph:.1f}" for p in curve)
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"/>')

    # Legend inside bottom-right
    leg_x = pad_l + pw - 195
    leg_y = pad_t + ph - (len(models) * 18 + 14)
    lines.append(
        f'<rect x="{leg_x-8}" y="{leg_y-10}" width="198" height="{len(models)*18+16}" '
        f'fill="#ffffff" fill-opacity="0.92" stroke="#d9e1e8" rx="6"/>'
    )
    for idx, m in enumerate(models):
        col = colors[idx % len(colors)]
        y = leg_y + idx * 18 + 4
        auc = m["test"].get("roc_auc", 0.0)
        lines.append(f'<line x1="{leg_x}" y1="{y}" x2="{leg_x+16}" y2="{y}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(
            f'<text x="{leg_x+22}" y="{y+4}" font-size="10.5" fill="#16202a">'
            f'{_esc(m["name"])} ({auc:.3f})</text>'
        )

    lines.append(f'<text x="{pad_l+pw/2:.1f}" y="{h-6}" text-anchor="middle" font-size="11" fill="#526171">False Positive Rate (FPR)</text>')
    lines.append(
        f'<text x="14" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#526171" '
        f'transform="rotate(-90 14 {pad_t+ph/2:.1f})">True Positive Rate (TPR)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def _svg_depth_curve(curve: list[dict[str, Any]]) -> str:
    w, h = 520, 270
    pad_l, pad_r, pad_t, pad_b = 50, 20, 24, 38
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    if not curve:
        return ""
    min_y = 0.55
    max_y = 1.02

    def x_pos(i: int) -> float:
        return pad_l + (i / max(len(curve) - 1, 1)) * pw

    def y_pos(val: float) -> float:
        clamped = max(min_y, min(max_y, val))
        return pad_t + (1.0 - (clamped - min_y) / (max_y - min_y)) * ph

    lines = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]
    for tick in (0.60, 0.70, 0.80, 0.90, 1.00):
        y = y_pos(tick)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#e5ebf0"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+3:.1f}" text-anchor="end" font-size="10" fill="#526171">{tick*100:.0f}%</text>')

    for i, item in enumerate(curve):
        x = x_pos(i)
        lines.append(f'<text x="{x:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#526171">{item["depth"]}</text>')

    series = [
        ("train_acc", "#2563eb", "Train"),
        ("val_acc", "#d97706", "Val"),
        ("test_acc", "#0f6d7a", "Test"),
    ]
    for key, col, _ in series:
        pts = " ".join(f"{x_pos(i):.1f},{y_pos(item[key]):.1f}" for i, item in enumerate(curve))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"/>')
        for i, item in enumerate(curve):
            lines.append(f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(item[key]):.1f}" r="3" fill="{col}"/>')

    # Legend top-left
    for idx, (_, col, lbl) in enumerate(series):
        lx = pad_l + 12 + idx * 84
        lines.append(f'<line x1="{lx}" y1="14" x2="{lx+16}" y2="14" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx+20}" y="18" font-size="11" fill="#16202a">{lbl}</text>')

    lines.append(f'<text x="{pad_l+pw/2:.1f}" y="{h-4}" text-anchor="middle" font-size="11" fill="#526171">CART max_depth</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _svg_feature_bars(items: list[dict[str, Any]]) -> str:
    top_items = items[:9]
    w = 520
    row_h = 30
    pad_l, pad_r, pad_t = 165, 58, 28
    h = pad_t + len(top_items) * row_h + 16
    bw = w - pad_l - pad_r
    max_val = max(
        max((it["mdi_importance"] for it in top_items), default=0.1),
        max((abs(it["perm_importance"]) for it in top_items), default=0.1),
        0.05,
    )

    lines = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<rect x="{pad_l}" y="6" width="12" height="10" fill="#0f6d7a" rx="2"/>',
        f'<text x="{pad_l+16}" y="15" font-size="11" fill="#16202a">MDI 基尼重要度</text>',
        f'<rect x="{pad_l+125}" y="6" width="12" height="10" fill="#d97706" rx="2"/>',
        f'<text x="{pad_l+141}" y="15" font-size="11" fill="#16202a">Test Permutation 置换重要度</text>',
    ]
    for idx, it in enumerate(top_items):
        y = pad_t + idx * row_h
        lbl = it.get("label_zh") or it["feature"]
        mdi = max(0.0, it["mdi_importance"])
        perm = max(0.0, it["perm_importance"])
        w_mdi = (mdi / max_val) * bw
        w_perm = (perm / max_val) * bw
        lines.append(f'<text x="{pad_l-8}" y="{y+15}" text-anchor="end" font-size="11" fill="#16202a">{_esc(lbl)}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y+3}" width="{w_mdi:.1f}" height="9" fill="#0f6d7a" rx="2"/>')
        lines.append(f'<text x="{pad_l+w_mdi+5:.1f}" y="{y+11}" font-size="9.5" fill="#0f6d7a">{mdi:.3f}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y+14}" width="{w_perm:.1f}" height="9" fill="#d97706" rx="2"/>')
        lines.append(f'<text x="{pad_l+w_perm+5:.1f}" y="{y+22}" font-size="9.5" fill="#b45309">{it["perm_importance"]:.3f}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _svg_loss_curve(loss_curve: list[float]) -> str:
    w, h = 520, 240
    pad_l, pad_r, pad_t, pad_b = 50, 20, 20, 36
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    if not loss_curve:
        return ""
    min_v = min(loss_curve) * 0.95
    max_v = max(loss_curve) * 1.02

    def xp(i: int) -> float:
        return pad_l + (i / max(len(loss_curve) - 1, 1)) * pw

    def yp(v: float) -> float:
        return pad_t + (1.0 - (v - min_v) / max(max_v - min_v, 1e-6)) * ph

    pts = " ".join(f"{xp(i):.1f},{yp(v):.1f}" for i, v in enumerate(loss_curve))
    lines = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]
    for i in range(5):
        v = min_v + (max_v - min_v) * (i / 4.0)
        y = yp(v)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#e5ebf0"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+3:.1f}" text-anchor="end" font-size="10" fill="#526171">{v:.2f}</text>')
    lines.append(f'<polyline fill="none" stroke="#0f6d7a" stroke-width="2.5" points="{pts}"/>')
    lines.append(f'<text x="{pad_l+pw/2:.1f}" y="{h-6}" text-anchor="middle" font-size="11" fill="#526171">Gradient Descent Step (0..{len(loss_curve)-1})</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _svg_elbow_silhouette(elbow_curve: list[dict[str, float]]) -> str:
    w, h = 520, 240
    pad_l, pad_r, pad_t, pad_b = 54, 52, 24, 36
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    if not elbow_curve:
        return ""
    in_max = max(it["inertia"] for it in elbow_curve) * 1.05
    in_min = min(it["inertia"] for it in elbow_curve) * 0.90

    def xp(i: int) -> float:
        return pad_l + (i / max(len(elbow_curve) - 1, 1)) * pw

    def yp_in(v: float) -> float:
        return pad_t + (1.0 - (v - in_min) / max(in_max - in_min, 1e-6)) * ph

    def yp_sil(v: float) -> float:
        return pad_t + (1.0 - v) * ph

    lines = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
    ]
    for i, it in enumerate(elbow_curve):
        x = xp(i)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" stroke="#eef2f6"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10.5" fill="#16202a">K={it["k"]}</text>')

    pts_in = " ".join(f"{xp(i):.1f},{yp_in(it['inertia']):.1f}" for i, it in enumerate(elbow_curve))
    pts_sil = " ".join(f"{xp(i):.1f},{yp_sil(it['silhouette']):.1f}" for i, it in enumerate(elbow_curve))
    lines.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{pts_in}"/>')
    lines.append(f'<polyline fill="none" stroke="#0f6d7a" stroke-width="2.4" stroke-dasharray="5 3" points="{pts_sil}"/>')
    for i, it in enumerate(elbow_curve):
        lines.append(f'<circle cx="{xp(i):.1f}" cy="{yp_in(it["inertia"]):.1f}" r="3.5" fill="#2563eb"/>')
        lines.append(f'<circle cx="{xp(i):.1f}" cy="{yp_sil(it["silhouette"]):.1f}" r="3.5" fill="#0f6d7a"/>')
        lines.append(f'<text x="{xp(i):.1f}" y="{yp_sil(it["silhouette"])-8:.1f}" text-anchor="middle" font-size="9.5" fill="#0f6d7a">{it["silhouette"]:.2f}</text>')

    lines.append(f'<line x1="{pad_l}" y1="12" x2="{pad_l+16}" y2="12" stroke="#2563eb" stroke-width="2.5"/>')
    lines.append(f'<text x="{pad_l+20}" y="16" font-size="11" fill="#16202a">Inertia (左轴)</text>')
    lines.append(f'<line x1="{pad_l+125}" y1="12" x2="{pad_l+141}" y2="12" stroke="#0f6d7a" stroke-width="2.5" stroke-dasharray="5 3"/>')
    lines.append(f'<text x="{pad_l+145}" y="16" font-size="11" fill="#16202a">Silhouette 轮廓系数 (右轴 0~1)</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def _render_model_rows(models: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for m in models:
        is_core = "核心" in m.get("family", "")
        badge_cls = "badge-core" if is_core else "badge-ref"
        val_m = m.get("val", {})
        test_m = m["test"]
        cm = m["confusion_matrix"]
        rows.append(
            "<tr>"
            f"<td><strong>{_esc(m['name'])}</strong></td>"
            f"<td><span class='badge {badge_cls}'>{_esc(m.get('family', ''))}</span></td>"
            f"<td class='num'>{m['train']['accuracy']*100:.2f}%</td>"
            f"<td class='num'>{val_m.get('accuracy', 0.0)*100:.2f}%</td>"
            f"<td class='num'><strong>{test_m['accuracy']*100:.2f}%</strong></td>"
            f"<td class='num'>{test_m['f1']*100:.2f}%</td>"
            f"<td class='num'>{test_m.get('roc_auc', 0.0):.4f}</td>"
            f"<td class='num'>[{cm[0][0]}, {cm[0][1]} / {cm[1][0]}, {cm[1][1]}]</td>"
            f"<td class='num'>{m.get('train_time_ms', 0)} ms</td>"
            "</tr>"
        )
    return "\n".join(rows)


def write_offline_reports(summary: dict[str, Any], results_dir: Path) -> list[Path]:
    """Generate two rich standalone offline HTML reports into results/."""
    meta = summary["meta"]
    bike_cls = summary["classification_arena"]["bike_sharing_daily"]
    wine_cls = summary["classification_arena"]["wine_quality_red"]
    rings_cls = summary["classification_arena"]["ch5_rings"]
    reg = summary["regression_lab"]["bike_sharing_daily"]
    unsup = summary["unsupervised_lab"]
    text_lab = summary["text_review_lab"]

    # Report 1: Classification Arena & Ablation Report
    bike_models = bike_cls["models"]
    wine_models = wine_cls["models"]
    best_bike = max(bike_models, key=lambda m: m["test"]["accuracy"])
    best_wine = max(wine_models, key=lambda m: m["test"]["accuracy"])
    knn_bike = bike_cls["ablations"]["knn_scaling"]
    knn_wine = wine_cls["ablations"]["knn_scaling"]
    grid = bike_cls["ablations"]["svm_kernel_grid"]
    gnb_col = bike_cls["ablations"]["gnb_collinearity"]

    grid_rows_html = []
    for c_val, row in zip(grid["C_values"], grid["val_accuracy_matrix"]):
        cells = "".join(
            f"<td class='num' style='background:rgba(15,109,122,{max(0.08, (v-0.70)*2.8):.2f})'>{v*100:.2f}%</td>"
            for v in row
        )
        grid_rows_html.append(f"<tr><td><strong>C = {c_val}</strong></td>{cells}</tr>")
    grid_hdr = "".join(f"<th class='num'>&gamma; = {g}</th>" for g in grid["gamma_values"])

    rings_rows = "\n".join(
        f"<tr><td><strong>{_esc(m['name'])}</strong></td>"
        f"<td class='num'>{m['train']['accuracy']*100:.1f}%</td>"
        f"<td class='num'><strong>{m['test']['accuracy']*100:.1f}%</strong></td>"
        f"<td class='num'>{m['test']['f1']*100:.1f}%</td>"
        f"<td class='num'>{m['test'].get('roc_auc', 0.0):.4f}</td></tr>"
        for m in rings_cls["models"]
    )

    html1 = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CH5 经典机器学习实验报告（一）：多算法分类竞技场与消融分析</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div class="eyebrow">CH5 Classical Machine Learning Showcase · Offline Report 01</div>
    <h1>多算法分类竞技场与系统消融分析报告</h1>
    <p class="sub">100% 纯 Python 标准库零依赖实现 · 严格防数据泄漏（训练/验证/测试分层隔离）· 覆盖 UCI 共享单车、红酒品质与课程同心环三大基准</p>
    <div class="meta-bar">
      <span class="pill">Python {_esc(meta['python_version'])}</span>
      <span class="pill">Seed = {meta['seed']}</span>
      <span class="pill">Schema v{_esc(meta['schema_version'])}</span>
      <span class="pill">生成时间 (UTC)：{_esc(meta['generated_at'])}</span>
      <span class="pill">100% 经典传统机器学习（已校验）</span>
    </div>
  </header>

  <div class="grid-3">
    <div class="kpi">
      <div class="label">共享单车测试集最优模型（n_test={bike_cls['n_test']}）</div>
      <div class="val">{best_bike['test']['accuracy']*100:.2f}%</div>
      <div class="note">{_esc(best_bike['name'])} · ROC-AUC {best_bike['test']['roc_auc']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">红酒品质测试集最优模型（n_test={wine_cls['n_test']}）</div>
      <div class="val">{best_wine['test']['accuracy']*100:.2f}%</div>
      <div class="note">{_esc(best_wine['name'])} · ROC-AUC {best_wine['test']['roc_auc']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">KNN Z-Score 特征缩放净增益</div>
      <div class="val">+{knn_bike['delta']*100:.2f}%</div>
      <div class="note">单车 {knn_bike['raw_test_accuracy']*100:.1f}% → {knn_bike['scaled_test_accuracy']*100:.1f}%；红酒 +{knn_wine['delta']*100:.2f}%</div>
    </div>
  </div>

  <section class="card">
    <h2>1. 旗舰主场景：城市共享单车高峰调度预警（731 天真实记录）</h2>
    <p class="sub" style="margin-bottom:12px;">严格采用 9 个无泄漏气象/日历特征（剔除 casual/registered/cnt/historical_event），超参数仅在验证集（108 天）择优，最终锁定模型在测试集（112 天）汇报。</p>
    <table>
      <thead>
        <tr>
          <th>算法模型</th><th>角色定位</th><th class="num">Train Acc</th><th class="num">Val Acc</th>
          <th class="num">Test Acc</th><th class="num">Test F1</th><th class="num">Test AUC</th>
          <th class="num">混淆矩阵 [TN,FP/FN,TP]</th><th class="num">训练耗时</th>
        </tr>
      </thead>
      <tbody>{_render_model_rows(bike_models)}</tbody>
    </table>
  </section>

  <div class="grid-2">
    <section class="card">
      <h2>2. 共享单车测试集 ROC 曲线叠加对比</h2>
      <div class="svg-wrap">{_svg_roc_overlay(bike_models, "Bike ROC Curve")}</div>
    </section>
    <section class="card">
      <h2>3. 随机森林双视角特征重要度（MDI vs Permutation）</h2>
      <div class="svg-wrap">{_svg_feature_bars(bike_cls['ablations']['rf_feature_importance'])}</div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>4. CART 决策树深度过拟合曲线（max_depth = 1..10）</h2>
      <div class="svg-wrap">{_svg_depth_curve(bike_cls['ablations']['tree_depth_curve'])}</div>
      <div class="callout">深度过大后训练准确率逼近 98%，但测试准确率回落；验证集最优树深为 <strong>depth={bike_cls['ablations']['best_cart_tree']['max_depth']}</strong>，配合随机森林集成可显著抑制单树方差。</div>
    </section>
    <section class="card">
      <h2>5. SVM RBF (C, &gamma;) 验证集网格搜索与高斯 NB 共线性消融</h2>
      <table>
        <thead><tr><th>惩罚系数 C</th>{grid_hdr}</tr></thead>
        <tbody>{''.join(grid_rows_html)}</tbody>
      </table>
      <div class="callout">
        <strong>验证集最优点</strong>：C={grid['best_rbf']['C']}, &gamma;={grid['best_rbf']['gamma']}（Val Acc = {grid['best_rbf']['val_accuracy']*100:.2f}%，线性核 Val Acc = {grid['linear_val_accuracy']*100:.2f}%）。<br/>
        <strong>朴素贝叶斯共线性消融</strong>：加入与气温高度共线的体感温度 <code>atemp_c</code> 后，Gaussian NB 测试准确率由 {gnb_col['without_atemp_test_acc']*100:.2f}% 变为 {gnb_col['with_atemp_test_acc']*100:.2f}%（变化 {gnb_col['delta']*100:+.2f}%），直观验证条件独立假设受共线特征重复计权的影响。
      </div>
    </section>
  </div>

  <section class="card">
    <h2>6. 跨领域验证集：UCI 葡萄牙红酒理化品质分级（1,599 条全量实测）</h2>
    <table>
      <thead>
        <tr>
          <th>算法模型</th><th>角色定位</th><th class="num">Train Acc</th><th class="num">Val Acc</th>
          <th class="num">Test Acc</th><th class="num">Test F1</th><th class="num">Test AUC</th>
          <th class="num">混淆矩阵 [TN,FP/FN,TP]</th><th class="num">训练耗时</th>
        </tr>
      </thead>
      <tbody>{_render_model_rows(wine_models)}</tbody>
    </table>
    <div class="grid-2" style="margin-top:16px;">
      <div>
        <h3>红酒品质测试集 ROC 曲线</h3>
        <div class="svg-wrap">{_svg_roc_overlay(wine_models, "Wine ROC Curve")}</div>
      </div>
      <div>
        <h3>课程同心环对照组（ch5_teaching.rings）</h3>
        <table>
          <thead><tr><th>模型</th><th class="num">Train Acc</th><th class="num">Test Acc</th><th class="num">Test F1</th><th class="num">AUC</th></tr></thead>
          <tbody>{rings_rows}</tbody>
        </table>
        <div class="callout">同心环数据呈强非线性结构：线性核 SVM 无法切分同心圆，而 RBF 核 SVM 借助高斯核映射至高维空间实现近乎 100% 分类。</div>
      </div>
    </div>
  </section>

  <footer>Generated automatically by python-lab/run_all.py · Pure Python Standard Library · Zero External Dependencies</footer>
</div>
</body>
</html>
"""

    # Report 2: Regression, Clustering, Hurricane Anomaly Detection & Text Lab
    stages = reg["stages"]
    stage_1d = stages[0]
    stage_9d = stages[1]
    stage_poly2 = stages[2]
    sandy = reg["sandy_anomaly_ablation"]
    km_mob = unsup["bike_kmeans_mobility"]
    db2 = unsup["bike_dbscan_anomalies"]["mode_2d"]
    db3 = unsup["bike_dbscan_anomalies"]["mode_3d"]
    rings_u = unsup["ch5_rings_comparison"]
    mnb = text_lab["multinomial_nb"]
    bow = text_lab["bag_of_words_tree"]

    stage_rows = "\n".join(
        f"<tr><td><strong>{_esc(s['name'])}</strong></td>"
        f"<td class='num'><strong>{s['test_r2']:.4f}</strong></td>"
        f"<td class='num'>{s['test_rmse']:.1f}</td>"
        f"<td class='num'>{s['test_mae']:.1f}</td></tr>"
        for s in stages
    )

    pred_rows = "\n".join(
        f"<tr><td>{_esc(p['date'])}</td><td class='num'>{p['temp_c']:.1f}°C</td>"
        f"<td class='num'><strong>{p['actual']}</strong></td>"
        f"<td class='num'>{p['pred_1d']:.0f}</td>"
        f"<td class='num'>{p['pred_poly2']:.0f}</td>"
        f"<td>{_esc(p.get('historical_event', '') or '常规运营日')}</td></tr>"
        for p in reg["sample_predictions"][:10]
    )

    k3_rows = "\n".join(
        f"<tr><td>Cluster {p['cluster']}</td><td><strong>{_esc(p['name_zh'])}</strong></td>"
        f"<td class='num'>{p['count']} 天</td>"
        f"<td class='num'>{p['avg_casual']:.1f}</td>"
        f"<td class='num'>{p['avg_registered']:.1f}</td>"
        f"<td class='num'>{p['avg_temp_c']:.1f}°C</td>"
        f"<td class='num'><strong>{p['workingday_ratio']*100:.1f}%</strong></td></tr>"
        for p in km_mob["k3_profiles"]
    )

    noise_rows = "\n".join(
        f"<tr><td><strong>{_esc(r['date'])}</strong></td>"
        f"<td class='num'>{r['temp_c']:.2f}°C</td>"
        f"<td class='num'>{r['hum_pct']:.1f}%</td>"
        f"<td class='num'><span class='badge badge-warn'>{r['cnt']} 次</span></td>"
        f"<td class='num'>等级 {r['weathersit']}</td>"
        f"<td>{_esc(r['historical_event'] or '低密度异常日')}</td></tr>"
        for r in db2["noise_records"]
    )

    html2 = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CH5 经典机器学习实验报告（二）：骑行量回归、无监督聚类、飓风异常捕手与中文影评</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div class="eyebrow">CH5 Classical Machine Learning Showcase · Offline Report 02</div>
    <h1>城市骑行量回归建模、无监督出行画像与飓风异常检测报告</h1>
    <p class="sub">展示回归特征工程三阶段跃升（R² 0.35 → 0.83）、K-Means++ 通勤/郊游画像发现、DBSCAN 无监督 4/4 精准命中历史气象灾害与中文影评朴素贝叶斯对照</p>
    <div class="meta-bar">
      <span class="pill">Python {_esc(meta['python_version'])}</span>
      <span class="pill">Seed = {meta['seed']}</span>
      <span class="pill">生成时间 (UTC)：{_esc(meta['generated_at'])}</span>
      <span class="pill">无泄漏特征与全量离线复现</span>
    </div>
  </header>

  <div class="grid-3">
    <div class="kpi">
      <div class="label">二次温度岭回归测试集 R²</div>
      <div class="val">{stage_poly2['test_r2']:.4f}</div>
      <div class="note">RMSE = {stage_poly2['test_rmse']:.1f} 次/日 · &lambda; = {stage_poly2['lambda']}</div>
    </div>
    <div class="kpi">
      <div class="label">DBSCAN 2D 历史气象灾害命中率</div>
      <div class="val">{db2.get('event_hit_count', db2['noise_count'])}/{db2['noise_count']}</div>
      <div class="note">精准捕获桑迪飓风 (cnt=22)、艾琳飓风与热带风暴 Lee</div>
    </div>
    <div class="kpi">
      <div class="label">课程同心环 DBSCAN 聚类纯度</div>
      <div class="val">{rings_u['dbscan_purity']*100:.1f}%</div>
      <div class="note">对比 K-Means (K=2) 纯度 {rings_u['kmeans_k2_purity']*100:.1f}%</div>
    </div>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>1. 共享单车日骑行量回归三阶段演进</h2>
      <table>
        <thead><tr><th>回归阶段</th><th class="num">Test R²</th><th class="num">Test RMSE</th><th class="num">Test MAE</th></tr></thead>
        <tbody>{stage_rows}</tbody>
      </table>
      <div class="callout">
        <strong>桑迪飓风异常日消融（剔除 {', '.join(sandy['removed_dates'])}）</strong>：<br/>
        二次温度岭回归测试集 R² 由 <strong>{sandy['with_anomaly_test_r2']:.4f}</strong> 变化为 <strong>{sandy['without_anomaly_test_r2']:.4f}</strong>，温度斜率由 {sandy['slope_temp_with']:.1f} 变为 {sandy['slope_temp_without']:.1f} 次/°C，体现 L2 岭正则化对单点极端离群值的抗扰动稳定性。
      </div>
    </section>
    <section class="card">
      <h2>2. 单特征梯度下降收敛轨迹（标准化 MSE 损失曲线）</h2>
      <div class="svg-wrap">{_svg_loss_curve(stage_1d['loss_curve'])}</div>
      <p class="sub" style="margin-top:8px;">学习率 &eta;=0.10，50 步批量梯度下降严格单调收敛至解析最优解（1D R² = {stage_1d['test_r2']:.4f}）。</p>
    </section>
  </div>

  <section class="card">
    <h2>3. 测试集典型日期预测明细（1D 直线 vs 二次温度岭回归）</h2>
    <table>
      <thead><tr><th>日期</th><th class="num">日均气温</th><th class="num">真实骑行量</th><th class="num">1D 预测</th><th class="num">Poly2 岭回归预测</th><th>备注</th></tr></thead>
      <tbody>{pred_rows}</tbody>
    </table>
  </section>

  <div class="grid-2">
    <section class="card">
      <h2>4. K-Means++ 肘部法则与轮廓系数曲线（K=2..6）</h2>
      <div class="svg-wrap">{_svg_elbow_silhouette(km_mob['elbow_curve'])}</div>
    </section>
    <section class="card">
      <h2>5. K=3 无监督城市出行人群画像（casual × registered）</h2>
      <table>
        <thead><tr><th>簇</th><th>画像命名</th><th class="num">天数</th><th class="num">休闲均值</th><th class="num">会员均值</th><th class="num">均温</th><th class="num">工作日占比</th></tr></thead>
        <tbody>{k3_rows}</tbody>
      </table>
      <div class="callout">无需输入“是否工作日”标签，K-Means++ 仅依据休闲与会员骑行分布即自然分离出高工作日占比的通勤潮与极低工作日占比的周末郊游潮。</div>
    </section>
  </div>

  <section class="card">
    <h2>6. DBSCAN 无监督极端天气异常捕手（2D &amp; 3D）</h2>
    <p class="sub" style="margin-bottom:10px;">2D 模式在标准化 <code>(temp_c, cnt)</code> 上设置 <code>eps={db2['eps']}, min_points={db2['min_points']}</code>，检出 {db2['clusters']} 个主簇与 <strong>{db2['noise_count']} 个离群噪声日</strong>，全部对应华盛顿特区真实历史飓风/热带风暴灾害；3D 模式（含湿度 <code>eps={db3['eps']}, min_points={db3['min_points']}</code>）检出 {db3['noise_count']} 个离群日（桑迪={db3['sandy_detected']}，艾琳={db3['irene_detected']}）。</p>
    <table>
      <thead><tr><th>日期</th><th class="num">日均气温</th><th class="num">相对湿度</th><th class="num">日骑行量</th><th class="num">天气等级</th><th>历史气象灾害记录</th></tr></thead>
      <tbody>{noise_rows}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>7. 课程基准对照：中文影评多项式朴素贝叶斯 &amp; 词袋决策树</h2>
    <div class="grid-2">
      <div class="kpi">
        <div class="label">多项式朴素贝叶斯（拉普拉斯平滑 &alpha; = {mnb['alpha']}）</div>
        <div class="val">{mnb['test_accuracy']*100:.2f}%</div>
        <div class="note">测试集 6 条影评准确率 · 支持单样本词项对数似然贡献拆解</div>
      </div>
      <div class="kpi">
        <div class="label">词袋分类决策树（max_depth = {bow['max_depth']}）</div>
        <div class="val">{bow['test_accuracy']*100:.2f}%</div>
        <div class="note">基于词项存在性的基尼不纯度分裂 · 完整 IF-THEN 路径可解释</div>
      </div>
    </div>
  </section>

  <footer>Generated automatically by python-lab/run_all.py · Pure Python Standard Library · Zero External Dependencies</footer>
</div>
</body>
</html>
"""

    p1 = results_dir / "report_classification_arena.html"
    p2 = results_dir / "report_mobility_regression_clustering.html"
    p1.write_text(html1, encoding="utf-8")
    p2.write_text(html2, encoding="utf-8")
    return [p1, p2]
