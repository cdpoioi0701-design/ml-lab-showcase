/*
 * High-DPI Canvas Visualization Kernel (Editorial Light Academic Lab)
 * Colorblind-safe Okabe-Ito-inspired scientific palette, crisp Retina scaling,
 * Marching-Squares decision contours, Voronoi territories, epsilon-neighborhoods.
 */
(function (root) {
  'use strict';

  const PALETTE = {
    bg: '#FFFFFF',
    plotBg: '#FAFBFD',
    grid: '#E6EAF2',
    axis: '#94A3B8',
    ink: '#0F172A',
    inkSoft: '#475569',
    inkMuted: '#64748B',
    teal: '#0D9488',
    tealDark: '#0F766E',
    tealSoft: 'rgba(13, 148, 136, 0.16)',
    cobalt: '#2563EB',
    cobaltDark: '#1D4ED8',
    cobaltSoft: 'rgba(37, 99, 235, 0.16)',
    amber: '#D97706',
    amberDark: '#B45309',
    amberSoft: 'rgba(217, 119, 6, 0.18)',
    crimson: '#E11D48',
    crimsonDark: '#BE123C',
    crimsonSoft: 'rgba(225, 29, 72, 0.16)',
    indigo: '#4F46E5',
    violet: '#7C3AED',
    emerald: '#059669',
    slate: '#64748B'
  };

  const MODEL_COLORS = {
    svm_rbf: '#0D9488',
    random_forest: '#2563EB',
    svm_linear: '#4F46E5',
    cart_tree: '#D97706',
    knn_scaled: '#7C3AED',
    gaussian_nb: '#E11D48'
  };

  const CLUSTER_COLORS = [
    { stroke: '#0D9488', fill: 'rgba(13, 148, 136, 0.78)', tint: 'rgba(13, 148, 136, 0.13)' },
    { stroke: '#2563EB', fill: 'rgba(37, 99, 235, 0.78)', tint: 'rgba(37, 99, 235, 0.13)' },
    { stroke: '#D97706', fill: 'rgba(217, 119, 6, 0.80)', tint: 'rgba(217, 119, 6, 0.14)' },
    { stroke: '#7C3AED', fill: 'rgba(124, 58, 237, 0.78)', tint: 'rgba(124, 58, 237, 0.13)' },
    { stroke: '#059669', fill: 'rgba(5, 150, 105, 0.78)', tint: 'rgba(5, 150, 105, 0.13)' },
    { stroke: '#E11D48', fill: 'rgba(225, 29, 72, 0.78)', tint: 'rgba(225, 29, 72, 0.13)' }
  ];

  const FONT_SANS = '"Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif';
  const FONT_MONO = '"JetBrains Mono", "Cascadia Code", Consolas, monospace';

  function setupCanvas(canvas, fallbackW, fallbackH) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(220, Math.round(rect.width || fallbackW || 560));
    const h = Math.max(160, Math.round(rect.height || fallbackH || 340));
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const needResize = canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr);
    if (needResize) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h, dpr };
  }

  function niceTicks(minV, maxV, count) {
    const span = maxV - minV;
    if (!Number.isFinite(span) || span <= 1e-12) return [minV];
    const rough = span / Math.max(2, count || 5);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
    const norm = rough / pow10;
    let step = pow10;
    if (norm >= 5) step = 5 * pow10;
    else if (norm >= 2) step = 2 * pow10;
    const start = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let v = start; v <= maxV + step * 1e-6; v += step) {
      ticks.push(Math.abs(v) < 1e-10 ? 0 : Number(v.toFixed(6)));
      if (ticks.length > 16) break;
    }
    return ticks;
  }

  function formatTick(v) {
    const av = Math.abs(v);
    if (av >= 1000) return Math.round(v).toLocaleString('en-US');
    if (av >= 10 || Number.isInteger(v)) return String(Number(v.toFixed(1)));
    return Number(v.toFixed(2)).toString();
  }

  function drawAxes(ctx, box, xMin, xMax, yMin, yMax, xLabel, yLabel, xTicksCount, yTicksCount, explicitXTicks) {
    const { x, y, w, h } = box;
    ctx.fillStyle = PALETTE.plotBg;
    ctx.fillRect(x, y, w, h);

    const xTicks = Array.isArray(explicitXTicks) ? explicitXTicks : niceTicks(xMin, xMax, xTicksCount || 5);
    const yTicks = niceTicks(yMin, yMax, yTicksCount || 5);

    const mapX = (vx) => x + ((vx - xMin) / (xMax - xMin || 1)) * w;
    const mapY = (vy) => y + h - ((vy - yMin) / (yMax - yMin || 1)) * h;

    ctx.strokeStyle = PALETTE.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    xTicks.forEach((t) => {
      const px = Math.round(mapX(t)) + 0.5;
      if (px >= x && px <= x + w) { ctx.moveTo(px, y); ctx.lineTo(px, y + h); }
    });
    yTicks.forEach((t) => {
      const py = Math.round(mapY(t)) + 0.5;
      if (py >= y && py <= y + h) { ctx.moveTo(x, py); ctx.lineTo(x + w, py); }
    });
    ctx.stroke();

    // Crisp outer plot frame
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    // Tick labels
    ctx.fillStyle = PALETTE.inkMuted;
    ctx.font = `10.5px ${FONT_MONO}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    xTicks.forEach((t) => {
      const px = mapX(t);
      if (px >= x - 2 && px <= x + w + 2) {
        ctx.fillText(formatTick(t), px, y + h + 5);
      }
    });

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    yTicks.forEach((t) => {
      const py = mapY(t);
      if (py >= y - 2 && py <= y + h + 2) {
        ctx.fillText(formatTick(t), x - 7, py);
      }
    });

    // Axis titles
    ctx.fillStyle = PALETTE.inkSoft;
    ctx.font = `600 11px ${FONT_SANS}`;
    if (xLabel) {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(xLabel, x + w * 0.5, y + h + 32);
    }
    if (yLabel) {
      ctx.save();
      ctx.translate(9, y + h * 0.5);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
    }

    return { mapX, mapY };
  }

  /* Marching Squares single contour extractor on grid [rows][cols] */
  function drawContourLines(ctx, grid, rows, cols, threshold, box, style, lineWidth, dashed) {
    const cellW = box.w / (cols - 1);
    const cellH = box.h / (rows - 1);

    ctx.save();
    ctx.strokeStyle = style || PALETTE.ink;
    ctx.lineWidth = lineWidth || 2;
    if (dashed) ctx.setLineDash(dashed);
    ctx.beginPath();

    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const vTL = grid[r * cols + c] - threshold;
        const vTR = grid[r * cols + (c + 1)] - threshold;
        const vBR = grid[(r + 1) * cols + (c + 1)] - threshold;
        const vBL = grid[(r + 1) * cols + c] - threshold;

        const pts = [];
        const x0 = box.x + c * cellW;
        const x1 = x0 + cellW;
        const y0 = box.y + r * cellH;
        const y1 = y0 + cellH;

        if ((vTL >= 0) !== (vTR >= 0)) {
          const t = vTL / (vTL - vTR || 1e-12);
          pts.push([x0 + t * cellW, y0]);
        }
        if ((vTR >= 0) !== (vBR >= 0)) {
          const t = vTR / (vTR - vBR || 1e-12);
          pts.push([x1, y0 + t * cellH]);
        }
        if ((vBR >= 0) !== (vBL >= 0)) {
          const t = vBL / (vBL - vBR || 1e-12);
          pts.push([x0 + t * cellW, y1]);
        }
        if ((vBL >= 0) !== (vTL >= 0)) {
          const t = vTL / (vTL - vBL || 1e-12);
          pts.push([x0, y0 + t * cellH]);
        }

        if (pts.length >= 2) {
          ctx.moveTo(pts[0][0], pts[0][1]);
          ctx.lineTo(pts[1][0], pts[1][1]);
          if (pts.length === 4) {
            ctx.moveTo(pts[2][0], pts[2][1]);
            ctx.lineTo(pts[3][0], pts[3][1]);
          }
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawDiamond(ctx, cx, cy, r) {
    ctx.beginPath();
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r, cy);
    ctx.lineTo(cx, cy + r);
    ctx.lineTo(cx - r, cy);
    ctx.closePath();
  }

  /* ==================== Tab 1: ROC Curves Overlay ==================== */
  function drawROCChart(canvas, models, selectedId) {
    const { ctx, w, h } = setupCanvas(canvas, 390, 270);
    const box = { x: 56, y: 12, w: w - 68, h: h - 48 };
    const { mapX, mapY } = drawAxes(ctx, box, 0, 1, 0, 1, '假正率 (FPR)', '真正率 (TPR)', 5, 5);

    // Random classifier diagonal
    ctx.save();
    ctx.strokeStyle = '#94A3B8';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(mapX(0), mapY(0));
    ctx.lineTo(mapX(1), mapY(1));
    ctx.stroke();
    ctx.restore();

    const ordered = (models || []).slice().sort((a, b) => (a.id === selectedId ? 1 : b.id === selectedId ? -1 : 0));

    ordered.forEach((m) => {
      const curve = m.roc_curve && m.roc_curve.length >= 2 ? m.roc_curve : [[0, 0], [1, 1]];
      const color = MODEL_COLORS[m.id] || PALETTE.teal;
      const isSel = m.id === selectedId;

      if (isSel) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(mapX(0), mapY(0));
        curve.forEach(([fpr, tpr]) => ctx.lineTo(mapX(fpr), mapY(tpr)));
        ctx.lineTo(mapX(1), mapY(0));
        ctx.closePath();
        ctx.fillStyle = 'rgba(13, 148, 136, 0.10)';
        ctx.fill();
        ctx.restore();
      }

      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = isSel ? 1.0 : 0.58;
      ctx.lineWidth = isSel ? 2.8 : 1.6;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      curve.forEach(([fpr, tpr], idx) => {
        const px = mapX(fpr);
        const py = mapY(tpr);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    });

    // Crisp compact floating legend card inside bottom-right empty area (zero overlap)
    const SHORT_NAMES = {
      svm_rbf: 'SVM (RBF)',
      svm_linear: 'SVM (线性)',
      random_forest: '随机森林',
      cart_tree: 'CART 树',
      knn_scaled: 'KNN 近邻',
      gaussian_nb: '高斯 NB'
    };
    const legRows = (models || []).slice(0, 6);
    const rowH = 15.5;
    const legW = Math.min(146, box.w * 0.60);
    const legH = legRows.length * rowH + 10;
    const lx = box.x + box.w - legW - 7;
    const ly = box.y + box.h - legH - 7;

    ctx.save();
    drawRoundedRect(ctx, lx, ly, legW, legH, 6);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.fill();
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    ctx.stroke();

    legRows.forEach((m, i) => {
      const ry = ly + 9 + i * rowH;
      const color = MODEL_COLORS[m.id] || PALETTE.teal;
      const isSel = m.id === selectedId;
      ctx.fillStyle = color;
      ctx.fillRect(lx + 7, ry - 1.5, 11, isSel ? 3.2 : 2.2);

      const shortName = SHORT_NAMES[m.id] || (m.name || m.id).slice(0, 8);
      const aucVal = m.test && Number.isFinite(m.test.roc_auc) ? m.test.roc_auc.toFixed(3) : '--';
      ctx.fillStyle = isSel ? PALETTE.ink : PALETTE.inkSoft;
      ctx.font = `${isSel ? '700' : '500'} 10px ${FONT_SANS}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(shortName, lx + 22, ry);

      ctx.font = `${isSel ? '700' : '500'} 10px ${FONT_MONO}`;
      ctx.textAlign = 'right';
      ctx.fillText(aucVal, lx + legW - 7, ry);
    });
    ctx.restore();
  }

  /* ==================== Tab 1: Ablation A — KNN Scaling & K-Sweep ==================== */
  function drawKNNScalingChart(canvas, knnAbl) {
    const { ctx, w, h } = setupCanvas(canvas, 310, 185);
    if (!knnAbl) return;

    const rawAcc = knnAbl.raw_test_accuracy || 0;
    const scaledAcc = knnAbl.scaled_test_accuracy || 0;
    const hasSweep = Array.isArray(knnAbl.k_sweep) && knnAbl.k_sweep.length >= 2;

    // Left half: Raw vs Scaled Bar Comparison; Right half: K-sweep curve
    const splitX = hasSweep ? Math.round(w * 0.50) : w;

    // Left grouped bars
    const bBox = { x: 34, y: 18, w: splitX - 44, h: h - 46 };
    const yMin = Math.max(0.4, Math.floor(Math.min(rawAcc, scaledAcc) * 10) / 10 - 0.1);
    const yMax = 1.0;

    ctx.fillStyle = PALETTE.plotBg;
    ctx.fillRect(bBox.x, bBox.y, bBox.w, bBox.h);
    ctx.strokeStyle = '#E2E8F0';
    ctx.strokeRect(bBox.x + 0.5, bBox.y + 0.5, bBox.w - 1, bBox.h - 1);

    const bars = [
      { label: '原始', val: rawAcc, color: '#94A3B8' },
      { label: 'Z-Score', val: scaledAcc, color: PALETTE.teal }
    ];
    const barW = Math.min(34, bBox.w * 0.28);
    const gap = (bBox.w - barW * 2) / 3;

    bars.forEach((bar, i) => {
      const bx = bBox.x + gap * (i + 1) + barW * i;
      const frac = Math.max(0.04, (bar.val - yMin) / (yMax - yMin || 1));
      const bh = frac * (bBox.h - 18);
      const by = bBox.y + bBox.h - bh;

      drawRoundedRect(ctx, bx, by, barW, bh, 4);
      ctx.fillStyle = bar.color;
      ctx.fill();

      ctx.fillStyle = i === 1 ? PALETTE.tealDark : PALETTE.inkSoft;
      ctx.font = `700 10.5px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText((bar.val * 100).toFixed(1) + '%', bx + barW / 2, by - 3);

      ctx.fillStyle = PALETTE.inkSoft;
      ctx.font = `600 10px ${FONT_SANS}`;
      ctx.textBaseline = 'top';
      ctx.fillText(bar.label, bx + barW / 2, bBox.y + bBox.h + 6);
    });

    // Y axis min/max labels
    ctx.fillStyle = PALETTE.inkMuted;
    ctx.font = `9.5px ${FONT_MONO}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText((yMax * 100).toFixed(0) + '%', bBox.x - 4, bBox.y + 4);
    ctx.fillText((yMin * 100).toFixed(0) + '%', bBox.x - 4, bBox.y + bBox.h - 2);

    if (hasSweep) {
      const sBox = { x: splitX + 26, y: 24, w: w - splitX - 38, h: h - 52 };
      const sweep = knnAbl.k_sweep;
      const ks = sweep.map((d) => d.k);
      const minK = Math.min.apply(null, ks);
      const maxK = Math.max.apply(null, ks);
      const vals = sweep.flatMap((d) => [d.val_acc, d.test_acc]).filter(Number.isFinite);
      const sMin = Math.max(0.45, Math.min.apply(null, vals) - 0.05);
      const sMax = Math.min(1.02, Math.max.apply(null, vals) + 0.04);

      ctx.fillStyle = PALETTE.plotBg;
      ctx.fillRect(sBox.x, sBox.y, sBox.w, sBox.h);
      ctx.strokeStyle = '#E2E8F0';
      ctx.strokeRect(sBox.x + 0.5, sBox.y + 0.5, sBox.w - 1, sBox.h - 1);

      const mx = (k) => sBox.x + 8 + ((k - minK) / (maxK - minK || 1)) * (sBox.w - 16);
      const my = (v) => sBox.y + sBox.h - 6 - ((v - sMin) / (sMax - sMin || 1)) * (sBox.h - 14);

      // Val line
      ctx.strokeStyle = PALETTE.cobalt;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      sweep.forEach((d, idx) => {
        const px = mx(d.k), py = my(d.val_acc);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Test line
      ctx.strokeStyle = PALETTE.teal;
      ctx.lineWidth = 2;
      ctx.beginPath();
      sweep.forEach((d, idx) => {
        const px = mx(d.k), py = my(d.test_acc);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();

      sweep.forEach((d) => {
        ctx.fillStyle = PALETTE.teal;
        ctx.beginPath();
        ctx.arc(mx(d.k), my(d.test_acc), 2.8, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = PALETTE.inkMuted;
      ctx.font = `9.5px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('K=' + minK, mx(minK), sBox.y + sBox.h + 6);
      ctx.fillText('K=' + maxK, mx(maxK), sBox.y + sBox.h + 6);
      ctx.fillStyle = PALETTE.inkSoft;
      ctx.font = `600 9.5px ${FONT_SANS}`;
      ctx.fillText('K 值扫描', sBox.x + sBox.w / 2, sBox.y + sBox.h + 6);

      // Legend positioned cleanly above the mini-plot frame (zero curve collision)
      ctx.font = `600 9.5px ${FONT_SANS}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = PALETTE.tealDark;
      ctx.fillText('●Test', sBox.x + sBox.w - 2, sBox.y - 4);
      ctx.fillStyle = PALETTE.cobalt;
      ctx.fillText('●Val', sBox.x + sBox.w - 40, sBox.y - 4);
    }
  }

  /* ==================== Tab 1: Ablation B — SVM (C, gamma) Val Heatmap ==================== */
  function drawSVMHeatmap(canvas, svmGrid) {
    const { ctx, w, h } = setupCanvas(canvas, 310, 185);
    if (!svmGrid || !Array.isArray(svmGrid.val_accuracy_matrix) || svmGrid.val_accuracy_matrix.length === 0) {
      ctx.fillStyle = PALETTE.inkMuted;
      ctx.font = `12px ${FONT_SANS}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('当前数据集为 2D 极限对照（请切换至标签 2 实时拖动 C / γ）', w / 2, h / 2);
      return;
    }

    const Cs = svmGrid.C_values || [];
    const Gs = svmGrid.gamma_values || [];
    const mat = svmGrid.val_accuracy_matrix;
    const box = { x: 46, y: 20, w: w - 60, h: h - 54 };

    let minV = Infinity, maxV = -Infinity, bestR = 0, bestC = 0;
    for (let r = 0; r < mat.length; r++) {
      for (let c = 0; c < mat[r].length; c++) {
        const v = mat[r][c];
        if (v < minV) minV = v;
        if (v > maxV) { maxV = v; bestR = r; bestC = c; }
      }
    }
    // Synchronize golden highlight cell strictly with svmGrid.best_rbf when present
    if (svmGrid.best_rbf) {
      const rMatch = Cs.findIndex((cv) => Math.abs(cv - svmGrid.best_rbf.C) < 1e-6);
      const cMatch = Gs.findIndex((gv) => Math.abs(gv - svmGrid.best_rbf.gamma) < 1e-6);
      if (rMatch >= 0 && cMatch >= 0) {
        bestR = rMatch;
        bestC = cMatch;
      }
    }
    const span = Math.max(maxV - minV, 0.02);
    const cellW = box.w / Math.max(Gs.length, 1);
    const cellH = box.h / Math.max(Cs.length, 1);

    for (let r = 0; r < Cs.length; r++) {
      for (let c = 0; c < Gs.length; c++) {
        const v = mat[r][c];
        const t = clamp((v - minV) / span, 0, 1);
        // Clean editorial teal intensity ramp (#EFF6FF -> #0F766E)
        const R = Math.round(235 - t * 218);
        const G = Math.round(245 - t * 126);
        const B = Math.round(244 - t * 134);
        const cx = box.x + c * cellW;
        const cy = box.y + r * cellH;

        ctx.fillStyle = `rgb(${R},${G},${B})`;
        ctx.fillRect(cx + 1, cy + 1, cellW - 2, cellH - 2);

        if (r === bestR && c === bestC) {
          ctx.strokeStyle = PALETTE.amber;
          ctx.lineWidth = 2.4;
          ctx.strokeRect(cx + 2, cy + 2, cellW - 4, cellH - 4);
        }

        ctx.fillStyle = t > 0.56 ? '#FFFFFF' : PALETTE.ink;
        ctx.font = `${r === bestR && c === bestC ? '700' : '600'} 10.5px ${FONT_MONO}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText((v * 100).toFixed(1), cx + cellW / 2, cy + cellH / 2);
      }
    }

    // Labels
    ctx.fillStyle = PALETTE.inkSoft;
    ctx.font = `600 10px ${FONT_MONO}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    Cs.forEach((cv, r) => {
      ctx.fillText('C=' + cv, box.x - 6, box.y + (r + 0.5) * cellH);
    });

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    Gs.forEach((gv, c) => {
      ctx.fillText(String(gv), box.x + (c + 0.5) * cellW, box.y + box.h + 5);
    });

    ctx.fillStyle = PALETTE.inkMuted;
    ctx.font = `600 10px ${FONT_SANS}`;
    ctx.fillText('RBF 核宽度 γ  (金框为验证集最优)', box.x + box.w / 2, box.y + box.h + 20);
  }

  /* ==================== Tab 1: Ablation C — CART Tree Depth Overfitting ==================== */
  function drawTreeDepthChart(canvas, depthCurve) {
    const { ctx, w, h } = setupCanvas(canvas, 310, 185);
    if (!Array.isArray(depthCurve) || depthCurve.length === 0) return;

    const box = { x: 42, y: 14, w: w - 54, h: h - 52 };
    const depths = depthCurve.map((d) => d.depth);
    const xMin = Math.min.apply(null, depths);
    const xMax = Math.max.apply(null, depths);
    const allV = depthCurve.flatMap((d) => [d.train_acc, d.val_acc, d.test_acc]).filter(Number.isFinite);
    const yMin = Math.max(0.45, Math.floor(Math.min.apply(null, allV) * 20) / 20 - 0.05);
    const yMax = 1.02;

    const intTicks = depths.length <= 6 ? depths : depths.filter((d, i) => i === 0 || i === depths.length - 1 || d % 2 === 0);
    const { mapX, mapY } = drawAxes(ctx, box, xMin, xMax, yMin, yMax, '最大树深 max_depth', '', intTicks.length, 4, intTicks);

    // Overfitting shading between train and test
    ctx.save();
    ctx.beginPath();
    depthCurve.forEach((d, i) => {
      const px = mapX(d.depth), py = mapY(d.train_acc);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    for (let i = depthCurve.length - 1; i >= 0; i--) {
      ctx.lineTo(mapX(depthCurve[i].depth), mapY(depthCurve[i].test_acc));
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(225, 29, 72, 0.08)';
    ctx.fill();
    ctx.restore();

    function drawSeries(key, color, dashed, width) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dashed) ctx.setLineDash(dashed);
      ctx.beginPath();
      depthCurve.forEach((d, i) => {
        const px = mapX(d.depth), py = mapY(d[key]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();

      depthCurve.forEach((d) => {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(mapX(d.depth), mapY(d[key]), 2.6, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    drawSeries('train_acc', '#64748B', [4, 3], 1.6);
    drawSeries('val_acc', PALETTE.cobalt, null, 1.8);
    drawSeries('test_acc', PALETTE.teal, null, 2.3);

    // Legend inline top-left
    ctx.font = `600 9.5px ${FONT_SANS}`;
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#475569';
    ctx.fillText('--- Train', box.x + 6, box.y + 4);
    ctx.fillStyle = PALETTE.cobalt;
    ctx.fillText('— Val', box.x + 62, box.y + 4);
    ctx.fillStyle = PALETTE.tealDark;
    ctx.fillText('— Test', box.x + 104, box.y + 4);
  }

  /* ==================== Tab 1: Ablation D — RF Dual Feature Importance ==================== */
  function drawFeatureImportanceChart(canvas, rfImp) {
    const { ctx, w, h } = setupCanvas(canvas, 310, 185);
    if (!Array.isArray(rfImp) || rfImp.length === 0) return;

    const top = rfImp.slice(0, 6);
    const maxV = Math.max(0.05, ...top.map((d) => Math.max(d.mdi_importance || 0, d.perm_importance || 0)));
    const leftPad = 88;
    const rightPad = 38;
    const topPad = 20;
    const availW = Math.max(80, w - leftPad - rightPad);
    const rowH = (h - topPad - 8) / top.length;

    // Legend top
    ctx.font = `600 9.5px ${FONT_SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = PALETTE.teal;
    ctx.fillRect(leftPad, 7, 10, 6);
    ctx.fillStyle = PALETTE.inkSoft;
    ctx.fillText('MDI 基尼重要度', leftPad + 14, 10);

    ctx.fillStyle = PALETTE.amber;
    ctx.fillRect(leftPad + 98, 7, 10, 6);
    ctx.fillStyle = PALETTE.inkSoft;
    ctx.fillText('Permutation 置换', leftPad + 112, 10);

    top.forEach((item, idx) => {
      const yBase = topPad + idx * rowH;
      const midY = yBase + rowH * 0.5;
      const barH = Math.max(4, Math.min(7, rowH * 0.28));

      const rawLabel = (item.label_zh || item.feature).replace(/\s*\([^)]*\)/g, '');
      ctx.fillStyle = PALETTE.ink;
      ctx.font = `500 10.5px ${FONT_SANS}`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(rawLabel.slice(0, 7), leftPad - 7, midY);

      const wMdi = Math.max(2, ((item.mdi_importance || 0) / maxV) * availW);
      const wPerm = Math.max(2, (Math.max(0, item.perm_importance || 0) / maxV) * availW);

      drawRoundedRect(ctx, leftPad, midY - barH - 1, wMdi, barH, 2);
      ctx.fillStyle = PALETTE.teal;
      ctx.fill();

      drawRoundedRect(ctx, leftPad, midY + 1, wPerm, barH, 2);
      ctx.fillStyle = PALETTE.amber;
      ctx.fill();

      ctx.fillStyle = PALETTE.inkMuted;
      ctx.font = `600 9.5px ${FONT_MONO}`;
      ctx.textAlign = 'left';
      ctx.fillText((item.mdi_importance * 100).toFixed(0) + '%', leftPad + Math.max(wMdi, wPerm) + 5, midY);
    });
  }

  /* ==================== Tab 2: 2D Interactive Decision Boundary Studio ==================== */
  function drawDecisionBoundary2D(canvas, state) {
    const { ctx, w, h } = setupCanvas(canvas, 680, 500);
    const box = { x: 58, y: 20, w: w - 78, h: h - 62 };
    const { xMin, xMax, yMin, yMax } = state.bounds;
    const { mapX, mapY } = drawAxes(ctx, box, xMin, xMax, yMin, yMax, state.xLabel, state.yLabel, 6, 5);

    const model = state.model;
    const cols = 88;
    const rows = 66;
    const probGrid = new Float32Array(rows * cols);
    const marginGrid = state.algo === 'svm_rbf' || state.algo === 'svm_linear' ? new Float32Array(rows * cols) : null;

    // Render smooth probability field via offscreen ImageData
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    const img = octx.createImageData(cols, rows);
    const data = img.data;

    for (let r = 0; r < rows; r++) {
      const vy = yMax - (r / (rows - 1)) * (yMax - yMin);
      for (let c = 0; c < cols; c++) {
        const vx = xMin + (c / (cols - 1)) * (xMax - xMin);
        let p = 0.5;
        if (marginGrid) {
          const score = model.decisionFunction([vx, vy]);
          marginGrid[r * cols + c] = score;
          p = root.MLEngine.sigmoid(1.35 * score);
        } else {
          p = model.predictProba([vx, vy]);
        }
        probGrid[r * cols + c] = p;

        // Soft editorial light wash: Cobalt (class 0) <-> White (0.5) <-> Surgical Teal (class 1)
        const idx = (r * cols + c) * 4;
        if (p >= 0.5) {
          const t = Math.min(1, (p - 0.5) * 2);
          data[idx] = Math.round(252 - t * 68);
          data[idx + 1] = Math.round(253 - t * 18);
          data[idx + 2] = Math.round(253 - t * 22);
          data[idx + 3] = 255;
        } else {
          const t = Math.min(1, (0.5 - p) * 2);
          data[idx] = Math.round(252 - t * 44);
          data[idx + 1] = Math.round(253 - t * 28);
          data[idx + 2] = Math.round(254 - t * 3);
          data[idx + 3] = 255;
        }
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, box.x, box.y, box.w, box.h);

    // Subtle gridlines re-drawn lightly on top of tint for scientific readability
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.06)';
    ctx.lineWidth = 1;
    niceTicks(xMin, xMax, 6).forEach((t) => {
      const px = Math.round(mapX(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(px, box.y); ctx.lineTo(px, box.y + box.h); ctx.stroke();
    });
    niceTicks(yMin, yMax, 5).forEach((t) => {
      const py = Math.round(mapY(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(box.x, py); ctx.lineTo(box.x + box.w, py); ctx.stroke();
    });

    // CART partitions + highlighted selected/active tree region
    if (state.algo === 'cart_tree' && model.getPartitions2D) {
      const parts = model.getPartitions2D(xMin, xMax, yMin, yMax);
      const activeNodeId = state.highlightedTreeNodeId != null ? state.highlightedTreeNodeId : (state.explanation ? state.explanation.leafId : null);
      const activeRect = parts.regions.find((rg) => rg.nodeId === activeNodeId);
      if (activeRect) {
        const rx0 = mapX(activeRect.x0), rx1 = mapX(activeRect.x1);
        const ry0 = mapY(activeRect.y1), ry1 = mapY(activeRect.y0);
        ctx.fillStyle = 'rgba(217, 119, 6, 0.16)';
        ctx.fillRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
        ctx.strokeStyle = PALETTE.amberDark;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(rx0 + 1, ry0 + 1, rx1 - rx0 - 2, ry1 - ry0 - 2);
        ctx.setLineDash([]);
      }
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)';
      ctx.lineWidth = 1.25;
      parts.splits.forEach((sp) => {
        ctx.beginPath();
        ctx.moveTo(mapX(sp.x0), mapY(sp.y0));
        ctx.lineTo(mapX(sp.x1), mapY(sp.y1));
        ctx.stroke();
      });
    }

    // Decision boundary contour P = 0.5 (or f(x) = 0)
    if (marginGrid) {
      drawContourLines(ctx, marginGrid, rows, cols, -1, box, 'rgba(37, 99, 235, 0.45)', 1.3, [5, 4]);
      drawContourLines(ctx, marginGrid, rows, cols, 1, box, 'rgba(13, 148, 136, 0.5)', 1.3, [5, 4]);
      drawContourLines(ctx, marginGrid, rows, cols, 0, box, PALETTE.ink, 2.3, null);
    } else if (state.algo !== 'cart_tree') {
      drawContourLines(ctx, probGrid, rows, cols, 0.5, box, PALETTE.ink, 2.2, null);
    }

    // Plot data points
    const pts = state.points || [];
    const showSplit = state.splitFilter || 'all';
    pts.forEach((pt) => {
      if (showSplit !== 'all' && pt.split !== showSplit) return;
      const px = mapX(pt.x);
      const py = mapY(pt.y);
      const isPos = pt.yLabel === 1;
      const fill = isPos ? PALETTE.teal : PALETTE.cobalt;

      if (pt.split === 'test') {
        drawDiamond(ctx, px, py, 5.2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.globalAlpha = 0.82;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = 'rgba(255,255,255,0.85)';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    });

    // SVM Support Vector amber halos & Top-3 kernel contribution links
    if ((state.algo === 'svm_rbf' || state.algo === 'svm_linear') && model.supportVectors) {
      model.supportVectors.forEach((sv) => {
        const px = mapX(sv.xRaw[0]);
        const py = mapY(sv.xRaw[1]);
        ctx.beginPath();
        ctx.arc(px, py, 6.4, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(217, 119, 6, 0.65)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      });

      if (state.explanation && state.explanation.topContributions && state.query) {
        const qx = mapX(state.query[0]);
        const qy = mapY(state.query[1]);
        state.explanation.topContributions.forEach((c, idx) => {
          const sx = mapX(c.xRaw[0]);
          const sy = mapY(c.xRaw[1]);
          ctx.save();
          ctx.strokeStyle = c.contrib >= 0 ? PALETTE.tealDark : PALETTE.cobaltDark;
          ctx.lineWidth = 2.2 - idx * 0.35;
          ctx.setLineDash([5, 3]);
          ctx.beginPath();
          ctx.moveTo(qx, qy);
          ctx.lineTo(sx, sy);
          ctx.stroke();
          ctx.restore();

          ctx.beginPath();
          ctx.arc(sx, sy, 8.2, 0, Math.PI * 2);
          ctx.strokeStyle = PALETTE.amberDark;
          ctx.lineWidth = 2.2;
          ctx.stroke();
        });
      }
    }

    // KNN K-nearest neighbor connecting lines
    if (state.algo === 'knn' && state.explanation && state.explanation.neighbors && state.query) {
      const qx = mapX(state.query[0]);
      const qy = mapY(state.query[1]);
      state.explanation.neighbors.forEach((nb) => {
        const nx = mapX(nb.xRaw[0]);
        const ny = mapY(nb.xRaw[1]);
        ctx.save();
        ctx.strokeStyle = nb.y === 1 ? PALETTE.tealDark : PALETTE.cobaltDark;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(nx, ny);
        ctx.stroke();
        ctx.restore();

        ctx.beginPath();
        ctx.arc(nx, ny, 7.2, 0, Math.PI * 2);
        ctx.strokeStyle = PALETTE.amber;
        ctx.lineWidth = 2;
        ctx.stroke();
      });
    }

    // Draggable Black Query Point x*
    if (state.query) {
      const qx = mapX(state.query[0]);
      const qy = mapY(state.query[1]);

      ctx.beginPath();
      ctx.arc(qx, qy, 12, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(217, 119, 6, 0.22)';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(qx, qy, 7.2, 0, Math.PI * 2);
      ctx.fillStyle = '#0F172A';
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Smart pill badge near query point
      const label = `x* (${state.query[0].toFixed(1)}, ${state.query[1].toFixed(1)})`;
      ctx.font = `600 10.5px ${FONT_MONO}`;
      const tw = ctx.measureText(label).width + 14;
      let bx = qx + 14;
      let by = qy - 26;
      if (bx + tw > box.x + box.w - 6) bx = qx - tw - 14;
      if (by < box.y + 6) by = qy + 12;

      drawRoundedRect(ctx, bx, by, tw, 20, 5);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx + 7, by + 10);
    }

    ctx.restore();

    return {
      box,
      pixelToData(px, py) {
        const vx = xMin + ((px - box.x) / box.w) * (xMax - xMin);
        const vy = yMax - ((py - box.y) / box.h) * (yMax - yMin);
        return [
          clamp(vx, xMin, xMax),
          clamp(vy, yMin, yMax)
        ];
      },
      dataToPixel(vx, vy) {
        return [mapX(vx), mapY(vy)];
      }
    };
  }

  /* ==================== Tab 3: Regression Main Chart & Loss Chart ==================== */
  function drawRegressionChart(canvas, state) {
    const { ctx, w, h } = setupCanvas(canvas, 700, 360);
    const box = { x: 74, y: 18, w: w - 92, h: h - 56 };

    if (state.stage === 'linear_9d' && state.dataset === 'bike') {
      // Actual vs Predicted scatter
      const maxVal = 9200;
      const { mapX, mapY } = drawAxes(ctx, box, 0, maxVal, 0, maxVal, '真实每日骑行量 (cnt)', '9D 模型预测骑行量 (ŷ)', 5, 5);

      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
      ctx.clip();

      // ±1000 band
      ctx.fillStyle = 'rgba(13, 148, 136, 0.08)';
      ctx.beginPath();
      ctx.moveTo(mapX(0), mapY(1000));
      ctx.lineTo(mapX(maxVal - 1000), mapY(maxVal));
      ctx.lineTo(mapX(maxVal), mapY(maxVal - 1000));
      ctx.lineTo(mapX(1000), mapY(0));
      ctx.closePath();
      ctx.fill();

      // y = y_hat diagonal
      ctx.strokeStyle = PALETTE.tealDark;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(mapX(0), mapY(0));
      ctx.lineTo(mapX(maxVal), mapY(maxVal));
      ctx.stroke();
      ctx.setLineDash([]);

      (state.points9D || []).forEach((pt) => {
        const px = mapX(pt.actual);
        const py = mapY(pt.pred);
        if (pt.isAnomaly) {
          ctx.beginPath();
          ctx.arc(px, py, 6.5, 0, Math.PI * 2);
          ctx.fillStyle = state.excludeAnomaly ? 'rgba(225, 29, 72, 0.25)' : PALETTE.crimson;
          ctx.fill();
          ctx.strokeStyle = PALETTE.crimsonDark;
          ctx.lineWidth = 2;
          ctx.stroke();
          drawCallout(ctx, px, py, '桑迪飓风 2012-10-29 (实际22)', box, 'right');
        } else {
          ctx.beginPath();
          ctx.arc(px, py, pt.split === 'test' ? 4.2 : 3.2, 0, Math.PI * 2);
          ctx.fillStyle = pt.split === 'test' ? PALETTE.teal : 'rgba(37, 99, 235, 0.42)';
          ctx.fill();
        }
      });
      ctx.restore();
      return;
    }

    // 1D GD or Poly2 Ridge Inverted-U or Houses
    const { xMin, xMax, yMin, yMax } = state.bounds;
    const { mapX, mapY } = drawAxes(ctx, box, xMin, xMax, yMin, yMax, state.xLabel, state.yLabel, 6, 5);

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
    ctx.clip();

    // Scatter points
    (state.scatter || []).forEach((pt) => {
      const px = mapX(pt.x);
      const py = mapY(pt.y);
      if (pt.isAnomaly) {
        if (state.excludeAnomaly) {
          ctx.beginPath();
          ctx.arc(px, py, 5.5, 0, Math.PI * 2);
          ctx.strokeStyle = PALETTE.crimson;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([2, 2]);
          ctx.stroke();
          ctx.setLineDash([]);
        } else {
          ctx.beginPath();
          ctx.arc(px, py, 6.2, 0, Math.PI * 2);
          ctx.fillStyle = PALETTE.crimson;
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
        const liftedY = Math.min(py - 18, box.y + box.h - 28);
        drawCallout(ctx, px, py, pt.anomalyLabel || '极端异常日', box, px > box.x + box.w * 0.55 ? 'left' : 'right', liftedY);
      } else {
        ctx.beginPath();
        ctx.arc(px, py, pt.split === 'test' ? 4.1 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = pt.split === 'test' ? PALETTE.teal : 'rgba(37, 99, 235, 0.36)';
        ctx.fill();
      }
    });

    // Reference 1D linear line (when in Poly2 stage)
    if (state.linearRefFn) {
      ctx.save();
      ctx.strokeStyle = '#64748B';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(mapX(xMin), mapY(state.linearRefFn(xMin)));
      ctx.lineTo(mapX(xMax), mapY(state.linearRefFn(xMax)));
      ctx.stroke();
      ctx.restore();
    }

    // Main fitted curve / GD line
    if (state.curveFn) {
      ctx.save();
      ctx.strokeStyle = state.stage === 'poly2_ridge' ? PALETTE.tealDark : PALETTE.amberDark;
      ctx.lineWidth = 3;
      ctx.beginPath();
      const steps = 80;
      for (let i = 0; i <= steps; i++) {
        const vx = xMin + (i / steps) * (xMax - xMin);
        const vy = state.curveFn(vx);
        const px = mapX(vx), py = mapY(vy);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Annotate peak on Poly2 inverted-U
    if (state.peakPoint) {
      const px = mapX(state.peakPoint.x);
      const py = mapY(state.peakPoint.y);
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.amber;
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.8;
      ctx.stroke();
      drawCallout(ctx, px, py, `舒适峰值 ~${state.peakPoint.x.toFixed(1)}°C (过热回落)`, box, 'left');
    }

    ctx.restore();

    // Top-left floating legend
    ctx.save();
    ctx.font = `600 10.5px ${FONT_SANS}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const items = state.stage === 'poly2_ridge'
      ? [
          { color: PALETTE.tealDark, label: '二次温度岭回归 (倒 U 曲线)', dash: false },
          { color: '#64748B', label: '1D 线性基线', dash: true },
          { color: PALETTE.crimson, label: '桑迪飓风等异常日', dot: true }
        ]
      : [
          { color: PALETTE.amberDark, label: '当前梯度下降拟合线', dash: false },
          { color: PALETTE.teal, label: '测试集', dot: true },
          { color: PALETTE.crimson, label: state.dataset === 'houses' ? '录入错误样本' : '桑迪飓风日', dot: true }
        ];
    let lx = box.x + 10;
    const ly = box.y + 13;
    items.forEach((it) => {
      if (it.dot) {
        ctx.fillStyle = it.color;
        ctx.beginPath(); ctx.arc(lx + 4, ly, 3.8, 0, Math.PI * 2); ctx.fill();
      } else {
        ctx.strokeStyle = it.color;
        ctx.lineWidth = 2.4;
        if (it.dash) ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 14, ly); ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = PALETTE.inkSoft;
      ctx.fillText(it.label, lx + 18, ly);
      lx += ctx.measureText(it.label).width + 32;
    });
    ctx.restore();
  }

  function drawLossCurveChart(canvas, lossHistory) {
    const { ctx, w, h } = setupCanvas(canvas, 320, 165);
    const box = { x: 52, y: 12, w: w - 66, h: h - 50 };
    const hist = lossHistory && lossHistory.length ? lossHistory : [0.5];
    const maxStep = Math.max(10, hist.length - 1);
    const maxL = Math.max(0.25, Math.max.apply(null, hist) * 1.08);
    const minL = Math.max(0, Math.min.apply(null, hist) * 0.85);
    const { mapX, mapY } = drawAxes(ctx, box, 0, maxStep, minL, maxL, '梯度下降步数 (Step)', 'MSE Loss', 4, 3);

    ctx.save();
    ctx.strokeStyle = PALETTE.amberDark;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    hist.forEach((v, i) => {
      const px = mapX(i), py = mapY(v);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    const lastIdx = hist.length - 1;
    ctx.fillStyle = PALETTE.amberDark;
    ctx.beginPath();
    ctx.arc(mapX(lastIdx), mapY(hist[lastIdx]), 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  /* ==================== Tab 4: K-Means Voronoi & Trajectories ==================== */
  function drawKMeansChart(canvas, state) {
    const { ctx, w, h } = setupCanvas(canvas, 680, 470);
    const box = { x: 74, y: 18, w: w - 92, h: h - 58 };
    const { xMin, xMax, yMin, yMax } = state.bounds;
    const { mapX, mapY } = drawAxes(ctx, box, xMin, xMax, yMin, yMax, state.xLabel, state.yLabel, 6, 5);

    const km = state.kmState;
    const scaler = km.scaler;
    const centroidsZ = km.centroidsScaled;

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
    ctx.clip();

    // Soft Voronoi background territories in standardized space
    if (state.showVoronoi && centroidsZ && centroidsZ.length > 0) {
      const cols = 100, rows = 76;
      const off = document.createElement('canvas');
      off.width = cols;
      off.height = rows;
      const octx = off.getContext('2d');
      const img = octx.createImageData(cols, rows);
      const data = img.data;
      const rgbTints = [
        [224, 245, 243],
        [225, 236, 253],
        [254, 243, 218],
        [237, 231, 253],
        [222, 247, 236],
        [254, 228, 235]
      ];
      for (let r = 0; r < rows; r++) {
        const vy = yMax - (r / (rows - 1)) * (yMax - yMin);
        const zy = (vy - scaler.mean[1]) / scaler.std[1];
        for (let c = 0; c < cols; c++) {
          const vx = xMin + (c / (cols - 1)) * (xMax - xMin);
          const zx = (vx - scaler.mean[0]) / scaler.std[0];
          let best = 0, bestD = Infinity;
          for (let k = 0; k < centroidsZ.length; k++) {
            const dx = zx - centroidsZ[k][0];
            const dy = zy - centroidsZ[k][1];
            const d2 = dx * dx + dy * dy;
            if (d2 < bestD) { bestD = d2; best = k; }
          }
          const rgb = rgbTints[best % rgbTints.length];
          const idx = (r * cols + c) * 4;
          data[idx] = rgb[0];
          data[idx + 1] = rgb[1];
          data[idx + 2] = rgb[2];
          data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.drawImage(off, box.x, box.y, box.w, box.h);

      // Light grid overlay
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.06)';
      ctx.lineWidth = 1;
      niceTicks(xMin, xMax, 6).forEach((t) => {
        const px = Math.round(mapX(t)) + 0.5;
        ctx.beginPath(); ctx.moveTo(px, box.y); ctx.lineTo(px, box.y + box.h); ctx.stroke();
      });
      niceTicks(yMin, yMax, 5).forEach((t) => {
        const py = Math.round(mapY(t)) + 0.5;
        ctx.beginPath(); ctx.moveTo(box.x, py); ctx.lineTo(box.x + box.w, py); ctx.stroke();
      });
    }

    // Scatter points
    state.ptsRaw.forEach((pt, i) => {
      const c = km.labels[i];
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      ctx.beginPath();
      ctx.arc(px, py, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = c >= 0 ? CLUSTER_COLORS[c % CLUSTER_COLORS.length].fill : '#94A3B8';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.75)';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    });

    // Centroid displacement trajectories
    km.trajectoriesPhysical.forEach((path, c) => {
      const col = CLUSTER_COLORS[c % CLUSTER_COLORS.length].stroke;
      if (path.length > 1) {
        ctx.save();
        ctx.strokeStyle = '#0F172A';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        path.forEach((pt, idx) => {
          const px = mapX(pt[0]), py = mapY(pt[1]);
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.restore();

        // Start point marker
        const p0 = path[0];
        ctx.beginPath();
        ctx.arc(mapX(p0[0]), mapY(p0[1]), 4, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
        ctx.strokeStyle = '#0F172A';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }

      // Current centroid bold marker
      const cur = km.centroidsPhysical[c];
      const cx = mapX(cur[0]);
      const cy = mapY(cur[1]);

      ctx.beginPath();
      ctx.arc(cx, cy, 11.5, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 2.4;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();

      ctx.fillStyle = '#FFFFFF';
      ctx.font = `700 9.5px ${FONT_MONO}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('C' + (c + 1), cx, cy + 0.5);
    });

    ctx.restore();
  }

  function drawElbowSilhouetteChart(canvas, sweep, activeK) {
    const { ctx, w, h } = setupCanvas(canvas, 420, 185);
    if (!Array.isArray(sweep) || sweep.length === 0) return;

    const box = { x: 56, y: 26, w: w - 102, h: h - 64 };
    const ks = sweep.map((d) => d.k);
    const xMin = Math.min.apply(null, ks);
    const xMax = Math.max.apply(null, ks);
    const maxI = Math.max.apply(null, sweep.map((d) => d.inertia)) * 1.08 || 1;
    const minS = Math.max(0, Math.min.apply(null, sweep.map((d) => d.silhouette)) - 0.08);
    const maxS = Math.min(1.0, Math.max.apply(null, sweep.map((d) => d.silhouette)) + 0.08);

    const { mapX, mapY: mapYInertia } = drawAxes(ctx, box, xMin, xMax, 0, maxI, '聚类簇数 K', 'Inertia', ks.length, 4, ks);
    const mapYSil = (v) => box.y + box.h - ((v - minS) / (maxS - minS || 1)) * box.h;

    // Active K highlight bar
    if (activeK >= xMin && activeK <= xMax) {
      const ax = mapX(activeK);
      ctx.save();
      ctx.strokeStyle = PALETTE.amber;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ax, box.y);
      ctx.lineTo(ax, box.y + box.h);
      ctx.stroke();
      ctx.restore();
    }

    // Inertia line (Cobalt)
    ctx.strokeStyle = PALETTE.cobalt;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    sweep.forEach((d, i) => {
      const px = mapX(d.k), py = mapYInertia(d.inertia);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    sweep.forEach((d) => {
      ctx.fillStyle = PALETTE.cobalt;
      ctx.beginPath();
      ctx.arc(mapX(d.k), mapYInertia(d.inertia), d.k === activeK ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });

    // Silhouette line (Teal)
    ctx.strokeStyle = PALETTE.teal;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    sweep.forEach((d, i) => {
      const px = mapX(d.k), py = mapYSil(d.silhouette);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    sweep.forEach((d) => {
      ctx.fillStyle = PALETTE.teal;
      ctx.beginPath();
      ctx.arc(mapX(d.k), mapYSil(d.silhouette), d.k === activeK ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });

    // Right Y-axis ticks for Silhouette
    ctx.fillStyle = PALETTE.tealDark;
    ctx.font = `10px ${FONT_MONO}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    niceTicks(minS, maxS, 3).forEach((t) => {
      const py = mapYSil(t);
      if (py >= box.y + 4 && py <= box.y + box.h - 4) {
        ctx.fillText(t.toFixed(2), box.x + box.w + 6, py);
      }
    });

    // Legend placed cleanly ABOVE the plot frame (never covers K=2 dot)
    ctx.font = `600 10px ${FONT_SANS}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = PALETTE.cobalt;
    ctx.fillText('● Inertia (左轴 · 肘部)', box.x + 2, box.y - 6);
    ctx.fillStyle = PALETTE.tealDark;
    ctx.fillText('● Silhouette (右轴 · 越高越佳)', box.x + 138, box.y - 6);
  }

  /* ==================== Tab 4: DBSCAN Density & Hurricane Detector ==================== */
  function drawCallout(ctx, px, py, text, box, side, labelCenterY) {
    ctx.save();
    ctx.font = `600 10.5px ${FONT_SANS}`;
    const tw = ctx.measureText(text).width + 14;
    const th = 21;
    let bx = side === 'left' ? px - tw - 14 : px + 14;
    let by = (labelCenterY != null ? labelCenterY : py) - th / 2 - 2;
    if (bx < box.x + 6) bx = px + 14;
    if (bx + tw > box.x + box.w - 6) bx = px - tw - 14;
    if (by < box.y + 8) by = box.y + 8;
    if (by + th > box.y + box.h - 14) by = box.y + box.h - th - 14;

    // Leader line connects exact dot (px, py) to badge edge
    ctx.strokeStyle = 'rgba(190, 18, 60, 0.72)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(bx < px ? bx + tw : bx, by + th / 2);
    ctx.stroke();

    drawRoundedRect(ctx, bx, by, tw, th, 5);
    ctx.fillStyle = 'rgba(255, 241, 242, 0.96)';
    ctx.fill();
    ctx.strokeStyle = '#FDA4AF';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#9F1239';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, bx + 7, by + th / 2 + 0.5);
    ctx.restore();
  }

  function drawDBSCANChart(canvas, state) {
    const { ctx, w, h } = setupCanvas(canvas, 680, 470);
    const box = { x: 74, y: 18, w: w - 92, h: h - 58 };
    const { xMin, xMax, yMin, yMax } = state.bounds;
    const { mapX, mapY } = drawAxes(ctx, box, xMin, xMax, yMin, yMax, state.xLabel, state.yLabel, 6, 5);

    const db = state.dbscan;
    const selIdx = state.selectedIndex;

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x + 1, box.y + 1, box.w - 2, box.h - 2);
    ctx.clip();

    // Draw epsilon neighborhood ellipse for selected point
    if (selIdx != null && selIdx >= 0 && selIdx < state.ptsRaw.length) {
      const sp = state.ptsRaw[selIdx];
      const cx = mapX(sp[0]);
      const cy = mapY(sp[1]);
      const rxPhys = db.eps * db.scaler.std[0];
      const ryPhys = db.eps * db.scaler.std[1];
      const rxPx = Math.abs(mapX(sp[0] + rxPhys) - cx);
      const ryPx = Math.abs(mapY(sp[1] + ryPhys) - cy);

      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(4, rxPx), Math.max(4, ryPx), 0, 0, Math.PI * 2);
      ctx.fillStyle = db.labels[selIdx] === -1 ? 'rgba(225, 29, 72, 0.11)' : 'rgba(217, 119, 6, 0.13)';
      ctx.fill();
      ctx.strokeStyle = db.labels[selIdx] === -1 ? PALETTE.crimson : PALETTE.amberDark;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const nbSet = new Set(selIdx != null && db.neighbors[selIdx] ? db.neighbors[selIdx] : []);

    // Draw points
    state.ptsRaw.forEach((pt, i) => {
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      const lbl = db.labels[i];
      const ptype = db.pointTypes[i];

      if (lbl === -1) {
        // Noise / Anomaly crimson diamond
        ctx.beginPath();
        ctx.arc(px, py, 10.5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(225, 29, 72, 0.16)';
        ctx.fill();

        drawDiamond(ctx, px, py, 6.2);
        ctx.fillStyle = PALETTE.crimson;
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      } else {
        const col = CLUSTER_COLORS[lbl % CLUSTER_COLORS.length].stroke;
        ctx.beginPath();
        ctx.arc(px, py, ptype === 'core' ? 3.8 : 4.2, 0, Math.PI * 2);
        if (ptype === 'core') {
          ctx.fillStyle = col;
          ctx.globalAlpha = nbSet.has(i) ? 1.0 : 0.72;
          ctx.fill();
          ctx.globalAlpha = 1;
        } else {
          ctx.fillStyle = '#FFFFFF';
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
        if (nbSet.has(i) && i !== selIdx) {
          ctx.beginPath();
          ctx.arc(px, py, 6.2, 0, Math.PI * 2);
          ctx.strokeStyle = PALETTE.amber;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    });

    // Selected point focus ring
    if (selIdx != null && selIdx >= 0 && selIdx < state.ptsRaw.length) {
      const sp = state.ptsRaw[selIdx];
      const cx = mapX(sp[0]);
      const cy = mapY(sp[1]);
      ctx.beginPath();
      ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    // Smart non-overlapping callouts for detected historical disasters (Bike 2D)
    if (state.dataset === 'bike' && Array.isArray(state.records)) {
      const disasterNoise = db.noiseIndices
        .filter((idx) => state.records[idx] && state.records[idx].historical_event)
        .slice(0, 6);

      // Sort by y ascending so we can offset close badges cleanly
      const placed = [];
      disasterNoise.forEach((idx) => {
        const rec = state.records[idx];
        const px = mapX(state.ptsRaw[idx][0]);
        let py = mapY(state.ptsRaw[idx][1]);
        // Avoid badge overlap with already placed badges
        let labelPy = py;
        for (let p = 0; p < placed.length; p++) {
          if (Math.abs(placed[p].y - labelPy) < 25 && Math.abs(placed[p].x - px) < 170) {
            labelPy -= 26;
          }
        }
        placed.push({ x: px, y: labelPy });
        let shortEv = rec.date;
        if (rec.historical_event.includes('Sandy')) shortEv = '2012-10-29 桑迪飓风 (cnt=22)';
        else if (rec.historical_event.includes('Irene')) shortEv = '2011-08-27 艾琳飓风 (cnt=1,115)';
        else if (rec.historical_event.includes('Lee')) shortEv = `${rec.date} 热带风暴 Lee`;
        else shortEv = `${rec.date} 极端暴雪`;

        const side = px > box.x + box.w * 0.56 ? 'left' : 'right';
        drawCallout(ctx, px, py, shortEv, box, side, labelPy);
      });
    }

    ctx.restore();

    return {
      box,
      findNearestIndex(px, py) {
        let bestIdx = -1, bestD = 26;
        for (let i = 0; i < state.ptsRaw.length; i++) {
          const d = Math.hypot(mapX(state.ptsRaw[i][0]) - px, mapY(state.ptsRaw[i][1]) - py);
          if (d < bestD) { bestD = d; bestIdx = i; }
        }
        return bestIdx;
      }
    };
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  root.MLCharts = {
    PALETTE,
    MODEL_COLORS,
    CLUSTER_COLORS,
    setupCanvas,
    drawROCChart,
    drawKNNScalingChart,
    drawSVMHeatmap,
    drawTreeDepthChart,
    drawFeatureImportanceChart,
    drawDecisionBoundary2D,
    drawRegressionChart,
    drawLossCurveChart,
    drawKMeansChart,
    drawElbowSilhouetteChart,
    drawDBSCANChart
  };
})(typeof self !== 'undefined' ? self : this);
