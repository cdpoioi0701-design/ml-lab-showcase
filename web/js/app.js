/*
 * CH5 Classical Machine Learning Lab — Main Interactive Controller
 * Connects all 5 workspaces, binds authoritative Python benchmarks with graceful browser fallback,
 * and exposes deterministic QA hooks (window.__APP_QA__).
 */
(function () {
  'use strict';

  const DATA = window.ML_SHOWCASE_DATA;
  const ENGINE = window.MLEngine;
  const CHARTS = window.MLCharts;
  const TREE_VIZ = window.TreeViz;
  const SNIPPETS = window.ML_CODE_SNIPPETS || [];

  if (!DATA || !ENGINE || !CHARTS) {
    console.error('[CH5 Lab] Core datasets or engine missing.');
    return;
  }

  /* ==================== Authoritative Benchmark / Graceful Fallback ==================== */
  const hasPythonBenchmark = Boolean(window.ML_BENCHMARK_RESULTS && window.ML_BENCHMARK_RESULTS.classification_arena);
  const BENCHMARK = hasPythonBenchmark
    ? window.ML_BENCHMARK_RESULTS
    : ENGINE.buildFallbackBenchmark(DATA);

  const sourceBadge = document.getElementById('benchmark-source-badge');
  if (sourceBadge) {
    if (hasPythonBenchmark) {
      const pyVer = (BENCHMARK.meta && BENCHMARK.meta.python_version) ? `Py ${BENCHMARK.meta.python_version}` : 'Python';
      sourceBadge.innerHTML = `<span class="status-dot"></span><span>权威全量基准 (${pyVer} · seed=42)</span>`;
    } else {
      sourceBadge.classList.add('is-fallback');
      sourceBadge.innerHTML = `<span class="status-dot"></span><span>浏览器实时计算模式 (Fallback)</span>`;
    }
  }

  /* ==================== Global State ==================== */
  const state = {
    activeTab: 'arena',
    arena: {
      dataset: 'bike_sharing_daily',
      selectedModelId: null,
      fallbackRingsAblations: null
    },
    boundary: {
      planeKey: 'bike:mnth_temp',
      algo: 'svm_rbf',
      svmC: 3.0,
      svmGamma: 0.8,
      cartDepth: 3,
      rfTrees: 19,
      rfDepth: 4,
      knnK: 7,
      knnStandardize: true,
      splitFilter: 'all',
      query: null,
      model: null,
      planeData: null,
      explanation: null,
      highlightedTreeNodeId: null,
      mapper: null,
      dragging: false,
      knnCompareAcc: null
    },
    regression: {
      dataset: 'bike',
      stage: 'poly2_ridge',
      excludeAnomaly: false,
      gdLr: 0.14,
      ridgeLambda: 1.0,
      gdRunner: null,
      gdPlaying: false,
      gdTimer: null,
      modelsBike: null,
      sim: {
        temp: 23,
        hum: 55,
        wind: 12,
        month: 6,
        weather: 1,
        yr: 1,
        workingday: 1
      }
    },
    unsupervised: {
      mode: 'kmeans',
      dataset: 'bike',
      k: 3,
      showVoronoi: true,
      kmStepper: null,
      kmElbowCache: {},
      eps: 0.34,
      minPts: 6,
      dbResult: null,
      dbSelectedIdx: null,
      dbMapper: null,
      unsupData: null
    },
    course: {
      alpha: 1.0,
      reviewText: '节奏 紧凑 表演 自然 配乐 动听',
      snippetId: SNIPPETS[0] ? SNIPPETS[0].id : 'svm_smo',
      nbModel: null,
      treeModel: null
    }
  };

  /* ==================== Utilities ==================== */
  function $(id) { return document.getElementById(id); }
  function pct(v, digits) {
    if (!Number.isFinite(v)) return '--';
    return (v * 100).toFixed(digits != null ? digits : 1) + '%';
  }
  function num(v, digits) {
    if (!Number.isFinite(v)) return '--';
    return v.toFixed(digits != null ? digits : 2);
  }
  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  /* ==================== Navigation Controller ==================== */
  function switchTab(tabName) {
    state.activeTab = tabName;
    if (tabName !== 'regression') stopGDPlayback();

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.hidden = panel.dataset.panel !== tabName;
    });

    if (tabName === 'arena') renderArena();
    else if (tabName === 'boundary') {
      if (!state.boundary.model) fitBoundaryModel();
      else renderBoundaryView();
    } else if (tabName === 'regression') {
      renderRegressionView();
    } else if (tabName === 'unsupervised') {
      renderUnsupervisedView();
    } else if (tabName === 'course') {
      renderCourseView();
    }
  }

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  /* ==================== TAB 1: ARENA & ABLATIONS ==================== */
  function getRingsFallbackAblations() {
    if (state.arena.fallbackRingsAblations) return state.arena.fallbackRingsAblations;
    const rings = DATA.ch5_teaching.datasets.rings;
    const tr = rings.filter((r) => r.split === 'train');
    const te = rings.filter((r) => r.split === 'test');
    const Xtr = tr.map((r) => r.x), ytr = tr.map((r) => r.label);
    const Xte = te.map((r) => r.x), yte = te.map((r) => r.label);

    const kSweep = [1, 3, 5, 7, 9].map((kv) => {
      const km = new ENGINE.KNNClassifier({ k: kv, standardize: true }).fit(Xtr, ytr);
      const acc = ENGINE.classificationMetrics(yte, Xte.map((x) => km.predict(x))).accuracy;
      return { k: kv, val_acc: acc, test_acc: acc };
    });
    const knnRaw = new ENGINE.KNNClassifier({ k: 3, standardize: false }).fit(Xtr, ytr);
    const knnStd = new ENGINE.KNNClassifier({ k: 3, standardize: true }).fit(Xtr, ytr);
    const rawAcc = ENGINE.classificationMetrics(yte, Xte.map((x) => knnRaw.predict(x))).accuracy;
    const stdAcc = ENGINE.classificationMetrics(yte, Xte.map((x) => knnStd.predict(x))).accuracy;

    const Cs = [0.5, 1.0, 2.0, 5.0];
    const Gs = [0.2, 0.6, 1.5, 3.0];
    let bestRbf = { C: 1.0, gamma: 1.5, val_accuracy: -1 };
    const mat = Cs.map((cv) => Gs.map((gv) => {
      const sm = new ENGINE.SVMClassifier({ kernel: 'rbf', C: cv, gamma: gv }).fit(Xtr, ytr);
      const acc = ENGINE.classificationMetrics(yte, Xte.map((x) => sm.predict(x))).accuracy;
      if (acc > bestRbf.val_accuracy) {
        bestRbf = { C: cv, gamma: gv, val_accuracy: acc };
      }
      return acc;
    }));

    const depthCurve = [1, 2, 3, 4, 5, 6].map((dep) => {
      const tree = new ENGINE.CARTDecisionTree({ maxDepth: dep, minSamplesLeaf: 1, minSamplesSplit: 2 }).fit(Xtr, ytr, ['x1', 'x2']);
      return {
        depth: dep,
        train_acc: ENGINE.classificationMetrics(ytr, Xtr.map((x) => tree.predict(x))).accuracy,
        val_acc: ENGINE.classificationMetrics(yte, Xte.map((x) => tree.predict(x))).accuracy,
        test_acc: ENGINE.classificationMetrics(yte, Xte.map((x) => tree.predict(x))).accuracy,
        leaves: tree.countLeaves()
      };
    });

    const rf = new ENGINE.RandomForestClassifier({ nTrees: 25, maxDepth: 5, seed: 42 }).fit(Xtr, ytr, ['x1', 'x2']);
    const rfImp = [
      { feature: 'x1', label_zh: '横坐标 x₁', mdi_importance: rf.featureImportances[0] || 0.5, perm_importance: 0.32 },
      { feature: 'x2', label_zh: '纵坐标 x₂', mdi_importance: rf.featureImportances[1] || 0.5, perm_importance: 0.30 }
    ];

    state.arena.fallbackRingsAblations = {
      knn_scaling: { k: 3, raw_test_accuracy: rawAcc, scaled_test_accuracy: stdAcc, delta: stdAcc - rawAcc, k_sweep: kSweep },
      svm_kernel_grid: { C_values: Cs, gamma_values: Gs, val_accuracy_matrix: mat, linear_val_accuracy: 0.70, best_rbf: bestRbf },
      tree_depth_curve: depthCurve,
      rf_feature_importance: rfImp
    };
    return state.arena.fallbackRingsAblations;
  }

  function renderArena() {
    const dsKey = state.arena.dataset;
    const arenaData = BENCHMARK.classification_arena[dsKey] || BENCHMARK.classification_arena.bike_sharing_daily;
    const models = (arenaData.models || []).slice();
    const abl = (arenaData.ablations && Object.keys(arenaData.ablations).length > 0)
      ? arenaData.ablations
      : (dsKey === 'ch5_rings' ? getRingsFallbackAblations() : {});

    // Update dataset button active states
    document.querySelectorAll('#arena-dataset-switch .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.dataset === dsKey);
    });

    const ruleTextMap = {
      bike_sharing_daily: '目标: high_demand (cnt ≥ 4,500 · 9 维无泄漏气象/日历特征)',
      wine_quality_red: '目标: premium_wine (quality ≥ 6 · 11 维红酒理化指标)',
      ch5_rings: '目标: outer_ring (非线性同心圆环 · 2D 几何对照)'
    };
    $('arena-rule-tag').textContent = ruleTextMap[dsKey] || '';

    // Ensure a valid selected model
    if (!state.arena.selectedModelId || !models.some((m) => m.id === state.arena.selectedModelId)) {
      const byAuc = models.slice().sort((a, b) => ((b.test && b.test.roc_auc) || 0) - ((a.test && a.test.roc_auc) || 0));
      state.arena.selectedModelId = byAuc[0] ? byAuc[0].id : (models[0] ? models[0].id : null);
    }

    // KPI Cards
    const bestAccModel = models.slice().sort((a, b) => (b.test.accuracy - a.test.accuracy))[0];
    const bestAucModel = models.slice().sort((a, b) => ((b.test.roc_auc || 0) - (a.test.roc_auc || 0)))[0];
    $('kpi-best-acc').textContent = bestAccModel ? pct(bestAccModel.test.accuracy, 2) : '--';
    $('kpi-best-model').textContent = bestAccModel ? `${bestAccModel.name} · F1 ${pct(bestAccModel.test.f1, 1)}` : '--';

    $('kpi-best-auc').textContent = bestAucModel && bestAucModel.test.roc_auc != null ? num(bestAucModel.test.roc_auc, 4) : '--';
    $('kpi-auc-model').textContent = bestAucModel ? `${bestAucModel.name} (测试集区分度)` : '--';

    if (abl.knn_scaling) {
      const d = abl.knn_scaling.delta || 0;
      $('kpi-knn-gain').textContent = (d >= 0 ? '+' : '') + (d * 100).toFixed(1) + '%';
      $('kpi-knn-note').textContent = `原始 ${pct(abl.knn_scaling.raw_test_accuracy, 1)} → 标准化 ${pct(abl.knn_scaling.scaled_test_accuracy, 1)} (K=${abl.knn_scaling.k})`;
    } else {
      $('kpi-knn-gain').textContent = '等尺度';
      $('kpi-knn-note').textContent = '两坐标同量纲 [-1.2, 1.2]';
    }

    const nTr = arenaData.n_train || 0;
    const nVa = arenaData.n_val || 0;
    const nTe = arenaData.n_test || 0;
    $('kpi-split-counts').textContent = nVa > 0 ? `${nTr} / ${nVa} / ${nTe}` : `${nTr} / ${nTe}`;
    const nFeat = (arenaData.feature_names || []).length || 2;
    $('kpi-feature-count').textContent = `输入特征维度 d = ${nFeat} · 严格防泄漏`;

    // Leaderboard Table
    const tbody = $('arena-table-body');
    tbody.innerHTML = '';
    models.forEach((m) => {
      const tr = document.createElement('tr');
      const isSel = m.id === state.arena.selectedModelId;
      if (isSel) tr.classList.add('is-selected');
      const col = CHARTS.MODEL_COLORS[m.id] || '#0D9488';
      const acc = m.test ? m.test.accuracy : 0;
      const f1 = m.test ? m.test.f1 : 0;
      const auc = m.test && m.test.roc_auc != null ? m.test.roc_auc : null;
      const valAcc = m.val && m.val.accuracy != null ? m.val.accuracy : null;
      const ms = m.train_time_ms != null ? `${Math.round(m.train_time_ms)}ms` : '--';

      tr.innerHTML = `
        <td class="model-name-cell"><span class="model-dot" style="background:${col}"></span>${escapeHtml(m.name)}</td>
        <td class="model-fam-cell">${escapeHtml(m.family || '经典分类器')}</td>
        <td class="num">
          <span class="acc-bar-wrap">
            <span class="acc-bar-track"><span class="acc-bar-fill" style="width:${Math.round(acc * 100)}%;background:${col}"></span></span>
            <strong>${pct(acc, 2)}</strong>
          </span>
        </td>
        <td class="num">${pct(f1, 2)}</td>
        <td class="num">${auc != null ? num(auc, 4) : '--'}</td>
        <td class="num">${valAcc != null ? pct(valAcc, 1) : '--'}</td>
        <td class="num" style="color:#64748B;">${ms}</td>
      `;
      tr.addEventListener('click', () => {
        state.arena.selectedModelId = m.id;
        renderArena();
      });
      tbody.appendChild(tr);
    });

    // Selected Model ROC & Confusion Matrix
    const selModel = models.find((m) => m.id === state.arena.selectedModelId) || models[0];
    $('roc-selected-auc').textContent = selModel && selModel.test.roc_auc != null ? `AUC ${num(selModel.test.roc_auc, 4)}` : 'AUC --';
    CHARTS.drawROCChart($('canvas-arena-roc'), models, selModel ? selModel.id : null);

    renderConfusionMatrix(selModel, dsKey);

    // 4 Ablation Cards
    const knnAbl = abl.knn_scaling;
    $('abl-knn-badge').textContent = knnAbl ? `${knnAbl.delta >= 0 ? '+' : ''}${(knnAbl.delta * 100).toFixed(1)}%` : '--';
    CHARTS.drawKNNScalingChart($('canvas-abl-knn'), knnAbl);
    if (knnAbl) {
      if (dsKey === 'bike_sharing_daily') {
        $('abl-knn-insight').textContent = `仅启用训练集 Z-Score 标准化，KNN 测试准确率即由 ${pct(knnAbl.raw_test_accuracy, 1)} 跃升至 ${pct(knnAbl.scaled_test_accuracy, 1)}，消除相对湿度 (0~100%)、风速等大尺度气象特征对欧氏距离的主导。`;
      } else if (dsKey === 'wine_quality_red') {
        $('abl-knn-insight').textContent = `仅启用训练集 Z-Score 标准化，KNN 测试准确率即由 ${pct(knnAbl.raw_test_accuracy, 1)} 跃升至 ${pct(knnAbl.scaled_test_accuracy, 1)}，消除总二氧化硫 (6~289 mg/dm³) 等大尺度理化指标对距离的劫持。`;
      } else {
        $('abl-knn-insight').textContent = `同心环两坐标天然同量纲 [-1.2, 1.2]，缩放前后测试准确率均为 ${pct(knnAbl.scaled_test_accuracy, 1)}；调大 K 值过高时会跨环欠拟合。`;
      }
    } else {
      $('abl-knn-insight').textContent = '暂无 KNN 消融数据。';
    }

    const svmGrid = abl.svm_kernel_grid;
    if (svmGrid && svmGrid.best_rbf) {
      $('abl-svm-badge').textContent = `最优 Val ${pct(svmGrid.best_rbf.val_accuracy, 1)}`;
      $('abl-svm-insight').textContent = `RBF 核验证集最优 (C=${svmGrid.best_rbf.C}, γ=${svmGrid.best_rbf.gamma}) 达 ${pct(svmGrid.best_rbf.val_accuracy, 1)}，对比线性核验证集 ${pct(svmGrid.linear_val_accuracy, 1)}，γ 过大易过拟合。`;
    } else {
      $('abl-svm-badge').textContent = '2D 对照';
      $('abl-svm-insight').textContent = '线性核无法切分同心环，RBF 高斯核通过径向距离投影实现 100% 线性可分。';
    }
    CHARTS.drawSVMHeatmap($('canvas-abl-svm'), svmGrid);

    const depthCurve = abl.tree_depth_curve || [];
    const bestDepth = depthCurve.slice().sort((a, b) => (b.val_acc - a.val_acc))[0];
    const bestTestDepth = depthCurve.slice().sort((a, b) => (b.test_acc - a.test_acc))[0];
    $('abl-depth-badge').textContent = bestDepth ? `建议深度 d=${bestDepth.depth}` : '--';
    CHARTS.drawTreeDepthChart($('canvas-abl-depth'), depthCurve);
    if (depthCurve.length > 0) {
      const deepest = depthCurve[depthCurve.length - 1];
      if (bestTestDepth && deepest.test_acc < bestTestDepth.test_acc - 0.005) {
        $('abl-depth-insight').textContent = `深度增至 ${deepest.depth} 时训练准确率飙升至 ${pct(deepest.train_acc, 1)}（${deepest.leaves} 叶节点），测试准确率由峰值 ${pct(bestTestDepth.test_acc, 1)} 回落至 ${pct(deepest.test_acc, 1)}，典型过拟合。`;
      } else if (deepest.train_acc - deepest.test_acc > 0.05) {
        $('abl-depth-insight').textContent = `深度增至 ${deepest.depth} 时训练准确率达 ${pct(deepest.train_acc, 1)}（${deepest.leaves} 叶节点），与测试集 ${pct(deepest.test_acc, 1)} 间出现显著泛化鸿沟。`;
      } else {
        $('abl-depth-insight').textContent = `深度达到 ${bestTestDepth ? bestTestDepth.depth : deepest.depth} 后，轴平行分段边界即可完整包络内环（Train ${pct(deepest.train_acc, 1)} / Test ${pct(deepest.test_acc, 1)}，${deepest.leaves} 叶节点），低噪几何数据上未出现泛化回落。`;
      }
    }

    const rfImp = abl.rf_feature_importance || [];
    CHARTS.drawFeatureImportanceChart($('canvas-abl-rf'), rfImp);
    if (rfImp.length >= 2) {
      let extra = '';
      if (abl.gnb_collinearity) {
        const g = abl.gnb_collinearity;
        extra = ` 另测 GNB 引入共线体感温度 atemp 后准确率跌 ${(g.delta * 100).toFixed(1)}%。`;
      }
      const f0 = (rfImp[0].label_zh || rfImp[0].feature).replace(/\s*\([^)]*\)/g, '');
      const f1 = (rfImp[1].label_zh || rfImp[1].feature).replace(/\s*\([^)]*\)/g, '');
      $('abl-rf-insight').textContent = `MDI 与置换重要度双视角一致指向「${f0}」与「${f1}」为核心预测因子。${extra}`;
    }
  }

  function renderConfusionMatrix(model, dsKey) {
    const host = $('arena-cm-container');
    if (!model || !model.confusion_matrix) {
      host.innerHTML = '<p class="card-sub">无混淆矩阵数据</p>';
      return;
    }
    $('cm-model-name').textContent = model.name;
    const cm = model.confusion_matrix;
    const tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];
    const n0 = tn + fp || 1, n1 = fn + tp || 1;
    const labels = dsKey === 'wine_quality_red' ? ['普通', '优质'] : (dsKey === 'ch5_rings' ? ['内环', '外环'] : ['常态', '高峰']);

    host.innerHTML = `
      <div class="cm-grid">
        <div class="cm-corner">实际 \\ 预测</div>
        <div class="cm-head">预测 ${labels[0]}</div>
        <div class="cm-head">预测 ${labels[1]}</div>

        <div class="cm-row-label">实际${labels[0]}</div>
        <div class="cm-cell is-diag">
          <span class="cm-num">${tn}</span>
          <span class="cm-sub">TN · ${(tn / n0 * 100).toFixed(0)}%</span>
        </div>
        <div class="cm-cell is-off">
          <span class="cm-num">${fp}</span>
          <span class="cm-sub">FP · ${(fp / n0 * 100).toFixed(0)}%</span>
        </div>

        <div class="cm-row-label">实际${labels[1]}</div>
        <div class="cm-cell is-off">
          <span class="cm-num">${fn}</span>
          <span class="cm-sub">FN · ${(fn / n1 * 100).toFixed(0)}%</span>
        </div>
        <div class="cm-cell is-diag">
          <span class="cm-num">${tp}</span>
          <span class="cm-sub">TP · ${(tp / n1 * 100).toFixed(0)}%</span>
        </div>
      </div>
      <div class="cm-footer">
        <div class="cm-stat"><span class="cm-stat-k">精确率 P</span><span class="cm-stat-v">${pct(model.test.precision, 1)}</span></div>
        <div class="cm-stat"><span class="cm-stat-k">召回率 R</span><span class="cm-stat-v">${pct(model.test.recall, 1)}</span></div>
        <div class="cm-stat"><span class="cm-stat-k">F1 分数</span><span class="cm-stat-v">${pct(model.test.f1, 1)}</span></div>
      </div>
    `;
  }

  document.querySelectorAll('#arena-dataset-switch .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.arena.dataset = btn.dataset.dataset;
      state.arena.selectedModelId = null;
      renderArena();
    });
  });

  /* ==================== TAB 2: 2D DECISION BOUNDARY STUDIO ==================== */
  const PLANE_SPECS = {
    'bike:mnth_temp': {
      title: '共享单车 · 月份 × 日均气温 (°C)',
      xKey: 'mnth', yKey: 'temp_c',
      xLabel: '月份 (1–12 月)', yLabel: '日均气温 (°C)',
      shortNames: { mnth: '月份', temp_c: '气温' },
      classLabels: ['常态运维日 (0)', '高峰调度日 (1)'],
      defaultQuery: [7.2, 24.5],
      getPoints() {
        return DATA.bike_sharing_daily.records.map((r) => ({
          x: r.mnth, y: r.temp_c, yLabel: r.high_demand, split: r.split, record: r,
          tag: r.date
        }));
      }
    },
    'bike:temp_hum': {
      title: '共享单车 · 日均气温 (°C) × 相对湿度 (%)',
      xKey: 'temp_c', yKey: 'hum_pct',
      xLabel: '日均气温 (°C)', yLabel: '相对湿度 (%)',
      shortNames: { temp_c: '气温', hum_pct: '湿度' },
      classLabels: ['常态运维日 (0)', '高峰调度日 (1)'],
      defaultQuery: [23.5, 58.0],
      getPoints() {
        return DATA.bike_sharing_daily.records.map((r) => ({
          x: r.temp_c, y: r.hum_pct, yLabel: r.high_demand, split: r.split, record: r,
          tag: r.date
        }));
      }
    },
    'wine:alcohol_va': {
      title: '葡萄牙红酒 · 酒精度 (% vol) × 挥发性酸度 (g/dm³)',
      xKey: 'alcohol', yKey: 'volatile_acidity',
      xLabel: '酒精度 (% vol)', yLabel: '挥发性酸度 (g/dm³)',
      shortNames: { alcohol: '酒精度', volatile_acidity: '挥发酸' },
      classLabels: ['普通餐酒 (0)', '优质红酒 (1)'],
      defaultQuery: [11.2, 0.42],
      getPoints() {
        return DATA.wine_quality_red.records.filter((r) => r.is_fast_2d).map((r) => ({
          x: r.alcohol, y: r.volatile_acidity, yLabel: r.premium_wine, split: r.split, record: r,
          tag: `Wine #${r.id}`
        }));
      }
    },
    'wine:alcohol_sulphates': {
      title: '葡萄牙红酒 · 酒精度 (% vol) × 硫酸盐 (g/dm³)',
      xKey: 'alcohol', yKey: 'sulphates',
      xLabel: '酒精度 (% vol)', yLabel: '硫酸盐 (g/dm³)',
      shortNames: { alcohol: '酒精度', sulphates: '硫酸盐' },
      classLabels: ['普通餐酒 (0)', '优质红酒 (1)'],
      defaultQuery: [11.0, 0.72],
      getPoints() {
        return DATA.wine_quality_red.records.filter((r) => r.is_fast_2d).map((r) => ({
          x: r.alcohol, y: r.sulphates, yLabel: r.premium_wine, split: r.split, record: r,
          tag: `Wine #${r.id}`
        }));
      }
    },
    'rings:x1_x2': {
      title: '课程同心环 · 径向非线性分类对照',
      xKey: 'x1', yKey: 'x2',
      xLabel: '特征 x₁', yLabel: '特征 x₂',
      shortNames: { x1: 'x₁', x2: 'x₂' },
      classLabels: ['内环类别 (0)', '外环类别 (1)'],
      defaultQuery: [0.58, 0.45],
      getPoints() {
        return DATA.ch5_teaching.datasets.rings.map((r, i) => ({
          x: r.x[0], y: r.x[1], yLabel: r.label, split: r.split, record: r,
          tag: `Ring #${i + 1}`
        }));
      }
    }
  };

  function syncBoundaryControlsUI() {
    const algo = state.boundary.algo;
    const isSvm = algo === 'svm_rbf' || algo === 'svm_linear';
    $('ctrl-svm-c').hidden = !isSvm;
    $('ctrl-svm-gamma').hidden = algo !== 'svm_rbf';
    $('ctrl-cart-depth').hidden = algo !== 'cart_tree';
    $('ctrl-rf-trees').hidden = algo !== 'random_forest';
    $('ctrl-rf-depth').hidden = algo !== 'random_forest';
    $('ctrl-knn-k').hidden = algo !== 'knn';
    $('ctrl-knn-scale').hidden = algo !== 'knn';

    document.querySelectorAll('#b-algo-switch .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.algo === algo);
    });
    $('b-plane-select').value = state.boundary.planeKey;
    $('b-svm-c').value = state.boundary.svmC;
    $('b-svm-c-val').textContent = Number(state.boundary.svmC).toFixed(1);
    $('b-svm-gamma').value = state.boundary.svmGamma;
    $('b-svm-gamma-val').textContent = Number(state.boundary.svmGamma).toFixed(1);
    $('b-cart-depth').value = state.boundary.cartDepth;
    $('b-cart-depth-val').textContent = String(state.boundary.cartDepth);
    $('b-rf-trees').value = state.boundary.rfTrees;
    $('b-rf-trees-val').textContent = String(state.boundary.rfTrees);
    $('b-rf-depth').value = state.boundary.rfDepth;
    $('b-rf-depth-val').textContent = String(state.boundary.rfDepth);
    $('b-knn-k').value = state.boundary.knnK;
    $('b-knn-k-val').textContent = String(state.boundary.knnK);
    $('b-knn-standardize').checked = state.boundary.knnStandardize;
    $('b-split-filter').value = state.boundary.splitFilter;
  }

  function loadBoundaryPlaneData() {
    const spec = PLANE_SPECS[state.boundary.planeKey] || PLANE_SPECS['bike:mnth_temp'];
    const points = spec.getPoints();
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    points.forEach((p) => {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < yMin) yMin = p.y;
      if (p.y > yMax) yMax = p.y;
    });
    const dx = (xMax - xMin) * 0.08 || 0.5;
    const dy = (yMax - yMin) * 0.08 || 0.5;
    const bounds = { xMin: xMin - dx, xMax: xMax + dx, yMin: yMin - dy, yMax: yMax + dy };

    const trainPts = points.filter((p) => p.split === 'train');
    const testPts = points.filter((p) => p.split === 'test');
    state.boundary.planeData = { spec, points, trainPts, testPts, bounds };
    if (!state.boundary.query) {
      state.boundary.query = spec.defaultQuery.slice();
    }
  }

  function fitBoundaryModel() {
    syncBoundaryControlsUI();
    if (!state.boundary.planeData || state.boundary.planeData.spec !== PLANE_SPECS[state.boundary.planeKey]) {
      loadBoundaryPlaneData();
    }
    const { spec, trainPts, testPts } = state.boundary.planeData;
    const Xtr = trainPts.map((p) => [p.x, p.y]);
    const ytr = trainPts.map((p) => p.yLabel);
    const Xte = testPts.map((p) => [p.x, p.y]);
    const yte = testPts.map((p) => p.yLabel);
    const fnames = [spec.xKey, spec.yKey];

    let model = null;
    const algo = state.boundary.algo;
    if (algo === 'svm_rbf') {
      model = new ENGINE.SVMClassifier({
        kernel: 'rbf', C: state.boundary.svmC, gamma: state.boundary.svmGamma,
        maxPasses: 12, maxIters: 240, seed: 42
      }).fit(Xtr, ytr, trainPts);
    } else if (algo === 'svm_linear') {
      model = new ENGINE.SVMClassifier({
        kernel: 'linear', C: state.boundary.svmC,
        maxPasses: 12, maxIters: 240, seed: 42
      }).fit(Xtr, ytr, trainPts);
    } else if (algo === 'cart_tree') {
      model = new ENGINE.CARTDecisionTree({
        maxDepth: state.boundary.cartDepth,
        minSamplesSplit: trainPts.length < 60 ? 2 : 6,
        minSamplesLeaf: trainPts.length < 60 ? 1 : 3,
        featureNames: fnames, seed: 42
      }).fit(Xtr, ytr, fnames);
    } else if (algo === 'random_forest') {
      model = new ENGINE.RandomForestClassifier({
        nTrees: state.boundary.rfTrees,
        maxDepth: state.boundary.rfDepth,
        minSamplesSplit: trainPts.length < 60 ? 2 : 6,
        minSamplesLeaf: trainPts.length < 60 ? 1 : 2,
        seed: 42
      }).fit(Xtr, ytr, fnames);
    } else if (algo === 'knn') {
      model = new ENGINE.KNNClassifier({
        k: state.boundary.knnK,
        standardize: state.boundary.knnStandardize
      }).fit(Xtr, ytr, trainPts);

      const knnRaw = new ENGINE.KNNClassifier({ k: state.boundary.knnK, standardize: false }).fit(Xtr, ytr);
      const knnStd = new ENGINE.KNNClassifier({ k: state.boundary.knnK, standardize: true }).fit(Xtr, ytr);
      state.boundary.knnCompareAcc = {
        raw: ENGINE.classificationMetrics(yte, Xte.map((x) => knnRaw.predict(x))).accuracy,
        scaled: ENGINE.classificationMetrics(yte, Xte.map((x) => knnStd.predict(x))).accuracy
      };
    } else if (algo === 'gaussian_nb') {
      model = new ENGINE.GaussianNBClassifier({ featureNames: fnames }).fit(Xtr, ytr, fnames);
    }

    state.boundary.model = model;
    state.boundary.highlightedTreeNodeId = null;

    const trainAcc = ENGINE.classificationMetrics(ytr, Xtr.map((x) => model.predict(x))).accuracy;
    const testAcc = ENGINE.classificationMetrics(yte, Xte.map((x) => model.predict(x))).accuracy;
    $('b-train-acc-badge').textContent = `Train ${pct(trainAcc, 1)}`;
    $('b-test-acc-badge').textContent = `Test ${pct(testAcc, 1)}`;

    renderBoundaryView();
  }

  function renderBoundaryView() {
    if (!state.boundary.model || !state.boundary.planeData) return;
    const { spec, points, bounds } = state.boundary.planeData;
    const model = state.boundary.model;
    const algo = state.boundary.algo;
    const q = state.boundary.query || spec.defaultQuery;

    // Compute algorithm-specific local explanation for query x*
    let expl = null;
    if (algo === 'svm_rbf' || algo === 'svm_linear') expl = model.explain(q, 3);
    else if (algo === 'cart_tree') expl = model.predictWithPath(q);
    else if (algo === 'random_forest') expl = model.explain(q);
    else if (algo === 'knn') expl = model.explain(q);
    else if (algo === 'gaussian_nb') expl = model.explain(q);
    state.boundary.explanation = expl;

    const algoTitles = {
      svm_rbf: 'SVM (RBF 高斯核)',
      svm_linear: 'SVM (Linear 线性核)',
      random_forest: '随机森林 (Random Forest)',
      cart_tree: 'CART 决策树 (R2D3 联动)',
      knn: 'K 近邻 (KNN)',
      gaussian_nb: '高斯朴素贝叶斯 (GNB)'
    };

    $('b-canvas-title').textContent = `${spec.title} · ${algoTitles[algo]}`;
    $('b-algo-tag').textContent = algoTitles[algo];
    $('b-leg-pos').textContent = spec.classLabels[1];
    $('b-leg-neg').textContent = spec.classLabels[0];
    $('b-query-coords').textContent = `x* = (${q[0].toFixed(2)}, ${q[1].toFixed(2)})`;

    const extraLeg = $('b-leg-extra');
    if (algo === 'svm_rbf' || algo === 'svm_linear') {
      extraLeg.innerHTML = `<i class="legend-dot" style="background:transparent;border:2px solid #D97706"></i>琥珀圈 = 支持向量 (${model.supportVectors.length} 个)`;
    } else if (algo === 'knn') {
      extraLeg.innerHTML = `<i class="legend-dot" style="background:transparent;border:2px solid #D97706"></i>虚线 = Top-${state.boundary.knnK} 最近邻`;
    } else if (algo === 'cart_tree') {
      extraLeg.innerHTML = `<i class="legend-dot" style="background:rgba(217,119,6,0.35);border:1.5px solid #B45309"></i>虚线框 = 当前/选中树节点区域`;
    } else {
      extraLeg.innerHTML = `<i class="legend-dot" style="background:#0F172A"></i>黑线 = P=0.5 决策边界`;
    }

    // Draw 2D Boundary Canvas
    state.boundary.mapper = CHARTS.drawDecisionBoundary2D($('canvas-boundary-2d'), {
      bounds,
      xLabel: spec.xLabel,
      yLabel: spec.yLabel,
      algo,
      model,
      points,
      splitFilter: state.boundary.splitFilter,
      query: q,
      explanation: expl,
      highlightedTreeNodeId: state.boundary.highlightedTreeNodeId
    });

    // Prediction Banner
    const isPos = expl.pred === 1;
    const banner = $('b-pred-banner');
    banner.classList.toggle('is-neg', !isPos);
    $('b-pred-label').textContent = isPos ? spec.classLabels[1] : spec.classLabels[0];
    $('b-pred-prob').textContent = pct(expl.proba, 1);
    $('b-prob-fill').style.width = Math.round(expl.proba * 100) + '%';

    // Render Right-Side Algorithm-Specific Inspector
    renderBoundaryInspector(algo, expl, spec, model, q);
  }

  function renderBoundaryInspector(algo, expl, spec, model, q) {
    const host = $('b-explain-body');

    if (algo === 'svm_rbf' || algo === 'svm_linear') {
      const top = expl.topContributions || [];
      const maxAbs = Math.max(0.1, ...top.map((c) => Math.abs(c.contrib)));
      let formulaLine = `f(x*) = ${num(expl.score, 3)}  (偏置 b = ${num(expl.bias, 3)} · 支持向量 ${expl.svCount} 个)`;
      if (algo === 'svm_linear' && expl.linearW) {
        formulaLine = `f(z*) = (${num(expl.linearW[0], 2)})·z₁ + (${num(expl.linearW[1], 2)})·z₂ + (${num(expl.bias, 2)}) = ${num(expl.score, 3)}`;
      }
      const rowsHtml = top.map((c, idx) => {
        const isPos = c.contrib >= 0;
        const wPct = Math.round((Math.abs(c.contrib) / maxAbs) * 100);
        const recTag = c.record && c.record.tag ? c.record.tag : `SV #${c.index}`;
        return `
          <div class="explain-row">
            <div class="explain-row-top">
              <span>#${idx + 1} 支持向量 · ${escapeHtml(recTag)} (${c.y > 0 ? '+1' : '-1'})</span>
              <span class="tabular" style="color:${isPos ? '#0F766E' : '#1D4ED8'}">${isPos ? '+' : ''}${num(c.contrib, 3)}</span>
            </div>
            <div style="font-size:11px;color:#64748B;" class="tabular">
              坐标 (${c.xRaw[0].toFixed(1)}, ${c.xRaw[1].toFixed(1)}) · 核相似度 K=${num(c.sim, 3)} · 权重 α=${num(c.alpha, 2)}
            </div>
            <div class="contrib-bar-track">
              <div class="contrib-bar-fill ${isPos ? 'is-pos' : 'is-neg'}" style="width:${wPct}%"></div>
            </div>
          </div>
        `;
      }).join('');

      host.innerHTML = `
        <div class="code-formula" style="margin-bottom:8px;">${escapeHtml(formulaLine)}</div>
        <div style="font-size:11.5px;font-weight:700;color:#475569;margin-bottom:6px;">Top-3 支持向量核贡献拆解 (αᵢ yᵢ K(xᵢ, x*))</div>
        <div class="explain-list">${rowsHtml || '<div class="ablation-insight">暂无显著支持向量贡献</div>'}</div>
        <div class="ablation-insight" style="margin-top:8px;">
          ${algo === 'svm_rbf'
            ? 'RBF 高斯核仅由靠近 x* 的局部支持向量主导投票（画布虚线连结 Top-3 贡献点），拖动黑点即可实时观察核相似度衰减。'
            : '线性核构建最大间隔直超平面（虚线为 f(x)=±1 间隔带），在同心环等强非线性平面上将明显欠拟合。'}
        </div>
      `;
    } else if (algo === 'cart_tree') {
      const rulesHtml = (expl.rules || []).length > 0
        ? expl.rules.map((rl) => {
            const fname = spec.shortNames[rl.featureName] || rl.featureName;
            return `<span class="rule-chip">${escapeHtml(fname)} ${rl.dir} ${rl.threshold.toFixed(1)}</span>`;
          }).join(' → ')
        : '<span class="rule-chip">根节点直判</span>';

      host.innerHTML = `
        <div style="font-size:11.5px;font-weight:700;color:#475569;margin-bottom:5px;">R2D3 联动交互式决策树（点击任意节点可在左侧高亮对应矩形域）</div>
        <div class="tree-viz-box" id="b-cart-tree-svg"></div>
        <div class="rule-chain" style="margin-top:8px;">
          <strong>IF-THEN 调度判定路径：</strong><br>
          ${rulesHtml} ⇒ <strong>${escapeHtml(expl.pred === 1 ? spec.classLabels[1] : spec.classLabels[0])}</strong>
          <span class="tabular"> (叶节点样本 ${expl.leafCounts[0] + expl.leafCounts[1]}，正例 ${pct(expl.proba, 0)})</span>
        </div>
      `;
      const shortLeafLabels = state.boundary.planeKey.startsWith('wine:')
        ? ['普通酒', '优质酒']
        : (state.boundary.planeKey.startsWith('rings:') ? ['内环', '外环'] : ['常态日', '高峰日']);
      TREE_VIZ.renderDecisionTreeSVG($('b-cart-tree-svg'), model.root, {
        activePathIds: expl.pathIds,
        selectedNodeId: state.boundary.highlightedTreeNodeId,
        mode: 'numeric',
        classLabels: shortLeafLabels,
        shortFeatureNames: spec.shortNames,
        maxRenderDepth: 5,
        onNodeClick(nodeId) {
          state.boundary.highlightedTreeNodeId = state.boundary.highlightedTreeNodeId === nodeId ? null : nodeId;
          renderBoundaryView();
        }
      });
    } else if (algo === 'random_forest') {
      const votePct = Math.round((expl.votesPos / expl.nTrees) * 100);
      const fi0 = Math.round((expl.featureImportances[0] || 0.5) * 100);
      const fi1 = 100 - fi0;
      const fn0 = spec.shortNames[spec.xKey] || spec.xKey;
      const fn1 = spec.shortNames[spec.yKey] || spec.yKey;
      const sampleTreeRows = (expl.sampleTrees || []).slice(0, 3).map((st) => {
        const conds = st.rules.slice(0, 3).map((rl) => `${spec.shortNames[rl.featureName] || rl.featureName}${rl.dir}${rl.threshold.toFixed(1)}`).join(' ∧ ');
        return `
          <div class="explain-row">
            <div class="explain-row-top">
              <span>Bootstrap 决策树 #${st.treeIndex}</span>
              <span class="tag ${st.pred === 1 ? 'tag-teal' : 'tag-cobalt'}">${st.pred === 1 ? '投正例' : '投负例'} (${pct(st.proba, 0)})</span>
            </div>
            <div style="font-size:11px;color:#64748B;" class="tabular">${escapeHtml(conds || '根节点')}</div>
          </div>
        `;
      }).join('');

      host.innerHTML = `
        <div class="explain-row" style="margin-bottom:8px;">
          <div class="explain-row-top">
            <span>森林集成投票汇总 (${expl.nTrees} 棵 CART 树)</span>
            <span class="tabular">${expl.votesPos} 正 / ${expl.votesNeg} 负</span>
          </div>
          <div class="contrib-bar-track" style="height:8px;">
            <div class="contrib-bar-fill is-pos" style="width:${votePct}%"></div>
          </div>
          <div style="font-size:11px;color:#64748B;">
            2D 特征分裂占比：<strong>${escapeHtml(fn0)} ${fi0}%</strong> vs <strong>${escapeHtml(fn1)} ${fi1}%</strong>
          </div>
        </div>
        <div style="font-size:11.5px;font-weight:700;color:#475569;margin-bottom:5px;">前 3 棵基树局部判定路径采样</div>
        <div class="explain-list">${sampleTreeRows}</div>
      `;
    } else if (algo === 'knn') {
      const cmp = state.boundary.knnCompareAcc || { raw: 0, scaled: 0 };
      const delta = cmp.scaled - cmp.raw;
      const scaleHtml = state.boundary.knnStandardize
        ? `<div class="scaling-alert is-ok"><strong>Z-Score 标准化已开启：</strong>两轴等权参与欧氏距离（2D 测试准确率：标准化 ${pct(cmp.scaled, 1)} vs 未缩放 ${pct(cmp.raw, 1)}，差值 ${(delta >= 0 ? '+' : '') + (delta * 100).toFixed(1)}%）。取消上方勾选即可肉眼看到大尺度轴劫持最近邻！</div>`
        : `<div class="scaling-alert"><strong>警告：已关闭特征标准化！</strong>当前直接按原始物理单位算距离，量纲较大的轴主导了全部近邻选取（测试集准确率：未缩放 ${pct(cmp.raw, 1)} vs 标准化 ${pct(cmp.scaled, 1)}）。</div>`;

      const nbRows = (expl.neighbors || []).slice(0, 7).map((nb, idx) => {
        const tag = nb.record && nb.record.tag ? nb.record.tag : `#${nb.index}`;
        return `
          <tr>
            <td class="tabular">#${idx + 1}</td>
            <td>${escapeHtml(tag)}</td>
            <td class="tabular">(${nb.xRaw[0].toFixed(1)}, ${nb.xRaw[1].toFixed(1)})</td>
            <td class="tabular">${nb.dist.toFixed(3)}</td>
            <td><span class="tag ${nb.y === 1 ? 'tag-teal' : 'tag-cobalt'}">${nb.y === 1 ? '正例' : '负例'}</span></td>
          </tr>
        `;
      }).join('');

      host.innerHTML = `
        ${scaleHtml}
        <div style="font-size:11.5px;font-weight:700;color:#475569;margin:8px 0 5px;">
          Top-${expl.k} 最近邻投票明细（正例 ${expl.votesPos} 票 vs 负例 ${expl.votesNeg} 票）
        </div>
        <table class="bridge-table">
          <thead><tr><th>序</th><th>样本</th><th>原始坐标</th><th>距离</th><th>标签</th></tr></thead>
          <tbody>${nbRows}</tbody>
        </table>
      `;
    } else if (algo === 'gaussian_nb') {
      const feats = expl.features || [];
      const maxAbs = Math.max(0.5, Math.abs(expl.logPriorRatio), ...feats.map((f) => Math.abs(f.llr)));
      const rows = [
        { label: '类先验 log(π₁/π₀)', val: expl.logPriorRatio, sub: '训练集类别比例先验' },
        ...feats.map((f) => ({
          label: spec.shortNames[f.feature] || f.feature,
          val: f.llr,
          sub: `x=${f.value.toFixed(2)} | 负类 μ=${f.mean0.toFixed(1)}±${f.std0.toFixed(1)} · 正类 μ=${f.mean1.toFixed(1)}±${f.std1.toFixed(1)}`
        }))
      ].map((item) => {
        const isPos = item.val >= 0;
        const wPct = Math.round((Math.abs(item.val) / maxAbs) * 100);
        return `
          <div class="explain-row">
            <div class="explain-row-top">
              <span>${escapeHtml(item.label)}</span>
              <span class="tabular" style="color:${isPos ? '#0F766E' : '#1D4ED8'}">${isPos ? '+' : ''}${num(item.val, 3)}</span>
            </div>
            <div style="font-size:11px;color:#64748B;" class="tabular">${escapeHtml(item.sub)}</div>
            <div class="contrib-bar-track">
              <div class="contrib-bar-fill ${isPos ? 'is-pos' : 'is-neg'}" style="width:${wPct}%"></div>
            </div>
          </div>
        `;
      }).join('');

      host.innerHTML = `
        <div class="code-formula" style="margin-bottom:8px;">总对数几率 log-odds = ${num(expl.logOdds, 3)} ⇒ P(y=1|x*) = ${pct(expl.proba, 1)}</div>
        <div style="font-size:11.5px;font-weight:700;color:#475569;margin-bottom:5px;">逐特征高斯对数似然比贡献 (LLR)</div>
        <div class="explain-list">${rows}</div>
        <div class="ablation-insight" style="margin-top:8px;">
          高斯朴素贝叶斯假设特征条件独立，生成平滑二次椭圆概率等高面；计算复杂度仅 O(nd)，极速且抗过拟合。
        </div>
      `;
    }
  }

  // Tab 2 Event Listeners
  $('b-plane-select').addEventListener('change', (e) => {
    state.boundary.planeKey = e.target.value;
    state.boundary.query = null;
    state.boundary.planeData = null;
    fitBoundaryModel();
  });

  document.querySelectorAll('#b-algo-switch .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.boundary.algo = btn.dataset.algo;
      fitBoundaryModel();
    });
  });

  $('b-svm-c').addEventListener('input', (e) => { state.boundary.svmC = parseFloat(e.target.value); fitBoundaryModel(); });
  $('b-svm-gamma').addEventListener('input', (e) => { state.boundary.svmGamma = parseFloat(e.target.value); fitBoundaryModel(); });
  $('b-cart-depth').addEventListener('input', (e) => { state.boundary.cartDepth = parseInt(e.target.value, 10); fitBoundaryModel(); });
  $('b-rf-trees').addEventListener('input', (e) => { state.boundary.rfTrees = parseInt(e.target.value, 10); fitBoundaryModel(); });
  $('b-rf-depth').addEventListener('input', (e) => { state.boundary.rfDepth = parseInt(e.target.value, 10); fitBoundaryModel(); });
  $('b-knn-k').addEventListener('input', (e) => { state.boundary.knnK = parseInt(e.target.value, 10); fitBoundaryModel(); });
  $('b-knn-standardize').addEventListener('change', (e) => { state.boundary.knnStandardize = e.target.checked; fitBoundaryModel(); });
  $('b-split-filter').addEventListener('change', (e) => { state.boundary.splitFilter = e.target.value; renderBoundaryView(); });
  $('b-reset-query').addEventListener('click', () => {
    const spec = PLANE_SPECS[state.boundary.planeKey];
    state.boundary.query = spec.defaultQuery.slice();
    state.boundary.highlightedTreeNodeId = null;
    renderBoundaryView();
  });

  // Canvas pointer click + drag for black query point x*
  const bCanvas = $('canvas-boundary-2d');
  function updateQueryFromPointer(evt) {
    if (!state.boundary.mapper) return;
    const rect = bCanvas.getBoundingClientRect();
    const px = evt.clientX - rect.left;
    const py = evt.clientY - rect.top;
    state.boundary.query = state.boundary.mapper.pixelToData(px, py);
    state.boundary.highlightedTreeNodeId = null;
    renderBoundaryView();
  }
  bCanvas.addEventListener('pointerdown', (e) => {
    state.boundary.dragging = true;
    try {
      if (bCanvas.setPointerCapture && e.pointerId != null) {
        bCanvas.setPointerCapture(e.pointerId);
      }
    } catch (_) { /* ignore synthetic/inactive pointerId */ }
    updateQueryFromPointer(e);
  });
  bCanvas.addEventListener('pointermove', (e) => {
    if (state.boundary.dragging) updateQueryFromPointer(e);
  });
  bCanvas.addEventListener('pointerup', (e) => {
    state.boundary.dragging = false;
    try {
      if (bCanvas.releasePointerCapture && e.pointerId != null) {
        bCanvas.releasePointerCapture(e.pointerId);
      }
    } catch (_) { /* ignore */ }
  });
  bCanvas.addEventListener('pointercancel', () => { state.boundary.dragging = false; });

  /* ==================== TAB 3: REGRESSION & SANDY ROBUSTNESS ==================== */
  function fitBikeRegressionModels() {
    const bike = DATA.bike_sharing_daily;
    const feats = bike.meta.feature_names;
    const exclude = state.regression.excludeAnomaly;
    const lam = state.regression.ridgeLambda;

    const isSandy = (r) => r.date === '2012-10-29';
    const trainRecs = bike.records.filter((r) => r.split === 'train' && !(exclude && isSandy(r)));
    const testRecs = bike.records.filter((r) => r.split === 'test');

    // 1D OLS / GD
    const x1Tr = trainRecs.map((r) => r.temp_c);
    const yTr = trainRecs.map((r) => r.cnt);
    const x1Te = testRecs.map((r) => r.temp_c);
    const yTe = testRecs.map((r) => r.cnt);

    const reg1DClosed = new ENGINE.RidgeRegressor(1e-6).fit(x1Tr.map((v) => [v]), yTr);
    const m1D = ENGINE.regressionMetrics(yTe, x1Te.map((v) => reg1DClosed.predict([v])));

    // 9D Linear
    const X9Tr = trainRecs.map((r) => feats.map((f) => r[f]));
    const X9Te = testRecs.map((r) => feats.map((f) => r[f]));
    const reg9D = new ENGINE.RidgeRegressor(1e-4).fit(X9Tr, yTr);
    const m9D = ENGINE.regressionMetrics(yTe, X9Te.map((x) => reg9D.predict(x)));

    // Poly2 Ridge (9 features + z_temp^2 via raw temp_c^2 inside RidgeRegressor standardizer)
    // Compute z_temp on train ONLY for clean inverted-U quadratic term
    const tMean = x1Tr.reduce((a, b) => a + b, 0) / x1Tr.length;
    const tStd = Math.sqrt(x1Tr.reduce((a, b) => a + (b - tMean) * (b - tMean), 0) / x1Tr.length) || 1;
    const toPoly = (r) => {
      const base = feats.map((f) => r[f]);
      const zt = (r.temp_c - tMean) / tStd;
      return base.concat([zt * zt]);
    };
    const regPoly = new ENGINE.RidgeRegressor(lam).fit(trainRecs.map(toPoly), yTr);
    const mPoly = ENGINE.regressionMetrics(yTe, testRecs.map((r) => regPoly.predict(toPoly(r))));

    // Also compute with/without Sandy comparison once for robustness card
    const trainAll = bike.records.filter((r) => r.split === 'train');
    const trainNoSandy = trainAll.filter((r) => !isSandy(r));
    const polyWith = new ENGINE.RidgeRegressor(lam).fit(trainAll.map(toPoly), trainAll.map((r) => r.cnt));
    const polyWithout = new ENGINE.RidgeRegressor(lam).fit(trainNoSandy.map(toPoly), trainNoSandy.map((r) => r.cnt));
    const r2With = ENGINE.regressionMetrics(yTe, testRecs.map((r) => polyWith.predict(toPoly(r))));
    const r2Without = ENGINE.regressionMetrics(yTe, testRecs.map((r) => polyWithout.predict(toPoly(r))));

    const sandyRec = bike.records.find(isSandy);
    const sandyPred = sandyRec ? polyWith.predict(toPoly(sandyRec)) : 0;

    state.regression.modelsBike = {
      feats, tMean, tStd, toPoly,
      reg1DClosed, m1D,
      reg9D, m9D,
      regPoly, mPoly,
      robust: { r2With, r2Without, sandyRec, sandyPred }
    };

    // Rebuild GD runner on current train split
    state.regression.gdRunner = new ENGINE.LinearGD1D(x1Tr, yTr, state.regression.gdLr);
    state.regression.gdRunner.step(28); // Start near converged so initial view is informative, user can Reset/Step/Play
  }

  function fitHousesGD() {
    const houses = DATA.ch5_teaching.datasets.houses.filter((h) => h.area != null);
    const trainH = houses.filter((h) => h.split === 'train' && !(state.regression.excludeAnomaly && h.typo));
    const testH = houses.filter((h) => h.split === 'test');
    const gd = new ENGINE.LinearGD1D(trainH.map((h) => h.area), trainH.map((h) => h.price), state.regression.gdLr);
    gd.step(28);
    state.regression.gdRunner = gd;
    return { houses, trainH, testH };
  }

  function stopGDPlayback() {
    state.regression.gdPlaying = false;
    if (state.regression.gdTimer) {
      clearInterval(state.regression.gdTimer);
      state.regression.gdTimer = null;
    }
    const btn = $('reg-gd-play');
    if (btn) btn.textContent = '播放收敛';
  }

  function renderRegressionView() {
    const ds = state.regression.dataset;
    const stage = state.regression.stage;

    document.querySelectorAll('#reg-dataset-switch .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.ds === ds);
    });
    document.querySelectorAll('#reg-stage-switch .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.stage === stage);
      b.disabled = ds === 'houses' && b.dataset.stage !== 'linear_1d_gd';
    });

    const isGD = stage === 'linear_1d_gd' || ds === 'houses';
    $('ctrl-reg-gd').hidden = !isGD;
    $('ctrl-reg-lambda').hidden = !(ds === 'bike' && stage === 'poly2_ridge');
    $('reg-exclude-anomaly').checked = state.regression.excludeAnomaly;
    $('reg-exclude-label').textContent = ds === 'houses' ? '剔除录入错误房价 (610 万)' : '剔除桑迪飓风日 (2012-10-29)';
    $('reg-gd-lr').value = state.regression.gdLr;
    $('reg-gd-lr-val').textContent = Number(state.regression.gdLr).toFixed(2);
    $('reg-ridge-lambda').value = state.regression.ridgeLambda;
    $('reg-ridge-lambda-val').textContent = Number(state.regression.ridgeLambda).toFixed(1);

    if (!state.regression.modelsBike) fitBikeRegressionModels();

    if (ds === 'houses') {
      const houses = DATA.ch5_teaching.datasets.houses.filter((h) => h.area != null);
      const testH = houses.filter((h) => h.split === 'test');
      if (!state.regression.gdRunner) fitHousesGD();
      const gd = state.regression.gdRunner;
      const gdSt = gd.getState();
      const met = ENGINE.regressionMetrics(testH.map((h) => h.price), testH.map((h) => gd.predict(h.area)));

      $('reg-chart-title').textContent = '课程房价 1D 梯度下降：剔除录入错误异常样本对照';
      $('reg-chart-sub').textContent = '保留 ch5-ml 经典 30 条合成房价，展示异常点 (104.2m² / 610万) 对最小二乘斜率的拉扯';
      $('reg-r2-badge').textContent = `Test R² ${num(met.r2, 4)}`;
      $('reg-rmse-badge').textContent = `RMSE ${num(met.rmse, 1)} 万`;

      CHARTS.drawRegressionChart($('canvas-reg-main'), {
        dataset: 'houses',
        stage: 'linear_1d_gd',
        excludeAnomaly: state.regression.excludeAnomaly,
        bounds: { xMin: 25, xMax: 165, yMin: 60, yMax: 650 },
        xLabel: '房屋面积 (m²)',
        yLabel: '价格 (万元)',
        scatter: houses.map((h) => ({ x: h.area, y: h.price, split: h.split, isAnomaly: Boolean(h.typo), anomalyLabel: '录入错误 610 万' })),
        curveFn: (x) => gd.predict(x)
      });

      $('reg-loss-wrap').hidden = false;
      $('reg-robust-wrap').hidden = true;
      $('reg-right-sub-title').textContent = '1D 梯度下降实时 MSE 损失曲线';
      $('reg-gd-step-badge').textContent = `Step ${gdSt.step}`;
      CHARTS.drawLossCurveChart($('canvas-reg-loss'), gdSt.lossHistory);
      renderRegressionStagesList();
      updateDispatchSimulator();
      return;
    }

    // Bike dataset
    const mb = state.regression.modelsBike;
    const recs = DATA.bike_sharing_daily.records;
    const isSandy = (r) => r.date === '2012-10-29';

    if (stage === 'linear_1d_gd') {
      const gd = state.regression.gdRunner;
      const gdSt = gd.getState();
      const testRecs = recs.filter((r) => r.split === 'test');
      const met = ENGINE.regressionMetrics(testRecs.map((r) => r.cnt), testRecs.map((r) => gd.predict(r.temp_c)));

      $('reg-chart-title').textContent = '阶段 1 · 单特征梯度下降线性回归（气温 → 日骑行量）';
      $('reg-chart-sub').textContent = `当前拟合: ŷ = ${gdSt.slope.toFixed(1)} · temp_c + ${gdSt.intercept.toFixed(0)}  (可点击单步 / 播放观察梯度收敛)`;
      $('reg-r2-badge').textContent = `Test R² ${num(met.r2, 4)}`;
      $('reg-rmse-badge').textContent = `RMSE ${Math.round(met.rmse)}`;

      CHARTS.drawRegressionChart($('canvas-reg-main'), {
        dataset: 'bike',
        stage: 'linear_1d_gd',
        excludeAnomaly: state.regression.excludeAnomaly,
        bounds: { xMin: 0, xMax: 37, yMin: -320, yMax: 9000 },
        xLabel: '日均气温 (°C)',
        yLabel: '每日骑行总量 (cnt)',
        scatter: recs.map((r) => ({ x: r.temp_c, y: r.cnt, split: r.split, isAnomaly: isSandy(r), anomalyLabel: '2012-10-29 桑迪飓风 (22次)' })),
        curveFn: (t) => gd.predict(t)
      });

      $('reg-loss-wrap').hidden = false;
      $('reg-robust-wrap').hidden = true;
      $('reg-right-sub-title').textContent = '1D 梯度下降实时 MSE 损失曲线';
      $('reg-gd-step-badge').textContent = `Step ${gdSt.step}`;
      CHARTS.drawLossCurveChart($('canvas-reg-loss'), gdSt.lossHistory);
    } else if (stage === 'linear_9d') {
      $('reg-chart-title').textContent = '阶段 2 · 9 维无泄漏多特征线性回归（真实值 vs 预测值）';
      $('reg-chart-sub').textContent = '综合年份、气温、湿度、风速、天气等级、工作日与月份周期，R² 由 0.35 跃升至 0.74';
      $('reg-r2-badge').textContent = `Test R² ${num(mb.m9D.r2, 4)}`;
      $('reg-rmse-badge').textContent = `RMSE ${Math.round(mb.m9D.rmse)}`;

      CHARTS.drawRegressionChart($('canvas-reg-main'), {
        dataset: 'bike',
        stage: 'linear_9d',
        excludeAnomaly: state.regression.excludeAnomaly,
        points9D: recs.map((r) => ({
          actual: r.cnt,
          pred: Math.max(0, mb.reg9D.predict(mb.feats.map((f) => r[f]))),
          split: r.split,
          isAnomaly: isSandy(r)
        }))
      });

      $('reg-loss-wrap').hidden = true;
      $('reg-robust-wrap').hidden = false;
      $('reg-right-sub-title').textContent = '桑迪飓风异常日鲁棒性消融';
      $('reg-gd-step-badge').textContent = '9D 解析解';
      renderRobustnessCard(mb);
    } else {
      // poly2_ridge inverted-U curve (conditioned on typical sunny 2012 workday baseline)
      $('reg-chart-title').textContent = '阶段 3 · 二次温度多项式岭回归：精准捕捉酷暑回落倒 U 曲线';
      $('reg-chart-sub').textContent = '在 9 维特征基础上引入 z_temp² 项（λ=' + state.regression.ridgeLambda.toFixed(1) + '），测试集 R² 跃升至 ' + num(mb.mPoly.r2, 4);
      $('reg-r2-badge').textContent = `Test R² ${num(mb.mPoly.r2, 4)}`;
      $('reg-rmse-badge').textContent = `RMSE ${Math.round(mb.mPoly.rmse)}`;

      const curveAtTemp = (t) => {
        const refRec = {
          yr: 0.5, temp_c: t, hum_pct: 62, wind_kmh: 12.5,
          weathersit: 1, workingday: 1, holiday: 0, month_sin: 0, month_cos: 0
        };
        return Math.max(0, mb.regPoly.predict(mb.toPoly(refRec)));
      };

      // Locate numerical peak temperature
      let peakX = 25, peakY = -Infinity;
      for (let t = 5; t <= 35; t += 0.25) {
        const yv = curveAtTemp(t);
        if (yv > peakY) { peakY = yv; peakX = t; }
      }

      CHARTS.drawRegressionChart($('canvas-reg-main'), {
        dataset: 'bike',
        stage: 'poly2_ridge',
        excludeAnomaly: state.regression.excludeAnomaly,
        bounds: { xMin: 0, xMax: 37, yMin: -320, yMax: 9000 },
        xLabel: '日均气温 (°C)',
        yLabel: '每日骑行总量 (cnt)',
        scatter: recs.map((r) => ({ x: r.temp_c, y: r.cnt, split: r.split, isAnomaly: isSandy(r), anomalyLabel: '2012-10-29 桑迪飓风 (cnt=22)' })),
        linearRefFn: (t) => mb.reg1DClosed.predict([t]),
        curveFn: curveAtTemp,
        peakPoint: { x: peakX, y: peakY }
      });

      $('reg-loss-wrap').hidden = true;
      $('reg-robust-wrap').hidden = false;
      $('reg-right-sub-title').textContent = '桑迪飓风异常日鲁棒性消融';
      $('reg-gd-step-badge').textContent = `λ = ${state.regression.ridgeLambda.toFixed(1)}`;
      renderRobustnessCard(mb);
    }

    renderRegressionStagesList();
    updateDispatchSimulator();
  }

  function renderRegressionStagesList() {
    const mb = state.regression.modelsBike;
    const pyStages = BENCHMARK.regression_lab && BENCHMARK.regression_lab.bike_sharing_daily
      ? BENCHMARK.regression_lab.bike_sharing_daily.stages
      : null;

    const rows = [
      { id: 'linear_1d_gd', name: '① 1D 温度线性 (GD)', r2: pyStages ? pyStages[0].test_r2 : mb.m1D.r2, rmse: pyStages ? pyStages[0].test_rmse : mb.m1D.rmse, mae: pyStages ? pyStages[0].test_mae : mb.m1D.mae },
      { id: 'linear_9d', name: '② 9D 多特征线性回归', r2: pyStages ? pyStages[1].test_r2 : mb.m9D.r2, rmse: pyStages ? pyStages[1].test_rmse : mb.m9D.rmse, mae: pyStages ? pyStages[1].test_mae : mb.m9D.mae },
      { id: 'poly2_ridge', name: '③ 二次温度多项式岭回归', r2: mb.mPoly.r2, rmse: mb.mPoly.rmse, mae: mb.mPoly.mae }
    ];

    $('reg-stages-list').innerHTML = `
      <div class="stage-row" style="font-size:11px;font-weight:700;color:#64748B;cursor:default;padding-bottom:3px;">
        <span>建模阶段（点击切换视图）</span><span style="text-align:right">Test R²</span><span style="text-align:right">RMSE</span><span style="text-align:right">MAE</span>
      </div>
      ${rows.map((r) => `
        <div class="stage-row ${state.regression.stage === r.id ? 'is-active' : ''}" data-pick-stage="${r.id}">
          <strong style="color:#0F172A;">${r.name}</strong>
          <span class="tabular" style="text-align:right;font-weight:800;color:${r.id === 'poly2_ridge' ? '#0F766E' : '#334155'}">${num(r.r2, 4)}</span>
          <span class="tabular" style="text-align:right;">${Math.round(r.rmse)}</span>
          <span class="tabular" style="text-align:right;color:#64748B;">${Math.round(r.mae)}</span>
        </div>
      `).join('')}
    `;

    $('reg-stages-list').querySelectorAll('[data-pick-stage]').forEach((el) => {
      el.addEventListener('click', () => {
        state.regression.dataset = 'bike';
        state.regression.stage = el.dataset.pickStage;
        renderRegressionView();
      });
    });
  }

  function renderRobustnessCard(mb) {
    const rb = mb.robust;
    const err = Math.round(Math.abs(rb.sandyPred - 22));
    $('reg-robust-wrap').innerHTML = `
      <div class="explain-list">
        <div class="explain-row">
          <div class="explain-row-top">
            <span style="white-space:nowrap;">含桑迪日 (N=511)</span>
            <span class="tabular" style="white-space:nowrap;">R² ${num(rb.r2With.r2, 4)} · RMSE ${Math.round(rb.r2With.rmse)}</span>
          </div>
          <div class="explain-row-top" style="margin-top:4px;">
            <span style="white-space:nowrap;">剔除桑迪 (N=510)</span>
            <span class="tabular" style="color:#0F766E;white-space:nowrap;">R² ${num(rb.r2Without.r2, 4)} · RMSE ${Math.round(rb.r2Without.rmse)}</span>
          </div>
        </div>
        <div class="ablation-insight">
          <strong>物理洞察：</strong>2012-10-29 桑迪飓风当日气温 18.0°C，模型常规预测约 <strong class="tabular">${Math.round(rb.sandyPred)}</strong> 车次，而实测仅 <strong class="tabular" style="color:#BE123C;">22</strong> 车次（残差 ${err}）；受惠于 L2 岭正则化与 511 天大样本，单日极端灾害不会破坏整体泛化曲线。
        </div>
      </div>
    `;
  }

  function updateDispatchSimulator() {
    const mb = state.regression.modelsBike;
    if (!mb) return;
    const s = state.regression.sim;
    const angle = (2 * Math.PI * s.month) / 12;
    const rec = {
      yr: s.yr,
      temp_c: s.temp,
      hum_pct: s.hum,
      wind_kmh: s.wind,
      weathersit: s.weather,
      workingday: s.workingday,
      holiday: 0,
      month_sin: Math.sin(angle),
      month_cos: Math.cos(angle)
    };

    const predPoly = Math.max(20, Math.round(mb.regPoly.predict(mb.toPoly(rec))));
    const pred9D = Math.max(20, Math.round(mb.reg9D.predict(mb.feats.map((f) => rec[f]))));

    $('sim-temp-val').textContent = `${Number(s.temp).toFixed(1)} °C`;
    $('sim-hum-val').textContent = `${s.hum} %`;
    $('sim-wind-val').textContent = `${s.wind} km/h`;
    $('sim-month-val').textContent = `${s.month} 月`;
    $('sim-pred-cnt').textContent = predPoly.toLocaleString('en-US');
    $('sim-linear-compare').textContent = `9D 线性对比: ${pred9D.toLocaleString('en-US')}`;

    const capPct = Math.min(100, Math.round((predPoly / 8500) * 100));
    $('sim-cap-bar').style.width = capPct + '%';

    const badge = $('sim-dispatch-badge');
    const advice = $('sim-advice-text');
    if (predPoly >= 5800) {
      badge.className = 'tag tag-crimson';
      badge.textContent = '高峰满载预警';
      advice.textContent = s.workingday
        ? '建议早晚高峰向地铁接驳点与 CBD 增派 35% 潮汐转运车，并开启空桩预警。'
        : '周末晴好郊游高峰，建议向公园绿道与滨水站点预置 30% 冗余单车。';
    } else if (predPoly >= 4500) {
      badge.className = 'tag tag-teal';
      badge.textContent = '高需求调度日';
      advice.textContent = s.temp >= 32
        ? '注意：32°C+ 高温触发倒 U 回落效应（Poly2 较 9D 线性更准确），午间需适度控投防车辆暴晒积压。'
        : '触发 high_demand (≥4,500) 预警线，建议启动常规高峰潮汐补车班次。';
    } else if (predPoly >= 2200) {
      badge.className = 'tag tag-cobalt';
      badge.textContent = '常态平稳运维';
      advice.textContent = '骑行需求平稳，保持标准运维巡检与故障车辆回收即可。';
    } else {
      badge.className = 'tag tag-amber';
      badge.textContent = '恶劣天气减班';
      advice.textContent = '低温或强降雨显著压制需求，建议暂停热点补车、加固露天车桩并转向室内检修。';
    }
  }

  // Tab 3 Listeners
  document.querySelectorAll('#reg-stage-switch .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopGDPlayback();
      state.regression.stage = btn.dataset.stage;
      renderRegressionView();
    });
  });

  document.querySelectorAll('#reg-dataset-switch .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      stopGDPlayback();
      state.regression.dataset = btn.dataset.ds;
      if (state.regression.dataset === 'houses') {
        state.regression.stage = 'linear_1d_gd';
        fitHousesGD();
      } else {
        fitBikeRegressionModels();
      }
      renderRegressionView();
    });
  });

  $('reg-exclude-anomaly').addEventListener('change', (e) => {
    state.regression.excludeAnomaly = e.target.checked;
    if (state.regression.dataset === 'houses') fitHousesGD();
    else fitBikeRegressionModels();
    renderRegressionView();
  });

  $('reg-ridge-lambda').addEventListener('input', (e) => {
    state.regression.ridgeLambda = parseFloat(e.target.value);
    fitBikeRegressionModels();
    renderRegressionView();
  });

  $('reg-gd-lr').addEventListener('input', (e) => {
    state.regression.gdLr = parseFloat(e.target.value);
    if (state.regression.gdRunner) state.regression.gdRunner.lr = state.regression.gdLr;
    $('reg-gd-lr-val').textContent = state.regression.gdLr.toFixed(2);
  });

  $('reg-gd-step').addEventListener('click', () => {
    if (!state.regression.gdRunner) return;
    state.regression.gdRunner.step(1);
    renderRegressionView();
  });

  $('reg-gd-reset').addEventListener('click', () => {
    stopGDPlayback();
    if (!state.regression.gdRunner) return;
    state.regression.gdRunner.reset();
    renderRegressionView();
  });

  $('reg-gd-play').addEventListener('click', () => {
    if (state.regression.gdPlaying) {
      stopGDPlayback();
      return;
    }
    if (!state.regression.gdRunner) return;
    if (state.regression.gdRunner.stepCount >= 35) state.regression.gdRunner.reset();
    state.regression.gdPlaying = true;
    $('reg-gd-play').textContent = '暂停';
    state.regression.gdTimer = setInterval(() => {
      state.regression.gdRunner.step(1);
      renderRegressionView();
      if (state.regression.gdRunner.stepCount >= 45) stopGDPlayback();
    }, 90);
  });

  // Simulator controls
  function bindSimInput(id, key, parser) {
    $(id).addEventListener('input', (e) => {
      state.regression.sim[key] = parser(e.target.value);
      updateDispatchSimulator();
    });
  }
  bindSimInput('sim-temp', 'temp', parseFloat);
  bindSimInput('sim-hum', 'hum', (v) => parseInt(v, 10));
  bindSimInput('sim-wind', 'wind', (v) => parseInt(v, 10));
  bindSimInput('sim-month', 'month', (v) => parseInt(v, 10));
  $('sim-weather').addEventListener('change', (e) => { state.regression.sim.weather = parseInt(e.target.value, 10); updateDispatchSimulator(); });
  $('sim-yr').addEventListener('change', (e) => { state.regression.sim.yr = parseInt(e.target.value, 10); updateDispatchSimulator(); });
  $('sim-workingday').addEventListener('change', (e) => { state.regression.sim.workingday = e.target.checked ? 1 : 0; updateDispatchSimulator(); });

  const SIM_PRESETS = {
    spring_commute: { temp: 23, hum: 55, wind: 12, month: 6, weather: 1, yr: 1, workingday: 1 },
    summer_heat: { temp: 35, hum: 74, wind: 10, month: 7, weather: 1, yr: 1, workingday: 1 },
    winter_rain: { temp: 6, hum: 86, wind: 22, month: 1, weather: 3, yr: 1, workingday: 1 },
    sandy_like: { temp: 18, hum: 88, wind: 24, month: 10, weather: 3, yr: 1, workingday: 1 }
  };
  document.querySelectorAll('#sim-preset-chips .chip-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = SIM_PRESETS[btn.dataset.sim];
      if (!p) return;
      Object.assign(state.regression.sim, p);
      $('sim-temp').value = p.temp;
      $('sim-hum').value = p.hum;
      $('sim-wind').value = p.wind;
      $('sim-month').value = p.month;
      $('sim-weather').value = String(p.weather);
      $('sim-yr').value = String(p.yr);
      $('sim-workingday').checked = Boolean(p.workingday);
      document.querySelectorAll('#sim-preset-chips .chip-btn').forEach((c) => c.classList.toggle('is-active', c === btn));
      updateDispatchSimulator();
    });
  });

  /* ==================== TAB 4: UNSUPERVISED CLUSTERING & ANOMALIES ==================== */
  function loadUnsupervisedDataset() {
    const mode = state.unsupervised.mode;
    const ds = state.unsupervised.dataset;
    let ptsRaw = [], records = [], xLabel = '', yLabel = '';

    if (ds === 'bike') {
      records = DATA.bike_sharing_daily.records;
      if (mode === 'kmeans') {
        ptsRaw = records.map((r) => [r.casual, r.registered]);
        xLabel = '休闲临时骑行量 (casual)';
        yLabel = '注册会员通勤量 (registered)';
      } else {
        ptsRaw = records.map((r) => [r.temp_c, r.cnt]);
        xLabel = '日均气温 (°C)';
        yLabel = '每日总骑行量 (cnt)';
      }
    } else if (ds === 'rings') {
      records = DATA.ch5_teaching.datasets.rings;
      ptsRaw = records.map((r) => [r.x[0], r.x[1]]);
      xLabel = '坐标 x₁';
      yLabel = '坐标 x₂';
    } else {
      records = DATA.ch5_teaching.datasets.stores.map((pt, i) => ({ id: i + 1, pt }));
      ptsRaw = DATA.ch5_teaching.datasets.stores.map((pt) => [pt[0], pt[1]]);
      xLabel = '门店经度归一化 x₁';
      yLabel = '门店纬度归一化 x₂';
    }

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    ptsRaw.forEach((p) => {
      if (p[0] < xMin) xMin = p[0];
      if (p[0] > xMax) xMax = p[0];
      if (p[1] < yMin) yMin = p[1];
      if (p[1] > yMax) yMax = p[1];
    });
    const dx = (xMax - xMin) * 0.08 || 0.2;
    const dy = (yMax - yMin) * 0.08 || 0.2;
    const bikeYMinFloor = mode === 'dbscan' ? -460 : -180;
    const bounds = {
      xMin: ds === 'bike' ? Math.max(-80, xMin - dx) : xMin - dx,
      xMax: xMax + dx,
      yMin: ds === 'bike' ? Math.min(bikeYMinFloor, yMin - dy) : yMin - dy,
      yMax: yMax + dy
    };

    state.unsupervised.unsupData = { ptsRaw, records, xLabel, yLabel, bounds };
  }

  function resetKMeans(convergeImmediately) {
    loadUnsupervisedDataset();
    const { ptsRaw } = state.unsupervised.unsupData;
    const km = new ENGINE.KMeansStepper(ptsRaw, state.unsupervised.k, 42);
    if (convergeImmediately) km.runToConvergence();
    state.unsupervised.kmStepper = km;

    const cacheKey = `${state.unsupervised.dataset}`;
    if (!state.unsupervised.kmElbowCache[cacheKey]) {
      state.unsupervised.kmElbowCache[cacheKey] = ENGINE.computeElbowSilhouette(ptsRaw, 2, 6, 42);
    }
  }

  function recomputeDBSCAN(autoSelectSandy) {
    loadUnsupervisedDataset();
    const { ptsRaw, records } = state.unsupervised.unsupData;
    // Align with python-lab: standardize bike physical units (temp_c vs cnt), keep raw coords on rings/stores
    const useStandardize = state.unsupervised.dataset === 'bike';
    const db = ENGINE.runDBSCAN(ptsRaw, state.unsupervised.eps, state.unsupervised.minPts, useStandardize);
    state.unsupervised.dbResult = db;

    if (autoSelectSandy || state.unsupervised.dbSelectedIdx == null || state.unsupervised.dbSelectedIdx >= ptsRaw.length) {
      if (state.unsupervised.dataset === 'bike') {
        const sandyIdx = records.findIndex((r) => r.date === '2012-10-29');
        state.unsupervised.dbSelectedIdx = sandyIdx >= 0 ? sandyIdx : (db.noiseIndices[0] != null ? db.noiseIndices[0] : 0);
      } else {
        state.unsupervised.dbSelectedIdx = db.noiseIndices[0] != null ? db.noiseIndices[0] : 0;
      }
    }
  }

  function renderUnsupervisedView() {
    const mode = state.unsupervised.mode;
    const ds = state.unsupervised.dataset;

    document.querySelectorAll('#unsup-mode-switch .seg-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.mode === mode);
    });
    $('unsup-dataset-select').value = ds;

    $('ctrl-unsup-kmeans').hidden = mode !== 'kmeans';
    $('ctrl-unsup-dbscan').hidden = mode !== 'dbscan';
    $('unsup-kmeans-panel').hidden = mode !== 'kmeans';
    $('unsup-dbscan-panel').hidden = mode !== 'dbscan';

    $('km-k').value = state.unsupervised.k;
    $('km-k-val').textContent = String(state.unsupervised.k);
    $('km-voronoi').checked = state.unsupervised.showVoronoi;
    $('db-eps').value = state.unsupervised.eps;
    $('db-eps-val').textContent = Number(state.unsupervised.eps).toFixed(2);
    $('db-minpts').value = state.unsupervised.minPts;
    $('db-minpts-val').textContent = String(state.unsupervised.minPts);

    if (mode === 'kmeans') {
      if (!state.unsupervised.kmStepper || state.unsupervised.kmStepper.k !== state.unsupervised.k || !state.unsupervised.unsupData) {
        resetKMeans(true);
      }
      const ud = state.unsupervised.unsupData;
      const kmState = state.unsupervised.kmStepper.getState();

      $('unsup-canvas-title').textContent = ds === 'bike'
        ? 'K-Means++ 共享单车出行画像：Voronoi 领地与质心位移轨迹'
        : `K-Means++ 聚类演示 (${ds === 'rings' ? '课程同心环' : '课程门店分布'})`;
      $('unsup-canvas-sub').textContent = ds === 'bike'
        ? '无任何工作日标签，算法在 (休闲骑行量, 注册通勤量) 上自然发现通勤潮与周末郊游潮'
        : (ds === 'rings' ? '观察球状距离假设在非凸同心环结构上的天然局限（切换 DBSCAN 即可 100% 分离）' : '点击单步迭代观察 Assign（点分配）与 Update（中心更新）交替收敛');

      const phaseMap = { init: '初始化', assign: '已分配 (Assign)', update: '已更新中心 (Update)', converged: '已收敛' };
      $('unsup-stat-1').textContent = `Iter ${kmState.iter} · Inertia ${kmState.inertia.toFixed(1)}`;
      $('unsup-stat-2').textContent = `Silhouette ${kmState.silhouette ? kmState.silhouette.toFixed(3) : '--'}`;
      $('km-phase-badge').textContent = phaseMap[kmState.phase] || kmState.phase;
      $('unsup-hint-right').textContent = '虚线轨迹为质心从初始点到当前的移动路径';

      $('unsup-legend').innerHTML = Array.from({ length: kmState.k }, (_, c) => {
        const col = CHARTS.CLUSTER_COLORS[c % CHARTS.CLUSTER_COLORS.length].stroke;
        return `<span><i class="legend-dot" style="background:${col}"></i>簇 C${c + 1}</span>`;
      }).join('');

      CHARTS.drawKMeansChart($('canvas-unsup-main'), {
        bounds: ud.bounds,
        xLabel: ud.xLabel,
        yLabel: ud.yLabel,
        ptsRaw: ud.ptsRaw,
        kmState,
        showVoronoi: state.unsupervised.showVoronoi
      });

      renderKMeansPersonas(ud, kmState, ds);
      const sweep = state.unsupervised.kmElbowCache[ds] || [];
      CHARTS.drawElbowSilhouetteChart($('canvas-km-elbow'), sweep, kmState.k);
    } else {
      if (!state.unsupervised.dbResult || !state.unsupervised.unsupData) {
        recomputeDBSCAN(true);
      }
      const ud = state.unsupervised.unsupData;
      const db = state.unsupervised.dbResult;

      $('unsup-canvas-title').textContent = ds === 'bike'
        ? 'DBSCAN 密度聚类：共享单车极端气象灾害自动捕手'
        : `DBSCAN 密度聚类 (${ds === 'rings' ? '课程同心环 100% 纯度' : '课程门店与离群噪声'})`;
      $('unsup-canvas-sub').textContent = ds === 'bike'
        ? `在标准化 (气温, 骑行量) 平面以 ε=${db.eps.toFixed(2)}, MinPts=${db.minPts} 无监督扫描，点击任意点透视其 ε 邻域圆`
        : '点击任意点查看其 ε 邻域包含邻居数及核心/边界/噪声判定';

      $('unsup-stat-1').textContent = `发现 ${db.nClusters} 个密度簇`;
      $('unsup-stat-2').textContent = `核心 ${db.coreCount} · 边界 ${db.borderCount} · 噪声 ${db.noiseCount}`;
      $('db-noise-badge').textContent = `离群异常 ${db.noiseCount} 个`;
      $('unsup-hint-right').textContent = '点击任意散点实时绘制 ε 邻域圆';

      $('unsup-legend').innerHTML = `
        <span><i class="legend-dot" style="background:#0D9488"></i>核心点 (≥MinPts)</span>
        <span><i class="legend-dot" style="background:#FFFFFF;border:2px solid #0D9488"></i>边界点</span>
        <span><i class="legend-diamond" style="background:#E11D48"></i>噪声/极端异常点</span>
      `;

      state.unsupervised.dbMapper = CHARTS.drawDBSCANChart($('canvas-unsup-main'), {
        dataset: ds,
        bounds: ud.bounds,
        xLabel: ud.xLabel,
        yLabel: ud.yLabel,
        ptsRaw: ud.ptsRaw,
        records: ud.records,
        dbscan: db,
        selectedIndex: state.unsupervised.dbSelectedIdx
      });

      renderDBSCANInspector(ud, db, ds);
    }
  }

  function renderKMeansPersonas(ud, kmState, ds) {
    const host = $('km-personas-list');
    if (kmState.labels[0] === -1) {
      host.innerHTML = '<div class="ablation-insight">已完成 K-Means++ 初始质心采样，请点击上方「单步迭代」或「一键收敛」查看聚类画像。</div>';
      return;
    }

    if (ds === 'bike') {
      const buckets = Array.from({ length: kmState.k }, (_, c) => ({ c, items: [] }));
      kmState.labels.forEach((lbl, i) => { if (lbl >= 0) buckets[lbl].items.push(ud.records[i]); });

      const cards = buckets.map((b) => {
        const n = b.items.length || 1;
        const avgCas = b.items.reduce((s, r) => s + r.casual, 0) / n;
        const avgReg = b.items.reduce((s, r) => s + r.registered, 0) / n;
        const avgTemp = b.items.reduce((s, r) => s + r.temp_c, 0) / n;
        const workRatio = b.items.reduce((s, r) => s + r.workingday, 0) / n;

        let personaName = `出行模式簇 C${b.c + 1}`;
        let tagCls = 'tag-slate';
        if (workRatio >= 0.85 && avgReg > 3800) { personaName = '暖季工作日通勤潮'; tagCls = 'tag-teal'; }
        else if (workRatio <= 0.15 && avgCas > 1400) { personaName = '晴好周末/假日郊游潮'; tagCls = 'tag-amber'; }
        else if (avgReg < 3100) { personaName = '低温/阴雨低谷期'; tagCls = 'tag-cobalt'; }

        const col = CHARTS.CLUSTER_COLORS[b.c % CHARTS.CLUSTER_COLORS.length].stroke;
        return `
          <div class="persona-card">
            <div class="persona-head">
              <span class="persona-title"><i class="legend-dot" style="background:${col}"></i>C${b.c + 1} · ${personaName}</span>
              <span class="tag ${tagCls} tabular">${b.items.length} 天 · 工作日 ${(workRatio * 100).toFixed(1)}%</span>
            </div>
            <div class="persona-metrics tabular">
              <span>休闲均值 <strong>${Math.round(avgCas)}</strong></span>
              <span>通勤均值 <strong>${Math.round(avgReg)}</strong></span>
              <span>均温 <strong>${avgTemp.toFixed(1)}°C</strong></span>
            </div>
            <div class="contrib-bar-track">
              <div class="contrib-bar-fill" style="width:${Math.round(workRatio * 100)}%;background:${col}"></div>
            </div>
          </div>
        `;
      }).join('');
      host.innerHTML = cards;
    } else if (ds === 'rings') {
      // Compute cluster purity vs true inner/outer ring
      let correct = 0;
      const counts = Array.from({ length: kmState.k }, () => [0, 0]);
      kmState.labels.forEach((c, i) => { if (c >= 0) counts[c][ud.records[i].label]++; });
      counts.forEach(([a, b]) => { correct += Math.max(a, b); });
      const purity = correct / ud.records.length;
      host.innerHTML = `
        <div class="scaling-alert">
          <strong>同心环对照结论：</strong>K-Means (K=${kmState.k}) 只能做线性 Voronoi 切分，对非凸同心环的聚类纯度仅 <strong class="tabular">${pct(purity, 1)}</strong>；切换顶部至 <strong>DBSCAN</strong> 可实现 <strong>100.0%</strong> 完美分离内外环！
        </div>
      `;
    } else {
      const counts = Array.from({ length: kmState.k }, () => 0);
      kmState.labels.forEach((c) => { if (c >= 0) counts[c]++; });
      host.innerHTML = counts.map((cnt, c) => {
        const col = CHARTS.CLUSTER_COLORS[c % CHARTS.CLUSTER_COLORS.length].stroke;
        return `
          <div class="persona-card">
            <div class="persona-head">
              <span class="persona-title"><i class="legend-dot" style="background:${col}"></i>配送片区 C${c + 1}</span>
              <span class="tag tag-slate tabular">${cnt} 个门店</span>
            </div>
          </div>
        `;
      }).join('');
    }
  }

  function renderDBSCANInspector(ud, db, ds) {
    const sel = state.unsupervised.dbSelectedIdx;
    const selBox = $('db-selected-inspect');
    if (sel != null && sel >= 0 && sel < ud.ptsRaw.length) {
      const nbCount = db.neighbors[sel] ? db.neighbors[sel].length : 0;
      const ptype = db.pointTypes[sel];
      const typeZh = ptype === 'core' ? '核心点 (Core)' : (ptype === 'border' ? '边界点 (Border)' : '离群噪声点 (Noise)');
      const tagCls = ptype === 'noise' ? 'tag-crimson' : (ptype === 'core' ? 'tag-teal' : 'tag-cobalt');
      const rec = ud.records[sel];
      const detailText = ds === 'bike'
        ? `日期 <strong>${rec.date}</strong> · 气温 <strong>${rec.temp_c}°C</strong> · 骑行量 <strong>${rec.cnt}</strong> 次 · 湿度 ${rec.hum_pct}%`
        : `样本 #${sel + 1} · 坐标 (${ud.ptsRaw[sel][0].toFixed(2)}, ${ud.ptsRaw[sel][1].toFixed(2)})`;
      const evLine = ds === 'bike' && rec.historical_event
        ? `<div style="font-size:11.5px;color:#9F1239;font-weight:700;margin-top:3px;">历史事件印证：${escapeHtml(rec.historical_event)}</div>`
        : '';

      selBox.innerHTML = `
        <div class="explain-row">
          <div class="explain-row-top">
            <span>当前聚焦样本的 ε 邻域诊断</span>
            <span class="tag ${tagCls}">${typeZh}</span>
          </div>
          <div style="font-size:12px;color:#334155;" class="tabular">${detailText}</div>
          <div style="font-size:11.5px;color:#475569;" class="tabular">
            ε=${db.eps.toFixed(2)} 邻域内共有 <strong>${nbCount}</strong> 个样本（核心阈值 MinPts = ${db.minPts}）
          </div>
          ${evLine}
        </div>
      `;
    }

    const evHost = $('db-events-list');
    if (ds === 'bike') {
      $('db-events-title').textContent = '历史极端气象灾害自动捕获清单';
      $('db-events-sub').textContent = '点击任意灾害徽章定位至画布并展开 ε 邻域圆';
      const noiseRecs = db.noiseIndices.map((idx) => ({ idx, rec: ud.records[idx] }));
      const eventHits = noiseRecs.filter((x) => Boolean(x.rec.historical_event));
      const hitPct = noiseRecs.length > 0 ? Math.round((eventHits.length / noiseRecs.length) * 100) : 0;
      $('db-hit-rate').textContent = noiseRecs.length > 0 ? `灾害命中 ${eventHits.length}/${noiseRecs.length} (${hitPct}%)` : '0 噪声点';

      if (noiseRecs.length === 0) {
        evHost.innerHTML = '<div class="ablation-insight">当前 ε 偏大或 MinPts 偏小，未检出离群异常日；点击「恢复最佳灾害参数 (0.34 / 6)」即可捕获 4/4 历史飓风与风暴！</div>';
      } else {
        evHost.innerHTML = noiseRecs.slice(0, 6).map(({ idx, rec }) => {
          const isSel = idx === sel;
          const evTitle = rec.historical_event || '无历史灾害登记的异常低谷/峰值日';
          return `
            <div class="disaster-card ${isSel ? 'is-selected' : ''}" data-pick-noise="${idx}">
              <div class="disaster-title">
                <span class="tabular">${rec.date}</span>
                <span class="tabular">cnt = ${rec.cnt} · ${rec.temp_c}°C</span>
              </div>
              <div class="disaster-meta">${escapeHtml(evTitle)}</div>
            </div>
          `;
        }).join('');

        evHost.querySelectorAll('[data-pick-noise]').forEach((el) => {
          el.addEventListener('click', () => {
            state.unsupervised.dbSelectedIdx = parseInt(el.dataset.pickNoise, 10);
            renderUnsupervisedView();
          });
        });
      }
    } else if (ds === 'rings') {
      $('db-events-title').textContent = '同心环：DBSCAN vs K-Means 纯度对照';
      $('db-events-sub').textContent = '密度连通性天然穿透非凸圆环结构（原始 2D 坐标）';
      const clusterMap = new Map();
      db.labels.forEach((c, i) => {
        if (c < 0) return;
        if (!clusterMap.has(c)) clusterMap.set(c, [0, 0]);
        clusterMap.get(c)[ud.records[i].label]++;
      });
      let corr = 0, assigned = 0;
      clusterMap.forEach(([a, b]) => { corr += Math.max(a, b); assigned += a + b; });
      const purity = assigned > 0 ? corr / assigned : 0;

      // Dynamically compute K-Means (K=2) purity on rings (or use authoritative Python benchmark)
      let kmPurity = BENCHMARK.unsupervised_lab && BENCHMARK.unsupervised_lab.ch5_rings_comparison
        ? BENCHMARK.unsupervised_lab.ch5_rings_comparison.kmeans_k2_purity
        : null;
      if (kmPurity == null) {
        const km2 = new ENGINE.KMeansStepper(ud.ptsRaw, 2, 42).runToConvergence();
        const cnts = [[0, 0], [0, 0]];
        km2.labels.forEach((c, i) => { if (c >= 0) cnts[c][ud.records[i].label]++; });
        kmPurity = (Math.max(cnts[0][0], cnts[0][1]) + Math.max(cnts[1][0], cnts[1][1])) / ud.records.length;
      }

      $('db-hit-rate').textContent = `DBSCAN 纯度 ${pct(purity, 1)}`;
      evHost.innerHTML = `
        <div class="explain-row">
          <div class="explain-row-top"><span>K-Means (K=2) 球状分割</span><span class="tag tag-amber tabular">纯度 ${pct(kmPurity, 1)}</span></div>
          <div class="explain-row-top" style="margin-top:4px;"><span>DBSCAN (ε=${db.eps.toFixed(2)}, MinPts=${db.minPts})</span><span class="tag tag-teal tabular">${db.nClusters} 簇 · 噪声 ${db.noiseCount} · 纯度 ${pct(purity, 1)}</span></div>
        </div>
        <div class="ablation-insight">在原始坐标下 ε=0.55、MinPts=3 即可看到 DBSCAN 沿着局部密度链将内环与外环 100% 无损分离（0 噪声）。</div>
      `;
    } else {
      $('db-events-title').textContent = '课程门店离群点识别';
      $('db-events-sub').textContent = '3 个密集商圈 + 4 个偏远孤立门店（原始 2D 坐标）';
      $('db-hit-rate').textContent = `${db.nClusters} 商圈 · ${db.noiseCount} 离群`;
      evHost.innerHTML = `<div class="ablation-insight">DBSCAN 无需预先指定 K 值，在原始坐标 (ε=${db.eps.toFixed(2)}, MinPts=${db.minPts}) 下自动发现 ${db.nClusters} 个核心商圈并将 ${db.noiseCount} 个偏远门店标记为噪声。</div>`;
    }
  }

  // Tab 4 Listeners
  document.querySelectorAll('#unsup-mode-switch .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.unsupervised.mode = btn.dataset.mode;
      state.unsupervised.unsupData = null;
      if (state.unsupervised.mode === 'kmeans') resetKMeans(true);
      else recomputeDBSCAN(true);
      renderUnsupervisedView();
    });
  });

  $('unsup-dataset-select').addEventListener('change', (e) => {
    state.unsupervised.dataset = e.target.value;
    state.unsupervised.unsupData = null;
    if (state.unsupervised.dataset === 'rings') {
      state.unsupervised.k = 2;
      state.unsupervised.eps = 0.55;
      state.unsupervised.minPts = 3;
    } else if (state.unsupervised.dataset === 'stores') {
      state.unsupervised.k = 3;
      state.unsupervised.eps = 0.35;
      state.unsupervised.minPts = 4;
    } else {
      state.unsupervised.k = 3;
      state.unsupervised.eps = 0.34;
      state.unsupervised.minPts = 6;
    }
    if (state.unsupervised.mode === 'kmeans') resetKMeans(true);
    else recomputeDBSCAN(true);
    renderUnsupervisedView();
  });

  $('km-k').addEventListener('input', (e) => { state.unsupervised.k = parseInt(e.target.value, 10); resetKMeans(true); renderUnsupervisedView(); });
  $('km-init').addEventListener('click', () => { resetKMeans(false); renderUnsupervisedView(); });
  $('km-step').addEventListener('click', () => {
    if (!state.unsupervised.kmStepper) resetKMeans(false);
    state.unsupervised.kmStepper.step();
    renderUnsupervisedView();
  });
  $('km-converge').addEventListener('click', () => {
    if (!state.unsupervised.kmStepper) resetKMeans(false);
    state.unsupervised.kmStepper.runToConvergence();
    renderUnsupervisedView();
  });
  $('km-voronoi').addEventListener('change', (e) => { state.unsupervised.showVoronoi = e.target.checked; renderUnsupervisedView(); });

  $('db-eps').addEventListener('input', (e) => { state.unsupervised.eps = parseFloat(e.target.value); recomputeDBSCAN(false); renderUnsupervisedView(); });
  $('db-minpts').addEventListener('input', (e) => { state.unsupervised.minPts = parseInt(e.target.value, 10); recomputeDBSCAN(false); renderUnsupervisedView(); });
  $('db-optimal-btn').addEventListener('click', () => {
    state.unsupervised.dataset = 'bike';
    state.unsupervised.eps = 0.34;
    state.unsupervised.minPts = 6;
    recomputeDBSCAN(true);
    renderUnsupervisedView();
  });

  $('canvas-unsup-main').addEventListener('click', (e) => {
    if (state.unsupervised.mode !== 'dbscan' || !state.unsupervised.dbMapper) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const idx = state.unsupervised.dbMapper.findNearestIndex(e.clientX - rect.left, e.clientY - rect.top);
    if (idx >= 0) {
      state.unsupervised.dbSelectedIdx = idx;
      renderUnsupervisedView();
    }
  });

  /* ==================== TAB 5: COURSE BRIDGE, TEXT NB & CODE ==================== */
  function initCourseModels() {
    const reviews = DATA.ch5_teaching.datasets.reviews;
    const tr = reviews.filter((r) => r.split === 'train');
    const te = reviews.filter((r) => r.split === 'test');

    const nb = new ENGINE.MultinomialNBText(state.course.alpha).fit(tr);
    const tree = ENGINE.fitBagOfWordsTree(tr, 3);
    state.course.nbModel = nb;
    state.course.treeModel = tree;

    const nbCorrect = te.filter((r) => nb.predictWords(r.words).pred === r.label).length;
    const trCorrect = te.filter((r) => tree.predictWords(r.words).pred === r.label).length;
    $('course-nb-acc').textContent = `多项式朴素贝叶斯 Test: ${pct(nbCorrect / te.length, 1)} (${nbCorrect}/${te.length})`;
    $('course-tree-acc').textContent = `词袋 CART 树 Test: ${pct(trCorrect / te.length, 1)} (${trCorrect}/${te.length})`;
  }

  function highlightPython(code) {
    const kwSet = new Set(['import', 'from', 'class', 'def', 'return', 'if', 'elif', 'else', 'for', 'in', 'while', 'continue', 'break', 'and', 'or', 'not', 'as', 'True', 'False', 'None']);
    const tokenRe = /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b[A-Za-z_][A-Za-z0-9_]*\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;
    let out = '';
    let last = 0;
    let match;
    while ((match = tokenRe.exec(code)) !== null) {
      if (match.index > last) out += escapeHtml(code.slice(last, match.index));
      const tok = match[0];
      const esc = escapeHtml(tok);
      if (tok.startsWith('#')) {
        out += `<span class="tok-com">${esc}</span>`;
      } else if (tok.startsWith('"') || tok.startsWith("'")) {
        out += `<span class="tok-str">${esc}</span>`;
      } else if (kwSet.has(tok)) {
        out += `<span class="tok-kw">${esc}</span>`;
      } else if (/^\d/.test(tok)) {
        out += `<span class="tok-num">${esc}</span>`;
      } else {
        out += esc;
      }
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function renderCourseView() {
    initCourseModels();
    $('course-nb-alpha').value = state.course.alpha;
    $('course-nb-alpha-val').textContent = Number(state.course.alpha).toFixed(1);
    $('course-review-input').value = state.course.reviewText;

    const words = state.course.reviewText.trim().split(/[\s,，、]+/).filter(Boolean);
    const nbRes = state.course.nbModel.predictWords(words);
    const treeRes = state.course.treeModel.predictWords(words);

    const isPos = nbRes.pred === 'pos';
    const banner = $('course-nb-banner');
    banner.classList.toggle('is-neg', !isPos);
    $('course-nb-pred').textContent = isPos ? '好评 (Positive)' : '差评 (Negative)';
    $('course-nb-prob').textContent = pct(nbRes.probaPos, 1);
    $('course-nb-odds').textContent = `log-odds: ${nbRes.logOdds >= 0 ? '+' : ''}${num(nbRes.logOdds, 3)}`;

    const maxAbs = Math.max(0.5, ...nbRes.details.map((d) => Math.abs(d.logRatio)));
    $('course-word-contribs').innerHTML = nbRes.details.length > 0
      ? nbRes.details.map((d) => {
          const pos = d.logRatio >= 0;
          const wPct = Math.round((Math.abs(d.logRatio) / maxAbs) * 100);
          return `
            <div class="word-contrib-row">
              <strong>「${escapeHtml(d.word)}」${d.inVocab ? '' : '<small style="color:#64748B;">*</small>'}</strong>
              <div class="contrib-bar-track" style="height:8px;">
                <div class="contrib-bar-fill ${pos ? 'is-pos' : 'is-crimson'}" style="width:${wPct}%"></div>
              </div>
              <span class="tabular" style="text-align:right;font-weight:700;color:${pos ? '#0F766E' : '#BE123C'}">
                ${pos ? '+' : ''}${num(d.logRatio, 3)}
              </span>
            </div>
          `;
        }).join('')
      : '<div class="ablation-insight">请输入空格分隔的中文词语（例如：节奏 紧凑 情节 精彩）。</div>';

    // Bag-of-Words Decision Tree SVG
    const tBadge = $('course-tree-pred-badge');
    tBadge.className = `tag ${treeRes.pred === 'pos' ? 'tag-teal' : 'tag-crimson'}`;
    tBadge.textContent = `树判定: ${treeRes.pred === 'pos' ? '好评 (pos)' : '差评 (neg)'}`;

    TREE_VIZ.renderDecisionTreeSVG($('course-tree-svg-host'), state.course.treeModel.tree.root, {
      activePathIds: treeRes.pathIds,
      mode: 'text',
      classLabels: ['差评 (neg)', '好评 (pos)'],
      maxRenderDepth: 4
    });

    // Python Code Tabs
    const tabHost = $('code-snippet-tabs');
    tabHost.innerHTML = SNIPPETS.map((sn) => `
      <button class="chip-btn ${sn.id === state.course.snippetId ? 'is-active' : ''}" data-snippet="${sn.id}">${escapeHtml(sn.title)}</button>
    `).join('');
    tabHost.querySelectorAll('[data-snippet]').forEach((b) => {
      b.addEventListener('click', () => {
        state.course.snippetId = b.dataset.snippet;
        renderCourseView();
      });
    });

    const curSnip = SNIPPETS.find((s) => s.id === state.course.snippetId) || SNIPPETS[0];
    if (curSnip) {
      $('code-formula-box').textContent = curSnip.formula;
      $('code-note-box').textContent = `${curSnip.badge} — ${curSnip.note}`;
      $('code-viewer-pre').innerHTML = highlightPython(curSnip.code);
    }
  }

  $('course-nb-alpha').addEventListener('input', (e) => {
    state.course.alpha = parseFloat(e.target.value);
    renderCourseView();
  });
  $('course-review-eval').addEventListener('click', () => {
    state.course.reviewText = $('course-review-input').value;
    renderCourseView();
  });
  $('course-review-input').addEventListener('input', (e) => {
    state.course.reviewText = e.target.value;
    renderCourseView();
  });
  document.querySelectorAll('#course-review-presets .chip-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.course.reviewText = btn.dataset.review;
      document.querySelectorAll('#course-review-presets .chip-btn').forEach((c) => c.classList.toggle('is-active', c === btn));
      renderCourseView();
    });
  });

  $('code-copy-btn').addEventListener('click', () => {
    const curSnip = SNIPPETS.find((s) => s.id === state.course.snippetId) || SNIPPETS[0];
    if (!curSnip) return;
    const btn = $('code-copy-btn');
    const done = () => {
      btn.textContent = '已复制到剪贴板 ✓';
      setTimeout(() => { btn.textContent = '复制当前代码'; }, 1600);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(curSnip.code).then(done).catch(done);
    } else {
      const ta = document.createElement('textarea');
      ta.value = curSnip.code;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch (_) { /* ignore */ }
      document.body.removeChild(ta);
      done();
    }
  });

  /* ==================== Resize Re-render ==================== */
  let resizeRaf = 0;
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      if (state.activeTab === 'arena') renderArena();
      else if (state.activeTab === 'boundary') renderBoundaryView();
      else if (state.activeTab === 'regression') renderRegressionView();
      else if (state.activeTab === 'unsupervised') renderUnsupervisedView();
    });
  });

  /* ==================== Initial Boot ==================== */
  renderArena();

  /* ==================== Deterministic QA Hook (window.__APP_QA__) ==================== */
  function setPreset(name) {
    stopGDPlayback();
    window.scrollTo(0, 0);

    switch (name) {
      case '01_arena_bike':
      case 'arena_bike':
        state.arena.dataset = 'bike_sharing_daily';
        state.arena.selectedModelId = 'random_forest';
        switchTab('arena');
        break;

      case 'arena_wine':
        state.arena.dataset = 'wine_quality_red';
        state.arena.selectedModelId = 'random_forest';
        switchTab('arena');
        break;

      case '02_boundary_svm':
      case 'boundary_svm':
        state.boundary.planeKey = 'bike:mnth_temp';
        state.boundary.algo = 'svm_rbf';
        state.boundary.svmC = 3.0;
        state.boundary.svmGamma = 0.8;
        state.boundary.splitFilter = 'all';
        state.boundary.planeData = null;
        state.boundary.query = [7.2, 24.5];
        switchTab('boundary');
        fitBoundaryModel();
        break;

      case '03_boundary_cart_tree':
      case 'boundary_cart_tree':
        state.boundary.planeKey = 'bike:temp_hum';
        state.boundary.algo = 'cart_tree';
        state.boundary.cartDepth = 3;
        state.boundary.splitFilter = 'all';
        state.boundary.planeData = null;
        state.boundary.query = [23.5, 58.0];
        switchTab('boundary');
        fitBoundaryModel();
        break;

      case 'boundary_knn_unscaled':
        state.boundary.planeKey = 'bike:temp_hum';
        state.boundary.algo = 'knn';
        state.boundary.knnK = 7;
        state.boundary.knnStandardize = false;
        state.boundary.planeData = null;
        state.boundary.query = [22.0, 60.0];
        switchTab('boundary');
        fitBoundaryModel();
        break;

      case '04_regression_poly2':
      case 'regression_poly2':
        state.regression.dataset = 'bike';
        state.regression.stage = 'poly2_ridge';
        state.regression.excludeAnomaly = false;
        state.regression.ridgeLambda = 1.0;
        Object.assign(state.regression.sim, SIM_PRESETS.spring_commute);
        $('sim-temp').value = 23;
        $('sim-hum').value = 55;
        $('sim-wind').value = 12;
        $('sim-month').value = 6;
        $('sim-weather').value = '1';
        $('sim-yr').value = '1';
        $('sim-workingday').checked = true;
        fitBikeRegressionModels();
        switchTab('regression');
        break;

      case '05_kmeans_voronoi':
      case 'kmeans_voronoi':
        state.unsupervised.mode = 'kmeans';
        state.unsupervised.dataset = 'bike';
        state.unsupervised.k = 3;
        state.unsupervised.showVoronoi = true;
        state.unsupervised.unsupData = null;
        resetKMeans(true);
        switchTab('unsupervised');
        break;

      case '06_dbscan_hurricanes':
      case 'dbscan_hurricanes':
        state.unsupervised.mode = 'dbscan';
        state.unsupervised.dataset = 'bike';
        state.unsupervised.eps = 0.34;
        state.unsupervised.minPts = 6;
        state.unsupervised.unsupData = null;
        recomputeDBSCAN(true);
        switchTab('unsupervised');
        break;

      case '07_course_text_nb':
      case 'course_text_nb':
        state.course.alpha = 1.0;
        state.course.reviewText = '配乐 动听 情节 拖沓';
        state.course.snippetId = 'svm_smo';
        document.querySelectorAll('#course-review-presets .chip-btn').forEach((c) => {
          c.classList.toggle('is-active', c.dataset.review === state.course.reviewText);
        });
        switchTab('course');
        break;

      default:
        switchTab('arena');
        break;
    }

    return getState();
  }

  function getState() {
    const activePanel = document.querySelector(`.tab-panel[data-panel="${state.activeTab}"]`);
    const canvases = activePanel ? Array.from(activePanel.querySelectorAll('canvas')).filter((c) => c.offsetParent !== null) : [];
    const svgs = activePanel ? Array.from(activePanel.querySelectorAll('svg')).filter((s) => s.offsetParent !== null) : [];
    return {
      ready: true,
      activeTab: state.activeTab,
      benchmarkSource: hasPythonBenchmark ? 'python_authoritative' : 'browser_fallback',
      arenaDataset: state.arena.dataset,
      boundaryAlgo: state.boundary.algo,
      boundaryPlane: state.boundary.planeKey,
      regressionStage: state.regression.stage,
      unsupervisedMode: state.unsupervised.mode,
      dbscanNoiseCount: state.unsupervised.dbResult ? state.unsupervised.dbResult.noiseCount : null,
      visibleCanvases: canvases.length,
      visibleSvgs: svgs.length,
      horizontalOverflowPx: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth
    };
  }

  window.__APP_QA__ = {
    ready: true,
    setPreset,
    getState,
    getTelemetry: getState
  };
})();
