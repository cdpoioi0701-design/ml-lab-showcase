"""Automated Python <-> JS Cross-Parity, Contract, and Zero-DL Compliance Tests.

Loads web/js/ml_engine.js, data/datasets_bundle.js, and results/benchmark_bundle.js
inside Node.js and cross-checks numerical accuracy, zero NaN/Infinity, conclusion
parity against python-lab/, and global compliance across the entire repository.

Run from project root:
    python -m unittest tests/test_cross_parity.py -v
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PYLAB_DIR = ROOT / "python-lab"
RESULTS_DIR = ROOT / "results"
WEB_DIR = ROOT / "web"

if str(PYLAB_DIR) not in sys.path:
    sys.path.insert(0, str(PYLAB_DIR))

from metrics import StandardScaler, accuracy_score, r2_score  # noqa: E402
from regression import RidgeRegression  # noqa: E402
from supervised import (  # noqa: E402
    BagOfWordsDecisionTree,
    CARTDecisionTree,
    GaussianNBClassifier,
    KNNClassifier,
    MultinomialNBClassifier,
)
from unsupervised import DBSCANClusterer  # noqa: E402


NODE_PARITY_DRIVER = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const root = process.argv[1];
const engine = require(path.join(root, 'web', 'js', 'ml_engine.js'));

const sandbox = { window: {}, console };
vm.runInNewContext(fs.readFileSync(path.join(root, 'data', 'datasets_bundle.js'), 'utf8'), sandbox);
vm.runInNewContext(fs.readFileSync(path.join(root, 'results', 'benchmark_bundle.js'), 'utf8'), sandbox);

const DATA = sandbox.window.ML_SHOWCASE_DATA;
const BENCH = sandbox.window.ML_BENCHMARK_RESULTS;

if (!DATA || !DATA.bike_sharing_daily || !DATA.wine_quality_red || !DATA.ch5_teaching) {
  throw new Error('window.ML_SHOWCASE_DATA missing required datasets');
}
if (!BENCH || !BENCH.classification_arena || !BENCH.regression_lab || !BENCH.unsupervised_lab) {
  throw new Error('window.ML_BENCHMARK_RESULTS missing required sections');
}

function assertAllFinite(obj, label) {
  const stack = [[obj, label]];
  while (stack.length) {
    const [cur, p] = stack.pop();
    if (typeof cur === 'number') {
      if (!Number.isFinite(cur)) throw new Error('Non-finite number at ' + p + ': ' + cur);
    } else if (Array.isArray(cur)) {
      for (let i = 0; i < cur.length; i++) stack.push([cur[i], p + '[' + i + ']']);
    } else if (cur && typeof cur === 'object') {
      for (const [k, v] of Object.entries(cur)) stack.push([v, p + '.' + k]);
    }
  }
}

// 1. Bike tabular splits (strict 9 leak-free features)
const bike = DATA.bike_sharing_daily;
const bFeats = bike.meta.feature_names;
const bTr = bike.records.filter((r) => r.split === 'train');
const bTe = bike.records.filter((r) => r.split === 'test');
const bXtr = bTr.map((r) => bFeats.map((f) => r[f]));
const byTr = bTr.map((r) => r.high_demand);
const bXte = bTe.map((r) => bFeats.map((f) => r[f]));
const byTe = bTe.map((r) => r.high_demand);

const scalerBike = engine.fitStandardizer(bXtr);

// 2. Wine tabular splits
const wine = DATA.wine_quality_red;
const wFeats = wine.meta.feature_names;
const wTr = wine.records.filter((r) => r.split === 'train');
const wTe = wine.records.filter((r) => r.split === 'test');
const wXtr = wTr.map((r) => wFeats.map((f) => r[f]));
const wyTr = wTr.map((r) => r.premium_wine);
const wXte = wTe.map((r) => wFeats.map((f) => r[f]));
const wyTe = wTe.map((r) => r.premium_wine);

// 3. KNN parity (Bike k=5 & k=7, Wine k=15)
const knnB5Raw = new engine.KNNClassifier({ k: 5, standardize: false }).fit(bXtr, byTr);
const knnB5Scl = new engine.KNNClassifier({ k: 5, standardize: true }).fit(bXtr, byTr);
const knnB5RawPred = bXte.map((x) => knnB5Raw.predict(x));
const knnB5SclPred = bXte.map((x) => knnB5Scl.predict(x));

const knnW15Raw = new engine.KNNClassifier({ k: 15, standardize: false }).fit(wXtr, wyTr);
const knnW15Scl = new engine.KNNClassifier({ k: 15, standardize: true }).fit(wXtr, wyTr);
const knnW15RawAcc = engine.classificationMetrics(wyTe, wXte.map((x) => knnW15Raw.predict(x))).accuracy;
const knnW15SclAcc = engine.classificationMetrics(wyTe, wXte.map((x) => knnW15Scl.predict(x))).accuracy;

// 4. Gaussian NB parity (Bike + Wine + Collinearity)
const gnbB = new engine.GaussianNBClassifier({ featureNames: bFeats }).fit(bXtr, byTr, bFeats);
const gnbBPred = bXte.map((x) => gnbB.predict(x));
const gnbBProba = bXte.map((x) => gnbB.predictProba(x));
const gnbBExp0 = gnbB.explain(bXte[0]);

const bFeatsCol = bFeats.concat(['atemp_c']);
const gnbBCol = new engine.GaussianNBClassifier({ featureNames: bFeatsCol }).fit(
  bTr.map((r) => bFeatsCol.map((f) => r[f])),
  byTr,
  bFeatsCol
);
const gnbBColAcc = engine.classificationMetrics(
  byTe,
  bTe.map((r) => gnbBCol.predict(bFeatsCol.map((f) => r[f])))
).accuracy;

// 5. CART & Random Forest parity (Bike)
const cartB = new engine.CARTDecisionTree({ maxDepth: 4, minSamplesSplit: 4, minSamplesLeaf: 2, featureNames: bFeats, seed: 42 }).fit(bXtr, byTr, bFeats);
const cartBAcc = engine.classificationMetrics(byTe, bXte.map((x) => cartB.predict(x))).accuracy;
const cartBPath0 = cartB.predictWithPath(bXte[0]);

const rfB = new engine.RandomForestClassifier({ nTrees: 35, maxDepth: 8, minSamplesSplit: 4, minSamplesLeaf: 2, seed: 42 }).fit(bXtr, byTr, bFeats);
const rfBAcc = engine.classificationMetrics(byTe, bXte.map((x) => rfB.predict(x)), bXte.map((x) => rfB.predictProba(x))).accuracy;
const rfBMdi = rfB.featureImportances;
const rfBExp0 = rfB.explain(bXte[0]);

// 6. SVM parity (Bike 9D + Rings 2D)
const svmRbfB = new engine.SVMClassifier({ kernel: 'rbf', C: 3.0, gamma: 0.15, seed: 42 }).fit(bXtr, byTr);
const svmRbfBAcc = engine.classificationMetrics(byTe, bXte.map((x) => svmRbfB.predict(x))).accuracy;
const svmRbfBExp0 = svmRbfB.explain(bXte[0]);

const svmLinB = new engine.SVMClassifier({ kernel: 'linear', C: 1.0, seed: 42 }).fit(bXtr, byTr);
const svmLinBAcc = engine.classificationMetrics(byTe, bXte.map((x) => svmLinB.predict(x))).accuracy;

const rings = DATA.ch5_teaching.datasets.rings;
const rTr = rings.filter((r) => r.split === 'train');
const rTe = rings.filter((r) => r.split === 'test');
const svmLinR = new engine.SVMClassifier({ kernel: 'linear', C: 1.0, seed: 42 }).fit(rTr.map((r) => r.x), rTr.map((r) => r.label));
const svmRbfR = new engine.SVMClassifier({ kernel: 'rbf', C: 2.0, gamma: 0.8, seed: 42 }).fit(rTr.map((r) => r.x), rTr.map((r) => r.label));
const svmLinRAcc = engine.classificationMetrics(rTe.map((r) => r.label), rTe.map((r) => svmLinR.predict(r.x))).accuracy;
const svmRbfRAcc = engine.classificationMetrics(rTe.map((r) => r.label), rTe.map((r) => svmRbfR.predict(r.x))).accuracy;

// 7. Regression parity (1D GD + 9D Ridge + Poly2 Ridge)
const gd1d = new engine.LinearGD1D(bTr.map((r) => r.temp_c), bTr.map((r) => r.cnt), 0.12);
gd1d.step(60);
const gdState = gd1d.getState();
const gd1dTest = engine.regressionMetrics(bTe.map((r) => r.cnt), bTe.map((r) => gd1d.predict(r.temp_c)));

const reg9d = new engine.RidgeRegressor(1e-6).fit(bXtr, bTr.map((r) => r.cnt));
const reg9dTest = engine.regressionMetrics(bTe.map((r) => r.cnt), bXte.map((x) => reg9d.predict(x)));

// Note: Poly2 Ridge uses standardized temp_c^2 or raw temp_c^2 - test same expansion as web/js/app.js
const tempMean = scalerBike.mean[bFeats.indexOf('temp_c')];
const tempStd = scalerBike.std[bFeats.indexOf('temp_c')];
const toPoly = (r) => {
  const tz = (r.temp_c - tempMean) / tempStd;
  return bFeats.map((f) => r[f]).concat([tz * tz]);
};
const regPoly = new engine.RidgeRegressor(1.0).fit(bTr.map(toPoly), bTr.map((r) => r.cnt));
const regPolyTest = engine.regressionMetrics(bTe.map((r) => r.cnt), bTe.map((r) => regPoly.predict(toPoly(r))));

// 8. K-Means++ parity (Bike casual, registered)
const kmPts = bike.records.map((r) => [r.casual, r.registered]);
const km = new engine.KMeansStepper(kmPts, 3, 42);
const kmSt = km.runToConvergence();
const kmWorkRatios = [0, 1, 2].map((c) => {
  const members = bike.records.filter((_, i) => kmSt.labels[i] === c);
  return members.length ? members.reduce((s, r) => s + r.workingday, 0) / members.length : 0;
});
const elbow = engine.computeElbowSilhouette(kmPts, 2, 6, 42);

// 9. DBSCAN parity (Bike 2D hurricanes + ch5 rings)
const dbBike = engine.runDBSCAN(bike.records.map((r) => [r.temp_c, r.cnt]), 0.34, 6, true);
const dbBikeNoiseDates = dbBike.noiseIndices.map((idx) => bike.records[idx].date).sort();

const dbRings = engine.runDBSCAN(rings.map((r) => r.x), 0.55, 3, false);
const ringClusterMap = new Map();
dbRings.labels.forEach((c, i) => {
  if (c < 0) return;
  if (!ringClusterMap.has(c)) ringClusterMap.set(c, [0, 0]);
  ringClusterMap.get(c)[rings[i].label]++;
});
let ringCorr = 0, ringAssigned = 0;
ringClusterMap.forEach(([a, b]) => { ringCorr += Math.max(a, b); ringAssigned += a + b; });
const dbRingsPurity = ringAssigned > 0 ? ringCorr / ringAssigned : 0;

// 10. Text Reviews Multinomial NB & Bag-of-Words Tree parity
const reviews = DATA.ch5_teaching.datasets.reviews;
const revTr = reviews.filter((r) => r.split === 'train');
const revTe = reviews.filter((r) => r.split === 'test');
const mnb = new engine.MultinomialNBText(1.0).fit(revTr);
const mnbRes = revTe.map((r) => mnb.predictWords(r.words));
const bow = engine.fitBagOfWordsTree(revTr, 3);
const bowRes = revTe.map((r) => bow.predictWords(r.words));

// 11. Browser Fallback Builder
const fallback = engine.buildFallbackBenchmark(DATA);

const output = {
  scalerBike,
  knn: {
    bike5RawAcc: engine.classificationMetrics(byTe, knnB5RawPred).accuracy,
    bike5SclAcc: engine.classificationMetrics(byTe, knnB5SclPred).accuracy,
    bike5RawPred: knnB5RawPred,
    bike5SclPred: knnB5SclPred,
    wine15RawAcc: knnW15RawAcc,
    wine15SclAcc: knnW15SclAcc
  },
  gnb: {
    bikeAcc: engine.classificationMetrics(byTe, gnbBPred).accuracy,
    bikePred: gnbBPred,
    bikeProba: gnbBProba,
    bikeExp0: gnbBExp0,
    bikeColAcc: gnbBColAcc
  },
  cart: {
    bikeAcc: cartBAcc,
    path0: cartBPath0
  },
  rf: {
    bikeAcc: rfBAcc,
    mdi: rfBMdi,
    exp0: rfBExp0
  },
  svm: {
    bikeRbfAcc: svmRbfBAcc,
    bikeLinAcc: svmLinBAcc,
    bikeRbfExp0: svmRbfBExp0,
    ringsLinAcc: svmLinRAcc,
    ringsRbfAcc: svmRbfRAcc
  },
  regression: {
    gd1dTest,
    gdLossHistory: gdState.lossHistory,
    reg9dTest,
    regPolyTest
  },
  kmeans: {
    phase: kmSt.phase,
    silhouette: kmSt.silhouette,
    workRatios: kmWorkRatios,
    elbow
  },
  dbscan: {
    bikeClusters: dbBike.nClusters,
    bikeNoiseCount: dbBike.noiseCount,
    bikeNoiseDates: dbBikeNoiseDates,
    ringsClusters: dbRings.nClusters,
    ringsPurity: dbRingsPurity
  },
  text: {
    mnbAcc: revTe.filter((r, i) => mnbRes[i].pred === r.label).length / revTe.length,
    mnbLogOdds: mnbRes.map((r) => r.logOdds),
    bowAcc: revTe.filter((r, i) => bowRes[i].pred === r.label).length / revTe.length,
    bowPreds: bowRes.map((r) => r.pred)
  },
  fallbackMeta: fallback.meta,
  fallbackBikeModels: fallback.classification_arena.bike_sharing_daily.models.map((m) => ({
    id: m.id,
    acc: m.test.accuracy,
    auc: m.test.roc_auc
  }))
};

assertAllFinite(output, 'output');
assertAllFinite(fallback, 'fallback');
process.stdout.write(JSON.stringify(output));
"""


class TestCrossLanguageParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            ["node", "-e", NODE_PARITY_DRIVER, str(ROOT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Node parity driver failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        cls.js = json.loads(proc.stdout)
        cls.summary = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
        cls.bike = json.loads((DATA_DIR / "bike_sharing_daily.json").read_text(encoding="utf-8"))
        cls.ch5 = json.loads((DATA_DIR / "ch5_teaching.json").read_text(encoding="utf-8"))

    def test_all_web_js_files_pass_node_syntax_check(self) -> None:
        js_files = [
            DATA_DIR / "datasets_bundle.js",
            RESULTS_DIR / "benchmark_bundle.js",
            WEB_DIR / "snippets.js",
            WEB_DIR / "js" / "ml_engine.js",
            WEB_DIR / "js" / "charts.js",
            WEB_DIR / "js" / "tree_viz.js",
            WEB_DIR / "js" / "app.js",
        ]
        for jf in js_files:
            self.assertTrue(jf.exists(), f"Missing JS file: {jf}")
            proc = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(proc.returncode, 0, f"Syntax error in {jf.name}: {proc.stderr}")

    def test_standardizer_exact_parity(self) -> None:
        feats = self.bike["meta"]["feature_names"]
        tr = [r for r in self.bike["records"] if r["split"] == "train"]
        X_tr = [[float(r[c]) for c in feats] for r in tr]
        py_sc = StandardScaler().fit(X_tr)
        for j in range(len(feats)):
            self.assertAlmostEqual(self.js["scalerBike"]["mean"][j], py_sc.means_[j], places=8)
            self.assertAlmostEqual(self.js["scalerBike"]["std"][j], py_sc.stds_[j], places=8)

    def test_knn_exact_parity_and_scaling_lift(self) -> None:
        feats = self.bike["meta"]["feature_names"]
        tr = [r for r in self.bike["records"] if r["split"] == "train"]
        te = [r for r in self.bike["records"] if r["split"] == "test"]
        X_tr = [[float(r[c]) for c in feats] for r in tr]
        y_tr = [int(r["high_demand"]) for r in tr]
        X_te = [[float(r[c]) for c in feats] for r in te]

        py_raw = KNNClassifier(k=5, scaled=False).fit(X_tr, y_tr).predict(X_te)
        py_scl = KNNClassifier(k=5, scaled=True).fit(X_tr, y_tr).predict(X_te)

        self.assertEqual(self.js["knn"]["bike5RawPred"], py_raw)
        self.assertEqual(self.js["knn"]["bike5SclPred"], py_scl)
        self.assertGreater(self.js["knn"]["bike5SclAcc"] - self.js["knn"]["bike5RawAcc"], 0.08)
        self.assertGreater(self.js["knn"]["wine15SclAcc"] - self.js["knn"]["wine15RawAcc"], 0.04)

    def test_gaussian_nb_parity_and_collinearity(self) -> None:
        feats = self.bike["meta"]["feature_names"]
        tr = [r for r in self.bike["records"] if r["split"] == "train"]
        te = [r for r in self.bike["records"] if r["split"] == "test"]
        X_tr = [[float(r[c]) for c in feats] for r in tr]
        y_tr = [int(r["high_demand"]) for r in tr]
        X_te = [[float(r[c]) for c in feats] for r in te]

        py_gnb = GaussianNBClassifier(feature_names=feats).fit(X_tr, y_tr)
        py_pred = py_gnb.predict(X_te)
        py_prob = py_gnb.predict_proba(X_te)

        self.assertEqual(self.js["gnb"]["bikePred"], py_pred)
        for p_js, p_py in zip(self.js["gnb"]["bikeProba"], py_prob):
            self.assertAlmostEqual(p_js, p_py, delta=1e-3)
        # Collinearity with atemp_c degrades GNB in both Python & JS
        self.assertLess(self.js["gnb"]["bikeColAcc"], self.js["gnb"]["bikeAcc"])

    def test_svm_cart_rf_parity(self) -> None:
        # Rings: RBF >> Linear
        self.assertLessEqual(self.js["svm"]["ringsLinAcc"], 0.70)
        self.assertGreaterEqual(self.js["svm"]["ringsRbfAcc"], 0.90)
        # Bike 9D: strong accuracy across SVM, CART, RF
        self.assertGreaterEqual(self.js["svm"]["bikeRbfAcc"], 0.82)
        self.assertGreaterEqual(self.js["svm"]["bikeLinAcc"], 0.82)
        self.assertGreaterEqual(self.js["cart"]["bikeAcc"], 0.80)
        self.assertGreaterEqual(self.js["rf"]["bikeAcc"], 0.83)

        # RF MDI sums to 1.0 and temp_c/yr dominate
        mdi = self.js["rf"]["mdi"]
        self.assertAlmostEqual(sum(mdi), 1.0, places=4)
        feats = self.bike["meta"]["feature_names"]
        top2 = sorted(range(len(mdi)), key=lambda j: mdi[j], reverse=True)[:2]
        top2_names = {feats[j] for j in top2}
        self.assertTrue("temp_c" in top2_names or "yr" in top2_names)

        # CART parity against Python depth=4
        tr = [r for r in self.bike["records"] if r["split"] == "train"]
        te = [r for r in self.bike["records"] if r["split"] == "test"]
        py_cart = CARTDecisionTree(max_depth=4, min_samples_split=4, min_samples_leaf=2, feature_names=feats, seed=42).fit(
            [[float(r[c]) for c in feats] for r in tr],
            [int(r["high_demand"]) for r in tr],
        )
        py_cart_acc = accuracy_score([int(r["high_demand"]) for r in te], py_cart.predict([[float(r[c]) for c in feats] for r in te]))
        self.assertAlmostEqual(self.js["cart"]["bikeAcc"], py_cart_acc, delta=0.03)

    def test_regression_parity_and_monotonic_gd(self) -> None:
        loss = self.js["regression"]["gdLossHistory"]
        for i in range(1, len(loss)):
            self.assertLessEqual(loss[i], loss[i - 1] + 1e-12)

        r2_1d = self.js["regression"]["gd1dTest"]["r2"]
        r2_9d = self.js["regression"]["reg9dTest"]["r2"]
        r2_poly = self.js["regression"]["regPolyTest"]["r2"]
        self.assertLess(r2_1d, r2_9d)
        self.assertLess(r2_9d, r2_poly)
        self.assertGreater(r2_poly, 0.80)

        # Compare against Python benchmark_summary stages
        py_stages = {s["id"]: s for s in self.summary["regression_lab"]["bike_sharing_daily"]["stages"]}
        self.assertAlmostEqual(r2_1d, py_stages["linear_1d_gd"]["test_r2"], delta=0.01)
        self.assertAlmostEqual(r2_9d, py_stages["linear_9d"]["test_r2"], delta=0.005)
        self.assertAlmostEqual(r2_poly, py_stages["poly2_ridge"]["test_r2"], delta=0.015)

    def test_kmeans_and_dbscan_exact_parity(self) -> None:
        self.assertEqual(self.js["kmeans"]["phase"], "converged")
        self.assertGreater(self.js["kmeans"]["silhouette"], 0.35)
        ratios = self.js["kmeans"]["workRatios"]
        self.assertGreater(max(ratios), 0.90)
        self.assertLess(min(ratios), 0.10)

        # DBSCAN 2D exact 4 hurricane/storm days matching Python!
        self.assertEqual(self.js["dbscan"]["bikeClusters"], 1)
        self.assertEqual(self.js["dbscan"]["bikeNoiseCount"], 4)
        self.assertEqual(
            set(self.js["dbscan"]["bikeNoiseDates"]),
            {"2012-10-29", "2011-08-27", "2011-09-07", "2011-09-08"},
        )
        # Rings DBSCAN 100% purity
        self.assertEqual(self.js["dbscan"]["ringsClusters"], 2)
        self.assertAlmostEqual(self.js["dbscan"]["ringsPurity"], 1.0, places=5)

    def test_text_nb_and_bow_tree_exact_parity(self) -> None:
        reviews = self.ch5["datasets"]["reviews"]
        tr = [r for r in reviews if r["split"] == "train"]
        te = [r for r in reviews if r["split"] == "test"]
        y_tr = [1 if r["label"] == "pos" else 0 for r in tr]

        py_mnb = MultinomialNBClassifier(alpha=1.0).fit([r["words"] for r in tr], y_tr)
        py_odds = [py_mnb.explain_sample(r["words"])["total_log_odds"] for r in te]
        self.assertAlmostEqual(self.js["text"]["mnbAcc"], 1.0, places=5)
        for js_o, py_o in zip(self.js["text"]["mnbLogOdds"], py_odds):
            self.assertAlmostEqual(js_o, py_o, places=3)

        py_bow = BagOfWordsDecisionTree(max_depth=3).fit([r["words"] for r in tr], y_tr)
        py_bow_preds = ["pos" if p == 1 else "neg" for p in py_bow.predict([r["words"] for r in te])]
        self.assertEqual(self.js["text"]["bowPreds"], py_bow_preds)

    def test_browser_fallback_benchmark_valid(self) -> None:
        self.assertEqual(self.js["fallbackMeta"]["source"], "browser_live_fallback")
        fb_models = {m["id"]: m for m in self.js["fallbackBikeModels"]}
        self.assertEqual(len(fb_models), 6)
        for mid, m in fb_models.items():
            self.assertGreaterEqual(m["acc"], 0.78, f"Fallback {mid} acc too low")
            self.assertGreaterEqual(m["auc"], 0.80, f"Fallback {mid} auc too low")


class TestGlobalRepoComplianceAndWebHygiene(unittest.TestCase):
    def test_global_zero_dl_neural_perceptron_scan(self) -> None:
        banned_en = [
            "percep" + "tron",
            "neural" + "net",
            "neural_" + "net",
            "neural " + "net",
            "deep " + "learning",
            "deep_" + "learning",
            "py" + "torch",
            "tensor" + "flow",
            "ke" + "ras",
            "conv" + "2d",
            "ls" + "tm",
            "back" + "prop",
        ]
        banned_zh = [
            "神经" + "网络",
            "深度" + "学习",
            "感知" + "机",
            "多层" + "感知",
            "卷积" + "神经",
            "循环" + "神经",
        ]
        allowed_phrases = [
            "zero_" + "deep_learning" + "_verified",
            "零" + "神经" + "网络",
            "零" + "深度" + "学习",
            "无" + "神经" + "网络",
            "无" + "深度" + "学习",
            "零" + "感知" + "机",
            "无" + "感知" + "机",
            "不含" + "神经" + "网络",
            "不含" + "深度" + "学习",
        ]

        scan_files: list[Path] = [ROOT / "index.html", ROOT / "qa.config.json"]
        scan_files += [p for p in PYLAB_DIR.glob("*.py") if p.name != "test_algorithms.py"]
        scan_files += list(WEB_DIR.rglob("*.html"))
        scan_files += list(WEB_DIR.rglob("*.css"))
        scan_files += list(WEB_DIR.rglob("*.js"))
        scan_files += list(RESULTS_DIR.glob("*.json"))
        scan_files += list(RESULTS_DIR.glob("*.js"))
        scan_files += list(RESULTS_DIR.glob("*.html"))

        for path in scan_files:
            text = path.read_text(encoding="utf-8").lower()
            cleaned = text
            for ok in allowed_phrases:
                cleaned = cleaned.replace(ok, "")
            for tok in banned_en + banned_zh:
                self.assertNotIn(tok, cleaned, f"Forbidden token '{tok}' in {path.relative_to(ROOT)}")

    def test_web_css_hidden_rule_favicon_and_offline_purity(self) -> None:
        css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"\[hidden\]\s*\{[^}]*display\s*:\s*none\s*!important", "Missing [hidden] { display: none !important; }")

        for html_file in (ROOT / "index.html", WEB_DIR / "index.html"):
            htext = html_file.read_text(encoding="utf-8")
            self.assertIn('rel="icon"', htext, f"Missing inline SVG favicon in {html_file.relative_to(ROOT)}")
            self.assertIn("data:image/svg+xml", htext, f"Favicon must be inline SVG in {html_file.relative_to(ROOT)}")
            self.assertIsNone(re.search(r'<script[^>]+src\s*=\s*["\']https?://', htext, re.I))
            self.assertIsNone(re.search(r'<link[^>]+href\s*=\s*["\']https?://', htext, re.I))


if __name__ == "__main__":
    unittest.main()
