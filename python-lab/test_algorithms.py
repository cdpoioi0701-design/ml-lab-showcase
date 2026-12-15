"""Comprehensive unit and contract tests for CH5 Classical ML Lab.

Run from project root:
    python -m unittest python-lab/test_algorithms.py -v
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYLAB_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

if str(PYLAB_DIR) not in sys.path:
    sys.path.insert(0, str(PYLAB_DIR))

from metrics import (  # noqa: E402
    StandardScaler,
    accuracy_score,
    clustering_purity,
    confusion_matrix_binary,
    precision_recall_f1,
    r2_score,
    rmse_score,
    roc_curve_and_auc,
    silhouette_score,
)
from regression import (  # noqa: E402
    GradientDescentLinearRegression1D,
    RidgeRegression,
    solve_linear_system,
)
from supervised import (  # noqa: E402
    BagOfWordsDecisionTree,
    CARTDecisionTree,
    GaussianNBClassifier,
    KNNClassifier,
    MultinomialNBClassifier,
    RandomForestClassifier,
    SMOClassifier,
)
from unsupervised import DBSCANClusterer, KMeansClusterer  # noqa: E402


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestComplianceAndAntiLeakage(unittest.TestCase):
    def test_zero_data_leakage_and_scaler_parity(self) -> None:
        bike = _load_json(DATA_DIR / "bike_sharing_daily.json")
        feats = bike["meta"]["feature_names"]
        forbidden = {"casual", "registered", "cnt", "historical_event", "id", "date"}
        self.assertEqual(set(feats).intersection(forbidden), set())

        tr_rows = [r for r in bike["records"] if r["split"] == "train"]
        all_rows = bike["records"]
        X_tr = [[float(r[c]) for c in feats] for r in tr_rows]
        X_all = [[float(r[c]) for c in feats] for r in all_rows]

        scaler_tr = StandardScaler().fit(X_tr)
        scaler_all = StandardScaler().fit(X_all)

        # Must match metadata train_scaler exactly
        for j, col in enumerate(feats):
            ref = bike["meta"]["train_scaler"][col]
            self.assertAlmostEqual(scaler_tr.means_[j], ref["mean"], places=4)
            self.assertAlmostEqual(scaler_tr.stds_[j], ref["std"], places=4)

        # Train-only statistics must differ from full-dataset statistics
        diffs = [abs(a - b) for a, b in zip(scaler_tr.means_, scaler_all.means_)]
        self.assertGreater(max(diffs), 1e-4)

    def test_zero_forbidden_libraries_and_algorithms_scan(self) -> None:
        # Assemble banned tokens dynamically to avoid self-matching
        banned_libs = [
            "sk" + "learn",
            "num" + "py",
            "sci" + "py",
            "py" + "torch",
            "import " + "torch",
            "tensor" + "flow",
            "ke" + "ras",
            "xg" + "boost",
            "light" + "gbm",
        ]
        banned_algos = [
            "percep" + "tron",
            "neural_" + "net",
            "neural " + "net",
            "multi-layer",
            "conv" + "2d",
            "ls" + "tm",
            "back" + "prop",
        ]
        allowed_schema_key = "zero_" + "deep_learning" + "_verified"

        files_to_scan = [
            p for p in PYLAB_DIR.glob("*.py")
            if p.name != "test_algorithms.py"
        ]
        for path in files_to_scan:
            text = path.read_text(encoding="utf-8").lower()
            text_clean = text.replace(allowed_schema_key, "")
            for tok in banned_libs + banned_algos:
                self.assertNotIn(tok, text_clean, f"Forbidden token '{tok}' found in {path.name}")

        for html_path in RESULTS_DIR.glob("*.html"):
            htext = html_path.read_text(encoding="utf-8").lower()
            for tok in banned_libs + banned_algos:
                self.assertNotIn(tok, htext, f"Forbidden token '{tok}' found in {html_path.name}")


class TestMetricsAndLinearAlgebra(unittest.TestCase):
    def test_classification_metrics_and_roc(self) -> None:
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 0, 1]
        cm = confusion_matrix_binary(y_true, y_pred)
        self.assertEqual(cm, [[1, 1], [1, 1]])
        self.assertAlmostEqual(accuracy_score(y_true, y_pred), 0.5)
        p, r, f1 = precision_recall_f1(y_true, y_pred)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(f1, 0.5)

        # Perfect separation -> AUC = 1.0
        _, auc_perf = roc_curve_and_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(auc_perf, 1.0, places=6)
        # Tied scores -> AUC = 0.5
        _, auc_tied = roc_curve_and_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(auc_tied, 0.5, places=6)
        # Known 0.75 AUC
        _, auc_mid = roc_curve_and_auc([0, 1, 0, 1], [0.1, 0.4, 0.6, 0.9])
        self.assertAlmostEqual(auc_mid, 0.75, places=6)

    def test_gaussian_elimination_and_silhouette(self) -> None:
        A = [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]]
        b = [8.0, -11.0, -3.0]
        sol = solve_linear_system(A, b)
        for got, exp in zip(sol, [2.0, 3.0, -1.0]):
            self.assertAlmostEqual(got, exp, places=7)

        pts = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [10.0, 10.0], [10.1, 10.0], [10.0, 10.1]]
        labels = [0, 0, 0, 1, 1, 1]
        self.assertGreater(silhouette_score(pts, labels), 0.95)


class TestSupervisedAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bike = _load_json(DATA_DIR / "bike_sharing_daily.json")
        cls.wine = _load_json(DATA_DIR / "wine_quality_red.json")
        cls.ch5 = _load_json(DATA_DIR / "ch5_teaching.json")

        bf = cls.bike["meta"]["feature_names"]
        cls.bike_feats = bf
        cls.b_Xtr = [[float(r[c]) for c in bf] for r in cls.bike["records"] if r["split"] == "train"]
        cls.b_ytr = [int(r["high_demand"]) for r in cls.bike["records"] if r["split"] == "train"]
        cls.b_Xte = [[float(r[c]) for c in bf] for r in cls.bike["records"] if r["split"] == "test"]
        cls.b_yte = [int(r["high_demand"]) for r in cls.bike["records"] if r["split"] == "test"]

        wf = cls.wine["meta"]["feature_names"]
        cls.wine_feats = wf
        cls.w_Xtr = [[float(r[c]) for c in wf] for r in cls.wine["records"] if r["split"] == "train"]
        cls.w_ytr = [int(r["premium_wine"]) for r in cls.wine["records"] if r["split"] == "train"]
        cls.w_Xte = [[float(r[c]) for c in wf] for r in cls.wine["records"] if r["split"] == "test"]
        cls.w_yte = [int(r["premium_wine"]) for r in cls.wine["records"] if r["split"] == "test"]

    def test_svm_rings_nonlinear_vs_linear_and_explain(self) -> None:
        rings = self.ch5["datasets"]["rings"]
        tr = [r for r in rings if r["split"] == "train"]
        te = [r for r in rings if r["split"] == "test"]
        scaler = StandardScaler().fit([r["x"] for r in tr])
        X_tr = scaler.transform([r["x"] for r in tr])
        y_tr = [int(r["label"]) for r in tr]
        X_te = scaler.transform([r["x"] for r in te])
        y_te = [int(r["label"]) for r in te]

        svm_lin = SMOClassifier(kernel="linear", C=1.0, seed=42).fit(X_tr, y_tr)
        svm_rbf = SMOClassifier(kernel="rbf", C=2.0, gamma=0.8, seed=42).fit(X_tr, y_tr)

        lin_acc = accuracy_score(y_te, svm_lin.predict(X_te))
        rbf_acc = accuracy_score(y_te, svm_rbf.predict(X_te))
        self.assertLessEqual(lin_acc, 0.70)
        self.assertGreaterEqual(rbf_acc, 0.90)

        exp = svm_rbf.explain_sample(X_te[0], top_k=3)
        self.assertEqual(len(exp["top_support_vectors"]), 3)
        self.assertAlmostEqual(exp["score"], svm_rbf.decision_function_one(X_te[0]), places=4)

    def test_cart_tree_and_explain_consistency(self) -> None:
        tree = CARTDecisionTree(max_depth=4, feature_names=self.bike_feats, seed=42).fit(self.b_Xtr, self.b_ytr)
        preds = tree.predict(self.b_Xte)
        acc = accuracy_score(self.b_yte, preds)
        self.assertGreaterEqual(acc, 0.80)

        tree_json = tree.to_dict()
        self.assertIn("feature", tree_json)
        self.assertIn("threshold", tree_json)
        self.assertIn("left", tree_json)
        self.assertIn("right", tree_json)

        for x, pred in zip(self.b_Xte[:20], preds[:20]):
            info = tree.explain_sample(x)
            self.assertEqual(info["pred"], pred)
            self.assertGreaterEqual(len(info["path"]), 1)

    def test_random_forest_bike_and_importances(self) -> None:
        rf = RandomForestClassifier(n_estimators=30, max_depth=8, feature_names=self.bike_feats, seed=42).fit(
            self.b_Xtr, self.b_ytr
        )
        acc = accuracy_score(self.b_yte, rf.predict(self.b_Xte))
        self.assertGreaterEqual(acc, 0.84)

        mdi = rf.mdi_importances()
        self.assertAlmostEqual(sum(mdi), 1.0, places=5)
        perm = rf.permutation_importance(self.b_Xte, self.b_yte, n_repeats=4, seed=42)
        self.assertEqual(len(perm), len(self.bike_feats))
        # temp_c or yr must appear in top 2 by MDI
        top2 = sorted(range(len(mdi)), key=lambda j: mdi[j], reverse=True)[:2]
        top2_names = {self.bike_feats[j] for j in top2}
        self.assertTrue("temp_c" in top2_names or "yr" in top2_names)

    def test_knn_scaling_ablation(self) -> None:
        knn_raw_b = KNNClassifier(k=7, scaled=False).fit(self.b_Xtr, self.b_ytr)
        knn_scl_b = KNNClassifier(k=7, scaled=True).fit(self.b_Xtr, self.b_ytr)
        acc_raw_b = accuracy_score(self.b_yte, knn_raw_b.predict(self.b_Xte))
        acc_scl_b = accuracy_score(self.b_yte, knn_scl_b.predict(self.b_Xte))
        self.assertGreaterEqual(acc_scl_b - acc_raw_b, 0.05)

        exp = knn_scl_b.explain_sample(self.b_Xte[0])
        self.assertEqual(len(exp["neighbors"]), 7)
        dists = [n["distance"] for n in exp["neighbors"]]
        self.assertEqual(dists, sorted(dists))

        knn_raw_w = KNNClassifier(k=9, scaled=False).fit(self.w_Xtr, self.w_ytr)
        knn_scl_w = KNNClassifier(k=9, scaled=True).fit(self.w_Xtr, self.w_ytr)
        acc_raw_w = accuracy_score(self.w_yte, knn_raw_w.predict(self.w_Xte))
        acc_scl_w = accuracy_score(self.w_yte, knn_scl_w.predict(self.w_Xte))
        self.assertGreaterEqual(acc_scl_w - acc_raw_w, 0.04)

    def test_gaussian_and_multinomial_nb_and_bow_tree(self) -> None:
        gnb = GaussianNBClassifier(feature_names=self.bike_feats).fit(self.b_Xtr, self.b_ytr)
        probs = gnb.predict_proba(self.b_Xte)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertGreaterEqual(accuracy_score(self.b_yte, gnb.predict(self.b_Xte)), 0.80)

        exp = gnb.explain_sample(self.b_Xte[0])
        sum_llr = exp["prior_log_odds"] + sum(c["log_likelihood_ratio"] for c in exp["contributions"])
        self.assertAlmostEqual(sum_llr, exp["total_log_odds"], places=2)

        reviews = self.ch5["datasets"]["reviews"]
        tr = [r for r in reviews if r["split"] == "train"]
        te = [r for r in reviews if r["split"] == "test"]
        y_tr = [1 if r["label"] == "pos" else 0 for r in tr]
        y_te = [1 if r["label"] == "pos" else 0 for r in te]

        mnb = MultinomialNBClassifier(alpha=1.0).fit([r["words"] for r in tr], y_tr)
        self.assertGreaterEqual(accuracy_score(y_te, mnb.predict([r["words"] for r in te])), 0.80)
        texp = mnb.explain_sample(te[0]["words"])
        sum_tok = texp["prior_log_odds"] + sum(t["log_odds_contrib"] for t in texp["token_scores"])
        self.assertAlmostEqual(sum_tok, texp["total_log_odds"], places=2)

        bow = BagOfWordsDecisionTree(max_depth=3).fit([r["words"] for r in tr], y_tr)
        self.assertGreaterEqual(accuracy_score(y_te, bow.predict([r["words"] for r in te])), 0.80)


class TestRegressionAndUnsupervised(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bike = _load_json(DATA_DIR / "bike_sharing_daily.json")
        cls.ch5 = _load_json(DATA_DIR / "ch5_teaching.json")

    def test_gd_monotonic_convergence_and_stage_progression(self) -> None:
        feats = self.bike["meta"]["feature_names"]
        tr = [r for r in self.bike["records"] if r["split"] == "train"]
        te = [r for r in self.bike["records"] if r["split"] == "test"]
        y_tr = [float(r["cnt"]) for r in tr]
        y_te = [float(r["cnt"]) for r in te]

        gd = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(
            [float(r["temp_c"]) for r in tr], y_tr
        )
        # Monotonically decreasing loss across all steps (strictly during descent phase)
        for i in range(1, len(gd.mse_curve_)):
            self.assertLessEqual(gd.mse_curve_[i], gd.mse_curve_[i - 1])
        for i in range(1, 35):
            self.assertLess(gd.mse_curve_[i], gd.mse_curve_[i - 1])
        self.assertLess(gd.loss_curve_[-1], 0.25)
        self.assertAlmostEqual(gd.loss_curve_[0], 1.0, places=5)

        r2_1d = r2_score(y_te, gd.predict([float(r["temp_c"]) for r in te]))

        X_tr = [[float(r[c]) for c in feats] for r in tr]
        X_te = [[float(r[c]) for c in feats] for r in te]
        reg9 = RidgeRegression(lam=0.0, standardize=True, feature_names=feats).fit(X_tr, y_tr)
        r2_9d = r2_score(y_te, reg9.predict(X_te))

        reg_poly = RidgeRegression(
            lam=1.0,
            standardize=True,
            poly_square_indices=[feats.index("temp_c")],
            feature_names=feats,
        ).fit(X_tr, y_tr)
        r2_poly = r2_score(y_te, reg_poly.predict(X_te))

        self.assertLess(r2_1d, r2_9d)
        self.assertLess(r2_9d, r2_poly)
        self.assertGreaterEqual(r2_poly, 0.80)
        self.assertLess(rmse_score(y_te, reg_poly.predict(X_te)), 900.0)

    def test_kmeans_mobility_and_dbscan_hurricanes(self) -> None:
        records = self.bike["records"]
        X_mob = [[float(r["casual"]), float(r["registered"])] for r in records]
        km = KMeansClusterer(k=3, init="kmeans++", standardize=True, n_init=8, seed=42).fit(X_mob)
        for i in range(1, len(km.inertia_curve_)):
            self.assertLessEqual(km.inertia_curve_[i], km.inertia_curve_[i - 1] + 1e-6)

        work_ratios = []
        for c in range(3):
            mem = [records[i] for i, lbl in enumerate(km.labels_) if lbl == c]
            work_ratios.append(sum(r["workingday"] for r in mem) / len(mem))
        self.assertGreater(max(work_ratios), 0.85)
        self.assertLess(min(work_ratios), 0.15)

        # DBSCAN 2D must hit Hurricane Sandy (2012-10-29), Irene (2011-08-27), Lee (2011-09-07/08)
        X_db2 = [[float(r["temp_c"]), float(r["cnt"])] for r in records]
        db2 = DBSCANClusterer(eps=0.34, min_points=6, standardize=True).fit(X_db2)
        self.assertEqual(db2.n_clusters_, 1)
        self.assertEqual(len(db2.noise_indices_), 4)
        noise_dates = {records[i]["date"] for i in db2.noise_indices_}
        self.assertEqual(noise_dates, {"2012-10-29", "2011-08-27", "2011-09-07", "2011-09-08"})
        self.assertIn("core", db2.point_types_)
        self.assertIn("noise", db2.point_types_)
        insp = db2.inspect_point(db2.noise_indices_[0])
        self.assertEqual(insp["point_type"], "noise")

        # DBSCAN on ch5_rings beats K-Means dramatically
        rings = self.ch5["datasets"]["rings"]
        X_r = [r["x"] for r in rings]
        y_r = [int(r["label"]) for r in rings]
        km_r = KMeansClusterer(k=2, standardize=False, seed=42).fit(X_r)
        db_r = DBSCANClusterer(eps=0.55, min_points=3, standardize=False).fit(X_r)
        self.assertEqual(db_r.n_clusters_, 2)
        self.assertAlmostEqual(clustering_purity(y_r, db_r.labels_), 1.0, places=5)
        self.assertLessEqual(clustering_purity(y_r, km_r.labels_), 0.65)


class TestBenchmarkOutputsAndCLI(unittest.TestCase):
    def test_benchmark_summary_schema_and_bundle_parity(self) -> None:
        summary_path = RESULTS_DIR / "benchmark_summary.json"
        bundle_path = RESULTS_DIR / "benchmark_bundle.js"
        self.assertTrue(summary_path.exists(), "Run python-lab/run_all.py first.")
        self.assertTrue(bundle_path.exists(), "benchmark_bundle.js missing.")

        summary = _load_json(summary_path)
        for top_key in ("meta", "classification_arena", "regression_lab", "unsupervised_lab", "text_review_lab"):
            self.assertIn(top_key, summary)
        self.assertTrue(summary["meta"]["zero_deep_learning_verified"])
        self.assertEqual(summary["meta"]["seed"], 42)

        bike_cls = summary["classification_arena"]["bike_sharing_daily"]
        self.assertEqual(bike_cls["n_train"], 511)
        self.assertEqual(bike_cls["n_val"], 108)
        self.assertEqual(bike_cls["n_test"], 112)
        model_ids = {m["id"] for m in bike_cls["models"]}
        self.assertEqual(
            model_ids,
            {"svm_rbf", "svm_linear", "random_forest", "cart_tree", "knn_scaled", "gaussian_nb"},
        )
        for ab_key in ("knn_scaling", "svm_kernel_grid", "tree_depth_curve", "best_cart_tree", "rf_feature_importance", "gnb_collinearity"):
            self.assertIn(ab_key, bike_cls["ablations"])

        wine_cls = summary["classification_arena"]["wine_quality_red"]
        self.assertEqual(wine_cls["n_train"], 1118)
        self.assertEqual(wine_cls["n_val"], 239)
        self.assertEqual(wine_cls["n_test"], 242)

        # Verify bundle parses cleanly to identical dict
        bundle_text = bundle_path.read_text(encoding="utf-8")
        prefix = "window.ML_BENCHMARK_RESULTS = "
        idx = bundle_text.find(prefix)
        self.assertGreaterEqual(idx, 0)
        raw_json = bundle_text[idx + len(prefix) :].strip().rstrip(";")
        bundle_obj = json.loads(raw_json)
        self.assertEqual(bundle_obj["meta"]["generated_at"], summary["meta"]["generated_at"])

        # Verify two offline HTML reports exist and contain inline SVG
        for fname in ("report_classification_arena.html", "report_mobility_regression_clustering.html"):
            rp = RESULTS_DIR / fname
            self.assertTrue(rp.exists(), f"Missing offline HTML report {fname}")
            content = rp.read_text(encoding="utf-8")
            self.assertGreater(len(content), 4000)
            self.assertIn("<svg", content)

    def test_cli_entry_points(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PYLAB_DIR / "cli.py"), "--json", "dbscan", "--mode", "2d"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["clusters"], 1)
        self.assertEqual(data["noise_count"], 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
