"""Independent Verifier audit suite for py-core, data integrity, and SPEC §5.2 contract.

Run from project root:
    python -m unittest tests/test_py_core_audit.py -v
"""
from __future__ import annotations

import ast
import hashlib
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


def _walk_numbers(obj: Any, path: str = "$") -> list[tuple[str, float]]:
    bad: list[tuple[str, float]] = []
    if isinstance(obj, bool):
        return bad
    if isinstance(obj, (int, float)):
        if math.isnan(obj) or math.isinf(obj):
            bad.append((path, obj))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(_walk_numbers(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_walk_numbers(v, f"{path}.{k}"))
    return bad


class TestDataIntegrity(unittest.TestCase):
    def test_manifest_sha256_all_files_intact(self) -> None:
        manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        self.assertGreaterEqual(len(files), 11)
        for rel, meta in files.items():
            fpath = DATA_DIR / rel
            self.assertTrue(fpath.exists(), f"Missing data file: {rel}")
            raw = fpath.read_bytes()
            self.assertEqual(len(raw), meta["bytes"], f"Byte size changed for {rel}")
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(digest, meta["sha256"], f"SHA-256 mismatch for {rel}")


class TestPyCoreCompliance(unittest.TestCase):
    def test_pure_stdlib_imports_via_ast(self) -> None:
        local_mods = {p.stem for p in PYLAB_DIR.glob("*.py")} | {"python-lab"}
        stdlib = set(sys.stdlib_module_names)
        py_files = sorted(PYLAB_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(
                            top,
                            stdlib | local_mods,
                            f"Non-stdlib import '{alias.name}' in {path.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    if node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(
                            top,
                            stdlib | local_mods,
                            f"Non-stdlib from-import '{node.module}' in {path.name}",
                        )

    def test_zero_forbidden_dl_neural_perceptron_terms(self) -> None:
        # Build tokens dynamically to avoid self-matching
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
            "sk" + "learn",
            "num" + "py",
            "sci" + "py",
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
        # Whitelist only the exact SPEC schema boolean key name & benign compliance note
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

        targets = [p for p in PYLAB_DIR.glob("*.py") if p.name != "test_algorithms.py"]
        targets += list(RESULTS_DIR.glob("*.json"))
        targets += list(RESULTS_DIR.glob("*.js"))
        targets += list(RESULTS_DIR.glob("*.html"))

        for path in targets:
            text = path.read_text(encoding="utf-8").lower()
            cleaned = text
            for ok in allowed_phrases:
                cleaned = cleaned.replace(ok, "")
            for tok in banned_en + banned_zh:
                self.assertNotIn(tok, cleaned, f"Forbidden token '{tok}' found in {path.relative_to(ROOT)}")


class TestBenchmarkSchemaAndMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = json.loads((RESULTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
        cls.bike = json.loads((DATA_DIR / "bike_sharing_daily.json").read_text(encoding="utf-8"))

    def test_no_nan_or_inf_anywhere(self) -> None:
        bad = _walk_numbers(self.summary)
        self.assertEqual(bad, [], f"Found NaN/Inf values: {bad}")

    def test_bundle_js_executes_in_node_and_equals_json(self) -> None:
        bundle_path = RESULTS_DIR / "benchmark_bundle.js"
        js_code = (
            "const fs = require('fs'); const vm = require('vm'); "
            "const sandbox = { window: {} }; "
            f"vm.runInNewContext(fs.readFileSync({json.dumps(str(bundle_path))}, 'utf8'), sandbox); "
            "process.stdout.write(JSON.stringify(sandbox.window.ML_BENCHMARK_RESULTS));"
        )
        proc = subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True, encoding="utf-8")
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed, self.summary)

    def test_spec_5_2_classification_arena_exact(self) -> None:
        arena = self.summary["classification_arena"]

        # 1. Bike
        bike_cls = arena["bike_sharing_daily"]
        self.assertEqual(bike_cls["n_train"], 511)
        self.assertEqual(bike_cls["n_val"], 108)
        self.assertEqual(bike_cls["n_test"], 112)
        expected_feats = ["yr", "temp_c", "hum_pct", "wind_kmh", "weathersit", "workingday", "holiday", "month_sin", "month_cos"]
        self.assertEqual(bike_cls["feature_names"], expected_feats)

        by_id_b = {m["id"]: m for m in bike_cls["models"]}
        self.assertEqual(set(by_id_b.keys()), {"svm_rbf", "svm_linear", "random_forest", "cart_tree", "knn_scaled", "gaussian_nb"})
        for mid, m in by_id_b.items():
            cm = m["confusion_matrix"]
            tn, fp = cm[0]
            fn, tp = cm[1]
            self.assertEqual(tn + fp + fn + tp, 112, f"{mid} CM sum != 112")
            calc_acc = (tp + tn) / 112.0
            self.assertAlmostEqual(m["test"]["accuracy"], calc_acc, places=3, msg=f"{mid} acc mismatch")
            self.assertIn("val", m)
            self.assertIn("roc_auc", m["test"])
            self.assertGreaterEqual(m["test"]["roc_auc"], 0.80, f"{mid} bike AUC too low")
            self.assertGreaterEqual(len(m["roc_curve"]), 2)
            self.assertEqual(m["roc_curve"][0], [0.0, 0.0])
            self.assertEqual(m["roc_curve"][-1], [1.0, 1.0])

        ab_b = bike_cls["ablations"]
        self.assertGreater(ab_b["knn_scaling"]["delta"], 0.05)
        self.assertEqual(len(ab_b["tree_depth_curve"]), 10)
        self.assertGreaterEqual(len(ab_b["svm_kernel_grid"]["val_accuracy_matrix"]), 3)
        self.assertEqual(len(ab_b["rf_feature_importance"]), 9)
        self.assertIn("root", ab_b["best_cart_tree"])
        self.assertIn("gnb_collinearity", ab_b)
        self.assertLessEqual(ab_b["gnb_collinearity"]["delta"], 0.0)

        # 2. Wine
        wine_cls = arena["wine_quality_red"]
        self.assertEqual(wine_cls["n_train"], 1118)
        self.assertEqual(wine_cls["n_val"], 239)
        self.assertEqual(wine_cls["n_test"], 242)
        by_id_w = {m["id"]: m for m in wine_cls["models"]}
        self.assertEqual(set(by_id_w.keys()), {"svm_rbf", "svm_linear", "random_forest", "cart_tree", "knn_scaled", "gaussian_nb"})
        for mid, m in by_id_w.items():
            cm = m["confusion_matrix"]
            self.assertEqual(sum(cm[0]) + sum(cm[1]), 242, f"wine {mid} CM sum != 242")
        self.assertGreater(
            by_id_w["svm_rbf"]["test"]["accuracy"],
            by_id_w["svm_linear"]["test"]["accuracy"],
            "Wine RBF SVM should beat Linear SVM",
        )
        self.assertGreater(wine_cls["ablations"]["knn_scaling"]["delta"], 0.03)

        # 3. ch5_rings
        rings_cls = arena["ch5_rings"]
        by_id_r = {m["id"]: m for m in rings_cls["models"]}
        self.assertEqual(set(by_id_r.keys()), {"svm_linear", "svm_rbf", "knn_scaled", "cart_tree"})
        self.assertGreaterEqual(by_id_r["svm_rbf"]["test"]["accuracy"], 0.90)
        self.assertLessEqual(by_id_r["svm_linear"]["test"]["accuracy"], 0.70)

    def test_spec_5_2_regression_and_sandy_ablation(self) -> None:
        reg = self.summary["regression_lab"]["bike_sharing_daily"]
        stages = {s["id"]: s for s in reg["stages"]}
        self.assertEqual(set(stages.keys()), {"linear_1d_gd", "linear_9d", "poly2_ridge"})
        self.assertLess(stages["linear_1d_gd"]["test_r2"], stages["linear_9d"]["test_r2"])
        self.assertLess(stages["linear_9d"]["test_r2"], stages["poly2_ridge"]["test_r2"])
        self.assertGreater(stages["poly2_ridge"]["test_r2"], 0.80)
        self.assertIn("loss_curve", stages["linear_1d_gd"])
        self.assertGreaterEqual(len(stages["linear_1d_gd"]["loss_curve"]), 10)

        sandy = reg["sandy_anomaly_ablation"]
        self.assertIn("2012-10-29", sandy["removed_dates"])
        # Check which split 2012-10-29 actually belongs to in bike_sharing_daily.json
        sandy_rec = [r for r in self.bike["records"] if r["date"] == "2012-10-29"][0]
        self.assertEqual(sandy_rec["cnt"], 22)
        print(f"  [Info] 2012-10-29 split={sandy_rec['split']}, sandy_ablation={sandy}")
        self.assertGreaterEqual(len(reg["sample_predictions"]), 5)

    def test_spec_5_2_unsupervised_and_text(self) -> None:
        unsup = self.summary["unsupervised_lab"]
        km = unsup["bike_kmeans_mobility"]
        self.assertEqual(km["features"], ["casual", "registered"])
        self.assertEqual(len(km["k3_profiles"]), 3)
        self.assertEqual(sum(p["count"] for p in km["k3_profiles"]), 731)
        ratios = [p["workingday_ratio"] for p in km["k3_profiles"]]
        self.assertGreater(max(ratios), 0.90)
        self.assertLess(min(ratios), 0.10)

        db2 = unsup["bike_dbscan_anomalies"]["mode_2d"]
        self.assertEqual(db2["clusters"], 1)
        self.assertEqual(db2["noise_count"], 4)
        noise_dates = {r["date"] for r in db2["noise_records"]}
        self.assertEqual(noise_dates, {"2012-10-29", "2011-08-27", "2011-09-07", "2011-09-08"})

        db3 = unsup["bike_dbscan_anomalies"]["mode_3d"]
        self.assertTrue(db3["sandy_detected"])
        self.assertTrue(db3["irene_detected"])

        rc = unsup["ch5_rings_comparison"]
        self.assertEqual(rc["dbscan_clusters"], 2)
        self.assertAlmostEqual(rc["dbscan_purity"], 1.0, places=4)
        self.assertLess(rc["kmeans_k2_purity"], 0.65)

        txt = self.summary["text_review_lab"]
        self.assertEqual(txt["dataset"], "ch5_teaching.reviews")
        self.assertGreaterEqual(txt["multinomial_nb"]["test_accuracy"], 0.83)
        self.assertGreaterEqual(txt["bag_of_words_tree"]["test_accuracy"], 0.83)

    def test_offline_html_reports_self_contained(self) -> None:
        for fname in ("report_classification_arena.html", "report_mobility_regression_clustering.html"):
            p = RESULTS_DIR / fname
            self.assertTrue(p.exists())
            html_txt = p.read_text(encoding="utf-8")
            self.assertIn("<svg", html_txt)
            # No external script/stylesheet/img CDN calls
            self.assertIsNone(re.search(r'<script[^>]+src\s*=\s*["\']https?://', html_txt, re.I))
            self.assertIsNone(re.search(r'<link[^>]+href\s*=\s*["\']https?://', html_txt, re.I))
            self.assertIsNone(re.search(r'<img[^>]+src\s*=\s*["\']https?://', html_txt, re.I))

    def test_all_cli_subcommands(self) -> None:
        cmds = [
            ["svm", "--dataset", "rings", "--kernel", "rbf", "--C", "2.0", "--gamma", "0.8"],
            ["rf", "--dataset", "bike", "--n-estimators", "15", "--max-depth", "6"],
            ["tree", "--dataset", "reviews", "--max-depth", "3"],
            ["knn", "--dataset", "bike", "--k", "5"],
            ["nb", "--dataset", "reviews", "--alpha", "1.0"],
            ["regression", "--stage", "poly2", "--lambda", "1.0"],
            ["kmeans", "--k", "3"],
            ["dbscan", "--mode", "2d", "--eps", "0.34", "--min-points", "6"],
        ]
        for args in cmds:
            proc = subprocess.run(
                [sys.executable, str(PYLAB_DIR / "cli.py"), "--json", *args],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
            )
            payload = json.loads(proc.stdout)
            self.assertIn("task", payload)


if __name__ == "__main__":
    unittest.main()
