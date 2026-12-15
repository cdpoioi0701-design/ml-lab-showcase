"""Reproducible full benchmark runner for CH5 Classical ML Lab.

Run from project root:
    python python-lab/run_all.py

Generates:
- results/benchmark_summary.json  (strictly conforming to docs/SPEC.md §5.2)
- results/benchmark_bundle.js     (window.ML_BENCHMARK_RESULTS = ...;)
- results/report_classification_arena.html
- results/report_mobility_regression_clustering.html
"""
from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

# Support direct execution (`python python-lab/run_all.py`) and package import
ROOT = Path(__file__).resolve().parent.parent
PYLAB_DIR = Path(__file__).resolve().parent
if str(PYLAB_DIR) not in sys.path:
    sys.path.insert(0, str(PYLAB_DIR))

from metrics import (  # noqa: E402
    StandardScaler,
    accuracy_score,
    clustering_purity,
    confusion_matrix_binary,
    evaluate_binary_classification,
    evaluate_regression,
    precision_recall_f1,
    roc_curve_and_auc,
)
from regression import GradientDescentLinearRegression1D, RidgeRegression  # noqa: E402
from report_builder import write_offline_reports  # noqa: E402
from supervised import (  # noqa: E402
    BagOfWordsDecisionTree,
    CARTDecisionTree,
    GaussianNBClassifier,
    KNNClassifier,
    MultinomialNBClassifier,
    RandomForestClassifier,
    SMOClassifier,
)
from unsupervised import (  # noqa: E402
    DBSCANClusterer,
    KMeansClusterer,
    compute_elbow_and_silhouette,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 42

BIKE_FORBIDDEN_FEATURES = frozenset({"casual", "registered", "cnt", "historical_event", "id", "date"})


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def split_tabular(
    records: list[dict[str, Any]],
    feature_names: list[str],
    target_key: str,
) -> dict[str, tuple[list[list[float]], list[int], list[dict[str, Any]]]]:
    out: dict[str, tuple[list[list[float]], list[int], list[dict[str, Any]]]] = {}
    for sp in ("train", "val", "test"):
        rows = [r for r in records if r["split"] == sp]
        X = [[float(r[c]) for c in feature_names] for r in rows]
        y = [int(r[target_key]) for r in rows]
        out[sp] = (X, y, rows)
    return out


def verify_train_scaler_parity(
    X_train: list[list[float]],
    feature_names: list[str],
    meta_scaler: dict[str, dict[str, float]],
) -> StandardScaler:
    scaler = StandardScaler().fit(X_train)
    for j, col in enumerate(feature_names):
        ref = meta_scaler[col]
        if abs(scaler.means_[j] - ref["mean"]) > 1e-4 or abs(scaler.stds_[j] - ref["std"]) > 1e-4:
            raise AssertionError(f"Train scaler mismatch on feature {col}.")
    return scaler


def _package_model_result(
    model_id: str,
    name: str,
    family: str,
    params: dict[str, Any],
    y_train: list[int],
    pred_train: list[int],
    y_val: list[int] | None,
    pred_val: list[int] | None,
    score_val: list[float] | None,
    y_test: list[int],
    pred_test: list[int],
    score_test: list[float],
    train_time_ms: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tr_acc = accuracy_score(y_train, pred_train)
    _, _, tr_f1 = precision_recall_f1(y_train, pred_train)
    test_eval = evaluate_binary_classification(y_test, pred_test, score_test)
    roc_curve, _ = roc_curve_and_auc(y_test, score_test)
    entry: dict[str, Any] = {
        "id": model_id,
        "name": name,
        "family": family,
        "params": params,
        "train": {"accuracy": round(tr_acc, 4), "f1": round(tr_f1, 4)},
        "test": test_eval,
        "confusion_matrix": confusion_matrix_binary(y_test, pred_test),
        "roc_curve": roc_curve,
        "train_time_ms": int(train_time_ms),
    }
    if y_val is not None and pred_val is not None:
        entry["val"] = evaluate_binary_classification(y_val, pred_val, score_val)
    if extra:
        entry.update(extra)
    return entry


def run_tabular_classification_benchmark(
    dataset_payload: dict[str, Any],
    is_bike: bool,
) -> dict[str, Any]:
    meta = dataset_payload["meta"]
    records = dataset_payload["records"]
    feature_names: list[str] = list(meta["feature_names"])
    labels_zh: dict[str, str] = dict(meta.get("feature_labels_zh", {}))
    target_key: str = meta["classification_target"]

    # Strict anti-leakage guard on Bike
    if is_bike:
        leaked = BIKE_FORBIDDEN_FEATURES.intersection(feature_names)
        if leaked:
            raise ValueError(f"Data leakage detected! Forbidden columns in features: {leaked}")

    splits = split_tabular(records, feature_names, target_key)
    X_tr_raw, y_tr, rows_tr = splits["train"]
    X_va_raw, y_va, _ = splits["val"]
    X_te_raw, y_te, rows_te = splits["test"]

    scaler = verify_train_scaler_parity(X_tr_raw, feature_names, meta["train_scaler"])
    X_tr = scaler.transform(X_tr_raw)
    X_va = scaler.transform(X_va_raw)
    X_te = scaler.transform(X_te_raw)

    models_out: list[dict[str, Any]] = []

    # 1. SVM RBF (grid search strictly on validation set, reusing squared distance matrix)
    c_values = [0.5, 1.0, 2.0, 5.0] if is_bike else [0.5, 2.0, 5.0]
    g_values = [0.05, 0.15, 0.4, 1.0] if is_bike else [0.05, 0.15, 0.4]
    sq_dist_tr = SMOClassifier.compute_sq_dist_matrix(X_tr)

    val_acc_matrix: list[list[float]] = [[0.0] * len(g_values) for _ in c_values]
    best_rbf_cfg = {"C": c_values[0], "gamma": g_values[0], "val_accuracy": -1.0}
    best_rbf_model: SMOClassifier | None = None
    best_rbf_time_ms = 0

    for gi, gamma in enumerate(g_values):
        K_rbf = SMOClassifier.rbf_kernel_from_sq_dist(sq_dist_tr, gamma)
        for ci, c_val in enumerate(c_values):
            t0 = time.perf_counter()
            clf = SMOClassifier(
                kernel="rbf",
                C=c_val,
                gamma=gamma,
                tol=3e-3 if is_bike else 1.5e-2,
                max_passes=150,
                max_updates=12000 if is_bike else 6500,
                seed=SEED,
            ).fit(X_tr, y_tr, precomputed_K=K_rbf)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            va_acc = accuracy_score(y_va, clf.predict(X_va))
            val_acc_matrix[ci][gi] = round(va_acc, 4)
            if va_acc > best_rbf_cfg["val_accuracy"] + 1e-9:
                best_rbf_cfg = {"C": c_val, "gamma": gamma, "val_accuracy": round(va_acc, 4)}
                best_rbf_model = clf
                best_rbf_time_ms = elapsed_ms

    assert best_rbf_model is not None
    # Refit final locked best RBF SVM with tight tolerance for exact convergence
    t0 = time.perf_counter()
    K_best = SMOClassifier.rbf_kernel_from_sq_dist(sq_dist_tr, best_rbf_cfg["gamma"])
    svm_rbf = SMOClassifier(
        kernel="rbf",
        C=best_rbf_cfg["C"],
        gamma=best_rbf_cfg["gamma"],
        tol=2e-3 if is_bike else 5e-3,
        max_passes=250,
        max_updates=16000 if is_bike else 12000,
        seed=SEED,
    ).fit(X_tr, y_tr, precomputed_K=K_best)
    svm_rbf_ms = max(1, int((time.perf_counter() - t0) * 1000))
    va_acc_best = accuracy_score(y_va, svm_rbf.predict(X_va))
    best_rbf_cfg["val_accuracy"] = round(va_acc_best, 4)

    models_out.append(
        _package_model_result(
            model_id="svm_rbf",
            name="SVM (RBF 核)",
            family="核心主算法 · 核方法",
            params={"kernel": "rbf", "C": best_rbf_cfg["C"], "gamma": best_rbf_cfg["gamma"]},
            y_train=y_tr,
            pred_train=svm_rbf.predict(X_tr),
            y_val=y_va,
            pred_val=svm_rbf.predict(X_va),
            score_val=svm_rbf.decision_function(X_va),
            y_test=y_te,
            pred_test=svm_rbf.predict(X_te),
            score_test=svm_rbf.decision_function(X_te),
            train_time_ms=svm_rbf_ms if svm_rbf_ms else best_rbf_time_ms,
            extra={"support_vectors": len(svm_rbf.support_indices_)},
        )
    )

    # 2. SVM Linear (select C on val)
    K_lin = SMOClassifier.compute_linear_kernel_matrix(X_tr)
    best_lin: SMOClassifier | None = None
    best_lin_c = 1.0
    best_lin_val = -1.0
    best_lin_ms = 1
    for c_val in (0.5, 1.0, 2.0):
        t0 = time.perf_counter()
        clf_l = SMOClassifier(
            kernel="linear",
            C=c_val,
            tol=3e-3 if is_bike else 1.5e-2,
            max_passes=200,
            max_updates=12000 if is_bike else 9000,
            seed=SEED,
        ).fit(X_tr, y_tr, precomputed_K=K_lin)
        ms = max(1, int((time.perf_counter() - t0) * 1000))
        va_acc = accuracy_score(y_va, clf_l.predict(X_va))
        if va_acc > best_lin_val + 1e-9:
            best_lin_val = va_acc
            best_lin = clf_l
            best_lin_c = c_val
            best_lin_ms = ms
    assert best_lin is not None

    models_out.append(
        _package_model_result(
            model_id="svm_linear",
            name="SVM (线性核)",
            family="核心主算法 · 线性间隔",
            params={"kernel": "linear", "C": best_lin_c},
            y_train=y_tr,
            pred_train=best_lin.predict(X_tr),
            y_val=y_va,
            pred_val=best_lin.predict(X_va),
            score_val=best_lin.decision_function(X_va),
            y_test=y_te,
            pred_test=best_lin.predict(X_te),
            score_test=best_lin.decision_function(X_te),
            train_time_ms=best_lin_ms,
            extra={"support_vectors": len(best_lin.support_indices_)},
        )
    )

    # 3. Random Forest (trained on raw physical features for scale-invariance & interpretability)
    best_rf: RandomForestClassifier | None = None
    best_rf_val = -1.0
    best_rf_depth = 8
    best_rf_ms = 1
    n_trees = 45 if is_bike else 40
    for md in (6, 8, 10):
        t0 = time.perf_counter()
        rf_cand = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=md,
            min_samples_split=4,
            min_samples_leaf=2,
            feature_names=feature_names,
            seed=SEED,
        ).fit(X_tr_raw, y_tr)
        ms = max(1, int((time.perf_counter() - t0) * 1000))
        va_acc = accuracy_score(y_va, rf_cand.predict(X_va_raw))
        if va_acc > best_rf_val + 1e-9:
            best_rf_val = va_acc
            best_rf = rf_cand
            best_rf_depth = md
            best_rf_ms = ms
    assert best_rf is not None

    models_out.append(
        _package_model_result(
            model_id="random_forest",
            name="随机森林 (Random Forest)",
            family="核心主算法 · 集成学习",
            params={"n_estimators": n_trees, "max_depth": best_rf_depth},
            y_train=y_tr,
            pred_train=best_rf.predict(X_tr_raw),
            y_val=y_va,
            pred_val=best_rf.predict(X_va_raw),
            score_val=best_rf.predict_proba(X_va_raw),
            y_test=y_te,
            pred_test=best_rf.predict(X_te_raw),
            score_test=best_rf.predict_proba(X_te_raw),
            train_time_ms=best_rf_ms,
            extra={"n_estimators": n_trees},
        )
    )

    # 4. CART Decision Tree + depth 1..10 overfitting curve (on physical units for human-readable rules)
    tree_depth_curve: list[dict[str, Any]] = []
    best_tree: CARTDecisionTree | None = None
    best_tree_val = -1.0
    best_tree_depth = 4
    best_tree_ms = 1
    viz_tree_d4: CARTDecisionTree | None = None

    for depth in range(1, 11):
        t0 = time.perf_counter()
        t_clf = CARTDecisionTree(
            max_depth=depth,
            min_samples_split=4,
            min_samples_leaf=2,
            feature_names=feature_names,
            seed=SEED,
        ).fit(X_tr_raw, y_tr)
        ms = max(1, int((time.perf_counter() - t0) * 1000))
        tr_acc = accuracy_score(y_tr, t_clf.predict(X_tr_raw))
        va_acc = accuracy_score(y_va, t_clf.predict(X_va_raw))
        te_acc = accuracy_score(y_te, t_clf.predict(X_te_raw))
        tree_depth_curve.append(
            {
                "depth": depth,
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
                "test_acc": round(te_acc, 4),
                "leaves": t_clf.count_leaves(),
            }
        )
        if depth == 4:
            viz_tree_d4 = t_clf
        if va_acc > best_tree_val + 1e-9:
            best_tree_val = va_acc
            best_tree = t_clf
            best_tree_depth = depth
            best_tree_ms = ms
    assert best_tree is not None and viz_tree_d4 is not None

    models_out.append(
        _package_model_result(
            model_id="cart_tree",
            name="CART 分类决策树",
            family="经典对照 · 规则树模型",
            params={"max_depth": best_tree_depth, "min_samples_leaf": 2},
            y_train=y_tr,
            pred_train=best_tree.predict(X_tr_raw),
            y_val=y_va,
            pred_val=best_tree.predict(X_va_raw),
            score_val=best_tree.predict_proba(X_va_raw),
            y_test=y_te,
            pred_test=best_tree.predict(X_te_raw),
            score_test=best_tree.predict_proba(X_te_raw),
            train_time_ms=best_tree_ms,
            extra={"leaves": best_tree.count_leaves()},
        )
    )

    # 5. KNN (select K on val; also run mandatory scaling ablation raw vs scaled)
    k_candidates = [1, 3, 5, 7, 9, 11, 15]
    k_sweep: list[dict[str, Any]] = []
    best_knn_k = 7
    best_knn_val = -1.0
    best_knn: KNNClassifier | None = None
    best_knn_ms = 1

    for k in k_candidates:
        t0 = time.perf_counter()
        knn_s = KNNClassifier(k=k, scaled=True).fit(X_tr_raw, y_tr)
        ms = max(1, int((time.perf_counter() - t0) * 1000))
        va_acc = accuracy_score(y_va, knn_s.predict(X_va_raw))
        te_acc = accuracy_score(y_te, knn_s.predict(X_te_raw))
        k_sweep.append({"k": k, "val_acc": round(va_acc, 4), "test_acc": round(te_acc, 4)})
        # Select operational K >= 3 on validation set to avoid 1-NN duplicate memorization
        if k >= 3 and va_acc > best_knn_val + 1e-9:
            best_knn_val = va_acc
            best_knn_k = k
            best_knn = knn_s
            best_knn_ms = ms
    assert best_knn is not None

    knn_raw_same_k = KNNClassifier(k=best_knn_k, scaled=False).fit(X_tr_raw, y_tr)
    raw_test_acc = accuracy_score(y_te, knn_raw_same_k.predict(X_te_raw))
    scaled_test_acc = accuracy_score(y_te, best_knn.predict(X_te_raw))

    models_out.append(
        _package_model_result(
            model_id="knn_scaled",
            name=f"K 近邻 (KNN, K={best_knn_k})",
            family="经典对照 · 实例距离",
            params={"k": best_knn_k, "scaled": True},
            y_train=y_tr,
            pred_train=best_knn.predict(X_tr_raw),
            y_val=y_va,
            pred_val=best_knn.predict(X_va_raw),
            score_val=best_knn.predict_proba(X_va_raw),
            y_test=y_te,
            pred_test=best_knn.predict(X_te_raw),
            score_test=best_knn.predict_proba(X_te_raw),
            train_time_ms=best_knn_ms,
        )
    )

    # 6. Gaussian Naive Bayes
    t0 = time.perf_counter()
    gnb = GaussianNBClassifier(feature_names=feature_names).fit(X_tr_raw, y_tr)
    gnb_ms = max(1, int((time.perf_counter() - t0) * 1000))
    gnb_test_acc = accuracy_score(y_te, gnb.predict(X_te_raw))

    models_out.append(
        _package_model_result(
            model_id="gaussian_nb",
            name="高斯朴素贝叶斯 (Gaussian NB)",
            family="经典对照 · 生成概率",
            params={"var_smoothing": 1e-9},
            y_train=y_tr,
            pred_train=gnb.predict(X_tr_raw),
            y_val=y_va,
            pred_val=gnb.predict(X_va_raw),
            score_val=gnb.predict_proba(X_va_raw),
            y_test=y_te,
            pred_test=gnb.predict(X_te_raw),
            score_test=gnb.predict_proba(X_te_raw),
            train_time_ms=gnb_ms,
        )
    )

    # RF Dual Feature Importance (MDI + Test Permutation)
    mdi_vals = best_rf.mdi_importances()
    perm_vals = best_rf.permutation_importance(X_te_raw, y_te, n_repeats=8, seed=SEED)
    rf_importance = [
        {
            "feature": feat,
            "label_zh": labels_zh.get(feat, feat),
            "mdi_importance": round(mdi, 4),
            "perm_importance": round(perm, 4),
        }
        for feat, mdi, perm in zip(feature_names, mdi_vals, perm_vals)
    ]
    rf_importance.sort(key=lambda item: item["mdi_importance"], reverse=True)

    # Choose compact readable tree for visualization (depth <= 4)
    viz_tree = best_tree if best_tree_depth <= 4 else viz_tree_d4
    viz_depth = best_tree_depth if best_tree_depth <= 4 else 4

    ablations: dict[str, Any] = {
        "knn_scaling": {
            "k": best_knn_k,
            "raw_test_accuracy": round(raw_test_acc, 4),
            "scaled_test_accuracy": round(scaled_test_acc, 4),
            "delta": round(scaled_test_acc - raw_test_acc, 4),
            "k_sweep": k_sweep,
        },
        "svm_kernel_grid": {
            "C_values": c_values,
            "gamma_values": g_values,
            "val_accuracy_matrix": val_acc_matrix,
            "linear_val_accuracy": round(best_lin_val, 4),
            "best_rbf": best_rbf_cfg,
        },
        "tree_depth_curve": tree_depth_curve,
        "best_cart_tree": {
            "max_depth": viz_depth,
            "root": viz_tree.to_dict(),
        },
        "rf_feature_importance": rf_importance,
    }

    # Bike-specific collinearity ablation for Gaussian NB (adding atemp_c)
    if is_bike:
        col_feat = meta["collinearity_ablation_feature"]
        feats_col = feature_names + [col_feat]
        X_tr_col = [[float(r[c]) for c in feats_col] for r in rows_tr]
        X_te_col = [[float(r[c]) for c in feats_col] for r in rows_te]
        gnb_col = GaussianNBClassifier(feature_names=feats_col).fit(X_tr_col, y_tr)
        with_atemp_acc = accuracy_score(y_te, gnb_col.predict(X_te_col))
        ablations["gnb_collinearity"] = {
            "feature_added": col_feat,
            "without_atemp_test_acc": round(gnb_test_acc, 4),
            "with_atemp_test_acc": round(with_atemp_acc, 4),
            "delta": round(with_atemp_acc - gnb_test_acc, 4),
        }

    # Showcase single-sample explainability on first test sample
    sample_idx = 0
    sample_explanations = {
        "sample_id": rows_te[sample_idx].get("id"),
        "sample_label": y_te[sample_idx],
        "svm_rbf": svm_rbf.explain_sample(X_te[sample_idx], top_k=3),
        "cart_tree": viz_tree.explain_sample(X_te_raw[sample_idx]),
        "knn_scaled": best_knn.explain_sample(X_te_raw[sample_idx]),
        "gaussian_nb": gnb.explain_sample(X_te_raw[sample_idx]),
    }

    return {
        "n_train": len(y_tr),
        "n_val": len(y_va),
        "n_test": len(y_te),
        "feature_names": feature_names,
        "models": models_out,
        "ablations": ablations,
        "sample_explanations": sample_explanations,
    }


def run_ch5_rings_classification(ch5_payload: dict[str, Any]) -> dict[str, Any]:
    rings = ch5_payload["datasets"]["rings"]
    tr = [r for r in rings if r["split"] == "train"]
    te = [r for r in rings if r["split"] == "test"]
    X_tr_raw = [r["x"] for r in tr]
    y_tr = [int(r["label"]) for r in tr]
    X_te_raw = [r["x"] for r in te]
    y_te = [int(r["label"]) for r in te]

    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    models_out: list[dict[str, Any]] = []

    # SVM Linear
    t0 = time.perf_counter()
    svm_l = SMOClassifier(kernel="linear", C=1.0, max_passes=30, seed=SEED).fit(X_tr, y_tr)
    ms = max(1, int((time.perf_counter() - t0) * 1000))
    models_out.append(
        _package_model_result(
            "svm_linear", "SVM (线性核)", "核心主算法 · 线性间隔", {"kernel": "linear", "C": 1.0},
            y_tr, svm_l.predict(X_tr), None, None, None,
            y_te, svm_l.predict(X_te), svm_l.decision_function(X_te), ms,
            extra={"support_vectors": len(svm_l.support_indices_)},
        )
    )

    # SVM RBF
    t0 = time.perf_counter()
    svm_r = SMOClassifier(kernel="rbf", C=2.0, gamma=0.8, max_passes=30, seed=SEED).fit(X_tr, y_tr)
    ms = max(1, int((time.perf_counter() - t0) * 1000))
    models_out.append(
        _package_model_result(
            "svm_rbf", "SVM (RBF 核)", "核心主算法 · 核方法", {"kernel": "rbf", "C": 2.0, "gamma": 0.8},
            y_tr, svm_r.predict(X_tr), None, None, None,
            y_te, svm_r.predict(X_te), svm_r.decision_function(X_te), ms,
            extra={"support_vectors": len(svm_r.support_indices_)},
        )
    )

    # KNN Scaled
    t0 = time.perf_counter()
    knn = KNNClassifier(k=3, scaled=True).fit(X_tr_raw, y_tr)
    ms = max(1, int((time.perf_counter() - t0) * 1000))
    models_out.append(
        _package_model_result(
            "knn_scaled", "K 近邻 (KNN, K=3)", "经典对照 · 实例距离", {"k": 3, "scaled": True},
            y_tr, knn.predict(X_tr_raw), None, None, None,
            y_te, knn.predict(X_te_raw), knn.predict_proba(X_te_raw), ms,
        )
    )

    # CART Tree
    t0 = time.perf_counter()
    tree = CARTDecisionTree(max_depth=4, min_samples_split=2, min_samples_leaf=1, feature_names=["x1", "x2"], seed=SEED).fit(X_tr_raw, y_tr)
    ms = max(1, int((time.perf_counter() - t0) * 1000))
    models_out.append(
        _package_model_result(
            "cart_tree", "CART 分类决策树", "经典对照 · 规则树模型", {"max_depth": 4},
            y_tr, tree.predict(X_tr_raw), None, None, None,
            y_te, tree.predict(X_te_raw), tree.predict_proba(X_te_raw), ms,
            extra={"leaves": tree.count_leaves()},
        )
    )

    return {
        "n_train": len(y_tr),
        "n_val": 0,
        "n_test": len(y_te),
        "feature_names": ["x1", "x2"],
        "models": models_out,
    }


def run_regression_lab(bike_payload: dict[str, Any], ch5_payload: dict[str, Any]) -> dict[str, Any]:
    meta = bike_payload["meta"]
    records = bike_payload["records"]
    feats: list[str] = list(meta["feature_names"])
    temp_idx = feats.index("temp_c")

    tr = [r for r in records if r["split"] == "train"]
    va = [r for r in records if r["split"] == "val"]
    te = [r for r in records if r["split"] == "test"]

    y_tr = [float(r["cnt"]) for r in tr]
    y_va = [float(r["cnt"]) for r in va]
    y_te = [float(r["cnt"]) for r in te]

    # Stage 1: 1D Gradient Descent Linear Regression (temp_c -> cnt)
    x_tr_1d = [float(r["temp_c"]) for r in tr]
    x_va_1d = [float(r["temp_c"]) for r in va]
    x_te_1d = [float(r["temp_c"]) for r in te]

    gd1d = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(x_tr_1d, y_tr)
    pred_1d_va = gd1d.predict(x_va_1d)
    pred_1d_te = gd1d.predict(x_te_1d)
    ev_1d_va = evaluate_regression(y_va, pred_1d_va)
    ev_1d_te = evaluate_regression(y_te, pred_1d_te)

    # Stage 2: 9D Multi-feature Linear Regression (strictly leak-free 9 features)
    X_tr = [[float(r[c]) for c in feats] for r in tr]
    X_va = [[float(r[c]) for c in feats] for r in va]
    X_te = [[float(r[c]) for c in feats] for r in te]

    reg_9d = RidgeRegression(lam=0.0, standardize=True, feature_names=feats).fit(X_tr, y_tr)
    ev_9d_va = evaluate_regression(y_va, reg_9d.predict(X_va))
    pred_9d_te = reg_9d.predict(X_te)
    ev_9d_te = evaluate_regression(y_te, pred_9d_te)

    # Stage 3: Quadratic Temperature Polynomial Ridge Regression (tune lambda strictly on val)
    best_lam = 1.0
    best_poly: RidgeRegression | None = None
    best_poly_val_r2 = -1e9
    for lam in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        cand = RidgeRegression(
            lam=lam,
            standardize=True,
            poly_square_indices=[temp_idx],
            feature_names=feats,
        ).fit(X_tr, y_tr)
        val_r2 = evaluate_regression(y_va, cand.predict(X_va))["r2"]
        if val_r2 > best_poly_val_r2:
            best_poly_val_r2 = val_r2
            best_lam = lam
            best_poly = cand
    assert best_poly is not None
    ev_poly_va = evaluate_regression(y_va, best_poly.predict(X_va))
    pred_poly_te = best_poly.predict(X_te)
    ev_poly_te = evaluate_regression(y_te, pred_poly_te)

    # Sandy Anomaly Ablation (removing 2012-10-29 Hurricane Sandy from training split)
    removed_dates = ["2012-10-29"]
    tr_no_sandy = [r for r in tr if r["date"] not in removed_dates]
    X_tr_ns = [[float(r[c]) for c in feats] for r in tr_no_sandy]
    y_tr_ns = [float(r["cnt"]) for r in tr_no_sandy]

    poly_ns = RidgeRegression(
        lam=best_lam,
        standardize=True,
        poly_square_indices=[temp_idx],
        feature_names=feats,
    ).fit(X_tr_ns, y_tr_ns)
    ev_poly_ns_va = evaluate_regression(y_va, poly_ns.predict(X_va))
    ev_poly_ns_te = evaluate_regression(y_te, poly_ns.predict(X_te))

    gd1d_ns = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(
        [float(r["temp_c"]) for r in tr_no_sandy], y_tr_ns
    )

    # Representative test predictions (sorted across actual cnt percentiles + notable dates)
    te_bundles = [
        {
            "date": r["date"],
            "temp_c": r["temp_c"],
            "actual": int(r["cnt"]),
            "pred_1d": round(p1, 1),
            "pred_9d": round(p9, 1),
            "pred_poly2": round(pp, 1),
            "historical_event": r.get("historical_event", ""),
        }
        for r, p1, p9, pp in zip(te, pred_1d_te, pred_9d_te, pred_poly_te)
    ]
    te_sorted = sorted(te_bundles, key=lambda item: item["actual"])
    picked_idx = sorted(set([0, len(te_sorted) // 6, len(te_sorted) // 3, len(te_sorted) // 2, (2 * len(te_sorted)) // 3, (5 * len(te_sorted)) // 6, len(te_sorted) - 1]))
    sample_preds = [te_sorted[i] for i in picked_idx]
    for item in te_bundles:
        if item["historical_event"] and item not in sample_preds:
            sample_preds.append(item)
    sample_preds.sort(key=lambda item: item["date"])

    # Bonus: Course houses cleaning ablation (missing area + typo price=610)
    houses = ch5_payload["datasets"]["houses"]
    h_tr_dirty = [h for h in houses if h["split"] == "train" and h["area"] is not None]
    h_tr_clean = [h for h in h_tr_dirty if not h.get("typo")]
    h_te = [h for h in houses if h["split"] == "test" and h["area"] is not None]
    h_gd_dirty = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(
        [h["area"] for h in h_tr_dirty], [h["price"] for h in h_tr_dirty]
    )
    h_gd_clean = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(
        [h["area"] for h in h_tr_clean], [h["price"] for h in h_tr_clean]
    )
    h_ev_dirty = evaluate_regression([h["price"] for h in h_te], h_gd_dirty.predict([h["area"] for h in h_te]))
    h_ev_clean = evaluate_regression([h["price"] for h in h_te], h_gd_clean.predict([h["area"] for h in h_te]))

    return {
        "bike_sharing_daily": {
            "stages": [
                {
                    "id": "linear_1d_gd",
                    "name": "单特征线性回归 (气温→骑行量)",
                    "val_r2": ev_1d_va["r2"],
                    "test_r2": ev_1d_te["r2"],
                    "test_rmse": ev_1d_te["rmse"],
                    "test_mae": ev_1d_te["mae"],
                    "slope": round(gd1d.slope_, 4),
                    "intercept": round(gd1d.intercept_, 2),
                    "loss_curve": gd1d.loss_curve_,
                    "mse_curve": gd1d.mse_curve_,
                    "gd_trajectory": gd1d.history_[::5] + [gd1d.history_[-1]],
                },
                {
                    "id": "linear_9d",
                    "name": "9 维多特征线性回归",
                    "val_r2": ev_9d_va["r2"],
                    "test_r2": ev_9d_te["r2"],
                    "test_rmse": ev_9d_te["rmse"],
                    "test_mae": ev_9d_te["mae"],
                    "weights": reg_9d.weight_summary(),
                },
                {
                    "id": "poly2_ridge",
                    "name": "二次温度多项式岭回归 (Ridge)",
                    "val_r2": ev_poly_va["r2"],
                    "test_r2": ev_poly_te["r2"],
                    "test_rmse": ev_poly_te["rmse"],
                    "test_mae": ev_poly_te["mae"],
                    "lambda": best_lam,
                    "weights": best_poly.weight_summary(),
                },
            ],
            "sandy_anomaly_ablation": {
                "removed_dates": removed_dates,
                "with_anomaly_val_r2": ev_poly_va["r2"],
                "without_anomaly_val_r2": ev_poly_ns_va["r2"],
                "with_anomaly_test_r2": ev_poly_te["r2"],
                "without_anomaly_test_r2": ev_poly_ns_te["r2"],
                "slope_temp_with": round(best_poly.physical_slope_at_mean(temp_idx), 2),
                "slope_temp_without": round(poly_ns.physical_slope_at_mean(temp_idx), 2),
                "slope_1d_with": round(gd1d.slope_, 2),
                "slope_1d_without": round(gd1d_ns.slope_, 2),
            },
            "sample_predictions": sample_preds,
        },
        "ch5_houses": {
            "with_typo": {
                "slope": round(h_gd_dirty.slope_, 4),
                "intercept": round(h_gd_dirty.intercept_, 2),
                "test_r2": h_ev_dirty["r2"],
                "test_rmse": h_ev_dirty["rmse"],
            },
            "cleaned": {
                "slope": round(h_gd_clean.slope_, 4),
                "intercept": round(h_gd_clean.intercept_, 2),
                "test_r2": h_ev_clean["r2"],
                "test_rmse": h_ev_clean["rmse"],
            },
        },
    }


def run_unsupervised_lab(bike_payload: dict[str, Any], ch5_payload: dict[str, Any]) -> dict[str, Any]:
    records = bike_payload["records"]

    # 1. K-Means++ on Bike (casual, registered)
    X_mob = [[float(r["casual"]), float(r["registered"])] for r in records]
    elbow_curve = compute_elbow_and_silhouette(X_mob, k_values=(2, 3, 4, 5, 6), standardize=True, seed=SEED)
    km3 = KMeansClusterer(k=3, init="kmeans++", standardize=True, n_init=10, seed=SEED).fit(X_mob)

    raw_profiles: list[dict[str, Any]] = []
    for c in range(3):
        members = [records[i] for i, lbl in enumerate(km3.labels_) if lbl == c]
        cnt_c = len(members)
        raw_profiles.append(
            {
                "raw_cluster": c,
                "count": cnt_c,
                "avg_casual": round(sum(r["casual"] for r in members) / cnt_c, 1),
                "avg_registered": round(sum(r["registered"] for r in members) / cnt_c, 1),
                "avg_temp_c": round(sum(r["temp_c"] for r in members) / cnt_c, 1),
                "workingday_ratio": round(sum(r["workingday"] for r in members) / cnt_c, 3),
            }
        )

    # Assign semantic profile names deterministically based on behavioral metrics
    weekend_prof = max(raw_profiles, key=lambda p: p["avg_casual"])
    remaining = [p for p in raw_profiles if p is not weekend_prof]
    commute_prof = max(remaining, key=lambda p: p["avg_registered"])
    low_prof = [p for p in remaining if p is not commute_prof][0]

    ordered_profiles = [
        (0, "暖季工作日通勤潮", commute_prof),
        (1, "低温/阴雨低谷期", low_prof),
        (2, "晴好周末/假日郊游潮", weekend_prof),
    ]
    k3_profiles = [
        {
            "cluster": cid,
            "name_zh": title,
            "count": prof["count"],
            "avg_casual": prof["avg_casual"],
            "avg_registered": prof["avg_registered"],
            "avg_temp_c": prof["avg_temp_c"],
            "workingday_ratio": prof["workingday_ratio"],
        }
        for cid, title, prof in ordered_profiles
    ]

    # 2. DBSCAN Anomaly Detection (2D & 3D)
    X_db2 = [[float(r["temp_c"]), float(r["cnt"])] for r in records]
    db2 = DBSCANClusterer(eps=0.34, min_points=6, standardize=True).fit(X_db2)
    noise_2d = db2.extract_noise_records(records)
    event_hits_2d = sum(1 for row in noise_2d if row["historical_event"])

    X_db3 = [[float(r["temp_c"]), float(r["hum_pct"]), float(r["cnt"])] for r in records]
    db3 = DBSCANClusterer(eps=0.65, min_points=8, standardize=True).fit(X_db3)
    noise_3d = db3.extract_noise_records(records)
    noise_3d_dates = {row["date"] for row in noise_3d}

    # 3. Course ch5_rings comparison: K-Means (K=2) vs DBSCAN
    rings = ch5_payload["datasets"]["rings"]
    X_rings = [r["x"] for r in rings]
    y_rings = [int(r["label"]) for r in rings]
    km_rings = KMeansClusterer(k=2, init="kmeans++", standardize=False, n_init=10, seed=SEED).fit(X_rings)
    db_rings = DBSCANClusterer(eps=0.55, min_points=3, standardize=False).fit(X_rings)

    # 4. Bonus: Course ch5_stores comparison
    stores = ch5_payload["datasets"]["stores"]
    db_stores = DBSCANClusterer(eps=0.35, min_points=4, standardize=False).fit(stores)

    return {
        "bike_kmeans_mobility": {
            "features": ["casual", "registered"],
            "elbow_curve": elbow_curve,
            "k3_profiles": k3_profiles,
            "k3_iterations": km3.n_iter_,
            "k3_inertia_curve": [round(v, 2) for v in km3.inertia_curve_],
        },
        "bike_dbscan_anomalies": {
            "mode_2d": {
                "features": ["temp_c", "cnt"],
                "eps": 0.34,
                "min_points": 6,
                "clusters": db2.n_clusters_,
                "noise_count": len(db2.noise_indices_),
                "core_count": sum(1 for t in db2.point_types_ if t == "core"),
                "border_count": sum(1 for t in db2.point_types_ if t == "border"),
                "event_hit_count": event_hits_2d,
                "noise_records": noise_2d,
            },
            "mode_3d": {
                "features": ["temp_c", "hum_pct", "cnt"],
                "eps": 0.65,
                "min_points": 8,
                "clusters": db3.n_clusters_,
                "noise_count": len(db3.noise_indices_),
                "sandy_detected": "2012-10-29" in noise_3d_dates,
                "irene_detected": "2011-08-27" in noise_3d_dates,
                "noise_records": noise_3d,
            },
        },
        "ch5_rings_comparison": {
            "kmeans_k2_purity": round(clustering_purity(y_rings, km_rings.labels_), 4),
            "dbscan_eps": 0.55,
            "dbscan_min_points": 3,
            "dbscan_clusters": db_rings.n_clusters_,
            "dbscan_noise_count": len(db_rings.noise_indices_),
            "dbscan_purity": round(clustering_purity(y_rings, db_rings.labels_), 4),
        },
        "ch5_stores_comparison": {
            "dbscan_eps": 0.35,
            "dbscan_min_points": 4,
            "dbscan_clusters": db_stores.n_clusters_,
            "dbscan_noise_count": len(db_stores.noise_indices_),
        },
    }


def run_text_review_lab(ch5_payload: dict[str, Any]) -> dict[str, Any]:
    reviews = ch5_payload["datasets"]["reviews"]
    tr = [r for r in reviews if r["split"] == "train"]
    te = [r for r in reviews if r["split"] == "test"]

    docs_tr = [r["words"] for r in tr]
    y_tr = [1 if r["label"] == "pos" else 0 for r in tr]
    docs_te = [r["words"] for r in te]
    y_te = [1 if r["label"] == "pos" else 0 for r in te]

    mnb = MultinomialNBClassifier(alpha=1.0).fit(docs_tr, y_tr)
    mnb_tr_acc = accuracy_score(y_tr, mnb.predict(docs_tr))
    mnb_te_acc = accuracy_score(y_te, mnb.predict(docs_te))

    alpha_sweep = []
    for alpha in (0.1, 0.5, 1.0, 2.0, 5.0):
        clf_a = MultinomialNBClassifier(alpha=alpha).fit(docs_tr, y_tr)
        alpha_sweep.append(
            {
                "alpha": alpha,
                "train_accuracy": round(accuracy_score(y_tr, clf_a.predict(docs_tr)), 4),
                "test_accuracy": round(accuracy_score(y_te, clf_a.predict(docs_te)), 4),
            }
        )

    bow_tree = BagOfWordsDecisionTree(max_depth=3, min_samples_split=2, min_samples_leaf=1).fit(docs_tr, y_tr)
    bow_tr_acc = accuracy_score(y_tr, bow_tree.predict(docs_tr))
    bow_te_acc = accuracy_score(y_te, bow_tree.predict(docs_te))

    sample_explanations = [
        {
            "words": r["words"],
            "true_label": r["label"],
            "multinomial_nb": mnb.explain_sample(r["words"]),
            "bag_of_words_tree": bow_tree.explain_sample(r["words"]),
        }
        for r in te
    ]

    return {
        "dataset": "ch5_teaching.reviews",
        "n_train": len(tr),
        "n_test": len(te),
        "multinomial_nb": {
            "alpha": 1.0,
            "train_accuracy": round(mnb_tr_acc, 4),
            "test_accuracy": round(mnb_te_acc, 4),
            "alpha_sweep": alpha_sweep,
        },
        "bag_of_words_tree": {
            "max_depth": 3,
            "train_accuracy": round(bow_tr_acc, 4),
            "test_accuracy": round(bow_te_acc, 4),
            "root": bow_tree.to_dict(),
        },
        "sample_explanations": sample_explanations,
    }


def main() -> dict[str, Any]:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bike = load_json(DATA_DIR / "bike_sharing_daily.json")
    wine = load_json(DATA_DIR / "wine_quality_red.json")
    ch5 = load_json(DATA_DIR / "ch5_teaching.json")

    bike_cls = run_tabular_classification_benchmark(bike, is_bike=True)
    wine_cls = run_tabular_classification_benchmark(wine, is_bike=False)
    rings_cls = run_ch5_rings_classification(ch5)
    reg_lab = run_regression_lab(bike, ch5)
    unsup_lab = run_unsupervised_lab(bike, ch5)
    text_lab = run_text_review_lab(ch5)

    total_sec = round(time.perf_counter() - t_start, 2)
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    summary: dict[str, Any] = {
        "meta": {
            "schema_version": "1.0.0",
            "generated_at": now_utc,
            "python_version": platform.python_version(),
            "seed": SEED,
            "zero_deep_learning_verified": True,
            "total_runtime_sec": total_sec,
        },
        "classification_arena": {
            "bike_sharing_daily": bike_cls,
            "wine_quality_red": wine_cls,
            "ch5_rings": rings_cls,
        },
        "regression_lab": reg_lab,
        "unsupervised_lab": unsup_lab,
        "text_review_lab": text_lab,
    }

    json_path = RESULTS_DIR / "benchmark_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    bundle_path = RESULTS_DIR / "benchmark_bundle.js"
    bundle_path.write_text(
        "/* Auto-generated by python-lab/run_all.py for file:// & http:// dual compatibility */\n"
        "window.ML_BENCHMARK_RESULTS = "
        + json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )

    report_paths = write_offline_reports(summary, RESULTS_DIR)

    print(f"=== CH5 Classical ML Lab Benchmark Completed in {total_sec:.2f}s ===")
    print("[Bike Classification Test Accuracy]")
    for m in bike_cls["models"]:
        print(f"  {m['id']:15s} acc={m['test']['accuracy']:.4f}  f1={m['test']['f1']:.4f}  auc={m['test']['roc_auc']:.4f}  ({m['train_time_ms']} ms)")
    knn_b = bike_cls["ablations"]["knn_scaling"]
    print(f"  KNN scaling (k={knn_b['k']}): raw={knn_b['raw_test_accuracy']:.4f} -> scaled={knn_b['scaled_test_accuracy']:.4f} (delta={knn_b['delta']:+.4f})")

    print("[Wine Classification Test Accuracy]")
    for m in wine_cls["models"]:
        print(f"  {m['id']:15s} acc={m['test']['accuracy']:.4f}  f1={m['test']['f1']:.4f}  auc={m['test']['roc_auc']:.4f}  ({m['train_time_ms']} ms)")
    knn_w = wine_cls["ablations"]["knn_scaling"]
    print(f"  KNN scaling (k={knn_w['k']}): raw={knn_w['raw_test_accuracy']:.4f} -> scaled={knn_w['scaled_test_accuracy']:.4f} (delta={knn_w['delta']:+.4f})")

    print("[Bike Regression Stages]")
    for s in reg_lab["bike_sharing_daily"]["stages"]:
        print(f"  {s['id']:15s} test_r2={s['test_r2']:.4f}  rmse={s['test_rmse']:.1f}  mae={s['test_mae']:.1f}")

    print("[Unsupervised Mobility & Hurricane DBSCAN]")
    for p in unsup_lab["bike_kmeans_mobility"]["k3_profiles"]:
        print(f"  KMeans C{p['cluster']} {p['name_zh']}: n={p['count']}, work_ratio={p['workingday_ratio']:.3f}")
    db2 = unsup_lab["bike_dbscan_anomalies"]["mode_2d"]
    print(f"  DBSCAN 2D: clusters={db2['clusters']}, noise={db2['noise_count']}, event_hits={db2['event_hit_count']}")
    rc = unsup_lab["ch5_rings_comparison"]
    print(f"  Rings purity: KMeans={rc['kmeans_k2_purity']:.4f}, DBSCAN={rc['dbscan_purity']:.4f} (clusters={rc['dbscan_clusters']})")
    print(f"[Text Reviews] MultinomialNB={text_lab['multinomial_nb']['test_accuracy']:.4f}, BoWTree={text_lab['bag_of_words_tree']['test_accuracy']:.4f}")
    print("Outputs:")
    print(f"  - {json_path}")
    print(f"  - {bundle_path}")
    for rp in report_paths:
        print(f"  - {rp}")
    return summary


if __name__ == "__main__":
    main()
