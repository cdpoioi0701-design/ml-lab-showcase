"""Interactive command-line interface for running individual CH5 ML experiments.

Examples:
    python python-lab/cli.py svm --dataset bike --kernel rbf --C 2.0 --gamma 0.15
    python python-lab/cli.py rf --dataset wine --n-estimators 40 --max-depth 8
    python python-lab/cli.py tree --dataset bike --max-depth 4
    python python-lab/cli.py knn --dataset bike --k 7 --raw
    python python-lab/cli.py nb --dataset reviews --alpha 1.0
    python python-lab/cli.py regression --stage poly2 --lambda 1.0
    python python-lab/cli.py kmeans --k 3
    python python-lab/cli.py dbscan --mode 2d --eps 0.34 --min-points 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PYLAB_DIR = Path(__file__).resolve().parent
if str(PYLAB_DIR) not in sys.path:
    sys.path.insert(0, str(PYLAB_DIR))

from metrics import (  # noqa: E402
    StandardScaler,
    accuracy_score,
    confusion_matrix_binary,
    evaluate_binary_classification,
    evaluate_regression,
    silhouette_score,
)
from regression import GradientDescentLinearRegression1D, RidgeRegression  # noqa: E402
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

DATA_DIR = ROOT / "data"
SEED = 42


def _load_dataset(name: str) -> dict[str, Any]:
    mapping = {
        "bike": DATA_DIR / "bike_sharing_daily.json",
        "wine": DATA_DIR / "wine_quality_red.json",
        "rings": DATA_DIR / "ch5_teaching.json",
        "reviews": DATA_DIR / "ch5_teaching.json",
    }
    return json.loads(mapping[name].read_text(encoding="utf-8"))


def _prepare_classification(dataset_name: str) -> tuple[list[list[float]], list[int], list[list[float]], list[int], list[str]]:
    raw = _load_dataset(dataset_name)
    if dataset_name == "rings":
        rows = raw["datasets"]["rings"]
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
        return [r["x"] for r in tr], [int(r["label"]) for r in tr], [r["x"] for r in te], [int(r["label"]) for r in te], ["x1", "x2"]
    feats = list(raw["meta"]["feature_names"])
    target = raw["meta"]["classification_target"]
    tr = [r for r in raw["records"] if r["split"] == "train"]
    te = [r for r in raw["records"] if r["split"] == "test"]
    return (
        [[float(r[c]) for c in feats] for r in tr],
        [int(r[target]) for r in tr],
        [[float(r[c]) for c in feats] for r in te],
        [int(r[target]) for r in te],
        feats,
    )


def cmd_svm(args: argparse.Namespace) -> dict[str, Any]:
    X_tr_raw, y_tr, X_te_raw, y_te, _ = _prepare_classification(args.dataset)
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)
    clf = SMOClassifier(kernel=args.kernel, C=args.C, gamma=args.gamma, seed=SEED).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    scores = clf.decision_function(X_te)
    return {
        "task": "svm",
        "dataset": args.dataset,
        "params": {"kernel": args.kernel, "C": args.C, "gamma": args.gamma},
        "support_vectors": len(clf.support_indices_),
        "test": evaluate_binary_classification(y_te, pred, scores),
        "confusion_matrix": confusion_matrix_binary(y_te, pred),
        "sample_0_explanation": clf.explain_sample(X_te[0], top_k=3),
    }


def cmd_rf(args: argparse.Namespace) -> dict[str, Any]:
    X_tr, y_tr, X_te, y_te, feats = _prepare_classification(args.dataset)
    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        feature_names=feats,
        seed=SEED,
    ).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    mdi = clf.mdi_importances()
    return {
        "task": "random_forest",
        "dataset": args.dataset,
        "params": {"n_estimators": args.n_estimators, "max_depth": args.max_depth},
        "test": evaluate_binary_classification(y_te, pred, probs),
        "confusion_matrix": confusion_matrix_binary(y_te, pred),
        "top_mdi_features": sorted(
            [{"feature": f, "mdi": round(v, 4)} for f, v in zip(feats, mdi)],
            key=lambda x: x["mdi"],
            reverse=True,
        )[:5],
    }


def cmd_tree(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset == "reviews":
        raw = _load_dataset("reviews")["datasets"]["reviews"]
        tr = [r for r in raw if r["split"] == "train"]
        te = [r for r in raw if r["split"] == "test"]
        y_tr = [1 if r["label"] == "pos" else 0 for r in tr]
        y_te = [1 if r["label"] == "pos" else 0 for r in te]
        clf = BagOfWordsDecisionTree(max_depth=args.max_depth).fit([r["words"] for r in tr], y_tr)
        pred = clf.predict([r["words"] for r in te])
        return {
            "task": "bag_of_words_tree",
            "dataset": "reviews",
            "max_depth": args.max_depth,
            "test_accuracy": round(accuracy_score(y_te, pred), 4),
            "tree": clf.to_dict(),
        }
    X_tr, y_tr, X_te, y_te, feats = _prepare_classification(args.dataset)
    clf = CARTDecisionTree(max_depth=args.max_depth, feature_names=feats, seed=SEED).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    return {
        "task": "cart_tree",
        "dataset": args.dataset,
        "max_depth": args.max_depth,
        "leaves": clf.count_leaves(),
        "test": evaluate_binary_classification(y_te, pred, probs),
        "sample_0_path": clf.explain_sample(X_te[0]),
    }


def cmd_knn(args: argparse.Namespace) -> dict[str, Any]:
    X_tr, y_tr, X_te, y_te, _ = _prepare_classification(args.dataset)
    scaled = not args.raw
    clf = KNNClassifier(k=args.k, scaled=scaled).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    return {
        "task": "knn",
        "dataset": args.dataset,
        "params": {"k": args.k, "scaled": scaled},
        "test": evaluate_binary_classification(y_te, pred, probs),
        "sample_0_neighbors": clf.explain_sample(X_te[0]),
    }


def cmd_nb(args: argparse.Namespace) -> dict[str, Any]:
    if args.dataset == "reviews":
        raw = _load_dataset("reviews")["datasets"]["reviews"]
        tr = [r for r in raw if r["split"] == "train"]
        te = [r for r in raw if r["split"] == "test"]
        y_tr = [1 if r["label"] == "pos" else 0 for r in tr]
        y_te = [1 if r["label"] == "pos" else 0 for r in te]
        clf = MultinomialNBClassifier(alpha=args.alpha).fit([r["words"] for r in tr], y_tr)
        pred = clf.predict([r["words"] for r in te])
        return {
            "task": "multinomial_nb",
            "dataset": "reviews",
            "alpha": args.alpha,
            "test_accuracy": round(accuracy_score(y_te, pred), 4),
            "sample_0_explanation": clf.explain_sample(te[0]["words"]),
        }
    X_tr, y_tr, X_te, y_te, feats = _prepare_classification(args.dataset)
    clf = GaussianNBClassifier(feature_names=feats).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    return {
        "task": "gaussian_nb",
        "dataset": args.dataset,
        "test": evaluate_binary_classification(y_te, pred, probs),
        "sample_0_explanation": clf.explain_sample(X_te[0]),
    }


def cmd_regression(args: argparse.Namespace) -> dict[str, Any]:
    bike = _load_dataset("bike")
    feats = list(bike["meta"]["feature_names"])
    tr = [r for r in bike["records"] if r["split"] == "train"]
    te = [r for r in bike["records"] if r["split"] == "test"]
    y_tr = [float(r["cnt"]) for r in tr]
    y_te = [float(r["cnt"]) for r in te]

    if args.stage == "1d":
        model = GradientDescentLinearRegression1D(learning_rate=0.10, n_steps=50).fit(
            [float(r["temp_c"]) for r in tr], y_tr
        )
        ev = evaluate_regression(y_te, model.predict([float(r["temp_c"]) for r in te]))
        return {
            "task": "regression_1d_gd",
            "slope": round(model.slope_, 4),
            "intercept": round(model.intercept_, 2),
            "test": ev,
        }

    X_tr = [[float(r[c]) for c in feats] for r in tr]
    X_te = [[float(r[c]) for c in feats] for r in te]
    poly_idx = [feats.index("temp_c")] if args.stage == "poly2" else []
    lam = args.lam if args.stage == "poly2" else 0.0
    model = RidgeRegression(lam=lam, standardize=True, poly_square_indices=poly_idx, feature_names=feats).fit(X_tr, y_tr)
    ev = evaluate_regression(y_te, model.predict(X_te))
    return {
        "task": f"regression_{args.stage}",
        "lambda": lam,
        "test": ev,
        "weights": model.weight_summary(),
    }


def cmd_kmeans(args: argparse.Namespace) -> dict[str, Any]:
    bike = _load_dataset("bike")
    records = bike["records"]
    X = [[float(r["casual"]), float(r["registered"])] for r in records]
    km = KMeansClusterer(k=args.k, init="kmeans++", standardize=True, seed=SEED).fit(X)
    pts_scaled = km.scaler_.transform(X) if km.scaler_ else X
    sil = silhouette_score(pts_scaled, km.labels_)
    profiles = []
    for c in range(args.k):
        mem = [records[i] for i, lbl in enumerate(km.labels_) if lbl == c]
        profiles.append(
            {
                "cluster": c,
                "count": len(mem),
                "avg_casual": round(sum(r["casual"] for r in mem) / len(mem), 1),
                "avg_registered": round(sum(r["registered"] for r in mem) / len(mem), 1),
                "workingday_ratio": round(sum(r["workingday"] for r in mem) / len(mem), 3),
            }
        )
    return {
        "task": "kmeans",
        "k": args.k,
        "inertia": round(km.inertia_, 2),
        "silhouette": round(sil, 4),
        "iterations": km.n_iter_,
        "profiles": profiles,
    }


def cmd_dbscan(args: argparse.Namespace) -> dict[str, Any]:
    bike = _load_dataset("bike")
    records = bike["records"]
    cols = ["temp_c", "cnt"] if args.mode == "2d" else ["temp_c", "hum_pct", "cnt"]
    X = [[float(r[c]) for c in cols] for r in records]
    db = DBSCANClusterer(eps=args.eps, min_points=args.min_points, standardize=True).fit(X)
    return {
        "task": f"dbscan_{args.mode}",
        "features": cols,
        "eps": args.eps,
        "min_points": args.min_points,
        "clusters": db.n_clusters_,
        "noise_count": len(db.noise_indices_),
        "noise_records": db.extract_noise_records(records),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CH5 Classical Machine Learning Lab CLI (Pure Python stdlib)")
    p.add_argument("--json", action="store_true", help="Output raw compact JSON")
    sub = p.add_subparsers(dest="command", required=True)

    p_svm = sub.add_parser("svm", help="Run SMO Support Vector Machine")
    p_svm.add_argument("--dataset", choices=["bike", "wine", "rings"], default="bike")
    p_svm.add_argument("--kernel", choices=["linear", "rbf"], default="rbf")
    p_svm.add_argument("--C", type=float, default=2.0)
    p_svm.add_argument("--gamma", type=float, default=0.15)
    p_svm.set_defaults(func=cmd_svm)

    p_rf = sub.add_parser("rf", help="Run Random Forest")
    p_rf.add_argument("--dataset", choices=["bike", "wine"], default="bike")
    p_rf.add_argument("--n-estimators", type=int, default=45)
    p_rf.add_argument("--max-depth", type=int, default=8)
    p_rf.set_defaults(func=cmd_rf)

    p_tree = sub.add_parser("tree", help="Run CART Decision Tree or Bag-of-Words Tree")
    p_tree.add_argument("--dataset", choices=["bike", "wine", "rings", "reviews"], default="bike")
    p_tree.add_argument("--max-depth", type=int, default=4)
    p_tree.set_defaults(func=cmd_tree)

    p_knn = sub.add_parser("knn", help="Run K-Nearest Neighbors")
    p_knn.add_argument("--dataset", choices=["bike", "wine", "rings"], default="bike")
    p_knn.add_argument("--k", type=int, default=7)
    p_knn.add_argument("--raw", action="store_true", help="Disable Z-score scaling")
    p_knn.set_defaults(func=cmd_knn)

    p_nb = sub.add_parser("nb", help="Run Gaussian NB or Multinomial NB")
    p_nb.add_argument("--dataset", choices=["bike", "wine", "reviews"], default="bike")
    p_nb.add_argument("--alpha", type=float, default=1.0)
    p_nb.set_defaults(func=cmd_nb)

    p_reg = sub.add_parser("regression", help="Run Bike Demand Regression")
    p_reg.add_argument("--stage", choices=["1d", "9d", "poly2"], default="poly2")
    p_reg.add_argument("--lambda", dest="lam", type=float, default=1.0)
    p_reg.set_defaults(func=cmd_regression)

    p_km = sub.add_parser("kmeans", help="Run Bike Mobility K-Means++")
    p_km.add_argument("--k", type=int, default=3)
    p_km.set_defaults(func=cmd_kmeans)

    p_db = sub.add_parser("dbscan", help="Run Bike Hurricane Anomaly DBSCAN")
    p_db.add_argument("--mode", choices=["2d", "3d"], default="2d")
    p_db.add_argument("--eps", type=float, default=0.34)
    p_db.add_argument("--min-points", type=int, default=6)
    p_db.set_defaults(func=cmd_dbscan)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
