"""Classical Machine Learning Laboratory (Pure Python 3.9+ Standard Library).

Zero third-party dependencies, 100% classical statistical & algorithmic ML.
"""
from __future__ import annotations

__version__ = "1.0.0"
PURE_STDLIB = True
CLASSICAL_ML_ONLY = True

try:
    from .metrics import (
        StandardScaler,
        accuracy_score,
        clustering_purity,
        confusion_matrix_binary,
        evaluate_binary_classification,
        evaluate_regression,
        mae_score,
        mse_score,
        precision_recall_f1,
        r2_score,
        rmse_score,
        roc_curve_and_auc,
        silhouette_score,
    )
    from .regression import GradientDescentLinearRegression1D, RidgeRegression, solve_linear_system
    from .supervised import (
        BagOfWordsDecisionTree,
        CARTDecisionTree,
        GaussianNBClassifier,
        KNNClassifier,
        MultinomialNBClassifier,
        RandomForestClassifier,
        SMOClassifier,
    )
    from .unsupervised import DBSCANClusterer, KMeansClusterer, compute_elbow_and_silhouette
except ImportError:
    from metrics import (
        StandardScaler,
        accuracy_score,
        clustering_purity,
        confusion_matrix_binary,
        evaluate_binary_classification,
        evaluate_regression,
        mae_score,
        mse_score,
        precision_recall_f1,
        r2_score,
        rmse_score,
        roc_curve_and_auc,
        silhouette_score,
    )
    from regression import GradientDescentLinearRegression1D, RidgeRegression, solve_linear_system
    from supervised import (
        BagOfWordsDecisionTree,
        CARTDecisionTree,
        GaussianNBClassifier,
        KNNClassifier,
        MultinomialNBClassifier,
        RandomForestClassifier,
        SMOClassifier,
    )
    from unsupervised import DBSCANClusterer, KMeansClusterer, compute_elbow_and_silhouette

__all__ = [
    "__version__",
    "PURE_STDLIB",
    "CLASSICAL_ML_ONLY",
    "StandardScaler",
    "accuracy_score",
    "precision_recall_f1",
    "confusion_matrix_binary",
    "roc_curve_and_auc",
    "evaluate_binary_classification",
    "mse_score",
    "rmse_score",
    "mae_score",
    "r2_score",
    "evaluate_regression",
    "silhouette_score",
    "clustering_purity",
    "SMOClassifier",
    "CARTDecisionTree",
    "BagOfWordsDecisionTree",
    "RandomForestClassifier",
    "KNNClassifier",
    "GaussianNBClassifier",
    "MultinomialNBClassifier",
    "GradientDescentLinearRegression1D",
    "RidgeRegression",
    "solve_linear_system",
    "KMeansClusterer",
    "DBSCANClusterer",
    "compute_elbow_and_silhouette",
]
