"""Evaluation metrics and leakage-safe feature scaling (Pure Python stdlib)."""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


class StandardScaler:
    """Z-score standardizer strictly fit on training split only."""

    def __init__(self) -> None:
        self.means_: list[float] = []
        self.stds_: list[float] = []
        self.fitted_: bool = False

    def fit(self, X: Sequence[Sequence[float]]) -> "StandardScaler":
        if not X:
            raise ValueError("Cannot fit StandardScaler on empty dataset.")
        n = len(X)
        d = len(X[0])
        means = [0.0] * d
        for row in X:
            for j in range(d):
                means[j] += float(row[j])
        means = [m / n for m in means]

        variances = [0.0] * d
        for row in X:
            for j in range(d):
                diff = float(row[j]) - means[j]
                variances[j] += diff * diff
        stds = [
            math.sqrt(v / n) if (v / n) > 1e-12 else 1.0
            for v in variances
        ]
        self.means_ = means
        self.stds_ = stds
        self.fitted_ = True
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.fitted_:
            raise RuntimeError("StandardScaler must be fitted before transform().")
        means = self.means_
        stds = self.stds_
        d = len(means)
        return [
            [(float(row[j]) - means[j]) / stds[j] for j in range(d)]
            for row in X
        ]

    def transform_one(self, x: Sequence[float]) -> list[float]:
        if not self.fitted_:
            raise RuntimeError("StandardScaler must be fitted before transform_one().")
        return [(float(x[j]) - self.means_[j]) / self.stds_[j] for j in range(len(self.means_))]

    def inverse_transform_one(self, z: Sequence[float]) -> list[float]:
        if not self.fitted_:
            raise RuntimeError("StandardScaler must be fitted before inverse_transform_one().")
        return [float(z[j]) * self.stds_[j] + self.means_[j] for j in range(len(self.means_))]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)

    @classmethod
    def from_stats(cls, stats: dict[str, dict[str, float]], feature_names: Sequence[str]) -> "StandardScaler":
        scaler = cls()
        scaler.means_ = [float(stats[col]["mean"]) for col in feature_names]
        scaler.stds_ = [
            float(stats[col]["std"]) if float(stats[col]["std"]) > 1e-12 else 1.0
            for col in feature_names
        ]
        scaler.fitted_ = True
        return scaler


def confusion_matrix_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> list[list[int]]:
    """Return 2x2 binary confusion matrix [[TN, FP], [FN, TP]]."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        else:
            fn += 1
    return [[tn, fp], [fn, tp]]


def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return correct / len(y_true)


def precision_recall_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[float, float, float]:
    cm = confusion_matrix_binary(y_true, y_pred)
    _, fp = cm[0]
    fn, tp = cm[1]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def roc_curve_and_auc(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    max_points: int = 60,
) -> tuple[list[list[float]], float]:
    """Compute exact ROC curve (handling tied scores) and trapezoidal ROC-AUC.

    Returns (curve_points, auc) where curve_points is [[fpr, tpr], ...].
    """
    if len(y_true) != len(y_scores):
        raise ValueError("y_true and y_scores must have equal length.")
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [[0.0, 0.0], [1.0, 1.0]], 0.5

    paired = sorted(zip(y_scores, y_true), key=lambda item: item[0], reverse=True)
    full_points: list[tuple[float, float]] = [(0.0, 0.0)]
    tp = 0
    fp = 0
    idx = 0
    n = len(paired)
    while idx < n:
        score_val = paired[idx][0]
        while idx < n and paired[idx][0] == score_val:
            if paired[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        full_points.append((fp / n_neg, tp / n_pos))

    if full_points[-1] != (1.0, 1.0):
        full_points.append((1.0, 1.0))

    auc = 0.0
    for i in range(1, len(full_points)):
        x0, y0 = full_points[i - 1]
        x1, y1 = full_points[i]
        auc += (x1 - x0) * (y0 + y1) * 0.5

    # Downsample curve points gracefully for compact JSON while preserving exact AUC
    if len(full_points) <= max_points:
        sampled = full_points
    else:
        sampled = [full_points[0]]
        step = (len(full_points) - 1) / (max_points - 1)
        for k in range(1, max_points - 1):
            sampled.append(full_points[int(round(k * step))])
        sampled.append(full_points[-1])

    curve = [[round(fpr, 4), round(tpr, 4)] for fpr, tpr in sampled]
    return curve, auc


def evaluate_binary_classification(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_scores: Sequence[float] | None = None,
    include_curve: bool = False,
) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1 = precision_recall_f1(y_true, y_pred)
    result: dict = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }
    if y_scores is not None:
        curve, auc = roc_curve_and_auc(y_true, y_scores)
        result["roc_auc"] = round(auc, 4)
        if include_curve:
            result["roc_curve"] = curve
    return result


def mse_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    return sum((float(yt) - float(yp)) ** 2 for yt, yp in zip(y_true, y_pred)) / len(y_true)


def rmse_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return math.sqrt(mse_score(y_true, y_pred))


def mae_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    return sum(abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred)) / len(y_true)


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    mean_y = sum(float(y) for y in y_true) / len(y_true)
    ss_res = sum((float(yt) - float(yp)) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((float(yt) - mean_y) ** 2 for yt in y_true)
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def evaluate_regression(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    mse = mse_score(y_true, y_pred)
    return {
        "r2": round(r2_score(y_true, y_pred), 4),
        "rmse": round(math.sqrt(mse), 2),
        "mae": round(mae_score(y_true, y_pred), 2),
        "mse": round(mse, 2),
    }


def _euclid_dist(a: Sequence[float], b: Sequence[float]) -> float:
    s = 0.0
    for x, y in zip(a, b):
        diff = x - y
        s += diff * diff
    return math.sqrt(s)


def silhouette_score(points: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Compute average Silhouette coefficient over non-noise points (label >= 0)."""
    valid_indices = [i for i, lbl in enumerate(labels) if lbl >= 0]
    if len(valid_indices) < 2:
        return 0.0
    clusters: dict[int, list[int]] = {}
    for idx in valid_indices:
        clusters.setdefault(labels[idx], []).append(idx)
    if len(clusters) < 2:
        return 0.0

    # Precompute pairwise distances among valid points
    m = len(valid_indices)
    idx_to_pos = {orig: pos for pos, orig in enumerate(valid_indices)}
    dist_mat = [[0.0] * m for _ in range(m)]
    for p1 in range(m):
        pt1 = points[valid_indices[p1]]
        row1 = dist_mat[p1]
        for p2 in range(p1 + 1, m):
            d = _euclid_dist(pt1, points[valid_indices[p2]])
            row1[p2] = d
            dist_mat[p2][p1] = d

    sil_sum = 0.0
    for orig in valid_indices:
        c = labels[orig]
        members = clusters[c]
        if len(members) <= 1:
            continue
        p_i = idx_to_pos[orig]
        row_i = dist_mat[p_i]
        a_i = sum(row_i[idx_to_pos[other]] for other in members if other != orig) / (len(members) - 1)
        b_i = math.inf
        for other_c, other_members in clusters.items():
            if other_c == c:
                continue
            avg_d = sum(row_i[idx_to_pos[other]] for other in other_members) / len(other_members)
            if avg_d < b_i:
                b_i = avg_d
        denom = max(a_i, b_i)
        if denom > 1e-12:
            sil_sum += (b_i - a_i) / denom
    return sil_sum / m


def clustering_purity(y_true: Sequence[int], labels: Sequence[int]) -> float:
    """Compute clustering purity over non-noise points (or all points if none assigned)."""
    if not y_true:
        return 0.0
    by_cluster: dict[int, list[int]] = {}
    for yt, lbl in zip(y_true, labels):
        if lbl < 0:
            continue
        by_cluster.setdefault(lbl, []).append(yt)
    total = sum(len(v) for v in by_cluster.values())
    if total == 0:
        return 0.0
    correct = sum(Counter(v).most_common(1)[0][1] for v in by_cluster.values())
    return correct / total
