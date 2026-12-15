"""Classical unsupervised learning algorithms (Pure Python 3.9+ stdlib only).

Includes:
- KMeansClusterer: K-Means with K-Means++ initialization, per-step assign/update trajectory
- compute_elbow_and_silhouette: Elbow inertia & Silhouette sweep across K values
- DBSCANClusterer: Density-based clustering & anomaly detection with core/border/noise tagging
"""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

try:
    from .metrics import StandardScaler, silhouette_score
except ImportError:
    from metrics import StandardScaler, silhouette_score


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    s = 0.0
    for x, y in zip(a, b):
        diff = x - y
        s += diff * diff
    return s


class KMeansClusterer:
    """K-Means clustering with K-Means++ initialization and step-by-step trajectory."""

    def __init__(
        self,
        k: int = 3,
        init: str = "kmeans++",
        max_iter: int = 100,
        tol: float = 1e-6,
        standardize: bool = True,
        n_init: int = 8,
        seed: int = 42,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        if init not in ("kmeans++", "random"):
            raise ValueError("init must be 'kmeans++' or 'random'.")
        self.k = int(k)
        self.init = init
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.standardize = bool(standardize)
        self.n_init = int(n_init)
        self.seed = int(seed)

        self.scaler_: StandardScaler | None = None
        self.centroids_: list[list[float]] = []
        self.centroids_physical_: list[list[float]] = []
        self.labels_: list[int] = []
        self.inertia_: float = 0.0
        self.inertia_curve_: list[float] = []
        self.history_: list[dict[str, Any]] = []
        self.n_iter_: int = 0

    def _init_centroids(self, pts: list[list[float]], rng: random.Random) -> list[list[float]]:
        n = len(pts)
        if self.init == "random":
            chosen = rng.sample(range(n), self.k)
            return [pts[idx][:] for idx in chosen]

        # K-Means++ weighted D^2 initialization
        centroids: list[list[float]] = [pts[rng.randrange(n)][:]]
        min_d2 = [_sq_dist(p, centroids[0]) for p in pts]
        for _ in range(1, self.k):
            total = sum(min_d2)
            if total <= 1e-12:
                next_idx = rng.randrange(n)
            else:
                target = rng.random() * total
                acc = 0.0
                next_idx = n - 1
                for i, d2 in enumerate(min_d2):
                    acc += d2
                    if acc >= target:
                        next_idx = i
                        break
            c_new = pts[next_idx][:]
            centroids.append(c_new)
            for i, p in enumerate(pts):
                d2 = _sq_dist(p, c_new)
                if d2 < min_d2[i]:
                    min_d2[i] = d2
        return centroids

    def _run_once(self, pts: list[list[float]], seed: int) -> tuple[list[list[float]], list[int], float, list[float], list[dict[str, Any]]]:
        rng = random.Random(seed)
        n = len(pts)
        d = len(pts[0])
        k = self.k
        centroids = self._init_centroids(pts, rng)
        labels = [0] * n
        inertia_curve: list[float] = []
        history: list[dict[str, Any]] = []

        def to_phys(cs: list[list[float]]) -> list[list[float]]:
            if self.standardize and self.scaler_ is not None:
                return [[round(v, 4) for v in self.scaler_.inverse_transform_one(c)] for c in cs]
            return [[round(v, 4) for v in c] for c in cs]

        history.append({"step": 0, "phase": "init", "centroids": to_phys(centroids), "inertia": None})

        inertia = 0.0
        for it in range(1, self.max_iter + 1):
            # Step A: Assignment
            inertia = 0.0
            new_labels = [0] * n
            for i, p in enumerate(pts):
                best_c = 0
                best_d2 = _sq_dist(p, centroids[0])
                for c in range(1, k):
                    d2 = _sq_dist(p, centroids[c])
                    if d2 < best_d2:
                        best_d2 = d2
                        best_c = c
                new_labels[i] = best_c
                inertia += best_d2
            labels = new_labels
            inertia_curve.append(inertia)
            history.append(
                {
                    "step": it,
                    "phase": "assign",
                    "centroids": to_phys(centroids),
                    "inertia": round(inertia, 4),
                }
            )

            # Step B: Centroid Update
            sums = [[0.0] * d for _ in range(k)]
            counts = [0] * k
            for p, c in zip(pts, labels):
                counts[c] += 1
                sc = sums[c]
                for j in range(d):
                    sc[j] += p[j]

            new_centroids: list[list[float]] = []
            max_shift = 0.0
            for c in range(k):
                if counts[c] == 0:
                    # Re-seed empty cluster to farthest point from its assigned centroid
                    farthest = max(range(n), key=lambda idx: _sq_dist(pts[idx], centroids[labels[idx]]))
                    nc = pts[farthest][:]
                else:
                    inv_cnt = 1.0 / counts[c]
                    nc = [sums[c][j] * inv_cnt for j in range(d)]
                shift = math.sqrt(_sq_dist(centroids[c], nc))
                if shift > max_shift:
                    max_shift = shift
                new_centroids.append(nc)

            centroids = new_centroids
            # Recompute inertia after centroid move
            post_inertia = sum(_sq_dist(pts[i], centroids[labels[i]]) for i in range(n))
            history.append(
                {
                    "step": it,
                    "phase": "update",
                    "centroids": to_phys(centroids),
                    "inertia": round(post_inertia, 4),
                    "max_shift": round(max_shift, 6),
                }
            )
            inertia = post_inertia
            if max_shift <= self.tol:
                break

        return centroids, labels, inertia, inertia_curve, history

    def fit(self, X: Sequence[Sequence[float]]) -> "KMeansClusterer":
        if len(X) < self.k:
            raise ValueError("Number of samples must be >= k.")
        if self.standardize:
            self.scaler_ = StandardScaler().fit(X)
            pts = self.scaler_.transform(X)
        else:
            self.scaler_ = None
            pts = [[float(v) for v in row] for row in X]

        best_res = None
        for r in range(self.n_init):
            res = self._run_once(pts, self.seed + r * 101)
            if best_res is None or res[2] < best_res[2]:
                best_res = res

        assert best_res is not None
        self.centroids_, self.labels_, self.inertia_, self.inertia_curve_, self.history_ = best_res
        self.n_iter_ = len(self.inertia_curve_)
        if self.standardize and self.scaler_ is not None:
            self.centroids_physical_ = [self.scaler_.inverse_transform_one(c) for c in self.centroids_]
        else:
            self.centroids_physical_ = [c[:] for c in self.centroids_]
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        if not self.centroids_:
            raise RuntimeError("KMeansClusterer must be fitted before predict().")
        if self.standardize and self.scaler_ is not None:
            pts = self.scaler_.transform(X)
        else:
            pts = [[float(v) for v in row] for row in X]
        out: list[int] = []
        for p in pts:
            best_c = min(range(self.k), key=lambda c: _sq_dist(p, self.centroids_[c]))
            out.append(best_c)
        return out


def compute_elbow_and_silhouette(
    X: Sequence[Sequence[float]],
    k_values: Sequence[int] = (2, 3, 4, 5, 6),
    standardize: bool = True,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Run K-Means++ across k_values and compute inertia + Silhouette score."""
    if standardize:
        pts_eval = StandardScaler().fit_transform(X)
    else:
        pts_eval = [[float(v) for v in row] for row in X]

    # Precompute pairwise Euclidean distance matrix once across all k_values
    n = len(pts_eval)
    dist_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        pi = pts_eval[i]
        row_i = dist_mat[i]
        for j in range(i + 1, n):
            d = math.sqrt(_sq_dist(pi, pts_eval[j]))
            row_i[j] = d
            dist_mat[j][i] = d

    def _sil_from_mat(labels: list[int]) -> float:
        clusters: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            if lbl >= 0:
                clusters.setdefault(lbl, []).append(idx)
        if len(clusters) < 2:
            return 0.0
        sil_sum = 0.0
        valid_n = sum(len(v) for v in clusters.values())
        for c, members in clusters.items():
            mc = len(members)
            if mc <= 1:
                continue
            for idx in members:
                row_i = dist_mat[idx]
                a_i = sum(row_i[other] for other in members if other != idx) / (mc - 1)
                b_i = math.inf
                for oc, omem in clusters.items():
                    if oc == c:
                        continue
                    avg_d = sum(row_i[other] for other in omem) / len(omem)
                    if avg_d < b_i:
                        b_i = avg_d
                denom = max(a_i, b_i)
                if denom > 1e-12:
                    sil_sum += (b_i - a_i) / denom
        return sil_sum / valid_n if valid_n > 0 else 0.0

    curve: list[dict[str, float]] = []
    for k in k_values:
        km = KMeansClusterer(k=k, standardize=standardize, n_init=8, seed=seed).fit(X)
        sil = _sil_from_mat(km.labels_)
        curve.append(
            {
                "k": int(k),
                "inertia": round(km.inertia_, 2),
                "silhouette": round(sil, 4),
            }
        )
    return curve


class DBSCANClusterer:
    """Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

    def __init__(self, eps: float = 0.34, min_points: int = 6, standardize: bool = True) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be > 0.")
        if min_points < 1:
            raise ValueError("min_points must be >= 1.")
        self.eps = float(eps)
        self.min_points = int(min_points)
        self.standardize = bool(standardize)

        self.scaler_: StandardScaler | None = None
        self.pts_: list[list[float]] = []
        self.labels_: list[int] = []
        self.point_types_: list[str] = []
        self.neighbors_: list[list[int]] = []
        self.neighbor_counts_: list[int] = []
        self.n_clusters_: int = 0
        self.noise_indices_: list[int] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "DBSCANClusterer":
        n = len(X)
        if n == 0:
            raise ValueError("Cannot fit DBSCANClusterer on empty dataset.")
        if self.standardize:
            self.scaler_ = StandardScaler().fit(X)
            pts = self.scaler_.transform(X)
        else:
            self.scaler_ = None
            pts = [[float(v) for v in row] for row in X]
        self.pts_ = pts

        eps2 = self.eps * self.eps
        neighbors: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            pi = pts[i]
            neighbors[i].append(i)
            for j in range(i + 1, n):
                if _sq_dist(pi, pts[j]) <= eps2:
                    neighbors[i].append(j)
                    neighbors[j].append(i)

        is_core = [len(nbrs) >= self.min_points for nbrs in neighbors]
        labels = [-2] * n  # -2: unvisited, -1: noise, >=0: cluster id
        cid = 0

        for i in range(n):
            if labels[i] != -2:
                continue
            if not is_core[i]:
                labels[i] = -1
                continue
            labels[i] = cid
            queue = list(neighbors[i])
            head = 0
            while head < len(queue):
                j = queue[head]
                head += 1
                if labels[j] == -1:
                    labels[j] = cid
                if labels[j] != -2:
                    continue
                labels[j] = cid
                if is_core[j]:
                    for nb in neighbors[j]:
                        if labels[nb] in (-2, -1):
                            queue.append(nb)
            cid += 1

        point_types: list[str] = []
        for i in range(n):
            if is_core[i]:
                point_types.append("core")
            elif labels[i] >= 0:
                point_types.append("border")
            else:
                point_types.append("noise")

        self.neighbors_ = neighbors
        self.neighbor_counts_ = [len(nbrs) for nbrs in neighbors]
        self.labels_ = labels
        self.point_types_ = point_types
        self.n_clusters_ = cid
        self.noise_indices_ = [i for i, lbl in enumerate(labels) if lbl == -1]
        return self

    def inspect_point(self, index: int) -> dict[str, Any]:
        if not self.labels_:
            raise RuntimeError("DBSCANClusterer must be fitted before inspect_point().")
        pt = self.pts_[index]
        nbr_details = [
            {
                "index": nb,
                "distance": round(math.sqrt(_sq_dist(pt, self.pts_[nb])), 5),
                "type": self.point_types_[nb],
            }
            for nb in self.neighbors_[index]
            if nb != index
        ]
        nbr_details.sort(key=lambda item: item["distance"])
        return {
            "index": index,
            "cluster": self.labels_[index],
            "point_type": self.point_types_[index],
            "neighbor_count": self.neighbor_counts_[index],
            "eps": self.eps,
            "min_points": self.min_points,
            "neighbors": nbr_details,
        }

    def extract_noise_records(self, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Annotate detected noise indices with date, weather metrics, and historical events."""
        noise_rows: list[dict[str, Any]] = []
        for idx in self.noise_indices_:
            r = records[idx]
            noise_rows.append(
                {
                    "id": r.get("id", idx + 1),
                    "date": r.get("date", ""),
                    "temp_c": r.get("temp_c"),
                    "hum_pct": r.get("hum_pct"),
                    "cnt": r.get("cnt"),
                    "weathersit": r.get("weathersit"),
                    "neighbor_count": self.neighbor_counts_[idx],
                    "historical_event": r.get("historical_event", ""),
                }
            )
        noise_rows.sort(key=lambda item: (item["cnt"] if item["cnt"] is not None else 0, item["date"]))
        return noise_rows
