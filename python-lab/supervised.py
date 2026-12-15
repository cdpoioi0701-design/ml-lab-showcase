"""Classical supervised learning algorithms (Pure Python 3.9+ stdlib only).

Includes:
- SMOClassifier: Simplified Platt SMO Support Vector Machine (Linear & RBF kernels)
- CARTDecisionTree: Gini impurity binary classification tree with JSON & path export
- BagOfWordsDecisionTree: Word-presence Gini decision tree for tokenized text
- RandomForestClassifier: Bootstrap + random feature subspace CART ensemble (MDI + Permutation importance)
- KNNClassifier: K-Nearest Neighbors with raw/scaled toggle and neighbor introspection
- GaussianNBClassifier: Continuous Gaussian Naive Bayes with per-feature log-likelihood ratios
- MultinomialNBClassifier: Tokenized text Multinomial Naive Bayes with Laplace smoothing
"""
from __future__ import annotations

import math
import random
from collections import Counter
from operator import itemgetter
from typing import Any, Sequence

try:
    from .metrics import StandardScaler, accuracy_score
except ImportError:
    from metrics import StandardScaler, accuracy_score


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    s = 0.0
    for x, y in zip(a, b):
        diff = x - y
        s += diff * diff
    return s


def _sigmoid_safe(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


class SMOClassifier:
    """Binary Support Vector Machine trained via Platt's SMO algorithm."""

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: float = 0.15,
        tol: float = 2e-3,
        eps: float = 1e-3,
        max_passes: int = 200,
        max_updates: int = 15000,
        seed: int = 42,
    ) -> None:
        if kernel not in ("linear", "rbf"):
            raise ValueError(f"Unsupported kernel '{kernel}'. Use 'linear' or 'rbf'.")
        self.kernel = kernel
        self.C = float(C)
        self.gamma = float(gamma)
        self.tol = float(tol)
        self.eps = float(eps)
        self.max_passes = int(max_passes)
        self.max_updates = int(max_updates)
        self.seed = int(seed)

        self.X_train_: list[list[float]] = []
        self.y_signed_: list[float] = []
        self.alphas_: list[float] = []
        self.b_: float = 0.0
        self.w_: list[float] | None = None
        self.support_indices_: list[int] = []
        self.support_vectors_: list[list[float]] = []
        self.support_y_: list[float] = []
        self.support_alphas_: list[float] = []
        self.support_weights_: list[float] = []
        self.n_updates_: int = 0

    @staticmethod
    def compute_sq_dist_matrix(X: Sequence[Sequence[float]]) -> list[list[float]]:
        n = len(X)
        D = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = X[i]
            row_i = D[i]
            for j in range(i + 1, n):
                xj = X[j]
                s = 0.0
                for a, b in zip(xi, xj):
                    diff = a - b
                    s += diff * diff
                row_i[j] = s
                D[j][i] = s
        return D

    @staticmethod
    def rbf_kernel_from_sq_dist(D: Sequence[Sequence[float]], gamma: float) -> list[list[float]]:
        neg_g = -float(gamma)
        exp = math.exp
        return [[exp(neg_g * val) for val in row] for row in D]

    @staticmethod
    def compute_linear_kernel_matrix(X: Sequence[Sequence[float]]) -> list[list[float]]:
        n = len(X)
        K = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = X[i]
            row_i = K[i]
            row_i[i] = sum(a * a for a in xi)
            for j in range(i + 1, n):
                xj = X[j]
                val = sum(a * b for a, b in zip(xi, xj))
                row_i[j] = val
                K[j][i] = val
        return K

    def _kernel_pair(self, a: Sequence[float], b: Sequence[float]) -> float:
        if self.kernel == "linear":
            return _dot(a, b)
        return math.exp(-self.gamma * _sq_dist(a, b))

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        precomputed_K: list[list[float]] | None = None,
    ) -> "SMOClassifier":
        n = len(X)
        if n == 0:
            raise ValueError("Cannot train SMOClassifier on empty dataset.")
        X_list = [[float(v) for v in row] for row in X]
        y_signed = [1.0 if int(lbl) == 1 else -1.0 for lbl in y]

        if precomputed_K is not None:
            K = precomputed_K
        elif self.kernel == "linear":
            K = self.compute_linear_kernel_matrix(X_list)
        else:
            D = self.compute_sq_dist_matrix(X_list)
            K = self.rbf_kernel_from_sq_dist(D, self.gamma)

        alphas = [0.0] * n
        b = 0.0
        # Error cache E[i] = f(x_i) - y_i; initially f(x_i)=0 -> E[i] = -y_i
        E = [-yi for yi in y_signed]
        C = self.C
        tol = self.tol
        eps = self.eps
        rng = random.Random(self.seed)
        non_bound: set[int] = set()
        total_updates = 0

        def take_step(i: int, j: int) -> bool:
            nonlocal b, total_updates
            if i == j:
                return False
            ai = alphas[i]
            aj = alphas[j]
            yi = y_signed[i]
            yj = y_signed[j]
            Ei = E[i]
            Ej = E[j]

            if yi != yj:
                L = max(0.0, aj - ai)
                H = min(C, C + aj - ai)
            else:
                L = max(0.0, ai + aj - C)
                H = min(C, ai + aj)
            if L >= H - 1e-12:
                return False

            Ki = K[i]
            Kj = K[j]
            kii = Ki[i]
            kjj = Kj[j]
            kij = Ki[j]
            eta = kii + kjj - 2.0 * kij
            if eta <= 1e-12:
                return False

            aj_new = aj + yj * (Ei - Ej) / eta
            if aj_new > H:
                aj_new = H
            elif aj_new < L:
                aj_new = L

            if abs(aj_new - aj) < eps * (aj_new + aj + eps):
                return False

            ai_new = ai + yi * yj * (aj - aj_new)
            if ai_new < 1e-12:
                ai_new = 0.0
            elif ai_new > C - 1e-12:
                ai_new = C
            if aj_new < 1e-12:
                aj_new = 0.0
            elif aj_new > C - 1e-12:
                aj_new = C

            b1 = b - Ei - yi * (ai_new - ai) * kii - yj * (aj_new - aj) * kij
            b2 = b - Ej - yi * (ai_new - ai) * kij - yj * (aj_new - aj) * kjj
            if 0.0 < ai_new < C:
                b_new = b1
            elif 0.0 < aj_new < C:
                b_new = b2
            else:
                b_new = 0.5 * (b1 + b2)

            da_i = yi * (ai_new - ai)
            da_j = yj * (aj_new - aj)
            db = b_new - b

            alphas[i] = ai_new
            alphas[j] = aj_new
            b = b_new

            if 0.0 < ai_new < C:
                non_bound.add(i)
            else:
                non_bound.discard(i)
            if 0.0 < aj_new < C:
                non_bound.add(j)
            else:
                non_bound.discard(j)

            # Fast O(n) error cache update
            for k in range(n):
                E[k] += da_i * Ki[k] + da_j * Kj[k] + db

            total_updates += 1
            return True

        def examine_example(i: int) -> int:
            yi = y_signed[i]
            ai = alphas[i]
            Ei = E[i]
            ri = Ei * yi
            if not ((ri < -tol and ai < C) or (ri > tol and ai > 0.0)):
                return 0

            # 1) Second-choice heuristic among non-bound alphas
            if len(non_bound) > 1:
                best_j = -1
                max_diff = -1.0
                for cand in non_bound:
                    if cand == i:
                        continue
                    diff = abs(Ei - E[cand])
                    if diff > max_diff:
                        max_diff = diff
                        best_j = cand
                if best_j >= 0 and take_step(i, best_j):
                    return 1

            # 2) Loop over non-bound alphas from randomized offset
            if non_bound:
                nb_list = list(non_bound)
                start = rng.randrange(len(nb_list))
                for off in range(len(nb_list)):
                    j = nb_list[(start + off) % len(nb_list)]
                    if take_step(i, j):
                        return 1

            # 3) Loop over all indices from randomized offset
            start = rng.randrange(n)
            for off in range(n):
                j = (start + off) % n
                if take_step(i, j):
                    return 1
            return 0

        num_changed = 0
        examine_all = True
        passes = 0
        indices = list(range(n))

        while (num_changed > 0 or examine_all) and passes < self.max_passes and total_updates < self.max_updates:
            num_changed = 0
            if examine_all:
                for i in indices:
                    num_changed += examine_example(i)
                    if total_updates >= self.max_updates:
                        break
            else:
                for i in list(non_bound):
                    num_changed += examine_example(i)
                    if total_updates >= self.max_updates:
                        break
            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True
            passes += 1

        self.X_train_ = X_list
        self.y_signed_ = y_signed
        self.alphas_ = alphas
        self.b_ = b
        self.n_updates_ = total_updates

        sv_idx = [i for i, a in enumerate(alphas) if a > 1e-6]
        self.support_indices_ = sv_idx
        self.support_vectors_ = [X_list[i] for i in sv_idx]
        self.support_y_ = [y_signed[i] for i in sv_idx]
        self.support_alphas_ = [alphas[i] for i in sv_idx]
        self.support_weights_ = [alphas[i] * y_signed[i] for i in sv_idx]

        if self.kernel == "linear":
            d = len(X_list[0])
            w = [0.0] * d
            for sv, wt in zip(self.support_vectors_, self.support_weights_):
                for m in range(d):
                    w[m] += wt * sv[m]
            self.w_ = w
        else:
            self.w_ = None
        return self

    def decision_function_one(self, x: Sequence[float]) -> float:
        if self.kernel == "linear" and self.w_ is not None:
            return _dot(self.w_, x) + self.b_
        total = self.b_
        neg_g = -self.gamma
        exp = math.exp
        for sv, wt in zip(self.support_vectors_, self.support_weights_):
            s = 0.0
            for a, b in zip(sv, x):
                diff = a - b
                s += diff * diff
            total += wt * exp(neg_g * s)
        return total

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.decision_function_one(row) for row in X]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid_safe(s) for s in self.decision_function(X)]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if s >= 0.0 else 0 for s in self.decision_function(X)]

    def explain_sample(self, x: Sequence[float], top_k: int = 3) -> dict[str, Any]:
        """Decompose a single prediction into Top-K support vector kernel contributions."""
        x_f = [float(v) for v in x]
        contribs: list[dict[str, Any]] = []
        total = self.b_
        for sv_idx, sv, yi, ai, wt in zip(
            self.support_indices_,
            self.support_vectors_,
            self.support_y_,
            self.support_alphas_,
            self.support_weights_,
        ):
            k_val = self._kernel_pair(sv, x_f)
            c_val = wt * k_val
            total += c_val
            contribs.append(
                {
                    "sv_index": sv_idx,
                    "label": 1 if yi > 0 else 0,
                    "alpha": round(ai, 5),
                    "kernel_sim": round(k_val, 5),
                    "contribution": round(c_val, 5),
                }
            )
        contribs.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return {
            "score": round(total, 5),
            "pred": 1 if total >= 0.0 else 0,
            "bias": round(self.b_, 5),
            "n_support_vectors": len(self.support_indices_),
            "top_support_vectors": contribs[:top_k],
        }


class _CARTNode:
    __slots__ = ("n", "pos", "pred", "p1", "feature_index", "threshold", "gain", "left", "right")

    def __init__(
        self,
        n: int,
        pos: int,
        feature_index: int | None = None,
        threshold: float | None = None,
        gain: float = 0.0,
        left: "_CARTNode | None" = None,
        right: "_CARTNode | None" = None,
    ) -> None:
        self.n = n
        self.pos = pos
        self.p1 = pos / n if n > 0 else 0.0
        self.pred = 1 if self.p1 >= 0.5 else 0
        self.feature_index = feature_index
        self.threshold = threshold
        self.gain = gain
        self.left = left
        self.right = right

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None


class CARTDecisionTree:
    """Binary CART Decision Tree using Gini impurity for continuous features."""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        max_features: int | None = None,
        feature_names: Sequence[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.feature_names_ = list(feature_names) if feature_names is not None else None
        self.seed = int(seed)

        self.root_: _CARTNode | None = None
        self.n_features_: int = 0
        self.n_train_: int = 0
        self.feature_importances_raw_: list[float] = []

    @staticmethod
    def _gini(pos: int, n: int) -> float:
        if n <= 0:
            return 0.0
        p1 = pos / n
        return 2.0 * p1 * (1.0 - p1)

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        sample_indices: Sequence[int] | None = None,
    ) -> "CARTDecisionTree":
        if not X:
            raise ValueError("Cannot train CARTDecisionTree on empty dataset.")
        self.n_features_ = len(X[0])
        if self.feature_names_ is None:
            self.feature_names_ = [f"f{j}" for j in range(self.n_features_)]
        indices = list(sample_indices) if sample_indices is not None else list(range(len(X)))
        self.n_train_ = len(indices)
        self.feature_importances_raw_ = [0.0] * self.n_features_
        rng = random.Random(self.seed)

        self.root_ = self._build_node(X, y, indices, depth=0, rng=rng)
        return self

    def _build_node(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        indices: list[int],
        depth: int,
        rng: random.Random,
    ) -> _CARTNode:
        n = len(indices)
        pos = sum(1 for i in indices if y[i] == 1)
        parent_gini = self._gini(pos, n)

        if (
            depth >= self.max_depth
            or n < self.min_samples_split
            or pos == 0
            or pos == n
            or n < 2 * self.min_samples_leaf
        ):
            return _CARTNode(n=n, pos=pos)

        all_feats = list(range(self.n_features_))
        if self.max_features is not None and self.max_features < self.n_features_:
            cand_feats = rng.sample(all_feats, self.max_features)
        else:
            cand_feats = all_feats

        best_gain = 1e-9
        best_feat: int | None = None
        best_thr: float = 0.0
        min_leaf = self.min_samples_leaf
        inv_n = 1.0 / n

        for j in cand_feats:
            pairs = [(X[i][j], y[i]) for i in indices]
            pairs.sort(key=itemgetter(0))
            left_cnt = 0
            left_pos = 0
            for k in range(n - 1):
                v_cur, y_cur = pairs[k]
                left_cnt += 1
                if y_cur == 1:
                    left_pos += 1
                v_next = pairs[k + 1][0]
                if v_next <= v_cur:
                    continue
                right_cnt = n - left_cnt
                if left_cnt < min_leaf or right_cnt < min_leaf:
                    continue
                right_pos = pos - left_pos
                p_l = left_pos / left_cnt
                p_r = right_pos / right_cnt
                g_l = 2.0 * p_l * (1.0 - p_l)
                g_r = 2.0 * p_r * (1.0 - p_r)
                gain = parent_gini - (left_cnt * g_l + right_cnt * g_r) * inv_n
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thr = 0.5 * (v_cur + v_next)

        if best_feat is None:
            return _CARTNode(n=n, pos=pos)

        left_idx = [i for i in indices if X[i][best_feat] <= best_thr]
        right_idx = [i for i in indices if X[i][best_feat] > best_thr]
        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return _CARTNode(n=n, pos=pos)

        # Breiman MDI accumulation weighted by node sample fraction
        self.feature_importances_raw_[best_feat] += (n / self.n_train_) * best_gain

        left_child = self._build_node(X, y, left_idx, depth + 1, rng)
        right_child = self._build_node(X, y, right_idx, depth + 1, rng)
        return _CARTNode(
            n=n,
            pos=pos,
            feature_index=best_feat,
            threshold=best_thr,
            gain=best_gain,
            left=left_child,
            right=right_child,
        )

    def predict_proba_one(self, x: Sequence[float]) -> float:
        node = self.root_
        if node is None:
            raise RuntimeError("CARTDecisionTree must be fitted before prediction.")
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if x[node.feature_index] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.p1

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict_proba_one(row) for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]

    def count_leaves(self) -> int:
        def _count(node: _CARTNode | None) -> int:
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return _count(node.left) + _count(node.right)

        return _count(self.root_)

    def feature_importances(self) -> list[float]:
        total = sum(self.feature_importances_raw_)
        if total <= 1e-12:
            return [0.0] * self.n_features_
        return [v / total for v in self.feature_importances_raw_]

    def to_dict(self) -> dict[str, Any]:
        """Export tree structure for visualization matching SPEC.md §5.2."""
        names = self.feature_names_ or [f"f{j}" for j in range(self.n_features_)]

        def _serialize(node: _CARTNode | None) -> dict[str, Any]:
            if node is None:
                return {}
            if node.is_leaf:
                return {
                    "pred": node.pred,
                    "p1": round(node.p1, 4),
                    "n": node.n,
                }
            assert node.feature_index is not None and node.threshold is not None
            return {
                "feature": names[node.feature_index],
                "feature_index": node.feature_index,
                "threshold": round(node.threshold, 4),
                "gain": round(node.gain, 4),
                "n": node.n,
                "pred": node.pred,
                "p1": round(node.p1, 4),
                "left": _serialize(node.left),
                "right": _serialize(node.right),
            }

        return _serialize(self.root_)

    def explain_sample(self, x: Sequence[float]) -> dict[str, Any]:
        """Trace the IF-THEN decision path for a single sample."""
        node = self.root_
        if node is None:
            raise RuntimeError("CARTDecisionTree must be fitted before explain_sample().")
        names = self.feature_names_ or [f"f{j}" for j in range(self.n_features_)]
        path: list[dict[str, Any]] = []
        depth = 0
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            feat_name = names[node.feature_index]
            val = float(x[node.feature_index])
            go_left = val <= node.threshold
            direction = "<=" if go_left else ">"
            path.append(
                {
                    "depth": depth,
                    "feature": feat_name,
                    "value": round(val, 4),
                    "threshold": round(node.threshold, 4),
                    "direction": direction,
                    "rule_text": f"{feat_name} ({val:.2f}) {direction} {node.threshold:.2f}",
                    "n": node.n,
                    "p1": round(node.p1, 4),
                }
            )
            node = node.left if go_left else node.right
            assert node is not None
            depth += 1
        return {
            "pred": node.pred,
            "p1": round(node.p1, 4),
            "leaf_n": node.n,
            "path": path,
        }


class BagOfWordsDecisionTree:
    """Binary word-presence Gini CART tree for tokenized text reviews."""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2, min_samples_leaf: int = 1) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.root_: dict[str, Any] = {}
        self.vocab_: list[str] = []

    @staticmethod
    def _gini(pos: int, n: int) -> float:
        if n <= 0:
            return 0.0
        p1 = pos / n
        return 2.0 * p1 * (1.0 - p1)

    def fit(self, docs: Sequence[Sequence[str]], y: Sequence[int]) -> "BagOfWordsDecisionTree":
        word_sets = [set(doc) for doc in docs]
        self.vocab_ = sorted({w for s in word_sets for w in s})
        indices = list(range(len(docs)))
        self.root_ = self._build(word_sets, y, indices, depth=0, used_words=set())
        return self

    def _build(
        self,
        word_sets: list[set[str]],
        y: Sequence[int],
        indices: list[int],
        depth: int,
        used_words: set[str],
    ) -> dict[str, Any]:
        n = len(indices)
        pos = sum(1 for i in indices if y[i] == 1)
        p1 = pos / n if n > 0 else 0.0
        pred = 1 if p1 >= 0.5 else 0
        parent_gini = self._gini(pos, n)

        if depth >= self.max_depth or n < self.min_samples_split or pos == 0 or pos == n:
            return {"pred": pred, "p1": round(p1, 4), "n": n}

        best_gain = 1e-9
        best_word: str | None = None
        best_absent: list[int] = []
        best_present: list[int] = []

        for w in self.vocab_:
            if w in used_words:
                continue
            present = [i for i in indices if w in word_sets[i]]
            absent = [i for i in indices if w not in word_sets[i]]
            if len(present) < self.min_samples_leaf or len(absent) < self.min_samples_leaf:
                continue
            pos_p = sum(1 for i in present if y[i] == 1)
            pos_a = pos - pos_p
            g = (len(absent) * self._gini(pos_a, len(absent)) + len(present) * self._gini(pos_p, len(present))) / n
            gain = parent_gini - g
            if gain > best_gain:
                best_gain = gain
                best_word = w
                best_absent = absent
                best_present = present

        if best_word is None:
            return {"pred": pred, "p1": round(p1, 4), "n": n}

        next_used = used_words | {best_word}
        return {
            "word": best_word,
            "gain": round(best_gain, 4),
            "n": n,
            "pred": pred,
            "p1": round(p1, 4),
            "left": self._build(word_sets, y, best_absent, depth + 1, next_used),
            "right": self._build(word_sets, y, best_present, depth + 1, next_used),
        }

    def explain_sample(self, words: Sequence[str]) -> dict[str, Any]:
        wset = set(words)
        node = self.root_
        path: list[dict[str, Any]] = []
        depth = 0
        while "word" in node:
            word = node["word"]
            present = word in wset
            path.append(
                {
                    "depth": depth,
                    "word": word,
                    "present": present,
                    "rule_text": f"包含词「{word}」" if present else f"不含词「{word}」",
                    "n": node["n"],
                    "p1": node["p1"],
                }
            )
            node = node["right"] if present else node["left"]
            depth += 1
        return {
            "pred": node["pred"],
            "p1": node["p1"],
            "leaf_n": node["n"],
            "path": path,
        }

    def predict_proba(self, docs: Sequence[Sequence[str]]) -> list[float]:
        return [float(self.explain_sample(doc)["p1"]) for doc in docs]

    def predict(self, docs: Sequence[Sequence[str]]) -> list[int]:
        return [int(self.explain_sample(doc)["pred"]) for doc in docs]

    def to_dict(self) -> dict[str, Any]:
        return self.root_


class RandomForestClassifier:
    """Bootstrap-aggregated CART ensemble with random feature subspace selection."""

    def __init__(
        self,
        n_estimators: int = 45,
        max_depth: int = 8,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        max_features: int | None = None,
        feature_names: Sequence[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.feature_names_ = list(feature_names) if feature_names is not None else None
        self.seed = int(seed)

        self.trees_: list[CARTDecisionTree] = []
        self.n_features_: int = 0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RandomForestClassifier":
        if not X:
            raise ValueError("Cannot train RandomForestClassifier on empty dataset.")
        n = len(X)
        d = len(X[0])
        self.n_features_ = d
        if self.feature_names_ is None:
            self.feature_names_ = [f"f{j}" for j in range(d)]
        m_try = self.max_features if self.max_features is not None else max(1, int(math.sqrt(d)))

        rng = random.Random(self.seed)
        self.trees_ = []
        for t in range(self.n_estimators):
            boot_idx = [rng.randrange(n) for _ in range(n)]
            tree = CARTDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=m_try,
                feature_names=self.feature_names_,
                seed=self.seed + (t + 1) * 997,
            )
            tree.fit(X, y, sample_indices=boot_idx)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        if not self.trees_:
            raise RuntimeError("RandomForestClassifier must be fitted before prediction.")
        inv_t = 1.0 / len(self.trees_)
        return [
            sum(tree.predict_proba_one(row) for tree in self.trees_) * inv_t
            for row in X
        ]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]

    def mdi_importances(self) -> list[float]:
        if not self.trees_:
            return []
        acc = [0.0] * self.n_features_
        for tree in self.trees_:
            imp = tree.feature_importances()
            for j in range(self.n_features_):
                acc[j] += imp[j]
        total = sum(acc)
        if total <= 1e-12:
            return [0.0] * self.n_features_
        return [v / total for v in acc]

    def permutation_importance(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        n_repeats: int = 8,
        seed: int = 42,
    ) -> list[float]:
        """Compute test-set Permutation Importance (mean accuracy drop when shuffling feature j)."""
        base_acc = accuracy_score(y, self.predict(X))
        rng = random.Random(seed)
        n = len(X)
        X_mut = [list(row) for row in X]
        importances = [0.0] * self.n_features_

        for j in range(self.n_features_):
            orig_col = [X_mut[i][j] for i in range(n)]
            drops = 0.0
            for _ in range(n_repeats):
                perm_col = orig_col[:]
                rng.shuffle(perm_col)
                for i in range(n):
                    X_mut[i][j] = perm_col[i]
                perm_acc = accuracy_score(y, self.predict(X_mut))
                drops += base_acc - perm_acc
            for i in range(n):
                X_mut[i][j] = orig_col[i]
            importances[j] = drops / n_repeats
        return importances

    def explain_sample(self, x: Sequence[float]) -> dict[str, Any]:
        tree_probs = [tree.predict_proba_one(x) for tree in self.trees_]
        pos_votes = sum(1 for p in tree_probs if p >= 0.5)
        avg_p1 = sum(tree_probs) / len(tree_probs)
        return {
            "pred": 1 if avg_p1 >= 0.5 else 0,
            "p1": round(avg_p1, 4),
            "n_estimators": len(self.trees_),
            "votes": {"0": len(self.trees_) - pos_votes, "1": pos_votes},
        }


class KNNClassifier:
    """K-Nearest Neighbors classifier with optional train-only Z-score standardization."""

    def __init__(self, k: int = 7, scaled: bool = True) -> None:
        self.k = int(k)
        self.scaled = bool(scaled)
        self.scaler_: StandardScaler | None = None
        self.X_train_: list[list[float]] = []
        self.y_train_: list[int] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "KNNClassifier":
        if not X:
            raise ValueError("Cannot fit KNNClassifier on empty dataset.")
        if self.scaled:
            self.scaler_ = StandardScaler().fit(X)
            self.X_train_ = self.scaler_.transform(X)
        else:
            self.scaler_ = None
            self.X_train_ = [[float(v) for v in row] for row in X]
        self.y_train_ = [int(lbl) for lbl in y]
        return self

    def _prepare_one(self, x: Sequence[float]) -> list[float]:
        if self.scaled and self.scaler_ is not None:
            return self.scaler_.transform_one(x)
        return [float(v) for v in x]

    def _nearest_neighbors(self, x_proc: Sequence[float]) -> list[tuple[float, int, int]]:
        k = min(self.k, len(self.X_train_))
        dists: list[tuple[float, int, int]] = []
        for idx, (row, lbl) in enumerate(zip(self.X_train_, self.y_train_)):
            d2 = _sq_dist(row, x_proc)
            dists.append((d2, idx, lbl))
        dists.sort(key=itemgetter(0))
        return dists[:k]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        probs: list[float] = []
        for row in X:
            nbrs = self._nearest_neighbors(self._prepare_one(row))
            pos = sum(1 for _, _, lbl in nbrs if lbl == 1)
            probs.append(pos / len(nbrs))
        return probs

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]

    def explain_sample(self, x: Sequence[float]) -> dict[str, Any]:
        nbrs = self._nearest_neighbors(self._prepare_one(x))
        pos = sum(1 for _, _, lbl in nbrs if lbl == 1)
        neg = len(nbrs) - pos
        p1 = pos / len(nbrs)
        return {
            "pred": 1 if p1 >= 0.5 else 0,
            "p1": round(p1, 4),
            "k": len(nbrs),
            "scaled": self.scaled,
            "votes": {"0": neg, "1": pos},
            "neighbors": [
                {
                    "train_index": idx,
                    "distance": round(math.sqrt(d2), 5),
                    "label": lbl,
                }
                for d2, idx, lbl in nbrs
            ],
        }


class GaussianNBClassifier:
    """Gaussian Naive Bayes with per-feature log-likelihood ratio explainability."""

    def __init__(self, var_smoothing: float = 1e-9, feature_names: Sequence[str] | None = None) -> None:
        self.var_smoothing = float(var_smoothing)
        self.feature_names_ = list(feature_names) if feature_names is not None else None
        self.priors_: dict[int, float] = {}
        self.means_: dict[int, list[float]] = {}
        self.vars_: dict[int, list[float]] = {}
        self.n_features_: int = 0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "GaussianNBClassifier":
        if not X:
            raise ValueError("Cannot fit GaussianNBClassifier on empty dataset.")
        n = len(X)
        d = len(X[0])
        self.n_features_ = d
        if self.feature_names_ is None:
            self.feature_names_ = [f"f{j}" for j in range(d)]

        # Overall max feature variance for numerical floor (matching standard var_smoothing)
        all_means = [sum(float(r[j]) for r in X) / n for j in range(d)]
        all_vars = [sum((float(r[j]) - all_means[j]) ** 2 for r in X) / n for j in range(d)]
        eps_floor = self.var_smoothing * max(max(all_vars), 1.0)

        for cls in (0, 1):
            rows = [X[i] for i in range(n) if int(y[i]) == cls]
            nc = len(rows)
            self.priors_[cls] = nc / n
            m_c = [sum(float(r[j]) for r in rows) / nc for j in range(d)]
            v_c = [
                (sum((float(r[j]) - m_c[j]) ** 2 for r in rows) / nc) + eps_floor
                for j in range(d)
            ]
            self.means_[cls] = m_c
            self.vars_[cls] = v_c
        return self

    @staticmethod
    def _log_gauss(x_val: float, mean: float, var: float) -> float:
        return -0.5 * (math.log(2.0 * math.pi * var) + ((x_val - mean) ** 2) / var)

    def predict_log_odds_one(self, x: Sequence[float]) -> float:
        log_p0 = math.log(max(self.priors_[0], 1e-15))
        log_p1 = math.log(max(self.priors_[1], 1e-15))
        m0, v0 = self.means_[0], self.vars_[0]
        m1, v1 = self.means_[1], self.vars_[1]
        for j in range(self.n_features_):
            xv = float(x[j])
            log_p0 += self._log_gauss(xv, m0[j], v0[j])
            log_p1 += self._log_gauss(xv, m1[j], v1[j])
        return log_p1 - log_p0

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid_safe(self.predict_log_odds_one(row)) for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        return [1 if self.predict_log_odds_one(row) >= 0.0 else 0 for row in X]

    def explain_sample(self, x: Sequence[float]) -> dict[str, Any]:
        names = self.feature_names_ or [f"f{j}" for j in range(self.n_features_)]
        prior_llr = math.log(max(self.priors_[1], 1e-15)) - math.log(max(self.priors_[0], 1e-15))
        m0, v0 = self.means_[0], self.vars_[0]
        m1, v1 = self.means_[1], self.vars_[1]
        contribs: list[dict[str, Any]] = []
        total_llr = prior_llr
        for j in range(self.n_features_):
            xv = float(x[j])
            ll0 = self._log_gauss(xv, m0[j], v0[j])
            ll1 = self._log_gauss(xv, m1[j], v1[j])
            llr = ll1 - ll0
            total_llr += llr
            contribs.append(
                {
                    "feature": names[j],
                    "value": round(xv, 4),
                    "log_likelihood_0": round(ll0, 4),
                    "log_likelihood_1": round(ll1, 4),
                    "log_likelihood_ratio": round(llr, 4),
                }
            )
        contribs.sort(key=lambda item: abs(item["log_likelihood_ratio"]), reverse=True)
        return {
            "pred": 1 if total_llr >= 0.0 else 0,
            "p1": round(_sigmoid_safe(total_llr), 4),
            "prior_log_odds": round(prior_llr, 4),
            "total_log_odds": round(total_llr, 4),
            "contributions": contribs,
        }


class MultinomialNBClassifier:
    """Multinomial Naive Bayes for tokenized text with Laplace smoothing alpha."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.vocab_: set[str] = set()
        self.priors_: dict[int, float] = {}
        self.token_counts_: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
        self.total_tokens_: dict[int, int] = {0: 0, 1: 0}

    def fit(self, docs: Sequence[Sequence[str]], y: Sequence[int]) -> "MultinomialNBClassifier":
        n = len(docs)
        if n == 0:
            raise ValueError("Cannot fit MultinomialNBClassifier on empty dataset.")
        self.vocab_ = set()
        self.token_counts_ = {0: Counter(), 1: Counter()}
        self.total_tokens_ = {0: 0, 1: 0}
        class_counts = {0: 0, 1: 0}

        for words, lbl in zip(docs, y):
            c = int(lbl)
            class_counts[c] += 1
            for w in words:
                self.vocab_.add(w)
                self.token_counts_[c][w] += 1
                self.total_tokens_[c] += 1

        self.priors_ = {c: class_counts[c] / n for c in (0, 1)}
        return self

    def _token_log_prob(self, word: str, cls: int) -> float:
        V = max(len(self.vocab_), 1)
        num = self.token_counts_[cls].get(word, 0) + self.alpha
        den = self.total_tokens_[cls] + self.alpha * V
        return math.log(num / den)

    def explain_sample(self, words: Sequence[str]) -> dict[str, Any]:
        prior_llr = math.log(max(self.priors_[1], 1e-15)) - math.log(max(self.priors_[0], 1e-15))
        total_llr = prior_llr
        token_scores: list[dict[str, Any]] = []
        for w in words:
            in_vocab = w in self.vocab_
            if in_vocab:
                lp0 = self._token_log_prob(w, 0)
                lp1 = self._token_log_prob(w, 1)
                llr = lp1 - lp0
                total_llr += llr
            else:
                lp0 = lp1 = llr = 0.0
            token_scores.append(
                {
                    "word": w,
                    "in_vocab": in_vocab,
                    "log_prob_0": round(lp0, 4),
                    "log_prob_1": round(lp1, 4),
                    "log_odds_contrib": round(llr, 4),
                }
            )
        return {
            "pred": 1 if total_llr >= 0.0 else 0,
            "p1": round(_sigmoid_safe(total_llr), 4),
            "alpha": self.alpha,
            "prior_log_odds": round(prior_llr, 4),
            "total_log_odds": round(total_llr, 4),
            "token_scores": token_scores,
        }

    def predict_proba(self, docs: Sequence[Sequence[str]]) -> list[float]:
        return [float(self.explain_sample(doc)["p1"]) for doc in docs]

    def predict(self, docs: Sequence[Sequence[str]]) -> list[int]:
        return [int(self.explain_sample(doc)["pred"]) for doc in docs]
