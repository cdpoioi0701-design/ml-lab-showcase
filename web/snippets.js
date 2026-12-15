/*
 * Python 3.9+ Pure Standard Library Reference Snippets (100% Classical ML)
 * Displayed in Tab 5 (Course Bridge & Code Inspector).
 */
window.ML_CODE_SNIPPETS = [
  {
    id: 'svm_smo',
    title: 'SVM (SMO 核方法)',
    badge: '核心主算法 · O(n²) 核矩阵缓存',
    formula: 'f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b,   K_RBF(x, z) = exp(-γ ‖x - z‖²)',
    note: '基于 Platt 简化 SMO 迭代求解对偶问题；支持线性核与 RBF 高斯核，并可按 |αᵢ yᵢ K(xᵢ, x*)| 拆解单样本 Top-3 支持向量贡献。',
    code: `import math, random

class SimplifiedSVM:
    """纯标准库 SMO 支持向量机 (Linear / RBF 核)"""
    def __init__(self, kernel="rbf", C=3.0, gamma=0.15, max_passes=15, seed=42):
        self.kernel, self.C, self.gamma = kernel, C, gamma
        self.max_passes, self.seed = max_passes, seed

    def _k(self, a, b):
        if self.kernel == "linear":
            return sum(x * y for x, y in zip(a, b))
        return math.exp(-self.gamma * sum((x - y) ** 2 for x, y in zip(a, b)))

    def fit(self, X, y_bin):
        n = len(X)
        y = [1 if v else -1 for v in y_bin]
        K = [[self._k(X[i], X[j]) for j in range(n)] for i in range(n)]
        alpha, b, rng = [0.0] * n, 0.0, random.Random(self.seed)
        passes = 0
        while passes < self.max_passes:
            changed = 0
            for i in range(n):
                Ei = sum(alpha[k] * y[k] * K[k][i] for k in range(n)) + b - y[i]
                if (y[i] * Ei < -1e-3 and alpha[i] < self.C) or (y[i] * Ei > 1e-3 and alpha[i] > 0):
                    j = rng.randrange(n - 1)
                    if j >= i: j += 1
                    Ej = sum(alpha[k] * y[k] * K[k][j] for k in range(n)) + b - y[j]
                    ai, aj = alpha[i], alpha[j]
                    L, H = (max(0.0, aj - ai), min(self.C, self.C + aj - ai)) if y[i] != y[j] \\
                           else (max(0.0, ai + aj - self.C), min(self.C, ai + aj))
                    if L >= H: continue
                    eta = 2.0 * K[i][j] - K[i][i] - K[j][j]
                    if eta >= 0: continue
                    aj_new = min(H, max(L, aj - y[j] * (Ei - Ej) / eta))
                    if abs(aj_new - aj) < 1e-5: continue
                    ai_new = ai + y[i] * y[j] * (aj - aj_new)
                    b1 = b - Ei - y[i] * (ai_new - ai) * K[i][i] - y[j] * (aj_new - aj) * K[i][j]
                    b2 = b - Ej - y[i] * (ai_new - ai) * K[i][j] - y[j] * (aj_new - aj) * K[j][j]
                    b = b1 if 0 < ai_new < self.C else (b2 if 0 < aj_new < self.C else 0.5 * (b1 + b2))
                    alpha[i], alpha[j] = ai_new, aj_new
                    changed += 1
            passes = 0 if changed else passes + 1
        self.sv = [(alpha[i], y[i], X[i]) for i in range(n) if alpha[i] > 1e-4]
        self.b = b
        return self

    def decision_score(self, x):
        return sum(a * y * self._k(sv_x, x) for a, y, sv_x in self.sv) + self.b`
  },
  {
    id: 'cart_tree',
    title: 'CART 决策树',
    badge: '基尼不纯度 · 可解释规则路径',
    formula: 'Gini(D) = 1 - p₀² - p₁²,   ΔGini = Gini(D) - (n_L/n)Gini(D_L) - (n_R/n)Gini(D_R)',
    note: '遍历排序后的连续特征中点阈值寻找最大基尼增益；天然输出可读 IF-THEN 城市单车调度规则，通过 max_depth 抑制过拟合。',
    code: `def gini_impurity(c0, c1):
    n = c0 + c1
    if n == 0:
        return 0.0
    return 1.0 - (c0 / n) ** 2 - (c1 / n) ** 2

def build_cart(X, y, idx, depth=0, max_depth=4, min_leaf=2):
    n = len(idx)
    c1 = sum(y[i] for i in idx)
    c0 = n - c1
    parent_gini = gini_impurity(c0, c1)
    node = {"n": n, "p1": c1 / n, "pred": int(c1 >= c0), "gini": parent_gini}
    if depth >= max_depth or c0 == 0 or c1 == 0 or n < 2 * min_leaf:
        return node

    best_gain, best_f, best_thr = 1e-7, -1, 0.0
    for f in range(len(X[0])):
        order = sorted(idx, key=lambda i: X[i][f])
        l0 = l1 = 0
        r0, r1 = c0, c1
        for k in range(n - 1):
            if y[order[k]]: l1 += 1; r1 -= 1
            else:           l0 += 1; r0 -= 1
            ln, rn = k + 1, n - k - 1
            if ln < min_leaf or rn < min_leaf: continue
            v0, v1 = X[order[k]][f], X[order[k + 1]][f]
            if v1 <= v0: continue
            gain = parent_gini - (ln / n) * gini_impurity(l0, l1) - (rn / n) * gini_impurity(r0, r1)
            if gain > best_gain:
                best_gain, best_f, best_thr = gain, f, 0.5 * (v0 + v1)

    if best_f < 0:
        return node
    left_i = [i for i in idx if X[i][best_f] <= best_thr]
    right_i = [i for i in idx if X[i][best_f] > best_thr]
    node.update({
        "feature": best_f, "threshold": best_thr, "gain": best_gain,
        "left": build_cart(X, y, left_i, depth + 1, max_depth, min_leaf),
        "right": build_cart(X, y, right_i, depth + 1, max_depth, min_leaf),
    })
    return node`
  },
  {
    id: 'random_forest',
    title: '随机森林 (Random Forest)',
    badge: '核心主算法 · Bagging + 特征子空间',
    formula: 'P_RF(y=1|x) = (1 / T) Σ P_t(y=1|x),   m_try = ⌊√d⌋',
    note: '通过对训练集有放回抽样（Bootstrap）并在每个分裂节点随机抽取 √d 个候选特征，显著降低单棵决策树的方差，并支持 MDI 与测试集置换重要度评估。',
    code: `import math, random

class RandomForest:
    """Bootstrap 采样 + √d 随机特征子空间 CART 集成"""
    def __init__(self, n_trees=40, max_depth=6, seed=42):
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed
        self.trees = []

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        m_try = max(1, int(math.sqrt(d)))
        rng = random.Random(self.seed)
        self.trees = []
        for t in range(self.n_trees):
            boot_idx = [rng.randrange(n) for _ in range(n)]
            Xb = [X[i] for i in boot_idx]
            yb = [y[i] for i in boot_idx]
            tree = CARTTree(max_depth=self.max_depth, max_features=m_try, seed=self.seed + t)
            tree.fit(Xb, yb)
            self.trees.append(tree)
        return self

    def predict_proba(self, x):
        return sum(t.predict_proba(x) for t in self.trees) / len(self.trees)

    def permutation_importance(self, X_test, y_test, seed=42):
        rng = random.Random(seed)
        base = sum(int(self.predict_proba(x) >= 0.5) == yt for x, yt in zip(X_test, y_test)) / len(y_test)
        drops = []
        for j in range(len(X_test[0])):
            col = [row[j] for row in X_test]
            rng.shuffle(col)
            Xp = [row[:j] + [col[i]] + row[j+1:] for i, row in enumerate(X_test)]
            acc = sum(int(self.predict_proba(x) >= 0.5) == yt for x, yt in zip(Xp, y_test)) / len(y_test)
            drops.append(max(0.0, base - acc))
        return drops`
  },
  {
    id: 'knn_scaling',
    title: 'KNN 与防泄漏标准化',
    badge: '消融核心 · 共享单车 +9.8% 跃升',
    formula: 'z_j = (x_j - μ_train,j) / σ_train,j,   d(x, x\') = √Σ(z_j - z\'_j)²',
    note: '湿度 (0~100) 与年份 (0/1) 量纲悬殊两个数量级；标准化参数严格仅从训练集估计，消除大尺度特征对欧氏距离的劫持。',
    code: `import math

def fit_train_scaler(X_train):
    """严格仅使用训练集估计均值与标准差，杜绝验证/测试集泄漏"""
    n, d = len(X_train), len(X_train[0])
    means = [sum(r[j] for r in X_train) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((r[j] - means[j]) ** 2 for r in X_train) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return means, stds

def knn_predict(X_train, y_train, x_query, k=7, scaler=None):
    def norm(v):
        if not scaler:
            return v
        m, s = scaler
        return [(v[j] - m[j]) / s[j] for j in range(len(v))]

    q = norm(x_query)
    dists = sorted(
        (math.dist(norm(row), q), lbl)
        for row, lbl in zip(X_train, y_train)
    )[:k]
    votes_pos = sum(lbl for _, lbl in dists)
    return 1 if votes_pos >= k / 2 else 0, votes_pos / k`
  },
  {
    id: 'naive_bayes',
    title: '朴素贝叶斯 (高斯 & 文本多项式)',
    badge: '生成式概率 · 对数似然贡献',
    formula: 'log P(y=1|x)/P(y=0|x) = log(π₁/π₀) + Σ log[P(x_j|y=1) / P(x_j|y=0)]',
    note: '连续特征采用高斯密度估计；中文影评文本采用多项式模型配合拉普拉斯平滑 α，避免未登录词导致零概率坍缩。',
    code: `import math

class MultinomialNBReview:
    """课程中文影评多项式朴素贝叶斯 (拉普拉斯平滑 alpha)"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, train_docs):
        self.vocab = sorted({w for d in train_docs for w in d["words"]})
        self.counts = {"pos": {}, "neg": {}}
        self.totals = {"pos": 0, "neg": 0}
        self.docs = {"pos": 0, "neg": 0}
        for d in train_docs:
            c = d["label"]
            self.docs[c] += 1
            for w in d["words"]:
                self.counts[c][w] = self.counts[c].get(w, 0) + 1
                self.totals[c] += 1
        return self

    def predict_explain(self, words):
        V, a = len(self.vocab), self.alpha
        n_docs = self.docs["pos"] + self.docs["neg"]
        s_pos = math.log(self.docs["pos"] / n_docs)
        s_neg = math.log(self.docs["neg"] / n_docs)
        word_llr = []
        for w in words:
            lp_pos = math.log((self.counts["pos"].get(w, 0) + a) / (self.totals["pos"] + a * V))
            lp_neg = math.log((self.counts["neg"].get(w, 0) + a) / (self.totals["neg"] + a * V))
            s_pos += lp_pos
            s_neg += lp_neg
            word_llr.append((w, lp_pos - lp_neg))
        return ("pos" if s_pos >= s_neg else "neg"), s_pos - s_neg, word_llr`
  },
  {
    id: 'poly2_ridge',
    title: '二次温度多项式岭回归 (Ridge)',
    badge: 'R²: 0.35 → 0.73 → 0.83',
    formula: 'w* = (XᵀX + λI)⁻¹ Xᵀy,   φ(x) = [1, z₁..z₉, z_temp²]',
    note: '引入二次气温项 z_temp² 刻画“温暖促进骑行、酷暑抑制骑行”的倒 U 物理规律；通过 L2 岭正则化与高斯消元稳定求解闭式最优权重。',
    code: `def fit_poly2_ridge(X_train_z, y_train, temp_col_idx=1, lam=1.0):
    """在 9 维标准化特征基础上扩展二次温度项 z_temp² 并求解岭回归正则方程"""
    Phi = [[1.0] + row + [row[temp_col_idx] ** 2] for row in X_train_z]
    p = len(Phi[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for row, yi in zip(Phi, y_train):
        for i in range(p):
            b[i] += row[i] * yi
            for j in range(p):
                A[i][j] += row[i] * row[j]
    for i in range(1, p):        # 不惩罚截距项 w0
        A[i][i] += lam
    return gaussian_elimination(A, b)  # 纯 Python 列主元高斯消元`
  },
  {
    id: 'kmeans_pp',
    title: 'K-Means++ 聚类与轮廓系数',
    badge: '无监督发现 94.7% 通勤 vs 97.4% 郊游',
    formula: 'P(x_i) ∝ D(x_i)²,   s(i) = (b(i) - a(i)) / max(a(i), b(i))',
    note: '按距离平方概率分布采样初始质心避免糟糕局部最优；交替执行 Assign（点分配）与 Update（中心更新），无标签分离出工作日通勤潮与周末郊游潮。',
    code: `import math, random

def kmeans_pp_init(pts, k, seed=42):
    rng = random.Random(seed)
    centers = [pts[rng.randrange(len(pts))][:]]
    for _ in range(1, k):
        d2 = [min(sum((p[j] - c[j]) ** 2 for j in range(len(p))) for c in centers) for p in pts]
        target = rng.random() * sum(d2)
        acc = 0.0
        for p, dist_sq in zip(pts, d2):
            acc += dist_sq
            if acc >= target:
                centers.append(p[:])
                break
    return centers

def kmeans_step(pts, centers):
    # 1. Assign: 将每个样本分配给最近质心
    labels = [min(range(len(centers)), key=lambda c: math.dist(p, centers[c])) for p in pts]
    # 2. Update: 重新计算各簇质心均值
    new_centers = []
    for c in range(len(centers)):
        members = [p for p, lbl in zip(pts, labels) if lbl == c]
        new_centers.append([sum(m[j] for m in members) / len(members) for j in range(len(pts[0]))] if members else centers[c])
    return labels, new_centers`
  },
  {
    id: 'dbscan',
    title: 'DBSCAN 密度聚类与飓风异常捕手',
    badge: '4/4 精准命中桑迪/艾琳/Lee 灾害',
    formula: 'Core(p) ⇔ |N_ε(p)| ≥ MinPts,   Noise(p) ⇔ 不可密度可达',
    note: '在标准化 (气温, 骑行量) 平面以 ε=0.34, MinPts=6 无监督扫描密度连通域，4 个离群噪声日 100% 对应真实历史飓风与热带风暴。',
    code: `import math

def run_dbscan(pts_scaled, eps=0.34, min_pts=6):
    n = len(pts_scaled)
    neighbors = [[j for j in range(n) if math.dist(pts_scaled[i], pts_scaled[j]) <= eps] for i in range(n)]
    labels = [-2] * n  # -2: 未访问, -1: 噪声异常, >=0: 簇编号
    cid = 0
    for i in range(n):
        if labels[i] != -2:
            continue
        if len(neighbors[i]) < min_pts:
            labels[i] = -1
            continue
        labels[i] = cid
        queue = list(neighbors[i])
        head = 0
        while head < len(queue):
            j = queue[head]; head += 1
            if labels[j] == -1:
                labels[j] = cid
            if labels[j] != -2:
                continue
            labels[j] = cid
            if len(neighbors[j]) >= min_pts:
                queue.extend(neighbors[j])
        cid += 1
    return labels`
  }
];
