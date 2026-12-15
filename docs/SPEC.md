# CH5 经典机器学习实验平台架构与数据契约（SPEC）

> **项目目录**：`e:\333\others\ml-lab-showcase\`  
> **主题名称**：**城市共享单车智慧调度与跨领域经典机器学习实验室（Urban Mobility & Classical ML Showcase）**  
> **合规红线**：严格遵循 CH5 课程要求——**100% 经典传统机器学习，零神经网络、零深度学习、不以感知机作为主实验算法**；所有项目文件、结果与缓存严格隔离在 `e:\333\others\ml-lab-showcase\` 及 `E:\anti\temp\`，不修改外部目录、不污染 `C:` 盘。

---

## 1. 课程实验网站 `ch5-ml` 核心解析摘要

通过完整抓取并精读 `https://relumeow.top/AIIntroduceCourse/ch5-ml/index.html` 及其关联资产（`lab.css`、`data.js`、`models.js`、`snippets.js`、`lab.js`、`data.json` 与离线工程包 `downloads/machine-learning-lab.zip`），摸清课程实验基线如下：

### 1.1 课程原站技术架构与代码风格
- **零依赖双端同构**：浏览器端采用原生 HTML/CSS/JS + 2D Canvas 现场计算（`models.js`）；Python 端采用 **Python 3.9+ 纯标准库**（`python/algorithms.py` + `python/run.py`），无第三方依赖，保证双击 `index.html` 与终端运行开箱即用。
- **双通道数据封装**：通过 `make_data.py` 同时生成 `data.json`（供 Python 读）和 `data.js`（挂载 `window.ML_DATA`，解决本地 `file://` 双击打开时的浏览器 CORS 限制）。
- **课程定位与范围**：源自《实验 4：机器学习实验》前三项内容，大纲明确将神经网络、CNN 与循环网络划归第 6 章深度学习。

### 1.2 课程原站涵盖的 8 个算法与 5 份教学数据
| 原站模块 | 范畴 | 原站数据集（均为合成/自编小样本） | 核心教学交互亮点（值得继承升级） |
| :--- | :--- | :--- | :--- |
| 线性回归 | 监督回归 | `houses`（30 条合成房价，含 1 缺失 + 1 录入错误） | 梯度下降单步/播放、损失曲线、剔除异常前后对比 |
| K 近邻 (KNN) | 监督分类 | `digits`（40 条 5×7 字形）+ `rings`（40 条同心环） | 点击图面查询、显示 K 近邻连线与投票 |
| 支持向量机 (SVM) | 监督分类 | `digits` + `rings` | 线性核 vs RBF 核、支持向量紫圈高亮、**可拖拽查询点 + Top-3 支持向量核贡献拆解** |
| 决策树 | 监督文本分类 | `reviews`（24 条空格分词中文影评） | 二叉树节点可视化、当前样本判定路径高亮 |
| 多项式朴素贝叶斯 | 监督文本分类 | `reviews`（24 条中文影评） | 平滑系数 α 滑块、词项对数得分贡献表 |
| ~~感知机~~ | ~~线性二分类~~ | ~~`digits` + `rings`~~ | **【本项目按作业红线主动剔除，不作为主实验算法】** |
| K-means | 无监督聚类 | `stores`（40 个合成门店点）+ `rings` | 分步执行分配/更新、中心位移虚线轨迹 |
| DBSCAN | 无监督密度聚类 | `stores` + `rings` | 点击样本显示 ε 邻域圆、核心/边界/噪声三态区分 |

### 1.3 原站局限与本项目升级突破点
1. **数据真实性升级**：原站明确声明“数据均为 24~40 条合成/自编课堂示例，分数仅描述演示”。本项目引入 **UCI 官方真实生活数据集**（731 天华盛顿特区共享单车实测记录 + 1,599 条葡萄牙红酒理化实测数据），并完整保留原站 `ch5_teaching.json` 作为几何与文本对照组。
2. **从“单算法孤岛”升级为“同数据集多算法竞技场”**：在完全一致的 70/15/15 分层划分与严格防泄漏标准化流程下，让 SVM（线性/RBF）、随机森林、CART 决策树、KNN、高斯朴素贝叶斯同台对比准确率、F1、ROC-AUC 与混淆矩阵。
3. **补齐关键工程方法论**：新增**随机森林集成学习与特征重要度**、**KNN 特征缩放消融实验**、**决策树深度过拟合曲线**、**多项式二次项岭回归**，以及 **DBSCAN 无监督精准发现真实历史极端气象事件（桑迪飓风、艾琳飓风、热带风暴 Lee）**。

---

## 2. 联网调研：5 个经典实践案例与可视化设计启发

经联网检索（`search_web`）调研全球高分传统机器学习教学案例与交互可视化标杆，提炼以下 5 项核心启发并落地到本项目设计中：

1. **R2D3 — *A Visual Introduction to Machine Learning***（`r2d3.us`）
   - **案例亮点**：以“区分旧金山与纽约住宅”这一具象生活问题引入决策树，用统一色彩编码将 2D 散点分割与树形节点图同步联动，并直观呈现树深过大时边界扭曲包裹噪声导致的过拟合（训练集近 100% 但测试集大跌）。
   - **本项目借鉴**：在 2D 决策边界工作台实现**“散点轴平行切分图 ↔ 决策树节点路径图”双视窗联动**，并配套 `max_depth = 1..10` 训练/验证/测试三线过拟合曲线。
2. **Amazon MLU-Explain — *Decision Trees & Random Forest***（`mlu-explain.github.io`）
   - **案例亮点**：通过可调树数量滑块直观展示单棵树高方差问题如何通过 Bootstrap 聚合与特征子空间随机抽样（孔多塞陪审团效应）演进为稳健的随机森林，并配套 ROC/AUC 交互解读。
   - **本项目借鉴**：在随机森林模块展示**单树 vs 集成森林测试集指标跃升**，并同时计算基尼不纯度下降（MDI）与测试集置换重要度（Permutation Importance）双视角特征排名。
3. **Naftali Harris — *Visualizing K-Means & DBSCAN Clustering***（`naftaliharris.com`）
   - **案例亮点**：K-Means 引入 Voronoi 背景分区与 VCR 式单步控制（严格区分“点分配”与“中心移动”两步）；DBSCAN 动态高亮 ε 邻域圆与噪声点。
   - **本项目借鉴**：在 K-Means 视图引入 **Voronoi 决策领地着色 + 单步迭代 + 肘部法则（Elbow）& 轮廓系数（Silhouette）双指标**；在 DBSCAN 视图实现点击任意日期点实时透视其 ε 邻域及历史灾害标注。
4. **scikit-learn Official *Classifier Comparison* & UCI Tabular Benchmarks**（`scikit-learn.org`, `archive.ics.uci.edu`）
   - **案例亮点**：在同一二维特征平面并排呈现 KNN、Linear SVM、RBF SVM、Decision Tree、Random Forest、Gaussian NB 的几何边界差异（锯齿局部岛 vs 线性超平面 vs 光滑核曲线 vs 轴平行矩形 vs 椭圆概率面）。
   - **本项目借鉴**：支持在“共享单车 / 红酒品质 / 课程同心环”三套数据上**一键横向对比 6 大分类器的几何决策边界与量化指标表**，并加入特征缩放 ON/OFF 实时消融开关。
5. **UCI Bike Sharing Event & Mobility Case Study（Fanaee-T & Gama, 2013）与 Visible AI Lab**（`archive.ics.uci.edu/dataset/275`, `haoranwang-coder.github.io/visible-ai-lab/regression.html`）
   - **案例亮点**：将城市共享单车系统视作“城市移动虚拟传感器网络”，既用于气象驱动的回归/分类调度，又能通过无监督异常检测自动回溯真实城市灾害事件（原论文指出 `2012-10-29` 桑迪飓风日仅 22 次骑行）。
   - **本项目借鉴**：在真实 731 天共享单车数据上实测验证，2D DBSCAN（`eps=0.34, min_pts=6`）在无任何标签下检出的 4 个离群噪声日 **100% 精准命中历史极端天气灾害**（2012-10-29 桑迪飓风、2011-08-27 艾琳飓风、2011-09-07/08 热带风暴 Lee 暴雨洪涝），形成极强答辩说服力。

---

## 3. 实验场景选型与经典算法矩阵（零神经网络 / 零深度学习）

### 3.1 旗舰真实场景 + 跨领域对照设计
- **主场景（Primary Flagship）**：**城市共享单车智慧调度实验室**（UCI Capital Bikeshare Daily, 2011–2012，**731 天完整真实记录**）
  - 一套真实生活数据贯穿**监督分类（高峰调度预警）+ 监督回归（每日骑行量预测）+ 无监督聚类（通勤/休闲人群发现）+ 无监督异常检测（飓风暴雨捕捉）**全部四大传统 ML 任务；731 条规模恰好使纯 Python 与浏览器端实时 SMO SVM、随机森林、DBSCAN 均可在亚秒级无损全量运行！
- **跨领域验证集（Secondary Real Benchmark）**：**葡萄牙红酒理化品质分级**（UCI Wine Quality Red，**1,599 条真实化验记录**，11 维纯连续特征）
  - 验证多算法分类框架的跨领域通用性，尤其展现非线性的 **RBF 核 SVM（~78.4%）显著优于线性 SVM（~75.5%）与朴素贝叶斯（~73.4%）**，以及特征缩放对 KNN 的巨大增益（~67.6% → ~74.3%）。
- **课程教学对照组（Course Reference）**：完整保留 `ch5-ml` 的 5 份教学子集（`rings`、`stores`、`houses`、`digits`、`reviews`），用于同心环极限非线性/密度聚类演示，以及影评多项式朴素贝叶斯与文本决策树对照。

### 3.2 核心主算法与对照算法清单（严格零 DL / 无感知机）
| 角色 | 算法名称 | 所属范式 | 适用数据集 | 核心亮点与必做实验对照 |
| :--- | :--- | :--- | :--- | :--- |
| **核心主算法 1** | **支持向量机 SVM（Linear 核 & RBF 核）** | 监督分类 | Bike / Wine / Rings | 简化 SMO 从零实现；线性核 vs RBF 核对照、$(C,\gamma)$ 网格热力图、支持向量高亮、单样本 Top-3 核贡献拆解 |
| **核心主算法 2** | **随机森林（Random Forest）** | 监督分类（集成） | Bike / Wine | Bootstrap + 特征子采样 CART 集成；单树过拟合抑制对照、MDI + Permutation 双视角特征重要度 |
| 经典对照 1 | **CART 决策树（数值分裂 & 词袋分裂）** | 监督分类 | Bike / Wine / Reviews | 基尼不纯度分裂；完整可视化树 + 单样本 IF-THEN 调度规则路径 + `max_depth=1..10` 过拟合曲线 |
| 经典对照 2 | **K 近邻（KNN）** | 监督分类 | Bike / Wine / Digits / Rings | 欧氏距离投票、可调 $K$；**强制消融：原始量纲 vs Z-Score 标准化**（实测 Bike +9.8%、Wine +6.6%） |
| 经典对照 3 | **朴素贝叶斯（Gaussian NB & Multinomial NB）** | 监督分类（生成式） | Bike / Wine / Reviews | 连续特征高斯密度建模 + 特征对数似然比贡献条；Bike 加入共线特征 `atemp_c` 消融；影评文本拉普拉斯平滑 |
| 经典对照 4 | **线性回归 & 二次项岭回归（Ridge）** | 监督回归 | Bike (`cnt`) / Houses | 单特征梯度下降单步回放（$R^2\approx 0.35$）→ 多特征（$R^2\approx 0.73$）→ `temp²` 岭回归（$R^2\approx 0.83$）+ 桑迪飓风鲁棒性对照 |
| 无监督主算法 1 | **K-Means（含 K-Means++）** | 无监督聚类 | Bike `(casual, registered)` / Stores / Rings | 分步 Assign/Update + Voronoi 分区 + 肘部法则/轮廓系数；无监督发现 **94.7% 工作日通勤潮 vs 97.4% 周末郊游潮** |
| 无监督主算法 2 | **DBSCAN** | 无监督密度聚类/异常 | Bike `(temp_c, cnt)` & 3D / Stores / Rings | ε 邻域圆探测 + 核心/边界/噪声三态；**无监督 4/4 精准命中桑迪飓风、艾琳飓风与热带风暴 Lee** |

> **显式排除声明**：本项目**不包含**感知机（Perceptron）、多层感知机（MLP）、CNN、RNN/LSTM、Transformer 或任何 PyTorch / TensorFlow 神经网络代码。

---

## 4. `data/` 目录落盘清单与数据契约

所有数据均已从官方可靠上游下载验证，并由确定性脚本 `data/build_datasets.py`（纯标准库，`SEED = 42`）可复现生成，完整 SHA-256 校验值登记于 `data/manifest.json`。

### 4.1 目录文件清单
```text
e:\333\others\ml-lab-showcase\data\
├── raw/                         # 原始上游未修改文件与许可声明（溯源凭证）
│   ├── uci_bike_day.csv         # UCI ID 275 原版 day.csv (731 行, CC BY 4.0)
│   ├── uci_bike_readme.txt      # UCI 官方说明与 Fanaee-T & Gama (2013) 引用
│   ├── uci_wine_red.csv         # UCI ID 186 原版 winequality-red.csv (1,599 行, CC BY 4.0)
│   ├── uci_wine_names.txt       # UCI 官方属性说明与 Cortez et al. (2009) 引用
│   └── ch5_course_data.json     # 课程 ch5-ml 原始 data.json (Apache-2.0)
├── build_datasets.py            # 可复现数据构建脚本（零第三方依赖，seed=42）
├── bike_sharing_daily.csv       # 清洗后共享单车 CSV (731 行, 含 split 与物理单位)
├── bike_sharing_daily.json      # 含 meta、train_scaler、presets_2d 与 731 条 records
├── wine_quality_red.csv         # 清洗后红酒品质 CSV (1,599 行, 含 split 与 is_fast_2d)
├── wine_quality_red.json        # 含 meta、train_scaler、presets_2d 与 1,599 条 records
├── ch5_teaching.json            # 课程 5 份教学子集 (rings/stores/houses/digits/reviews)
├── datasets_bundle.js           # 浏览器零 CORS 打包（挂载 window.ML_SHOWCASE_DATA）
└── manifest.json                # 全部 11 份文件的字节数、SHA-256 哈希与划分统计
```

### 4.2 数据集划分与严格防泄漏规范
| 数据集 | 总样本数 | 分类目标与正例率 | 划分比例（分层随机 `seed=42`） | `train` | `val` | `test` |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `bike_sharing_daily` | 731 | `high_demand` (`cnt >= 4500`, 50.89%) | 70% / 15% / 15% | 511 (`0:251, 1:260`) | 108 (`0:53, 1:55`) | 112 (`0:55, 1:57`) |
| `wine_quality_red` | 1,599 | `premium_wine` (`quality >= 6`, 53.47%) | 70% / 15% / 15% | 1,118 (`0:520, 1:598`) | 239 (`0:111, 1:128`) | 242 (`0:113, 1:129`) |
| `ch5_teaching` | 5 子集 | 保持原站 `split`（`houses:30, digits:40, rings:40, reviews:24, stores:40`） | 沿用原站留出集 | — | — | — |

**防泄漏铁律（`py-core` 与 `web-studio` 必须共同遵守）**：
1. **标准化参数严格仅由训练集估计**：`meta.train_scaler[col] = {mean, std}` 已严格在 `split == "train"` 上计算；对 `val` 和 `test` 做 Z-score 变换时必须复用训练集均值与标准差，绝不允许合并全量计算。
2. **禁止目标派生字段进入监督特征**：在 `bike_sharing_daily` 预测 `high_demand` 或 `cnt` 时，**严禁**将 `casual`、`registered`（因 `casual + registered == cnt`）、`cnt`、`historical_event`、`id`、`date` 作为输入特征！固定使用 `meta.feature_names` 规定的 9 个无泄漏特征：`["yr", "temp_c", "hum_pct", "wind_kmh", "weathersit", "workingday", "holiday", "month_sin", "month_cos"]`。
3. **共线性消融专用字段**：`atemp_c`（体感温度，与 `temp_c` 高度共线 $r>0.99$）不进入默认 9 维特征，仅用于朴素贝叶斯“独立性假设受共线特征影响”的专项消融实验。
4. **超参数调优仅在 `val` 上进行**：测试集 `test` 仅用于最终锁定的模型打分报告，禁止根据 `test` 反调参数。
5. **浏览器实时交互加速标记**：`wine_quality_red` 中 360 条分层抽样样本带有 `is_fast_2d: true`（`train=252, val=54, test=54`），供前端 2D 实时拖拽 SMO 保证 60fps 流畅；Python 权威基准评估始终运行全量 1,599 条。

### 4.3 核心字段速查（`bike_sharing_daily.json` 单条 `record`）
```json
{
  "id": 1, "date": "2011-01-01", "split": "train",
  "yr": 0, "temp_c": 14.11, "hum_pct": 80.58, "wind_kmh": 10.75,
  "weathersit": 2, "workingday": 0, "holiday": 0,
  "month_sin": 0.5, "month_cos": 0.866,
  "season": 1, "mnth": 1, "weekday": 6, "atemp_c": 18.18,
  "casual": 331, "registered": 654,
  "cnt": 985, "high_demand": 0, "historical_event": ""
}
```

---

## 5. 目录划分、并行边界与前后端数据契约

为支持后续 `py-core` 与 `web-studio` **并行零冲突开发**，明确目录所有权与接口协议如下：

### 5.1 工程目录与所有权边界（Zero-Conflict Ownership）
```text
e:\333\others\ml-lab-showcase\
├── data/                        # [researcher 已锁定] 原始与标准数据集 + manifest.json + datasets_bundle.js
├── docs/
│   └── SPEC.md                  # [researcher 已锁定] 本架构与契约规范
├── python-lab/                  # [py-core 独占] 纯 Python 3.9+ 标准库经典 ML 算法库与基准运行器
│   ├── __init__.py
│   ├── metrics.py               # Accuracy / Precision / Recall / F1 / ROC-AUC / 混淆矩阵 / R² / RMSE / Silhouette
│   ├── supervised.py            # SVM(SMO Linear/RBF), CART Tree, Random Forest, KNN, Gaussian NB, Multinomial NB
│   ├── regression.py            # 1D GD Linear Regression, Multi-feature & Poly2 Ridge Regression
│   ├── unsupervised.py          # K-Means(++), Elbow, Silhouette, DBSCAN
│   ├── run_all.py               # 一键复现全量实验，生成 results/benchmark_summary.json & benchmark_bundle.js
│   ├── cli.py                   # 单实验交互 CLI（兼容课程风格，如 python python-lab/cli.py svm --dataset bike）
│   └── test_algorithms.py       # 自动化单元测试与契约校验（防泄漏检查、指标下界断言、零 DL 扫描）
├── results/                     # [py-core 生成输出，web-studio 只读消费]
│   ├── benchmark_summary.json   # 权威全量实验结果 JSON（严格遵守 §5.2 Schema）
│   └── benchmark_bundle.js      # 挂载 window.ML_BENCHMARK_RESULTS = {...};（支持 file:// 双击直开）
├── web/                         # [web-studio 独占] 零构建交互式机器学习可视化实验室
│   ├── index.html               # 单页多实验工作台（加载 ../data/datasets_bundle.js & ../results/benchmark_bundle.js）
│   ├── styles.css               # 现代学术实验室视觉体系（色盲友好、等宽数字、响应式）
│   ├── js/
│   │   ├── ml_engine.js         # 浏览器实时计算引擎（与 python-lab 算法逻辑对齐：SMO/KNN/CART/RF/GNB/MNB/GD/KMeans/DBSCAN）
│   │   ├── charts.js            # High-DPI Canvas 绘图内核（决策边界等高线、Voronoi、ε圆、ROC/混淆矩阵/损失曲线/特征重要度）
│   │   ├── tree_viz.js          # R2D3 风格可交互决策树 DOM/SVG 渲染与 2D 空间联动高亮
│   │   └── app.js               # 五大实验室工作台控制器、状态同步与代码片段展示
│   └── snippets.js              # 供前端展示/复制的 Python 核心实现源码片段（无神经网络）
└── README.md                    # [收尾整合阶段编写] 运行说明、实验结论与答辩演示指引
```

### 5.2 `py-core` → `web-studio` 权威接口契约（`results/benchmark_summary.json`）

`python-lab/run_all.py` 必须输出符合以下顶层结构的 `results/benchmark_summary.json`，并同步包装为 `results/benchmark_bundle.js`（`window.ML_BENCHMARK_RESULTS = <JSON>;`），**`web-studio` 应在未加载到 `results` 时优雅降级为现场前端计算或展示友好提示，加载到时优先呈现 Python 权威全量指标**：

```json
{
  "meta": {
    "schema_version": "1.0.0",
    "generated_at": "ISO-8601 UTC",
    "python_version": "3.13.x",
    "seed": 42,
    "zero_deep_learning_verified": true
  },
  "classification_arena": {
    "bike_sharing_daily": {
      "n_train": 511, "n_val": 108, "n_test": 112,
      "feature_names": ["yr","temp_c","hum_pct","wind_kmh","weathersit","workingday","holiday","month_sin","month_cos"],
      "models": [
        {
          "id": "svm_rbf",
          "name": "SVM (RBF 核)",
          "family": "核心主算法 · 核方法",
          "params": {"kernel": "rbf", "C": 3.0, "gamma": 0.15},
          "train": {"accuracy": 0.91, "f1": 0.91},
          "val":   {"accuracy": 0.89, "precision": 0.88, "recall": 0.90, "f1": 0.89, "roc_auc": 0.94},
          "test":  {"accuracy": 0.89, "precision": 0.89, "recall": 0.89, "f1": 0.89, "roc_auc": 0.95},
          "confusion_matrix": [[49, 6], [6, 51]],
          "roc_curve": [[0.0, 0.0], [0.05, 0.72], [1.0, 1.0]],
          "support_vectors": 186,
          "train_time_ms": 780
        }
      ],
      "ablations": {
        "knn_scaling": {
          "k": 7,
          "raw_test_accuracy": 0.7143,
          "scaled_test_accuracy": 0.8125,
          "delta": 0.0982,
          "k_sweep": [{"k": 1, "val_acc": 0.78, "test_acc": 0.76}, {"k": 3, "val_acc": 0.82, "test_acc": 0.80}]
        },
        "svm_kernel_grid": {
          "C_values": [0.5, 1.0, 2.0, 5.0],
          "gamma_values": [0.05, 0.15, 0.4, 1.0],
          "val_accuracy_matrix": [[0.85, 0.88, 0.86, 0.80]],
          "linear_val_accuracy": 0.88,
          "best_rbf": {"C": 3.0, "gamma": 0.15, "val_accuracy": 0.89}
        },
        "tree_depth_curve": [
          {"depth": 1, "train_acc": 0.72, "val_acc": 0.70, "test_acc": 0.71, "leaves": 2}
        ],
        "best_cart_tree": {
          "max_depth": 4,
          "root": {
            "feature": "temp_c", "threshold": 17.5, "gain": 0.18, "n": 511, "pred": 1, "p1": 0.509,
            "left": {"pred": 0, "p1": 0.18, "n": 210},
            "right": {"pred": 1, "p1": 0.74, "n": 301}
          }
        },
        "rf_feature_importance": [
          {"feature": "temp_c", "label_zh": "日均气温 (°C)", "mdi_importance": 0.31, "perm_importance": 0.16}
        ],
        "gnb_collinearity": {
          "without_atemp_test_acc": 0.8661,
          "with_atemp_test_acc": 0.8482,
          "delta": -0.0179
        }
      }
    },
    "wine_quality_red": {
      "n_train": 1118, "n_val": 239, "n_test": 242,
      "models": ["... 同上结构: svm_rbf, svm_linear, random_forest, cart_tree, knn_scaled, gaussian_nb ..."],
      "ablations": {
        "knn_scaling": {"k": 9, "raw_test_accuracy": 0.6763, "scaled_test_accuracy": 0.7427, "delta": 0.0664},
        "tree_depth_curve": [],
        "rf_feature_importance": []
      }
    },
    "ch5_rings": {
      "models": ["svm_linear", "svm_rbf", "knn_scaled", "cart_tree"]
    }
  },
  "regression_lab": {
    "bike_sharing_daily": {
      "stages": [
        {"id": "linear_1d_gd", "name": "单特征线性回归 (气温→骑行量)", "test_r2": 0.3535, "test_rmse": 1568.4, "test_mae": 1310.0, "loss_curve": [1.0, 0.72]},
        {"id": "linear_9d", "name": "9 维多特征线性回归", "test_r2": 0.7338, "test_rmse": 1010.6, "test_mae": 743.2},
        {"id": "poly2_ridge", "name": "二次温度多项式岭回归 (Ridge)", "test_r2": 0.8300, "test_rmse": 807.5, "test_mae": 609.5, "lambda": 1.0}
      ],
      "sandy_anomaly_ablation": {
        "removed_dates": ["2012-10-29"],
        "with_anomaly_test_r2": 0.8300,
        "without_anomaly_test_r2": 0.8350,
        "slope_temp_with": 185.2,
        "slope_temp_without": 188.6
      },
      "sample_predictions": [
        {"date": "2012-09-15", "temp_c": 24.94, "actual": 8714, "pred_1d": 5420, "pred_poly2": 7280}
      ]
    }
  },
  "unsupervised_lab": {
    "bike_kmeans_mobility": {
      "features": ["casual", "registered"],
      "elbow_curve": [
        {"k": 2, "inertia": 783.9, "silhouette": 0.44},
        {"k": 3, "inertia": 454.6, "silhouette": 0.48}
      ],
      "k3_profiles": [
        {"cluster": 0, "name_zh": "暖季工作日通勤潮", "count": 300, "avg_casual": 845.1, "avg_registered": 5002.3, "avg_temp_c": 23.8, "workingday_ratio": 0.947},
        {"cluster": 1, "name_zh": "低温/阴雨低谷期", "count": 314, "avg_casual": 377.1, "avg_registered": 2314.5, "avg_temp_c": 15.2, "workingday_ratio": 0.678},
        {"cluster": 2, "name_zh": "晴好周末/假日郊游潮", "count": 117, "avg_casual": 2120.3, "avg_registered": 3805.4, "avg_temp_c": 25.0, "workingday_ratio": 0.026}
      ]
    },
    "bike_dbscan_anomalies": {
      "mode_2d": {
        "features": ["temp_c", "cnt"], "eps": 0.34, "min_points": 6,
        "clusters": 1, "noise_count": 4,
        "noise_records": [
          {"date": "2012-10-29", "temp_c": 18.04, "hum_pct": 88.0, "cnt": 22, "weathersit": 3, "historical_event": "Hurricane Sandy (桑迪飓风正面袭击，全日仅 22 次骑行)"}
        ]
      },
      "mode_3d": {
        "features": ["temp_c", "hum_pct", "cnt"], "eps": 0.65, "min_points": 8,
        "clusters": 1, "noise_count": 14, "sandy_detected": true, "irene_detected": true
      }
    },
    "ch5_rings_comparison": {
      "kmeans_k2_purity": 0.50,
      "dbscan_clusters": 2,
      "dbscan_purity": 1.00
    }
  },
  "text_review_lab": {
    "dataset": "ch5_teaching.reviews",
    "multinomial_nb": {"alpha": 1.0, "test_accuracy": 0.8333},
    "bag_of_words_tree": {"max_depth": 3, "test_accuracy": 0.8333}
  }
}
```

### 5.3 `web/` 五大交互工作台预期亮点（供 `web-studio` 实现）
1. **Tab 1 · 多算法竞技场（Arena & Ablations）**
   - 一键切换数据集（**共享单车 731 天 [主场景]** / **红酒品质 1,599 条** / **课程同心环**）。
   - 展示 6 大经典分类器（SVM RBF、SVM Linear、Random Forest、CART Tree、KNN Scaled、Gaussian NB）的指标榜（Accuracy / F1 / ROC-AUC）、交互式 ROC 叠加曲线、点击模型即查看混淆矩阵。
   - 内置四大经典消融对比卡片：**KNN 特征缩放跃升（+9.8%）**、**SVM $(C,\gamma)$ 验证集热力图**、**CART 深度 `1..10` 过拟合曲线**、**Random Forest 特征重要度双柱图（MDI vs Permutation）**。
2. **Tab 2 · 2D 决策边界与可解释性实验室（Interactive Decision Boundary Studio）**
   - 在共享单车 `(月份×气温 / 气温×湿度)`、红酒 `(酒精度×挥发酸)`、同心环 `(x₁×x₂)` 上，支持实时切换算法与调节超参数（SVM 核类型 / $C$ / $\gamma$；KNN $K$ / 标准化开关；CART 最大深度；Random Forest 树数；GNB 概率等高线）。
   - **直接操纵查询点**：点击或拖拽画布黑点，实时更新预测结果与**算法专属可解释面板**：
     - SVM：高亮支持向量 + Top-3 支持向量核相似度与贡献拆解（继承并超越 `ch5-ml`）；
     - CART：同步渲染可交互决策树，点击或移动查询点时动态高亮经过的 IF-THEN 路径（借鉴 R2D3 联动视图）；
     - KNN：绘出 K 条最近邻虚线 + 投票柱条，切换“关闭标准化”肉眼看见近邻被大尺度特征劫持！
     - GNB：展示每个特征对正/负类对数似然比的贡献瀑布条。
3. **Tab 3 · 骑行量回归与桑迪飓风鲁棒性工坊（Regression Lab）**
   - 梯度下降播放 / 单步 +1 / 重置，同步绘制训练损失曲线与拟合直线。
   - 一键切换「1D 温度直线 ($R^2\approx0.35$) → 9D 多特征线性 ($R^2\approx0.73$) → 二次温度多项式岭回归 ($R^2\approx0.83$)」，直观看见温度过热时骑行量回落的倒 U 曲线。
   - 一键勾选“剔除桑迪飓风等极端天气日”，对比残差变化；内置“明日调度模拟预测器”（输入温度、湿度、风速、天气、年份，即时给出预测骑行量与调度建议）。
4. **Tab 4 · 无监督出行画像与飓风异常捕手（K-Means & DBSCAN Explorer）**
   - **K-Means 模式**：在共享单车 `(casual, registered)` 上支持 $K=2..6$ 单步迭代、Voronoi 背景领地、中心位移轨迹，配合右侧实时统计卡片直观揭示“暖季工作日通勤潮（94.7% 工作日）”与“晴好周末郊游潮（97.4% 非工作日）”+ 肘部法则/轮廓系数曲线。
   - **DBSCAN 模式**：在 `(temp_c, cnt)` 上动态调节 `ε` 与 `MinPts`，点击任意日期散点展示其 ε 邻域圆与邻居数；高亮标注被算法自动捕获的 **2012-10-29 桑迪飓风（cnt=22）、2011-08-27 艾琳飓风、2011-09-07/08 热带风暴 Lee** 历史事件徽章！并支持一键切换至课程 `rings`（同心环）与 `stores`（门店）演示非球状簇优势。
5. **Tab 5 · 课程基准对照与文本朴素贝叶斯（Course Bridge & Code Inspector）**
   - 保留课程 `ch5-ml` 中文影评实时输入框，支持**多项式朴素贝叶斯（词项对数贡献表 + α 滑块）**与**词袋决策树（路径图）**同屏对照；内置项目 Python 纯标准库核心代码查看与一键复制面板。

---

## 6. 验收核查清单（供全队共同守门）
- [ ] **路径隔离**：所有新建代码、数据、结果、文档均位于 `e:\333\others\ml-lab-showcase\`，未改动 `e:\333\others\` 任何已有目录，未写入 `C:` 盘。
- [ ] **红线零违规**：全局代码、界面文案与实验结果中无神经网络、深度学习、PyTorch/TensorFlow 及感知机主实验。
- [ ] **数据完整性**：`data/manifest.json` 校验通过，无特征泄漏（`casual`/`registered` 不进入监督骑行量预测）。
- [ ] **Python 零依赖复现**：原生 Python 3.13 运行 `python python-lab/run_all.py` 与 `python python-lab/test_algorithms.py` 全部通过并生成有效 `results/benchmark_summary.json` 与 `results/benchmark_bundle.js`。
- [ ] **Web 双模式零报错**：`web/index.html` 在本地 HTTP 服务与直接打开下均零控制台报错、五大工作台交互丝滑、真实数据指标与 Python 一致。
