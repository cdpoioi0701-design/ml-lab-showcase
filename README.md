# 城市共享单车智慧调度与跨领域经典机器学习实验室

**Urban Mobility & Classical Machine Learning Showcase (CH5)**

[![Live Demo](https://img.shields.io/badge/GitHub%20Pages-在线交互实验室-0F766E?style=flat-square&logo=github)](https://cdpoioi0701-design.github.io/ml-lab-showcase/)
[![Experiment Report](https://img.shields.io/badge/实验报告-出版级完整中文报告-1D4ED8?style=flat-square&logo=markdown)](./docs/EXPERIMENT_REPORT.md)
[![Python Stdlib](https://img.shields.io/badge/Python-3.9%2B%20纯标准库零依赖-3776AB?style=flat-square&logo=python&logoColor=white)](./python-lab/)
[![Zero-Build Web](https://img.shields.io/badge/Web-原生%20HTML%2FCSS%2FJS%20零构建-EA580C?style=flat-square&logo=javascript&logoColor=white)](./web/)
[![Tests](https://img.shields.io/badge/自动化测试-34%2F34%20全部通过-15803D?style=flat-square)](./tests/)
[![Classical ML](https://img.shields.io/badge/合规边界-100%25%20经典传统机器学习-6D28D9?style=flat-square)](./docs/SPEC.md)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-475569?style=flat-square)](./LICENSE)

> **一站式体验**：[**🚀 打开 GitHub Pages 在线交互实验室**](https://cdpoioi0701-design.github.io/ml-lab-showcase/) ｜ [**📄 阅读完整出版级实验报告**](./docs/EXPERIMENT_REPORT.md) ｜ [**📊 离线分类消融报告**](./results/report_classification_arena.html) ｜ [**🧭 架构与数据契约 SPEC**](./docs/SPEC.md)

---

## 核心亮点

- **100% 经典传统机器学习 · 零第三方依赖从零实现**：严格恪守 CH5 传统统计机器学习边界（零深度学习、零神经网络、零感知机主实验）。后端 `python-lab/` 仅依赖 Python 3.9+ 标准库从零实现 **SVM（Linear/RBF 核 Platt SMO）、随机森林、CART 决策树、词袋树、KNN、高斯/多项式朴素贝叶斯、1D 梯度下降、多特征/二次多项式岭回归、K-Means++ 与 DBSCAN**；前端 `web/js/ml_engine.js` 同构对齐，支持双击 `index.html` 本地离线零构建运行。
- **真实生活旗舰主场景 + 跨领域实测 + 课程基准对照**：以 **UCI 华盛顿特区共享单车 731 天实测记录** 贯穿“监督分类 → 监督回归 → 无监督出行画像 → 无监督极端天气捕捉”四大范式；叠加 **UCI 葡萄牙红酒理化品质 1,599 条** 验证跨领域泛化，并完整衔接课程原站 `ch5-ml` 5 份经典教学子集。
- **教科书级防数据泄漏工程与四大系统消融**：严格 70/15/15 分层划分，标准化参数仅在训练集估计，彻底剔除 `casual`/`registered` 等目标派生泄漏特征；系统验证 **KNN 特征缩放跃升（+9.82% / +5.37%）**、**SVM $(C, \gamma)$ 验证热力图**、**CART 深度 `1..10` 过拟合曲线**、**随机森林 MDI vs Permutation 双视角特征重要度**与 **GNB 共线特征衰减（-4.46%）**。
- **极具说服力的无监督物理发现**：K-Means++ 无任何标签自动分离出 **94.1% 工作日通勤潮** 与 **97.4% 非工作日郊游潮**；2D DBSCAN（`ε=0.34, MinPts=6`）检出的 4 个离群噪声日 **4/4（100%）精准命中 2012-10-29 桑迪飓风（全日仅 22 次骑行）、2011-08-27 艾琳飓风与 2011-09-07/08 热带风暴 Lee**。
- **全栈自动化验证与视觉精修闭环**：34/34 自动化测试全部通过（含数据 SHA-256 完整性、AST 零第三方库审计、Python↔JS 跨端逐样本一致性校验），并经隔离 Chrome 两轮 7 视图 + 11 场景交互探针实测验证，0 控制台/页面/请求报错。

---

## 交互实验室界面预览

| 01 · 多算法竞技场与四大定量消融 | 02 · 2D RBF SVM 边界与 Top-3 支持向量透视 |
| :---: | :---: |
| ![多算法竞技场](./docs/screenshots/01_arena_bike.png) | ![SVM 决策边界](./docs/screenshots/02_boundary_svm.png) |
| **03 · 二次温度岭回归倒 U 曲线与调度模拟器** | **04 · DBSCAN 无监督历史飓风灾害捕手 (4/4 命中)** |
| ![二次温度岭回归](./docs/screenshots/04_regression_poly2.png) | ![DBSCAN 飓风捕手](./docs/screenshots/06_dbscan_hurricanes.png) |

> 查看其余 4 张高清实拍图（R2D3 决策树联动、K-Means++ Voronoi 领地、中文影评朴素贝叶斯与 Python 离线 SVG 报告），请移步 [**完整实验报告第 5 章**](./docs/EXPERIMENT_REPORT.md#第-5-章项目运行截图全览)。

---

## 核心实测指标速览

所有指标均 100% 实测自 `python python-lab/run_all.py`（`Python 3.13.5`, `seed = 42`, `Schema v1.0.0`）：

| 实验任务与数据集 | 最优 / 关键模型 | 核心实测指标 | 关键对照与消融发现 |
| :--- | :--- | :--- | :--- |
| **共享单车高峰预警分类**（UCI 731 天 · 9 维无泄漏特征） | **SVM (RBF 核)** / **SVM (线性核)** / **随机森林** | RBF Test Acc **87.50%**（F1 `87.72%`）；Linear **ROC-AUC 0.9480**（Recall `96.49%`）；RF Val **87.96%**（Test AUC `0.9458`） | KNN Z-Score 缩放净增 **+9.82%**（`73.21% → 83.04%`）；GNB 加入共线 `atemp_c` 暴跌 **-4.46%** |
| **红酒理化品质分类**（UCI 1,599 条 · 11 维连续特征） | **随机森林 (T=40, d=10)** / **SVM (RBF 核)** | RF Test Acc **82.64%**（F1 `83.85%`, **AUC 0.8931**）；RBF SVM **76.86%**（AUC `0.8666`） | RBF 核显著优于线性核（`73.14%`）；RF 较单棵 CART 树（`73.97%`）跃升 **+8.67%**；KNN 缩放增益 **+5.37%** |
| **共享单车骑行量回归**（三阶段渐进建模） | **二次温度多项式岭回归**（$\lambda = 10.0$） | **Test $R^2 = 0.8312$** · `RMSE = 801.50` · `MAE = 602.26` | 1D 梯度下降（$R^2 = 0.3535$）→ 9D 线性（`0.7351`）→ Poly2 岭回归（`0.8312`），精准捕获 24°C 峰值与酷暑回落；大样本 + $L_2$ 对桑迪日具备强鲁棒性 |
| **无监督出行画像 & 异常捕手**（731 天全量无标签） | **K-Means++ ($K=3$)** & **DBSCAN 2D** | K-Means++ 轮廓系数 `0.4555`；DBSCAN `ε=0.34, MinPts=6` 检出 1 簇 + 4 噪声 | 无监督发现 **94.1% 工作日通勤潮** 与 **97.4% 非工作日郊游潮**；DBSCAN 噪声日 **4/4 (100%) 命中桑迪飓风、艾琳飓风与热带风暴 Lee** |
| **课程同心环 & 中文影评对照**（`ch5_teaching`） | **RBF SVM / DBSCAN** & **多项式 NB / 词袋树** | 同心环 RBF SVM & DBSCAN 均达 **100.00%**；影评 MNB & 词袋树测试集均达 **100.00% (6/6)** | 对比 Linear SVM（`70.00%`, AUC `0.56`）与 K-Means $K=2$（纯度 `52.50%`）的线性/球状假设局限 |

---

## 快速开始

### 1. 直接体验交互式可视化实验室（零构建、零安装）

- **在线访问**：直接打开 [GitHub Pages 在线演示](https://cdpoioi0701-design.github.io/ml-lab-showcase/)
- **本地双击直开**：克隆或下载本仓库后，直接用浏览器打开根目录 [`index.html`](./index.html)（或 [`web/index.html`](./web/index.html)）
- **本地静态服务（推荐）**：
  ```bash
  python -m http.server 8000
  # 浏览器访问 http://127.0.0.1:8000/
  ```

### 2. 一键复现 Python 全量基准与离线 SVG 报告（纯标准库）

```bash
# 运行全部基准实验（约 30~35s），刷新 results/benchmark_summary.json、benchmark_bundle.js 与两份离线 HTML 报告
python python-lab/run_all.py
```

### 3. 单算法交互命令行（CLI）示例

```bash
python python-lab/cli.py svm --dataset bike --kernel rbf --C 5.0 --gamma 0.15
python python-lab/cli.py rf --dataset wine --n-estimators 40 --max-depth 10
python python-lab/cli.py knn --dataset bike --k 5 --raw
python python-lab/cli.py regression --stage poly2 --lambda 10.0
python python-lab/cli.py kmeans --k 3
python python-lab/cli.py dbscan --mode 2d --eps 0.34 --min-points 6
python python-lab/cli.py nb --dataset reviews --alpha 1.0
```

### 4. 运行全量 34 项自动化测试套件（含跨端一致性与合规审计）

```bash
python -m unittest python-lab/test_algorithms.py tests/test_py_core_audit.py tests/test_cross_parity.py -v
```

---

## 仓库目录结构

```text
ml-lab-showcase/
├── index.html                           # GitHub Pages / 本地双击入口（自动跳转 web/index.html）
├── README.md                            # 仓库主页文档
├── LICENSE                              # MIT（代码）+ CC BY 4.0 / Apache-2.0（数据归属说明）
├── qa.config.json                       # 隔离 Chrome 7 视图自动化视觉验收配置
├── data/                                # 原始溯源数据、清洗构建脚本、SHA-256 清单与前端包
│   ├── raw/                             # UCI 原版 CSV/说明文档与课程 ch5_course_data.json
│   ├── build_datasets.py                # 确定性数据清洗与分层切分脚本（seed=42）
│   ├── bike_sharing_daily.{csv,json}    # 共享单车 731 天标准数据集
│   ├── wine_quality_red.{csv,json}      # 红酒理化品质 1,599 条标准数据集
│   ├── ch5_teaching.json                # 课程原站 5 份教学子集
│   ├── datasets_bundle.js               # 浏览器零 CORS 数据包（window.ML_SHOWCASE_DATA）
│   └── manifest.json                    # 全量 11 份数据文件 SHA-256 哈希与划分统计
├── python-lab/                          # Python 3.9+ 纯标准库经典机器学习核心算法库
│   ├── metrics.py                       # StandardScaler / 分类与回归指标 / 混淆矩阵 / ROC-AUC / 轮廓系数
│   ├── supervised.py                    # SMO SVM / CART / 词袋树 / 随机森林 / KNN / 高斯&多项式 NB
│   ├── regression.py                    # 1D 梯度下降 / 多特征与二次项岭回归（列主元高斯消元）
│   ├── unsupervised.py                  # K-Means++（肘部与轮廓系数）/ DBSCAN 密度聚类
│   ├── report_builder.py                # 无外链自包含 SVG 离线 HTML 报告生成器
│   ├── run_all.py                       # 一键全量基准复现入口
│   ├── cli.py                           # 单实验交互 CLI 工具
│   └── test_algorithms.py               # 核心算法单元测试（13 项）
├── results/                             # Python 权威基准产物（供 Web 只读消费与离线归档）
│   ├── benchmark_summary.json           # 权威全量实测指标 JSON（Schema v1.0.0）
│   ├── benchmark_bundle.js              # 浏览器只读结果包（window.ML_BENCHMARK_RESULTS）
│   ├── report_classification_arena.html # 离线分类竞技场与消融报告（纯内联 SVG）
│   └── report_mobility_regression_clustering.html # 离线回归与聚类报告（纯内联 SVG）
├── web/                                 # 零构建交互式机器学习可视化工作台
│   ├── index.html                       # 五大交互工作台主页面
│   ├── styles.css                       # 学术编辑风响应式样式体系
│   ├── snippets.js                      # 可一键复制的 Python 核心实现源码片段
│   └── js/                              # 浏览器端同构 ML 引擎、High-DPI Canvas 绘图、R2D3 树与控制器
├── tests/                               # 独立审计与 Python↔JS 跨端一致性测试（21 项）
│   ├── test_py_core_audit.py            # 数据完整性、AST 零第三方依赖与契约审计（10 项）
│   └── test_cross_parity.py             # Node.js 跨端数值一致、降级路径与合规红线校验（11 项）
└── docs/                                # 架构契约、出版级实验报告与高清实拍截图
    ├── SPEC.md                          # 架构设计、调研总结与前后端接口契约
    ├── EXPERIMENT_REPORT.md             # 完整出版级中文课程实验报告
    └── screenshots/                     # 8 张高清实拍图（01 ~ 08）
```

---

## 数据来源与许可说明

- **项目源码与实验文档**：采用 [MIT License](./LICENSE) 开源。
- **UCI Bike Sharing Dataset (ID 275)**：来源于 Fanaee-T, H., & Gama, J. (2013), *Progress in Artificial Intelligence*, 2(2–3), 113–127，遵循 **CC BY 4.0** 许可。
- **UCI Wine Quality Red Dataset (ID 186)**：来源于 Cortez, P. et al. (2009), *Decision Support Systems*, 47(4), 547–553，遵循 **CC BY 4.0** 许可。
- **课程教学对照子集（`ch5_teaching.json`）**：源自课程 `ch5-ml` 公开教学参考包，遵循 **Apache-2.0** 许可。
