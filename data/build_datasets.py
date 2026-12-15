"""Build standardized, reproducible datasets for ml-lab-showcase from official raw files.

Zero third-party dependencies (Python 3.9+ stdlib only).
Run from project root:
    python data/build_datasets.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
SEED = 42

BIKE_EVENTS = {
    "2012-10-29": "Hurricane Sandy (桑迪飓风正面袭击，全日仅 22 次骑行)",
    "2012-10-30": "Hurricane Sandy Aftermath (桑迪飓风次日恢复期)",
    "2011-08-27": "Hurricane Irene (艾琳飓风过境华盛顿特区)",
    "2011-09-07": "Tropical Storm Lee (热带风暴李引发强降雨与山洪预警)",
    "2011-09-08": "Tropical Storm Lee (热带风暴李持续暴雨)",
    "2011-01-26": "2011 North American Blizzard (北美暴雪与雷暴雪)",
    "2011-01-27": "2011 Blizzard Aftermath (暴雪后积雪封路)",
    "2012-12-26": "Post-Christmas Winter Storm (圣诞节后冬季风暴)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_split(records: list[dict], target_key: str, seed: int = SEED) -> None:
    """Assign deterministic 70% train / 15% val / 15% test splits in-place."""
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = {}
    for rec in records:
        by_class.setdefault(int(rec[target_key]), []).append(rec)
    for cls in sorted(by_class):
        group = by_class[cls][:]
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        for i, rec in enumerate(group):
            if i < n_train:
                rec["split"] = "train"
            elif i < n_train + n_val:
                rec["split"] = "val"
            else:
                rec["split"] = "test"


def compute_train_scaler(records: list[dict], feature_names: list[str]) -> dict[str, dict[str, float]]:
    """Compute Z-score mean & population std strictly on split == 'train'."""
    train_rows = [r for r in records if r["split"] == "train"]
    n = len(train_rows)
    scaler: dict[str, dict[str, float]] = {}
    for col in feature_names:
        vals = [float(r[col]) for r in train_rows]
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        std = math.sqrt(var) if var > 1e-12 else 1.0
        scaler[col] = {"mean": round(mean, 6), "std": round(std, 6)}
    return scaler


def build_bike_sharing() -> dict:
    raw_path = RAW_DIR / "uci_bike_day.csv"
    with raw_path.open("r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    feature_names = [
        "yr",
        "temp_c",
        "hum_pct",
        "wind_kmh",
        "weathersit",
        "workingday",
        "holiday",
        "month_sin",
        "month_cos",
    ]
    feature_labels_zh = {
        "yr": "运营年份 (0=2011, 1=2012)",
        "temp_c": "日均气温 (°C)",
        "hum_pct": "相对湿度 (%)",
        "wind_kmh": "风速 (km/h)",
        "weathersit": "天气等级 (1晴/2阴雾/3雨雪)",
        "workingday": "是否工作日 (0/1)",
        "holiday": "是否法定节假日 (0/1)",
        "month_sin": "月份周期正弦 (sin)",
        "month_cos": "月份周期余弦 (cos)",
    }

    records: list[dict] = []
    for r in raw_rows:
        mnth = int(r["mnth"])
        cnt = int(r["cnt"])
        dteday = r["dteday"]
        rec = {
            "id": int(r["instant"]),
            "date": dteday,
            "split": "",
            # 9 leak-free supervised features
            "yr": int(r["yr"]),
            "temp_c": round(float(r["temp"]) * 41.0, 2),
            "hum_pct": round(float(r["hum"]) * 100.0, 2),
            "wind_kmh": round(float(r["windspeed"]) * 67.0, 2),
            "weathersit": int(r["weathersit"]),
            "workingday": int(r["workingday"]),
            "holiday": int(r["holiday"]),
            "month_sin": round(math.sin(2.0 * math.pi * mnth / 12.0), 4),
            "month_cos": round(math.cos(2.0 * math.pi * mnth / 12.0), 4),
            # Additional physical / behavioral columns (NOT used as supervised cnt inputs)
            "season": int(r["season"]),
            "mnth": mnth,
            "weekday": int(r["weekday"]),
            "atemp_c": round(float(r["atemp"]) * 50.0, 2),
            "casual": int(r["casual"]),
            "registered": int(r["registered"]),
            # Supervised targets
            "cnt": cnt,
            "high_demand": 1 if cnt >= 4500 else 0,
            # Post-hoc historical weather event annotation (never fed to models)
            "historical_event": BIKE_EVENTS.get(dteday, ""),
        }
        records.append(rec)

    stratified_split(records, "high_demand", SEED)
    scaler = compute_train_scaler(records, feature_names)

    csv_cols = [
        "id", "date", "split",
        *feature_names,
        "season", "mnth", "weekday", "atemp_c", "casual", "registered",
        "cnt", "high_demand", "historical_event",
    ]
    csv_out = ROOT / "bike_sharing_daily.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        writer.writerows(records)

    split_counts = dict(Counter(r["split"] for r in records))
    class_counts = {
        sp: dict(Counter(r["high_demand"] for r in records if r["split"] == sp))
        for sp in ("train", "val", "test")
    }

    payload = {
        "meta": {
            "id": "bike_sharing_daily",
            "title": "城市共享单车每日调度数据集 (UCI Capital Bikeshare 2011–2012)",
            "source_url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
            "license": "CC BY 4.0 (UCI Machine Learning Repository)",
            "citation": "Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence, 2(2-3), 113-127.",
            "n_samples": len(records),
            "seed": SEED,
            "split_ratio": "70/15/15 stratified on high_demand",
            "split_counts": split_counts,
            "class_counts": class_counts,
            "classification_target": "high_demand",
            "classification_rule": "cnt >= 4500 (高峰调度预警日=1, 常态运维日=0)",
            "regression_target": "cnt",
            "feature_names": feature_names,
            "feature_labels_zh": feature_labels_zh,
            "leakage_excluded": ["casual", "registered", "cnt", "historical_event", "id", "date"],
            "collinearity_ablation_feature": "atemp_c",
            "train_scaler": scaler,
            "presets_2d": [
                {"id": "mnth_temp", "x": "mnth", "y": "temp_c", "task": "classification", "label": "月份 × 气温 (°C) → 高峰调度分类"},
                {"id": "temp_hum", "x": "temp_c", "y": "hum_pct", "task": "classification", "label": "气温 (°C) × 湿度 (%) → 舒适骑行带分类"},
                {"id": "temp_cnt", "x": "temp_c", "y": "cnt", "task": "regression_dbscan", "label": "气温 (°C) × 骑行量 → 回归与极端天气 DBSCAN 检测"},
                {"id": "casual_registered", "x": "casual", "y": "registered", "task": "clustering", "label": "休闲骑行 × 通勤会员 → K-Means 出行人群画像"},
            ],
        },
        "records": records,
    }
    json_out = ROOT / "bike_sharing_daily.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def build_wine_quality_red() -> dict:
    raw_path = RAW_DIR / "uci_wine_red.csv"
    with raw_path.open("r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f, delimiter=";"))

    col_map = [
        ("fixed acidity", "fixed_acidity", "固定酸度 (g/dm³)"),
        ("volatile acidity", "volatile_acidity", "挥发性酸度 (g/dm³)"),
        ("citric acid", "citric_acid", "柠檬酸 (g/dm³)"),
        ("residual sugar", "residual_sugar", "残糖 (g/dm³)"),
        ("chlorides", "chlorides", "氯化物 (g/dm³)"),
        ("free sulfur dioxide", "free_sulfur_dioxide", "游离二氧化硫 (mg/dm³)"),
        ("total sulfur dioxide", "total_sulfur_dioxide", "总二氧化硫 (mg/dm³)"),
        ("density", "density", "密度 (g/cm³)"),
        ("pH", "ph", "pH 值"),
        ("sulphates", "sulphates", "硫酸盐 (g/dm³)"),
        ("alcohol", "alcohol", "酒精度 (% vol)"),
    ]
    feature_names = [dst for _, dst, _ in col_map]
    feature_labels_zh = {dst: zh for _, dst, zh in col_map}

    records: list[dict] = []
    for idx, r in enumerate(raw_rows, start=1):
        quality = int(r["quality"])
        rec: dict = {"id": idx, "split": "", "is_fast_2d": False}
        for src, dst, _ in col_map:
            rec[dst] = round(float(r[src]), 5)
        rec["quality"] = quality
        rec["premium_wine"] = 1 if quality >= 6 else 0
        records.append(rec)

    stratified_split(records, "premium_wine", SEED)

    # Mark a deterministic stratified 360-row fast interactive subset for responsive live browser 2D SMO
    rng_fast = random.Random(SEED + 100)
    quotas = {("train", 0): 117, ("train", 1): 135, ("val", 0): 25, ("val", 1): 29, ("test", 0): 25, ("test", 1): 29}
    for (sp, cls), quota in quotas.items():
        pool = [r for r in records if r["split"] == sp and r["premium_wine"] == cls]
        rng_fast.shuffle(pool)
        for r in pool[:quota]:
            r["is_fast_2d"] = True

    scaler = compute_train_scaler(records, feature_names)

    csv_cols = ["id", "split", "is_fast_2d", *feature_names, "quality", "premium_wine"]
    csv_out = ROOT / "wine_quality_red.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        writer.writerows(records)

    split_counts = dict(Counter(r["split"] for r in records))
    class_counts = {
        sp: dict(Counter(r["premium_wine"] for r in records if r["split"] == sp))
        for sp in ("train", "val", "test")
    }

    payload = {
        "meta": {
            "id": "wine_quality_red",
            "title": "葡萄牙红酒理化品质分级数据集 (UCI Wine Quality Red)",
            "source_url": "https://archive.ics.uci.edu/dataset/186/wine+quality",
            "license": "CC BY 4.0 (UCI Machine Learning Repository)",
            "citation": "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547-553.",
            "n_samples": len(records),
            "fast_2d_samples": sum(1 for r in records if r["is_fast_2d"]),
            "seed": SEED,
            "split_ratio": "70/15/15 stratified on premium_wine",
            "split_counts": split_counts,
            "class_counts": class_counts,
            "classification_target": "premium_wine",
            "classification_rule": "quality >= 6 (优质红酒=1, 普通餐酒=0)",
            "regression_target": "quality",
            "feature_names": feature_names,
            "feature_labels_zh": feature_labels_zh,
            "train_scaler": scaler,
            "presets_2d": [
                {"id": "alcohol_va", "x": "alcohol", "y": "volatile_acidity", "task": "classification", "label": "酒精度 × 挥发性酸度 → 品质分级边界"},
                {"id": "alcohol_sulphates", "x": "alcohol", "y": "sulphates", "task": "classification", "label": "酒精度 × 硫酸盐 → 非线性核边界"},
            ],
        },
        "records": records,
    }
    json_out = ROOT / "wine_quality_red.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def build_ch5_teaching() -> dict:
    raw_path = RAW_DIR / "ch5_course_data.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    payload = {
        "meta": {
            "id": "ch5_teaching",
            "title": "课程 ch5-ml 经典教学对照组数据集",
            "source_url": "https://relumeow.top/AIIntroduceCourse/ch5-ml/data.json",
            "license": "Course educational reference (Apache-2.0 in machine-learning-lab.zip)",
            "note": "完整保留课程网站 5 份教学子集（同心环/门店/合成房价/数字字形/中文影评），用于与真实数据集做几何对照与文本朴素贝叶斯对照；感知机不作为主实验算法。",
            "subsets": {k: len(v) for k, v in raw.items()},
        },
        "datasets": raw,
    }
    out = ROOT / "ch5_teaching.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    bike = build_bike_sharing()
    wine = build_wine_quality_red()
    ch5 = build_ch5_teaching()

    # Create zero-CORS browser bundle for direct file:// opening as well as http://
    bundle = {
        "bike_sharing_daily": bike,
        "wine_quality_red": wine,
        "ch5_teaching": ch5,
    }
    bundle_path = ROOT / "datasets_bundle.js"
    bundle_path.write_text(
        "/* Auto-generated by data/build_datasets.py for file:// & http:// dual compatibility */\n"
        "window.ML_SHOWCASE_DATA = "
        + json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )

    files_to_hash = [
        "raw/uci_bike_day.csv",
        "raw/uci_bike_readme.txt",
        "raw/uci_wine_red.csv",
        "raw/uci_wine_names.txt",
        "raw/ch5_course_data.json",
        "bike_sharing_daily.csv",
        "bike_sharing_daily.json",
        "wine_quality_red.csv",
        "wine_quality_red.json",
        "ch5_teaching.json",
        "datasets_bundle.js",
    ]
    manifest = {
        "schema_version": "1.0.0",
        "seed": SEED,
        "generator": "data/build_datasets.py",
        "datasets": {
            "bike_sharing_daily": bike["meta"],
            "wine_quality_red": wine["meta"],
            "ch5_teaching": ch5["meta"],
        },
        "files": {
            rel: {
                "bytes": (ROOT / rel).stat().st_size,
                "sha256": sha256_file(ROOT / rel),
            }
            for rel in files_to_hash
        },
    }
    manifest_path = ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Built all datasets successfully:")
    for rel, info in manifest["files"].items():
        print(f"  {rel:30s} {info['bytes']:>8d} bytes  sha256={info['sha256'][:12]}...")


if __name__ == "__main__":
    main()
