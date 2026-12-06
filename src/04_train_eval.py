"""
04_train_eval.py - Huấn luyện & đánh giá mô hình bằng Spark MLlib.

Thiết kế thực nghiệm (đảm bảo tính khoa học):
  * Chia dữ liệu theo strat_fold do tác giả PTB-XL cung cấp: fold 1-8 train, fold 9 validation,
    fold 10 test. Các fold đã được chia theo BỆNH NHÂN (một bệnh nhân không nằm ở 2 fold)
    -> không rò rỉ thông tin bệnh nhân giữa train và test.
  * Mọi bước "học từ dữ liệu" (điền khuyết bằng trung vị, chuẩn hoá) chỉ fit trên fold 1-8.
  * Siêu tham số và ngưỡng quyết định được chọn trên fold 9. Fold 10 chỉ dùng MỘT lần cuối.
  * Mất cân bằng lớp: trọng số lớp tính trên tập train (weightCol).
  * Khoảng tin cậy 95%: bootstrap theo cụm bệnh nhân (lấy mẫu lại bệnh nhân, 1000 lần).
  * So sánh mô hình: bootstrap ghép cặp (paired) cho hiệu AUC.
  * Mốc so sánh: (a) mô hình chỉ dùng tuổi + giới tính, (b) bộ phân loại ngẫu nhiên (AUC = 0,5).

Bài toán:
  A. Nhị phân: Bình thường (chỉ NORM) vs Bất thường (có MI/STTC/CD/HYP).
  B. Đa nhãn 5 siêu lớp (NORM, MI, STTC, CD, HYP): mỗi lớp một bộ phân loại nhị phân
     (one-vs-rest), đánh giá AUC từng lớp và macro-AUC như benchmark của Strodthoff et al. (2021).

Chạy: python src/04_train_eval.py            (lưới siêu tham số đầy đủ)
      python src/04_train_eval.py --quick    (lưới nhỏ, để chạy thử)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.ml import Pipeline, PipelineModel  # noqa: E402
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,  # noqa: E402
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator  # noqa: E402
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler  # noqa: E402
from pyspark.ml.functions import vector_to_array  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEAT_PARQUET, FEATURE_NAMES, MODEL_DIR, OUT_DIR, SEED,  # noqa: E402
                    SUPERCLASSES, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, get_spark)

RES = OUT_DIR / "results"
N_BOOT = 1000
ALL_FEATS = FEATURE_NAMES + ["age", "sex"]
META_FEATS = ["age", "sex"]


# =============================================================================
# Đánh giá
# =============================================================================
def threshold_max_f1(y, p):
    """Ngưỡng làm F1 lớn nhất (chọn trên VALIDATION)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))])


def point_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else np.nan
    return {
        "AUC_ROC": roc_auc_score(y, p), "AUC_PR": average_precision_score(y, p),
        "Accuracy": (tp + tn) / len(y), "Balanced_Acc": (sens + spec) / 2,
        "Precision": prec, "Sensitivity": sens, "Specificity": spec, "F1": f1,
    }


def patient_bootstrap_indices(groups, n_boot=N_BOOT, seed=SEED):
    """Sinh chỉ số bootstrap theo cụm bệnh nhân (các bản ghi cùng bệnh nhân đi cùng nhau)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[k] for k in pick])


def metrics_with_ci(y, p, thr, groups):
    est = point_metrics(y, p, thr)
    boots = {k: [] for k in est}
    for idx in patient_bootstrap_indices(groups):
        if len(np.unique(y[idx])) < 2:
            continue
        m = point_metrics(y[idx], p[idx], thr)
        for k in est:
            boots[k].append(m[k])
    out = {}
    for k, v in est.items():
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        out[k] = v
        out[f"{k}_CI_low"] = lo
        out[f"{k}_CI_high"] = hi
    return out


def paired_auc_diff(y, p_a, p_b, groups):
    """Hiệu AUC (a - b) và KTC 95% bằng bootstrap ghép cặp theo bệnh nhân."""
    d0 = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    ds = [roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i])
          for i in patient_bootstrap_indices(groups) if len(np.unique(y[i])) == 2]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p_two_sided = 2 * min(np.mean(np.array(ds) <= 0), np.mean(np.array(ds) >= 0))
    return d0, lo, hi, min(1.0, p_two_sided)


def fmt_ci(r, k, nd=3):
    return f"{r[k]:.{nd}f} [{r[k + '_CI_low']:.{nd}f}–{r[k + '_CI_high']:.{nd}f}]"


# =============================================================================
# Spark helpers
# =============================================================================
def prep_pipeline(cols):
    imp_cols = [f"{c}__imp" for c in cols]
    return Pipeline(stages=[
        Imputer(inputCols=cols, outputCols=imp_cols, strategy="median"),
        VectorAssembler(inputCols=imp_cols, outputCol="features_raw"),
        StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True),
    ])


def add_weight(df, label_col, train_df):
    counts = {r[label_col]: r["count"] for r in train_df.groupBy(label_col).count().collect()}
    n = sum(counts.values())
    w0, w1 = n / (2.0 * counts.get(0, 1)), n / (2.0 * counts.get(1, 1))
    return df.withColumn("weight", F.when(F.col(label_col) == 1, w1).otherwise(w0)), (w0, w1)


def predict_proba(model, df, label_col):
    pdf = (model.transform(df)
           .select("ecg_id", "patient_id", F.col(label_col).alias("y"),
                   vector_to_array("probability")[1].alias("p"))
           .toPandas())
    return pdf


def candidate_models(quick: bool, label_col: str):
    common = dict(featuresCol="features", labelCol=label_col, weightCol="weight")
    if quick:
        return {
            "LogisticRegression": [LogisticRegression(regParam=0.01, elasticNetParam=0.0, maxIter=100, **common)],
            "RandomForest": [RandomForestClassifier(numTrees=50, maxDepth=6, seed=SEED, **common)],
            "GBT": [GBTClassifier(maxIter=20, maxDepth=3, stepSize=0.1, seed=SEED, **common)],
        }
    # Lưới siêu tham số đã mở rộng đúng MỘT lần (12 -> 17 cấu hình) rồi đóng băng.
    # Cấu hình mới nối vào CUỐI mỗi họ: fit_select dùng ">" nên khi hoà điểm cấu hình cũ thắng.
    return {
        "LogisticRegression": [LogisticRegression(regParam=r, elasticNetParam=e, maxIter=300, **common)
                               for r, e in [(0.001, 0.0), (0.001, 0.5), (0.01, 0.0), (0.01, 0.5),
                                            (0.1, 0.0), (0.1, 0.5), (0.0001, 0.0), (0.0001, 0.5)]],
        "RandomForest": [RandomForestClassifier(numTrees=n, maxDepth=d, featureSubsetStrategy="sqrt",
                                                subsamplingRate=0.8, seed=SEED, **common)
                         for n, d in [(100, 8), (100, 12), (300, 8), (300, 12), (300, 16)]],
        "GBT": [GBTClassifier(maxIter=m, maxDepth=d, stepSize=0.1, subsamplingRate=0.8, seed=SEED, **common)
                for m, d in [(100, 4), (100, 6), (200, 6), (100, 8)]],
    }


def describe_params(est):
    keep = ["regParam", "elasticNetParam", "numTrees", "maxDepth", "maxIter", "stepSize",
            "featureSubsetStrategy", "subsamplingRate"]
    return ", ".join(f"{k}={est.getOrDefault(k)}" for k in keep if est.hasParam(k))


def fit_select(name_to_cands, tr, va, label_col, task):
    """Huấn luyện mọi cấu hình trên train, chọn cấu hình tốt nhất mỗi họ theo AUC trên validation."""
    rows, best = [], {}
    for fam, cands in name_to_cands.items():
        for est in cands:
            t0 = time.time()
            m = est.fit(tr)
            secs = time.time() - t0
            pv = predict_proba(m, va, label_col)
            auc = roc_auc_score(pv["y"], pv["p"])
            rows.append({"task": task, "model": fam, "params": describe_params(est),
                         "val_AUC": auc, "fit_seconds": round(secs, 1)})
            print(f"  [{task}] {fam:18s} {describe_params(est):60s} val AUC={auc:.4f} ({secs:.0f}s)")
            if fam not in best or auc > best[fam][1]:
                best[fam] = (m, auc, pv, est)
    return rows, best


# =============================================================================
# Main
# =============================================================================
def run_val_only(args, t_start):
    """Chạy thử an toàn: chỉ fold 1-8 (train) và fold 9 (val). Fold 10 không được lọc, không dự đoán,
    không tính chỉ số. Kết quả ở RES/val_only/ (không bao giờ ghi đè kết quả chính thức)."""
    out = RES / "val_only"
    out.mkdir(parents=True, exist_ok=True)
    spark = get_spark("04-train-eval-val-only")
    df = (spark.read.parquet(str(FEAT_PARQUET))
          .filter(F.col("label_bin").isNotNull())
          .withColumn("sex", F.col("sex").cast("double")))
    train = df.filter(F.col("strat_fold").isin(TRAIN_FOLDS))
    val = df.filter(F.col("strat_fold") == VAL_FOLD)
    split_info = {k: v.count() for k, v in [("train", train), ("val", val)]}
    split_info.update({f"{k}_patients": v.select("patient_id").distinct().count()
                       for k, v in [("train", train), ("val", val)]})
    split_info["patients_overlap_train_val"] = (train.select("patient_id").distinct()
                                                .join(val.select("patient_id").distinct(), "patient_id").count())
    print("Chia dữ liệu (val-only):", split_info)

    keep = ["ecg_id", "patient_id", "label_bin"] + [f"y_{c}" for c in SUPERCLASSES]
    prep_all = prep_pipeline(ALL_FEATS).fit(train)
    prep_meta = prep_pipeline(META_FEATS).fit(train)
    T = {k: prep_all.transform(d).select(*keep, "features").cache() for k, d in [("train", train), ("val", val)]}
    Tm = {k: prep_meta.transform(d).select(*keep, "features").cache() for k, d in [("train", train), ("val", val)]}

    print("\n=== A. Bài toán nhị phân (chỉ chọn mô hình trên fold 9) ===")
    lab = "label_bin"
    tr, (w0, w1) = add_weight(T["train"], lab, T["train"])
    tr = tr.cache()
    grid_rows, best = fit_select(candidate_models(args.quick, lab), tr, T["val"], lab, "binary")
    trm, _ = add_weight(Tm["train"], lab, Tm["train"])
    meta_lr = LogisticRegression(regParam=0.0, maxIter=100, featuresCol="features",
                                 labelCol=lab, weightCol="weight").fit(trm)
    pv_meta = predict_proba(meta_lr, Tm["val"], lab)
    best["Baseline_AgeSex_LR"] = (meta_lr, roc_auc_score(pv_meta["y"], pv_meta["p"]), pv_meta, None)

    rows = []
    for fam, (m, val_auc, pv, est) in best.items():
        rows.append({"model": fam, "params": describe_params(est) if est else "age + sex",
                     "val_AUC": val_auc,
                     "threshold_from_val": threshold_max_f1(pv["y"].values, pv["p"].values)})
    ml_fams = [f for f in best if not f.startswith("Baseline")]
    best_fam = max(ml_fams, key=lambda f: best[f][1])
    pd.DataFrame(grid_rows).to_csv(out / "val_grid.csv", index=False, float_format="%.4f")
    sel = pd.DataFrame(rows)
    info = {"split": split_info, "class_weights_train": {"w0": w0, "w1": w1},
            "best_binary_model": best_fam,
            "best_binary_threshold": float(sel.set_index("model").loc[best_fam, "threshold_from_val"]),
            "n_features": len(ALL_FEATS), "seed": SEED, "quick_mode": args.quick,
            "test_fold_evaluated": False, "total_seconds": round(time.time() - t_start, 1)}
    with open(out / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    lines = ["# Chạy thử --val-only (CHỈ fold 1–9; không dùng cho báo cáo)", "",
             f"- quick_mode: {args.quick}; seed: {SEED}; mô hình tốt nhất theo AUC fold 9: **{best_fam}**", "",
             "| model | val_AUC | threshold_from_val | params |", "|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['val_AUC']:.4f} | {r['threshold_from_val']:.3f} | {r['params']} |"
              for r in rows]
    (out / "val_only.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nXong (val-only) sau {info['total_seconds']}s. Kết quả ở {out}")
    spark.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="lưới siêu tham số nhỏ để chạy thử")
    ap.add_argument("--val-only", action="store_true",
                    help="dừng sau khi chọn mô hình trên fold 9; KHÔNG đọc/đánh giá fold 10; "
                         "ghi vào outputs/results/val_only/")
    args = ap.parse_args()
    t_start = time.time()
    if args.val_only:
        run_val_only(args, t_start)
        return
    RES.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    spark = get_spark("04-train-eval")

    df = (spark.read.parquet(str(FEAT_PARQUET))
          .filter(F.col("label_bin").isNotNull())          # bỏ bản ghi không có nhãn chẩn đoán
          .withColumn("sex", F.col("sex").cast("double")))
    train = df.filter(F.col("strat_fold").isin(TRAIN_FOLDS))
    val = df.filter(F.col("strat_fold") == VAL_FOLD)
    test = df.filter(F.col("strat_fold") == TEST_FOLD)
    split_info = {k: v.count() for k, v in [("train", train), ("val", val), ("test", test)]}
    split_info.update({f"{k}_patients": v.select("patient_id").distinct().count()
                       for k, v in [("train", train), ("val", val), ("test", test)]})
    overlap = (train.select("patient_id").distinct()
               .join(test.select("patient_id").distinct(), "patient_id").count())
    split_info["patients_overlap_train_test"] = overlap
    print("Chia dữ liệu:", split_info)

    keep = ["ecg_id", "patient_id", "label_bin"] + [f"y_{c}" for c in SUPERCLASSES]

    # ------------------------------------------------------------------ tiền xử lý (fit trên TRAIN)
    prep_all = prep_pipeline(ALL_FEATS).fit(train)
    prep_meta = prep_pipeline(META_FEATS).fit(train)
    T = {k: prep_all.transform(d).select(*keep, "features").cache() for k, d in
         [("train", train), ("val", val), ("test", test)]}
    Tm = {k: prep_meta.transform(d).select(*keep, "features").cache() for k, d in
          [("train", train), ("val", val), ("test", test)]}

    # ================================================================== A. NHỊ PHÂN
    print("\n=== A. Bài toán nhị phân: Bình thường vs Bất thường ===")
    lab = "label_bin"
    tr, (w0, w1) = add_weight(T["train"], lab, T["train"])
    tr = tr.cache()
    va, te = T["val"], T["test"]
    grid_rows, best = fit_select(candidate_models(args.quick, lab), tr, va, lab, "binary")

    trm, _ = add_weight(Tm["train"], lab, Tm["train"])
    meta_lr = LogisticRegression(regParam=0.0, maxIter=100, featuresCol="features",
                                 labelCol=lab, weightCol="weight").fit(trm)
    pv_meta = predict_proba(meta_lr, Tm["val"], lab)
    best["Baseline_AgeSex_LR"] = (meta_lr, roc_auc_score(pv_meta["y"], pv_meta["p"]), pv_meta, None)

    results, preds = [], None
    evaluator = BinaryClassificationEvaluator(labelCol=lab, rawPredictionCol="rawPrediction",
                                              metricName="areaUnderROC")
    for fam, (m, val_auc, pv, est) in best.items():
        thr = threshold_max_f1(pv["y"].values, pv["p"].values)
        test_df = Tm["test"] if fam.startswith("Baseline") else te
        pt = predict_proba(m, test_df, lab)
        r = metrics_with_ci(pt["y"].values, pt["p"].values, thr, pt["patient_id"].values)
        r.update({"model": fam, "params": describe_params(est) if est else "age + sex",
                  "val_AUC": val_auc, "threshold_from_val": thr,
                  "spark_test_AUC": evaluator.evaluate(m.transform(test_df))})
        results.append(r)
        if preds is None:
            preds = pt[["ecg_id", "patient_id", "y"]].copy()
        preds = preds.merge(pt[["ecg_id", "p"]].rename(columns={"p": f"p_{fam}"}), on="ecg_id")
    res_bin = pd.DataFrame(results).sort_values("AUC_ROC", ascending=False)
    res_bin.to_csv(RES / "test_binary.csv", index=False, float_format="%.4f")
    preds.to_csv(RES / "predictions_test_binary.csv", index=False, float_format="%.5f")

    # mô hình tốt nhất = AUC validation cao nhất trong 3 họ (KHÔNG chọn theo test)
    ml_fams = [f for f in best if not f.startswith("Baseline")]
    best_fam = max(ml_fams, key=lambda f: best[f][1])
    y, g = preds["y"].values, preds["patient_id"].values
    pair_rows = []
    for other in [f for f in best if f != best_fam]:
        d, lo, hi, pval = paired_auc_diff(y, preds[f"p_{best_fam}"].values, preds[f"p_{other}"].values, g)
        pair_rows.append({"comparison": f"{best_fam} - {other}", "AUC_diff": d, "CI_low": lo,
                          "CI_high": hi, "bootstrap_p": pval})
    pd.DataFrame(pair_rows).to_csv(RES / "test_binary_pairwise.csv", index=False, float_format="%.4f")

    # lưu mô hình tốt nhất (tiền xử lý + bộ phân loại) để dùng trong app demo
    best_model = best[best_fam][0]
    best_thr = float(res_bin.set_index("model").loc[best_fam, "threshold_from_val"])
    PipelineModel(stages=prep_all.stages + [best_model]).write().overwrite().save(str(MODEL_DIR / "binary_best"))

    # ================================================================== B. ĐA NHÃN 5 SIÊU LỚP
    print("\n=== B. Bài toán đa nhãn 5 siêu lớp (one-vs-rest) ===")
    # dùng cấu hình tốt nhất (theo validation) của LR và của họ cây tốt hơn từ bài toán A
    tree_fam = max(["RandomForest", "GBT"], key=lambda f: best[f][1])
    fams_b = {"LogisticRegression": best["LogisticRegression"][3], tree_fam: best[tree_fam][3]}
    sc_rows, sc_preds = [], {}
    for c in SUPERCLASSES:
        lc = f"y_{c}"
        trc, _ = add_weight(T["train"], lc, T["train"])
        trc = trc.cache()
        for fam, est in fams_b.items():
            e = est.copy({est.getParam("labelCol"): lc})
            t0 = time.time()
            m = e.fit(trc)
            pv = predict_proba(m, T["val"], lc)
            pt = predict_proba(m, T["test"], lc)
            thr = threshold_max_f1(pv["y"].values, pv["p"].values)
            r = metrics_with_ci(pt["y"].values, pt["p"].values, thr, pt["patient_id"].values)
            r.update({"superclass": c, "model": fam, "val_AUC": roc_auc_score(pv["y"], pv["p"]),
                      "threshold_from_val": thr, "n_test_pos": int(pt["y"].sum()),
                      "fit_seconds": round(time.time() - t0, 1)})
            sc_rows.append(r)
            sc_preds[(c, fam)] = pt
            print(f"  {c:5s} {fam:18s} test AUC={r['AUC_ROC']:.4f}")
            if fam == tree_fam:
                PipelineModel(stages=prep_all.stages + [m]).write().overwrite().save(
                    str(MODEL_DIR / f"super_{c}"))
        trc.unpersist()

    # macro-AUC + KTC (bootstrap đồng thời trên 5 lớp)
    for fam in fams_b:
        base = sc_preds[(SUPERCLASSES[0], fam)][["ecg_id", "patient_id"]]
        Y = np.column_stack([sc_preds[(c, fam)]["y"].values for c in SUPERCLASSES])
        P = np.column_stack([sc_preds[(c, fam)]["p"].values for c in SUPERCLASSES])
        assert all((sc_preds[(c, fam)]["ecg_id"].values == base["ecg_id"].values).all() for c in SUPERCLASSES)
        macro = np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(len(SUPERCLASSES))])
        bs = [np.mean([roc_auc_score(Y[i, k], P[i, k]) for k in range(len(SUPERCLASSES))])
              for i in patient_bootstrap_indices(base["patient_id"].values)
              if all(len(np.unique(Y[i, k])) == 2 for k in range(len(SUPERCLASSES)))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sc_rows.append({"superclass": "MACRO", "model": fam, "AUC_ROC": macro,
                        "AUC_ROC_CI_low": lo, "AUC_ROC_CI_high": hi})
    res_sc = pd.DataFrame(sc_rows)
    res_sc.to_csv(RES / "test_superclass.csv", index=False, float_format="%.4f")

    # ================================================================== hình & bảng
    make_figures(preds, best, res_bin, best_fam, best_thr, res_sc, fams_b, tree_fam)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(RES / "val_grid.csv", index=False, float_format="%.4f")

    info = {"split": split_info, "class_weights_train": {"w0": w0, "w1": w1},
            "best_binary_model": best_fam, "best_binary_threshold": best_thr,
            "superclass_tree_family": tree_fam, "n_features": len(ALL_FEATS),
            "feature_cols": ALL_FEATS, "n_bootstrap": N_BOOT, "seed": SEED,
            "quick_mode": args.quick, "test_fold_evaluated": True, "total_seconds": round(time.time() - t_start, 1)}
    with open(RES / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"binary_threshold": best_thr, "binary_model": best_fam,
                   "superclass_model": tree_fam, "feature_cols": ALL_FEATS,
                   "superclass_thresholds": {r["superclass"]: r["threshold_from_val"] for r in sc_rows
                                             if r.get("model") == tree_fam and r["superclass"] != "MACRO"}},
                  f, indent=2)
    write_markdown(res_bin, pd.DataFrame(pair_rows), res_sc, grid, info)
    print(f"\nXong sau {info['total_seconds']}s. Kết quả ở {RES}")
    spark.stop()


# =============================================================================
# Hình và bảng markdown
# =============================================================================
def make_figures(preds, best, res_bin, best_fam, best_thr, res_sc, fams_b, tree_fam):
    y = preds["y"].values
    names = {"LogisticRegression": "Logistic Regression", "RandomForest": "Random Forest",
             "GBT": "Gradient-Boosted Trees", "Baseline_AgeSex_LR": "Mốc: tuổi + giới tính"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for fam in best:
        p = preds[f"p_{fam}"].values
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        ls = "--" if fam.startswith("Baseline") else "-"
        axes[0].plot(fpr, tpr, ls, label=f"{names[fam]} (AUC={roc_auc_score(y, p):.3f})")
        axes[1].plot(rc, pr, ls, label=f"{names[fam]} (AP={average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="grey", label="Ngẫu nhiên (AUC=0,5)")
    axes[1].axhline(y.mean(), ls=":", color="grey", label=f"Ngẫu nhiên (AP={y.mean():.3f})")
    axes[0].set(xlabel="1 - Độ đặc hiệu (FPR)", ylabel="Độ nhạy (TPR)", title="ROC – tập test (fold 10)")
    axes[1].set(xlabel="Độ nhạy (Recall)", ylabel="Độ chính xác (Precision)", title="Precision–Recall – tập test")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "fig_roc_pr_binary.png", dpi=140)
    plt.close(fig)

    cm = confusion_matrix(y, (preds[f"p_{best_fam}"].values >= best_thr).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Bình thường", "Bất thường"])
    ax.set_yticks([0, 1], ["Bình thường", "Bất thường"])
    ax.set(xlabel="Dự đoán", ylabel="Thực tế",
           title=f"Ma trận nhầm lẫn – {names[best_fam]}\nngưỡng {best_thr:.3f} (chọn trên fold 9)")
    fig.tight_layout()
    fig.savefig(RES / "fig_confusion_best.png", dpi=140)
    plt.close(fig)

    sub = res_sc[res_sc["superclass"] != "MACRO"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    x = np.arange(len(SUPERCLASSES))
    for k, fam in enumerate(fams_b):
        s = sub[sub["model"] == fam].set_index("superclass").loc[SUPERCLASSES]
        err = [s["AUC_ROC"] - s["AUC_ROC_CI_low"], s["AUC_ROC_CI_high"] - s["AUC_ROC"]]
        ax.bar(x + (k - 0.5) * width, s["AUC_ROC"], width, yerr=err, capsize=3, label=names[fam])
    ax.axhline(0.5, ls=":", color="grey")
    ax.set_xticks(x, SUPERCLASSES)
    ax.set_ylim(min(0.4, float(sub["AUC_ROC_CI_low"].min()) - 0.05), 1.0)
    ax.set_ylabel("AUC-ROC (KTC 95%)")
    ax.set_title("AUC theo từng siêu lớp – tập test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "fig_superclass_auc.png", dpi=140)
    plt.close(fig)

    imp_fam = best_fam if best_fam != "LogisticRegression" else tree_fam
    tree_m = best[imp_fam][0]
    imp = pd.Series(tree_m.featureImportances.toArray(), index=ALL_FEATS).sort_values(ascending=False)
    imp.to_csv(RES / "feature_importance.csv", header=["importance"])
    top = imp.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values, color="#1f5fa8")
    ax.set_xlabel("Độ quan trọng (giảm tạp chất trung bình)")
    ax.set_title(f"20 đặc trưng quan trọng nhất – {names[imp_fam]} (bài toán nhị phân)")
    fig.tight_layout()
    fig.savefig(RES / "fig_feature_importance.png", dpi=140)
    plt.close(fig)


def write_markdown(res_bin, pairs, res_sc, grid, info):
    L = ["# Kết quả thực nghiệm (tự sinh bởi 04_train_eval.py)\n",
         f"Chia dữ liệu: {info['split']}\n",
         "Giá trị trong ngoặc vuông là khoảng tin cậy 95% (bootstrap theo bệnh nhân, "
         f"{info['n_bootstrap']} lần). Ngưỡng quyết định chọn trên fold 9; số liệu dưới đây là trên fold 10.\n",
         "## A. Nhị phân: Bình thường vs Bất thường\n",
         "| Mô hình | AUC-ROC | AUC-PR | F1 | Độ nhạy | Độ đặc hiệu | Accuracy |",
         "|---|---|---|---|---|---|---|"]
    for _, r in res_bin.iterrows():
        L.append(f"| {r['model']} | {fmt_ci(r, 'AUC_ROC')} | {fmt_ci(r, 'AUC_PR')} | {fmt_ci(r, 'F1')} | "
                 f"{fmt_ci(r, 'Sensitivity')} | {fmt_ci(r, 'Specificity')} | {fmt_ci(r, 'Accuracy')} |")
    L += ["", "### So sánh ghép cặp (hiệu AUC)\n", "| So sánh | Hiệu AUC | KTC 95% | p (bootstrap) |",
          "|---|---|---|---|"]
    for _, r in pairs.iterrows():
        L.append(f"| {r['comparison']} | {r['AUC_diff']:.4f} | [{r['CI_low']:.4f}, {r['CI_high']:.4f}] | "
                 f"{r['bootstrap_p']:.3f} |")
    L += ["", "## B. Đa nhãn 5 siêu lớp (AUC-ROC trên test)\n",
          "| Siêu lớp | " + " | ".join(res_sc["model"].unique()) + " |",
          "|---|" + "---|" * res_sc["model"].nunique()]
    for c in SUPERCLASSES + ["MACRO"]:
        cells = []
        for fam in res_sc["model"].unique():
            r = res_sc[(res_sc["superclass"] == c) & (res_sc["model"] == fam)].iloc[0]
            cells.append(fmt_ci(r, "AUC_ROC"))
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Lưới siêu tham số (AUC trên validation, fold 9)\n",
          "| Mô hình | Tham số | AUC val | Thời gian fit (s) |", "|---|---|---|---|"]
    for _, r in grid.iterrows():
        L.append(f"| {r['model']} | {r['params']} | {r['val_AUC']:.4f} | {r['fit_seconds']} |")
    (RES / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
