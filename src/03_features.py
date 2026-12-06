"""
03_features.py - Tiền xử lý tín hiệu + trích đặc trưng SONG SONG trên Spark (mapInPandas).

Mỗi bản ghi được xử lý độc lập (lọc, tìm đỉnh R, nhịp trung vị, đặc trưng) -> không có rò rỉ
thông tin giữa các bản ghi hay giữa tập train/test. Các bước có "học" từ dữ liệu (điền khuyết,
chuẩn hoá) được để sang 04_train_eval.py và chỉ fit trên fold huấn luyện.

Đầu vào : data/processed/ecg_raw.parquet
Đầu ra  : data/processed/ecg_features.parquet
          outputs/features/feature_summary.csv   (thống kê mô tả + tỉ lệ thiếu từng đặc trưng)
          outputs/features/features_sample.csv   (20 bản ghi mẫu sau xử lý, để nộp kèm)
          outputs/features/run_info.json

Chạy: python src/03_features.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import types as T

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEAT_PARQUET, FEATURE_NAMES, OUT_DIR, RAW_PARQUET,  # noqa: E402
                    SUPERCLASSES, get_spark)

KEEP_COLS = ["ecg_id", "patient_id", "strat_fold", "age", "sex", "label_bin",
             "superclasses"] + [f"y_{c}" for c in SUPERCLASSES]


def build_feature_frame(raw):
    """Trả về DataFrame (ecg_id + 150 đặc trưng). Tách thành hàm để 05_scalability tái sử dụng."""
    schema = T.StructType([T.StructField("ecg_id", T.IntegerType())] +
                          [T.StructField(n, T.DoubleType()) for n in FEATURE_NAMES])

    def featurize(batches):
        from common import extract_features  # import trong executor
        for pdf in batches:
            feats = np.vstack([
                extract_features(np.asarray(s, dtype=np.float64).reshape(nl, ns))
                for s, nl, ns in zip(pdf["sig"], pdf["n_leads"], pdf["n_samples"])
            ]) if len(pdf) else np.empty((0, len(FEATURE_NAMES)))
            out = pd.DataFrame(feats, columns=FEATURE_NAMES)
            out.insert(0, "ecg_id", pdf["ecg_id"].astype("int32").values)
            yield out

    return raw.select("ecg_id", "sig", "n_leads", "n_samples").mapInPandas(featurize, schema=schema)


def main():
    t0 = time.time()
    fdir = OUT_DIR / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    spark = get_spark("03-features")

    raw = spark.read.parquet(str(RAW_PARQUET))
    n_part = max(8, spark.sparkContext.defaultParallelism * 4)
    feats = build_feature_frame(raw.repartition(n_part, "ecg_id"))
    meta = raw.select(*KEEP_COLS)
    out = meta.join(feats, on="ecg_id", how="inner")
    out.write.mode("overwrite").partitionBy("strat_fold").parquet(str(FEAT_PARQUET))
    t_feat = time.time() - t0

    df = spark.read.parquet(str(FEAT_PARQUET)).cache()
    n = df.count()

    # Thống kê mô tả (chỉ để mô tả dữ liệu, KHÔNG dùng cho mô hình)
    agg = []
    for c in FEATURE_NAMES:
        agg += [F.mean(c).alias(f"{c}__mean"), F.stddev(c).alias(f"{c}__std"),
                F.min(c).alias(f"{c}__min"), F.max(c).alias(f"{c}__max"),
                F.sum(F.when(F.col(c).isNull() | F.isnan(c), 1).otherwise(0)).alias(f"{c}__nmiss")]
    row = df.agg(*agg).first().asDict()
    summ = pd.DataFrame([{
        "feature": c, "mean": row[f"{c}__mean"], "std": row[f"{c}__std"],
        "min": row[f"{c}__min"], "max": row[f"{c}__max"],
        "missing_pct": 100.0 * row[f"{c}__nmiss"] / n,
    } for c in FEATURE_NAMES])
    summ.to_csv(fdir / "feature_summary.csv", index=False, float_format="%.5g")

    sample = df.orderBy("ecg_id").limit(20).toPandas()
    sample["superclasses"] = sample["superclasses"].apply(lambda x: "+".join(x))
    sample.to_csv(fdir / "features_sample.csv", index=False, float_format="%.5g")

    info = {
        "n_records_with_features": n,
        "n_features_signal": len(FEATURE_NAMES),
        "n_features_total_with_age_sex": len(FEATURE_NAMES) + 2,
        "n_partitions": n_part,
        "records_missing_beat_features": df.filter(F.isnan("II_st_dev") | F.col("II_st_dev").isNull()).count(),
        "seconds_feature_extraction_and_write": round(t_feat, 1),
    }
    with open(fdir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(summ.sort_values("missing_pct", ascending=False).head(8).to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
