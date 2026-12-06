"""
01_ingest.py - Đọc PTB-XL vào Spark, gán nhãn, đọc tín hiệu WFDB song song và lưu Parquet.

Đầu vào : data/ptb-xl/ptbxl_database.csv, scp_statements.csv, records100/*.dat|*.hea
Đầu ra  : data/processed/ecg_raw.parquet  (1 dòng = 1 bản ghi ECG, phân vùng theo strat_fold)
          outputs/eda/ingest_summary.json

Chạy: python src/01_ingest.py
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
from common import (FS, LEADS, N_SAMPLES, OUT_DIR, PTBXL_DIR, RAW_PARQUET,  # noqa: E402
                    SUPERCLASSES, codes_to_superclasses, get_spark, load_scp_mapping)


def main():
    t0 = time.time()
    spark = get_spark("01-ingest")
    (OUT_DIR / "eda").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. metadata
    meta = (
        spark.read.option("header", True).option("multiLine", True)
        .option("quote", '"').option("escape", '"')
        .csv(str(PTBXL_DIR / "ptbxl_database.csv"))
        .select(
            F.col("ecg_id").cast("int"),
            F.col("patient_id").cast("double").cast("long").alias("patient_id"),
            F.col("age").cast("double"),
            F.col("sex").cast("int"),
            F.col("scp_codes"),
            F.col("strat_fold").cast("int"),
            F.col("filename_lr"),
            *[F.col(c) for c in ["baseline_drift", "static_noise", "burst_noise",
                                 "electrodes_problems", "extra_beats", "pacemaker"]],
        )
    )
    # PTB-XL ẩn danh hoá tuổi > 89 thành 300 -> đưa về 90 (ghi rõ trong báo cáo)
    meta = meta.withColumn("age", F.when(F.col("age") > 89, F.lit(90.0)).otherwise(F.col("age")))

    # ---------------------------------------------------------------- 2. nhãn
    mapping = spark.sparkContext.broadcast(load_scp_mapping())

    @F.udf(T.ArrayType(T.StringType()))
    def to_superclass(s):
        return codes_to_superclasses(s, mapping.value)

    meta = meta.withColumn("superclasses", to_superclass("scp_codes"))
    for c in SUPERCLASSES:
        meta = meta.withColumn(f"y_{c}", F.array_contains("superclasses", c).cast("int"))
    meta = (
        meta.withColumn("n_super", F.size("superclasses"))
        # Nhị phân: 0 = chỉ NORM; 1 = có ít nhất 1 siêu lớp bất thường; null = không có nhãn chẩn đoán
        .withColumn("label_bin",
                    F.when(F.col("n_super") == 0, F.lit(None).cast("int"))
                    .when((F.col("y_NORM") == 1) & (F.col("n_super") == 1), F.lit(0))
                    .otherwise(F.lit(1)))
    )

    # ---------------------------------------------------------------- 3. đọc WFDB song song
    root = str(PTBXL_DIR)
    schema = T.StructType([
        T.StructField("ecg_id", T.IntegerType()),
        T.StructField("fs", T.IntegerType()),
        T.StructField("n_samples", T.IntegerType()),
        T.StructField("n_leads", T.IntegerType()),
        T.StructField("sig", T.ArrayType(T.FloatType())),   # 12 x 1000, lưu dạng phẳng theo chuyển đạo
    ])

    def read_wfdb(batches):
        import wfdb  # import trong executor
        for pdf in batches:
            rows = []
            for ecg_id, fn in zip(pdf["ecg_id"], pdf["filename_lr"]):
                signal, fields = wfdb.rdsamp(str(Path(root) / fn))
                # sắp thứ tự chuyển đạo về chuẩn LEADS
                names = [n.upper() for n in fields["sig_name"]]
                order = [names.index(ld) for ld in LEADS]
                sig = signal[:, order].T.astype(np.float32)  # (12, n)
                rows.append((int(ecg_id), int(fields["fs"]), sig.shape[1], sig.shape[0],
                             sig.reshape(-1)))
            yield pd.DataFrame(rows, columns=["ecg_id", "fs", "n_samples", "n_leads", "sig"])

    n_part = max(8, spark.sparkContext.defaultParallelism * 4)
    signals = (meta.select("ecg_id", "filename_lr")
               .repartition(n_part, "ecg_id")
               .mapInPandas(read_wfdb, schema=schema))

    raw = meta.join(signals, on="ecg_id", how="inner")
    (raw.repartition("strat_fold")
        .write.mode("overwrite").partitionBy("strat_fold").parquet(str(RAW_PARQUET)))

    # ---------------------------------------------------------------- 4. tóm tắt
    raw = spark.read.parquet(str(RAW_PARQUET))
    summary = {
        "n_records": raw.count(),
        "n_patients": raw.select("patient_id").distinct().count(),
        "fs_values": [r[0] for r in raw.select("fs").distinct().collect()],
        "n_samples_values": [r[0] for r in raw.select("n_samples").distinct().collect()],
        "expected_n_samples": N_SAMPLES,
        "expected_fs": FS,
        "n_without_diagnostic_label": raw.filter(F.col("n_super") == 0).count(),
        "n_partitions_read": n_part,
        "seconds": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "eda" / "ingest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    spark.stop()


if __name__ == "__main__":
    main()
