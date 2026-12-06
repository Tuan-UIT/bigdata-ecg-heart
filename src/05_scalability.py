"""
05_scalability.py - Đo khả năng mở rộng của pipeline Spark.

Hai thí nghiệm, mỗi cấu hình chạy trong một tiến trình Spark MỚI (tránh cache làm sai lệch):
  1) Strong scaling: cố định 100% dữ liệu, thay đổi số lõi CPU: local[1], local[2], local[4] (,local[8])
  2) Data scaling  : cố định số lõi tối đa, thay đổi lượng dữ liệu 25%, 50%, 100%

Đo 2 giai đoạn:
  - feature : tiền xử lý + trích đặc trưng toàn bộ bản ghi (ghi ra định dạng "noop" để chỉ đo tính toán)
  - train   : huấn luyện Random Forest (100 cây, sâu 8) trên fold 1-8

Đầu ra: outputs/scalability/timings.csv, fig_scalability.png

Chạy: python src/05_scalability.py --cores 1 2 4 --repeats 2
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import FEAT_PARQUET, OUT_DIR, RAW_PARQUET, SEED, TRAIN_FOLDS  # noqa: E402

SC = OUT_DIR / "scalability"


def worker(cores: int, fraction: float):
    """Chạy trong tiến trình con: đo thời gian 2 giai đoạn và in JSON."""
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.feature import Imputer, VectorAssembler
    from pyspark.sql import functions as F

    from common import FEATURE_NAMES, get_spark
    from importlib import import_module

    build_feature_frame = import_module("03_features").build_feature_frame
    spark = get_spark(f"05-scal-{cores}-{fraction}", master=f"local[{cores}]")
    n_part = cores * 4

    def subset(df):
        if fraction >= 1.0:
            return df
        return df.filter((F.abs(F.hash("ecg_id")) % 1000) < int(fraction * 1000))

    raw = subset(spark.read.parquet(str(RAW_PARQUET))).repartition(n_part, "ecg_id")
    n = raw.count()
    t0 = time.time()
    build_feature_frame(raw).write.format("noop").mode("overwrite").save()
    t_feat = time.time() - t0

    feats = subset(spark.read.parquet(str(FEAT_PARQUET))) \
        .filter(F.col("label_bin").isNotNull() & F.col("strat_fold").isin(TRAIN_FOLDS)) \
        .repartition(n_part).cache()
    feats.count()
    cols = FEATURE_NAMES + ["age"]
    imp = [f"{c}__i" for c in cols]
    pipe = Pipeline(stages=[
        Imputer(inputCols=cols, outputCols=imp, strategy="median"),
        VectorAssembler(inputCols=imp, outputCol="features"),
        RandomForestClassifier(labelCol="label_bin", numTrees=100, maxDepth=8, seed=SEED),
    ])
    t0 = time.time()
    pipe.fit(feats)
    t_train = time.time() - t0
    print("RESULT_JSON " + json.dumps({"cores": cores, "fraction": fraction, "n_records": n,
                                       "feature_s": t_feat, "train_s": t_train}))
    spark.stop()


def run(cores, fraction):
    env = dict(os.environ)
    cmd = [sys.executable, __file__, "--worker", str(cores), str(fraction)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    print(out.stderr[-3000:])
    raise RuntimeError(f"worker thất bại: cores={cores}, fraction={fraction}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), float(sys.argv[3]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    SC.mkdir(parents=True, exist_ok=True)
    rows = []
    max_c = max(a.cores)
    plan = [("cores", c, 1.0) for c in a.cores] + [("data", max_c, f) for f in a.fractions if f < 1.0]
    for rep in range(a.repeats):
        for exp, c, f in plan:
            r = run(c, f)
            r.update({"experiment": exp, "repeat": rep + 1})
            rows.append(r)
            print(f"[{exp}] cores={c} fraction={f} rep={rep + 1}: "
                  f"feature={r['feature_s']:.1f}s train={r['train_s']:.1f}s")
    df = pd.DataFrame(rows)
    # thí nghiệm data dùng chung lần chạy 100% dữ liệu với max_c lõi
    full = df[(df.experiment == "cores") & (df.cores == max_c)].assign(experiment="data")
    df = pd.concat([df, full], ignore_index=True)
    df.to_csv(SC / "timings.csv", index=False, float_format="%.2f")

    g = df.groupby(["experiment", "cores", "fraction"])[["feature_s", "train_s"]].agg(["mean", "std"])
    g.to_csv(SC / "timings_summary.csv", float_format="%.2f")
    print(g)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cs = g.loc["cores"].reset_index()
    base_f, base_t = cs.iloc[0][("feature_s", "mean")], cs.iloc[0][("train_s", "mean")]
    axes[0].plot(cs["cores"], base_f / cs[("feature_s", "mean")], "o-", label="Trích đặc trưng")
    axes[0].plot(cs["cores"], base_t / cs[("train_s", "mean")], "s-", label="Huấn luyện RF")
    axes[0].plot(cs["cores"], cs["cores"] / cs["cores"].iloc[0], ":", color="grey", label="Lý tưởng (tuyến tính)")
    axes[0].set(xlabel="Số lõi CPU (local[k])", ylabel="Tăng tốc (speedup)",
                title="Strong scaling – 100% dữ liệu")
    ds = g.loc["data"].reset_index()
    axes[1].errorbar(ds["fraction"] * 100, ds[("feature_s", "mean")], yerr=ds[("feature_s", "std")].fillna(0),
                     fmt="o-", capsize=3, label="Trích đặc trưng")
    axes[1].errorbar(ds["fraction"] * 100, ds[("train_s", "mean")], yerr=ds[("train_s", "std")].fillna(0),
                     fmt="s-", capsize=3, label="Huấn luyện RF")
    axes[1].set(xlabel="% dữ liệu", ylabel="Thời gian (s)", title=f"Data scaling – local[{max_c}]")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(SC / "fig_scalability.png", dpi=140)


if __name__ == "__main__":
    main()
