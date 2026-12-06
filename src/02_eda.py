"""
02_eda.py - Phân tích khám phá dữ liệu (EDA) bằng Spark SQL + vẽ hình minh hoạ.

Đầu ra (outputs/eda/):
  overview.json                 tổng quan: số bản ghi, bệnh nhân, độ dài, tần số, tổng số điểm dữ liệu
  superclass_counts.csv         số bản ghi theo từng siêu lớp (đa nhãn)
  label_combinations.csv        các tổ hợp nhãn phổ biến nhất
  binary_by_fold.csv            phân bố nhãn nhị phân theo từng fold
  quality_flags.csv             số bản ghi có cờ chất lượng tín hiệu
  storage.csv                   dung lượng WFDB gốc so với Parquet
  fig_superclass.png, fig_age_sex.png, fig_ecg_raw_vs_filtered_<id>.png

Chạy: python src/02_eda.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import (FS, LEADS, OUT_DIR, PTBXL_DIR, RAW_PARQUET, SUPERCLASSES,  # noqa: E402
                    bandpass, detect_r_peaks, get_spark, snap_peaks_to_lead)

EDA = OUT_DIR / "eda"


def dir_size(path: Path, patterns=("*",)) -> int:
    return sum(f.stat().st_size for p in patterns for f in path.rglob(p) if f.is_file())


def plot_record(row, path: Path):
    sig = np.asarray(row["sig"], dtype=np.float64).reshape(row["n_leads"], row["n_samples"])
    sig_f = bandpass(sig)
    r = detect_r_peaks(sig_f)
    t = np.arange(sig.shape[1]) / FS
    fig, axes = plt.subplots(12, 2, figsize=(14, 16), sharex=True)
    for i, lead in enumerate(LEADS):
        axes[i, 0].plot(t, sig[i], lw=0.7, color="#555")
        axes[i, 1].plot(t, sig_f[i], lw=0.7, color="#1f5fa8")
        if lead == "II":
            ymin, ymax = axes[i, 1].get_ylim()
            axes[i, 1].vlines(t[r], ymin, ymax, color="#7f8c8d", lw=0.7, ls="--", alpha=0.8,
                              label="mốc R chung 12 đạo (dùng trong mô hình)")
            ri = snap_peaks_to_lead(sig_f[i], r)  # đỉnh QRS của riêng đạo II (chỉ để minh hoạ)
            axes[i, 1].plot(t[ri], sig_f[i, ri], "o", ms=3, color="#c0392b",
                            label="đỉnh QRS của riêng đạo II (minh hoạ)")
            axes[i, 1].set_ylim(ymin, ymax)
            fig.legend(*axes[i, 1].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
        axes[i, 0].set_ylabel(lead, rotation=0, labelpad=18, fontsize=8)
        for ax in axes[i]:
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
    axes[0, 0].set_title("Tín hiệu thô (mV)")
    axes[0, 1].set_title("Sau lọc thông dải 0,5–40 Hz (chỉ đạo II được đánh dấu)")
    axes[-1, 0].set_xlabel("Thời gian (s)")
    axes[-1, 1].set_xlabel("Thời gian (s)")
    fig.suptitle(f"ECG 12 chuyển đạo – ecg_id {row['ecg_id']} – nhãn {list(row['superclasses'])}")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    EDA.mkdir(parents=True, exist_ok=True)
    spark = get_spark("02-eda")
    raw = spark.read.parquet(str(RAW_PARQUET))
    # Chỉ cache metadata: cột tín hiệu `sig` (~12.000 float/bản ghi) làm tràn Java heap khi cache
    df = raw.drop("sig").cache()
    df.createOrReplaceTempView("ecg")

    # ------------------------------------------------------------ tổng quan
    ov = spark.sql("""
        SELECT COUNT(*) AS n_records,
               COUNT(DISTINCT patient_id) AS n_patients,
               SUM(CASE WHEN sex = 0 THEN 1 ELSE 0 END) AS n_male,
               SUM(CASE WHEN sex = 1 THEN 1 ELSE 0 END) AS n_female,
               ROUND(AVG(age), 1) AS age_mean,
               PERCENTILE_APPROX(age, 0.5) AS age_median,
               MIN(age) AS age_min, MAX(age) AS age_max,
               MIN(n_samples) AS min_samples, MAX(n_samples) AS max_samples,
               MIN(fs) AS fs, MAX(n_leads) AS n_leads,
               SUM(CAST(n_samples AS BIGINT) * n_leads) AS total_data_points,
               SUM(CASE WHEN n_super = 0 THEN 1 ELSE 0 END) AS n_no_diag_label
        FROM ecg
    """).first().asDict()
    ov["duration_seconds"] = ov["max_samples"] / ov["fs"]
    ov["note_sex_coding"] = "PTB-XL: sex 0 = nam, 1 = nữ"
    ov["note_age"] = "tuổi > 89 bị ẩn danh thành 300 trong dữ liệu gốc, đã đưa về 90"

    # ------------------------------------------------------------ nhãn
    sc = (df.select(F.explode("superclasses").alias("superclass"))
          .groupBy("superclass").count().toPandas())
    sc["superclass"] = sc["superclass"].astype("category").cat.set_categories(SUPERCLASSES)
    sc = sc.sort_values("superclass")
    sc["pct_of_records"] = (100 * sc["count"] / ov["n_records"]).round(2)
    sc.to_csv(EDA / "superclass_counts.csv", index=False)

    combos = (df.withColumn("combo", F.concat_ws("+", "superclasses"))
              .groupBy("combo").count().orderBy(F.desc("count")).limit(15).toPandas())
    combos["combo"] = combos["combo"].replace("", "(không có nhãn chẩn đoán)")
    combos.to_csv(EDA / "label_combinations.csv", index=False)

    by_fold = (df.groupBy("strat_fold").pivot("label_bin", [0, 1])
               .count().orderBy("strat_fold").toPandas()
               .rename(columns={"0": "normal", "1": "abnormal"}))
    by_fold.to_csv(EDA / "binary_by_fold.csv", index=False)

    flags = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems",
             "extra_beats", "pacemaker"]
    qf = df.select([F.count(F.when(F.col(c).isNotNull() & (F.trim(F.col(c)) != ""), 1)).alias(c)
                    for c in flags]).toPandas().T.reset_index()
    qf.columns = ["flag", "n_records"]
    qf.to_csv(EDA / "quality_flags.csv", index=False)

    # ------------------------------------------------------------ dung lượng
    rec_dir = PTBXL_DIR / "records100"
    storage = [
        ("WFDB gốc (records100: .dat + .hea)", dir_size(rec_dir, ("*.dat", "*.hea"))),
        ("Parquet (tín hiệu + metadata + nhãn)", dir_size(RAW_PARQUET, ("*.parquet",))),
    ]
    with open(EDA / "storage.csv", "w", encoding="utf-8") as f:
        f.write("format,bytes,MB\n")
        for name, b in storage:
            f.write(f"\"{name}\",{b},{b / 1e6:.1f}\n")

    # ------------------------------------------------------------ hình
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sc["superclass"].astype(str), sc["count"], color="#1f5fa8")
    for x, y in zip(sc["superclass"].astype(str), sc["count"]):
        ax.text(x, y, f"{y:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Số bản ghi (đa nhãn)")
    ax.set_title("Phân bố 5 siêu lớp chẩn đoán")
    fig.tight_layout()
    fig.savefig(EDA / "fig_superclass.png", dpi=130)
    plt.close(fig)

    ages = df.select("age", "sex", "label_bin").toPandas()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lb, name, c in [(0, "Bình thường", "#2e8b57"), (1, "Bất thường", "#c0392b")]:
        axes[0].hist(ages.loc[ages.label_bin == lb, "age"].dropna(), bins=30, alpha=0.6,
                     label=name, color=c)
    axes[0].set_xlabel("Tuổi")
    axes[0].set_ylabel("Số bản ghi")
    axes[0].legend()
    axes[0].set_title("Phân bố tuổi theo nhãn nhị phân")
    sex_tab = ages.dropna(subset=["label_bin"]).groupby(["sex", "label_bin"]).size().unstack()
    sex_tab.index = ["Nam" if i == 0 else "Nữ" for i in sex_tab.index]
    sex_tab.columns = ["Bình thường", "Bất thường"]
    sex_tab.plot(kind="bar", ax=axes[1], color=["#2e8b57", "#c0392b"], rot=0)
    axes[1].set_title("Giới tính theo nhãn nhị phân")
    fig.tight_layout()
    fig.savefig(EDA / "fig_age_sex.png", dpi=130)
    plt.close(fig)

    # 2 bản ghi minh hoạ trước/sau tiền xử lý: 1 NORM, 1 MI (lấy từ fold huấn luyện)
    for cls in ["NORM", "MI"]:
        row = (raw.filter((F.col(f"y_{cls}") == 1) & (F.col("n_super") == 1) & (F.col("strat_fold") <= 8))
               .orderBy("ecg_id").first())
        if row is not None:
            plot_record(row.asDict(), EDA / f"fig_ecg_raw_vs_filtered_{cls}_{row['ecg_id']}.png")

    with open(EDA / "overview.json", "w", encoding="utf-8") as f:
        json.dump(ov, f, indent=2, ensure_ascii=False, default=float)
    print(json.dumps(ov, indent=2, ensure_ascii=False, default=float))
    print(sc.to_string(index=False))
    print(by_fold.to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
