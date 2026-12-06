"""
06_app.py - Ứng dụng demo (Streamlit): chọn 1 bản ghi ECG ở tập test -> xem tín hiệu trước/sau
tiền xử lý, đặc trưng trích được và dự đoán của mô hình Spark đã huấn luyện.

Chạy: streamlit run src/06_app.py

Lưu ý: đây là bản demo phục vụ nghiên cứu/học tập, KHÔNG phải công cụ chẩn đoán y khoa.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATURE_NAMES, FS, LEADS, MODEL_DIR, RAW_PARQUET,  # noqa: E402
                    SUPERCLASSES, TEST_FOLD, bandpass, detect_r_peaks, extract_features,
                    get_spark, snap_peaks_to_lead)

SUPER_VI = {"NORM": "Bình thường", "MI": "Nhồi máu cơ tim", "STTC": "Biến đổi ST/T",
            "CD": "Rối loạn dẫn truyền", "HYP": "Phì đại"}

st.set_page_config(page_title="Dự đoán bệnh tim từ ECG", layout="wide")


@st.cache_resource
def spark_and_models():
    from pyspark.ml import PipelineModel
    spark = get_spark("06-app", master="local[2]", driver_mem="2g")
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    models = {"binary": PipelineModel.load(str(MODEL_DIR / "binary_best"))}
    for c in SUPERCLASSES:
        p = MODEL_DIR / f"super_{c}"
        if p.exists():
            models[c] = PipelineModel.load(str(p))
    return spark, models, info


@st.cache_data
def load_test_records():
    df = pd.read_parquet(RAW_PARQUET / f"strat_fold={TEST_FOLD}")
    df = df[df["label_bin"].notna()].sort_values("ecg_id")
    return df


def predict(spark, model, feats: dict) -> float:
    from pyspark.ml.functions import vector_to_array
    sdf = spark.createDataFrame(pd.DataFrame([feats]))
    out = model.transform(sdf).select(vector_to_array("probability")[1].alias("p")).first()
    return float(out["p"])


st.title("🫀 Dự đoán bệnh tim mạch từ ECG 12 chuyển đạo – PySpark MLlib")
st.caption("Dữ liệu: PTB-XL v1.0.3 (PhysioNet), bản 100 Hz, mỗi bản ghi 10 giây. "
           "Bản ghi lấy từ fold 10 (tập test, mô hình chưa từng thấy). Demo nghiên cứu, không dùng để chẩn đoán.")

try:
    spark, models, info = spark_and_models()
except Exception as e:  # noqa: BLE001
    st.error(f"Chưa có mô hình. Hãy chạy src/04_train_eval.py trước.\n\n{e}")
    st.stop()

records = load_test_records()
with st.sidebar:
    st.header("Chọn bản ghi")
    filt = st.selectbox("Lọc theo nhãn thật", ["Tất cả"] + SUPERCLASSES)
    sub = records if filt == "Tất cả" else records[records[f"y_{filt}"] == 1]
    ecg_id = st.selectbox("ecg_id", sub["ecg_id"].tolist())
    st.markdown(f"Số bản ghi test: **{len(records):,}**")

row = records[records["ecg_id"] == ecg_id].iloc[0]
sig = np.asarray(row["sig"], dtype=np.float64).reshape(int(row["n_leads"]), int(row["n_samples"]))
sig_f = bandpass(sig)
r = detect_r_peaks(sig_f)
fv = extract_features(sig)
feats = dict(zip(FEATURE_NAMES, [None if np.isnan(v) else float(v) for v in fv]))
feats["age"] = None if pd.isna(row["age"]) else float(row["age"])
feats["sex"] = float(row["sex"])

# ---------------------------------------------------------------- dự đoán
c1, c2, c3 = st.columns([1.2, 1, 1.3])
p_bin = predict(spark, models["binary"], feats)
thr = info["binary_threshold"]
with c1:
    st.subheader("Kết luận của mô hình")
    st.metric("Xác suất BẤT THƯỜNG", f"{p_bin:.1%}", help=f"Ngưỡng quyết định {thr:.3f} chọn trên fold 9")
    if p_bin >= thr:
        st.error(f"→ Dự đoán: **Bất thường** (mô hình {info['binary_model']})")
    else:
        st.success(f"→ Dự đoán: **Bình thường** (mô hình {info['binary_model']})")
with c2:
    st.subheader("Nhãn thật (bác sĩ)")
    true = list(row["superclasses"])
    st.write(", ".join(f"{c} – {SUPER_VI[c]}" for c in true))
    st.write(f"Tuổi: {row['age']:.0f} · Giới: {'Nam' if row['sex'] == 0 else 'Nữ'}")
with c3:
    st.subheader("Xác suất theo siêu lớp")
    thr_sc = info.get("superclass_thresholds", {})
    rows = []
    for c in SUPERCLASSES:
        if c in models:
            p = predict(spark, models[c], feats)
            rows.append({"Siêu lớp": f"{c} – {SUPER_VI[c]}", "Xác suất": round(p, 3),
                         "Vượt ngưỡng": "✔" if p >= thr_sc.get(c, 0.5) else "",
                         "Nhãn thật": "✔" if c in true else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------- tín hiệu
st.subheader("Tín hiệu trước và sau tiền xử lý")
t = np.arange(sig.shape[1]) / FS
fig, axes = plt.subplots(12, 2, figsize=(14, 13), sharex=True)
for i, lead in enumerate(LEADS):
    axes[i, 0].plot(t, sig[i], lw=0.7, color="#555")
    axes[i, 1].plot(t, sig_f[i], lw=0.7, color="#1f5fa8")
    ax_f = axes[i, 1]
    ymin, ymax = ax_f.get_ylim()
    # vạch xám: mốc R CHUNG mà pipeline dùng (cùng thời điểm cho 12 đạo) - đây là mốc tính HRV/nhịp trung vị
    ax_f.vlines(t[r], ymin, ymax, color="#7f8c8d", lw=0.6, ls="--", alpha=0.8,
                label="mốc R chung 12 đạo (dùng trong mô hình)")
    # chấm đỏ: cực trị |biên độ| của RIÊNG đạo này trong ±50 ms quanh mốc chung (chỉ để minh hoạ)
    ri = snap_peaks_to_lead(sig_f[i], r)
    ax_f.plot(t[ri], sig_f[i, ri], "o", ms=2.5, color="#c0392b", label="đỉnh QRS của riêng đạo (minh hoạ)")
    ax_f.set_ylim(ymin, ymax)
    axes[i, 0].set_ylabel(lead, rotation=0, labelpad=16, fontsize=8)
    for ax in axes[i]:
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25)
axes[0, 0].set_title("Thô (mV)")
axes[0, 1].set_title("Lọc 0,5–40 Hz + mốc R chung (vạch xám) + đỉnh QRS từng đạo (chấm đỏ)")
handles, labels = axes[0, 1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
st.pyplot(fig)

st.subheader("Đặc trưng trích được")
hrv = {k: feats[k] for k in ["n_beats", "hr_mean", "rr_mean_ms", "sdnn_ms", "rmssd_ms", "pnn50"]}
st.write("**Nhịp tim (HRV):**", {k: (round(v, 2) if v is not None else None) for k, v in hrv.items()})
per_lead = pd.DataFrame([[feats[f"{ld}_{f}"] for f in ["qrs_max", "qrs_min", "st_dev", "t_amp", "std"]]
                         for ld in LEADS], index=LEADS,
                        columns=["QRS max (mV)", "QRS min (mV)", "Lệch ST (mV)", "Biên độ T (mV)", "Độ lệch chuẩn"])
st.dataframe(per_lead.round(3), width="stretch")
