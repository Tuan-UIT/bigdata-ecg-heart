"""
07_export_samples.py - Xuất dữ liệu mẫu TRƯỚC và SAU xử lý để nộp kèm báo cáo.

Lấy 2 bản ghi mỗi siêu lớp (chỉ mang 1 nhãn) từ fold 10, xuất ra data_samples/:
  <id>_raw.csv         tín hiệu thô 12 chuyển đạo, 1000 mẫu (cột time_s + 12 cột mV)
  <id>_filtered.csv    tín hiệu sau lọc 0,5-40 Hz
  <id>_rpeaks.csv      vị trí đỉnh R phát hiện được
  features.csv         vector đặc trưng (150 + tuổi, giới) của các bản ghi mẫu
  labels.csv           nhãn: siêu lớp, nhãn nhị phân, scp_codes gốc

Chạy: python src/07_export_samples.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (FEATURE_NAMES, FS, LEADS, PROJECT_ROOT, RAW_PARQUET,  # noqa: E402
                    SUPERCLASSES, TEST_FOLD, bandpass, detect_r_peaks, extract_features)

OUT = PROJECT_ROOT / "data_samples"


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(RAW_PARQUET / f"strat_fold={TEST_FOLD}")
    picks = []
    for c in SUPERCLASSES:
        cand = df[(df[f"y_{c}"] == 1) & (df["n_super"] == 1)].sort_values("ecg_id").head(2)
        picks.append(cand)
    sample = pd.concat(picks)
    feat_rows, label_rows = [], []
    t = np.arange(1000) / FS
    for _, row in sample.iterrows():
        sig = np.asarray(row["sig"], dtype=np.float64).reshape(int(row["n_leads"]), int(row["n_samples"]))
        sig_f = bandpass(sig)
        eid = int(row["ecg_id"])
        pd.DataFrame(sig.T, columns=LEADS).assign(time_s=t[: sig.shape[1]])[["time_s"] + LEADS] \
            .to_csv(OUT / f"{eid:05d}_raw.csv", index=False, float_format="%.4f")
        pd.DataFrame(sig_f.T, columns=LEADS).assign(time_s=t[: sig.shape[1]])[["time_s"] + LEADS] \
            .to_csv(OUT / f"{eid:05d}_filtered.csv", index=False, float_format="%.4f")
        r = detect_r_peaks(sig_f)
        pd.DataFrame({"sample_index": r, "time_s": r / FS}).to_csv(OUT / f"{eid:05d}_rpeaks.csv", index=False)
        feat_rows.append({"ecg_id": eid, **dict(zip(FEATURE_NAMES, extract_features(sig))),
                          "age": row["age"], "sex": row["sex"]})
        label_rows.append({"ecg_id": eid, "superclasses": "+".join(row["superclasses"]),
                           "label_bin": int(row["label_bin"]), "scp_codes": row["scp_codes"]})
    pd.DataFrame(feat_rows).to_csv(OUT / "features.csv", index=False, float_format="%.5g")
    pd.DataFrame(label_rows).to_csv(OUT / "labels.csv", index=False)
    print(f"Đã xuất {len(sample)} bản ghi mẫu vào {OUT}")


if __name__ == "__main__":
    main()
