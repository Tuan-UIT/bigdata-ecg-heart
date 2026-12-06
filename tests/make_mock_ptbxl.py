"""
make_mock_ptbxl.py - TẠO DỮ LIỆU GIẢ LẬP có cùng cấu trúc thư mục/định dạng với PTB-XL.

CHỈ DÙNG ĐỂ KIỂM TRA CODE CHẠY ĐƯỢC (smoke test). KHÔNG dùng số liệu sinh ra từ đây
trong báo cáo. Kết quả thật phải chạy trên PTB-XL v1.0.3 tải từ PhysioNet.

Chạy: python tests/make_mock_ptbxl.py --out data/mock-ptb-xl --n 400
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS, N = 100, 1000
GAIN = np.array([0.8, 1.0, 0.4, -0.9, 0.3, 0.7, -0.6, 0.2, 0.7, 1.2, 1.1, 0.9])
CLASS_CODE = {"NORM": "NORM", "MI": "IMI", "STTC": "NDT", "CD": "LAFB", "HYP": "LVH"}


def gauss(t, mu, sd, a):
    return a * np.exp(-0.5 * ((t - mu) / sd) ** 2)


def synth(cls, rng):
    t = np.arange(N) / FS
    hr = rng.uniform(55, 100)
    rr = 60 / hr
    beats = np.arange(rng.uniform(0.1, 0.5), 10, rr)
    beats = beats + rng.normal(0, 0.02, len(beats))
    qrs_w = 0.03
    st = 0.0
    t_a = 0.25
    q_a = -0.1
    r_a = 1.0
    k = rng.uniform(0.0, 1.0)  # mức độ biểu hiện ngẫu nhiên -> lớp chồng lấn, bài toán không tầm thường
    if cls == "MI":
        st, q_a = 0.15 * k, -0.1 - 0.25 * k
    if cls == "STTC":
        t_a, st = 0.25 - 0.45 * k, -0.08 * k
    if cls == "HYP":
        r_a = 1.0 + 0.8 * k
    if cls == "CD":
        qrs_w = 0.03 + 0.025 * k
    sig = np.zeros((12, N))
    for i, g in enumerate(GAIN):
        x = np.zeros(N)
        for b in beats:
            x += gauss(t, b - 0.16, 0.025, 0.12)
            x += gauss(t, b - 0.03, 0.012, q_a)
            x += gauss(t, b, qrs_w / 2, r_a)
            x += gauss(t, b + 0.035, 0.015, -0.25)
            x += gauss(t, b + 0.12, 0.05, st)
            x += gauss(t, b + 0.28, 0.06, t_a)
        x *= g * rng.uniform(0.8, 1.2)
        x += 0.15 * np.sin(2 * np.pi * rng.uniform(0.1, 0.3) * t)  # trôi đường nền
        x += rng.normal(0, 0.05, N)                                  # nhiễu
        sig[i] = x
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mock-ptb-xl")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    rows = []
    classes = list(CLASS_CODE)
    for i in range(1, a.n + 1):
        cls = rng.choice(classes, p=[0.44, 0.2, 0.18, 0.12, 0.06])
        sig = synth(cls, rng)
        sub = f"{(i // 1000) * 1000:05d}"
        rec = f"{i:05d}_lr"
        d = out / "records100" / sub
        d.mkdir(parents=True, exist_ok=True)
        wfdb.wrsamp(rec, fs=FS, units=["mV"] * 12, sig_name=LEADS, p_signal=sig.T,
                    fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=str(d))
        lab = cls if rng.random() > 0.1 else rng.choice(classes)  # 10% nhãn nhiễu
        codes = {CLASS_CODE[lab]: 100.0, "SR": 0.0}
        if i % 37 == 0:
            codes = {"SR": 0.0}  # bản ghi không có nhãn chẩn đoán (giống dữ liệu thật)
        rows.append({
            "ecg_id": i, "patient_id": float(1000 + i // 2), "age": float(rng.integers(18, 95)) if i % 50 else 300.0,
            "sex": int(rng.integers(0, 2)), "height": np.nan, "weight": np.nan,
            "report": "mock, report", "scp_codes": str(codes),
            "baseline_drift": None, "static_noise": None, "burst_noise": None,
            "electrodes_problems": None, "extra_beats": None, "pacemaker": None,
            "strat_fold": (i % 10) + 1, "filename_lr": f"records100/{sub}/{rec}",
            "filename_hr": f"records500/{sub}/{i:05d}_hr",
        })
    pd.DataFrame(rows).to_csv(out / "ptbxl_database.csv", index=False)
    scp = pd.DataFrame({
        "description": ["normal", "inferior MI", "nonspecific T", "LAFB", "LVH", "sinus rhythm"],
        "diagnostic": [1.0, 1.0, 1.0, 1.0, 1.0, np.nan],
        "diagnostic_class": ["NORM", "MI", "STTC", "CD", "HYP", np.nan],
    }, index=["NORM", "IMI", "NDT", "LAFB", "LVH", "SR"])
    scp.to_csv(out / "scp_statements.csv")
    print(f"Mock PTB-XL: {a.n} bản ghi tại {out.resolve()}")


if __name__ == "__main__":
    main()
