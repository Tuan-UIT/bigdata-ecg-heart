"""
count_label_likelihood.py - Thống kê mô tả độ tin cậy (likelihood) của nhãn trong PTB-XL.

Chỉ đọc 2 file CSV metadata (ptbxl_database.csv, scp_statements.csv), không đọc tín hiệu,
không đọc kết quả mô hình, không thay đổi nhãn dùng để huấn luyện (nhãn vẫn bỏ qua likelihood).
Dùng cho báo cáo mục 4.3 và 5.1.

Chạy (từ thư mục gốc dự án): python tests/count_label_likelihood.py
Ghi ra: outputs/eda/label_likelihood.csv, outputs/eda/label_likelihood_summary.json
"""
import ast
import collections
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptb-xl"
OUT = ROOT / "outputs" / "eda"
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEVELS = [100.0, 80.0, 50.0, 35.0, 15.0]


def main():
    db = pd.read_csv(DATA / "ptbxl_database.csv", usecols=["ecg_id", "scp_codes"])
    scp = pd.read_csv(DATA / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]
    mapping = {c: k for c, k in diag["diagnostic_class"].items() if isinstance(k, str)}

    rec_max = {c: collections.Counter() for c in SUPERCLASSES}  # likelihood lớn nhất của siêu lớp trong bản ghi
    diag_vals, nondiag_pos, sr_vals = collections.Counter(), collections.Counter(), collections.Counter()
    diag_zero = collections.Counter()
    n_labelled = n_all100 = 0
    for s in db["scp_codes"]:
        codes = ast.literal_eval(s)
        best = {}
        for code, v in codes.items():
            if code in mapping:
                diag_vals[v] += 1
                if v == 0:
                    diag_zero[code] += 1
                best[mapping[code]] = max(best.get(mapping[code], -1.0), v)
            elif v > 0:
                nondiag_pos[code] += 1
            if code == "SR":
                sr_vals[v] += 1
        if best:
            n_labelled += 1
            n_all100 += all(v == 100 for c, v in codes.items() if c in mapping)
            for k, v in best.items():
                rec_max[k][v] += 1

    rows = []
    for k in SUPERCLASSES:
        cnt, n = rec_max[k], sum(rec_max[k].values())
        row = {"superclass": k, "n_records": n}
        for lv in LEVELS:
            row[f"max_{int(lv)}"] = cnt.get(lv, 0)
        row["max_other"] = n - sum(row[f"max_{int(lv)}"] for lv in LEVELS)
        row["pct_100"] = round(100 * row["max_100"] / n, 2)
        row["pct_below_100"] = round(100 - row["pct_100"], 2)
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "label_likelihood.csv", index=False)

    n_occ = sum(diag_vals.values())
    summary = {
        "n_diagnostic_codes_in_mapping": len(mapping),
        "n_records_labelled": n_labelled,
        "n_records_all_diag_codes_100": n_all100,
        "n_diag_code_occurrences": n_occ,
        "diag_code_likelihood_counts": {str(k): v for k, v in sorted(diag_vals.items())},
        "diag_codes_with_likelihood_0": dict(diag_zero.most_common()),
        "SR_likelihood_counts": {str(k): v for k, v in sorted(sr_vals.items())},
        "non_diag_codes_with_likelihood_gt0": dict(nondiag_pos.most_common()),
        "note": "max_* = likelihood lớn nhất trong các mã chẩn đoán thuộc siêu lớp đó của một bản ghi; "
                "max_other gồm 0 và các giá trị hiếm (10, 14, 30, 34). Nhãn huấn luyện KHÔNG dùng likelihood.",
    }
    with open(OUT / "label_likelihood_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
