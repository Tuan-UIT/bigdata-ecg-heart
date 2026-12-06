#!/usr/bin/env bash
# Chạy toàn bộ pipeline (Linux / WSL2). Dùng: bash run_all.sh [--quick] [--val-only]
set -euo pipefail
cd "$(dirname "$0")"
ARGS=("$@")   # truyền mọi cờ cho bước 4
echo "== 1/6 Đọc dữ liệu vào Spark + Parquet";   python src/01_ingest.py
echo "== 2/6 EDA";                                python src/02_eda.py
echo "== 3/6 Tiền xử lý + trích đặc trưng";       python src/03_features.py
echo "== 4/6 Huấn luyện + đánh giá";              python src/04_train_eval.py "${ARGS[@]}"
for a in "${ARGS[@]}"; do
  if [ "$a" = "--val-only" ]; then
    echo "Xong (--val-only): chỉ chọn mô hình trên fold 9, kết quả ở outputs/results/val_only/. Bỏ qua bước 5-6."
    exit 0
  fi
done
echo "== 5/6 Đo khả năng mở rộng";                python src/05_scalability.py --cores 1 2 4 8 --repeats 2
echo "== 6/6 Xuất dữ liệu mẫu trước/sau xử lý";   python src/07_export_samples.py
echo "Xong. Mở demo: streamlit run src/06_app.py"
