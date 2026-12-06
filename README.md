# Dự đoán bệnh tim mạch từ ECG 12 chuyển đạo trên Apache Spark

Đồ án môn học **IE212.R11.VB2.1 – Công nghệ dữ liệu lớn**, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM.

| | |
|---|---|
| Giảng viên hướng dẫn | TS. Hà Minh Tân |
| Nhóm thực hiện | Nhóm 7 – Hồ Cương Tuấn (24540033) |
| Thời gian | 10/2026 – 12/2026 |

Dự án xây dựng một pipeline dữ liệu lớn bằng **PySpark + Spark MLlib** để phân loại điện tâm đồ (ECG)
12 chuyển đạo trên bộ dữ liệu công khai **PTB-XL v1.0.3** (PhysioNet): 21.799 bản ghi, 18.869 bệnh nhân,
mỗi bản ghi 10 giây ở tần số 100 Hz.

Hai bài toán:

- **A. Nhị phân** – Bình thường (NORM) và Bất thường (MI / STTC / CD / HYP).
- **B. Đa nhãn 5 siêu lớp** – NORM, MI, STTC, CD, HYP (mỗi lớp một bộ phân loại one-vs-rest).

> ⚠️ Đây là sản phẩm phục vụ học tập và nghiên cứu, **không phải công cụ chẩn đoán y khoa**.

---

## Kết quả chính

Số liệu trên tập kiểm tra (fold 10), khoảng tin cậy 95% bằng bootstrap theo bệnh nhân (1.000 lần).
Nguồn: [`outputs/results/results.md`](outputs/results/results.md).

**Bài toán A – nhị phân**

| Mô hình | AUC-ROC | AUC-PR | F1 |
|---|---|---|---|
| **GBT** | **0.920** [0.908–0.931] | 0.948 [0.938–0.956] | 0.855 [0.838–0.869] |
| Random Forest | 0.916 [0.902–0.927] | 0.944 [0.935–0.953] | 0.847 [0.830–0.864] |
| Logistic Regression | 0.903 [0.890–0.916] | 0.938 [0.928–0.947] | 0.843 [0.827–0.859] |
| Mốc so sánh (chỉ tuổi + giới tính) | 0.750 [0.728–0.771] | 0.802 [0.777–0.825] | 0.752 [0.733–0.770] |

GBT tốt hơn Logistic Regression có ý nghĩa thống kê (hiệu AUC 0.017, KTC 95% [0.008; 0.026]).
Khác biệt giữa GBT và Random Forest **không** có ý nghĩa (KTC 95% của hiệu AUC chứa 0).

**Bài toán B – 5 siêu lớp (GBT):** macro AUC-ROC **0.901** [0.893–0.909].

<p align="center">
  <img src="outputs/results/fig_roc_pr_binary.png" width="48%" alt="Đường ROC và PR – bài toán nhị phân">
  <img src="outputs/results/fig_superclass_auc.png" width="48%" alt="AUC theo từng siêu lớp">
</p>

---

## Pipeline

```
PTB-XL (CSV + WFDB)
   │  01_ingest.py      đọc song song bằng mapInPandas → Parquet phân vùng theo strat_fold
   ▼
Parquet tín hiệu thô
   │  02_eda.py         thống kê mô tả bằng Spark SQL, hình trước/sau tiền xử lý
   │  03_features.py    lọc thông dải + dò đỉnh R + 152 đặc trưng / bản ghi
   ▼
Parquet đặc trưng
   │  04_train_eval.py  LR / RF / GBT (MLlib), chọn trên fold 9, đánh giá một lần trên fold 10
   │  05_scalability.py đo thời gian theo số lõi và theo lượng dữ liệu
   ▼
Kết quả, hình, mô hình  ──►  06_app.py (demo Streamlit)
```

Thiết kế thực nghiệm:

- Chia dữ liệu theo `strat_fold` chính thức của PTB-XL: **fold 1–8 huấn luyện, fold 9 validation, fold 10 test**.
  Các fold được chia theo bệnh nhân nên không có bệnh nhân nào vừa ở tập huấn luyện vừa ở tập test (script tự kiểm tra).
- Điền khuyết và chuẩn hoá chỉ fit trên tập huấn luyện; siêu tham số và ngưỡng quyết định chọn trên fold 9.
- Fold 10 chỉ được đánh giá một lần ở lần chạy chính thức.
- So sánh mô hình bằng bootstrap ghép cặp hiệu AUC; seed cố định = 42 để tái lập.

---

## Cấu trúc thư mục

```
.
├── src/
│   ├── common.py             cấu hình, Spark session, gán nhãn, lọc tín hiệu, trích đặc trưng
│   ├── 01_ingest.py          CSV + WFDB → Spark → Parquet
│   ├── 02_eda.py             phân tích khám phá dữ liệu
│   ├── 03_features.py        tiền xử lý + trích đặc trưng
│   ├── 04_train_eval.py      huấn luyện, chọn mô hình, đánh giá, khoảng tin cậy
│   ├── 05_scalability.py     đo khả năng mở rộng
│   ├── 06_app.py             ứng dụng demo (Streamlit)
│   └── 07_export_samples.py  xuất dữ liệu mẫu trước/sau xử lý
├── tests/
│   ├── make_mock_ptbxl.py         sinh dữ liệu GIẢ LẬP để kiểm tra code chạy được
│   ├── count_label_likelihood.py  thống kê độ tin cậy nhãn của PTB-XL
│   └── measure_r_jitter.py        đo độ ổn định của mốc đỉnh R
├── data/ptb-xl/              ← đặt PTB-XL v1.0.3 vào đây (không kèm trong repo)
├── data_samples/             10 bản ghi mẫu: tín hiệu thô, sau lọc, đỉnh R, đặc trưng, nhãn
├── outputs/
│   ├── eda/                  thống kê và hình mô tả dữ liệu
│   ├── features/             tóm tắt đặc trưng
│   ├── results/              bảng kết quả, hình ROC/PR, ma trận nhầm lẫn, độ quan trọng đặc trưng
│   ├── scalability/          thời gian chạy theo số lõi / lượng dữ liệu
│   └── models/               mô hình Spark ML đã huấn luyện (dùng cho demo)
├── report/                   báo cáo cuối kỳ (PDF) và slide thuyết trình (PPTX)
├── docs/img/                 ảnh chụp ứng dụng demo
├── run_all.sh / run_all.bat  chạy toàn bộ pipeline
└── requirements.txt
```

---

## Cài đặt

Yêu cầu: **Java 17 hoặc 21**, **Python 3.12**, RAM khuyến nghị ≥ 16 GB.

**Linux / WSL2 (khuyên dùng)**

```bash
sudo apt update && sudo apt install -y openjdk-21-jdk
conda create -n ecg python=3.12 -y && conda activate ecg
pip install -r requirements.txt
```

**Windows (Conda)**

1. Cài JDK 21 và đặt biến `JAVA_HOME`.
2. Chép `winutils.exe` và `hadoop.dll` (Hadoop 3.3.x) vào `C:\hadoop\bin`, đặt `HADOOP_HOME=C:\hadoop`
   và thêm `C:\hadoop\bin` vào `PATH` (Spark cần để ghi Parquet trên Windows).
3. `conda create -n ecg python=3.12 -y && conda activate ecg && pip install -r requirements.txt`

## Tải dữ liệu

PTB-XL v1.0.3: <https://physionet.org/content/ptb-xl/1.0.3/> (giấy phép CC BY 4.0). Chỉ cần 2 file CSV và bản 100 Hz:

```bash
mkdir -p data/ptb-xl && cd data/ptb-xl
wget -N https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv
wget -N https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv
wget -r -N -c -np -nH --cut-dirs=3 https://physionet.org/files/ptb-xl/1.0.3/records100/
```

Nếu dữ liệu nằm ở thư mục khác, đặt biến môi trường `PTBXL_DIR`.

## Chạy

```bash
bash run_all.sh                 # toàn bộ pipeline (Windows: run_all.bat)
bash run_all.sh --quick --val-only   # chạy thử nhanh, KHÔNG đọc fold 10
streamlit run src/06_app.py     # mở ứng dụng demo
```

Ứng dụng demo dùng mô hình có sẵn trong `outputs/models/` và tín hiệu fold 10 trong `data/processed/`,
nên chỉ cần chạy `python src/01_ingest.py` trước nếu chưa muốn huấn luyện lại.

Thời gian tham khảo trên laptop 8 lõi: đọc dữ liệu 2–4 phút, trích đặc trưng ~1 phút,
huấn luyện + đánh giá 20–40 phút, đo khả năng mở rộng 10–20 phút.

Kiểm tra code không cần dữ liệu thật (số liệu giả lập **không** dùng cho báo cáo):

```bash
python tests/make_mock_ptbxl.py --out data/mock-ptb-xl --n 800
PTBXL_DIR=data/mock-ptb-xl WORK_DIR=data/mock-processed OUT_DIR=outputs-mock bash run_all.sh --quick
```

<p align="center">
  <img src="docs/img/app_norm_ecg9.png" width="48%" alt="Demo – bản ghi bình thường">
  <img src="docs/img/app_mi_ecg63.png" width="48%" alt="Demo – bản ghi nhồi máu cơ tim">
</p>

---

## Tài liệu tham khảo

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).
  PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
  <https://doi.org/10.1038/s41597-020-0495-6>
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
  <https://doi.org/10.1161/01.CIR.101.23.e215>

Danh mục tài liệu đầy đủ có trong báo cáo tại [`report/`](report/).

## Lời cảm ơn

Em xin chân thành cảm ơn TS. Hà Minh Tân đã hướng dẫn trong suốt quá trình thực hiện đồ án,
và cảm ơn nhóm tác giả PTB-XL cùng PhysioNet đã công bố bộ dữ liệu mở.

Dữ liệu mẫu trong `data_samples/` được trích từ PTB-XL và tuân theo giấy phép CC BY 4.0 của bộ dữ liệu gốc.
