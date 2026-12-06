# Kết quả thực nghiệm (tự sinh bởi 04_train_eval.py)

Chia dữ liệu: {'train': 17084, 'val': 2146, 'test': 2158, 'train_patients': 14823, 'val_patients': 1917, 'test_patients': 1877, 'patients_overlap_train_test': 0}

Giá trị trong ngoặc vuông là khoảng tin cậy 95% (bootstrap theo bệnh nhân, 1000 lần). Ngưỡng quyết định chọn trên fold 9; số liệu dưới đây là trên fold 10.

## A. Nhị phân: Bình thường vs Bất thường

| Mô hình | AUC-ROC | AUC-PR | F1 | Độ nhạy | Độ đặc hiệu | Accuracy |
|---|---|---|---|---|---|---|
| GBT | 0.920 [0.908–0.931] | 0.948 [0.938–0.956] | 0.855 [0.838–0.869] | 0.843 [0.822–0.864] | 0.822 [0.795–0.846] | 0.835 [0.818–0.850] |
| RandomForest | 0.916 [0.902–0.927] | 0.944 [0.935–0.953] | 0.847 [0.830–0.864] | 0.813 [0.789–0.837] | 0.854 [0.830–0.876] | 0.830 [0.813–0.847] |
| LogisticRegression | 0.903 [0.890–0.916] | 0.938 [0.928–0.947] | 0.843 [0.827–0.859] | 0.834 [0.810–0.856] | 0.802 [0.776–0.829] | 0.820 [0.804–0.837] |
| Baseline_AgeSex_LR | 0.750 [0.728–0.771] | 0.802 [0.777–0.825] | 0.752 [0.733–0.770] | 0.886 [0.865–0.904] | 0.359 [0.326–0.394] | 0.663 [0.641–0.684] |

### So sánh ghép cặp (hiệu AUC)

| So sánh | Hiệu AUC | KTC 95% | p (bootstrap) |
|---|---|---|---|
| GBT - LogisticRegression | 0.0170 | [0.0084, 0.0261] | 0.000 |
| GBT - RandomForest | 0.0045 | [-0.0016, 0.0100] | 0.144 |
| GBT - Baseline_AgeSex_LR | 0.1701 | [0.1497, 0.1918] | 0.000 |

## B. Đa nhãn 5 siêu lớp (AUC-ROC trên test)

| Siêu lớp | LogisticRegression | GBT |
|---|---|---|
| NORM | 0.913 [0.900–0.925] | 0.929 [0.917–0.939] |
| MI | 0.843 [0.822–0.862] | 0.888 [0.870–0.903] |
| STTC | 0.903 [0.887–0.917] | 0.917 [0.904–0.929] |
| CD | 0.870 [0.849–0.890] | 0.887 [0.867–0.906] |
| HYP | 0.873 [0.849–0.894] | 0.888 [0.866–0.907] |
| MACRO | 0.880 [0.870–0.889] | 0.901 [0.893–0.909] |

## Lưới siêu tham số (AUC trên validation, fold 9)

| Mô hình | Tham số | AUC val | Thời gian fit (s) |
|---|---|---|---|
| LogisticRegression | regParam=0.001, elasticNetParam=0.0, maxIter=300 | 0.9125 | 43.0 |
| LogisticRegression | regParam=0.001, elasticNetParam=0.5, maxIter=300 | 0.9121 | 128.6 |
| LogisticRegression | regParam=0.01, elasticNetParam=0.0, maxIter=300 | 0.9113 | 22.8 |
| LogisticRegression | regParam=0.01, elasticNetParam=0.5, maxIter=300 | 0.9046 | 30.1 |
| LogisticRegression | regParam=0.1, elasticNetParam=0.0, maxIter=300 | 0.9014 | 15.8 |
| LogisticRegression | regParam=0.1, elasticNetParam=0.5, maxIter=300 | 0.8743 | 16.8 |
| LogisticRegression | regParam=0.0001, elasticNetParam=0.0, maxIter=300 | 0.9123 | 76.4 |
| LogisticRegression | regParam=0.0001, elasticNetParam=0.5, maxIter=300 | 0.9124 | 113.8 |
| RandomForest | numTrees=100, maxDepth=8, featureSubsetStrategy=sqrt, subsamplingRate=0.8 | 0.9155 | 8.9 |
| RandomForest | numTrees=100, maxDepth=12, featureSubsetStrategy=sqrt, subsamplingRate=0.8 | 0.9228 | 18.0 |
| RandomForest | numTrees=300, maxDepth=8, featureSubsetStrategy=sqrt, subsamplingRate=0.8 | 0.9166 | 22.3 |
| RandomForest | numTrees=300, maxDepth=12, featureSubsetStrategy=sqrt, subsamplingRate=0.8 | 0.9233 | 56.4 |
| RandomForest | numTrees=300, maxDepth=16, featureSubsetStrategy=sqrt, subsamplingRate=0.8 | 0.9259 | 99.5 |
| GBT | maxDepth=4, maxIter=100, stepSize=0.1, featureSubsetStrategy=all, subsamplingRate=0.8 | 0.9296 | 54.1 |
| GBT | maxDepth=6, maxIter=100, stepSize=0.1, featureSubsetStrategy=all, subsamplingRate=0.8 | 0.9308 | 85.1 |
| GBT | maxDepth=6, maxIter=200, stepSize=0.1, featureSubsetStrategy=all, subsamplingRate=0.8 | 0.9333 | 180.2 |
| GBT | maxDepth=8, maxIter=100, stepSize=0.1, featureSubsetStrategy=all, subsamplingRate=0.8 | 0.9219 | 140.8 |
