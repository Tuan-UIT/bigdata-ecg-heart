# Chạy thử --val-only (CHỈ fold 1–9; không dùng cho báo cáo)

- quick_mode: False; seed: 42; mô hình tốt nhất theo AUC fold 9: **GBT**

| model | val_AUC | threshold_from_val | params |
|---|---|---|---|
| LogisticRegression | 0.9125 | 0.357 | regParam=0.001, elasticNetParam=0.0, maxIter=300 |
| RandomForest | 0.9259 | 0.463 | numTrees=300, maxDepth=16, featureSubsetStrategy=sqrt, subsamplingRate=0.8 |
| GBT | 0.9333 | 0.366 | maxDepth=6, maxIter=200, stepSize=0.1, featureSubsetStrategy=all, subsamplingRate=0.8 |
| Baseline_AgeSex_LR | 0.7569 | 0.364 | age + sex |
