@echo off
REM Chạy toàn bộ pipeline trên Windows (Conda). Dùng: run_all.bat [--quick] [--val-only]
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo == 1/6 Doc du lieu vao Spark + Parquet
python src\01_ingest.py || goto :err
echo == 2/6 EDA
python src\02_eda.py || goto :err
echo == 3/6 Tien xu ly + trich dac trung
python src\03_features.py || goto :err
echo == 4/6 Huan luyen + danh gia
python src\04_train_eval.py %* || goto :err
echo %* | findstr /C:"--val-only" >nul && (
  echo Xong --val-only: chi chon mo hinh tren fold 9, ket qua o outputs\results\val_only\. Bo qua buoc 5-6.
  goto :eof
)
echo == 5/6 Do kha nang mo rong
python src\05_scalability.py --cores 1 2 4 8 --repeats 2 || goto :err
echo == 6/6 Xuat du lieu mau
python src\07_export_samples.py || goto :err
echo Xong. Mo demo: streamlit run src\06_app.py
goto :eof
:err
echo LOI o buoc tren. Xem huong dan xu ly loi trong README.md
exit /b 1
