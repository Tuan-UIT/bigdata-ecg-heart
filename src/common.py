"""
common.py - Cấu hình chung, khởi tạo Spark, gán nhãn và hàm xử lý tín hiệu ECG.

Mọi hàm xử lý tín hiệu ở đây là numpy/scipy thuần, được dùng chung cho:
  - Spark (bên trong mapInPandas, chạy song song trên các partition)
  - App demo Streamlit (xử lý 1 bản ghi)
=> đảm bảo tiền xử lý lúc huấn luyện và lúc demo là MỘT, không lệch nhau.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis, skew

# ----------------------------------------------------------------------------
# Đường dẫn (có thể ghi đè bằng biến môi trường)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PTBXL_DIR = Path(os.environ.get("PTBXL_DIR", PROJECT_ROOT / "data" / "ptb-xl")).resolve()
WORK_DIR = Path(os.environ.get("WORK_DIR", PROJECT_ROOT / "data" / "processed")).resolve()
OUT_DIR = Path(os.environ.get("OUT_DIR", PROJECT_ROOT / "outputs")).resolve()

RAW_PARQUET = WORK_DIR / "ecg_raw.parquet"        # tín hiệu thô + metadata + nhãn
FEAT_PARQUET = WORK_DIR / "ecg_features.parquet"  # đặc trưng + nhãn
MODEL_DIR = OUT_DIR / "models"

# ----------------------------------------------------------------------------
# Hằng số của bộ dữ liệu PTB-XL
# ----------------------------------------------------------------------------
FS = 100                    # dùng bản records100 (100 Hz)
DURATION_S = 10             # mỗi bản ghi dài 10 giây
N_SAMPLES = FS * DURATION_S  # 1000 mẫu / chuyển đạo
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SEED = 42

TRAIN_FOLDS = list(range(1, 9))  # fold 1-8: huấn luyện
VAL_FOLD = 9                     # fold 9 : chọn siêu tham số + ngưỡng
TEST_FOLD = 10                   # fold 10: kiểm tra (chỉ dùng 1 lần cuối)


def get_spark(app_name: str = "ECG-HeartDisease", master: str | None = None,
              driver_mem: str | None = None):
    """Tạo SparkSession dùng chung cho mọi bước."""
    import sys

    from pyspark.sql import SparkSession

    # Python worker của Spark cần thấy thư mục src/ (để import common) và dùng đúng trình thông dịch
    src_dir = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in [src_dir, os.environ.get("PYTHONPATH", "")] if p)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    master =master or os.environ.get("SPARK_MASTER", "local[*]")
    driver_mem = driver_mem or os.environ.get("SPARK_DRIVER_MEMORY", "8g")
    spark = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "48"))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "256")
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


# ----------------------------------------------------------------------------
# Gán nhãn: scp_codes -> 5 siêu lớp chẩn đoán (theo đúng cách tác giả PTB-XL)
# ----------------------------------------------------------------------------
def load_scp_mapping(ptbxl_dir: Path = PTBXL_DIR) -> dict[str, str]:
    """Trả về {mã SCP chẩn đoán: siêu lớp}. Chỉ lấy các mã có diagnostic == 1."""
    import pandas as pd

    scp = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    return {code: cls for code, cls in scp["diagnostic_class"].items() if isinstance(cls, str)}


def codes_to_superclasses(scp_codes_str: str | None, mapping: dict[str, str]) -> list[str]:
    """'{\"NORM\": 100.0, \"SR\": 0.0}' -> ['NORM'] (danh sách siêu lớp, có thể rỗng)."""
    if not scp_codes_str:
        return []
    try:
        codes = ast.literal_eval(scp_codes_str)
    except (ValueError, SyntaxError):
        return []
    found = {mapping[c] for c in codes if c in mapping}
    return [c for c in SUPERCLASSES if c in found]  # giữ thứ tự cố định


# ----------------------------------------------------------------------------
# Tiền xử lý tín hiệu
# ----------------------------------------------------------------------------
def bandpass(sig: np.ndarray, fs: int = FS, lo: float = 0.5, hi: float = 40.0,
             order: int = 3) -> np.ndarray:
    """Lọc thông dải Butterworth, pha 0 (filtfilt) theo trục thời gian.
    0.5 Hz: loại trôi đường nền (hô hấp, cử động); 40 Hz: loại nhiễu cơ và nhiễu điện lưới."""
    nyq = fs / 2.0
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, sig, axis=-1)


def detect_r_peaks(sig_f: np.ndarray, fs: int = FS) -> np.ndarray:
    """Phát hiện đỉnh R theo ý tưởng Pan & Tompkins (1985), dùng năng lượng của cả 12 chuyển đạo:
    lọc 5-15 Hz -> đạo hàm -> bình phương -> cộng 12 chuyển đạo -> trung bình trượt 150 ms -> tìm đỉnh."""
    qrs = bandpass(sig_f, fs, lo=5.0, hi=15.0, order=2)
    energy = (np.diff(qrs, axis=-1, prepend=qrs[:, :1]) ** 2).sum(axis=0)
    win = max(1, int(0.15 * fs))
    mwi = np.convolve(energy, np.ones(win) / win, mode="same")
    if not np.isfinite(mwi).all() or mwi.max() <= 0:
        return np.array([], dtype=int)
    height = 0.3 * np.percentile(mwi, 99)
    peaks, _ = find_peaks(mwi, height=height, distance=int(0.3 * fs))  # nhịp tối đa 200 bpm
    # Tinh chỉnh vị trí: MWI chỉ cho biết "vùng QRS"; đỉnh R lấy tại cực đại của biên độ không gian
    # sqrt(sum_lead x^2) trong cửa sổ +-100 ms. Biên độ không gian không phụ thuộc cực tính từng chuyển đạo
    # nên dùng được cho cả aVR (QRS âm).
    mag = np.sqrt((sig_f ** 2).sum(axis=0))
    r = []
    half = int(0.1 * fs)
    for p in peaks:
        lo, hi = max(0, p - half), min(len(mag), p + half + 1)
        r.append(lo + int(np.argmax(mag[lo:hi])))
    r = np.unique(np.array(r, dtype=int))
    # loại đỉnh trùng do tinh chỉnh (khoảng cách < 300 ms) - giữ đỉnh có biên độ lớn hơn
    keep = []
    for idx in r:
        if keep and idx - keep[-1] < int(0.3 * fs):
            if mag[idx] > mag[keep[-1]]:
                keep[-1] = idx
        else:
            keep.append(idx)
    return np.array(keep, dtype=int)


def snap_peaks_to_lead(x: np.ndarray, r_peaks: np.ndarray, fs: int = FS, half_ms: int = 50) -> np.ndarray:
    """CHỈ ĐỂ VẼ HÌNH. Mốc R của detect_r_peaks là mốc chung cho 12 chuyển đạo; hàm này dời mỗi mốc
    tới điểm có |biên độ| lớn nhất của MỘT chuyển đạo x (1 chiều) trong +-half_ms. Không dùng cho đặc trưng/HRV."""
    half = int(round(half_ms * fs / 1000.0))
    out = []
    for p in r_peaks:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        out.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.array(out, dtype=int)


# ----------------------------------------------------------------------------
# Trích đặc trưng
# ----------------------------------------------------------------------------
STAT_FEATS = ["std", "skew", "kurt", "ptp", "zcr", "bp_low", "bp_mid", "bp_high"]
BEAT_FEATS = ["qrs_max", "qrs_min", "st_dev", "t_amp"]
HRV_FEATS = ["n_beats", "hr_mean", "rr_mean_ms", "sdnn_ms", "rmssd_ms", "pnn50"]


def feature_names() -> list[str]:
    names = []
    for lead in LEADS:
        names += [f"{lead}_{f}" for f in STAT_FEATS + BEAT_FEATS]
    names += HRV_FEATS
    return names


FEATURE_NAMES = feature_names()


def _band_fractions(x: np.ndarray, fs: int) -> np.ndarray:
    f, p = welch(x, fs=fs, nperseg=min(256, x.shape[-1]), axis=-1)
    total = p[:, (f >= 0.5) & (f <= 40)].sum(axis=1) + 1e-12
    bands = [(0.5, 5), (5, 15), (15, 40)]
    return np.stack([p[:, (f >= a) & (f < b)].sum(axis=1) / total for a, b in bands], axis=1)


def median_beat(sig_f: np.ndarray, r_peaks: np.ndarray, fs: int = FS,
                pre_s: float = 0.25, post_s: float = 0.45) -> np.ndarray | None:
    """Nhịp trung vị (median beat): cắt cửa sổ [-250 ms, +450 ms] quanh mỗi đỉnh R, lấy trung vị.
    Trung vị khử nhiễu và nhịp lạc chỗ tốt hơn trung bình."""
    pre, post = int(pre_s * fs), int(post_s * fs)
    beats = [sig_f[:, r - pre:r + post] for r in r_peaks if r - pre >= 0 and r + post <= sig_f.shape[1]]
    if len(beats) < 2:
        return None
    return np.median(np.stack(beats), axis=0)


def extract_features(sig: np.ndarray, fs: int = FS) -> np.ndarray:
    """sig: mảng (12, n_samples) đơn vị mV. Trả về vector đặc trưng theo thứ tự FEATURE_NAMES."""
    sig = np.nan_to_num(np.asarray(sig, dtype=np.float64))
    sig_f = bandpass(sig, fs)

    # 1) Đặc trưng thống kê và phổ theo từng chuyển đạo
    std = sig_f.std(axis=1)
    sk = skew(sig_f, axis=1)
    ku = kurtosis(sig_f, axis=1)
    ptp = np.ptp(sig_f, axis=1)
    zcr = (np.diff(np.signbit(sig_f).astype(np.int8), axis=1) != 0).mean(axis=1)
    bands = _band_fractions(sig_f, fs)

    # 2) Đặc trưng hình thái từ nhịp trung vị
    r = detect_r_peaks(sig_f, fs)
    beat_feats = np.full((len(LEADS), len(BEAT_FEATS)), np.nan)
    tpl = median_beat(sig_f, r, fs)
    if tpl is not None:
        pre = int(0.25 * fs)
        ms = lambda t: int(round(t * fs / 1000.0))          # noqa: E731  (ms -> số mẫu)
        base = tpl[:, pre - ms(100):pre - ms(60)].mean(axis=1)            # đoạn PR làm đường nền
        qrs = tpl[:, pre - ms(50):pre + ms(50) + 1]
        st = tpl[:, pre + ms(80)]                                          # điểm J + ~40 ms
        twin = tpl[:, pre + ms(150):pre + ms(400) + 1] - base[:, None]
        t_amp = twin[np.arange(len(LEADS)), np.abs(twin).argmax(axis=1)]
        beat_feats = np.stack([qrs.max(axis=1) - base, qrs.min(axis=1) - base,
                               st - base, t_amp], axis=1)

    # 3) Biến thiên nhịp tim (HRV) từ khoảng RR
    hrv = np.full(len(HRV_FEATS), np.nan)
    hrv[0] = len(r)
    if len(r) >= 3:
        rr = np.diff(r) / fs * 1000.0  # ms
        drr = np.diff(rr)
        hrv[1:] = [60000.0 / rr.mean(), rr.mean(), rr.std(ddof=1),
                   np.sqrt(np.mean(drr ** 2)), np.mean(np.abs(drr) > 50)]

    per_lead = np.concatenate([np.stack([std, sk, ku, ptp, zcr], axis=1), bands, beat_feats], axis=1)
    return np.concatenate([per_lead.reshape(-1), hrv]).astype(np.float64)
