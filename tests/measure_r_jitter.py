"""
measure_r_jitter.py - Đo độ nhảy (jitter) của mốc R giữa các nhịp và ảnh hưởng lên đặc trưng.
CHỈ đọc fold 1-8 (không đọc fold 9, 10), không sửa src/, không ghi vào data/ hay outputs/.

Chạy: python tests/measure_r_jitter.py [--n-per-fold 100] [--seed 42]

Cách làm
- r_cu   = detect_r_peaks hiện tại (src/common.py).
- r_moi  = r_cu được căn từng nhịp theo mẫu: tương quan chéo 12 chuyển đạo với nhịp mẫu (trung vị),
           lag tối đa +-4 mẫu, 2 vòng, rồi trừ trung vị dịch chuyển để giữ nguyên mốc trung bình.
- r_ref  = tham chiếu độc lập: cực trị CÓ DẤU cố định trên chuyển đạo trội của bản ghi. Dấu cố định nên
           không nhảy giữa R và S; không tối ưu cùng hàm mục tiêu với r_moi nên so sánh không vòng quanh.
- Kiểm chứng phương pháp (bán giả lập): ghép nhịp thật vào vị trí đã biết. Chỉ để kiểm tra phương pháp,
  KHÔNG phải bằng chứng và không đưa vào báo cáo.

Quy tắc quyết định (đặt TRƯỚC khi chạy, không chỉnh sau khi thấy kết quả). "Đáng sửa" khi cả A và B đúng:
  A. >= 25% bản ghi có std(r_cu - r_ref) >= 1 mẫu (10 ms), VÀ r_moi giảm trung vị std đó ít nhất một nửa.
  B. Trung vị |RMSSD_moi - RMSSD_cu| >= 10% trung vị RMSSD_cu, HOẶC >= 10% bản ghi có |d pNN50| >= 0,1.
Ngược lại: chỉ ghi vào mục hạn chế của báo cáo.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common  # noqa: E402
from common import BEAT_FEATS, FEATURE_NAMES, FS, HRV_FEATS, LEADS, RAW_PARQUET, bandpass  # noqa: E402

TRAIN_FOLDS = range(1, 9)
detect_old = common.detect_r_peaks


def refine_template(sig_f: np.ndarray, r: np.ndarray, half: int = 12, maxlag: int = 4,
                    iters: int = 2) -> np.ndarray:
    """Căn từng nhịp theo nhịp mẫu trung vị bằng tương quan chéo trên cả 12 chuyển đạo."""
    n = sig_f.shape[1]
    ok = lambda p: p - half - maxlag >= 0 and p + half + maxlag < n  # noqa: E731
    cur = r.copy()
    for _ in range(iters):
        idx = [j for j, p in enumerate(cur) if ok(p)]
        if len(idx) < 3:
            return r.copy()
        tpl = np.median(np.stack([sig_f[:, cur[j] - half:cur[j] + half + 1] for j in idx]), axis=0)
        new = cur.copy()
        for j in idx:
            p = cur[j]
            scores = [(tpl * sig_f[:, p + lag - half:p + lag + half + 1]).sum() for lag in range(-maxlag, maxlag + 1)]
            new[j] = p + int(np.argmax(scores)) - maxlag
        cur = new
    cur = cur - int(np.round(np.median(cur - r)))            # giữ mốc trung bình như cũ
    return np.clip(cur, 0, n - 1)


def detect_new(sig_f: np.ndarray, fs: int = FS) -> np.ndarray:
    return refine_template(sig_f, detect_old(sig_f, fs))


def reference_peaks(sig_f: np.ndarray, r: np.ndarray, half: int = 6) -> np.ndarray:
    """Cực trị có dấu cố định trên chuyển đạo trội (biên độ QRS trung vị lớn nhất)."""
    n = sig_f.shape[1]
    keep = [p for p in r if p - half >= 0 and p + half + 1 <= n]
    if len(keep) < 3:
        return np.array([], dtype=int)
    tpl = np.median(np.stack([sig_f[:, p - half:p + half + 1] for p in keep]), axis=0)
    lead = int(np.ptp(tpl, axis=1).argmax())
    sign = 1.0 if tpl[lead].max() >= -tpl[lead].min() else -1.0
    out = []
    for p in r:
        lo, hi = max(0, p - half), min(n, p + half + 1)
        out.append(lo + int(np.argmax(sign * sig_f[lead, lo:hi])))
    return np.array(out, dtype=int)


def rmssd(r: np.ndarray) -> float:
    rr = np.diff(r) / FS * 1000.0
    return float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) >= 2 else np.nan


def load_sample(n_per_fold: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    records = []
    for fold in TRAIN_FOLDS:
        path = RAW_PARQUET / f"strat_fold={fold}"
        ids = pq.read_table(path, columns=["ecg_id", "label_bin"]).to_pandas()
        ids = ids[ids["label_bin"].notna()]["ecg_id"].to_numpy()
        chosen = rng.choice(ids, size=min(n_per_fold, len(ids)), replace=False).tolist()
        t = pq.read_table(path, filters=[("ecg_id", "in", chosen)],
                          columns=["sig", "n_leads", "n_samples"]).to_pandas()
        for _, row in t.iterrows():
            records.append(np.asarray(row["sig"], np.float64).reshape(int(row["n_leads"]), int(row["n_samples"])))
    return records


def semi_synthetic(records: list[np.ndarray], seed: int, n: int = 100) -> None:
    """Ghép nhịp thật vào vị trí biết trước: gain mỗi nhịp đổi nhẹ, thêm nhiễu. Có đáp án đúng."""
    rng = np.random.default_rng(seed + 1)
    err_old, err_new, rm_true, rm_old, rm_new = [], [], [], [], []
    for sig in records[:n]:
        sig_f = bandpass(np.nan_to_num(sig))
        r0 = detect_new(sig_f)
        if len(r0) < 4:
            continue
        pre, post = 25, 45
        beats = [sig_f[:, p - pre:p + post] for p in r0 if p - pre >= 0 and p + post <= sig_f.shape[1]]
        if len(beats) < 3:
            continue
        tpl = np.median(np.stack(beats), axis=0)
        rr0 = int(np.median(np.diff(r0)))
        truth, p = [], 40
        while p + post < sig_f.shape[1] - 5:
            truth.append(p)
            p += max(40, rr0 + int(np.round(rng.normal(0, 2))))
        truth = np.array(truth)
        x = rng.normal(0, 0.02, sig_f.shape)
        for q in truth:
            x[:, q - pre:q + post] += tpl * rng.normal(1.0, 0.1, (12, 1))
        x_f = bandpass(x)
        for det, err, rm in ((detect_old, err_old, rm_old), (detect_new, err_new, rm_new)):
            est = det(x_f)
            if len(est) != len(truth):
                continue
            d = est - truth
            err.append(np.std(d))
            rm.append(rmssd(est))
        rm_true.append(rmssd(truth))
    print("\n[Kiểm chứng phương pháp - bán giả lập, KHÔNG phải bằng chứng]")
    print(f"  std(sai số vị trí, mẫu), trung vị: cũ {np.median(err_old):.2f} | mới {np.median(err_new):.2f} "
          f"(n={len(err_old)}/{len(err_new)})")
    print(f"  RMSSD trung vị (ms): đúng {np.median(rm_true):.1f} | cũ {np.median(rm_old):.1f} | mới {np.median(rm_new):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-fold", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = load_sample(args.n_per_fold, args.seed)
    print(f"Mẫu: {len(records)} bản ghi, fold 1-8, seed={args.seed}")

    std_old, std_new, r_old_all, r_new_all, moved = [], [], [], [], []
    for sig in records:
        sig_f = bandpass(np.nan_to_num(sig))
        r_old = detect_old(sig_f)
        if len(r_old) < 4:
            continue
        r_new = refine_template(sig_f, r_old)
        ref = reference_peaks(sig_f, r_old)
        if len(ref) != len(r_old):
            continue
        std_old.append(np.std(r_old - ref))
        std_new.append(np.std(r_new - ref))
        r_old_all.append(r_old)
        r_new_all.append(r_new)
        moved.append(np.abs(r_new - r_old))
    std_old, std_new = np.array(std_old), np.array(std_new)
    moved = np.concatenate(moved)

    rm_old = np.array([rmssd(r) for r in r_old_all])
    rm_new = np.array([rmssd(r) for r in r_new_all])

    # Đặc trưng: chạy nguyên extract_features, chỉ thay hàm phát hiện đỉnh
    fv_old, fv_new = [], []
    for sig in records:
        common.detect_r_peaks = detect_old
        fv_old.append(common.extract_features(sig))
        common.detect_r_peaks = detect_new
        fv_new.append(common.extract_features(sig))
    common.detect_r_peaks = detect_old
    fv_old, fv_new = np.array(fv_old), np.array(fv_new)
    delta = np.abs(fv_new - fv_old)
    scale = np.nanstd(fv_old, axis=0)
    scale[scale == 0] = np.nan
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    pnn_i, sdnn_i = idx["pnn50"], idx["sdnn_ms"]
    d_pnn = delta[:, pnn_i]
    d_sdnn = delta[:, sdnn_i]

    pct_jit = np.mean(std_old >= 1.0)
    med_old, med_new = np.median(std_old), np.median(std_new)
    d_rm = np.abs(rm_new - rm_old)
    rm_ratio = np.nanmedian(d_rm) / np.nanmedian(rm_old)
    pct_pnn = np.nanmean(d_pnn >= 0.1)

    print(f"\nBản ghi dùng được: {len(std_old)}; số nhịp: {len(moved)}")
    print(f"Nhịp bị dịch khi căn: >=1 mẫu {np.mean(moved >= 1):.1%} | >=2 mẫu {np.mean(moved >= 2):.1%} | max {moved.max()}")
    print("\n[A] Jitter so với tham chiếu (std trong bản ghi, mẫu; 1 mẫu = 10 ms)")
    print(f"  trung vị: cũ {med_old:.2f} | mới {med_new:.2f} | p90: cũ {np.percentile(std_old, 90):.2f} | mới {np.percentile(std_new, 90):.2f}")
    print(f"  bản ghi std>=1 mẫu: cũ {pct_jit:.1%} | mới {np.mean(std_new >= 1.0):.1%}")
    print("\n[B] HRV")
    print(f"  RMSSD trung vị (ms): cũ {np.nanmedian(rm_old):.1f} | mới {np.nanmedian(rm_new):.1f} | trung vị |d| {np.nanmedian(d_rm):.1f} ({rm_ratio:.1%} so với cũ)")
    print(f"  SDNN trung vị |d| (ms): {np.nanmedian(d_sdnn):.1f}")
    print(f"  bản ghi |d pNN50|>=0,1: {pct_pnn:.1%}")
    print("\n[C] Đổi trên 150 đặc trưng (|d| trung bình / std toàn mẫu)")
    groups = {"thống kê+phổ": [i for i, f in enumerate(FEATURE_NAMES) if f not in HRV_FEATS and f.split("_", 1)[-1] not in BEAT_FEATS],
              "hình thái nhịp": [i for i, f in enumerate(FEATURE_NAMES) if f.split("_", 1)[-1] in BEAT_FEATS],
              "HRV": [i for i, f in enumerate(FEATURE_NAMES) if f in HRV_FEATS]}
    std_delta = np.nanmean(delta, axis=0) / scale
    for name, ids in groups.items():
        print(f"  {name:<15} n={len(ids):>3}: trung bình {np.nanmean(std_delta[ids]):.3f} | lớn nhất {np.nanmax(std_delta[ids]):.3f}")
    top = np.argsort(-np.nan_to_num(std_delta))[:8]
    print("  top:", ", ".join(f"{FEATURE_NAMES[i]}={std_delta[i]:.2f}" for i in top))
    assert len(LEADS) == 12

    a = pct_jit >= 0.25 and med_new <= 0.5 * med_old
    b = rm_ratio >= 0.10 or pct_pnn >= 0.10
    print(f"\nQuy tắc: A={a} (>=25%: {pct_jit:.1%}; giảm một nửa: {med_old:.2f}->{med_new:.2f}); "
          f"B={b} (RMSSD {rm_ratio:.1%}; pNN50 {pct_pnn:.1%})")
    print("Kết luận theo quy tắc:", "ĐÁNG SỬA" if a and b else "CHỈ GHI HẠN CHẾ")

    semi_synthetic(records, args.seed)


if __name__ == "__main__":
    main()
