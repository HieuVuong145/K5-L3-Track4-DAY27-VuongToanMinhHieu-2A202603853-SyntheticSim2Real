"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y)
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y)

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    B = float(len(real_y))
    w_real = np.full(len(real_y), 1.0 - alpha, dtype=float)
    w_synth = np.full(len(synth_y), alpha * B / len(synth_y), dtype=float)

    X_mix = np.vstack([real_X, synth_X])
    y_mix = np.concatenate([real_y, synth_y])
    w_mix = np.concatenate([w_real, w_synth])
    return X_mix, y_mix, w_mix

def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def _guard(r: dict) -> float:
        return float(r.get("day_clear_f1", r["day_clear_recall"]))

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_f1 = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_f1 - max_day_drop
    min_allowed_rec = base_rec - max_day_drop

    eligible, rejected = [], []
    for r in sweep_rows:
        ok_f1 = _guard(r) + 1e-12 >= min_allowed_f1
        ok_rec = float(r["day_clear_recall"]) + 1e-12 >= min_allowed_rec
        if ok_f1 and ok_rec:
            eligible.append(r)
        else:
            rejected.append(r)

    best_nr = max(float(r["night_rain_recall"]) for r in eligible)
    near_best = [r for r in eligible if best_nr - float(r["night_rain_recall"]) <= 1e-9]
    chosen = min(near_best, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": float(base_f1),
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(chosen)),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }

def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    slice_ids = np.asarray(slice_ids)

    grid = [round(0.15 + 0.05 * i, 2) for i in range(15)]
    dc_neg = (slice_ids == 0) & (y_true == 0)
    n_dc_neg = int(np.sum(dc_neg))
    nr_mask = slice_ids == 3

    candidates = []
    for th in grid:
        y_pred = (y_prob >= th).astype(int)
        dc_fpr = float(np.sum(y_pred[dc_neg] == 1) / n_dc_neg) if n_dc_neg > 0 else 0.0

        yt_nr, yp_nr = y_true[nr_mask], y_pred[nr_mask]
        tp = int(np.sum((yt_nr == 1) & (yp_nr == 1)))
        fp = int(np.sum((yt_nr == 0) & (yp_nr == 1)))
        fn = int(np.sum((yt_nr == 1) & (yp_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(dc_fpr),
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        pool = feasible
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        pool = [c for c in candidates if c["day_clear_fpr"] - min_fpr <= 1e-12]

    best_f1 = max(c["night_rain_f1"] for c in pool)
    near_best = [c for c in pool if best_f1 - c["night_rain_f1"] <= 1e-9]
    return min(near_best, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))

def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y, dtype=int)
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y, dtype=int)
    sl_va = np.asarray(real_val_slices, dtype=int)

    def _f1(yt: np.ndarray, yp: np.ndarray) -> float:
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    def _temp_scale(head: DetectorHead) -> DetectorHead:
        logits = X_va @ head.w + head.b
        best_t, best_nll = 1.0, float("inf")
        for t in np.linspace(0.7, 2.2, 16):
            z = np.clip(logits / t, -35.0, 35.0)
            p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-7, 1.0 - 1e-7)
            nll = -float(np.mean(y_va * np.log(p) + (1.0 - y_va) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return DetectorHead(w=head.w / best_t, b=float(head.b / best_t))

    def _class_balanced_weights(y_src: np.ndarray, target_pos_rate: float) -> np.ndarray:
        n = len(y_src)
        if n == 0:
            return np.zeros(0, dtype=float)
        pos = y_src == 1
        n_pos, n_neg = int(np.sum(pos)), int(np.sum(~pos))
        if n_pos == 0 or n_neg == 0:
            return np.full(n, 1.0 / n, dtype=float)
        w = np.empty(n, dtype=float)
        w[pos] = target_pos_rate / n_pos
        w[~pos] = (1.0 - target_pos_rate) / n_neg
        return w  # tổng trọng số = 1.0

    # 1. Tự chọn ngưỡng lọc Label Trust từ tập kiểm tay (nếu có) + khử rò rỉ/trùng lặp
    best_keep, best_prec, best_kept = None, -1.0, -1
    has_audit = "audit_mask" in gen_pack and "audit_is_clean" in gen_pack
    for miou in (0.55, 0.60, 0.65, 0.70):
        for mscore in (0.50, 0.55, 0.60, 0.65, 0.70):
            km, rep = label_trust.filter_label_trust(gen_pack, min_iou=miou, min_score=mscore, max_ghosts=0)
            if has_audit:
                aq = label_trust.audit_filter_quality(km, gen_pack["audit_mask"], gen_pack["audit_is_clean"])
                prec = aq["clean_precision_kept"]
                kept = rep["kept"]
                # Ưu tiên đạt precision >= 0.97 và giữ nhiều mẫu nhất; nếu chưa bộ nào đạt 0.97 thì lấy precision cao nhất
                if best_keep is None:
                    best_keep, best_prec, best_kept = km, prec, kept
                else:
                    cur_ok, best_ok = prec >= 0.97, best_prec >= 0.97
                    if (cur_ok and not best_ok) or (cur_ok and best_ok and kept > best_kept) or (
                        not cur_ok and not best_ok and (prec > best_prec + 1e-9 or (abs(prec - best_prec) <= 1e-9 and kept > best_kept))
                    ):
                        best_keep, best_prec, best_kept = km, prec, kept
            else:
                best_keep, best_prec, best_kept = km, 1.0, rep["kept"]
                break
        if not has_audit:
            break

    gen_X, gen_y = np.zeros((0, X_tr.shape[1]), dtype=float), np.zeros(0, dtype=int)
    if best_keep is not None and int(np.sum(best_keep)) > 0 and best_prec >= 0.80:
        gk, _ = curation.dedup_and_decontaminate(gen_pack["emb"], best_keep, X_va, dup_thresh=0.95, leak_thresh=0.95)
        if int(np.sum(gk)) > 0:
            gen_X = np.asarray(gen_pack["emb"][gk], dtype=float)
            gen_y = np.asarray(gen_pack["label"][gk], dtype=int)

    # 2. Làm sạch Sim + Targeted DR nhiều seed để giảm phương sai
    sim_dr_X, sim_dr_y = np.zeros((0, X_tr.shape[1]), dtype=float), np.zeros(0, dtype=int)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(csX) > 0 and len(real_unlabeled_nr) > 0:
        gs = sim_adapt.estimate_real_gap(csX, real_unlabeled_nr)
        sim_dr_X = np.vstack([sim_adapt.apply_targeted_dr(csX, gs, seed=s, jitter_range=0.15) for s in (11, 22, 33)])
        sim_dr_y = np.concatenate([csy, csy, csy]).astype(int)

    # 3. Chuẩn bị các ứng viên kho tổng hợp (có cân bằng lớp theo phân phối real_train)
    pos_rate = float(np.clip(np.mean(y_tr == 1), 0.15, 0.85))
    pools: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if len(gen_X) > 0 and len(sim_dr_X) > 0:
        w_g = 0.5 * _class_balanced_weights(gen_y, pos_rate)
        w_s = 0.5 * _class_balanced_weights(sim_dr_y, pos_rate)
        pools.append((np.vstack([gen_X, sim_dr_X]), np.concatenate([gen_y, sim_dr_y]), np.concatenate([w_g, w_s])))
    if len(sim_dr_X) > 0:
        pools.append((sim_dr_X, sim_dr_y, _class_balanced_weights(sim_dr_y, pos_rate)))
    if len(gen_X) > 0:
        pools.append((gen_X, gen_y, _class_balanced_weights(gen_y, pos_rate)))

    # 4. Baseline trên real_val để neo ngưỡng bảo vệ day_clear
    dc_m, nr_m = (sl_va == 0), (sl_va == 3)
    m_base = train_detector_head(X_tr, y_tr)
    p_base = m_base.predict_proba(X_va)
    base_dc_f1 = _f1(y_va[dc_m], (p_base[dc_m] >= 0.5).astype(int))

    best_score = -1e9
    best_out = {"w": m_base.w.copy(), "b": float(m_base.b), "threshold": 0.5}
    B = float(len(y_tr))
    th_grid = [round(0.25 + 0.025 * i, 4) for i in range(21)]  # 0.25 .. 0.75

    def _eval_candidate(head: DetectorHead, alpha: float) -> None:
        nonlocal best_score, best_out
        cal_head = _temp_scale(head)
        p_va = cal_head.predict_proba(X_va)
        ece = expected_calibration_error(y_va, p_va, n_bins=10)
        ece_pen = max(0.0, ece - 0.05) * 5.0

        for th in th_grid:
            yp = (p_va >= th).astype(int)
            dc_f1 = _f1(y_va[dc_m], yp[dc_m])
            nr_f1 = _f1(y_va[nr_m], yp[nr_m])
            dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 14.0
            # Phạt cực nhẹ alpha lớn và ngưỡng quá xa 0.5 để phá hòa ổn định
            score = nr_f1 - dc_pen - ece_pen - 0.005 * alpha - 0.002 * abs(th - 0.5)
            if score > best_score:
                best_score = score
                best_out = {"w": cal_head.w.copy(), "b": float(cal_head.b), "threshold": float(th)}

    # Thử luôn cấu hình chỉ dữ liệu thật (alpha = 0)
    for l2 in (2.0, 3.5, 7.0):
        _eval_candidate(train_detector_head(X_tr, y_tr, l2_reg=l2), alpha=0.0)

    # Quét các kho tổng hợp, tỷ lệ trộn alpha và l2_reg
    for sX, sy, sw_unit in pools:
        for alpha in (0.15, 0.25, 0.35, 0.45, 0.60, 0.75):
            X_mix = np.vstack([X_tr, sX])
            y_mix = np.concatenate([y_tr, sy])
            w_mix = np.concatenate([np.full(len(y_tr), 1.0 - alpha, dtype=float), sw_unit * (alpha * B)])
            for l2 in (2.0, 3.5, 7.0):
                _eval_candidate(train_detector_head(X_mix, y_mix, w_mix, l2_reg=l2), alpha=alpha)

    return best_out