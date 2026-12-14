"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / norm_a) @ (B / norm_b).T

def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    val_embs = np.asarray(val_embs, dtype=float)
    cand_idx = np.where(np.asarray(candidate_mask, dtype=bool))[0]
    candidates_in = int(len(cand_idx))

    if candidates_in > 0 and len(val_embs) > 0:
        sim_val = cosine_sim_matrix(embs[cand_idx], val_embs)
        leak_mask = np.max(sim_val, axis=1) >= leak_thresh
        dropped_val_leak = int(np.sum(leak_mask))
        surviving_idx = cand_idx[~leak_mask]
    else:
        dropped_val_leak = 0
        surviving_idx = cand_idx

    kept_local: list[int] = []
    dropped_duplicate = 0
    if len(surviving_idx) > 0:
        sim_surv = cosine_sim_matrix(embs[surviving_idx], embs[surviving_idx])
        for k in range(len(surviving_idx)):
            if kept_local and np.any(sim_surv[k, kept_local] >= dup_thresh):
                dropped_duplicate += 1
            else:
                kept_local.append(k)

    final_keep_mask = np.zeros(len(embs), dtype=bool)
    if kept_local:
        final_keep_mask[surviving_idx[kept_local]] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(len(kept_local)),
    }
    return final_keep_mask, stats

def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    total = float(np.sum(w))
    if total <= 0.0:
        return 0.0
    return float((total * total) / np.sum(w * w))

def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels)
    v1_probs = np.asarray(v1_probs, dtype=float)
    keep_mask = np.asarray(keep_mask, dtype=bool)
    selected_mask = np.zeros(len(labels), dtype=bool)

    if budget_k <= 0:
        return selected_mask

    cand = np.where(keep_mask)[0]
    if len(cand) <= budget_k:
        selected_mask[cand] = True
        return selected_mask

    u = 1.0 - np.abs(2.0 * v1_probs - 1.0)
    key_fn = lambda i: (-float(u[i]), int(i))

    pos = sorted([int(i) for i in cand if labels[i] == 1], key=key_fn)
    neg = sorted([int(i) for i in cand if labels[i] == 0], key=key_fn)

    q = int(math.floor(budget_k * min_class_ratio))
    chosen = pos[:q] + neg[:q]
    chosen_set = set(chosen)

    remaining = sorted([int(i) for i in cand if int(i) not in chosen_set], key=key_fn)
    need = max(0, budget_k - len(chosen))
    chosen.extend(remaining[:need])

    selected_mask[chosen] = True
    return selected_mask