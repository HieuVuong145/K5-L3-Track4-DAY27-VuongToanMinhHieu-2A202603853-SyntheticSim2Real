# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603853
- **Họ và tên:** Vương Toàn Minh Hiếu
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall `night_rain` trên tập val có thể có điểm rất cao so với hiệu năng thực tế trên cảnh mới, che giấu điểm yếu của model ở ca đêm mưa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall `night_rain` cải thiện ít hoặc thậm chí điểm giảm, đồng thời acc/recall/precision ở `day_clear` cũng có thể giảm hoặc tăng giả do nhiễu nhãn làm hỏng trọng số chung. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không do model dễ overfit vào 24 frame đó và không tổng quát hoá được sang cảnh đêm mưa mới. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | `targeted_dr` tốt hơn hẳn ở trên dữ liệu thật, còn `wide_dr` sẽ làm hỏng đặc trưng và cho kết quả kém hơn |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Các chỉ số trên nhóm bảo vệ `day_clear` f1, precision, recall sẽ tụt mạnh, cảnh báo hiện tượng quên nhóm cũ. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **98,89 % (0,9889)**, đêm mưa `night_rain` = **56,67 % (0,5667)**, `macro_recall` = **85,83 % (0,8583)**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **81,82 % (0,8182)**, độ thổi phồng `optimism_gap` = **+25,15 điểm % (+0,2515)**.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  1. **Điểm tổng bị nhóm đa số áp đảo:** Trong tập kiểm định `honest` (612 khung), `day_clear` chiếm 360/612 khung (~58,8 %) với Recall 98,89 %, kéo `overall recall` lên tới **89,54 %** (gần 90 %), che khuất việc `night_rain` (chỉ 120 khung) rớt xuống **56,67 %** (F1 chỉ 58,12 %).
  2. **Chia sai theo khung gây rò rỉ 100 % cảnh video:** Ở `leaky_split`, toàn bộ 216 cảnh kiểm định đều xuất hiện đồng thời trong tập huấn luyện (`leaked_val_frames = 432/432`, `leaked_val_ratio = 1,0`). Các khung liền kề trong cùng một cảnh đêm mưa có đặc trưng gần như trùng khớp nên model chỉ đang "nhớ cảnh cũ" thay vì tổng quát hóa, làm Recall `night_rain` bị thổi phồng ảo thêm **+25,15 điểm %** (từ 56,67 % lên 81,82 %) và `overall recall` tăng ảo lên 93,52 %.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** mẫu | Gồm nhiều mẫu nhiễm nhãn ảo giác, rò rỉ từ `real_val` và mẫu gần trùng lặp. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Bị loại **212** mẫu (**70** thiếu vật, **70** lệch hộp, **72** vật ma); còn **428** mẫu (`66,88 %`) | Precision mẫu sạch trên tập kiểm tay (60 mẫu, giữ 37 mẫu) = **100,0 % (1,00)**; tỷ lệ loại mẫu bẩn `dirty_rejection_recall` = **100,0 %**, `residual_noise_rate` = **0,0 %**. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Bị loại **110** mẫu (**25** rò rỉ `val_leak`, **85** gần trùng `duplicate`); còn **318** mẫu sạch độc lập (chọn theo ngân sách bất định còn **140** mẫu) | Loại sạch mọi mẫu có cosine ≥ 0,95 với `real_val` để đánh giá trung thực và loại các khung sinh lặp lại kém đa dạng. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **ESS = 215,27** | So với số lượt danh nghĩa = **852,0** (và cỡ mẫu độc lập mới cùng số lượt cũng là **852,0**). Lặp lại ca hiếm bằng trọng số lớn làm mẫu số $\sum w_i^2$ tăng theo bình phương trọng số nhanh hơn tử số $(\sum w_i)^2$, khiến `ESS` bị chặn trần chỉ bằng ~25,3 % số lượt danh nghĩa — không tạo thêm thông tin mới mà chỉ làm model overfit vào vài cảnh cũ. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **25,07 % (0,2507)**, khoảng cách chuẩn L2 `mean_l2_gap` = **7,8531** (sau khi làm sạch `sim_pool`: loại 9 mẫu `NaN/Inf` và 4 mẫu outlier `|x| > 20`, giữ 407/420 mẫu).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - **`real_only`:** `night_rain` = **56,67 %**, `day_clear` = **98,89 %** (F1 = 97,80 %, `macro_recall` = 85,83 %).
  - **`raw_sim`:** `night_rain` tụt xuống **51,67 %** (-5,00 %), `day_clear` sập mạnh xuống **56,11 %** (F1 = 63,32 %, `macro_recall` = 75,42 %). *Nguyên nhân thất bại:* đặc trưng 3D Simulator quá "sạch", lệch tâm và thang đo rất xa dữ liệu thật (`mean_l2_gap = 7,85`) và không có hiện tượng rớt tín hiệu cảm biến (`dropout_p ≈ 25,1 %`), khiến biên quyết định bị kéo lệch sang miền mô phỏng và phá luôn phân loại ban ngày.
  - **`wide_dr`:** `night_rain` tăng lên **75,00 %**, `day_clear` = **97,78 %** (F1 = 96,70 %, `macro_recall` = 89,31 %). Tuy đỡ hỏng hơn `raw_sim` nhờ phá bỏ việc bám cứng vào phân phối sạch, nhưng nhiễu quá rộng (dropout 78 %, biên độ ±340 %) làm tỷ số tín hiệu trên nhiễu quá thấp, phá hủy nhiều đặc trưng phân biệt nên Recall đêm mưa vẫn bị giới hạn ở 75,00 %.
  - **`targeted_dr`:** `night_rain` nhảy vọt lên **98,33 %** (**+46,67 điểm %** so với `raw_sim` và **+41,67 điểm %** so với `real_only`), `day_clear` = **93,33 %** (F1 = 93,33 %), đạt `macro_recall` cao nhất **94,86 %**. Căn chỉnh đúng `mean/std` phần còn tín hiệu (`active`) và mô phỏng đúng `dropout_p ≈ 25,1 %` từ log thật giúp thu hẹp Sim-to-Real gap mà vẫn bảo toàn cấu trúc tín hiệu vật thể.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,0**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear` (`max_day_drop = 4,0 %` cho cả `day_clear_f1` lẫn `day_clear_recall`): **`[0,10; 0,20; 0,30; 0,45; 0,65; 0,85]`**. Cụ thể, tại `α = 0,10` và `0,20`, `day_clear_f1` vẫn đạt chuẩn (**95,24 %** và **94,71 %** ≥ ngưỡng `93,80 %`), nhưng `day_clear_recall` tụt từ **98,89 %** xuống **94,44 %** (giảm **4,44 điểm %** > `4,0 %`) nên bị loại sát nút; từ `α = 0,30` đến `0,85` vi phạm cả `day_clear_f1` lẫn `day_clear_recall` (tụt sâu xuống còn `81,52 %` F1 và `83,33 %` Recall tại `α = 0,85`). Trong `candidate_v2.json` (tại `α* = 0,0` kết hợp hiệu chuẩn ngưỡng `0,35`), `day_clear` đạt `precision = 95,24 %`, `recall = 100,0 %`, `f1 = 97,56 %`.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,35** (FPR ban ngày = **5,00 % / 0,05**, nâng `night_rain_recall` từ `56,67 %` lên `66,67 %` và `night_rain_f1` lên `61,54 %`), sai số hiệu chuẩn `ECE` = **0,0205 (2,05 %)**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **56,67 %**, F1 ban ngày = **97,80 %** *(so sánh thêm: oversample thật ×15 đạt đêm mưa 73,33 %, F1 ban ngày 97,52 %)*.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **48,33 %** (giảm -8,33 % so với `v1`), F1 ban ngày = **78,98 %** (sập -18,82 %).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,0`: đêm mưa = **56,67 %** ở ngưỡng `0,50` (**66,67 %** sau hiệu chuẩn ngưỡng `0,35`), F1 ban ngày = **97,80 %** (**97,56 %** ở ngưỡng `0,35`). Ngoài ra, nếu đối chiếu trực tiếp tại cùng mức `α = 0,30` với trộn bừa chưa lọc, dữ liệu **đã lọc + Targeted DR** đạt đêm mưa **98,33 %** vs **48,33 %** và F1 ban ngày **93,59 %** vs **78,98 %** — chứng tỏ quy trình làm sạch + Targeted DR quyết định chất lượng, còn ràng buộc kép `day_clear` ở `max_day_drop = 4,0 %` đang bảo vệ rất chặt lát cắt ban ngày (nếu nới nhẹ biên `day_clear_recall` lên 4,5 % hoặc tinh chỉnh trọng số/regularization như trong `build_v2_recipe`, `α = 0,20` đã có thể đạt `night_rain` **95,00 %** với `day_clear_f1` **94,71 %**).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành?
  - Trong `cp5_mixing.json`, đường `corrupted_synth_test_recall` tăng đều đơn điệu theo `α` từ **60,61 %** (`α = 0`) lên đỉnh **95,15 %** tại `α = 0,85`. Nếu dùng nó làm thước đo phát hành, ta sẽ chọn `α = 0,85` vì model học khớp chính phân phối/nhiễu của ảnh tổng hợp trong tập test; nhưng thực tế trên dữ liệu thật tại `α = 0,85`, `day_clear_f1` đã sập xuống **81,52 %** (-16,28 %) và `day_occluded_recall` rớt xuống **77,78 %** (-16,67 %) do quên nhóm cũ (*catastrophic forgetting*). Tập kiểm định phát hành bắt buộc phải là **100 % dữ liệu thật và không rò rỉ**.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  1. **`B1` (`starter/audit.py` — `optimism_gap`):** Tính ngược dấu `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`. *Hậu quả:* báo độ thổi phồng âm khi thực tế đang bị rò rỉ dương, làm hiểu sai hướng tác động của scene leakage.
  2. **`B2` (`starter/label_trust.py` — `box_area`):** Nhân thẳng `(x2 - x1) * (y2 - y1)` mà không chặn dưới bằng `0.0`. *Hậu quả:* khi hai hộp rời nhau tạo hộp giao có cả `w < 0` và `h < 0`, tích hai số âm thành diện tích giao dương giả, khiến `box_iou > 0` cho hộp không chạm nhau và để lọt mẫu AI sinh lệch hộp qua cổng Label Trust.
  3. **`B3` (`starter/sim_adapt.py` — `channel_mean_std`):** Dùng `X.mean()` và `X.std()` không có `axis=0`, gộp toàn ma trận thành một scalar rồi điền chung cho cả 32 kênh. *Hậu quả:* phá hỏng chuẩn hóa theo từng chiều đặc trưng trong `estimate_real_gap` và `apply_targeted_dr`, không thu hẹp được Sim-to-Real gap.
  4. **`B4` (`starter/mixing.py` — `expected_calibration_error`):** Lấy trung bình cộng đều qua các bin không rỗng thay vì trung bình có trọng số theo `n_b / N`. *Hậu quả:* một bin rất thưa có 1 mẫu lệch lớn bị tính ngang hàng với bin hàng trăm mẫu, làm sai lệch chỉ số hiệu chuẩn `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** Thực đo xác nhận chia sai theo khung làm Recall `night_rain` tăng vọt ảo từ **56,67 %** (`honest`) lên **81,82 %** (`leaky`), tạo `optimism_gap = +25,15 điểm %` vì 100 % khung val rò rỉ cảnh.
  2. **Dự đoán 2 (Đúng):** Trộn bừa `gen_pool` chưa lọc ở `α = 0,30` đúng là không cứu được ca hiếm mà còn kéo tụt Recall `night_rain` từ **56,67 %** xuống **48,33 %** (-8,33 %), đồng thời đánh sập `day_clear_f1` từ **97,80 %** xuống **78,98 %** (-18,82 %) do 212/640 mẫu bị ảo giác nhãn.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 đạt danh nghĩa **852,0** lượt nhưng `ESS` thực chỉ là **215,27** (~25,3 %), và Recall `night_rain` chỉ lên được **73,33 %**, kém xa dữ liệu sạch + Targeted DR (`95–98,33 %`) vì không tăng đa dạng cảnh mới.
  4. **Dự đoán 4 (Đúng):** `targeted_dr` vượt trội rõ rệt trên dữ liệu thật (`night_rain = 98,33 %`, `macro_recall = 94,86 %`) so với `wide_dr` (`night_rain = 75,00 %`, `macro_recall = 89,31 %`) và `raw_sim` (`51,67 %`), chứng minh khớp thống kê log thật + đúng `dropout_p ≈ 25,1 %` hiệu quả hơn nhiều so với nhiễu quá gắt.
  5. **Dự đoán 5 (Đúng, kèm phát hiện sắc hơn):** Đúng như dự đoán, ở `α = 0,85`, cả `day_clear_f1` (**97,80 % → 81,52 %**), `day_clear_recall` (**98,89 % → 83,33 %**) và `day_occluded_recall` (**94,44 % → 77,78 %**) đều tụt mạnh, cảnh báo quên nhóm cũ; thêm vào đó, ngay từ `α = 0,10–0,20`, `day_clear_recall` đã chạm ngưỡng bảo vệ (`-4,44 %`) trước cả `day_clear_f1`, cho thấy cần theo dõi đồng thời cả F1 lẫn Recall trên nhóm bảo vệ.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Phát lại nhật ký thực tế (Log Replay) & Shadow Mode:** Chạy song song `det-v2` (từ `results/candidate_v2.json`) và `det-v1` trên log vận hành thật chưa từng thấy ở cả 4 lát cắt, đặc biệt kiểm tra độ ổn định theo chuỗi thời gian (tracking/flicker) và tỷ lệ phanh gấp giả (*false braking*) ở `day_clear` tại ngưỡng `0,35`.
  2. **Kiểm thử vòng kín (Closed-loop Simulation) trên kịch bản an toàn biên (safety-critical):** Đánh giá tác động của detector lên quyết định lập kế hoạch/điều khiển (thời gian va chạm TTC, khoảng cách dừng an toàn trong mưa đêm) vì cải thiện Recall khung đơn lẻ chưa chắc đủ nếu độ trễ hoặc báo động giả làm mất ổn định bộ điều khiển.
  3. **Cổng phát hành (Release Gate) & kế hoạch cải thiện tiếp:** Kiểm tra đồng thời các ngưỡng cứng (Recall `night_rain`, F1/FPR `day_clear`, `ECE <= 0,06`) và xem xét tích hợp công thức tổng quát hơn (như cân bằng lớp + Temperature Scaling trong `build_v2_recipe`) để nâng Recall `night_rain` lên > 90 % mà vẫn giữ tụt `day_clear` < 2,5 % trước khi triển khai thật.
