# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Tóm tắt cấu trúc bài lab, giải thích ý nghĩa thống kê của các chỉ số (Kish ESS, Targeted DR, ECE có trọng số, Temperature Scaling), gợi ý hướng cài đặt từng checkpoint CP1–CP5 và kiểm tra các ca biên;

## 2. Kiểm chứng độc lập

- Kiểm chứng mã nguồn & ca biên bằng unit test từng bước: Sau mỗi hàm tự viết ở CP1–CP5, tôi đều chạy độc lập python run.py check CP<n>, python run.py test và python evaluate.py (đạt 70,0/70,0 trên hai fixture P1, P2). Cụ thể:
    - Ở CP3 (starter/curation.py), khi tự cài select_informative_budget dùng math.floor, trình kiểm tra báo lỗi Could not find name math do file khởi tạo chưa import math; tôi đã tự rà soát lại phần import, bổ sung import math và xác minh bằng python run.py check CP3.
    - Ở CP1, CP2, CP4, CP5, tôi tự đối chiếu hành vi của 4 lỗi B1–B4 bằng các ca biên cụ thể (hộp rời nhau có x2 < x1, y2 < y1 trong box_area, ma trận khác thang đo giữa các kênh trong channel_mean_std, và trường hợp 9 mẫu/1 mẫu lệch bin trong expected_calibration_error ra đúng 0,23 thay vì 0,55).
- Kiểm chứng số liệu báo cáo từ kết quả thực đo trên MSHV = 2A202603853: Sau khi chạy python run.py all, tôi tự kiểm tra trực tiếp results/cp5_mixing.json và phát hiện một kết quả bất ngờ là selected_alpha = 0,0 (dù α = 0,10 và 0,20 đạt day_clear_f1 và nâng night_rain lên tới 95 %). Tôi tự đối chiếu lại công thức trong select_mix_ratio và xác minh rằng điều này hoàn toàn hợp lệ do day_clear_recall tụt 4,44 điểm % (98,89 % → 94,44 %), vượt nhẹ ngưỡng cứng max_day_drop = 4,0 % — từ đó phân tích trung thực đúng hiện tượng trên dữ liệu của mình thay vì phỏng đoán.