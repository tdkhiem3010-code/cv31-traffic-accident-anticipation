# Poster Khoa Học — CV-31 (Khổ A0 / A1 Dọc — 3 Cột)

> **Đề tài:** Dự báo sớm nguy cơ tai nạn giao thông từ video camera hành trình (*Vision-based Traffic Accident Anticipation*)
> **Nhóm 4:** Trần Đình Khiêm (1871020334) · Đinh Quang Huy (1871020308) | **Lớp:** CNTT 18-01 / IOT 18-01 | **Môn:** Thị giác máy tính

---

## HEADER (Toàn chiều ngang trên cùng)
- **Tiêu đề lớn:** DỰ BÁO SỚM NGUY CƠ TAI NẠN GIAO THÔNG TỪ VIDEO CAMERA HÀNH TRÌNH
- **Phụ đề:** *So sánh các kiến trúc nhân quả (CNN-LSTM, Online TSM, VideoMAE) & Đối chứng hàm mất mát cảnh báo sớm trên bộ dữ liệu Nexar (CVPRW 2025)*
- **Logo trường / QR Code:** Link GitHub Repo + Link Demo Web (Vercel) + Link Overleaf Paper.

---

## CỘT 1: BÀI TOÁN, DỮ LIỆU & QUY TẮC CHỐNG RÒ RỈ

### 1. Đặt vấn đề & Câu hỏi nghiên cứu
- Khác với *phát hiện tai nạn* (Vision-TAD — sau va chạm), **dự báo sớm tai nạn (Vision-TAA)** cần cảnh báo **trước mốc va chạm `time_of_event`** mà không nhìn thấy bất kỳ khung hình tương lai nào, đồng thời kiểm soát báo động giả (`FPR`).
- **RQ1:** Các kiến trúc thời gian (`CNN-LSTM`, `Online TSM`, `VideoMAE`) đánh đổi như thế nào giữa `AP` (tại 0.5s, 1.0s, 1.5s, 2.0s), thời gian cảnh báo sớm (`mTTA`, `TTA@R80`) và `FPR`?
- **RQ2:** Thay `BCE` bằng hàm mất mát cảnh báo sớm (`ExpLoss`, `AdaLEA`) kết hợp `Causal Temporal Attention` và hiệu chuẩn ngưỡng trên Val có cải thiện độ sớm & ổn định mà vẫn kiểm soát `FPR` không?

### 2. Bộ dữ liệu Nexar & Kiểm định chống rò rỉ
- **1.500 video HD (1280×720, 30 FPS)** cân bằng 50/50 (750 va chạm / 750 bình thường), `lead_time` trung vị **1.43s** (0.03s–4.47s).
- **Chia theo Video ID (`seed=42`):** Train 1.050 (525/525) · Val 225 (113/112) · Test 225 (112/113).
- **4 kiểm định chống rò rỉ đã xác minh:**
  1. Không trùng Video ID giữa các tập (`0` giao cắt).
  2. Dừng cắt tuyệt đối trước va chạm: `max(t_clip - t_event) = -0.050s (< 0)` trên 750/750 video.
  3. Khớp phân phối độ dài clip âm tính: `Length-only ROC-AUC = 0.505 (Train) / 0.509 (Val) / 0.473 (Test)`.
  4. Đóng băng hoàn toàn tập kiểm thử ngoài miền (`13` video thực tế) cho đánh giá cuối 1 lần duy nhất.
- **Hình 1:** Chèn `artifacts/metrics/eda_distributions.png`.

---

## CỘT 2: KIẾN TRÚC NHÂN QUẢ & KẾT QUẢ THỰC NGHIỆM (RQ1 & RQ2)

### 3. Sơ đồ hệ thống nhân quả (Causal Pipeline)
- **3 Baseline trên cùng `split.csv`:**
  1. **CNN-LSTM:** Đặc trưng ảnh tĩnh `ConvNeXt-Tiny` (10 FPS) + LSTM 1 chiều (nhân quả).
  2. **Online/Causal TSM:** `ResNet34` dịch 1/8 kênh **chỉ từ quá khứ** $t-1 \to t$ (5 FPS, end-to-end).
  3. **Causal Sliding-Window VideoMAE:** Cửa sổ trượt 16 khung hình quá khứ $[t-3.0\text{s}, t]$ qua `VideoMAE-base` (stride 0.5s) + đầu dự báo nhân quả.
- **Đối chứng RQ2 (6 cấu hình × 3 seed):** `BCE` vs `ExpLoss` vs `AdaLEA` × có/không `Causal Temporal Attention` (cửa sổ nhân quả 3.0s). Ngưỡng cảnh báo hiệu chuẩn **chỉ trên tập Validation**.

### 4. Bảng kết quả chính — RQ1 (Nexar Test, $N=225$)

| Mô hình | AP Tổng | mAP (4H) | AP@0.5s | AP@1.0s | AP@1.5s | AP@2.0s | mTTA | FPR@R80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: CNN-LSTM (BCE) | 68.62% | 67.32% | 69.19% | 67.74% | 66.52% | 65.81% | 3.314s | 54.9% |
| Baseline 2: Causal TSM (BCE) | 71.38% | 69.56% | 72.60% | 70.50% | 68.19% | 66.93% | 2.914s | 51.3% |
| **Baseline 3: VideoMAE + BCE** | **80.48%** | **70.73%** | **76.94%** | **71.88%** | 68.16% | 65.96% | 1.283s | **34.2%** |
| **VideoMAE + CausalAttn + AdaLEA** | 71.70% | 70.35% | 71.93% | 70.73% | **69.47%** | **69.28%** | **2.219s** | 54.0% |

### 5. Phát hiện nổi bật từ Ablation RQ2 (Mean ± SD, 3 seed)
- **Hình 2:** Chèn `report/paper/figures/fig_rq1_horizons_and_tradeoff.png` và `artifacts/metrics/rq2_ablation_comparison.png`.
- **Phát hiện 1:** Thêm `Causal Temporal Attention` đơn lẻ với `BCE` làm **giảm AP -7.44%** (`68.62% → 61.18%`) và tăng báo động giả (`FPR@R80: 54.9% → 64.9%`).
- **Phát hiện 2:** Khi ghép với hàm mất mát cảnh báo sớm:
  - Trên `ConvNeXt-Tiny`: `CausalAttn + AdaLEA` tăng `mTTA` lên **3.963s** (+0.65s) và giảm độ lệch chuẩn AP xuống `±1.41%`.
  - Trên `VideoMAE-base`: `CausalAttn + AdaLEA` tăng `mTTA` thêm **+0.94s** (`1.28s → 2.22s`), `TTA@R80` tăng **+1.16s** (`1.54s → 2.70s`) và đạt **`AP@2.0s` cao nhất (69.28%, +3.32%)**.

---

## CỘT 3: KIỂM THỬ NGOÀI MIỀN, PHẦN MỀM DEMO & KẾT LUẬN

### 6. Kiểm thử tổng quát hóa ngoài miền (`test_videos/` — 13 video độc lập)
- *(Điền bảng số liệu thật ngay sau khi chạy Bước 6: AP, AUC, Recall, FPR, Confusion Matrix & tốc độ FPS trên máy thật).*
- **Phân tích lỗi (Failure Cases):** Phân tích các ca khó (chuyển làn đột ngột, góc camera khác biệt, xe máy/scooter tốc độ cao, ánh sáng ngược).

### 7. Phần mềm dự đoán ADAS (Local + Web Vercel)
- **Kiến trúc triển khai:** Backend **FastAPI + PyTorch/ONNX** chạy local (xử lý luồng tiết kiệm RAM, xuất video MP4 gắn cảnh báo ADAS) kết nối giao diện **Next.js Web App** (triển khai trực tiếp trên **Vercel** từ GitHub).
- **Ảnh chụp giao diện:** Chụp màn hình Dashboard + Đường cong rủi ro thời gian thực + Frame cảnh báo sớm.

### 8. Kết luận & Tài liệu tham khảo chính
- Biểu diễn không-thời gian 3D (`VideoMAE`) vượt trội rõ rệt về độ chính xác (`80.48% AP`) và kiểm soát báo động giả (`34.2% FPR@R80`), trong khi kết hợp `CausalAttn + AdaLEA` tối ưu rõ rệt thời gian cảnh báo sớm và horizon xa (`2.0s`).
- Tài liệu chính: Chan et al. (ACCV 2016), Suzuki et al. (CVPR 2018), Lin et al. (ICCV 2019), Tong et al. (NeurIPS 2022), Fang et al. (IEEE Survey 2023), Moura et al. (CVPRW 2025 Nexar).
