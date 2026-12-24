# CV-31: Dự báo sớm nguy cơ tai nạn giao thông từ video camera hành trình

> **Vision-based Traffic Accident Anticipation on Real-World Dashcam Videos (Nexar CVPRW 2025 + Real-Time Hybrid ADAS)**
> Nhóm 4 — **Trần Đình Khiêm** (1871020334) & **Đinh Quang Huy** (1871020308) | Khoa CNTT, Trường Đại học Đại Nam

## 1. Mục tiêu & Câu hỏi nghiên cứu

- **RQ1:** Trên bộ video camera hành trình thực tế **Nexar** ($N=1{,}500$, tuyệt đối không lộ khung hình sau va chạm), các kiến trúc thời gian (`CNN-LSTM`, `Causal TSM`, `VideoMAE-base`) đánh đổi như thế nào giữa `AP`, `AP@0.5s..2.0s`, thời gian cảnh báo sớm (`mTTA`, `TTA@R80`) và tỷ lệ báo động giả (`FPR`)?
- **RQ2:** Việc thay hàm mất mát `BCE` bằng hàm mất mát cảnh báo sớm (`ExpLoss`, `AdaLEA`) kết hợp `Causal Temporal Attention` và hiệu chuẩn ngưỡng theo `FPR` trên Validation cải thiện độ ổn định và độ sớm như thế nào?
- **Triển khai thời gian thực (Hybrid ADAS / C08):** Kết hợp `YOLO11s (imgsz=960)` + `ByteTrack` + ước lượng khoảng cách/Ego-TTC + dự báo va chạm cặp xe `V2V` + mô hình học sâu `Causal TSM` (FP16) chạy trực tiếp trên **RTX 2060 (~24–32 ms/khung, ~32 FPS qua WebSocket)**.

## 2. Quy tắc chống rò rỉ dữ liệu (Strict Protocol)

1. **Chia tập theo Video ID:** `70% Train (1.050) / 15% Val (225) / 15% Test (225)` (`seed=42`, `artifacts/splits/split.csv`), stratified theo `target` & phân vị `lead_time`.
2. **Không lộ khung hình tương lai:** Mọi video dương tính dừng nghiêm ngặt tại `t <= time_of_event - 0.05s` (kiểm chứng `max(clip_end - time_of_event) = -0.0500s`).
3. **Khớp phân phối độ dài clip:** Độ dài clip âm tính lấy mẫu khớp clip dương tính (`Length-only AUC`: Train `0.5048`, Val `0.5089`, Test `0.4732`).
4. **Tập kiểm thử ngoài miền (`test_videos/`):** 13 video thực tế (8 tai nạn, 5 bình thường) đóng băng hoàn toàn trong `.gitignore`, chỉ đánh giá 1 lần sau khi chốt mô hình và ngưỡng.

## 3. Cấu trúc thư mục

```text
├── configs/cv31_protocol.json   # Cấu hình thực nghiệm chuẩn (Kaggle & Local)
├── src/                         # Core PyTorch (models, losses, metrics, inference, online_streamer, adas_object_engine)
├── notebooks/                   # 4 Kaggle Notebooks (01 EDA/Cache, 02 CNN-LSTM & RQ2, 03 Causal TSM, 04 VideoMAE)
├── scripts/                     # Đồng bộ kết quả Kaggle, sinh bảng/hình Overleaf, đánh giá Cross-Domain
├── artifacts/                   # splits/ & metrics/ (checkpoint .pt/.onnx giữ local/Kaggle)
├── backend/                     # FastAPI GPU server (/ws/adas, /ws/live, /api/predict)
├── web/                         # Next.js 15 + Tailwind UI (deploy Vercel)
└── report/                      # Bài báo Overleaf (report/paper/) & Poster (report/poster/)
```

## 4. Chạy Local (RTX 2060) & Chia sẻ Demo từ xa qua Vercel

```powershell
# 1. Cài phụ thuộc Python (PyTorch CUDA + FastAPI + YOLO11 + Transformers)
pip install -r requirements.txt

# 2. Chạy cả Backend GPU (127.0.0.1:8000) và Web UI (localhost:3000)
.\start_local_app.ps1
```

**Chia sẻ bản Vercel để người khác upload video phân tích trực tiếp bằng GPU máy bạn:**
1. Mở terminal và tạo đường hầm HTTPS miễn phí trỏ tới Backend đang chạy:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
2. Gửi link Vercel kèm tham số `?api=`:
   ```text
   https://cv31-traffic-accident-anticipation.vercel.app/?api=https://<ten-tunnel>.trycloudflare.com
   ```
   (Nếu mở link Vercel không kèm `?api=`, người xem vẫn xem đầy đủ Bảng Benchmark RQ1/RQ2, Cross-Domain và Trình khám phá đường cong rủi ro Nexar.)
