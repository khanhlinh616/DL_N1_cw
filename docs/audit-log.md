# NHẬT KÝ KIỂM TOÁN VÀ ĐÁNH GIÁ (AUDIT LOG)

* **Mục đích:** Ghi nhận minh bạch mọi lần chạy đánh giá chính thức (đặc biệt là `val2017`) và lịch sử các mốc cấu hình / huấn luyện thực tế theo RULES.md §17.3.
* **Quy tắc bất biến:** Không xóa hoặc chỉnh sửa sai lệch lịch sử đánh giá đã khóa.

---

## 1. QUY CHẾ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ ĐỘC LẬP (`val2017`)

1. Phát triển mô hình, chọn checkpoint và chạy ablation studies **chỉ được phép** dùng tập `val-heldout 1k`.
2. Tập `val2017` (5.000 ảnh) chỉ được đánh giá **đúng 1 lần duy nhất** ở Milestone M8.
3. Khi chạy `python -m src.evaluate --dataset val2017 --final`:
   - Hệ thống tự động tạo file khóa `outputs/final_eval.lock`.
   - Tự động ghi 1 bản ghi vào Bảng Nhật ký bên dưới.
   - Mọi lần chạy lại sau khi đã có file khóa đều bị từ chối với mã lỗi `1`.

---

## 2. BẢNG NHẬT KÝ ĐÁNH GIÁ CHÍNH THỨC (AUDIT RECORDS)

| Thời gian | Commit | Checkpoint | Tập dữ liệu | Config | mAP@[.5:.95] | Trạng thái | Ghi chú |
|:---|:---|:---|:---|:---|:---:|:---|:---|
| 2026-11-18 00:26:10 | `3067fb2` | `outputs/checkpoints/best_map.pth` | `val2017` (200/5k) | Baseline | `0.0000` | COMPLETED | Official Milestone M8 Evaluation (đã khóa) |

---

## 3. THỐNG KÊ CHECKPOINT ĐÃ LƯU (`outputs/checkpoints/`)

| Tệp Checkpoint | Thời điểm lưu | Dung lượng | Nội dung / Trạng thái |
|:---|:---|---:|:---|
| `epoch_01.pth` → `epoch_03.pth` | 2026-11-28 | 161.7 MB | GPU Freeze backbone (Ep 01–03; Ep 03 `mAP@.50 = 0.2491`) |
| `epoch_04.pth` → `epoch_07.pth` | 2026-11-28 | 339.0 MB | GPU Unfreeze L2–4 (Val Loss giảm `4.0123 → 3.6957`) |
| `best_map.pth` (Epoch 08) | 2026-11-30 | 339.0 MB | **Best Val Loss = 3.2099** (`mAP@.50 = 0.3870`) |
| `epoch_08.pth` → `epoch_20.pth` | 2026-11-30 | 339.0 MB | Hoàn thành 20/20 epochs (Peak AR Ep 13 `0.3695`, Peak mAP Ep 16 `0.4036`) |
| `last_epoch.pth` (Epoch 20) | 2026-11-30 | 339.0 MB | Checkpoint epoch hoàn chỉnh cuối cùng (Train `1.4798` / Val `3.9928`) |

> *Ghi chú:* Các checkpoint giai đoạn thử nghiệm CPU trước đây (`epoch_1..4` ngày 21–27/11) đã được lưu trữ tách riêng tại `outputs/archive_cpu_run/`.

---

## 4. LỊCH SỬ CÁC MỐC PHÁT TRIỂN VÀ PHIÊN HUẤN LUYỆN

- **2026-11-14 (M0–M2):** Chia cố định 14k train / 1k held-out (`seed=42`, overlap = 0); cài đặt Letterbox 512 ($\Delta < 1\text{ px}$); hoàn thiện ResNet-50 FrozenBN + FPN + Decoupled Head ($b \approx -4.595$).
- **2026-11-15 (M3–M5):** Cài đặt Assigner 3 ô + MultiTaskLoss (Overfit 10 ảnh giảm 98.21%, Recall 1.0); Training Engine + smoke run; Decoder + Batched NMS + pilot 100 ảnh held-out (8.289 predictions); tải đủ 118.287 ảnh `train2017`.
- **2026-11-16 (M6 & Sync):** Bắt đầu train baseline 14k trên CPU; hợp nhất nhánh lịch sử DL Team 1 (`952fd34`), gắn tag M0–M6 và đồng bộ nhánh `main`.
- **2026-11-18 (M7–M8):** Chạy 3 bài Ablation trên `val-heldout 1k` (CIoU, Focal, FPN); chạy đánh giá chính thức duy nhất trên `val2017` và khóa `outputs/final_eval.lock`.
- **2026-11-21 → 2026-11-27 (Thử nghiệm CPU Ep 1–4):** Hoàn tất Ep 1–3 CPU (best val `4.1814`) và chạy thử Ep 4 tới 60.4% (đã chuyển vào `outputs/archive_cpu_run/`).
- **2026-11-28 → 2026-11-30 (Huấn luyện 20 Epochs GPU · RTX 3050 6GB):** Chạy hoàn chỉnh **Epoch 01 → Epoch 20** (`batch_size=8`, AMP FP16): đạt `best_map.pth` ở Ep 08 (`Val = 3.2099`), Peak `AR@100 = 0.3695` ở Ep 13, Peak `mAP@.50 = 0.4036` ở Ep 16.
- **2026-11-30 (Eval & Tổng kết):** Đánh giá COCOeval trọn vẹn 20/20 epochs trên `val-heldout 1k`, chuẩn hóa tên tệp `epoch_01→20`, vẽ 5 biểu đồ, xuất 3 ca lỗi (`error_cases/`), dựng 20 slides (`docs/slides.html`), chạy lại `03_project_report.ipynb` và `56/56` pytest PASS.
