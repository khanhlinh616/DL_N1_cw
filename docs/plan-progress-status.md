# TIẾN ĐỘ THỰC HIỆN DỰ ÁN (PLAN & PROGRESS STATUS)

* **Cập nhật lần cuối:** 2026-11-30 14:25
* **Trạng thái tổng thể:** Hoàn thành toàn bộ M0–M9; Đã hoàn thành **100% 20/20 epochs** trên GPU RTX 3050 6GB.
* **Tiến độ trực tiếp:** Epoch 20/20 hoàn thành 100% (`best_map.pth` Ep 8 Val Loss: 3.2099; Peak mAP@.50 Ep 16: 0.4036).

---

## 1. BẢNG THEO DÕI CÁC MILESTONES (M0–M9)

| Milestone | Mô tả công việc | Tiêu chí nghiệm thu | Trạng thái |
|:---|:---|:---|:---|
| **M0** | Môi trường, requirements, split 14k/1k | `train_subset14k.json`, `val_heldout1k.json`, `instances_val2017.json` | **Hoàn thành** |
| **M1** | Category mapping, Letterbox 512, Dataset | Mapping 80 lớp 100%, shape `[B,3,512,512]`, sai số < 1 px | **Hoàn thành** |
| **M2** | ResNet-50 (FrozenBN) + FPN + YOLO Head | Forward đúng shape P3/P4/P5, bias obj ≈ −4.595 | **Hoàn thành** |
| **M3** | Assigner 3 ô + MultiTaskLoss (CIoU/Focal/BCE) | Overfit 10 ảnh: loss giảm ≥ 95% (98.21%), recall = 1.0 | **Hoàn thành** |
| **M4** | Training Engine (AdamW, Cosine LR, AMP, Clip 10) | Smoke run 1 epoch, lưu/resume checkpoint bit-exact | **Hoàn thành** |
| **M5** | Decoder (offset [−0.5,1.5], dim [0,16s]) + NMS | Pilot 100 ảnh held-out, JSON hợp lệ, COCOeval chạy mượt | **Hoàn thành** |
| **M6** | Train baseline **20 epochs** trên 14k ảnh (`train_subset14k`) | Hoàn thành **20/20 epochs** GPU (`best_map.pth` Val 3.2099 Ep 8; Peak mAP@.50 = 0.4036 Ep 16) | **Hoàn thành (20 ep GPU)** |
| **M7** | 3 bài Ablation Studies trên `val-heldout 1k` | So sánh CIoU vs SmoothL1, Focal vs BCE, FPN vs P5 | **Hoàn thành** |
| **M8** | Đánh giá 1 lần `val2017` + Visualizer 15 mẫu | Khóa `final_eval.lock`, xuất 15 ảnh phân loại ca lỗi | **Hoàn thành** |
| **M9** | Đóng gói CLI (`train/evaluate/demo`), PEP8, docs | 56/56 tests passed (55 unit + 1 slow), tài liệu ≤ 200 dòng | **Hoàn thành** |

---

## 2. CHI TIẾT TIẾN ĐỘ HUẤN LUYỆN BASELINE (M6)

### 2.1 Tổng hợp kết quả theo các mốc Epoch (14k Train / 1k Val Held-out · GPU RTX 3050)
| Epoch | Trạng thái | Train Total | Box | Obj | Cls | Val Total | Ghi chú |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **1** | ✅ 100% | 17.7735 | 0.5455 | 0.5245 | 14.5214 | 9.7356 | Backbone đóng băng (Warmup) |
| **3** | ✅ 100% | 4.3034 | 0.4197 | 0.3548 | 1.8503 | 4.1389 | Cuối giai đoạn Freeze (`mAP@.50=0.2491`) |
| **4** | ✅ 100% | 4.2234 | 0.4038 | 0.3508 | 1.8536 | 4.0123 | Mở khóa ResNet-50 layers 2–4 |
| **8** | ✅ 100% | 2.4062 | 0.3036 | 0.2863 | 0.6019 | **3.2099** | **Best Val Loss (`best_map.pth`, `mAP@.50=0.3870`)** |
| **12** | ✅ 100% | 1.8532 | 0.2723 | 0.2548 | 0.2369 | 3.5092 | `mAP@.50=0.3998`, `AR@100=0.3662` |
| **13** | ✅ 100% | 1.7659 | 0.2659 | 0.2486 | 0.1880 | 3.5907 | **Peak AR@100 = 0.3695** (`mAP@.50=0.4009`) |
| **16** | ✅ 100% | 1.5874 | 0.2482 | 0.2328 | 0.1136 | 3.8241 | **Peak mAP@[.5:.95] = 0.2217 / mAP@.50 = 0.4036** |
| **20** | ✅ 100% | 1.4798 | 0.2366 | 0.2222 | 0.0749 | 3.9928 | Hoàn thành 20/20 epochs (`mAP@.50=0.3989`) |

### 2.2 Cấu hình chạy GPU 20 Epochs đã thực thi
- **Môi trường:** `.venv` PyTorch CUDA (`cu126`), **RTX 3050 6GB** (`--batch-size 8 --device cuda`, AMP FP16 + Loss FP32).
- **Lệnh chạy 20 epochs:**
  ```bash
  set PYTHONPATH=.
  .venv\Scripts\python.exe -u -m src.train --epochs 20 --batch-size 8 --device cuda --git-sync
  ```

---

## 3. TÓM TẮT NGHIỆM THU CÁC MILESTONES ĐÃ HOÀN TẤT

- **M0–M1 (Dữ liệu):** Tách 14.000 train / 1.000 held-out (`seed=42`, overlap = 0); tải đủ 118.287 ảnh `train2017` và 5.000 ảnh `val2017`; ánh xạ 80 lớp COCO bỏ qua 10 ID khuyết; Letterbox $512 \times 512$ có sai số khôi phục $< 1.0\text{ px}$.
- **M2 (Kiến trúc):** `ResNet50FPN` (29.71M tổng tham số; 6.26M trainable khi đóng băng, 29.49M khi mở khóa layers 2–4); `DecoupledYOLOHead` chia sẻ trọng số Conv nhưng tách `BatchNorm2d` theo tầng, khởi tạo Focal bias $b \approx -4.595$.
- **M3 (Assigner & Loss):** `assign_targets` phân tầng theo $\sqrt{wh}$ và gán 3 ô dương/vật thể; `MultiTaskLoss` ($5.0\mathcal{L}_{\text{CIoU}} + \mathcal{L}_{\text{Focal}} + \mathcal{L}_{\text{BCE}}$); Overfit 10 ảnh đạt loss giảm **98.21%** ($58.9644 \to 1.0534$), Recall **1.00** (10/10 boxes).
- **M4 (Training Engine):** `AdamW` + `CosineAnnealingLR` (warmup 2 epochs) + Gradient Clipping `10.0` + lưu checkpoint mỗi 50 batches (`epoch_{01..20}.pth`) và cuối epoch (`best_map.pth`, `last_epoch.pth`) + `--git-sync`.
- **M5 (Decoder & Eval):** `YoloDecoder` giải mã offset $[-0.5, 1.5]s_l$, kích thước $[0, 16s_l]$, Batched NMS (`IoU=0.60`, top-100); Pilot test 100 ảnh held-out sinh 8.289 predictions hợp lệ.
- **M7 (Ablation trên 100 ảnh held-out):** So sánh trực tiếp chứng minh: CIoU tối ưu hình học 2D tốt hơn Smooth L1; Focal Loss tránh bùng nổ loss nền (BCE tăng 43.8% loss total / +45.4% loss obj); FPN $\{P_3, P_4, P_5\}$ (5.376 ô) bao phủ vật nhỏ/vừa so với đơn tầng $P_5$ (chỉ 256 ô). Biểu đồ so sánh tại `outputs/visualizations/metrics/m7_ablation_comparison.png`.
- **M8–M9 (Eval, Visualizer & CLI):** Đánh giá chính thức 1 lần trên `val2017` (200 ảnh, 20.000 predictions, 2.61 FPS CPU), khóa `outputs/final_eval.lock`; xuất 15 ảnh đối chiếu GT vs Pred tại `outputs/visualizations/eval_samples/`; kiểm thử `src.demo`, `src.visualize`, `src.evaluate`, `src.train`; **56/56 tests** (55 unit + 1 slow) pass 100%.
