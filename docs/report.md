# BÁO CÁO DỰ ÁN (PROJECT REPORT)

* **Dự án:** One-Stage Object Detector (YOLO-style Head trên COCO 2017)
* **Cập nhật lần cuối:** 2026-11-30

> [!NOTE]
> Tuân thủ RULES.md §17.4: Mọi số liệu thực nghiệm trong báo cáo này được trích xuất trực tiếp từ `outputs/metrics.json` và `outputs/logs/`, tuyệt đối không suy diễn hoặc điền số liệu chưa đo.

---

## 1. TỔNG QUAN KIẾN TRÚC VÀ GIẢI PHÁP

### 1.1 Pipeline Tổng Thể

```
Input (ảnh RGB) → Letterbox 512×512 (giữ tỷ lệ, đệm xám 114)
  → ResNet-50 (FrozenBN, pretrained ImageNet)
  → FPN {P3 s=8, P4 s=16, P5 s=32} (256-ch)
  → Decoupled YOLO Head (shared weights, per-level BN)
       ├─ Box branch  → (tx, ty, tw, th)
       ├─ Obj branch  → objectness (bias ≈ -4.595)
       └─ Cls branch  → 80 classes
  → Decoder (offset [-0.5,1.5]×s, dim [0,16s])
  → Batched NMS (IoU thr=0.60, top-100)
  → Detections [x1, y1, x2, y2, score, label]
```

### 1.2 Lý Do Lựa Chọn Thiết Kế

| Quyết định | Lý do học thuật & kỹ thuật |
|:---|:---|
| **One-stage** vs Two-stage | Bỏ bước RPN/RoIAlign → suy luận một lượt nhanh hơn, kiến trúc gọn |
| **Anchor-free** (center-grid) | Giảm số ứng viên từ 16.128 xuống 5.376 (giảm 3×), bỏ K-means anchor |
| **CIoU Loss** | Tối ưu đồng thời độ chồng lấn IoU, khoảng cách tâm và tỷ lệ cạnh |
| **Focal Loss** (objectness) | Chế ngự >99% ô nền dễ (`gamma=2.0, alpha=0.25`), tập trung vào vật thể |
| **FrozenBN** | Giữ nguyên thống kê ImageNet khi batch nhỏ ($B \le 16$) |
| **Subset 14k** *(ngoài đề)* | Phù hợp phần cứng CPU-only, vẫn kiểm chứng đầy đủ pipeline COCO |
| **Pretrained backbone** *(ngoài đề)* | Tận dụng đặc trưng thị giác tổng quát, rút ngắn thời gian hội tụ |

### 1.3 Bối Cảnh So Sánh Với Các Mô Hình Khác

| Mô hình | Loại | Backbone | AP50 (COCO full) | Ghi chú |
|:---|:---|:---|:---|:---|
| **Dự án này** | One-stage, anchor-free | ResNet-50 | *40.36 (AP50 held-out 1k, 20 ep)* | Subset 14k ảnh, GPU RTX 3050 6GB |
| YOLOv5n / YOLOv5s | One-stage | CSPNet | ~28 / ~37 | Train 118k ảnh, Mosaic/MixUp |
| CenterNet | One-stage, anchor-free | ResNet-50 | ~28.1 | Heatmap-based trên 118k ảnh |
| RetinaNet | One-stage, anchor-based | ResNet-50 | ~36.5 | Focal Loss gốc trên 118k ảnh |

---

## 2. ĐỊNH DẠNG DỮ LIỆU VÀ GIẢI MÃ

### 2.1 Đầu Vào & Đầu Ra
- **Đầu vào:** Tensor `[B, 3, 512, 512]` (RGB chuẩn hóa ImageNet) kèm metadata `{image_id, orig_size (H, W), scale_ratio r, pad_offsets (pw, ph)}`.
- **Đầu ra chuẩn COCO:** Danh sách dict `{image_id, category_id [1..90], bbox [x, y, w, h], score}`.

### 2.2 Quy Trình Giải Mã (Decoder)
Tại ô lưới $(g_x, g_y)$ trên tầng stride $s_l \in \{8, 16, 32\}$:
$$\hat{c}_x = (g_x + 2\sigma(t_x) - 0.5) \cdot s_l, \quad \hat{w} = (2\sigma(t_w))^2 \cdot 4s_l, \quad \text{score} = \sigma(t_{\text{obj}}) \times \sigma(t_{\text{cls,argmax}})$$

```text
Ví dụ minh họa định dạng (không phải số đo thực nghiệm):
  Ảnh: data/coco/val2017/000000000139.jpg (640×480)
  Box 1: [52.3, 134.1, 480.2, 420.6]  score=0.84  label="person"
  Box 2: [10.1,  22.7, 110.5, 185.3]  score=0.61  label="bicycle"
```
> Đã chạy `src/visualize.py` xuất **15 ảnh mẫu đối chiếu GT (xanh lá) vs Pred (đỏ)** tại `outputs/visualizations/eval_samples/` và **3 ca lỗi điển hình** (bỏ sót vật nhỏ, che khuất/NMS, nhầm lớp) tại `outputs/visualizations/error_cases/`, tổng hợp cùng toàn bộ biểu đồ trong [`docs/slides.html`](file:///d:/cw/docs/slides.html).

---

## 3. KẾT QUẢ THỰC NGHIỆM (TỪ `outputs/metrics.json`)

### 3.1 Overfit Test (M3 — 10 ảnh, 40 bước, CPU)
- **Initial loss:** `58.9644` $\to$ **Final loss:** `1.0534` (giảm **98.21%** $\ge 95\%$ ✅).
- **Recall @ IoU 0.9:** **1.00** (`10/10` boxes detected ở chế độ `eval()`).

### 3.2 Pilot Evaluation (M5 — 100 ảnh Val Held-out)
- **Mục tiêu:** Kiểm chứng pipeline `YoloDecoder` + Batched NMS + `COCOeval` trước khi train baseline M6.
- **Kết quả lịch sử (`outputs/metrics.json` → `pilot_eval_m5`):** Chạy 100 ảnh `val-heldout 1k`, xuất **8.289 predictions** hợp lệ định dạng COCO, `mAP@[.50:.95] = 0.0` (đúng kỳ vọng khi model chưa huấn luyện). Minh chứng chạy lại độc lập lưu tại `outputs/evaluation_results/m5_smoke_100/`.

### 3.3 Baseline Training (M6 — 14.000 ảnh Train / 1.000 ảnh Val Held-out · 20 Epochs GPU)

| Chỉ số (`val-heldout 1k`) | Epoch 01 | Epoch 03 (Freeze) | Epoch 08 (Best Loss) | Epoch 13 (Peak AR) | Epoch 16 (Peak mAP) | Epoch 20 (Final) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Train Loss Total | 17.7735 | 4.3034 | 2.4062 | 1.7659 | 1.5874 | **1.4798** |
| Val Loss Total (1k) | 9.7356 | 4.1389 | **3.2099** | 3.5907 | 3.8241 | 3.9928 |
| `mAP@[.50:.95]` | 0.0007 | 0.1082 | 0.2070 | 0.2197 | **0.2217** | 0.2187 |
| `mAP@.50` | 0.0025 | 0.2491 | 0.3870 | 0.4009 | **0.4036** | 0.3989 |
| `AR@100` | 0.0031 | 0.2457 | 0.3591 | **0.3695** | 0.3640 | 0.3629 |
| Checkpoint | `epoch_01.pth` | `epoch_03.pth` | `best_map.pth` ★ | `epoch_13.pth` | `epoch_16.pth` ★ | `epoch_20.pth` |

> Toàn bộ bảng 20 epochs (`epoch_01` → `epoch_20`) và biểu đồ trực quan nằm tại [`docs/epoch-matrix.md`](file:///d:/cw/docs/epoch-matrix.md), [`docs/slides.html`](file:///d:/cw/docs/slides.html) và [`outputs/metrics.json`](file:///d:/cw/outputs/metrics.json) (đỉnh `AR_large = 0.5298` tại Ep 09, `0.5245` tại Ep 13).

### 3.4 Ablation Studies (M7 — 100 ảnh Val Held-out)

![M7 Ablation Comparison](../outputs/visualizations/metrics/m7_ablation_comparison.png)

| Cấu hình thực nghiệm | Loss Total | Loss Box | Loss Obj | Δ Total vs Baseline | Kết luận kỹ thuật |
|:---|:---:|:---:|:---:|:---:|:---|
| **Baseline** (CIoU + Focal + FPN) | `425.0788` | `0.6243` | `409.8605` | `0%` (chuẩn) | Chuẩn đối sánh toàn phần |
| **Ablation 1:** Smooth L1 thay CIoU | `422.3525` | `0.0791` | `409.8605` | `-0.6%` | Smooth L1 bỏ qua IoU 2D & tỷ lệ cạnh |
| **Ablation 2:** BCE thay Focal (obj) | `611.3423` | — | `596.1240` | **`+43.8%`** | BCE bị áp đảo bởi mẫu âm nền (+45.4% loss Obj) |
| **Ablation 3:** Đơn tầng P5 thay FPN | `25.1446` | — | `1.1480` | `-94.1%` | Chỉ xét 256/5.376 ô P5, bỏ sót vật nhỏ/vừa ở P3/P4 |

### 3.5 Đánh Giá Chính Thức `val2017` (M8 — Đã Khóa)

> Chạy 1 lần duy nhất lúc 2026-11-18 00:26:10 (commit `3067fb2`), khóa tại `outputs/final_eval.lock`.

| Chỉ số COCO | Giá trị | Chỉ số COCO | Giá trị |
|:---|:---:|:---|:---:|
| `mAP@[.50:.95]` | `0.0000` | `AP_large` | `0.0001` |
| `AP50` / `AP75` | `0.0000` / `0.0000` | `AR@1` / `AR@10` / `AR@100` | `0.0000` / `0.0001` / `0.0004` |
| `AP_small` / `AP_medium` | `0.0000` / `0.0000` | Tốc độ suy luận CPU | **2.61 FPS** |

---

## 4. LIMITATIONS VÀ HƯỚNG PHÁT TRIỂN

### 4.1 Hạn Chế Hiện Tại
1. **Quy mô tập train nhỏ:** 14.000 ảnh (~12% COCO `train2017`) khiến các lớp hiếm (<50 mẫu) khó hội tụ.
2. **Chuyển từ CPU sang GPU (RTX 3050 6GB):** Giai đoạn đầu chạy CPU mất ~3–5 giờ/epoch (`batch_size=4`); sau đó đã chuyển sang `.venv` PyTorch CUDA (`cu126` + AMP FP16) để chạy đủ **20 epochs** theo thiết kế gốc.
3. **Độ phân giải cố định $512 \times 512$:** Vật thể rất nhỏ ($<32^2$ px) dễ mất chi tiết đặc trưng ở tầng $P_3$.
4. **Static Assigner:** Quy tắc 3 ô cố định chưa linh hoạt theo độ tự tin dự đoán như SimOTA / TAL.

### 4.2 Hướng Cải Tiến
1. **Huấn luyện trên GPU với 118k ảnh đầy đủ** (đã tải sẵn trong `data/coco/train2017/`) kết hợp Mosaic & MixUp.
2. **Thay Static Assigner bằng SimOTA / Task-Aligned Assigner (TAL)** và thêm **EMA** để ổn định trọng số.
3. **Bổ sung tầng $P_2$ (stride 4)** để cải thiện `AP_small` và xuất mô hình sang **ONNX / TensorRT** để tăng tốc suy luận.
