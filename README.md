# YOLO-style One-Stage Object Detector — ResNet-50 + FPN trên COCO 2017

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-EE4C2C?logo=pytorch)
![Dataset](https://img.shields.io/badge/Dataset-COCO%202017-00BFFF)
![Tests](https://img.shields.io/badge/Tests-56%2F56%20passed-brightgreen)

## Overview

Bộ phát hiện đối tượng one-stage end-to-end theo phong cách YOLO: dùng **ResNet-50 (FrozenBN) + FPN** làm backbone/neck, kết hợp **Decoupled YOLO Head**, bộ gán nhãn **Anchor-free**, hàm mất mát **CIoU + Focal + BCE**, và bộ giải mã **Batched NMS** tích hợp **COCOeval**. Dự án huấn luyện **20 epochs trên GPU RTX 3050 6GB** (AMP FP16) với tập con **14.000 ảnh** MS COCO 2017 và tách riêng **1.000 ảnh val-heldout** để chống rò rỉ dữ liệu.

## Features

- **Backbone & Neck:** ResNet-50 pretrained ImageNet (`FrozenBatchNorm2d`) + FPN `{P3, P4, P5}` cố định 256 kênh (`29.71M` tổng tham số).
- **Decoupled Head:** Tách 3 nhánh Box, Objectness (khởi tạo Focal bias $b \approx -4.595$), Class (80 lớp COCO); chia sẻ trọng số Conv nhưng tách BatchNorm theo tầng.
- **Anchor-Free Assigner & Loss:** Gán tối đa 3 ô dương gần tâm/vật thể; hàm loss $5.0\,\mathcal{L}_{\text{CIoU}} + 1.0\,\mathcal{L}_{\text{Focal\_obj}} + 1.0\,\mathcal{L}_{\text{BCE\_cls}}$.
- **Training Engine:** `AdamW` + `CosineAnnealingLR` (warmup 2 epochs), Gradient Clipping `10.0`, đóng băng backbone 3 epoch đầu và mở khóa `layer2–4` từ Epoch 4.
- **Checkpoint & Sync:** Lưu checkpoint mỗi 50 batches (`epoch_{01..20}.pth`), hỗ trợ resume chính xác từng batch và tự đồng bộ GitHub qua `--git-sync`.
- **CLI đầy đủ:** `train`, `evaluate`, `demo`, `visualize`, `ablation`.

## Architecture

```text
Input [B, 3, 512, 512] (Letterbox)
  → ResNet-50 (FrozenBN) → FPN {P3 s=8, P4 s=16, P5 s=32} (256-ch)
  → Decoupled Head (Box [4], Obj [1], Cls [80])
  → Decoder (offset [-0.5, 1.5]×s, dim [0, 16s]) → Batched NMS (IoU 0.60, top-100)
```

| Thành phần | Chi tiết kỹ thuật |
|:---|:---|
| Backbone / Neck | ResNet-50 `FrozenBatchNorm2d` + FPN P3/P4/P5 (5.376 ô lưới) |
| Head / Assigner | Decoupled Head (b ≈ −4.595), Anchor-free 3 ô dương/vật thể |
| Loss / Optimizer | 5×CIoU + 1×Focal + 1×BCE; AdamW (`lr=1e-3`) + CosineAnnealingLR |
| Decoder / NMS | Score = σ(obj)×σ(cls) ≥ 0.05; Batched NMS theo lớp, khôi phục ảnh gốc |

## Project Structure

```text
DL_N1_cw/
├── configs/          # YAML configs (base, dataset, model)
├── data/coco/        # Dữ liệu COCO 2017 (không commit — xem .gitignore)
├── docs/             # Tài liệu kỹ thuật, báo cáo, nhật ký & tiến độ
├── outputs/          # Checkpoints, logs, eval & viz (không commit)
├── src/
│   ├── core/         # assigner.py, decoder.py, loss.py
│   ├── data/         # category_mapper.py, dataset.py, download_data.py, transforms.py
│   ├── models/       # backbone_fpn.py, yolo_head.py, detector.py
│   ├── utils/        # box_ops.py, config.py, logger.py
│   └── {train,evaluate,demo,visualize,ablation}.py
├── tests/            # 14 tệp test_*.py + verify_split.py (55 unit + 1 slow)
├── requirements.txt
└── RULES.md
```

## Requirements & Installation

- **Môi trường:** Python 3.10+, PyTorch 2.0+ (CPU/CUDA), tối thiểu ~19 GB ổ đĩa cho COCO 2017 (`val2017` + `annotations` + `train2017`).

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="."   # PowerShell (Windows) | CMD: set PYTHONPATH=.
```

## Usage

```bash
set PYTHONPATH=.

# Huấn luyện: smoke test / baseline 20 epochs GPU (batch 8, AMP FP16) / resume
.venv\Scripts\python.exe -m src.train --epochs 1 --batch-size 2 --max-images 8
.venv\Scripts\python.exe -u -m src.train --epochs 20 --batch-size 8 --device cuda --git-sync
.venv\Scripts\python.exe -u -m src.train --epochs 20 --batch-size 8 --device cuda --resume outputs/checkpoints/last_epoch.pth --git-sync

# Đánh giá nội bộ (held-out 1k) & đánh giá chính thức (val2017 — đã khóa sau M8)
python -m src.evaluate --dataset heldout --batch-size 8
python -m src.evaluate --dataset val2017 --final

# Demo 1 ảnh, trực quan hóa 15 mẫu & chạy ablation
python -m src.demo --image data/coco/val2017/000000000139.jpg --checkpoint outputs/checkpoints/best_map.pth
python -m src.visualize --predictions outputs/evaluation_results/predictions_heldout.json --num-samples 15
python -m src.ablation --checkpoint outputs/checkpoints/best_map.pth --max-images 100
```

## Testing

```bash
set PYTHONPATH=.
python -m pytest -m "not slow"   # 55 unit tests nhanh (55/55 passed)
python -m pytest                 # Đầy đủ 56/56 tests (gồm 1 slow overfit test)
```

## Milestones Status (M0–M9)

| Mốc | Nội dung chính | Trạng thái |
|:---|:---|:---|
| **M0–M1** | Split 14k/1k (`seed=42`), Category mapping 80 lớp, Letterbox $512^2$ ($\Delta < 1$ px) | ✅ Hoàn thành |
| **M2–M3** | ResNet-50 (FrozenBN) + FPN + Decoupled Head; Assigner 3 ô + MultiTaskLoss (Overfit 98.21%) | ✅ Hoàn thành |
| **M4–M5** | Training Engine (`AdamW`, Cosine LR, resume, `--git-sync`); Decoder + Batched NMS + Pilot 100 ảnh | ✅ Hoàn thành |
| **M6** | Baseline 14k (**20 epochs GPU**): `best_map.pth` Ep 08 (**3.2099**); Peak `mAP@.50 = 0.4036` (Ep 16) | ✅ Hoàn thành |
| **M7** | 3 bài Ablation Studies trên `val-heldout 1k` (CIoU, Focal Loss, FPN) | ✅ Hoàn thành |
| **M8–M9** | Final Eval `val2017` (khóa `final_eval.lock`), Visualizer + 3 ca lỗi, CLI & 56/56 tests | ✅ Hoàn thành |

## Checkpoint Status & Results

### Trạng thái Checkpoint hiện tại (`outputs/checkpoints/`)
- `best_map.pth`: Lưu tại **Epoch 08** (Val Loss tốt nhất: **3.2099**, `mAP@.50 = 0.3870`, `mAP@[.50:.95] = 0.2070`).
- `epoch_01.pth` → `epoch_20.pth` & `last_epoch.pth`: Đầy đủ 20 checkpoints GPU hoàn chỉnh; Peak `AR@100 = 0.3695` tại **Epoch 13**, Peak `mAP@.50 = 0.4036` / `mAP@[.50:.95] = 0.2217` tại **Epoch 16**.

### M3 — Overfit Test (10 ảnh, 40 bước, CPU)
| Initial Loss | Final Loss | Mức giảm Loss | Recall @ IoU 0.9 |
|:---:|:---:|:---:|:---:|
| 58.9644 | 1.0534 | **98.21%** | **1.00** (10/10 boxes) |

### M6 — Baseline Training (14k Train / 1k Val Held-out · 20 Epochs GPU RTX 3050 6GB)
| Epoch | Backbone | Train Loss | Val Loss (1k) | `mAP@[.5:.95]` | `mAP@.50` | `AR@100` | Ghi chú |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|
| 01 | Frozen | 17.7735 | 9.7356 | 0.0007 | 0.0025 | 0.0031 | Warmup (`epoch_01.pth`) |
| 03 | Frozen | 4.3034 | 4.1389 | 0.1082 | 0.2491 | 0.2457 | Cuối Freeze (`epoch_03.pth`) |
| 08 | Unfrozen L2–4 | 2.4062 | **3.2099** | 0.2070 | 0.3870 | 0.3591 | **Best Val Loss (`best_map.pth`)** |
| 13 | Unfrozen L2–4 | 1.7659 | 3.5907 | 0.2197 | 0.4009 | **0.3695** | **Peak AR@100** (`epoch_13.pth`) |
| 16 | Unfrozen L2–4 | 1.5874 | 3.8241 | **0.2217** | **0.4036** | 0.3640 | **Peak mAP** (`epoch_16.pth`) |
| 20 | Unfrozen L2–4 | **1.4798** | 3.9928 | 0.2187 | 0.3989 | 0.3629 | Final (`epoch_20.pth`, `last_epoch.pth`) |

### M7 — Ablation Study (100 ảnh held-out) & M8 — Final Eval (`val2017`, đã khóa)
- **M7 Ablation:** Full Pipeline (`425.08`) vs Smooth L1 (`422.35`, thiếu hình học 2D) vs BCE (`611.34`, tăng 43.8% loss total) vs Single-scale P5 (`25.14`, chỉ xét 256/5.376 ô P5). Xem biểu đồ tại `outputs/visualizations/metrics/m7_ablation_comparison.png`.
- **M8 Final Eval (`outputs/final_eval.lock`):** 200 ảnh / 20.000 predictions — `mAP@[.50:.95] = 0.0`, `AP_large = 0.0001`, `AR@100 = 0.0004`, tốc độ **2.61 FPS (CPU)**.

## Limitations

- Huấn luyện trên tập con **14k ảnh** (~12% COCO) nên các lớp ít mẫu chớm overfit phân loại sau Ep 08–16 (M8 đánh giá trước khi train GPU).
- Chạy trên GPU **RTX 3050 6GB** (`batch_size=8` + AMP FP16) với độ phân giải cố định $512 \times 512$ để tối ưu VRAM 6 GB (trước đây thử nghiệm CPU-only ở `batch_size=4`).

## Docs

| Tệp | Nội dung |
|:---|:---|
| [docs/report.md](docs/report.md) / [docs/slides.html](docs/slides.html) | Báo cáo dự án & Slide thuyết trình 20 trang (biểu đồ + 3 ca lỗi) |
| [docs/DEFINE_AND_DESIGN.md](docs/DEFINE_AND_DESIGN.md) | Tài liệu định nghĩa và thiết kế kỹ thuật gốc |
| [docs/plan-progress-status.md](docs/plan-progress-status.md) / [docs/epoch-matrix.md](docs/epoch-matrix.md) | Tiến độ M0–M9, bảng 20 Epochs GPU & Ma trận 12 chỉ số COCO |
| [docs/model.md](docs/model.md) / [docs/data.md](docs/data.md) | Chi tiết kiến trúc ResNet-50-FPN-Head và Pipeline dữ liệu COCO |
| [docs/training.md](docs/training.md) / [docs/evaluation.md](docs/evaluation.md) | Quy trình huấn luyện, giải mã dự đoán và chuẩn đánh giá COCOeval |
| [docs/demo.md](docs/demo.md) / [docs/audit-log.md](docs/audit-log.md) | Hướng dẫn Demo/Visualize và Nhật ký kiểm toán `val2017` |
| [docs/ai-usage.md](docs/ai-usage.md) | Nhật ký minh bạch sử dụng AI theo từng milestone |
