# YOLO-style One-Stage Object Detector

## Hệ thống phát hiện đối tượng end-to-end với ResNet-50 + FPN trên tập dữ liệu MS COCO 2017

[![Architecture](https://img.shields.io/badge/Architecture-ResNet--50%20%2B%20FPN-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20CUDA%20(AMP%20FP16)-EE4C2C.svg)](#)
[![Dataset](https://img.shields.io/badge/Dataset-COCO%202017%20(14k%2F1k)-00BFFF.svg)](#)
[![Tests](https://img.shields.io/badge/Tests-56%2F56%20passed-brightgreen.svg)](#)

---

## 1. Giới thiệu tổng quan

- **Bài toán & mục tiêu**: Xây dựng bộ phát hiện đối tượng one-stage anchor-free theo phong cách YOLO cho 80 lớp MS COCO 2017 ở độ phân giải $512 \times 512$, huấn luyện **20 epochs trên GPU (RTX 3050 6GB, AMP FP16)** với tập con 14.000 ảnh huấn luyện và tách riêng 1.000 ảnh `val-heldout` để chống rò rỉ dữ liệu.
- **Tính năng cốt lõi**:
  - **Backbone & Neck**: ResNet-50 pretrained ImageNet (`FrozenBatchNorm2d`) kết hợp FPN `{P3, P4, P5}` cố định 256 kênh (`5.376` ô lưới, tổng `29.71M` tham số).
  - **Decoupled Head & Anchor-Free Assigner**: Tách 3 nhánh Box (`4`), Objectness (`1`, khởi tạo Focal bias $b \approx -4.595$), Class (`80`); chia sẻ trọng số Conv và tách BatchNorm theo tầng; gán tối đa 3 ô dương gần tâm mỗi vật thể.
  - **Multi-Task Loss & Training Engine**: Hàm loss $5.0\,\mathcal{L}_{\text{CIoU}} + 1.0\,\mathcal{L}_{\text{Focal\_obj}} + 1.0\,\mathcal{L}_{\text{BCE\_cls}}$; `AdamW` + `CosineAnnealingLR` (warmup 2 epochs), Gradient Clipping `10.0`, đóng băng backbone 3 epoch đầu và mở khóa `layer2–4` từ Epoch 4.
  - **Decoder, Batched NMS & CLI**: Giải mã offset/kích thước, Batched NMS (`IoU 0.60`, top-100), tích hợp `COCOeval`, lưu checkpoint định kỳ (`--resume`, `--git-sync`) cùng bộ CLI đầy đủ (`train`, `evaluate`, `demo`, `visualize`, `ablation`).

---

## 2. Cấu trúc Thư mục Dự án

```text
DL_N1_cw/
├── configs/                # Cấu hình YAML (base_config, dataset_coco_subset, model_resnet50_fpn)
├── data/coco/              # Dữ liệu COCO 2017 (không commit — xem .gitignore)
├── docs/                   # Tài liệu kỹ thuật, báo cáo, slide, nhật ký & tiến độ
├── notebooks/              # Notebook tổng hợp báo cáo (03_project_report.ipynb)
├── outputs/                # Checkpoints, logs, evaluation_results & visualizations (không commit)
├── scripts/                # Script đánh giá theo epoch & vẽ biểu đồ metrics
├── src/
│   ├── core/               # assigner.py, decoder.py, loss.py
│   ├── data/               # category_mapper.py, dataset.py, download_data.py, transforms.py
│   ├── models/             # backbone_fpn.py, yolo_head.py, detector.py
│   ├── utils/              # box_ops.py, config.py, logger.py
│   └── {train,evaluate,demo,visualize,ablation}.py
├── tests/                  # 14 tệp test_*.py + verify_split.py (55 unit + 1 slow)
├── requirements.txt
├── RULES.md
└── README.md
```

---

## 3. Yêu cầu Môi trường (Prerequisites)

| Công cụ / Tài nguyên | Phiên bản tối thiểu | Mục đích | Link tham khảo |
| :--- | :---: | :--- | :--- |
| Git | `>= 2.x` | Quản lý mã nguồn & đồng bộ `--git-sync` | https://git-scm.com/ |
| Python | `>= 3.10` *(khuyến nghị 3.13)* | Chạy pipeline huấn luyện & đánh giá | https://www.python.org/ |
| PyTorch + CUDA | `>= 2.0` (CUDA 11.8/12.x) | Huấn luyện & suy luận trên GPU (AMP FP16) | https://pytorch.org/ |
| GPU & Ổ đĩa | VRAM `>= 6 GB`, Trống `>= 19 GB` | Chạy `batch_size=8` ($512^2$) & lưu COCO 2017 | — |

---

## 4. Hướng dẫn Cài đặt Môi trường & Dữ liệu

> [!IMPORTANT]
> Không commit thư mục `data/` hoặc `outputs/` (chứa dữ liệu lớn và checkpoint) lên Git. Các đường dẫn này đã được khai báo trong `.gitignore`.

### 4.1. Cài đặt thư viện & thiết lập `PYTHONPATH`
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "."   # PowerShell (Windows) | CMD: set PYTHONPATH=. | Bash: export PYTHONPATH=.
```

### 4.2. Tải dữ liệu MS COCO 2017 & kiểm tra chia tập
```powershell
python -m src.data.download_data
python -m tests.verify_split
```

---

## 5. Hướng dẫn Khởi chạy Dự án (GPU Pipeline)

Toàn bộ luồng huấn luyện, đánh giá và suy luận mặc định ưu tiên chạy trên **GPU (`--device cuda`)** với **AMP FP16**.

### 5.1. Smoke Test nhanh trên GPU
Kiểm tra nhanh pipeline forward/backward, ghi log và lưu checkpoint trước khi huấn luyện dài:
```powershell
python -m src.train --epochs 1 --batch-size 2 --max-images 8 --device cuda
```

### 5.2. Huấn luyện đầy đủ trên GPU (20 Epochs, Batch 8, AMP FP16)
```powershell
# Chạy mới từ đầu và tự động đồng bộ tiến độ lên Git
python -u -m src.train --epochs 20 --batch-size 8 --device cuda --git-sync

# Tiếp tục huấn luyện (resume) từ checkpoint gần nhất
python -u -m src.train --epochs 20 --batch-size 8 --device cuda --resume outputs/checkpoints/last_epoch.pth --git-sync
```

### 5.3. Đánh giá (Evaluation), Demo, Trực quan hóa & Ablation trên GPU
```powershell
# Đánh giá nội bộ trên tập val-heldout (1.000 ảnh)
python -m src.evaluate --dataset heldout --checkpoint outputs/checkpoints/best_map.pth --batch-size 8 --device cuda

# Đánh giá chính thức trên val2017 (5.000 ảnh — yêu cầu cờ --final, đã khóa sau M8)
python -m src.evaluate --dataset val2017 --checkpoint outputs/checkpoints/best_map.pth --batch-size 8 --device cuda --final

# Chạy suy luận demo trên 1 ảnh
python -m src.demo --image data/coco/val2017/000000000139.jpg --checkpoint outputs/checkpoints/best_map.pth --device cuda

# Trực quan hóa 15 mẫu dự đoán
python -m src.visualize --predictions outputs/evaluation_results/predictions_heldout.json --num-samples 15

# Chạy Ablation Study trên tập held-out
python -m src.ablation --checkpoint outputs/checkpoints/best_map.pth --max-images 100 --device cuda
```

---

## 6. Kết quả Thực nghiệm & Trạng thái Mốc (M0–M9)

| Mốc | Nội dung chính | Trạng thái |
| :--- | :--- | :--- |
| **M0–M1** | Split 14k/1k (`seed=42`), Category mapping 80 lớp, Letterbox $512^2$ ($\Delta < 1$ px) | ✅ Hoàn thành |
| **M2–M3** | ResNet-50 (FrozenBN) + FPN + Decoupled Head; Assigner 3 ô + MultiTaskLoss (Overfit giảm 98.21% loss) | ✅ Hoàn thành |
| **M4–M5** | Training Engine (`AdamW`, Cosine LR, resume, `--git-sync`); Decoder + Batched NMS + Pilot 100 ảnh | ✅ Hoàn thành |
| **M6** | Baseline 14k (**20 epochs GPU**): `best_map.pth` Ep 08 (`3.2099`); Peak `mAP@.50 = 0.4036` (Ep 16) | ✅ Hoàn thành |
| **M7** | 3 bài Ablation Studies trên `val-heldout 1k` (CIoU, Focal Loss, FPN) | ✅ Hoàn thành |
| **M8–M9** | Final Eval `val2017` (khóa `final_eval.lock`), Visualizer + 3 ca lỗi, CLI & 56/56 tests | ✅ Hoàn thành |

### Kết quả huấn luyện GPU (14k Train / 1k Val Held-out · RTX 3050 6GB)
| Epoch | Backbone | Train Loss | Val Loss (1k) | `mAP@[.5:.95]` | `mAP@.50` | `AR@100` | Ghi chú |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 01 | Frozen | 17.7735 | 9.7356 | 0.0007 | 0.0025 | 0.0031 | Warmup (`epoch_01.pth`) |
| 03 | Frozen | 4.3034 | 4.1389 | 0.1082 | 0.2491 | 0.2457 | Cuối giai đoạn Freeze |
| 08 | Unfrozen L2–4 | 2.4062 | **3.2099** | 0.2070 | 0.3870 | 0.3591 | **Best Val Loss (`best_map.pth`)** |
| 13 | Unfrozen L2–4 | 1.7659 | 3.5907 | 0.2197 | 0.4009 | **0.3695** | **Peak AR@100** (`epoch_13.pth`) |
| 16 | Unfrozen L2–4 | 1.5874 | 3.8241 | **0.2217** | **0.4036** | 0.3640 | **Peak mAP** (`epoch_16.pth`) |
| 20 | Unfrozen L2–4 | **1.4798** | 3.9928 | 0.2187 | 0.3989 | 0.3629 | Final (`epoch_20.pth`, `last_epoch.pth`) |

- **Giới hạn hiện tại**: Huấn luyện trên tập con 14k ảnh (~12% COCO) ở độ phân giải cố định $512 \times 512$ (`batch_size=8`, AMP FP16) để phù hợp VRAM 6 GB, nên các lớp ít mẫu bắt đầu chớm overfit phân loại sau Epoch 08–16.

---

## 7. Kịch bản Kiểm thử Tiêu chuẩn (Testing Scenarios)

```mermaid
flowchart LR
    A["1. Data & Split"] --> B["2. GPU Smoke Test"] --> C["3. Eval & Visualize"] --> D["4. Automated Tests"]
```

### Kịch bản 1: Kiểm tra tính toàn vẹn dữ liệu & chống rò rỉ (`val-heldout`)
- **Mục tiêu**: Đảm bảo tập train (14.000 ảnh) và `val-heldout` (1.000 ảnh) không giao nhau và đúng định dạng COCO.
- **Lệnh thực thi**: `python -m tests.verify_split`

### Kịch bản 2: Smoke test luồng huấn luyện GPU
- **Mục tiêu**: Xác minh mô hình chạy end-to-end trên CUDA (`--device cuda`) với AMP FP16 không lỗi OOM hay NaN loss.
- **Lệnh thực thi**: `python -m src.train --epochs 1 --batch-size 2 --max-images 8 --device cuda`

### Kịch bản 3: Bộ kiểm thử tự động (Automated Tests)
```powershell
$env:PYTHONPATH = "."
python -m pytest -m "not slow"   # 55 unit tests nhanh (55/55 passed)
python -m pytest                 # Đầy đủ 56/56 tests (gồm 1 slow overfit test)
```

---

## 8. Quy tắc Làm việc với Git & Đóng góp Dự án

1. **Nhánh làm việc**: Tạo nhánh `feature/<tên>` hoặc `fix/<tên>` tách từ `main`.
2. **Commit Message**: Tuân thủ chuẩn Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).
3. **Quy trình kiểm tra**: Chạy `python -m pytest -m "not slow"` pass trước khi commit hoặc mở Pull Request; tham khảo thêm [RULES.md](RULES.md).

---

## 9. Tài liệu Liên quan & Thông tin Nhóm Phát triển

| Tài liệu | Nội dung |
| :--- | :--- |
| [docs/report.md](docs/report.md) / [docs/slides.html](docs/slides.html) | Báo cáo dự án & Slide thuyết trình 20 trang |
| [docs/DEFINE_AND_DESIGN.md](docs/DEFINE_AND_DESIGN.md) | Tài liệu định nghĩa và thiết kế kỹ thuật gốc |
| [docs/plan-progress-status.md](docs/plan-progress-status.md) / [docs/epoch-matrix.md](docs/epoch-matrix.md) | Tiến độ M0–M9, bảng 20 Epochs GPU & Ma trận 12 chỉ số COCO |
| [docs/model.md](docs/model.md) / [docs/data.md](docs/data.md) | Chi tiết kiến trúc ResNet-50-FPN-Head và Pipeline dữ liệu COCO |
| [docs/training.md](docs/training.md) / [docs/evaluation.md](docs/evaluation.md) | Quy trình huấn luyện, giải mã dự đoán và chuẩn đánh giá COCOeval |
| [docs/demo.md](docs/demo.md) / [docs/audit-log.md](docs/audit-log.md) | Hướng dẫn Demo/Visualize và Nhật ký kiểm toán `val2017` |
| [docs/ai-usage.md](docs/ai-usage.md) | Nhật ký minh bạch sử dụng AI theo từng milestone |

- **Môn học / Dự án**: Deep Learning Coursework — Nhóm 1
- **Repository**: https://github.com/khanhlinh616/DL_N1_cw.git
- **Bản quyền**: © 2026 Nhóm 1 (`DL_N1_cw`).
