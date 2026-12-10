# Báo Cáo Kết Quả Thực Nghiệm Mô Hình `SignCCT-Coord` (100% From Scratch — Full 60 Epochs)

- **Dự án:** Nhận diện biển báo giao thông Việt Nam (`ml-a-vn-traffic-sign-recognition`)
- **Thành viên thực hiện:** Phạm Ngọc Hưng
- **Kiến trúc đăng ký:** `SignCCT-Coord` (*Detail-Preserving Compact Convolutional Transformer with Coordinate Attention*)
- **Môi trường thực nghiệm:**
  - Huấn luyện trọn chu kỳ **60 Epochs** & Đối chứng **6 mô hình Transformer**: Modal Cloud — GPU **NVIDIA L4** & **5× NVIDIA A100-80GB** (`AMP + TF32`, `seed = 42`)
  - Kiểm chứng **Stateful Checkpointing (`--resume` Ep 20 $\rightarrow$ 21)**: Google Colab — GPU NVIDIA Tesla T4 ([signcct_coord_train_colab.ipynb](signcct_coord_train_colab.ipynb))

---

## 1. Tổng quan Cấu hình Huấn luyện (Training Setup)

Mô hình **`SignCCT-Coord`** được xây dựng và khởi tạo trọng số **100% từ đầu (From Scratch)** bằng `torch.nn`, không sử dụng bất kỳ backbone hay trọng số tiền huấn luyện (pre-trained weights) nào.

| Thành phần | Cấu hình chi tiết (`src/configs/default.yaml`) |
|---|---|
| **Họ kiến trúc** | Hybrid Conv-Transformer (`DetailPreservingStem` → `ConvTokenizer + CoordAtt` → `4 × Pre-LN Transformer Encoder` → `SequencePooling` → `CosineClassifier`) |
| **Số lượng tham số** | **1.569.282** (~1,57M tham số huấn luyện) |
| **Tiền xử lý đầu vào** | Cân bằng sáng cục bộ thích nghi **`Adaptive CLAHE`** trên kênh `L` (không gian màu CIELAB) + nội suy **`Bicubic 64×64`** RGB |
| **Phân chia dữ liệu** | Theo chuẩn `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`, lấy Fold 0:<br>• **Fold-Train:** `9.977` ảnh (oversampling các lớp `< 15` mẫu lên tối thiểu `20` mẫu/epoch $\rightarrow$ `9.994` mẫu/epoch)<br>• **Fold-Validation:** `1.659` ảnh (`0` rò rỉ nhóm ảnh gốc)<br>• **Test độc lập:** `1.721` ảnh (`1.643` ảnh `legacy_test` + `78` ảnh `supplemental_test`) trên **52 lớp** |
| **Tăng cường dữ liệu (Train)** | `RandomAffine` ($\pm 12^\circ$, dịch $\pm 8\%$, co giãn `0.88–1.12`, nghiêng $\pm 6^\circ$), `RandomPerspective`, `MotionBlur`, `GammaJitter` ($\gamma \in [0.6, 1.6]$), kết hợp **`Mixup / CutMix`** (`prob = 0.3`, bật từ Epoch 1 → 42, tự động ngắt từ Epoch 43 → 60). **Không lật ngang (No Horizontal Flip)** |
| **Hàm mất mát (Loss)** | **`LogitAdjustedSmoothLoss`** ($\tau_{la} = 1.0$ tính theo phân bố tiên nghiệm $\pi_y$ của tập Fold-Train gốc + `Label Smoothing = 0.05`) |
| **Bộ tối ưu & Lịch học** | **`AdamW`** (`lr = 1e-3`, `min_lr = 1e-5`, `weight_decay = 0.05`, tách nhóm `no_decay`, `grad_clip = 1.0`, `batch_size = 64`) kết hợp **`Linear Warmup (4 epochs) + Cosine Annealing (max_cycle_epochs = 60)`** |

---

## 2. Diễn Biến Hội Tụ Qua Trọn Chu Kỳ 60 Epochs & Kiểm Chứng Stateful Resume

### 2.1. Nhật ký hội tụ 60 Epochs (Trích xuất từ `outputs/history.csv`)
Chu kỳ 60 epochs chia làm 2 pha rõ rệt đúng theo thiết kế toán học:
- **Pha 1 (Epoch 1 $\rightarrow$ 42, `MixON`):** `Mixup/CutMix` được áp dụng với xác suất `0.3`; `Val Macro F1` đạt đỉnh pha **97,72%** tại epoch 36.
- **Pha 2 (Epoch 43 $\rightarrow$ 60, `MixOFF`):** `Mixup/CutMix` tự động tắt ở 30% cuối chu kỳ khi `lr` hạ mượt từ `0.000219` về `0.000010`, giúp mô hình tinh chỉnh sắc nét ranh giới siêu cầu `CosineClassifier` trên ảnh sạch và đạt đỉnh tại **Epoch 51 (`Val Macro F1 = 98,29%`)**:

| Epoch | Pha | Learning Rate (`lr`) | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro F1 | Nhiệt độ $\tau$ | Ghi chú |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `Warmup` | `0.000250` | 2.47614 | 33,11% | 1.53693 | 56,58% | 46,23% | 15.8826 | Bắt đầu Warmup |
| 4 | `Warmup` | `0.001000` | 1.37639 | 70,07% | 0.57733 | 85,39% | 82,32% | 15.1826 | Đạt đỉnh LR |
| 10 | `MixON` | `0.000972` | 0.86531 | 89,06% | 0.38231 | 94,41% | 92,03% | 13.3482 | Vượt 92% F1 |
| 20 | `MixON` | `0.000814` | 0.88250 | 89,12% | 0.28290 | 97,35% | 96,68% | 11.7145 | Mốc 1/3 chu kỳ |
| 30 | `MixON` | `0.000560` | 0.71022 | 94,37% | 0.24805 | 97,53% | 97,49% | 11.0967 | Vượt 97,4% F1 |
| 36 | `MixON` | `0.000395` | 0.79886 | 93,52% | 0.27033 | 97,90% | 97,72% | 10.9088 | Đỉnh pha MixON |
| 42 | `MixON` | `0.000242` | 0.74699 | 93,92% | 0.27375 | 97,72% | 97,51% | 10.8561 | Epoch cuối bật Mixup |
| **43** | **`MixOFF`** | **`0.000219`** | **0.41880** | **99,20%** | **0.24849** | **98,08%** | **97,91%** | **10.9056** | **Tắt Mixup** |
| 49 | `MixOFF` | `0.000101` | 0.40950 | 99,26% | 0.25735 | 98,26% | 98,22% | 10.9024 | Vượt 98,2% F1 |
| **51** | **`MixOFF`** | **`0.000072`** | **0.40982** | **99,28%** | **0.26188** | **98,20%** | **98,29%** | **10.9003** | **`best_checkpoint.pt`** |
| 60 | `MixOFF` | `0.000010` | 0.40385 | 99,53% | 0.26094 | 98,02% | 98,01% | 10.8822 | Kết thúc chu kỳ |

### 2.2. Minh chứng kiểm thử Stateful Checkpointing (`--resume` từ Epoch 20 $\rightarrow$ 21 trên Colab T4)
Trên notebook [signcct_coord_train_colab.ipynb](signcct_coord_train_colab.ipynb), sau khi dừng tiến trình `--epochs 20` (`lr = 0.000814`, `tau = 11.7832`), lệnh độc lập `--epochs 21 --resume` đã tự động khôi phục đầy đủ `model`, `optimizer`, `scheduler`, `GradScaler` và `rng_state` từ `last_checkpoint.pt`, chạy tiếp chính xác **Epoch 21/21** với **`lr = 0.000791`** theo đúng phương trình Cosine 60 bước mà không bị reset quá trình tối ưu.

---

## 3. Kết quả Đánh giá Chi tiết trên Tập Test Độc lập (`1.721 ảnh` — `best_checkpoint.pt` Epoch 51)

### 3.1. Bảng 1 — Tổng hợp theo Tập đánh giá (`Combined`, `Legacy`, `Supplemental`)

| Tập đánh giá | Số ảnh | Accuracy (Modal L4) | Macro F1 | Weighted F1 | Top-5 Acc | Mean CosSim |
|---|---:|---:|---:|---:|---:|---:|
| **`combined` (Tập gộp)** | **1.721** | **99,24%** *(chỉ sai 13 ảnh)* | **98,36%** | **99,25%** | **99,54%** | **0.5654** |
| `legacy_test` (Test gốc) | 1.643 | **99,45%** *(chỉ sai 9 ảnh)* | **99,35%** | **99,45%** | **99,63%** | 0.5630 |
| `supplemental_test` (Test bổ sung) | 78 | **94,87%** *(đúng 74/78 ảnh)* | **89,00%** | **95,87%** | **97,44%** | 0.6154 |

Kết quả trong bảng được trích từ `outputs/eval_report.json` của checkpoint 60 epochs.

---

### 3.2. Bảng 2 — Phân tích theo Nguồn dữ liệu (`archive`, `street_coco`, `vn_other`)

| Nguồn ảnh | Số ảnh | Accuracy | Macro F1 | Top-5 Acc | Mean CosSim |
|---|---:|---:|---:|---:|---:|
| `archive` | 1.643 | **99,45%** | **99,35%** | **99,63%** | 0.5630 |
| `street_coco` | 59 | **96,61%** | **90,63%** | **100,00%** | 0.6352 |
| `vn_other` | 19 | **89,47%** | **92,38%** | **89,47%** | **0.5537** *(tăng `+0.10` so với 20ep)* |

---

### 3.3. Bảng 3 — Phân tích theo Độ phân giải Cạnh ngắn Ảnh gốc

| Nhóm kích thước cạnh ngắn | Số ảnh | Accuracy | Macro F1 |
|---|---:|---:|---:|
| **`< 32 px` (Ảnh siêu nhỏ)** | **759** | **99,47%** *(chỉ sai 4/759 ảnh)* | **99,77%** |
| `32–64 px` (Ảnh trung bình) | 633 | **99,05%** | **98,78%** |
| `>= 64 px` (Ảnh rõ nét) | 329 | **99,09%** | **98,64%** |

- Tất cả 3 dải kích thước đều vượt mốc **99,0% Accuracy**! Đặc biệt 759 ảnh siêu nhỏ `< 32 px` đạt tới **99,47% Accuracy** và **99,77% Macro F1**, chứng minh sức mạnh bảo toàn chi tiết của `DetailPreservingStem` (`64×64`, không dùng `MaxPool` sớm).

---

### 3.4. Bảng 4 — Hiệu năng trên Nhóm Lớp Đuôi Dài (`< 30` mẫu Fold-Train)

Nhờ huấn luyện trọn 60 epochs (có pha `MixOFF` tinh chỉnh từ Epoch 43), trung bình F1 của nhóm 5 lớp hiếm nhất tăng vọt từ `84,00%` (20ep) lên **93,33%** (**4/5 lớp đạt F1 tuyệt đối `1.000`**):

| ID | Mã biển | Tên biển báo | Số mẫu Fold-Train | Test Support | Precision | Recall | F1-Score |
|---:|---|---|---:|---:|---:|---:|---:|
| 51 | `W.246c` | Chú ý chướng ngại vật – vòng tránh sang bên phải | 4 | 1 | 0.500 | **1.000** | **0.667** *(tăng từ 0.400)* |
| 44 | `W.233` | Nguy hiểm khác | 14 | 6 | **1.000** | **1.000** | **1.000** |
| 1 | `W.205c` | Đường giao nhau (ngã ba bên phải) | 14 | 5 | **1.000** | **1.000** | **1.000** *(tăng từ 0.800)* |
| 28 | `S.505a*Xe tải và công` | Xe tải và xe công* | 17 | 8 | **1.000** | **1.000** | **1.000** |
| 25 | `S.505a*Xe máy` | Chỉ dành cho xe máy* | 18 | 4 | **1.000** | **1.000** | **1.000** |

---

### 3.5. Bảng 5 — Hiệu năng trên 13 Lớp Biển báo Dễ nhầm lẫn (Mean F1 = **97,59%**)

| ID | Mã biển | Ý nghĩa biển báo | Test Support | Precision | Recall | F1-Score |
|---:|---|---|---:|---:|---:|---:|
| 1 | `W.205c` | Đường giao nhau (ngã ba bên phải) | 5 | 1.000 | 1.000 | **1.000** |
| 4 | `W.205a` | Giao nhau với đường đồng cấp | 20 | 0.952 | 1.000 | **0.976** |
| 7 | `P.123a` | Cấm rẽ trái | 53 | 1.000 | 1.000 | **1.000** |
| 17 | `P.124a*` | Cấm quay đầu | 21 | 0.955 | 1.000 | **0.977** |
| 19 | `P.124d` | Cấm rẽ phải và quay đầu | 7 | 1.000 | 1.000 | **1.000** |
| 32 | `P.123b` | Cấm rẽ phải | 45 | 0.957 | 1.000 | **0.978** |
| 37 | `W.205b` | Đường giao nhau (ngã ba bên trái) | 6 | 1.000 | 0.833 | **0.909** |
| 38 | `P.127*50` | Giới hạn tốc độ (50km/h) | 39 | 1.000 | 1.000 | **1.000** |
| 39 | `P.127*60` | Giới hạn tốc độ (60km/h) | 88 | 0.977 | 0.977 | **0.977** |
| 40 | `P.127*80` | Giới hạn tốc độ (80km/h) | 34 | 0.970 | 0.941 | **0.955** |
| 41 | `P.127*40` | Giới hạn tốc độ (40km/h) | 61 | 1.000 | 0.984 | **0.992** |
| 47 | `P.124b1` | Cấm ô tô quay đầu xe (được rẽ trái) | 7 | 1.000 | 0.857 | **0.923** |
| 49 | `P.124c` | Cấm rẽ trái và quay đầu xe | 46 | 1.000 | 1.000 | **1.000** |

---

## 4. Thực Nghiệm Ablation & Đối Chứng 6 Mô Hình Transformer Ở 60 Epochs (Modal L4 & 5× A100-80GB)

Toàn bộ 6 mô hình được huấn luyện đồng nhất **60 epochs** (`Warmup 4 + Cosine 60 epochs`, tắt `Mixup/CutMix` sau Epoch 42, `seed = 42`, cùng Fold 0) để đối chứng công bằng khi mọi kiến trúc đều hội tụ hết chu kỳ (chi tiết trong [outputs/ablation_6models/ABLATION_REPORT.md](outputs/ablation_6models/ABLATION_REPORT.md) và [outputs/ablation_6models/COMPARE_ALL_6_MODELS_20EP_VS_60EP.md](outputs/ablation_6models/COMPARE_ALL_6_MODELS_20EP_VS_60EP.md)):

| STT | Mô hình (60 Epochs, Full Cycle) | Chế độ | Tham số | Best Ep | Val F1 | Combined Acc | Combined F1 | Legacy Acc | Supp Acc | `vn_other` Acc | `< 32 px` Acc | Confusable F1 | Tail F1 (<30) | `W.246c` F1 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`SignCCT-Coord` (Full, 4 Blocks)** | **From Scratch** | **`1,569,282`** | **51** | **98.29%** | **99.24%** | **98.36%** | **99.45%** | **94.87%** | **89.47%** | 99.47% | **97.59%** | **93.33%** | **66.67%** |
| 2 | `SignCCT-Coord` (2 Blocks) | From Scratch | `975,234` | 56 | 97.91% | 98.90% | 97.14% | 99.09% | **94.87%** | **89.47%** | 99.08% | 95.87% | 84.44% | 33.33% |
| 3 | `SignCCT-Coord` (6 Blocks) | From Scratch | `2,163,330` | 48 | 97.88% | 98.90% | 97.18% | 99.21% | 92.31% | 78.95% | 99.21% | 95.71% | 83.78% | 50.00% |
| 4 | Transformer tự xây (Bỏ `CoordAtt`) | From Scratch | `1,562,850` | 50 | 98.09% | 99.13% | 97.66% | 99.33% | **94.87%** | **89.47%** | **99.60%** | 96.13% | 87.78% | 50.00% |
| 5 | `ViT-Tiny/16` gốc (Train từ đầu) | From Scratch | `5,534,452` | 58 | 95.81% | 97.56% | 94.73% | 98.66% | 74.36% | 36.84% | 98.55% | 95.53% | 76.62% | 28.57% |
| 6 | `ViT-Tiny/16` ImageNet (Finetune) | Pre-trained | `5,534,452` | 39 | **98.41%** | 99.01% | 98.08% | 99.21% | **94.87%** | **89.47%** | 99.34% | 94.49% | **95.96%** | **100.00%** |

### 4 Kết luận khoa học rút ra ở 60 Epochs:
1. **`SignCCT-Coord (Full, 4 Blocks)` đứng đầu về Combined Acc và Macro F1 (`99,24%` / `98,36%`):** Cả `2 Blocks` và `6 Blocks` đều đạt `98,90%` Acc, với F1 lần lượt `97,14%` và `97,18%`; `2 Blocks` bằng bản Full ở Supp và `vn_other`. Bản `6 Blocks` có thêm `38%` tham số và đạt `78,95%` trên `vn_other`, thấp hơn bản Full `10,52` điểm phần trăm.
2. **Giá trị rõ rệt của `CoordAtt` (`+6.432` params = `+0,4%`):** So với bản bỏ `CoordAtt` (Model 04), khối `CoordAtt` giúp tăng **`+0,70%` Macro F1** (`97,66% → 98,36%`), tăng **`+1,46%` Confusable F1** trên 13 biển mũi tên/tốc độ (`96,13% → 97,59%`), và kéo **`Tail F1` tăng vọt `+5,55%`** (`87,78% → 93,33%`).
3. **Khắc phục triệt để hạn chế cố hữu của `ViT-Tiny/16` gốc train từ đầu (Model 05):** Dù được train đủ 60 epochs trên A100, `ViT-Tiny/16` Scratch vẫn sụp đổ trên dữ liệu khác nguồn (`vn_other = 36,84%`, `Supplemental = 74,36%`), thua `SignCCT-Coord` tới **`-52,63%`** trên `vn_other` vì thiếu CNN Stem & Tokenizer giữ biên cục bộ.
4. **Vượt qua cả `ViT-Tiny/16` Pre-trained trên 1,2 triệu ảnh ImageNet (Model 06):** Dù học **100% từ con số 0** và nhẹ hơn **3,53×** (`1,57M` vs `5,53M`), `SignCCT-Coord` vẫn vượt bản Pre-trained ImageNet về cả `Combined Acc` (`99,24% > 99,01%`), `Combined Macro F1` (`98,36% > 98,08%`), và thắng cách biệt **`+3,10%` trên 13 lớp biển dễ nhầm lẫn** (`97,59%` vs `94,49%`).

---

## 5. Kết Quả Two-Stage Detection Toàn Cảnh (`78` GT Boxes — Checkpoint 60 Epochs)

Trích từ [outputs/detection_eval_report.json](outputs/detection_eval_report.json) (giao thức `bbox_canvas_reconstruction`, 100% không dùng pre-trained detector):

| Chỉ số Detection | Kết quả 20 Epochs | **Kết quả 60 Epochs (Epoch 51)** | Ghi chú kỹ thuật |
|---|---:|---:|---|
| **Stage-1 Proposal Recall@0.5** | `100,00%` | **`100,00%`** (`1.0`) | `Gray-World + CLAHE + HSV/LAB + Contour/MSER + NMS(0.45)` |
| **Số đề xuất TB / ảnh** | `8,46` khung | **`8,74` khung** | Gọn nhẹ, không bùng nổ khung dư |
| **Tỷ lệ loại bỏ nền giả (Stage 2)** | `77,12%` | **`67,01%`** | Lọc Open-Set bằng `max_cosine_sim < 0.45` hoặc `prob < 0.35` |
| **End-to-End Detection Recall@0.5** | `91,03%` | **`93,59%`** *(+2,56%)* | Độ tự tin Cosine tăng giúp giữ lại nhiều biển báo thật hơn |
| **Mean Matched IoU** | `82,75%` | **`79,79%`** | Độ khớp khung định vị cao |
| **End-to-End mAP@0.5** | `74,72%` | **`76,42%`** *(+1,70%)* | Hoàn toàn 100% From Scratch từ dữ liệu train chỉ có ảnh crop |

---

## 6. Các Câu Lệnh CLI Chuẩn Để Tái Lập Thực Nghiệm

```bash
# 1. Huấn luyện trọn 60 epochs trên máy cục bộ / Colab
python -u src/train.py --config src/configs/default.yaml --epochs 60 --save-dir outputs/checkpoints

# 2. Huấn luyện song song trên Modal Cloud (A100-80GB / L4)
python -m modal run src/ablation/modal_train_60ep.py --epochs 60
python -m modal run src/ablation/modal_ablation_60ep_a100.py --epochs 60

# 3. Đánh giá 5 bảng chi tiết trên tập Test độc lập (1.721 ảnh)
python -u src/evaluate.py --checkpoint outputs/checkpoints/best_checkpoint.pt

# 4. Đánh giá Two-Stage Detection (mAP@0.5 = 76.42%) trên 78 cảnh toàn cảnh
python -u src/inference.py --checkpoint outputs/checkpoints/best_checkpoint.pt --eval-detection
```
