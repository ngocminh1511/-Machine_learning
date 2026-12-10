# Báo Cáo Kết Quả Thực Nghiệm Mô Hình `SignCCT-Coord` (100% From Scratch)

- **Dự án:** Nhận diện biển báo giao thông Việt Nam (`ml-a-vn-traffic-sign-recognition`)
- **Thành viên thực hiện:** Phạm Ngọc Hưng
- **Kiến trúc đăng ký:** `SignCCT-Coord` (*Detail-Preserving Compact Convolutional Transformer with Coordinate Attention*)
- **Môi trường thực nghiệm:** Google Colab — GPU NVIDIA Tesla T4 (`PyTorch 2.14.1+cu130`, bật AMP Mixed Precision)
- **Notebook thực thi lưu log gốc:** [signcct_coord_train_colab.ipynb](signcct_coord_train_colab.ipynb)

---

## 1. Tổng quan Cấu hình Huấn luyện (Training Setup)

Mô hình **`SignCCT-Coord`** được xây dựng và khởi tạo trọng số **100% từ đầu (From Scratch)** bằng `torch.nn`, không sử dụng bất kỳ backbone hay trọng số tiền huấn luyện (pre-trained weights) nào.

| Thành phần | Cấu hình chi tiết (`ngochung/configs/default.yaml`) |
|---|---|
| **Họ kiến trúc** | Hybrid Conv-Transformer (`DetailPreservingStem` → `ConvTokenizer + CoordAtt` → `4 × Pre-LN Transformer Encoder` → `SequencePooling` → `CosineClassifier`) |
| **Số lượng tham số** | **1.569.282** (~1,57M tham số huấn luyện) |
| **Tiền xử lý đầu vào** | Cân bằng sáng cục bộ thích nghi **`Adaptive CLAHE`** trên kênh `L` (không gian màu CIELAB) + nội suy **`Bicubic 64×64`** RGB |
| **Phân chia dữ liệu** | Theo chuẩn `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`, lấy Fold 0:<br>• **Fold-Train:** `9.977` ảnh (oversampling các lớp `< 15` mẫu lên tối thiểu `20` mẫu/epoch $\rightarrow$ `9.994` mẫu/epoch)<br>• **Fold-Validation:** `1.659` ảnh (`0` rò rỉ nhóm ảnh gốc)<br>• **Test độc lập:** `1.721` ảnh (`1.643` ảnh `legacy_test` + `78` ảnh `supplemental_test`) trên **52 lớp** |
| **Tăng cường dữ liệu (Train)** | `RandomAffine` ($\pm 12^\circ$, dịch $\pm 8\%$, co giãn `0.88–1.12`, nghiêng $\pm 6^\circ$), `RandomPerspective`, `MotionBlur`, `GammaJitter` ($\gamma \in [0.6, 1.6]$), kết hợp **`Mixup / CutMix`** (`prob = 0.3`, tự động ngắt sau 70% chu kỳ). **Không lật ngang (No Horizontal Flip)** để bảo toàn ngữ nghĩa biển rẽ trái/phải |
| **Hàm mất mát (Loss)** | **`LogitAdjustedSmoothLoss`** ($\tau_{la} = 1.0$ tính theo phân bố tiên nghiệm $\pi_y$ của tập Fold-Train gốc + `Label Smoothing = 0.05`) |
| **Bộ tối ưu & Lịch học** | **`AdamW`** (`lr = 1e-3`, `min_lr = 1e-5`, `weight_decay = 0.05`, tách nhóm `no_decay` cho `BN/LN/bias/pos_embed/log_tau`, `grad_clip = 1.0`, `batch_size = 64`) kết hợp **`Linear Warmup (4 epochs) + Cosine Annealing (max_cycle_epochs = 60)`** |

---

## 2. Quá trình Huấn luyện 20 Epochs & Kiểm chứng Stateful Resume (Epoch 20 $\rightarrow$ 21)

### 2.1. Diễn biến hội tụ giai đoạn đầu & đỉnh Checkpoint tại Epoch 20
Trên GPU Tesla T4 (bật AMP), mỗi epoch huấn luyện và đánh giá validation chỉ mất trung bình **~16 giây** (~5,3 phút cho 20 epochs). Bảng trích xuất từ `history.csv` (từ Epoch 12 đến Epoch 21):

| Epoch | Learning Rate (`lr`) | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro F1 | Nhiệt độ $\tau$ | Thời gian (s) | Ghi chú |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12 | `0.000951` | 0.97864 | 86,97% | 0.30346 | 94,76% | 91,65% | 12.9207 | 16,11s | Đang hội tụ |
| 13 | `0.000938` | 0.96597 | 86,88% | 0.40498 | 92,77% | 90,50% | 12.6846 | 15,83s | |
| 14 | `0.000924` | 1.02423 | 84,66% | 0.33562 | 94,45% | 90,77% | 12.4743 | 16,03s | |
| 15 | `0.000909` | 0.89468 | 88,47% | 0.24872 | 96,50% | 94,39% | 12.3619 | 16,06s | Vượt mốc 94% F1 |
| 16 | `0.000892` | 0.86052 | 88,89% | 0.27293 | 96,69% | 92,56% | 12.2545 | 16,56s | |
| 17 | `0.000874` | 0.93055 | 86,08% | 0.23814 | 96,87% | 93,61% | 12.0768 | 16,22s | |
| 18 | `0.000855` | 0.84381 | 89,46% | 0.29731 | 96,75% | 93,81% | 11.9991 | 15,96s | |
| 19 | `0.000835` | 0.86671 | 89,29% | 0.26642 | 96,50% | 93,30% | 11.8698 | 15,92s | |
| **20** | **`0.000814`** | **0.82911** | **90,05%** | **0.23147** | **97,41%** | **95,20%** | **11.7832** | **15,69s** | **`best_checkpoint.pt`** |
| **21** *(Resume)* | **`0.000791`** | **0.83730** | **89,60%** | **0.26174** | **96,99%** | **94,56%** | **11.6743** | **23,10s** | **Kiểm chứng `--resume`** |

- Tại **Epoch 20**, mô hình đạt đỉnh tạm thời với **Val Loss = `0.23147`**, **Val Accuracy = `97,41%`** và **Val Macro F1 = `95,20%`**, tự động lưu nguyên tử vào `best_checkpoint.pt`. Tham số nhiệt độ học được $\tau$ của `CosineClassifier` điều chỉnh mượt từ giá trị khởi tạo `16.0` xuống `11.7832` để tối ưu độ sắc nét phân bố xác suất.

### 2.2. Giải thích hiện tượng `Val Acc` (`97,41%`) cao hơn `Train Acc` (`90,05%`)
Trong bảng log, `Val Acc` luôn cao hơn `Train Acc` khoảng `6%–8%` và `Val Loss` (`0.231`) thấp hơn `Train Loss` (`0.829`). Đây là **dấu hiệu chính quy hóa (regularization) lành mạnh và đúng bản chất toán học** do 4 nguyên nhân:
1. **Hiệu ứng trộn ảnh `Mixup / CutMix` (`prob = 0.3`):** Trên tập train, 30% số mini-batch bị trộn hai biển báo khác nhau thành ảnh lai kèm nhãn mềm `[B, 52]`, khiến bài toán dự đoán lúc train khó hơn rất nhiều so với ảnh gốc sạch trên tập validation.
2. **Chuỗi Augmentation trực tuyến & `DropPath` (`0.1`) + `Dropout` (`0.1`):** Chỉ kích hoạt ở chế độ `model.train()` (biến dạng phối cảnh, nhòe chuyển động, biến thiên Gamma `[0.6, 1.6]`), và được tắt hoàn toàn ở `model.eval()`.
3. **Hàm mất mát khác nhau giữa Train và Val:** Tập train tính `LogitAdjustedSmoothLoss` (cộng độ lệch $\tau_{la}\log\pi_y$ và làm phẳng đỉnh nhãn bằng `Label Smoothing = 0.05` nên giá trị sàn lý thuyết của loss luôn dương), trong khi tập validation đo bằng Cross-Entropy chuẩn trên nhãn cứng không làm mượt.

### 2.3. Minh chứng kiểm thử Stateful Checkpointing (`--resume` từ Epoch 20 $\rightarrow$ 21)
Sau khi kết thúc tiến trình `--epochs 20`, một tiến trình độc lập thứ hai được gọi bằng lệnh:
```bash
python -u ngochung/train.py --config ngochung/configs/default.yaml --epochs 21 --resume --save-dir /content/drive/MyDrive/ML_TrafficSign/runs
```
Kết quả ghi nhận trong `history.csv` chứng minh cơ chế **Stateful Checkpointing** hoạt động chính xác tuyệt đối:
- Hệ thống tự động nạp `last_checkpoint.pt` (chứa trạng thái cuối Epoch 20 của `model`, `optimizer`, `scheduler`, `GradScaler`, `history`, và 4 bộ sinh số ngẫu nhiên `rng_state`), bắt đầu chạy đúng **Epoch 21/21** và nối thêm dòng thứ 21 vào `history.csv`.
- Nhờ thiết kế tách `max_cycle_epochs = 60` độc lập với cờ `--epochs`, Learning Rate chuyển tiếp liên tục từ **`0.000814` (Epoch 20)** sang **`0.000791` (Epoch 21)** đúng theo phương trình đường cong Cosine 60 bước, hoàn toàn không bị reset về `0.001` hay tụt về đáy `1e-5` (`Val Acc` duy trì `96,99%`, `Val Macro F1` đạt `94,56%`, hệ số $\tau$ tiếp nối mượt từ `11.7832` sang `11.6743`).

---

## 3. Kết quả Đánh giá Chi tiết trên Tập Test Độc lập (`1.721 ảnh`)

Toàn bộ kết quả dưới đây được trích xuất nguyên bản từ lần chạy `ngochung/evaluate.py` trên **`best_checkpoint.pt` (Epoch 20 — mới chỉ đi qua 1/3 chu kỳ Cosine 60 epochs)**:

### 3.1. Bảng 1 — Tổng hợp theo Tập đánh giá (`Combined`, `Legacy`, `Supplemental`)

| Tập đánh giá | Số ảnh | Accuracy | Macro F1 | Weighted F1 | Top-5 Acc | Mean CosSim |
|---|---:|---:|---:|---:|---:|---:|
| **`combined` (Tập gộp)** | **1.721** | **98,84%** | **97,55%** | **98,88%** | **99,65%** | **0.5639** |
| `legacy_test` (Test gốc) | 1.643 | **98,90%** | **97,81%** | **98,96%** | **99,70%** | 0.5614 |
| `supplemental_test` (Test bổ sung) | 78 | **97,44%** | **90,14%** | **97,25%** | **98,72%** | 0.6172 |

- Mô hình dự đoán đúng **1.701 / 1.721 ảnh** trên toàn tập test gộp (chỉ sai 20 ảnh trên tổng số 1.721 ảnh).
- Đặc biệt trên tập kiểm thử độc lập `supplemental_test` (78 ảnh ngoài phân bố gốc), mô hình đạt **97,44% Accuracy** (đúng **76 / 78 ảnh**) và **90,14% Macro F1**.

---

### 3.2. Bảng 2 — Phân tích theo Nguồn dữ liệu (`archive`, `street_coco`, `vn_other`)

| Nguồn ảnh | Số ảnh | Accuracy | Macro F1 | Top-5 Acc | Nhận xét |
|---|---:|---:|---:|---:|---|
| `archive` | 1.643 | **98,90%** | **97,81%** | **99,70%** | Ổn định cao trên nguồn đường phố chính |
| `street_coco` | 59 | **98,31%** | **91,27%** | **98,31%** | Đúng **58 / 59 ảnh** từ nguồn COCO ngoại lai |
| `vn_other` | 19 | **94,74%** | **95,24%** | **100,00%** | Đúng **18 / 19 ảnh** (chỉ sai 1 mẫu, Top-5 đạt tuyệt đối 100%) |

- Kết quả trên `street_coco` (**98,31%**) và `vn_other` (**94,74% Acc / 95,24% Macro F1**) cho thấy tổ hợp `Adaptive CLAHE (CIELAB)` + `GammaJitter` + `Mixup/CutMix` + `SequencePooling` giúp mô hình khái quát hóa rất vững vàng trước hiện tượng dịch chuyển miền dữ liệu (Domain Shift) giữa các điều kiện camera và ánh sáng khác nhau.

---

### 3.3. Bảng 3 — Phân tích theo Độ phân giải Cạnh ngắn Ảnh gốc

| Nhóm kích thước cạnh ngắn | Số ảnh | Accuracy | Macro F1 |
|---|---:|---:|---:|
| **`< 32 px` (Ảnh siêu nhỏ)** | **759** | **98,95%** | **98,74%** |
| `32–64 px` (Ảnh trung bình) | 633 | **98,74%** | **98,44%** |
| `>= 64 px` (Ảnh rõ nét) | 329 | **98,78%** | **98,60%** |

- Hiệu năng đồng đều gần như tuyệt đối ở cả ba dải kích thước (~98,7%–99,0%). Đáng chú ý nhất, nhóm **759 ảnh siêu nhỏ `< 32 px`** (vốn chiếm 44,1% tập test, nhiều ảnh chỉ từ `7×5 px` đến `20×20 px`) đạt tới **98,95% Accuracy** và **98,74% Macro F1**, chứng minh tính hiệu quả của khối `DetailPreservingStem` giữ nguyên lưới `64×64` không dùng `MaxPool` sớm.

---

### 3.4. Bảng 4 — Hiệu năng trên Nhóm Lớp Đuôi Dài (`< 30` mẫu Fold-Train)

Trung bình F1 của nhóm 5 lớp hiếm nhất tập dữ liệu đạt **85,78%** (trong đó **3/5 lớp đạt F1 tuyệt đối `1.000`**):

| ID | Mã biển | Tên biển báo | Số mẫu Fold-Train | Test Support | Precision | Recall | F1-Score |
|---:|---|---|---:|---:|---:|---:|---:|
| 51 | `W.246c` | Chú ý chướng ngại vật – vòng tránh sang bên phải | 3 | 1 | 0.250 | **1.000** | 0.400 |
| 44 | `W.233` | Nguy hiểm khác | 15 | 6 | **1.000** | **1.000** | **1.000** |
| 1 | `W.205c` | Đường giao nhau (ngã ba bên phải) | 16 | 5 | **1.000** | 0.800 | **0.889** |
| 28 | `S.505a*Xe tải và công` | Xe tải và xe công* | 16 | 8 | **1.000** | **1.000** | **1.000** |
| 25 | `S.505a*Xe máy` | Chỉ dành cho xe máy* | 18 | 4 | **1.000** | **1.000** | **1.000** |

**Phân tích chuyên sâu trường hợp lớp cực hiếm `W.246c` (ID 51):**
- Trong tập Fold-Train (`9.977` ảnh), lớp `W.246c` chỉ có vỏn vẹn **3 mẫu huấn luyện** và toàn bộ đều có kích thước gốc `< 32 px`; tập Test cũng chỉ có duy nhất **1 mẫu** (`Test Support = 1`).
- Nhờ `CosineClassifier` + `LogitAdjustedSmoothLoss` mở rộng biên cho lớp hiếm kết hợp Tail Oversampling, mô hình đã **nhận diện đúng 100% mẫu test duy nhất đó (`Recall = 1.000`)** ngay ở Epoch 20! Tuy nhiên, do biên quyết định của `W.246c` đang được ưu tiên mở rộng ở giai đoạn đầu (khi `Mixup/CutMix` vẫn đang bật), có 3 mẫu thuộc lớp gần kề bị dự đoán nhầm sang `W.246c` (1 TP + 3 FP $\rightarrow$ `Precision = 1/4 = 0.250`, kéo `F1 = 0.400`). Khi tiếp tục huấn luyện hết 60 epochs (đặc biệt từ sau Epoch 42 khi `Mixup/CutMix` tự động tắt để tinh chỉnh ranh giới sắc nét), số ca dương tính giả (FP) này sẽ được thu hẹp thêm.

---

### 3.5. Bảng 5 — Hiệu năng trên 13 Lớp Biển báo Dễ nhầm lẫn (Chữ số tốc độ & Hướng mũi tên)

| ID | Mã biển | Ý nghĩa biển báo | Test Support | Precision | Recall | F1-Score |
|---:|---|---|---:|---:|---:|---:|
| 1 | `W.205c` | Đường giao nhau (ngã ba bên phải) | 5 | 1.000 | 0.800 | 0.889 |
| 4 | `W.205a` | Giao nhau với đường đồng cấp | 20 | 0.952 | 1.000 | **0.976** |
| 7 | `P.123a` | Cấm rẽ trái | 53 | 0.964 | 1.000 | **0.982** |
| 17 | `P.124a*` | Cấm quay đầu | 21 | 0.955 | 1.000 | **0.977** |
| 19 | `P.124d` | Cấm rẽ phải và quay đầu | 7 | 1.000 | 1.000 | **1.000** |
| 32 | `P.123b` | Cấm rẽ phải | 45 | 1.000 | 0.933 | **0.966** |
| 37 | `W.205b` | Đường giao nhau (ngã ba bên trái) | 6 | 1.000 | 0.833 | **0.909** |
| 38 | `P.127*50` | Giới hạn tốc độ (50km/h) | 39 | 1.000 | 1.000 | **1.000** |
| 39 | `P.127*60` | Giới hạn tốc độ (60km/h) | 88 | 0.977 | 0.955 | **0.966** |
| 40 | `P.127*80` | Giới hạn tốc độ (80km/h) | 34 | 0.892 | 0.971 | **0.930** |
| 41 | `P.127*40` | Giới hạn tốc độ (40km/h) | 61 | 1.000 | 0.967 | **0.983** |
| 47 | `P.124b1` | Cấm ô tô quay đầu xe (được rẽ trái) | 7 | 1.000 | 0.857 | **0.923** |
| 49 | `P.124c` | Cấm rẽ trái và quay đầu xe | 46 | 1.000 | 1.000 | **1.000** |

- **Nhóm biển chữ số tốc độ (`P.127*40/50/60/80`):** Đạt F1 rất cao từ **`0.930` đến `1.000`** (riêng `P.127*50` đạt tuyệt đối `1.000` trên 39 mẫu, `P.127*40` đạt `0.983` trên 61 mẫu).
- **Nhóm biển đối xứng trái/phải & biển ghép phức hợp (`P.123a/b`, `P.124*`):** `P.123a` đạt **`0.982`**, `P.123b` đạt **`0.966`**, `P.124c` và `P.124d` đạt **`1.000`**, và biển khó `P.124b1` đạt **`0.923`** (`Precision = 1.000`), khẳng định vai trò định hướng không gian theo hai trục $(H\times 1, 1\times W)$ của khối `CoordAtt` kết hợp quy tắc cấm lật ngang ảnh.

---

## 4. Danh mục Artifacts Lưu trữ & Hướng dẫn Tái lập (Reproducibility)

### 4.1. Danh sách Artifacts đầu ra (Lưu trên Google Drive `/content/drive/MyDrive/ML_TrafficSign/runs/`)
| Tên file | Dung lượng | Nội dung lưu trữ |
|---|---:|---|
| `best_checkpoint.pt` | `19 MB` | Checkpoint đạt `Val Macro F1` cao nhất (Epoch 20: `95,20%`), kèm đầy đủ `model_state_dict`, `mean`, `std`, `priors`, `classes` và `config` |
| `last_checkpoint.pt` | `19 MB` | Trạng thái mới nhất (sau khi kiểm chứng `--resume` sang Epoch 21), lưu đủ `optimizer`, `scheduler`, `scaler` và `rng_state` để sẵn sàng train tiếp lên 60 epochs |
| `eval_report.json` | `20 KB` | Báo cáo JSON chi tiết toàn bộ 5 lát cắt đánh giá, F1 của từng lớp trong 52 lớp và Top-10 cặp nhầm lẫn |
| `history.csv` | `1.5 KB` | Bảng nhật ký chỉ số theo từng epoch (`epoch`, `lr`, `train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`, `tau`, `elapsed_sec`) |

### 4.2. Các câu lệnh CLI chuẩn để tái lập và mở rộng thực nghiệm

```bash
# 1. Huấn luyện mới từ đầu (ví dụ 20 epochs đầu tiên)
python -u ngochung/train.py \
    --config ngochung/configs/default.yaml \
    --epochs 20 \
    --save-dir ngochung/runs

# 2. Huấn luyện nối tiếp từ checkpoint sẵn có (ví dụ từ Epoch 21 chạy hết chu kỳ 60 epochs)
python -u ngochung/train.py \
    --config ngochung/configs/default.yaml \
    --epochs 60 \
    --resume \
    --save-dir ngochung/runs

# 3. Xuất báo cáo đánh giá 5 bảng trên tập Test độc lập (1.721 ảnh)
python -u ngochung/evaluate.py \
    --checkpoint ngochung/runs/best_checkpoint.pt

# 4. Suy luận trên 1 ảnh biển báo đã cắt (xuất kèm bản đồ nhiệt SequencePooling Attention)
python -u ngochung/inference.py \
    --checkpoint ngochung/runs/best_checkpoint.pt \
    --image data/traffic_sign_handoff/data/classification_crops/test/0/0908_1.png \
    --mode crop \
    --output ngochung/runs/crop_attention_vis.png

# 5. Suy luận & đánh giá Two-Stage Detection (HSV/LAB + Contour/MSER + Cosine Rejection)
python -u ngochung/inference.py \
    --checkpoint ngochung/runs/best_checkpoint.pt \
    --eval-detection
```


---

## 5. Thực Nghiệm Ablation & Đối Chứng 6 Mô Hình Transformer (20 Epochs — Modal GPU L4)

Để chứng minh bằng số liệu thực tế vai trò của **`Coordinate Attention`**, độ sâu **`4 Blocks`** (so với `2` và `6` blocks), cũng như sự vượt trội trước **Vision Transformer gốc (`ViT-Tiny/16`)**, toàn bộ 6 mô hình được huấn luyện đồng nhất **20 epochs** trên GPU NVIDIA L4 (Modal.com), cùng Fold 0 (`seed = 42`), cùng `Warmup 3 + Cosine (20 epochs)` và `LogitAdjustedSmoothLoss` (chi tiết trong [outputs/ablation_6models/ABLATION_REPORT.md](outputs/ablation_6models/ABLATION_REPORT.md)):

| STT | Mô hình | Tham số | LR | Best Ep | Val F1 | Combined Acc | Combined F1 | Legacy Acc | Supp Acc | `vn_other` Acc | `< 32 px` Acc | Confusable F1 | Tail F1 (<30) | Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`SignCCT-Coord` (Full, 4 Blocks)** | `1,569,282` | `0.001` | 16 | 96.83% | **98.61%** | 96.97% | 98.78% | **94.87%** | **89.47%** | 99.08% | **95.21%** | 84.00% | 248.4s |
| 2 | `SignCCT-Coord` (2 Blocks) | `975,234` | `0.001` | 14 | 96.92% | 98.14% | 95.59% | 98.60% | 88.46% | 68.42% | 98.68% | 93.68% | 73.54% | 228.8s |
| 3 | `SignCCT-Coord` (6 Blocks) | `2,163,330` | `0.001` | 18 | 96.58% | **98.84%** | 97.24% | 99.15% | 92.31% | 78.95% | **99.34%** | 95.60% | 85.96% | 272.5s |
| 4 | Transformer tự xây (Bỏ `CoordAtt`) | `1,562,850` | `0.001` | 18 | 96.44% | 98.31% | 95.91% | 98.66% | 91.03% | 73.68% | 98.81% | 94.42% | 75.82% | 238.0s |
| 5 | `ViT-Tiny/16` gốc (Train từ đầu) | `5,534,452` | `0.001` | 19 | 90.54% | 95.41% | 91.27% | 96.65% | 69.23% | 36.84% | 97.76% | 90.31% | 61.85% | 300.9s |
| 6 | `ViT-Tiny/16` ImageNet (Finetune — Trần) | `5,534,452` | `0.0001` | 15 | **97.78%** | **99.01%** | **98.21%** | **99.21%** | **94.87%** | **89.47%** | **99.34%** | 94.97% | **97.78%** | 294.5s |

### Kết luận rút ra từ thực nghiệm Ablation:
1. **Vai trò của `CoordAtt` (`+6.432` params = `+0,4%`):** Bỏ `CoordAtt` làm sụt giảm toàn diện: `vn_other` tụt **`-15,79%`** (`89,47% → 73,68%`), `Supplemental` tụt **`-3,84%`**, `Tail F1` tụt **`-8,18%`**, và `Confusable F1` tụt `-0,79%`.
2. **Độ sâu tối ưu `4 Blocks`:** `2 Blocks` quá nông (`vn_other` chỉ `68,42%`); `6 Blocks` nặng thêm `+37,9%` tham số nhưng bắt đầu overfit tập crop nên `Val F1` giảm (`96,58% < 96,83%`) và tụt mạnh trên ảnh thực tế (`vn_other` giảm `-10,52%`).
3. **Vượt trội `ViT-Tiny/16` gốc train từ đầu & tiệm cận bản Pre-trained ImageNet:** `SignCCT-Coord` (`1,57M`, From Scratch) vượt `ViT-Tiny/16` Scratch (`5,53M`) tới **`+3,20%` Combined Acc**, **`+25,64%` Supplemental**, **`+52,63%` `vn_other`**; đồng thời **đạt ngang bằng 100% với bản `ViT-Tiny/16` Pre-trained ImageNet trên cả `Supplemental` (`94,87%`) lẫn `vn_other` (`89,47%`)** và nhỉnh hơn trên 13 lớp dễ nhầm (`95,21%` vs `94,97%`).

---

## 6. Kết Quả Two-Stage Detection Toàn Cảnh (`78` GT Boxes — `supplemental_test`)

Trích từ [outputs/detection_eval_report.json](outputs/detection_eval_report.json) (giao thức `bbox_canvas_reconstruction`, hoàn toàn không dùng pre-trained detector):

| Chỉ số Detection | Giá trị đo thực tế | Ghi chú kỹ thuật |
|---|---:|---|
| **Stage-1 Proposal Recall@0.5** | **`100,00%`** (`1.0`) | `Gray-World + CLAHE + HSV/LAB + Contour/MSER + NMS(0.45)` |
| **Số đề xuất TB / ảnh** | `8,46` khung | Gọn nhẹ, không bùng nổ khung dư |
| **Tỷ lệ loại bỏ nền giả (Stage 2)** | **`77,12%`** | Lọc Open-Set bằng `max_cosine_sim < 0.45` hoặc `prob < 0.35` |
| **End-to-End Detection Recall@0.5** | **`91,03%`** | Sau khi lọc nền và phân loại 52 lớp |
| **Mean Matched IoU** | **`82,75%`** | Độ khớp khung định vị cao |
| **End-to-End mAP@0.5** | **`74,72%`** | Hoàn toàn 100% From Scratch từ dữ liệu train chỉ có ảnh crop |
