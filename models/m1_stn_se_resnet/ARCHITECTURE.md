# Mô hình 1: STN-SE-ResNet

Tài liệu này mô tả mô hình đã chọn và những thành phần đã dùng, để các thành viên khác chọn hướng không trùng. Phần cuối là các thiết lập chung cả nhóm nên giữ giống nhau để so sánh công bằng.

- Notebook: [traffic_sign_stn_se_resnet.ipynb](traffic_sign_stn_se_resnet.ipynb)
- Kế hoạch chi tiết: [PLAN.md](PLAN.md)

## 1. Tóm tắt

| | |
|---|---|
| Họ mô hình | CNN residual (họ ResNet) |
| Thành phần đặc trưng | **Spatial Transformer (STN)** ở đầu mạng và **Squeeze-and-Excitation (SE)** trong mỗi khối residual |
| Ảnh đầu vào | 3×48×48 (RGB) |
| Số tham số | 2.855.786, gồm STN 61.014 và SE 23.488 |
| Khởi tạo | Từ đầu, không dùng pretrain |
| Framework | PyTorch, các lớp dựng từ `torch.nn` |

## 2. Kiến trúc

```
Ảnh 3×48×48
 → STN: căn chỉnh ảnh (affine)          3×48×48
 → Stem: Conv3×3(32)-BN-ReLU            32×48×48
 → Stage 1: 2×ResBlock(64)  + SE        64×48×48
 → Stage 2: 2×ResBlock(128) + SE, s=2   128×24×24
 → Stage 3: 2×ResBlock(256) + SE, s=2   256×12×12
 → Global Avg Pool → Dropout(0.3) → FC(52)
```

- **STN** (Jaderberg et al., 2015)
  - Mạng định vị gồm 3 tầng Conv-BN-ReLU-Pool (16 → 32 → 64 kênh), sau đó FC(64) → FC(6) cho ra ma trận affine θ.
  - Ảnh được biến đổi bằng `affine_grid` + `grid_sample`.
  - Nhờ vậy mô hình tự xoay, dịch và phóng to vào biển.
- **ResBlock** (He et al., 2016)
  - Công thức: `y = ReLU(SE(BN(Conv(ReLU(BN(Conv(x)))))) + shortcut(x))`.
  - Shortcut là Conv1×1+BN khi số kênh hoặc kích thước đổi.
- **SE** (Hu et al., 2018)
  - Các bước: GAP → FC(C→C/16) → ReLU → FC(C/16→C) → Sigmoid → nhân vào từng kênh.
  - Tác dụng: đánh trọng số cho từng kênh đặc trưng.
- **Khác với ResNet gốc**
  - Không dùng conv 7×7 stride 2 và maxpool ở đầu, vì ảnh đã nhỏ.
  - Chỉ có 3 stage.

**Khởi tạo trọng số**
- Conv và Linear dùng Kaiming normal.
- BN cuối mỗi ResBlock đặt γ=0.
- FC phân loại khởi tạo Normal(0, 0.01).
- Lớp cuối của STN có W=0, b=[1,0,0,0,1,0], tức ban đầu là phép đồng nhất.

## 3. Huấn luyện

| Thành phần | Lựa chọn |
|---|---|
| Loss | Cross-entropy, label smoothing 0.1 |
| Optimizer | SGD momentum 0.9 (Nesterov), weight decay 5e-4 (không áp cho BN và bias) |
| Lịch learning rate | OneCycle, max_lr 0.1; STN dùng 0.1× |
| Epoch, batch | 60 epoch, batch 128, AMP, gradient clipping 5.0 |
| Mất cân bằng lớp | `WeightedRandomSampler`, trọng số mỗi mẫu ∝ `1/sqrt(số ảnh của lớp)` |
| Tăng cường dữ liệu | Affine (xoay ±15°, dịch ±10%, co giãn 0.9–1.1, nghiêng 5°), phối cảnh, ColorJitter, Gaussian blur, RandomErasing. **Không lật ngang** |
| Chọn model | Macro F1 cao nhất trên validation |

## 4. Những gì mô hình này đã dùng, các bạn nên tránh trùng

- ResNet / khối residual
- Spatial Transformer Network
- Squeeze-and-Excitation (channel attention)
- Ảnh đầu vào 48×48 RGB
- Label smoothing kết hợp lấy mẫu cân bằng `1/sqrt(n)`
- OneCycle với SGD

**Một số hướng khác không trùng (tham khảo):**

| Hướng | Ý tưởng chính | Paper |
|---|---|---|
| CNN đa tỉ lệ kiểu VGG | Nối đặc trưng của các tầng nông vào tầng phân loại | Sermanet & LeCun, 2011 |
| DenseNet nhỏ | Mỗi tầng nhận đặc trưng của tất cả tầng trước | Huang et al., 2017 |
| CNN nhẹ kiểu MobileNet | Depthwise separable conv, inverted residual | Howard et al., 2017; Sandler et al., 2018 |
| Vision Transformer nhỏ | Chia ảnh thành patch, dùng self-attention | Dosovitskiy et al., 2021; Hassani et al., 2021 (CCT, phù hợp dữ liệu nhỏ) |
| Attention không gian | Spatial attention thay cho STN | Woo et al., 2018 (CBAM) |

Có thể đổi thêm các yếu tố khác để không trùng: loss (focal loss, class-balanced loss), optimizer (AdamW), kích thước ảnh (32×32, 64×64), hoặc tiền xử lý (ảnh xám + cân bằng histogram như Cireşan et al., 2012).

## 5. Thiết lập chung để so sánh công bằng (đề nghị cả nhóm giữ giống nhau)

| Mục | Giá trị |
|---|---|
| Dữ liệu train | `data/handoff/train.jsonl` (11.636 ảnh) |
| Dữ liệu test | Gộp `legacy_test.jsonl` + `supplemental_test.jsonl` (1.721 ảnh) |
| Số lớp | 52, theo `handoff/classes.csv` |
| Validation | `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`, nhóm theo `source + "\|" + source_image`, lấy fold đầu tiên (khoảng 15%) |
| Seed | 42 |
| Chỉ số báo cáo | Accuracy, **macro F1** (tính trên các lớp có mặt trong test), weighted F1, top-5 accuracy |
| Phân tích thêm | F1 từng lớp, confusion matrix, accuracy theo cạnh ngắn ảnh gốc (< 32, 32–64, ≥ 64 px) |
| Ràng buộc | Không dùng model hay trọng số pretrain; không dùng tập test để chọn model |

Đoạn code tách validation trong notebook (mục 2) có thể copy nguyên để cả nhóm dùng cùng một cách chia.
