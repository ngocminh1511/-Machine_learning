# Mô hình 1: SE-ResNet

Tài liệu này mô tả mô hình đã chọn và những thành phần đã dùng, để các thành viên khác chọn hướng không trùng. Phần cuối là các thiết lập chung cả nhóm nên giữ giống nhau để so sánh công bằng.

> **Cập nhật:** thiết kế ban đầu là STN-SE-ResNet (thêm Spatial Transformer ở đầu mạng). Ablation cho thấy STN không cải thiện kết quả, nên **mô hình cuối bỏ STN**. Lý do ở [mục 4](#4-kết-quả-và-vì-sao-bỏ-stn). Notebook và tên thư mục vẫn giữ tên cũ; mô hình SE-ResNet chính là cấu hình `use_stn=False` trong notebook, checkpoint `outputs/ablation_no_stn.pt`.

- Notebook: [traffic_sign_stn_se_resnet.ipynb](traffic_sign_stn_se_resnet.ipynb)
- Kế hoạch ban đầu: [PLAN.md](PLAN.md)

## 1. Tóm tắt

| | |
|---|---|
| Họ mô hình | CNN residual (họ ResNet) |
| Thành phần đặc trưng | **Squeeze-and-Excitation (SE)** trong mỗi khối residual |
| Ảnh đầu vào | 3×48×48 (RGB) |
| Số tham số | 2.794.772, trong đó SE 23.488 (0,8%) |
| Khởi tạo | Từ đầu, không dùng pretrain |
| Framework | PyTorch, các lớp dựng từ `torch.nn` |
| Checkpoint | `outputs/ablation_no_stn.pt` (epoch 58, val macro F1 97,09%) |

## 2. Kiến trúc

```
Ảnh 3×48×48
 → Stem: Conv3×3(32)-BN-ReLU            32×48×48
 → Stage 1: 2×ResBlock(64)  + SE        64×48×48
 → Stage 2: 2×ResBlock(128) + SE, s=2   128×24×24
 → Stage 3: 2×ResBlock(256) + SE, s=2   256×12×12
 → Global Avg Pool → Dropout(0.3) → FC(52)
```

- **ResBlock** (He et al., 2016)
  - Công thức: `y = ReLU(SE(BN(Conv(ReLU(BN(Conv(x)))))) + shortcut(x))`.
  - Shortcut là Conv1×1+BN khi số kênh hoặc kích thước đổi.
- **SE** (Hu et al., 2018)
  - Các bước: GAP → FC(C→C/16, tối thiểu 8) → ReLU → FC(→C) → Sigmoid → nhân vào từng kênh.
  - Tác dụng: đánh trọng số cho từng kênh đặc trưng.
- **Khác với ResNet gốc**
  - Không dùng conv 7×7 stride 2 và maxpool ở đầu, vì ảnh đã nhỏ.
  - Chỉ có 3 stage; Stage 3 chiếm khoảng 76% tham số.

**Khởi tạo trọng số**
- Conv và Linear dùng Kaiming normal.
- BN cuối mỗi ResBlock đặt γ=0, nên ban đầu mỗi khối gần với phép đồng nhất.
- FC phân loại khởi tạo Normal(0, 0.01).

## 3. Huấn luyện

| Thành phần | Lựa chọn |
|---|---|
| Loss | Cross-entropy, label smoothing 0.1 |
| Optimizer | SGD momentum 0.9 (Nesterov), weight decay 5e-4 (không áp cho BN và bias) |
| Lịch learning rate | OneCycle, max_lr 0.1 |
| Epoch, batch | 60 epoch, batch 128, AMP, gradient clipping 5.0 |
| Mất cân bằng lớp | `WeightedRandomSampler`, trọng số mỗi mẫu ∝ `1/sqrt(số ảnh của lớp)` |
| Tăng cường dữ liệu | Affine (xoay ±15°, dịch ±10%, co giãn 0.9–1.1, nghiêng 5°), phối cảnh, ColorJitter, Gaussian blur, RandomErasing. **Không lật ngang** |
| Chọn model | Macro F1 cao nhất trên validation |

## 4. Kết quả và vì sao bỏ STN

**Kết quả trên tập test (1.721 ảnh, 52 lớp)**

| Chỉ số | SE-ResNet |
|---|---:|
| Accuracy | 99,01% (1.704 / 1.721) |
| Macro F1 | 98,25% |
| Weighted F1 | 99,00% |
| Top-5 accuracy | 99,65% |
| Accuracy theo cạnh ngắn ảnh gốc | < 32 px: 99,34% · 32–64 px: 98,74% · ≥ 64 px: 98,78% |
| Accuracy test gốc / test bổ sung | 99,15% (1.643 ảnh) / 96,15% (78 ảnh) |

Các số này đo lại từ checkpoint `ablation_no_stn.pt` và khớp với `outputs/ablation.csv`.

**Ablation (cùng dữ liệu, cùng 60 epoch, một seed)**

| Cấu hình | Tham số | Accuracy | Macro F1 |
|---|---:|---:|---:|
| **SE-ResNet (mô hình chọn)** | 2.794.772 | **99,01%** | **98,25%** |
| + STN (thiết kế ban đầu) | 2.855.786 | 98,78% | 98,22% |
| + STN, bỏ SE | 2.832.298 | 98,55% | 97,64% |

**Vì sao bỏ STN**
- **Không cải thiện:** thêm STN tốn 61K tham số mà accuracy thấp hơn 0,23 điểm (4 ảnh). Kiểm định McNemar exact giữa hai bản: bản có STN đúng riêng 4 ảnh, bản không STN đúng riêng 8 ảnh, p = 0,39, tức khác biệt không có ý nghĩa thống kê.
- **STN không căn thẳng biển:** trên 16 ảnh test minh họa (`outputs/10_stn.png`), STN phóng to khoảng 1,35 lần và áp **cùng một phép nghiêng** cho mọi ảnh. Biển tròn thành elip, chữ số bị nghiêng, biển chụp xiên sẵn (W.207) còn xéo thêm.
- **Dữ liệu không cần căn chỉnh:** ảnh là crop theo bounding box sát biển, phần lớn nhìn trực diện; resize thẳng về 48×48 cũng kéo biển về gần vuông. Augmentation (xoay ±15°, dịch, phối cảnh) đã giúp CNN chịu được lệch nhỏ. Vì vậy STN không có tín hiệu để học căn chỉnh theo từng ảnh.
- **Lỗi đổi chiều:** bản có STN nhầm cấm rẽ phải → cấm rẽ trái (`P.123b → P.123a`) 3 lần; SE-ResNet không nhầm lần nào.
- **SE vẫn có ích:** bỏ SE (trên bản có STN) làm macro F1 giảm 0,58 điểm.

Lưu ý: STN không phải tăng cường dữ liệu. STN là một lớp có tham số, học qua lan truyền ngược và chạy cả lúc test; augmentation là biến đổi ngẫu nhiên chỉ áp dụng lúc train (cell 17 của notebook).

## 5. Những gì mô hình này đã dùng, các bạn nên tránh trùng

- ResNet / khối residual
- Spatial Transformer Network (đã thử, không giữ trong mô hình cuối)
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

## 6. Thiết lập chung để so sánh công bằng (đề nghị cả nhóm giữ giống nhau)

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
