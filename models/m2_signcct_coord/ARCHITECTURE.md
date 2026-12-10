# Tài Liệu Kiến Trúc Mô Hình `SignCCT-Coord` (100% From Scratch)

## 1. Động Lực Thiết Kế
Tập dữ liệu biển báo giao thông Việt Nam (`11.636` ảnh train, `1.721` ảnh test, `52` lớp) tồn tại **4 thách thức thực tế**:
1. **Biển báo siêu nhỏ:** `44,8%` ảnh train có cạnh ngắn `< 32 px` (nhỏ nhất `7×5 px`), dễ mất nét chữ số tốc độ (`P.127*40/50/60/80`) nếu dùng `MaxPool` hay `stride=2` sớm.
2. **Ngược sáng / Tối cục bộ:** Một số nguồn có tỷ lệ ảnh tối (`mean_luma < 60`) cao tới `18,2%`.
3. **Mất cân bằng lớp cực đoan (`246,5×`):** Lớp đông có hàng trăm ảnh, trong khi lớp đuôi dài (`W.246c`) chỉ có vài mẫu train.
4. **Nhạy hướng mũi tên & Domain Shift:** Biển cấm rẽ trái (`P.123a`) vs rẽ phải (`P.123b`) đối xứng nhau (cấm lật ngang), và ảnh ngoài đời thực (`supplemental_test`, `vn_other`) khác phân bố ảnh crop chuẩn.

Mô hình **`SignCCT-Coord`** (*Detail-Preserving Compact Convolutional Transformer with Coordinate Attention*) kết hợp **CNN bảo toàn chi tiết** + **Coordinate Attention định vị 2 trục H/W** + **4× Pre-LN Transformer Encoder** + **Sequence Pooling** + **Cosine Classifier** để giải quyết trọn vẹn 4 thách thức trên khi huấn luyện **100% từ con số 0**.

---

## 2. Sơ Đồ Luồng Kiến Trúc Tổng Thể

```mermaid
flowchart TD
    IN["Ảnh RGB [H, W, 3] → Adaptive CLAHE (CIELAB kênh L) + Bicubic 64×64"]
    X["Input Tensor x: [B, 3, 64, 64]"]
    STEM["DetailPreservingStem\n2× Conv3×3 (s=1, p=1) + BN + GELU\n→ [B, 64, 64, 64] (19.488 params)"]
    TOK1["ConvTokenizer Stage 1\nConv3×3 (64→128, s=2) + BN + GELU\n→ [B, 128, 32, 32]"]
    CA["Coordinate Attention (r = 8)\nPool (H,1) & (1,W) → Conv1×1(128→16) → Sigmoid × x\n→ [B, 128, 32, 32] (Stage1+CA: 80.416 params)"]
    TOK2["ConvTokenizer Stage 2 + Flatten\nConv3×3 (128→192, s=2) → [B, 192, 16, 16]\nflatten(2).transpose(1,2) → [B, 256, 192] (221.568 params)"]
    POS["+ 2D Learnable pos_embed [1, 256, 192] (49.152 params)"]
    ENC["4× Transformer Encoder Blocks (1.188.096 params)\nPre-LN → MHSA (6 heads, d_k=32) + Skip 1\nPre-LN → MLP (192→384→192, GELU) + Skip 2\nDropPath: 0.0 → 0.1 → [B, 256, 192]"]
    SEQ["LayerNorm(192) + SequencePooling (577 params)\nSoftmax(Linear 192→1) · x → [B, 192]"]
    COS["CosineClassifier (9.985 params)\nL2-Norm(f) · L2-Norm(W)ᵀ × τ (init 16.0)\n→ logits [B, 52] & max_cosine_sim [B]"]
    LOSS["Train: LogitAdjustedSmoothLoss (τ_la=1.0, ε=0.05)"]
    DET["Inference Toàn Cảnh: Stage-1 HSV/LAB+MSER+NMS\n→ Stage-2 Reject nếu max_cos < 0.45 hoặc prob < 0.35"]

    IN --> X --> STEM --> TOK1 --> CA --> TOK2 --> POS --> ENC --> SEQ --> COS
    COS --> LOSS
    COS --> DET
```

---

## 3. Bảng Theo Dõi Kích Thước Tensor & Phân Bổ Tham Số (`1.569.282` Params)

| Thứ tự | Thành phần (`src/model.py`) | Đầu vào | Đầu ra | Số tham số | Tỷ lệ | Vai trò kỹ thuật |
|---:|---|---|---|---:|---:|---|
| 1 | `DetailPreservingStem` | `[B, 3, 64, 64]` | `[B, 64, 64, 64]` | `19.488` | 1,24% | Giữ nguyên `64×64` (`stride=1`), tách 64 bản đồ biên/góc phi tuyến `GELU`, không làm nhòe biển `< 32 px`. |
| 2 | `ConvTokenizer.stage1` + `CoordAtt` | `[B, 64, 64, 64]` | `[B, 128, 32, 32]` | `80.416` | 5,12% | Giảm nửa còn `32×32`, tách Pooling theo trục `H×1` và `1×W` (`r=8`) để định vị hướng mũi tên trái/phải. |
| 3 | `ConvTokenizer.stage2` + Flatten | `[B, 128, 32, 32]` | `[B, 256, 192]` | `221.568` | 14,12% | Nén xuống `16×16×192` rồi `flatten(2).transpose(1,2)` thành bảng `256` tokens × `192` chiều. |
| 4 | `pos_embed` (`nn.Parameter`) | `[B, 256, 192]` | `[B, 256, 192]` | `49.152` | 3,13% | Cộng tọa độ 2D học được cho từng token trong lưới `16×16`. |
| 5 | `4× TransformerEncoderBlock` | `[B, 256, 192]` | `[B, 256, 192]` | `1.188.096` | 75,71% | 4 tầng tuần tự (`6 heads`, `head_dim=32`, `MLP 192→384→192`, `DropPath 0→0.1`) liên kết toàn cục 256 mảnh. |
| 6 | `norm` + `SequencePooling` | `[B, 256, 192]` | `[B, 192]` | `577` | 0,04% | Tính trọng số `%` qua `Softmax` cho 256 mảnh, loại bỏ rác nền 4 góc ảnh crop, gộp bằng `matmul`. |
| 7 | `CosineClassifier` | `[B, 192]` | `logits [B, 52]` | `9.985` | 0,64% | Chuẩn hóa $L_2$ vector ảnh & 52 prototypes về độ dài `1`, nhân nhiệt độ $\tau$ (`init=16.0`), xuất kèm `max_cosine_sim`. |
| | **TỔNG CỘNG (`SignCCTCoord`)** | **`[B, 3, 64, 64]`** | **`[B, 52]`** | **`1.569.282`** | **100%** | **Nhẹ hơn `3,53×` so với `ViT-Tiny/16` (`5,53M`) và `55×` so với `ViT-Base/16` (`85,8M`).** |

---

## 4. Công Thức Toán Học Cốt Lõi
1. **Adaptive CLAHE (CIELAB kênh `L`):** Chia kênh sáng `L` thành lưới `4×4`, chọn `(clipLimit, alpha)` thích nghi: tối (`mean_luma < 60` $\rightarrow$ `2.5, 0.85`), trung bình (`< 110` hoặc `std < 35` $\rightarrow$ `1.8, 0.55`), sáng (`1.2, 0.25`); giữ nguyên kênh màu `(a, b)`.
2. **Coordinate Attention (`r = 8`):**
   $$x_h = \text{AvgPool}_{H\times 1}(x), \quad x_w = \text{AvgPool}_{1\times W}(x), \quad y = x \cdot \sigma(\text{Conv}_h(f_h)) \cdot \sigma(\text{Conv}_w(f_w))$$
3. **Multi-Head Self-Attention (`6 heads`, $d_k = 32$):**
   $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{32}}\right) V$$
4. **Sequence Pooling:**
   $$w = \text{Softmax}(\text{Linear}_{192\to 1}(X)) \in \mathbb{R}^{B \times 256 \times 1}, \quad \text{pooled} = \sum_{i=1}^{256} w_i X_i \in \mathbb{R}^{B \times 192}$$
5. **Cosine Classifier & Logit Adjusted Smooth Loss:**
   $$\text{logits} = \tau \cdot \frac{f}{\|f\|_2} \left(\frac{W}{\|W\|_2}\right)^T, \quad \mathcal{L}_{\text{LA}} = -\sum_{c=1}^{52} \tilde{y}_c \log \text{Softmax}\big(\text{logits}_c + \tau_{la} \log \pi_c\big)$$
   với $\tau_{la} = 1.0$, $\tilde{y} = (1 - \epsilon) y + \epsilon / 52$ ($\epsilon = 0.05$, hỗ trợ cả nhãn mềm Mixup/CutMix).
