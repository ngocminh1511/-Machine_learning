# Kịch Bản Slide Thuyết Trình Phần Mô Hình `SignCCT-Coord` (9 Slides — Cập Nhật Kết Quả 60 Epochs)

> **Gợi ý cho người thiết kế Slide:** Mở trực tiếp [interactive_slide/index.html](interactive_slide/index.html) (xem sơ đồ Transformer Bottom-to-Top của cả 6 mô hình) và [interactive_slide/02_model_ngochung_architecture.html](interactive_slide/02_model_ngochung_architecture.html) (xem 11 tabs giải phẫu vector từng khối) bằng Chrome/Edge để chụp màn hình chèn vào PowerPoint/Canva.

---

## Slide 1: Bài Toán & 4 Thách Thức Cốt Lõi Của Dữ Liệu Biển Báo VN
- **Nội dung hiển thị trên Slide:**
  - Bộ dữ liệu: `11.636` ảnh train (`9.977` Fold-Train / `1.659` Val) + `1.721` ảnh test (`52` lớp biển báo VN).
  - **4 nút thắt kỹ thuật cần giải quyết (100% From Scratch):**
    1. **Biển siêu nhỏ:** `44,8%` ảnh `< 32 px` (nhỏ nhất `7×5 px`) → dễ mất nét chữ số tốc độ.
    2. **Ngược sáng / Tối:** Lên đến `18,2%` ảnh tối (`mean_luma < 60`).
    3. **Mất cân bằng lớp:** Lớp hiếm như `W.246c` chỉ có 4 mẫu Fold-Train theo báo cáo đánh giá 60 epochs.
    4. **Domain Shift & Nhạy hướng:** Cấm lật ngang (`P.123a` vs `P.123b`), tập train chỉ có ảnh crop (78 cảnh `supplemental_test` có bbox).
- **Lời thuyết trình (Speaker Notes):**
  *"Thay vì dùng mạng CNN thuần hay ViT gốc vốn cần hàng triệu ảnh pre-train, mô hình SignCCT-Coord được thiết kế từ đầu nhắm thẳng vào 4 bài toán thực tế của dữ liệu biển báo giao thông Việt Nam."*

---

## Slide 2: Tổng Quan Kiến Trúc `SignCCT-Coord` (`1,57M` Tham Số)
- **Hình chèn:** Chụp sơ đồ Transformer tại `interactive_slide/model_01_full_4blk.html` hoặc Tab `00A` trong `02_model_ngochung_architecture.html`.
- **Nội dung hiển thị trên Slide:**
  - **Luồng dữ liệu:** `Ảnh 64×64` $\rightarrow$ `DetailPreservingStem` $\rightarrow$ `ConvTokenizer + CoordAtt` $\rightarrow$ `+ PosEmbed` $\rightarrow$ `4× Transformer Encoder` $\rightarrow$ `SequencePooling` $\rightarrow$ `CosineClassifier (52 lớp)`.
  - **Tổng tham số:** **`1.569.282`** (~`1,57M`, nhẹ hơn `3,53×` so với `ViT-Tiny/16` và `55×` so với `ViT-Base/16`).
  - **Chỉ dùng Encoder (Encoder-Only):** Đầu ra là 1 nhãn trong 52 lớp nên không cần Decoder sinh chuỗi.

---

## Slide 3: Tiền Xử Lý (`Bicubic + Adaptive CLAHE`) & `DetailPreservingStem`
- **Hình chèn:** Chụp Tab `01` & `02` từ `02_model_ngochung_architecture.html`.
- **Nội dung hiển thị trên Slide:**
  - **Bicubic (`4×4` = 16 pixel):** Uốn cong bậc 3 giữ mượt nét chữ số biển `< 32 px`.
  - **Adaptive CLAHE trên kênh `L` (CIELAB):** Kéo sáng cục bộ theo 3 ngưỡng (`<60`, `<110`, sáng), **giữ nguyên kênh màu `a, b`** → không lệch màu đỏ/vàng/xanh.
  - **Augment bảo toàn hướng:** Affine `±12°`, Perspective, Motion Blur, Gamma — **Cấm Horizontal Flip**.
  - **`DetailPreservingStem`:** `2× Conv 3×3 (stride=1)` + `BN` + `GELU` giữ trọn **`[B, 64, 64, 64]`** (đạt **`99,47%` Acc / `99,77%` Macro F1** trên 759 ảnh `< 32 px`!).

---

## Slide 4: `ConvTokenizer` & `Coordinate Attention (r = 8)`
- **Hình chèn:** Chụp Tab `03` & `04` từ `02_model_ngochung_architecture.html`.
- **Nội dung hiển thị trên Slide:**
  - **Thu nhỏ 2 nấc (`64 → 32 → 16`):** Tránh gãy nét như kiểu cắt patch `16×16` thô của ViT gốc.
  - **`CoordAtt` tại `32×32` (`+6.432` params = `+0,4%`):** Tách Pooling trục dọc `H×1` & trục ngang `1×W` → Gộp & Nén (`128→16`) → `Sigmoid × x`. Giữ chính xác tọa độ trái/phải (`P.123a` đạt **`100%` F1**, `P.123b` đạt **`97,83%` F1**).
  - **Chuyển thành Tokens:** `flatten(2).transpose(1,2)` biến `[B, 192, 16, 16]` thành bảng **`256 tokens × 192 chiều`**.

---

## Slide 5: `4× Transformer Encoder` (`Q, K, V` & 6 Heads)
- **Hình chèn:** Chụp sơ đồ ma trận màu `X * Wq / Wk / Wv = Q / K / V` ở Tab `05`.
- **Nội dung hiển thị trên Slide:**
  - Cộng `pos_embed [1, 256, 192]` ghim tọa độ lưới `16×16`.
  - **4 khối Encoder chạy tuần tự** (trọng số riêng, `DropPath` tăng `0 → 0.1`), mỗi khối gồm:
    1. `Pre-LN` $\rightarrow$ `MHSA (6 heads, head_dim = 32)` + `Skip 1`
    2. `Pre-LN` $\rightarrow$ `MLP (192 → 384 → 192, GELU)` + `Skip 2`
  - **Tác dụng:** 256 mảnh ghép đối chiếu trực tiếp 1-1 bất kể khoảng cách (nối đỉnh tam giác đỏ ↔ mũi tên ↔ chữ số tốc độ).

---

## Slide 6: `SequencePooling`, `CosineClassifier` & `LogitAdjustedSmoothLoss`
- **Hình chèn:** Chụp Tab `06`, `07` & `08` từ `02_model_ngochung_architecture.html`.
- **Nội dung hiển thị trên Slide:**
  - **`SequencePooling` (`[B, 256, 192] → [B, 192]`):** Dùng `Softmax` chấm `%` độ quan trọng cho từng mảnh rồi cộng có trọng số (`matmul`) → loại bỏ rác nền 4 góc.
  - **`CosineClassifier` (`[B, 192] → [B, 52]`):** Chuẩn hóa $L_2$ cả vector ảnh & 52 vector mẫu về độ dài `1`, tính $\cos\theta \times \tau$ (`\tau` hội tụ về `10.90` ở Epoch 51) → công bằng cho lớp hiếm + xuất `max_cosine_sim` lọc nền giả.
  - **`LogitAdjustedSmoothLoss`:** Cộng $\tau_{la}\log\pi_y$ lúc train + `Label Smoothing 0.05` → đưa **`Tail F1 (< 30 mẫu)` vọt lên `93,33%`** (4/5 lớp hiếm đạt `100%` F1).

---

## Slide 7: Quá Trình Hội Tụ 60 Epochs (`MixON → MixOFF`) & Stateful Resume
- **Hình chèn:** Biểu đồ SVG sinh từ `python make_curves_svg.py`.
- **Nội dung hiển thị trên Slide:**
  - **Hội tụ 2 pha (60 Epochs):**
    * **Epoch 1 → 42 (`MixON`):** Bật `Mixup/CutMix (0.3)` chống học vẹt (`Val F1` lên `97,72%`).
    * **Epoch 43 → 60 (`MixOFF`):** Tự động tắt `Mixup/CutMix` ở 30% cuối chu kỳ để tinh chỉnh sắc nét ranh giới siêu cầu → đạt đỉnh tại **Epoch 51 (`Val Macro F1 = 98,29%`)**.
  - **Kết quả Test Độc lập (`1.721` ảnh, Best Epoch 51):**
    * **`Combined`: `99,24%` Acc (chỉ sai 13/1.721 ảnh) | `98,36%` Macro F1** *(vượt mốc 20ep `98,61%` Acc / `96,97%` F1)*
    * `legacy_test`: **`99,45%` Acc** | `supplemental_test`: **`94,87%` Acc** | `< 32 px`: **`99,47%` Acc (`99,77%` F1)**
  - **Stateful Checkpointing (`--resume`):** Đã kiểm chứng dừng ở Epoch 20 (`lr = 0.000814`) và nạp chạy tiếp sang Epoch 21 (`lr = 0.000791`) không reset đường cong Cosine.

---

## Slide 8: Thực Nghiệm Ablation 6 Mô Hình Ở 60 Epochs (Modal L4 & 5× A100-80GB)
- **Bảng chèn (trích từ `outputs/ablation_6models/ABLATION_REPORT.md`):**

| Mô hình (60 epochs, cùng Fold 0) | Tham số | Combined Acc | Macro F1 | Supp Acc | `vn_other` Acc | Confusable F1 | Tail F1 (<30) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SignCCT-Coord` (Full, 4 Blocks)** | **`1,57M`** | **99.24%** | **98.36%** | **94.87%** | **89.47%** | **97.59%** | **93.33%** |
| `SignCCT-Coord` (2 Blocks) | `0,98M` | 98.90% | 97.14% | 94.87% | 89.47% | 95.87% | 84.44% |
| `SignCCT-Coord` (6 Blocks) | `2,16M` | 98.90% | 97.18% | 92.31% | 78.95% | 95.71% | 83.78% |
| Transformer tự xây (Bỏ `CoordAtt`) | `1,56M` | 99.13% | 97.66% | 94.87% | 89.47% | 96.13% | 87.78% |
| `ViT-Tiny/16` gốc (Train từ đầu) | `5,53M` | 97.56% | 94.73% | 74.36% | 36.84% | 95.53% | 76.62% |
| `ViT-Tiny/16` ImageNet (Finetune) | `5,53M` | 99.01% | 98.08% | 94.87% | 89.47% | 94.49% | 95.96% |

- **3 Kết luận đanh thép đọc trên Slide:**
  1. **`SignCCT-Coord (4 Blocks)` đứng #1 về Combined Acc và Macro F1 (`99,24%` / `98,36%`):** Vượt cả `2 Blocks` lẫn `6 Blocks` ở hai chỉ số này; `2 Blocks` bằng bản Full ở Supp và `vn_other`.
  2. **Chỉ `0,4%` tham số `CoordAtt` tạo khác biệt rõ ở nhóm khó:** Tăng **`+1,46%` Confusable F1** (biển mũi tên/tốc độ) và **`+5,55%` Tail F1** (`87,78% → 93,33%`).
  3. **Vượt luôn cả `ViT-Tiny/16` Pre-trained 1,2 triệu ảnh ImageNet** (`99,24% > 99,01%` Acc; `+3,10%` Confusable F1) dù học **100% From Scratch** và nhẹ hơn **`3,53×`**, đồng thời bỏ xa `ViT-Tiny` train từ đầu (`vn_other` chỉ `36,84%`)!

---

## Slide 9: Mở Rộng Two-Stage Detection Toàn Cảnh & Tổng Kết
- **Nội dung hiển thị trên Slide:**
  - **Giai đoạn 1 (`detector.py`):** `Gray-World + CLAHE` → Lọc 3 màu VN (`HSV + LAB`) → `Contour + MSER + NMS (0.45)` → **Stage-1 Proposal Recall@0.5 = `100%`** (`8,74` khung/ảnh).
  - **Giai đoạn 2 (`inference.py`):** Chạy `SignCCT-Coord` (60ep) + **Open-Set Rejection** (`max_cos < 0.45` hoặc `prob < 0.35`) → loại **`67,01%`** vùng nền giả.
  - **Kết quả trên 78 cảnh `supplemental_test`:** **`Detection Recall@0.5 = 93,59%`** *(tăng từ `91,03%` ở 20ep)* | `Mean Matched IoU = 79,79%` | **`mAP@0.5 = 76,42%`** *(tăng từ `74,72%`)*.

---

## Phụ Lục: 5 Câu Hỏi Vấn Đáp Hội Đồng Thường Hỏi (Q&A)
1. **Tại sao Transformer của em chỉ có Encoder mà không có Decoder?**
   $\rightarrow$ Decoder dùng để sinh chuỗi tuần tự (dịch máy, sinh văn bản). Bài toán phân loại ảnh chỉ cần chọn 1 trong 52 lớp nên chỉ cần Encoder đọc hiểu ngữ cảnh toàn cục rồi gộp bằng `SequencePooling`.
2. **Tại sao em chọn `4 Blocks` thay vì `2 Blocks` hay `6 Blocks`?**
   $\rightarrow$ Sau 60 epochs, `4 Blocks` đạt Combined Acc / Macro F1 cao nhất: `99,24%` / `98,36%` (so với `2 Blocks` `98,90%/97,14%` và `6 Blocks` `98,90%/97,18%`). `2 Blocks` đạt `84,44%` Tail F1; `6 Blocks` nhiều hơn `38%` tham số và đạt `78,95%` trên `vn_other` (thấp hơn `4 Blocks` `10,52` điểm phần trăm).
3. **Tại sao lại chọn `Macro F1` thay vì chỉ nhìn `Accuracy`?**
   $\rightarrow$ Tập dữ liệu mất cân bằng `246,5×`. `Macro F1` tính trung bình ngang quyền cho cả 52 lớp (`1/52` mỗi lớp), tránh ảo giác độ chính xác cao nhờ đoán đúng vài lớp đông.
4. **Tại sao `SignCCT-Coord` (`1,57M`, From Scratch) lại thắng được cả `ViT-Tiny/16` (`5,53M`, Pre-trained ImageNet)?**
   $\rightarrow$ `ViT-Tiny` pre-trained trên ImageNet dùng cắt patch thô `16×16` và quen với đặc trưng vật thể tự nhiên (chó, mèo, xe cộ, có bất biến lật ngang); còn `SignCCT-Coord` được thiết kế chuyên biệt cho biển báo nhỏ `< 32 px` và nhạy hướng (`DetailPreservingStem 64×64` + `CoordAtt` tách trục `H, W` + `SequencePooling` + `CosineClassifier + Logit Adjustment`), nên khi đủ 60 epochs đạt `99,24%` Acc và bỏ xa `ViT-Tiny` ImageNet `+3,10%` trên 13 biển dễ nhầm hướng/tốc độ!
5. **Nếu đưa 1 biển báo ngoài 52 lớp (như `W.235`) hoặc ảnh nền đường vào thì hệ thống xử lý thế nào?**
   $\rightarrow$ Nhờ `CosineClassifier` đo góc trên siêu cầu đơn vị, hệ thống xuất `max_cosine_sim`: nếu `< 0.45` (hoặc `prob < 0.35`), bộ lọc Open-Set Rejection sẽ từ chối thay vì gán nhãn sai.
