# Kịch Bản Slide Thuyết Trình Phần Mô Hình `SignCCT-Coord` (9 Slides)

> **Gợi ý cho người thiết kế Slide:** Bạn có thể mở file [interactive_slide/02_model_ngochung_architecture.html](interactive_slide/02_model_ngochung_architecture.html) bằng Chrome để chụp màn hình các sơ đồ khối (Tab `00A`, `00B`, `04`, `05`, `06`, `07`) dán trực tiếp vào PowerPoint/Canva.

---

## Slide 1: Bài Toán & 4 Thách Thức Cốt Lõi Của Dữ Liệu Biển Báo VN
- **Nội dung hiển thị trên Slide:**
  - Bộ dữ liệu: `11.636` ảnh train (`9.977` Fold-Train / `1.659` Val) + `1.721` ảnh test (`52` lớp biển báo VN).
  - **4 nút thắt kỹ thuật cần giải quyết (100% From Scratch):**
    1. **Biển siêu nhỏ:** `44,8%` ảnh `< 32 px` (nhỏ nhất `7×5 px`) → dễ mất nét chữ số tốc độ.
    2. **Ngược sáng / Tối:** Lên đến `18,2%` ảnh tối (`mean_luma < 60`).
    3. **Mất cân bằng `246,5×`:** Lớp hiếm như `W.246c` chỉ có vài mẫu train.
    4. **Domain Shift & Nhạy hướng:** Cấm lật ngang (`P.123a` vs `P.123b`), tập train chỉ có ảnh crop (78 cảnh `supplemental_test` có bbox).
- **Lời thuyết trình (Speaker Notes):**
  *"Thay vì dùng mạng CNN thuần hay ViT gốc vốn cần hàng triệu ảnh pre-train, mô hình SignCCT-Coord được thiết kế từ đầu nhắm thẳng vào 4 bài toán thực tế của dữ liệu biển báo giao thông Việt Nam."*

---

## Slide 2: Tổng Quan Kiến Trúc `SignCCT-Coord` (`1,57M` Tham Số)
- **Hình chèn:** Chụp Tab `00A` hoặc `00B` trong `interactive_slide/02_model_ngochung_architecture.html`.
- **Nội dung hiển thị trên Slide:**
  - **Luồng dữ liệu:** `Ảnh 64×64` $\rightarrow$ `DetailPreservingStem` $\rightarrow$ `ConvTokenizer + CoordAtt` $\rightarrow$ `+ PosEmbed` $\rightarrow$ `4× Transformer Encoder` $\rightarrow$ `SequencePooling` $\rightarrow$ `CosineClassifier (52 lớp)`.
  - **Tổng tham số:** **`1.569.282`** (~`1,57M`, nhẹ hơn `3,53×` so với `ViT-Tiny/16` và `55×` so với `ViT-Base/16`).
  - **Chỉ dùng Encoder (Encoder-Only):** Đầu ra là 1 nhãn trong 52 lớp nên không cần Decoder sinh chuỗi.
- **Lời thuyết trình:**
  *"SignCCT-Coord là một kiến trúc lai độc lập hoàn chỉnh kết hợp ưu điểm giữ biên cục bộ của CNN ở độ phân giải cao với tầm nhìn toàn cục của 4 tầng Transformer Encoder."*

---

## Slide 3: Tiền Xử Lý (`Bicubic + Adaptive CLAHE`) & `DetailPreservingStem`
- **Hình chèn:** Chụp Tab `01` & `02` từ slide HTML.
- **Nội dung hiển thị trên Slide:**
  - **Bicubic (`4×4` = 16 pixel):** Uốn cong bậc 3 giữ mượt nét chữ số biển `< 32 px`.
  - **Adaptive CLAHE trên kênh `L` (CIELAB):** Kéo sáng cục bộ theo 3 ngưỡng (`<60`, `<110`, sáng), **giữ nguyên kênh màu `a, b`** → không lệch màu đỏ/vàng/xanh.
  - **Augment bảo toàn hướng:** Affine `±12°`, Perspective, Motion Blur, Gamma — **Cấm Horizontal Flip**.
  - **`DetailPreservingStem`:** `2× Conv 3×3 (stride=1)` + `BN` + `GELU` giữ trọn **`[B, 64, 64, 64]`** (không MaxPool sớm).
- **Lời thuyết trình:**
  *"Hầu hết mạng lớn giảm kích thước ngay từ tầng đầu làm nhòe nét biển nhỏ. Ở đây chúng em giữ nguyên 64×64 qua 2 tầng tích chập phi tuyến GELU để bóc tách sạch đường viền và chữ số rồi mới thu nhỏ."*

---

## Slide 4: `ConvTokenizer` & `Coordinate Attention (r = 8)`
- **Hình chèn:** Chụp Tab `03` & `04` từ slide HTML.
- **Nội dung hiển thị trên Slide:**
  - **Thu nhỏ 2 nấc (`64 → 32 → 16`):** Tránh gãy nét như kiểu cắt patch `16×16` thô của ViT gốc.
  - **`CoordAtt` tại `32×32` (`+6.432` params = `+0,4%`):** Tách Pooling trục dọc `H×1` & trục ngang `1×W` → Gộp & Nén (`128→16`) → `Sigmoid × x`. Giữ chính xác tọa độ trái/phải (`P.123a/b`) mà `SE-Block` (nén `1×1`) làm mất.
  - **Chuyển thành Tokens:** `flatten(2).transpose(1,2)` biến `[B, 192, 16, 16]` thành bảng **`256 tokens × 192 chiều`**.
- **Lời thuyết trình:**
  *"Chỉ với hơn 6 nghìn tham số tăng thêm, Coordinate Attention đóng vai trò như cây bút highlight theo hai trục H và W giúp phân biệt rõ hướng mũi tên và dìm nền thừa trước khi đưa sang Transformer."*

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
- **Hình chèn:** Chụp Tab `06` & `07` từ slide HTML.
- **Nội dung hiển thị trên Slide:**
  - **`SequencePooling` (`[B, 256, 192] → [B, 192]`):** Dùng `Softmax` chấm `%` độ quan trọng cho từng mảnh rồi cộng có trọng số (`matmul`) → loại bỏ rác nền 4 góc tốt hơn trung bình cộng GAP.
  - **`CosineClassifier` (`[B, 192] → [B, 52]`):** Chuẩn hóa $L_2$ cả vector ảnh & 52 vector mẫu về độ dài `1`, tính tích vô hướng ($\cos\theta$) nhân nhiệt độ $\tau$ → công bằng cho lớp hiếm + xuất `max_cosine_sim` lọc nền giả.
  - **`LogitAdjustedSmoothLoss`:** Cộng $\tau_{la}\log\pi_y$ lúc train (ép lớp hiếm đẩy logit cao) + `Label Smoothing 0.05` (hỗ trợ nhãn mềm `Mixup/CutMix`).

---

## Slide 7: Kết Quả Huấn Luyện & Kiểm Chứng Stateful Resume (Colab T4)
- **Bảng chèn (trích từ `RESULTS.md`):**
  - **Colab T4 (Epoch 20, `best_checkpoint.pt`):**
    * `Combined Test (1.721 ảnh)`: **`98,84%` Acc** | **`97,55%` Macro F1** | **`99,65%` Top-5 Acc**
    * `legacy_test (1.643)`: **`98,90%`** | `supplemental_test (78)`: **`97,44%`**
    * `vn_other`: **`94,74%`** | `street_coco`: **`98,31%`** | Ảnh `< 32 px`: **`98,95%` Acc**
  - **Stateful Checkpointing (`--resume` Ep 20 $\rightarrow$ Ep 21):** Nối tiếp chính xác LR `0.000814 → 0.000791` theo đường cong Cosine 60 bước, lưu nguyên tử đủ `RNG / Optimizer / Scheduler`.

---

## Slide 8: Thực Nghiệm Ablation 6 Mô Hình (Modal GPU L4 — 20 Epochs)
- **Bảng chèn (trích từ `outputs/ablation_6models/ABLATION_REPORT.md`):**

| Mô hình (20 epochs, cùng Fold 0) | Tham số | Combined Acc | Macro F1 | Supp Acc | `vn_other` Acc | Confusable F1 |
|---|---:|---:|---:|---:|---:|---:|
| **`SignCCT-Coord` (Full, 4 Blocks)** | **`1,57M`** | **98.61%** | **96.97%** | **94.87%** | **89.47%** | **95.21%** |
| `SignCCT-Coord` (2 Blocks) | `0,98M` | 98.14% | 95.59% | 88.46% | 68.42% | 93.68% |
| `SignCCT-Coord` (6 Blocks) | `2,16M` | 98.84% | 97.24% | 92.31% | 78.95% | 95.60% |
| Transformer tự xây (Bỏ `CoordAtt`) | `1,56M` | 98.31% | 95.91% | 91.03% | 73.68% | 94.42% |
| `ViT-Tiny/16` gốc (Train từ đầu) | `5,53M` | 95.41% | 91.27% | 69.23% | 36.84% | 90.31% |
| `ViT-Tiny/16` ImageNet (Finetune — Trần) | `5,53M` | 99.01% | 98.21% | 94.87% | 89.47% | 94.97% |

- **3 Kết luận sắc bén đọc trên Slide:**
  1. **Bỏ `CoordAtt` (`-0,4%` params)** → `vn_other` tụt **`-15,79%`**, `Tail F1` tụt **`-8,18%`**.
  2. **`4 Blocks` tối ưu hơn `2` và `6`:** `2 Blocks` quá nông (`vn_other 68,42%`), `6 Blocks` nặng hơn `+38%` nhưng bắt đầu overfit làm `vn_other` tụt **`-10,52%`**.
  3. **Đè bẹp `ViT-Tiny` gốc train từ đầu (`95,41%` / `vn_other 36,84%`)** và **ngang bằng 100% với `ViT-Tiny` Pre-trained ImageNet trên ảnh thực tế (`94,87%` Supp / `89,47%` `vn_other`)** dù nhẹ hơn `3,53×`!

---

## Slide 9: Mở Rộng Two-Stage Detection Toàn Cảnh & Tổng Kết
- **Nội dung hiển thị trên Slide:**
  - **Giai đoạn 1 (`detector.py`):** `Gray-World + CLAHE` → Lọc 3 màu VN (`HSV + LAB`) → `Contour + MSER + NMS (0.45)` → **Stage-1 Proposal Recall@0.5 = `100%`** (`8,46` khung/ảnh).
  - **Giai đoạn 2 (`inference.py`):** Chạy `SignCCT-Coord` + **Open-Set Rejection** (`max_cos < 0.45` hoặc `prob < 0.35`) → loại **`77,12%`** nền giả.
  - **Kết quả trên 78 cảnh `supplemental_test`:** `Detection Recall@0.5 = 91,03%` | `Mean Matched IoU = 82,75%` | **`mAP@0.5 = 74,72%`**.

---

## Phụ Lục: 5 Câu Hỏi Vấn Đáp Hội Đồng Thường Hỏi (Q&A)
1. **Tại sao Transformer của em chỉ có Encoder mà không có Decoder?**
   $\rightarrow$ Decoder dùng để sinh chuỗi tuần tự (dịch máy, sinh văn bản). Bài toán phân loại ảnh chỉ cần chọn 1 trong 52 lớp nên chỉ cần Encoder đọc hiểu ngữ cảnh toàn cục rồi gộp bằng `SequencePooling`.
2. **Tại sao bảng Ablation `6 Blocks` có `Combined Acc` (`98,84%`) nhỉnh hơn `4 Blocks` (`98,61%`) mà em vẫn chọn `4 Blocks`?**
   $\rightarrow$ `6 Blocks` nặng hơn `+38%` tham số (`+594k`), chạy chậm hơn, có `Val Macro F1` thấp hơn (`96,58% < 96,83%`) và tụt mạnh khi gặp ảnh thực tế khác nguồn (`Supplemental 92,31% < 94,87%`, `vn_other 78,95% < 89,47%`). `4 Blocks` tổng quát hóa ngoài miền tốt nhất.
3. **Tại sao lại phải chọn `Macro F1` thay vì chỉ nhìn `Accuracy`?**
   $\rightarrow$ Tập dữ liệu mất cân bằng `246,5×`. `Macro F1` tính trung bình ngang quyền cho cả 52 lớp (`1/52` mỗi lớp), tránh ảo giác độ chính xác cao nhờ đoán đúng vài lớp đông.
4. **Tại sao `ViT-Tiny` gốc (`5,53M`) train từ đầu lại thua xa `SignCCT-Coord` (`1,57M`)?**
   $\rightarrow$ ViT gốc cắt thẳng ảnh bằng patch `16×16` không có thiên kiến quy nạp không gian (inductive bias) của CNN nên cần hàng triệu ảnh pre-train; `SignCCT-Coord` có `DetailPreservingStem + ConvTokenizer + CoordAtt` giúp hội tụ nhanh và sắc nét từ 10k ảnh.
5. **Nếu đưa 1 biển báo ngoài 52 lớp (như `W.235`) hoặc ảnh nền đường vào thì hệ thống xử lý thế nào?**
   $\rightarrow$ Nhờ `CosineClassifier` đo góc trên siêu cầu đơn vị, hệ thống xuất `max_cosine_sim`: nếu `< 0.45` (hoặc `prob < 0.35`), bộ lọc Open-Set Rejection sẽ từ chối thay vì gán nhãn sai.
