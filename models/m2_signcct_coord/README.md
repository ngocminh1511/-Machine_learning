# Gói Bàn Giao Mô Hình `SignCCT-Coord` (`m2_signcct_coord`)

- **Thành viên phụ trách:** Phạm Ngọc Hưng
- **Tên mô hình:** **`SignCCT-Coord`** (*Detail-Preserving Compact Convolutional Transformer with Coordinate Attention*)
- **Đặc điểm cốt lõi:** **100% From Scratch** (`1.569.282` tham số), không dùng pre-trained weights hay backbone thư viện ngoài; tích hợp đầy đủ phân loại 52 lớp biển báo Việt Nam + phát hiện hai giai đoạn (Two-Stage Detection) trên ảnh toàn cảnh.

---

## Hướng Dẫn Nhanh Cho Bạn Làm Báo Cáo & Làm Slide

| Mục đích | File cần mở | Nội dung chính bên trong |
|---|---|---|
| **1. Làm Slide thuyết trình (PowerPoint / Canva)** | [SLIDE_OUTLINE_THUYET_TRINH.md](SLIDE_OUTLINE_THUYET_TRINH.md) | Kịch bản chia sẵn **9 slide** cập nhật trọn kết quả **60 epochs** (bullet ngắn + bảng 6 mô hình 60ep + lời thuyết trình + 5 câu Q&A hội đồng) |
| **2. Mở trực tiếp bộ Slide HTML tương tác (6 Mô hình + Slide 02)** | [interactive_slide/index.html](interactive_slide/index.html) & [interactive_slide/02_model_ngochung_architecture.html](interactive_slide/02_model_ngochung_architecture.html) | Trang tổng hợp 6 kiến trúc Transformer (`model_01..06`, sơ đồ *Attention Is All You Need* bấm xem từng khối) + Slide thuyết trình 11 tabs vector |
| **3. Viết chương Kiến trúc mô hình trong Báo cáo** | [ARCHITECTURE.md](ARCHITECTURE.md) | Sơ đồ Mermaid, bảng biến đổi Tensor `[B,3,64,64] → [B,52]`, phân bổ tham số từng khối (`1.569.282`), công thức toán học |
| **4. Viết chương Thực nghiệm & Ablation 60 Epochs** | [RESULTS.md](RESULTS.md) và [outputs/ablation_6models/ABLATION_REPORT.md](outputs/ablation_6models/ABLATION_REPORT.md) | Kết quả huấn luyện trọn **60 epochs** (`Best Ep 51: 99,24% Acc / 98,36% F1`), đối chứng **6 mô hình Transformer @ 60 epochs** (kèm bảng tiến triển `20ep → 60ep`), kiểm chứng `--resume` và **Two-Stage Detection** (`mAP@0.5 = 76,42%`) |
| **5. Mã nguồn & Checkpoints tái lập** | `src/` và `outputs/` | Toàn bộ file `.py`, `configs/default.yaml`, `best_checkpoint.pt` (60ep), `eval_report.json`, `history.csv` của bản chính và 6 bản Ablation |

---

## Tóm Tắt 4 Con Số Nổi Bật Nhất Của `SignCCT-Coord` (Chu Kỳ Chuẩn 60 Epochs)

1. **Siêu gọn nhẹ, 100% From Scratch:** Chỉ **`1.569.282` tham số** (nhẹ hơn **3,53×** so với `ViT-Tiny/16` gốc `5,53M` và nhẹ hơn **55×** so với `ViT-Base/16` `85,8M`).
2. **Đứng #1 về Combined Acc và Macro F1 trong 6 mô hình ở 60 Epochs:**
   - Đạt **`99,24%` Combined Acc** (chỉ sai 13 / 1.721 ảnh) | **`98,36%` Combined Macro F1** | **`99,45%` Legacy Acc** | **`94,87%` Supplemental** | **`89,47%` `vn_other`** | **`99,47%` ảnh siêu nhỏ `< 32 px`** | **`97,59%` Confusable F1** | **`93,33%` Tail F1 (`< 30` mẫu)**.
   - Đánh bại luôn cả **`ViT-Tiny/16` Pre-trained trên 1,2 triệu ảnh ImageNet** (`99,01%` Acc / `98,08%` F1 / `94,49%` Confusable F1) và bỏ xa **`ViT-Tiny/16` train từ đầu** (`97,56%` Acc / `36,84%` `vn_other`)!
3. **Chứng minh đanh thép giá trị của `CoordAtt` & độ sâu `4 Blocks` ở 60 Epochs:**
   - **Bỏ `CoordAtt` (`-0,4%` params):** Làm `Macro F1` giảm `-0,70%`, nhóm 13 biển dễ nhầm hướng/tốc độ giảm `-1,46%` (`97,59% → 96,13%`), và nhóm lớp hiếm `Tail F1` tụt **`-5,55%`** (`93,33% → 87,78%`).
   - **`4 Blocks` dẫn đầu về Combined Acc và Macro F1:** `2 Blocks` đạt `98,90%` Acc / `84,44%` Tail F1 và bằng bản Full ở Supp, `vn_other`; `6 Blocks` nhiều hơn `38%` tham số, đạt `78,95%` trên `vn_other` và `83,78%` Tail F1.
4. **Phát hiện hai giai đoạn (Two-Stage Detection, không cần YOLO pre-trained):** Đạt **Stage-1 Proposal Recall@0.5 = `100%`**, **End-to-End Detection Recall@0.5 = `93,59%`** (tăng từ `91,03%` ở 20ep) và **`mAP@0.5 = 76,42%`** trên 78 cảnh toàn cảnh `supplemental_test`.
