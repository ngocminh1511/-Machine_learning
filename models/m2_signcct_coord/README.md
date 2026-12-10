# Gói Bàn Giao Mô Hình `SignCCT-Coord` (`m2_signcct_coord`)

- **Thành viên phụ trách:** Phạm Ngọc Hưng
- **Tên mô hình:** **`SignCCT-Coord`** (*Detail-Preserving Compact Convolutional Transformer with Coordinate Attention*)
- **Đặc điểm cốt lõi:** **100% From Scratch** (`1.569.282` tham số), không dùng pre-trained weights hay backbone thư viện ngoài; tích hợp đầy đủ phân loại 52 lớp biển báo Việt Nam + phát hiện hai giai đoạn (Two-Stage Detection) trên ảnh toàn cảnh.

---

## Hướng Dẫn Nhanh Cho Bạn Làm Báo Cáo & Làm Slide

| Mục đích | File cần mở | Nội dung chính bên trong |
|---|---|---|
| **1. Làm Slide thuyết trình (PowerPoint / Canva)** | [SLIDE_OUTLINE_THUYET_TRINH.md](SLIDE_OUTLINE_THUYET_TRINH.md) | Kịch bản chia sẵn **9 slide** (bullet ngắn hiển thị trên slide + bảng cần chèn + lời thuyết trình + 5 câu Q&A hội đồng) |
| **2. Xem sơ đồ khối & chụp hình đưa vào Slide** | [interactive_slide/02_model_ngochung_architecture.html](interactive_slide/02_model_ngochung_architecture.html) | Mở trực tiếp bằng Chrome/Edge (offline): có Sơ đồ Tổng quan 1 trang, Chu trình dọc Top→Down và minh họa vector màu cho từng khối |
| **3. Viết chương Kiến trúc mô hình trong Báo cáo** | [ARCHITECTURE.md](ARCHITECTURE.md) | Sơ đồ Mermaid, bảng biến đổi Tensor `[B,3,64,64] → [B,52]`, phân bổ tham số từng khối (`1.569.282`), công thức toán học |
| **4. Viết chương Thực nghiệm & Ablation trong Báo cáo** | [RESULTS.md](RESULTS.md) và [outputs/ablation_6models/ABLATION_REPORT.md](outputs/ablation_6models/ABLATION_REPORT.md) | Kết quả Colab T4 (20 ep + Resume Ep 21), kết quả **6 mô hình Ablation & ViT đối chứng trên Modal GPU L4**, và **Two-Stage Detection** (`mAP@0.5 = 74,72%`) |
| **5. Mã nguồn & Checkpoints tái lập** | `src/` và `outputs/` | Toàn bộ file `.py`, `configs/default.yaml`, `best_checkpoint.pt`, `eval_report.json`, `history.csv` của bản chính và 6 bản Ablation |

---

## Tóm Tắt 4 Con Số Nổi Bật Nhất Của `SignCCT-Coord`

1. **Siêu gọn nhẹ, 100% From Scratch:** Chỉ **`1.569.282` tham số** (nhẹ hơn **3,53×** so với `ViT-Tiny/16` gốc `5,53M` và nhẹ hơn **55×** so với `ViT-Base/16` `85,8M`).
2. **Hiệu năng phân loại 52 lớp xuất sắc (20 epochs):**
   - Bản Colab T4 (`max_cycle_epochs=60`, Ep 20): **`98,84%` Combined Acc** | **`97,55%` Macro F1** | **`97,44%` Supplemental** | **`94,74%` `vn_other`** | **`98,95%` ảnh `< 32 px`**.
   - Bản đối chứng 6 mô hình trên Modal GPU L4 (`Cosine 20 epochs`): **`98,61%` Combined Acc** | **`96,97%` Macro F1** | **`94,87%` Supplemental** | **`89,47%` `vn_other`** — **ngang bằng 100% với `ViT-Tiny` Pre-trained ImageNet trên ảnh thực tế (`94,87%` / `89,47%`)**, và **đè bẹp `ViT-Tiny` train từ đầu (`95,41%` Acc / `36,84%` `vn_other`)**!
3. **Chứng minh rõ giá trị của `CoordAtt` & `4 Blocks`:** Bỏ `CoordAtt` (chỉ bớt `0,4%` tham số) làm `vn_other` tụt **`-15,79%`** và `Tail F1` tụt **`-8,18%`**; giảm còn `2 Blocks` làm `vn_other` tụt **`-21,05%`**; tăng lên `6 Blocks` tăng `+38%` tham số nhưng lại giảm tổng quát hóa ngoài miền (`vn_other` tụt **`-10,52%`**).
4. **Phát hiện hai giai đoạn (Two-Stage Detection, không cần YOLO pre-trained):** Đạt **Stage-1 Proposal Recall@0.5 = `100%`**, đuổi **`77,12%`** vùng nền giả bằng `Cosine Rejection (≥ 0.45)`, đạt **`Mean Matched IoU = 82,75%`** và **`mAP@0.5 = 74,72%`** trên 78 cảnh toàn cảnh `supplemental_test`.
