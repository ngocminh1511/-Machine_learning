# MultiScaleSignCNN

Mô hình phân loại một ảnh crop biển báo giao thông vào một trong 52 lớp. Kiến trúc, cách chia dữ liệu và kết quả dưới đây mô tả lần huấn luyện đã hoàn tất trên Modal.

- [Mã kiến trúc và huấn luyện](traffic_multiscale.py)
- [Script chạy trên Modal](train_traffic_modal.py)
- [Tài liệu kiến trúc STN-SE-ResNet của nhóm](../m1_stn_se_resnet/ARCHITECTURE.md)

## 1. Tóm tắt

| Mục | Giá trị |
|---|---|
| Họ mô hình | CNN đa tỉ lệ |
| Thành phần chính | Ba khối tích chập hai nhánh và tầng phân loại kết hợp đặc trưng từ hai stage |
| Đầu vào | Một ảnh crop RGB `3×48×48` |
| Đầu ra | 52 logits, mỗi giá trị ứng với một lớp trong `classes.csv` |
| Số tham số | 549.996 |
| Xây dựng và khởi tạo | Tự định nghĩa từng lớp bằng PyTorch, khởi tạo theo mặc định của các lớp `torch.nn` và huấn luyện từ đầu |
| Phạm vi | Phân loại crop có sẵn. Với ảnh đường phố có nhiều biển, cần bước phát hiện và cắt từng biển trước khi phân loại. |

## 2. Kiến trúc

Kích thước dưới đây theo thứ tự kênh × chiều cao × chiều rộng.

```text
Ảnh RGB                                  3×48×48
 → Stem       Conv3×3(3→24) + BN + ReLU  24×48×48
 → Stage 1    MultiScaleBlock(24→48)     48×24×24
 → Stage 2    MultiScaleBlock(48→96)     96×12×12  → Global Avg Pool → 96
 → Stage 3    MultiScaleBlock(96→160)   160×6×6    → Avg Pool 2×2    → 640
 → Nối hai vector đặc trưng                      96 + 640 = 736
 → Linear(736→192) → LayerNorm → ReLU → Dropout(0,3)
 → Linear(192→52)                                52 logits
```

- **Khối đa tỉ lệ.** Hai nhánh `Conv3×3` và `Conv5×5` cùng đọc một đầu vào. Mỗi nhánh tạo một nửa số kênh đầu ra, dùng BatchNorm và ReLU. Nhánh `3×3` xử lý vùng lân cận nhỏ, còn nhánh `5×5` có vùng quan sát rộng hơn ở cùng độ phân giải.
- **Trộn đặc trưng.** Nối hai nhánh theo chiều kênh, dùng `Conv1×1 → BatchNorm → ReLU` để trộn thông tin, rồi giảm một nửa chiều cao và chiều rộng bằng max pooling `2×2`.
- **Kết hợp hai độ sâu.** Stage 2 được lấy trung bình toàn cục thành 96 giá trị. Stage 3 được lấy trung bình theo lưới `2×2` thành 640 giá trị, giữ thông tin vị trí tương đối của các phần như mũi tên và chữ số. Tầng phân loại nhận cả hai vector.

## 3. Huấn luyện

| Thành phần | Cấu hình |
|---|---|
| Môi trường | Modal GPU Tesla T4, PyTorch 2.7.1, AMP với `autocast` và `GradScaler` |
| Tiền xử lý | Chuyển sang RGB, resize song tuyến tính về `48×48`, chia pixel cho 255 và chuẩn hóa từng kênh bằng mean/std ước lượng từ tối đa 3.000 crop train |
| Tăng cường ảnh train | Affine với xoay ±12°, dịch tối đa 7% mỗi trục và co giãn 0,9–1,1. ColorJitter và Gaussian blur xác suất 15%. Giữ hướng trái/phải của biển. |
| Cân bằng lớp | `WeightedRandomSampler` lấy mẫu có hoàn lại, trọng số mỗi mẫu là `1 / sqrt(số ảnh train của lớp)` |
| Loss | Cross-entropy với label smoothing 0,05 |
| Optimizer | AdamW với learning rate ban đầu 0,002 và weight decay 0,0005 |
| Lịch learning rate | Cosine annealing theo epoch, giảm về 0,00002 |
| Số epoch và batch size | 60 epoch, 128 ảnh mỗi batch train |
| Chọn checkpoint | Giữ epoch có Macro F1 cao nhất trên validation, sau đó nạp checkpoint này để đánh giá test |

## 4. Thành phần riêng của mô hình

Đặc trưng của MultiScaleSignCNN là tích chập song song `3×3` và `5×5`, trộn kênh bằng tích chập `1×1` và kết hợp đầu ra pooling của hai stage. Các stage nối tiếp bằng max pooling. STN-SE-ResNet trong tài liệu mẫu dùng biến đổi affine học được, khối residual và SE để xử lý đặc trưng.

## 5. Thiết lập chung để so sánh với mô hình của nhóm

| Mục | Giá trị |
|---|---|
| Nguồn train/validation | [train.jsonl](../../data/handoff/train.jsonl) gồm 11.636 crop, chia thành 9.977 train và 1.659 validation |
| Chia validation | Lấy fold đầu tiên của `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`. Khóa nhóm ghép `source` với `source_image` để các crop cùng ảnh nguồn thuộc cùng một tập. |
| Test gốc và test bổ sung | [legacy_test.jsonl](../../data/handoff/legacy_test.jsonl) có 1.643 crop. [supplemental_test.jsonl](../../data/handoff/supplemental_test.jsonl) có 78 crop. Báo cáo cả điểm tách riêng và điểm gộp. |
| Danh mục lớp | 52 lớp theo [classes.csv](../../data/handoff/classes.csv) |
| Seed | 42 |
| Chỉ số | Accuracy, Macro F1 trên các lớp có nhãn thật trong tập đang đo, Weighted F1 và Top-5 Accuracy |

## 6. Kết quả đã đo

Checkpoint được chọn ở **epoch 48**, với **96,42% Macro F1 trên validation**.

| Tập test | Số ảnh | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Test gốc | 1.643 | 98,97% | 98,55% |
| Test bổ sung | 78 | 93,59% | 89,05% |
| **Gộp** | **1.721** | **98,72%** | **98,09%** |

Mô hình dự đoán đúng **1.699/1.721 ảnh test gộp**. Tập bổ sung có ít mẫu, nên đọc điểm của tập này cùng với số ảnh khi so sánh hai nguồn.

- [Checkpoint epoch 48](traffic_multiscale_runs/5a994e160cec/best_model.pt)
- [Kết quả đầy đủ](traffic_multiscale_runs/5a994e160cec/results.json)
- [Lịch sử 60 epoch](traffic_multiscale_runs/5a994e160cec/history.csv)
- [Ma trận nhầm lẫn trên test gộp](traffic_multiscale_runs/5a994e160cec/confusion_matrix.csv)
