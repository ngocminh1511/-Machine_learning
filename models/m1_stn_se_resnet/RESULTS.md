# Kết quả Mô hình 1 (SE-ResNet): nguồn số liệu chuẩn

File này là **nguồn số liệu duy nhất cho M1**. Khi viết báo cáo, slide hay trả lời câu hỏi về M1, lấy số ở đây. Nếu số trong file khác (notebook, `results.json`, ảnh trong `outputs/`) không khớp với file này, **file này đúng**; mục 1 giải thích vì sao.

## 1. Đọc trước: những chỗ dễ đọc sai

| Dễ hiểu nhầm | Thực tế |
|---|---|
| Thư mục tên `m1_stn_se_resnet`, notebook tên `traffic_sign_stn_se_resnet.ipynb` | Tên cũ. **Mô hình cuối là SE-ResNet, không có STN.** |
| `outputs/best_model.pt` là mô hình cuối | **Sai.** Đây là bản cũ có STN (`use_stn=True`). Mô hình cuối là **`outputs/ablation_no_stn.pt`** (`use_stn=False, use_se=True`). |
| `outputs/results.json`, `per_class_report.csv`, ảnh `05_…` đến `12_…` | Đều sinh từ **bản có STN** (`"model": "STN-SE-ResNet"`, 2.855.786 tham số, accuracy 98,78%). **Không dùng làm số của M1.** |
| Dòng "Bỏ STN" trong `ablation.csv` hay `results.json["ablation"]` | Đây **chính là SE-ResNet cuối cùng** (2.794.772 tham số, 99,01%). |
| M1 trong `compare_m1_vs_resnet18.ipynb` | Notebook này train lại M1 **có STN** (98,37%, 1.693 ảnh đúng). **Không dùng số M1 trong notebook này.** Chỉ lấy số ResNet-18 từ đó. |
| Kết quả test chia theo nguồn ảnh (test gốc / test bổ sung, `by_source`) | **Không báo cáo.** Mọi chỉ số chỉ tính trên **toàn bộ tập test 1.721 ảnh**. |
| SE-ResNet có accuracy cao hơn ResNet nên SE "tốt hơn rõ" | Không. Hai mô hình chỉ khác nhau 1 ảnh, McNemar p = 1,0 → **ngang nhau về thống kê** (mục 4). |

## 2. Mô hình cuối

- Kiến trúc: Stem Conv 3×3 (32) → 3 stage, mỗi stage 2 SE-ResBlock, số kênh 64 / 128 / 256, stride 1 / 2 / 2 → Global Avg Pool → Dropout 0,3 → FC 52 lớp. Chi tiết: [ARCHITECTURE.md](ARCHITECTURE.md).
- Ảnh vào 48×48, **train từ đầu**, không dùng trọng số pretrain.
- Checkpoint: `outputs/ablation_no_stn.pt`. Lịch sử train: `outputs/ablation_no_stn_history.csv`.
- Tham số: **2.794.772**; khối SE chiếm khoảng 23K (≈ 0,8%).
- Kích thước file 11,2 MB · 1,82 GFLOPs mỗi ảnh · CPU 1 luồng ≈ 18,3 ms/ảnh (đo trên máy local).

## 3. Kết quả trên tập test (toàn bộ 1.721 ảnh)

| Chỉ số | Giá trị |
|---|---:|
| Ảnh đoán đúng | **1.704 / 1.721** (sai 17) |
| Accuracy | **99,01%** |
| Macro-F1 | **98,25%** |
| Weighted-F1 | **99,00%** |
| Top-5 accuracy | **99,65%** |
| Macro-F1 trên 20 lớp hiếm (< 150 ảnh train) | 97,53% |

Validation (dùng để chọn checkpoint): epoch tốt nhất **58 / 60**, val macro-F1 **97,09%**, val accuracy 98,25%.

Accuracy theo kích thước biển (cạnh ngắn của ảnh crop):

| Kích thước | Số ảnh | Accuracy |
|---|---:|---:|
| < 32 px | 759 | 99,34% |
| 32–64 px | 633 | 98,74% |
| ≥ 64 px | 329 | 98,78% |

Các cặp nhầm nhiều nhất (thật → đoán):

| Thật | Đoán | Số lần |
|---|---|---:|
| P.127*60 (tốc độ tối đa 60) | P.127*80 (tốc độ tối đa 80) | 3 |
| W.201b (chỗ ngoặt nguy hiểm vòng bên phải) | P.123b (cấm rẽ phải) | 2 |
| P.124b1 | P.124a* | 1 |
| P.127*40 | W.224 | 1 |
| P.127*80 | P.127*60 | 1 |

Lỗi chủ yếu nằm ở các biển chỉ khác nhau chi tiết nhỏ: chữ số tốc độ, hướng mũi tên.

## 4. Ablation: có SE và không có SE

Cùng dữ liệu, cùng augmentation, cùng cấu hình train, 60 epoch, một seed mỗi mô hình. "ResNet" là cùng kiến trúc nhưng bỏ toàn bộ khối SE.

| Mô hình | Tham số | Ảnh đúng | Accuracy | Macro-F1 | Weighted-F1 | Top-5 | Val macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet (không SE) | 2.771.284 | 1.703 | 98,95% | **98,60%** | 98,95% | **99,77%** | 97,12% |
| **SE-ResNet (chọn)** | 2.794.772 | **1.704** | **99,01%** | 98,25% | **99,00%** | 99,65% | 97,09% |

Cách đọc:
- Hai mô hình chỉ khác nhau ở 7 ảnh: 4 ảnh SE-ResNet đúng mà ResNet sai, 3 ảnh ngược lại. McNemar p = 1,0, nên **không có khác biệt có ý nghĩa thống kê**.
- SE-ResNet có macro-F1 thấp hơn dù đúng nhiều hơn 1 ảnh. Lý do: macro-F1 tính trung bình đều 52 lớp, và SE-ResNet sai 2/5 ảnh của lớp hiếm W.205c. Lớp này chỉ có 5 ảnh test nên làm macro-F1 giảm khoảng 0,48 điểm.
- Chênh lệch giữa các lần chạy trên GPU khoảng 0,4 điểm accuracy, lớn hơn mức chênh giữa hai mô hình.
- Số của ResNet (không SE) lấy từ lần chạy trên Colab. File dự đoán của mô hình này chưa có trong repo.

Lịch sử thiết kế, không phải mô hình cuối: bản có STN (`best_model.pt`) đạt 1.700 ảnh đúng, accuracy 98,78%, macro-F1 98,22%. So với SE-ResNet, McNemar p = 0,39, nên STN không giúp; vì vậy mô hình cuối bỏ STN.

## 5. So sánh với ResNet-18 (torchvision)

Cùng train / val / test, cùng augmentation, 60 epoch. ResNet-18 dùng ảnh vào 112 px. Số ResNet-18 lấy từ `compare_m1_vs_resnet18.ipynb`.

| Mô hình | Pretrain | Ảnh vào | Tham số | GFLOPs | Ảnh đúng | Accuracy | Macro-F1 | Weighted-F1 | Top-5 | Macro-F1 lớp hiếm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet | Không | 48 px | 2,77 M | 1,82 | 1.703 | 98,95% | 98,60% | 98,95% | 99,77% | — |
| **SE-ResNet** | Không | 48 px | 2,79 M | 1,82 | 1.704 | 99,01% | 98,25% | 99,00% | 99,65% | 97,53% |
| ResNet-18 từ đầu | Không | 112 px | 11,2 M | 0,97 | 1.684 | 97,85% | 96,81% | 97,85% | 99,71% | 95,48% |
| ResNet-18 fine-tune | ImageNet | 112 px | 11,2 M | 0,97 | 1.705 | 99,07% | 98,62% | 99,07% | 99,65% | 98,43% |

Thông tin thêm về ResNet-18: từ đầu đạt val 97,04% ở epoch 43, train 44,1 phút; fine-tune đạt val 97,43% ở epoch 41, train 44,2 phút; file 44,9 MB; CPU 1 luồng ≈ 15,1 ms/ảnh.

Cách đọc:
- SE-ResNet nhỏ hơn ResNet-18 khoảng 4 lần về tham số, train từ đầu mà vẫn đúng nhiều hơn ResNet-18 train từ đầu 20 ảnh.
- SE-ResNet kém ResNet-18 fine-tune 1 ảnh, nhưng ResNet-18 fine-tune được hưởng lợi từ pretrain ImageNet.
- GFLOPs của ResNet-18 thấp hơn vì stem của nó giảm kích thước ảnh 4 lần ngay đầu mạng; SE-ResNet giữ độ phân giải 48×48 ở stage 1.
- Chưa có kiểm định McNemar giữa SE-ResNet và ResNet-18, vì file dự đoán của ResNet-18 chưa có trong repo.

## 6. Quá trình huấn luyện (`ablation_no_stn_history.csv`)

| Epoch | lr | Train loss | Train acc | Val loss | Val acc | Val macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,004 | 3,75 | 7,7% | 3,22 | 20,2% | 7,3% |
| 16 | 0,100 (đỉnh) | 2,04 | 53,7% | 1,36 | 61,7% | 55,6% |
| 30 | 0,078 | 1,01 | 94,6% | 0,27 | 96,1% | 94,1% |
| 58 (chọn) | 0,001 | 0,81 | 98,8% | 0,16 | 98,25% | 97,09% |
| 60 | 0,0001 | 0,81 | 98,98% | 0,16 | 98,07% | 96,96% |

- Train loss tính **có** label smoothing 0,1, nên không thể xuống dưới khoảng 0,71 với 52 lớp. Val loss là cross-entropy thường. Vì vậy train loss cao hơn val loss là bình thường, không phải lỗi.
- Train acc thấp hơn val acc gần như suốt quá trình, vì ảnh train có augmentation và mô hình bật dropout khi train.
- Val loss không tăng trở lại ở cuối, nên không có dấu hiệu overfit.

## 7. Cấu hình huấn luyện

SGD Nesterov (momentum 0,9, weight decay 5e-4) · OneCycle, max_lr 0,1 · 60 epoch, batch 128, AMP, clip gradient 5,0 · cross-entropy với label smoothing 0,1 · WeightedRandomSampler với trọng số ∝ 1/√n · seed 42. Augmentation chỉ áp dụng cho ảnh train, trong `SignDataset.__getitem__` của notebook: xoay ±15°, dịch, phối cảnh, đổi màu, blur, random erasing, không lật ngang.

Dữ liệu: train 9.977 · val 1.659 · test 1.721 ảnh · 52 lớp.

## 8. Giới hạn

- Mỗi mô hình chỉ chạy một seed, nên chênh lệch dưới khoảng 0,4 điểm accuracy không đủ để kết luận mô hình nào tốt hơn.
- Notebook chưa được sửa để bỏ STN. SE-ResNet là cấu hình ablation `use_stn=False` trong notebook gốc.
