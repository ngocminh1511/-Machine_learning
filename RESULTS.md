# Tổng hợp kết quả: phân loại biển báo giao thông Việt Nam (52 lớp)

Tài liệu này tổng hợp các kết quả **đã trình bày trên slide** ([slide/index.html](slide/index.html)). Mọi số liệu dưới đây khớp với slide. Nếu cần chi tiết hơn, xem tài liệu riêng của từng mô hình ở cuối trang.

## 1. Bài toán và dữ liệu

- **Bài toán:** nhận vào một ảnh đã cắt quanh biển báo (crop), trả về một nhãn trong 52 lớp. Việc phát hiện vị trí biển trong ảnh toàn cảnh là bước đứng trước, không thuộc phạm vi đánh giá.
- **Dữ liệu:** 13.357 crop có nhãn, 52 lớp. Phân bố lớp mất cân bằng: 13 lớp có dưới 100 ảnh. Có 44,7% crop có cạnh ngắn dưới 32 px.
- **Thu thập:** tìm ảnh theo mã biển → tải và lọc ảnh lỗi → đề xuất vùng crop theo màu → duyệt nhãn bằng mắt → xuất PNG và manifest.
- **Chia tập:** StratifiedGroupKFold (7 fold, seed 42, lấy fold đầu), chia theo nhóm ảnh nguồn để ảnh cùng nguồn không rơi vào cả train lẫn test.

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 9.977 | Cập nhật trọng số |
| Validation | 1.659 | Chọn checkpoint theo macro-F1 |
| Test | 1.721 | Chỉ dùng để báo cáo kết quả cuối |

Ba mô hình dùng chung cách chia này và đều **train từ đầu, không pretrain**.

## 2. Tổng hợp kết quả ba mô hình

Kết quả trên toàn bộ tập test 1.721 ảnh:

| | M1 · SE-ResNet | M2 · SignCCT-Coord | M3 · Multi-Scale CNN |
|---|---:|---:|---:|
| Ý tưởng chính | Residual + chú ý theo kênh | Tích chập + Transformer + chú ý theo tọa độ | Hai nhánh 3×3 ‖ 5×5 + đặc trưng hai độ sâu |
| Ảnh vào | 48 × 48 | 64 × 64, CLAHE | 48 × 48 |
| Số tham số | 2.794.772 | 1.569.282 | **549.996** |
| Epoch đã chạy · checkpoint | 60 · epoch 58 | 60 · epoch 51 | 60 · epoch 48 |
| Val macro-F1 | 97,09% | **98,29%** | 96,42% |
| **Số ảnh đúng** | 1.704 | **1.708** | 1.699 |
| **Accuracy** | 99,01% | **99,24%** | 98,72% |
| **Macro-F1** | 98,25% | **98,36%** | 98,09% |
| Weighted-F1 | 99,00% | **99,25%** | — |
| Top-5 accuracy | **99,65%** | 99,54% | — |

Dấu "—" nghĩa là chỉ số này chưa được lưu trong lần chạy của M3, không phải bằng 0.

**Nhận xét**

- **Ba mô hình chênh nhau tối đa 9 ảnh đúng.** Một ảnh tương ứng khoảng 0,06 điểm phần trăm accuracy, nên chênh lệch 4–9 ảnh không đủ để nói mô hình nào vượt trội.
- **M2** cao nhất ở accuracy, macro-F1 và weighted-F1; **M1** cao nhất ở top-5.
- **M3** đạt kết quả gần hai mô hình kia với khoảng 1/5 số tham số của M1.
- Cả ba đều train 60 epoch. M2 trước đây chỉ train 20 epoch (98,84% accuracy, macro-F1 97,55%); train lại đủ 60 epoch đã thu hẹp điểm yếu ở lớp hiếm.
- Đây là so sánh ba triển khai hoàn chỉnh, khác nhau cả kiến trúc, tiền xử lý, bộ tối ưu và lịch học. Vì vậy không gán toàn bộ chênh lệch cho riêng kiến trúc.

## 3. Mô hình 1: SE-ResNet

**Kiến trúc:** ResNet thu nhỏ cho ảnh 48×48, bỏ Conv 7×7 và MaxPool ở đầu để không mất chi tiết. Mạng gồm 3 stage, tổng cộng 6 SE-ResBlock. Stage 3 chiếm 76% tham số. Toàn bộ khối SE chỉ có 23K tham số (0,8%).

**Huấn luyện:**

| Thành phần | Cấu hình |
|---|---|
| Loss | Cross-entropy, label smoothing 0,1 |
| Bộ tối ưu, lịch học | SGD Nesterov (momentum 0,9, weight decay 5e-4), OneCycle với max_lr 0,1 |
| Epoch, batch | 60 epoch, batch 128, AMP, clip gradient 5,0 |
| Mất cân bằng lớp | WeightedRandomSampler với trọng số ∝ 1/√n |
| Tăng cường | Xoay, dịch, phối cảnh, màu, blur, erasing; không lật ngang |

**Quá trình huấn luyện:**

- Từ epoch 1 đến 16, learning rate còn tăng, val accuracy khoảng 62%.
- Từ epoch 17 đến 30, val accuracy tăng từ 67% lên 96%.
- Từ epoch 30 đến 60, learning rate giảm và mô hình hội tụ.
- Checkpoint ở epoch 58 có val accuracy 98,25%. Val loss không tăng lại, nên không có dấu hiệu overfit.

**Kết quả test:**

| Chỉ số | Giá trị |
|---|---:|
| Số ảnh đúng | 1.704 / 1.721 |
| Accuracy | 99,01% |
| Macro-F1 | 98,25% |
| Weighted-F1 | 99,00% |
| Top-5 accuracy | 99,65% |

Accuracy trên ảnh có cạnh ngắn dưới 32 px là 99,34% (759 ảnh).

**Ablation: có SE và không có SE**

| 1.721 ảnh test | Tham số | Số ảnh đúng | Accuracy | Macro-F1 | Weighted-F1 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet (không SE) | 2.771.284 | 1.703 | 98,95% | **98,60%** | 98,95% | **99,77%** |
| SE-ResNet | 2.794.772 | **1.704** | **99,01%** | 98,25% | **99,00%** | 99,65% |

Hai mô hình chỉ khác nhau ở 7 ảnh (4 và 3). Kiểm định McNemar cho p = 1,0, nên **hai mô hình ngang nhau**. Các lỗi còn lại cần chi tiết vị trí (60 ↔ 80 km/h, hướng mũi tên), trong khi SE chỉ chọn kênh nên ít tác dụng.

**So sánh với ResNet-18** (cùng cách chia tập, cùng augmentation, 60 epoch):

| 1.721 ảnh test | Pretrain | Ảnh vào | Tham số | GFLOPs | Số ảnh đúng | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet | Không | 48 px | 2,77 triệu | 1,82 | 1.703 | 98,95% | 98,60% |
| SE-ResNet | Không | 48 px | 2,79 triệu | 1,82 | 1.704 | 99,01% | 98,25% |
| ResNet-18 từ đầu | Không | 112 px | 11,2 triệu | 0,97 | 1.684 | 97,85% | 96,81% |
| ResNet-18 fine-tune | ImageNet | 112 px | 11,2 triệu | 0,97 | **1.705** | **99,07%** | **98,62%** |

SE-ResNet chỉ kém ResNet-18 pretrain ImageNet 1 ảnh, và đúng hơn ResNet-18 train từ đầu 20 ảnh, dù ít tham số hơn khoảng 4 lần.

**Grad-CAM và lỗi:** vùng chú ý của mô hình nằm trên ký hiệu của biển. Các cặp nhầm nhiều nhất:

| Nhãn đúng → đoán | Số lần |
|---|---:|
| 60 → 80 km/h | 3 |
| Ngoặt vòng phải → cấm rẽ phải | 2 |
| P.124b1 → P.124a* | 1 |

## 4. Mô hình 2: SignCCT-Coord

**Ý tưởng:** mỗi thành phần giải quyết một khó khăn của dữ liệu.

| Khó khăn | Thành phần |
|---|---|
| 44,8% ảnh train có cạnh ngắn dưới 32 px | Detail-Preserving Stem: giữ lưới 64×64, không MaxPool sớm |
| Ảnh ngược sáng, tối cục bộ | Adaptive CLAHE trên kênh L (CIELAB) |
| Lớp đông nhất gấp 246 lần lớp hiếm nhất | Logit-Adjusted loss kết hợp Cosine Classifier |
| Mũi tên trái/phải đối xứng | Coordinate Attention; không lật ngang ảnh |

**Kiến trúc:** 3×64×64 → Stem (64×64×64) → ConvTokenizer + CoordAtt (128×32×32 → 256 token × 192) → 4 khối Transformer Pre-LN (6 head, MLP 192→384) → Sequence Pooling (192) → Cosine Classifier (52 lớp). Tổng cộng 1,57 triệu tham số, trong đó 76% nằm ở 4 khối Transformer.

**Huấn luyện:**

| Thành phần | Cấu hình |
|---|---|
| Loss | Logit-Adjusted loss (τ = 1,0) + label smoothing 0,05 |
| Bộ tối ưu, lịch học | AdamW (lr 1e-3, weight decay 0,05, clip gradient 1,0); warmup 4 epoch rồi cosine |
| Epoch, batch | 60 epoch, batch 64, AMP, GPU L4 trên Modal (khoảng 12 giây mỗi epoch, tổng 12,3 phút) |
| Mất cân bằng lớp | Oversampling các lớp dưới 15 mẫu lên tối thiểu 20 mẫu |
| Tăng cường | Affine, phối cảnh, motion blur, gamma, Mixup/CutMix (tắt sau 70% chu kỳ); không lật ngang |

Checkpoint tốt nhất ở epoch 51, val macro-F1 98,29%.

**Quá trình huấn luyện:**

- Epoch 1–4 (warmup): val accuracy tăng từ 57% lên 85%.
- Epoch 5–42: val accuracy vượt 90% từ epoch 6, sau đó dao động trong khoảng 95–98%. Train accuracy chỉ 84–95% vì Mixup/CutMix, augmentation và DropPath chỉ bật khi train.
- Epoch 43–60: tắt Mixup/CutMix, train accuracy lên 99%, val accuracy ổn định 97,8–98,3%. Val macro-F1 tăng từ 97,51% (epoch 42) lên đỉnh 98,29% (epoch 51).
- Từ epoch 28, val loss đi ngang trong khoảng 0,23–0,32, không có dấu hiệu overfit rõ.

Bản trước đây chỉ train 20 epoch trên Colab T4 (dừng khi learning rate còn 81% mức đỉnh) đạt 98,84% accuracy và val macro-F1 95,20%.

**Kết quả test:**

| Chỉ số | Giá trị |
|---|---:|
| Số ảnh đúng | 1.708 / 1.721 |
| Accuracy | 99,24% |
| Macro-F1 | 98,36% |
| Weighted-F1 | 99,25% |
| Top-5 accuracy | 99,54% |

| Cạnh ngắn ảnh gốc | Số ảnh | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Dưới 32 px | 759 | 99,47% | 99,77% |
| 32–64 px | 633 | 99,05% | 98,78% |
| Từ 64 px | 329 | 99,09% | 98,64% |

**Ablation: có CoordAtt và không có CoordAtt** (4 khối Transformer, train 60 epoch trên Modal):

| | Tham số | Số ảnh đúng | Accuracy | Macro-F1 | Test bổ sung | vn_other |
|---|---:|---:|---:|---:|---:|---:|
| SignCCT (không CoordAtt) | 1.562.850 | 1.706 | 99,13% | 97,66% | 74 / 78 | 17 / 19 |
| SignCCT-Coord | 1.569.282 | **1.708** | **99,24%** | **98,36%** | 74 / 78 | 17 / 19 |

CoordAtt chỉ thêm 6.432 tham số (0,4%), đúng thêm 2 ảnh và tăng macro-F1 0,70 điểm. Lợi thế nằm ở lớp hiếm (tail F1 93,33% so với 87,78%) và 13 lớp dễ nhầm (97,59% so với 96,13%); trên ảnh ngoài phân bố hai bản bằng nhau. Ở lần train 20 epoch trước đây, CoordAtt hơn rõ ở ảnh ngoài phân bố (74/78 so với 71/78), nhưng khi train đủ 60 epoch khoảng cách này không còn. Chênh lệch chỉ 2 ảnh và mỗi mô hình chạy một seed, nên đây là xu hướng, chưa được kiểm định.

Dòng SignCCT-Coord trong bảng ablation và bảng ViT bên dưới chính là checkpoint chính của M2 (cùng một lần train 60 epoch).

**So sánh với ViT-Tiny/16** (cùng dữ liệu, cùng loss và lịch học, 60 epoch):

| 1.721 ảnh test | Pretrain | Tham số | Val F1 | Accuracy | Macro-F1 | Test bổ sung | vn_other |
|---|---|---:|---:|---:|---:|---:|---:|
| SignCCT-Coord | Không | 1,57 triệu | 98,29% | **99,24%** | **98,36%** | 74 / 78 | 17 / 19 |
| SignCCT (không CoordAtt) | Không | 1,56 triệu | 98,09% | 99,13% | 97,66% | 74 / 78 | 17 / 19 |
| ViT-Tiny/16 từ đầu | Không | 5,53 triệu | 95,81% | 97,56% | 94,73% | 58 / 78 | 7 / 19 |
| ViT-Tiny/16 fine-tune | ImageNet | 5,53 triệu | **98,41%** | 99,01% | 98,08% | 74 / 78 | 17 / 19 |

SignCCT-Coord đúng nhiều hơn ViT-Tiny/16 train từ đầu 29 ảnh test (1.708 so với 1.679), với ít tham số hơn 3,5 lần. So với ViT-Tiny/16 pretrain ImageNet, SignCCT-Coord đúng nhiều hơn 4 ảnh trên tập test và bằng nhau trên ảnh ngoài phân bố, nhưng ViT fine-tune có val macro-F1 cao hơn (98,41%) và tail F1 cao hơn (95,96% so với 93,33%). Vì vậy hai mô hình được xem là ngang nhau. Các mô hình train trên GPU khác nhau (L4, A100), nên không so sánh thời gian train.

**Lớp dễ nhầm và lớp hiếm:**

| Biển tốc độ | Số ảnh test | F1 | Biển hướng | Số ảnh test | F1 |
|---|---:|---:|---|---:|---:|
| P.127*40 · 40 km/h | 61 | 0,992 | P.123a · cấm rẽ trái | 53 | 1,000 |
| P.127*50 · 50 km/h | 39 | 1,000 | P.123b · cấm rẽ phải | 45 | 0,978 |
| P.127*60 · 60 km/h | 88 | 0,977 | P.124c · cấm rẽ trái, quay đầu | 46 | 1,000 |
| P.127*80 · 80 km/h | 34 | 0,955 | P.124b1 · cấm ô tô quay đầu | 7 | 0,923 |

Lớp cực hiếm W.246c: ảnh test duy nhất của lớp này được đoán đúng, nhưng có 1 ảnh của lớp khác bị đoán nhầm sang nó, nên F1 là 0,67 (bản 20 epoch: 3 ảnh bị nhầm sang, F1 0,40).

**Phát hiện hai giai đoạn (thử nghiệm):** trên 78 ảnh toàn cảnh của tập test bổ sung, Detection Recall@0,5 đạt 93,59% và mAP@0,5 đạt 76,42%.

## 5. Mô hình 3: Multi-Scale CNN

**Ý tưởng:** kế thừa hai ý tưởng đa tỉ lệ kinh điển:

- Inception (Szegedy và cộng sự, 2015): chạy nhiều kernel song song. M3 giữ hai nhánh 3×3 ‖ 5×5, nối kênh rồi trộn bằng Conv 1×1.
- Multi-scale ConvNet (Sermanet và LeCun, 2011): bộ phân loại nhận cả đặc trưng tầng giữa lẫn tầng cuối. M3 ghép đặc trưng Stage 2 (global average pooling) với Stage 3 (pool 2×2), được 96 + 640 = 736 đặc trưng.

**Kiến trúc:** ba MultiScaleBlock, mỗi stage giảm một nửa chiều cao và chiều rộng bằng MaxPool. Tổng cộng 549.996 tham số, khoảng 1/5 M1. Phân bổ tham số:

| Thành phần | Tham số | Tỉ lệ |
|---|---:|---:|
| Stem + Stage 1 | 22.776 | 4% |
| Stage 2 (48 → 96 kênh) | 87.936 | 16% |
| Stage 3 (96 → 160 kênh) | 287.360 | 52% |
| Đầu phân loại | 151.924 | 28% |

**Huấn luyện:**

| Thành phần | Cấu hình |
|---|---|
| Loss | Cross-entropy, label smoothing 0,05 |
| Bộ tối ưu, lịch học | AdamW (lr 0,002, weight decay 5e-4); cosine annealing 60 epoch, giảm về 2e-5 |
| Epoch, batch | 60 epoch, batch 128, AMP, Tesla T4 (Modal) |
| Mất cân bằng lớp | WeightedRandomSampler với trọng số ∝ 1/√n |
| Tăng cường | Xoay ±12°, dịch 7%, co giãn 0,9–1,1, màu, blur; không lật ngang |

**Quá trình huấn luyện:**

- Val accuracy vượt 95% từ epoch 7.
- Train loss giảm từ 2,91 xuống 0,425.
- Từ epoch 43 đến 60, val macro-F1 ổn định trong khoảng 96,13–96,42%.
- Checkpoint ở epoch 48: val accuracy 97,95%, val macro-F1 96,42%.

**Kết quả test:**

| Chỉ số | Giá trị |
|---|---:|
| Số ảnh đúng | 1.699 / 1.721 |
| Accuracy | 98,72% |
| Macro-F1 | 98,09% |

## 6. Phân tích lỗi chung

Các mô hình cùng gặp khó ở những biển chỉ khác nhau chi tiết nhỏ:

- **60 ↔ 80 km/h:** M1 nhầm 60 → 80 ba lần; M2 có F1 0,955 ở lớp 80 km/h.
- **Biển mũi tên:** M1 nhầm ngoặt vòng phải → cấm rẽ phải 2 lần; M2 có 2 ảnh lớp khác bị nhầm sang cấm rẽ phải (precision 0,957).
- **Lớp cực hiếm** như W.246c kéo macro-F1 xuống.

Vì lỗi của các mô hình rơi vào cùng nhóm, khó khăn nằm ở dữ liệu (ảnh nhỏ, chi tiết nhỏ) nhiều hơn ở kiến trúc.

## 7. Kết luận và hướng phát triển

**Đã làm được**

- Bộ dữ liệu 13.357 crop, 52 lớp, chia tập theo nhóm ảnh nguồn.
- Ba mô hình tự thiết kế, train từ đầu, đạt 98,72–99,24% accuracy trên 1.721 ảnh test.
- Ablation (SE, CoordAtt) và so sánh với ResNet-18, ViT-Tiny/16.

**Bài học**

- Mô hình nhỏ train từ đầu có thể ngang mô hình pretrain: M1 chỉ kém ResNet-18 pretrain ImageNet 1 ảnh, M2 đúng nhiều hơn ViT-Tiny/16 pretrain ImageNet 4 ảnh.
- Ngân sách train quan trọng: M2 từ 20 lên 60 epoch tăng accuracy từ 98,84% lên 99,24%.
- Giữ độ phân giải ở các tầng đầu quan trọng hơn số tham số: M3 (0,55 triệu tham số) chỉ kém M1 5 ảnh.
- Cơ chế chú ý giữ thông tin vị trí (CoordAtt) có ích hơn chú ý theo kênh (SE).
- Macro-F1 lộ ra điểm yếu ở các lớp hiếm mà accuracy che mất.

**Hướng phát triển**

- Thêm ảnh cho lớp hiếm và các cặp dễ nhầm (60/80 km/h, biển mũi tên).
- Ghép bước phát hiện biển để chạy trên ảnh toàn cảnh.
- Đóng gói ứng dụng và đo độ trễ trên cùng một thiết bị.

**Giới hạn:** kết quả đo trên ảnh crop, chưa phải end-to-end trên ảnh toàn cảnh. Mỗi mô hình mới chạy một seed.

## Tài liệu chi tiết từng mô hình

- M1: [models/m1_stn_se_resnet/RESULTS.md](models/m1_stn_se_resnet/RESULTS.md)
- M2: [models/m2_signcct_coord/RESULTS.md](models/m2_signcct_coord/RESULTS.md)
- M3: [models/m3_multiscale_cnn/ARCHITECTURE.md](models/m3_multiscale_cnn/ARCHITECTURE.md)
- Slide và ghi chú người nói: [slide/index.html](slide/index.html)
