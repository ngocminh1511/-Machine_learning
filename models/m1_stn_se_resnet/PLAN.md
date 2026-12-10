# Kế hoạch: Notebook phân loại biển báo giao thông bằng STN-SE-ResNet (train từ đầu)

> **Cập nhật sau khi chạy:** đây là kế hoạch ban đầu, giữ nguyên để tham khảo. Ablation ở mục 5.10 cho thấy STN không cải thiện kết quả (accuracy 98,78% khi có STN, 99,01% khi bỏ; McNemar p = 0,39), nên **mô hình cuối là SE-ResNet, không có STN**. Xem [ARCHITECTURE.md](ARCHITECTURE.md), mục 4.

## Bối cảnh
- Đồ án cuối kỳ Machine Learning, nhóm 3 người, mỗi người một mô hình. Phần này: **STN-SE-ResNet**.
- Yêu cầu của thầy: **không dùng model pretrain**; tự định nghĩa kiến trúc, tự khởi tạo trọng số, tự train trên tập dữ liệu này.
- Dữ liệu đã được làm sạch sẵn trong `data/handoff/` (gốc repo), ở dạng các file manifest `.jsonl`. Trường `path` trong manifest tính từ thư mục `data/`.
- Môi trường chạy: **Google Colab (GPU)**. Dữ liệu đặt tại `My Drive/traffic_sign/traffic_sign_handoff.zip`.

**Sản phẩm (theo thứ tự):**
1. `models/m1_stn_se_resnet/PLAN.md`: nội dung kế hoạch này.
2. `models/m1_stn_se_resnet/traffic_sign_stn_se_resnet.ipynb`: chỉ viết sau khi người dùng chốt plan.

## Dữ liệu
| Tập | Nguồn | Số ảnh |
|---|---|---|
| Train | `handoff/train.jsonl` (ảnh từ `classification_crops/train`, `additional_5000`, `rebalance_v2`) | 11.636 |
| Validation | Tách khoảng 15% từ train bằng `StratifiedGroupKFold`, nhóm theo `source + source_image` | khoảng 1.700 |
| **Test (gộp)** | `handoff/legacy_test.jsonl` (1.643) + `handoff/supplemental_test.jsonl` (78) | 1.721 |

- 52 lớp, tên lớp lấy từ `handoff/classes.csv` (`class_id,code,name_vi`).
- Mỗi dòng manifest có `path`, `class_id`, `source`, `source_image`, `width`, `height`.

**Chuẩn bị (người dùng tự làm):**
1. Nén thư mục dữ liệu: `Compress-Archive -Path data -DestinationPath traffic_sign_handoff.zip`, chạy tại gốc repo.
2. Tải file lên `My Drive/traffic_sign/traffic_sign_handoff.zip`.

## Cấu trúc notebook

### 0. Thiết lập
- Mount Drive, giải nén vào `/content/data`. Nếu đã giải nén rồi thì bỏ qua.
- Tự nhận biết đang chạy Colab hay chạy local (local dùng `../../data`).
- Thư mục đầu ra: `My Drive/traffic_sign/outputs/m1_stn_se_resnet/` (Colab) hoặc `./outputs/` (local).
- Đặt seed. Kiểm tra GPU.
- Ô `CFG` chứa toàn bộ cấu hình:
  - `IMG_SIZE=48`, `BATCH=128`, `EPOCHS=60`, `MAX_LR=0.1`, `WD=5e-4`
  - `LABEL_SMOOTH=0.1`, `DROPOUT=0.3`
  - `USE_STN=True`, `USE_SE=True`, `VAL_FRAC≈0.15`

### 1. Đọc dữ liệu và trực quan hóa (ngắn)
- Đọc 3 manifest và `classes.csv`, gộp 2 manifest test thành một.
- Biểu đồ cột số ảnh theo lớp, train và test cạnh nhau.
- Lưới 52 ảnh mẫu, mỗi lớp một ảnh, kèm mã biển.
- Histogram cạnh ngắn của ảnh, có vạch ở mốc 32 px.

### 2. Tiền xử lý
- Nạp toàn bộ ảnh vào RAM: chuyển RGB, resize 48×48 (bilinear), lưu thành mảng `uint8` (khoảng 90 MB). Đồng thời lưu cạnh ngắn gốc của từng ảnh.
- Tách train/validation theo nhóm ảnh gốc để các biển từ cùng một ảnh không bị chia ra hai phía.
- Tính mean/std trên phần train.
- Tăng cường dữ liệu bằng `torchvision.transforms` trên tensor:
  - Xoay ±15°, dịch ±10%, co giãn 0,9–1,1, nghiêng nhẹ
  - Biến dạng phối cảnh với p=0,3
  - ColorJitter, Gaussian blur với p=0,2, RandomErasing nhẹ
  - **Không lật ngang ảnh**
- Có hình minh họa một ảnh qua 8 lần tăng cường.
- Cân bằng lớp bằng `WeightedRandomSampler`, trọng số tỉ lệ `1/sqrt(n_c)`: lớp hiếm được thấy nhiều hơn nhưng không bị lặp quá mức.

### 3. Mô hình (tự định nghĩa bằng `torch.nn`)
- **`STN`**
  - Mạng định vị: Conv(16)→Conv(32)→Conv(64), mỗi tầng có BN-ReLU-Pool, sau đó AdaptiveAvgPool(3)→FC(64)→FC(6)=θ.
  - Biến đổi ảnh bằng `affine_grid` + `grid_sample` (padding `border`), chạy ở fp32.
- **`SEBlock(c, r=16)`**: GAP → Conv1×1 (giảm kênh) → ReLU → Conv1×1 (tăng kênh) → Sigmoid → nhân lại vào từng kênh.
- **`ResBlock(cin, cout, stride)`**: Conv3×3-BN-ReLU-Conv3×3-BN → SE → cộng shortcut (Conv1×1+BN khi số kênh hoặc kích thước đổi) → ReLU.
- **`STNSEResNet`** (khoảng 2,8 triệu tham số):
  - STN → Stem Conv3×3(32)
  - Stage1 2×ResBlock(64) ở 48×48
  - Stage2 2×ResBlock(128, stride 2) ở 24×24
  - Stage3 2×ResBlock(256, stride 2) ở 12×12
  - GAP → Dropout → FC(52)
  - Cờ `use_stn` và `use_se` để chạy ablation.
- **`init_weights`**:
  - Kaiming normal (fan_out, relu) cho conv; Normal(0, 0,01) cho FC
  - BN: γ=1, β=0; riêng **BN cuối mỗi ResBlock γ=0**
  - **FC cuối của STN: W=0, b=[1,0,0,0,1,0]** (ban đầu là phép đồng nhất)
- Kiểm tra: in số tham số; forward một batch giả, kỳ vọng đầu ra (B, 52).

### 4. Huấn luyện
- Loss: `CrossEntropyLoss(label_smoothing=0.1)`.
- Optimizer: SGD (momentum 0,9, nesterov).
  - Tham số BN và bias không áp weight decay.
  - Nhóm tham số STN dùng learning rate bằng 0,1× để ổn định.
- Lịch learning rate: `OneCycleLR`. Dùng AMP (`torch.amp`) trên GPU.
- Mỗi epoch ghi lại: train loss/acc, val loss/acc/macro F1, learning rate.
- Lưu checkpoint tốt nhất theo **val macro F1** vào `outputs/best_model.pt`. Checkpoint gồm `state_dict`, `CFG`, mean/std, danh sách lớp.
- Lưu `history.csv`.
- Hàm `run_experiment(cfg)` dùng lại được cho ablation.
- Ước tính trên Colab T4: khoảng 15–25 phút cho 60 epoch.

### 5. Đánh giá và trực quan hóa kết quả (trên tập test gộp, dùng model tốt nhất)
1. Đường cong loss, accuracy, macro F1 và learning rate theo epoch.
2. Bảng kết quả: accuracy, macro F1 (chỉ tính trên các lớp có mặt trong test), weighted F1, top-5 accuracy. Thêm một dòng nhỏ chia accuracy theo `source`.
3. `classification_report` cho từng lớp, lưu thành CSV.
4. Confusion matrix 52×52 (chuẩn hóa theo hàng) và bảng 10 cặp lớp bị nhầm nhiều nhất.
5. Biểu đồ F1 từng lớp so với số ảnh train của lớp đó (trục x dạng log).
6. Accuracy theo cạnh ngắn của ảnh: dưới 32 px, 32–64 px, từ 64 px trở lên.
7. Lưới khoảng 24 ảnh dự đoán sai, ghi nhãn đúng, nhãn dự đoán và độ tin cậy.
8. **Ảnh trước và sau STN** cho khoảng 16 ảnh test.
9. **Grad-CAM** tự cài bằng hook vào Stage3, vẽ khoảng 12 ảnh gồm cả đúng và sai.
10. **Ablation**: chạy lại `run_experiment` với `use_stn=False` và `use_se=False`. Số epoch có thể giảm qua cờ `ABL_EPOCHS`. Kết quả là bảng so sánh accuracy và macro F1 của 3 cấu hình.
11. **Hàm `predict(path)`**: đọc một ảnh bất kỳ, trả về top-3 lớp kèm tên tiếng Việt, có demo.
12. Lưu tất cả biểu đồ (PNG) và `results.json` vào `outputs/`.

## Tài liệu tham khảo (ghi trong notebook)
- Jaderberg et al., 2015 — Spatial Transformer Networks
- He et al., 2016 — Deep Residual Learning; He et al., 2015 — Kaiming init
- Hu et al., 2018 — Squeeze-and-Excitation Networks
- Ioffe & Szegedy, 2015 — Batch Normalization
- Goyal et al., 2017 — zero-init γ cho BN cuối khối residual
- Arcos-García et al., 2018 — CNN kết hợp STN cho biển báo giao thông
- Cireşan et al., 2012; Sermanet & LeCun, 2011 — nhận dạng biển báo giao thông
- Selvaraju et al., 2017 — Grad-CAM
- Smith, 2018 — One-cycle policy; Szegedy et al., 2016 — label smoothing

## Kiểm tra sau khi viết
- Đọc lại notebook để chắc chắn JSON hợp lệ (dùng `json.load`).
- Nếu máy có Python và torch: chạy thử phần model (forward trên batch giả, đếm tham số) và đọc vài dòng manifest local.
- Trên Colab, người dùng chạy toàn bộ. Kiểm tra rằng `outputs/` có `best_model.pt`, `history.csv`, các file PNG và `results.json`.
