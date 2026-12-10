# Phân loại biển báo giao thông Việt Nam (52 lớp) — Đồ án cuối kỳ Machine Learning

Nhóm 3 người, mỗi người xây dựng và huấn luyện **một mô hình riêng từ đầu (không pretrain)** trên cùng một tập dữ liệu, sau đó so sánh trên cùng một tập test.

## Tổng hợp kết quả

Ba mô hình được đánh giá trên cùng tập test **1.721 ảnh, 52 lớp**, gồm test gốc (1.643 ảnh) và test bổ sung (78 ảnh). Tất cả dùng chung một cách chia train/validation và đều huấn luyện từ đầu.

| | M1 — SE-ResNet | M2 — SignCCT-Coord | M3 — MultiScaleSignCNN |
|---|---:|---:|---:|
| Họ mô hình | CNN residual + SE | Conv + Transformer + Coordinate Attention | CNN đa tỉ lệ (3×3 ‖ 5×5) |
| Số tham số | 2,79 triệu | 1,57 triệu | **0,55 triệu** |
| Ảnh vào | 48×48 | 64×64 (+ CLAHE) | 48×48 |
| Số epoch đã chạy (epoch tốt nhất) | 60 (58) | **21 / 60** (20) | 60 (48) |
| Val macro F1 | **97,09%** | 95,20% | 96,42% |
| **Test accuracy** | **99,01%** | 98,84% | 98,72% |
| **Test macro F1** | **98,25%** | 97,55% | 98,09% |
| Số ảnh đoán đúng | **1.704** / 1.721 | 1.701 / 1.721 | 1.699 / 1.721 |
| Accuracy trên test gốc (1.643 ảnh) | **99,15%** | 98,90% | 98,97% |
| Accuracy trên test bổ sung (78 ảnh) | 96,15% | **97,44%** | 93,59% |

**Nhận xét chính**

1. **Về độ chính xác, ba mô hình gần như ngang nhau.** Accuracy cùng nằm trong khoảng 98,7–99,0%, và chênh lệch giữa mô hình tốt nhất với kém nhất chỉ là **5 ảnh** trên 1.721. Với cỡ tập test này, khác biệt đó không đủ để kết luận mô hình nào tốt hơn.
2. **Điểm mạnh riêng của từng mô hình:**
   - **M1** có accuracy và macro F1 cao nhất, tức là đều nhất giữa các lớp.
   - **M2** tổng quát tốt nhất trên ảnh khác nguồn (test bổ sung), dù mới train 21/60 epoch. Tuy vậy tập này chỉ có 78 ảnh, nên chênh 4–5 ảnh đã tạo ra khoảng cách lớn về phần trăm.
   - **M3** gọn nhất: ít tham số hơn M1 khoảng 5 lần mà kết quả gần như bằng.
3. **Ảnh nhỏ không làm giảm chất lượng.** Khoảng 44% ảnh test có cạnh ngắn dưới 32 px, nhưng cả M1 và M2 đều đạt khoảng 99% trên nhóm này:

   | Cạnh ngắn ảnh gốc | M1 | M2 |
   |---|---:|---:|
   | dưới 32 px (759 ảnh) | 99,34% | 98,95% |
   | 32–64 px (633 ảnh) | 98,74% | 98,74% |
   | từ 64 px (329 ảnh) | 98,78% | 98,78% |

4. **Lỗi chung của cả nhóm** rơi vào các biển giống nhau về hình dạng:
   - Biển tốc độ, chủ yếu 60 ↔ 80 km/h.
   - Biển cấm rẽ trái ↔ cấm rẽ phải (`P.123a/b`).
   - Các biển quay đầu (`P.124*`).
   - Các biển ngã ba (`W.205*`).

   Ngoài ra còn các lớp có rất ít ảnh train, ví dụ `W.246c` chỉ có 3 ảnh.
5. **Ablation của M1** (chạy lại cùng 60 epoch, so trên tập test):

   | Cấu hình | Test accuracy | Test macro F1 |
   |---|---:|---:|
   | **SE-ResNet (mô hình chọn)** | **99,01%** | **98,25%** |
   | + STN (thiết kế ban đầu) | 98,78% | 98,22% |
   | + STN, bỏ SE | 98,55% | 97,64% |

   - **Thêm STN không cải thiện** (McNemar p = 0,39), nên mô hình cuối bỏ STN. Ảnh đã được crop sát và gần như thẳng sẵn, STN chỉ học một phép nghiêng gần cố định làm méo biển.
   - **Bỏ SE, macro F1 giảm khoảng 0,6 điểm** (đo trên bản có STN). Tức là SE có đóng góp, dù nhỏ.

**Lưu ý khi đọc bảng**
- M2 mới chạy 21/60 epoch, nên chưa so sánh ngang hàng với M1 và M3.
- Kết quả trên test bổ sung chỉ dựa trên 78 ảnh, nên dao động mạnh.

Chi tiết từng mô hình:
- M1: [notebook](models/m1_stn_se_resnet/traffic_sign_stn_se_resnet.ipynb) và [ARCHITECTURE](models/m1_stn_se_resnet/ARCHITECTURE.md)
- M2: [RESULTS](models/m2_signcct_coord/RESULTS.md) và [notebook](models/m2_signcct_coord/signcct_coord_train_colab.ipynb)
- M3: [ARCHITECTURE](models/m3_multiscale_cnn/ARCHITECTURE.md)

## Cấu trúc thư mục

```text
.
├── README.md                  # file này: cấu trúc + quy ước chung
├── requirements.txt
├── .gitignore                 # bỏ qua data/, *.zip, checkpoint
├── data/                      # (không lên git) dữ liệu đã làm sạch, ~460 MB
│   ├── handoff/               #   train.jsonl, legacy_test.jsonl, supplemental_test.jsonl, classes.csv
│   ├── classification_crops/  #   ảnh crop (trường `path` trong manifest tính từ data/)
│   ├── additional_5000/ ...
├── data_prep/                 # script + notebook tạo/kiểm tra dữ liệu (crawl, audit, báo cáo v1/v2)
├── common/                    # code DÙNG CHUNG: đọc manifest, chia validation, tính chỉ số, ghi results.json
├── models/
│   ├── m1_stn_se_resnet/      # Thành viên 1: SE-ResNet (thư mục giữ tên cũ)
│   ├── m2_signcct_coord/      # Thành viên 2: SignCCT-Coord (Conv-Transformer + Coordinate Attention)
│   └── m3_multiscale_cnn/     # Thành viên 3: MultiScaleSignCNN
├── scripts/
│   └── compare_models.py      # gộp results.json của 3 mô hình → reports/comparison.csv
└── reports/                   # bảng/biểu đồ so sánh cuối cùng
```

Mỗi thành viên **chỉ sửa trong thư mục `models/mX_.../` của mình**. Khi cần sửa `common/` thì cả nhóm thống nhất trước, vì mọi mô hình đều dùng nó.

## Phân công

| Thư mục | Mô hình | Người phụ trách |
|---|---|---|
| `models/m1_stn_se_resnet/` | SE-ResNet ([ARCHITECTURE](models/m1_stn_se_resnet/ARCHITECTURE.md)) | Thành viên 1 |
| `models/m2_signcct_coord/` | SignCCT-Coord ([RESULTS](models/m2_signcct_coord/RESULTS.md)) | Phạm Ngọc Hưng |
| `models/m3_multiscale_cnn/` | MultiScaleSignCNN ([ARCHITECTURE](models/m3_multiscale_cnn/ARCHITECTURE.md)) | Thành viên 3 |

## Chuẩn bị dữ liệu

- **Local:** đặt dữ liệu tại `data/` ở gốc repo. Kiểm tra: phải có file `data/handoff/train.jsonl`.
- **Colab:**
  1. Tải `traffic_sign_handoff.zip` lên `My Drive/traffic_sign/`. Nếu cần tạo lại file zip, chạy lệnh sau tại gốc repo: `Compress-Archive -Path data -DestinationPath traffic_sign_handoff.zip`.
  2. Notebook tự tìm thư mục `handoff/` sau khi giải nén.

## Quy ước chung (bắt buộc để so sánh công bằng)

| Mục | Giá trị |
|---|---|
| Train | `data/handoff/train.jsonl` (11.636 ảnh) |
| Test | gộp `legacy_test.jsonl` + `supplemental_test.jsonl` (1.721 ảnh) |
| Validation | `common.make_split(train_df, seed=42, val_frac=0.15)`: dùng `StratifiedGroupKFold`, nhóm theo `source\|source_image`, lấy fold đầu. Kết quả là 9.977 ảnh train và 1.659 ảnh val |
| Seed | 42 |
| Chỉ số | `common.compute_metrics`: accuracy, **macro F1** (chỉ tính các lớp có trong test), weighted F1, top-5 accuracy |
| Chọn model | theo val macro F1. **Không** dùng tập test để chọn model hay tinh chỉnh |
| Ràng buộc | không dùng model hay trọng số pretrain |
| Thư mục kết quả | local: `models/<MODEL_NAME>/outputs/`. Colab: `My Drive/traffic_sign/outputs/<MODEL_NAME>/` |
| Kết quả cuối | `outputs/results.json`, ghi bằng `common.save_results` hoặc theo cùng định dạng: `{"model", "params", "best_val_f1", "test": {accuracy, macro_f1, weighted_f1, top5_accuracy}}` |

Dùng `common/` trong notebook. Notebook nằm ở `models/<MODEL_NAME>/` nên cần thêm gốc repo vào `sys.path`:

```python
import sys, os
sys.path.insert(0, os.path.abspath('../..'))   # Colab: sys.path.insert(0, '/content/<repo>') sau khi git clone
from common import load_manifests, make_split, compute_metrics, save_results

train_df, test_df, classes = load_manifests()        # hoặc load_manifests(DATA_DIR) trên Colab
tr_idx, va_idx = make_split(train_df)
...
save_results(OUT_DIR, 'm2_densenet', compute_metrics(y_test, test_probs), params=n_params, best_val_f1=best_f1)
```

Notebook m1 tự chứa toàn bộ code để chạy được trên Colab mà không cần clone repo. Phần chia validation và tính chỉ số trong notebook này giống hệt `common/`.

## So sánh 3 mô hình

```sh
python scripts/compare_models.py                       # đọc models/*/outputs/results.json
python scripts/compare_models.py --flat <thư mục outputs tải từ Drive>   # đọc <flat>/<model>/results.json
```

## Quy trình git cho nhóm

1. Mỗi người làm trên nhánh riêng, ví dụ `m2-densenet`. Chỉ commit vào `models/m2_.../`.
2. Mở pull request vào `main`. Không commit `data/`, file `.zip` hay `*.pt`, vì `.gitignore` đã chặn các file này.
3. `results.json` **được** commit, để `compare_models.py` chạy được ngay sau khi pull.
