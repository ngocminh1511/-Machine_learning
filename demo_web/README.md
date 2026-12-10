# Web demo: 9 mô hình nhận diện biển báo

Chạy ở gốc project:

```bash
python run_demo.py            # hoặc bấm đúp start_demo.bat
python run_demo.py --check    # kiểm tra thư viện và nạp thử 9 mô hình, không mở web
```

Server mở ở `http://127.0.0.1:8000` (nếu cổng bận thì tự lấy cổng kế tiếp), trình duyệt tự bật.
Chạy được trên CPU, tự dùng CUDA nếu có.

## Ba tab
1. **Một mô hình**: tải ảnh hoặc chọn ảnh mẫu, kéo chuột để crop (với ảnh toàn cảnh), xem ảnh sau tiền xử lý, top-5 và thời gian suy luận.
2. **So sánh nhiều mô hình**: chạy cùng một ảnh trên các mô hình được tick.
3. **Benchmark & Kiến trúc**: số liệu đọc trực tiếp từ các file kết quả trong repo (mỗi dòng ghi file nguồn).

## Vị trí weights

| Nhóm | Mô hình | File |
|---|---|---|
| M1 | SE-ResNet (mô hình chọn) | `models/m1_stn_se_resnet/outputs_se_resnet/se_resnet_seed42.pt` (hoặc bản cũ `outputs/ablation_no_stn.pt`) |
| M1 | ResNet (không SE) | `models/m1_stn_se_resnet/outputs_se_resnet/resnet_seed42.pt` |
| M1 | ResNet-18 train từ đầu | `models/m1_stn_se_resnet/outputs_se_resnet/resnet18_scratch_seed42.pt` (hoặc `outputs/compare_resnet/resnet18_scratch.pt`) |
| M1 | ResNet-18 fine-tune | `models/m1_stn_se_resnet/outputs_se_resnet/resnet18_finetune_seed42.pt` (hoặc `outputs/compare_resnet/resnet18_finetune.pt`) |
| M2 | SignCCT-Coord (4 blocks) | `models/m2_signcct_coord/outputs/ablation_6models/01_full_signcct_4blk/best_checkpoint.pt` |
| M2 | SignCCT bỏ CoordAtt | `models/m2_signcct_coord/outputs/ablation_6models/04_signcct_no_coordatt/best_checkpoint.pt` |
| M2 | ViT-Tiny/16 scratch | `models/m2_signcct_coord/outputs/ablation_6models/05_vit_original_scratch/best_checkpoint.pt` |
| M2 | ViT-Tiny/16 fine-tune | `models/m2_signcct_coord/outputs/ablation_6models/06_vit_pretrained_finetune/best_checkpoint.pt` |
| M3 | MultiScaleSignCNN | `models/m3_multiscale_cnn/checkpoints/best_model.pt` |

M1 lấy từ notebook hiện tại `se_resnet_m1.ipynb`: tải nguyên `My Drive/traffic_sign/outputs_se_resnet/` về
`models/m1_stn_se_resnet/outputs_se_resnet/` (có cả `results.json` và `*_history.csv` cho tab Benchmark).
Các mô hình có STN đã bỏ khỏi demo. Demo vẫn nhận file đặt trong `checkpoints/`.
M2 dùng bản ablation 60 epoch: `outputs/ablation_6models/<biến thể>/` (hoặc `src/ablation_runs_60ep/<biến thể>/` nếu tải
bằng script Modal). Bản Full 4 blocks nhận cả checkpoint chính `outputs/checkpoints/best_checkpoint.pt`.
M3 cũng nhận `models/m3_multiscale_cnn/outputs/best_model.pt`.

Thêm file vào đúng chỗ rồi tải lại trang là chạy, không cần khởi động lại server.
File `*.pt` bị `.gitignore` bỏ qua: máy khác clone repo về cần chép weights vào các vị trí trên.

## Cấu trúc
- `registry.py`: danh sách 9 mô hình, tiền xử lý (resize bilinear cho M1/M3; Bicubic + Adaptive CLAHE cho M2), nạp checkpoint.
- `benchmarks.py`: đọc `results.json`, `ablation_summary.csv`, `eval_report.json`, `history.csv`, `compare_resnet_results.json`.
- `server.py`: FastAPI. `static/`: HTML/CSS/JS thuần. `samples/`: 66 ảnh test (52 lớp test gốc + 14 ảnh test bổ sung). `assets/classes.csv`: mã và tên tiếng Việt 52 lớp.
