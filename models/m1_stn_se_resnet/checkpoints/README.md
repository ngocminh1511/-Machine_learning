# Checkpoint M1 cho web demo

Đặt 4 file sau vào thư mục này (giữ nguyên tên file). Web demo tự nhận, chỉ cần tải lại trang.

| File | Mô hình | Lấy từ (Google Drive của người train M1) |
|---|---|---|
| `ablation_no_stn.pt` | SE-ResNet (mô hình chọn) | `My Drive/traffic_sign/outputs/ablation_no_stn.pt` |
| `best_model.pt` | STN-SE-ResNet (thiết kế ban đầu) | `My Drive/traffic_sign/outputs/best_model.pt` |
| `ablation_no_se.pt` | STN-ResNet (bỏ SE) | `My Drive/traffic_sign/outputs/ablation_no_se.pt` |
| `resnet18_finetune.pt` | ResNet-18 fine-tune ImageNet | `My Drive/traffic_sign/outputs/compare_resnet/resnet18_finetune.pt` |

Các file này do `traffic_sign_stn_se_resnet.ipynb` và `compare_m1_vs_resnet18.ipynb` lưu, dạng
`dict(model_state, cfg, mean, std, ...)`. Kiến trúc để nạp nằm ở `../m1_model.py`.
File `*.pt` bị `.gitignore` bỏ qua nên không lên git.
