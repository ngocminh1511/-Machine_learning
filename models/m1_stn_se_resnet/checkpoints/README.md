# Checkpoint M1 cho web demo

Demo đọc weights M1 từ `../outputs/best_checkpoints_60ep/<tên>_best.pt` (thư mục gom, giống M2).
Nếu chưa có thì dùng file gốc; cuối cùng mới tới thư mục này (`<tên>_best.pt`).

| Tên | Mô hình | File gốc | Epoch tốt nhất |
|---|---|---|---|
| `se_resnet` | SE-ResNet (mô hình chọn) | `outputs/ablation_no_stn.pt` (bản báo cáo trong RESULTS.md) | 58 |
| `resnet` | ResNet (không SE) | `outputs/outputs_se_resnet/resnet_seed42.pt` (lần train lại bằng `se_resnet_m1.ipynb`) | 55 |
| `resnet18_scratch` | ResNet-18 train từ đầu | `outputs/compare_resnet/resnet18_scratch.pt` | 43 |
| `resnet18_finetune` | ResNet-18 fine-tune ImageNet | `outputs/compare_resnet/resnet18_finetune.pt` | 41 |

Không dùng: `outputs_se_resnet/se_resnet_seed42.pt` (lần train lại, khác bản báo cáo),
`outputs_se_resnet/resnet18_scratch_seed42.pt` (train dở, dừng ở epoch 21) và các bản có STN.
Kiến trúc để nạp nằm ở `../m1_model.py`. File `*.pt` bị `.gitignore` bỏ qua nên không lên git.
