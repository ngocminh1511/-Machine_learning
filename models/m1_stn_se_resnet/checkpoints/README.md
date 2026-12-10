# Checkpoint M1 cho web demo

Web demo tìm weights M1 theo thứ tự:

1. `../outputs_se_resnet/<tên>_seed42.pt`: do `se_resnet_m1.ipynb` lưu ở `My Drive/traffic_sign/outputs_se_resnet/`.
   Tải nguyên thư mục đó về `models/m1_stn_se_resnet/outputs_se_resnet/`.
2. Bản cũ cùng mô hình: `../outputs/ablation_no_stn.pt` (SE-ResNet), `../outputs/compare_resnet/resnet18_*.pt`.
3. Thư mục này: `<tên>_seed42.pt`.

| Tên | Mô hình |
|---|---|
| `se_resnet` | SE-ResNet (mô hình chọn) |
| `resnet` | ResNet (không SE) |
| `resnet18_scratch` | ResNet-18 train từ đầu |
| `resnet18_finetune` | ResNet-18 fine-tune ImageNet |

Các mô hình có STN (`best_model.pt`, `ablation_no_se.pt`) không còn dùng trong demo.
Kiến trúc để nạp nằm ở `../m1_model.py`. File `*.pt` bị `.gitignore` bỏ qua nên không lên git.
