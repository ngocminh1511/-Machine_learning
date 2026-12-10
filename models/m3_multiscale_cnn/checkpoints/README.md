# Checkpoint M3 cho web demo

Đặt file `best_model.pt` vào thư mục này. Web demo tự nhận, chỉ cần tải lại trang.

- Nguồn: Modal volume, đường dẫn `traffic_multiscale_runs/5a994e160cec/best_model.pt`
  (ghi trong `../outputs/results.json`). Tải về bằng: `modal volume get <tên-volume> traffic_multiscale_runs/5a994e160cec/best_model.pt .`
- File do `traffic_multiscale.py` lưu, dạng `dict(architecture, model_state, image_size, mean, std, classes, ...)`.
- File `*.pt` bị `.gitignore` bỏ qua nên không lên git.
