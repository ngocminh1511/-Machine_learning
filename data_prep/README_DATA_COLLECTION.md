# Kế hoạch bổ sung và cân bằng dữ liệu V2

V1 đã chạy trên 11.689 ảnh ứng viên train và 1.645 ảnh test. Có 19 lớp dưới mốc vận hành 150 ảnh train. Tổng thiếu là 1.598 ảnh. Năm lớp nhiều nhất chiếm 25,24% train.

## Hạn mức thu thập theo lớp

| ID | Mã biển | Train V1 | Test | Cần thêm để đạt 150 | Có nhãn tương ứng trong archive bổ sung |
|---:|---|---:|---:|---:|---|
| 44 | W.233 | 2 | 1 | 148 | Chưa có đối chiếu rõ |
| 51 | W.246c | 4 | 1 | 146 | Chưa có đối chiếu rõ |
| 1 | W.205c | 17 | 5 | 133 | Chưa có đối chiếu rõ |
| 42 | R.301e | 17 | 4 | 133 | Chưa có đối chiếu rõ |
| 28 | S.505a*Xe tải và công | 19 | 8 | 131 | Chưa có đối chiếu rõ |
| 25 | S.505a*Xe máy | 21 | 4 | 129 | Chưa có đối chiếu rõ |
| 31 | Camera | 30 | 8 | 120 | Chưa có đối chiếu rõ |
| 37 | W.205b | 42 | 5 | 108 | Chưa có đối chiếu rõ |
| 24 | P.129 | 43 | 13 | 107 | Chưa có đối chiếu rõ |
| 26 | W.246a | 61 | 19 | 89 | Chưa có đối chiếu rõ |
| 34 | B.8a | 67 | 15 | 83 | Chưa có đối chiếu rõ |
| 21 | W.203b | 69 | 3 | 81 | Có |
| 47 | P.124b1 | 81 | 5 | 69 | Có |
| 29 | P.104 | 109 | 6 | 41 | Có |
| 43 | W.239b* | 117 | 7 | 33 | Có |
| 30 | S.505a*Xe tải | 120 | 18 | 30 | Chưa có đối chiếu rõ |
| 36 | P.139 | 137 | 8 | 13 | Có |
| 19 | P.124d | 147 | 7 | 3 | Có |
| 11 | I.409 | 149 | 8 | 1 | Có |

## Thứ tự thực hiện

1. Quét phần chưa dùng của archive ảnh Việt Nam CC BY 4.0 từ Hugging Face. Chỉ lấy lớp dưới hạn mức và có đối chiếu nhãn đã xác định. Giữ tối đa một crop bổ sung mỗi khung. Chọn crop có cạnh ngắn ít nhất 32 px để cải thiện nhóm ảnh quá nhỏ.
2. Kiểm tra SHA-256 ảnh nguồn và pixel crop. Giữ ảnh test V1 làm mốc, ghi nguồn và tọa độ của mọi mẫu mới. Các khung gần giống nhau có thể qua được bộ lọc nếu chúng khác pixel.
3. Tìm thêm nguồn ảnh thực địa cho các lớp thiếu. Chỉ tính ảnh vào V2 khi có lớp xác minh được và vùng cắt tương ứng. Ảnh minh họa, ứng viên web chưa duyệt và lớp có cách ánh xạ chưa rõ nằm ngoài chỉ số V2.
4. Chạy notebook V2 bằng cùng cách đo với V1. Đánh giá số lớp còn thiếu, tỷ trọng lớp đông, kích thước, độ sáng và khả năng trùng train/test. Nếu bổ sung tập test ở đợt sau, thu theo tuyến đường và phiên quay độc lập, rồi báo cáo riêng kết quả trên test mới.

Nguồn đợt nhập: [Traffic-sign-detection-VietNam](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam).

## Kết quả thực hiện V2

- Quét phần chưa dùng với các ánh xạ V1 và ngưỡng cạnh ngắn 32 px không cho mẫu đạt điều kiện. Đối chiếu trực quan thêm ba nhãn nguồn với mẫu gốc của dự án giúp nhập 14 ảnh W.233, 19 ảnh Camera và 33 ảnh R.301e. Bộ nhập cũng loại crop cùng lớp có dHash 256 bit cách tối đa 16 bit với mẫu đã có. Ngưỡng này không bảo đảm loại hết ảnh cùng biển vật lý.
- Đợt tìm web thực hiện bốn truy vấn theo lớp W.233, W.246c, W.205c và R.301e. Đã tải và cắt 19 ứng viên. Ảnh minh họa, sai mã hoặc chưa xác minh quyền dùng nằm ngoài tập V2. Trang VR-TSD trả trang xác minh trình duyệt trong lần thử. Một kho Hugging Face khác có cùng bộ tệp nhãn lớp gốc nên chưa được dùng làm nguồn độc lập.
- Train tăng từ 11.689 lên 11.755 ảnh. Test giữ 1.645 ảnh. Tổng thiếu giảm từ 1.598 xuống 1.532 ảnh, số lớp dưới mốc 150 vẫn là 19. Cảnh báo dHash tìm thấy 5 crop test gần giống crop train ở cả hai phiên bản. Chưa kết luận các cặp này là cùng một biển khi chưa kiểm tra ảnh nguồn.

## Ưu tiên cho đợt kế tiếp

Tìm ảnh từ địa điểm mới cho W.246c, W.233, W.205c và hai lớp phụ S.505a ít mẫu. Lưu mã biển, URL hoặc video gốc, địa điểm, mã phiên quay, quyền sử dụng và điều kiện chụp. Cắt một biển mỗi mẫu và kiểm tra đúng biểu tượng, đặc biệt các cặp trái/phải. Khi một phiên có nhiều khung cùng một biển, chọn đại diện theo góc hoặc ánh sáng rồi gom các khung đó vào cùng một tập khi chia. Tạo một tập đánh giá độc lập theo tuyến hoặc buổi quay cho các lớp đang có rất ít ảnh test.

## Chạy lại báo cáo

Từ workspace, dùng Python của .venv với Pillow, matplotlib, nbclient và ipykernel. Đăng ký kernel bằng `.venv/bin/python3 -m ipykernel install --prefix .venv --name traffic-audit`. Chạy `.venv/bin/python3 Cuoi_Ky/run_data_report.py v1`, `.venv/bin/python3 Cuoi_Ky/collect_rebalance_v2.py`, rồi `.venv/bin/python3 Cuoi_Ky/run_data_report.py v2`.
