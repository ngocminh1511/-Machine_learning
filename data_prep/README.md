# Dự án nhận diện biển báo giao thông

## Dữ liệu hiện có

Archive gốc được giải nén nguyên trạng tại `data/source/archive/`:

- `images/`: 3.216 ảnh toàn cảnh đường phố.
- `labels/`: 3.216 tệp nhãn cùng tên ảnh; mỗi dòng có dạng `class_id x_center y_center width height` với tọa độ chuẩn hóa, tức nhãn hộp giới hạn kiểu YOLO.
- `classes.txt`, `classes_en.txt`, `classes_vie.txt`: 52 lớp theo cùng chỉ số.
- `split_dataset/`: danh sách train/test do nguồn cung cấp.

Thống kê đọc từ nhãn: 8.334 biển, 52 lớp; 2.169 ảnh có từ hai biển trở lên; 25 ảnh không có biển. Tập train nguồn có 2.552 tên ảnh, tập test có 639; không trùng nhau, tổng cộng 3.191 ảnh, còn 25 ảnh không nằm trong hai danh sách. Một số lớp rất ít mẫu: lớp 44 có 3, lớp 51 có 5, lớp 21 có 11, lớp 47 có 16, lớp 33 có 19 biển. Có 29 hộp vượt mép ảnh theo phép kiểm tra tọa độ (không nhất thiết là nhãn sai; cần xem ảnh và quyết định có clip hay loại bỏ khi tạo crop).

## Cấu trúc đề xuất

Giữ `data/source/archive/` chỉ đọc như bản gốc. Nếu dự án là phân loại ảnh bằng thuật toán tự cài đặt, tạo tập dẫn xuất sau khi cắt từng biển theo nhãn bounding box:

```text
data/
  source/archive/             # dữ liệu gốc và annotation nguyên trạng
  classification_crops/
    train/<class_id>/          # crop từ train nguồn
    val/<class_id>/            # tách từ train nguồn
    test/<class_id>/           # test nguồn, giữ riêng đến đánh giá cuối
  metadata/
    crop_manifest.csv          # ảnh gốc, nhãn, bbox, split, crop path
    data_report.csv            # số mẫu theo lớp và split
```

Không gán một nhãn duy nhất cho ảnh toàn cảnh có nhiều biển. Mỗi bounding box cần thành một crop và một nhãn phân loại riêng. Nên lưu ảnh crop dẫn xuất, không ghi đè ảnh gốc. Tạo validation từ train theo nhóm ảnh/chuỗi chụp nếu nhận diện được; giữ test nguồn tách biệt.

## Đánh giá sơ bộ

Bộ này khá phù hợp để nghiên cứu phát hiện nhiều biển trong cảnh đường phố, nhưng chưa phải tập phân loại crop sẵn. Đối với phân loại ảnh sau khi crop, nhãn lớp khá phong phú nhưng mất cân bằng rõ; các lớp cực ít mẫu sẽ làm kết quả theo từng lớp thiếu tin cậy. Dữ liệu gồm cảnh đường phố Việt Nam, tuy nhiên cần kiểm tra trực quan crop, độ phân giải biển nhỏ, ảnh trùng/na ná, sai lệch nhãn, và ý nghĩa của lớp `Camera`/các lớp có ký hiệu `*` trước khi huấn luyện.

Khuyến nghị trước khi cào thêm: chốt 5–10 lớp; xem ngẫu nhiên ảnh/crop mỗi lớp; lập thống kê train/validation/test theo lớp; xác định lớp nào sẽ gộp/bỏ vì quá hiếm. Sau đó đánh giá trên tập test không dùng trong quá trình chọn mô hình.

## Bổ sung ảnh từ Google

Không nên tải hàng loạt ảnh từ Google Images bằng scraper không chính thức. Kết quả tìm kiếm có thể trùng, sai lớp, thiếu nguồn gốc, chất lượng không phù hợp và có hạn chế bản quyền/điều khoản sử dụng. Nếu dùng Google để tìm ảnh tham khảo, mở trang gốc, kiểm tra giấy phép và quyền sử dụng từng ảnh, lưu URL nguồn và chỉ đưa vào dữ liệu khi có quyền sử dụng phù hợp. Ưu tiên tự chụp ảnh, dữ liệu mở có giấy phép rõ ràng, hoặc nguồn cho phép tải qua API/chức năng chính thức.

Nếu bổ sung, tìm theo lớp còn thiếu và điều kiện cụ thể (xa/gần, ngày/đêm, mưa/nắng, nghiêng, che khuất), lưu nguồn/giấy phép, loại trùng, gán bbox rồi kiểm tra lại nhãn. Không đưa ảnh mới vào test nếu đã dùng chúng để lựa chọn hay tinh chỉnh mô hình.

### Đợt thu thập thử từ Google Images

Ưu tiên 5 lớp hiếm theo ID gốc. Số hộp hiện có lần lượt là 3 cho W.233, 5 cho W.246c, 11 cho W.203b, 16 cho P.124b1 và 19 cho W.202b. Mỗi đợt nhắm tới 10 ảnh ứng viên mỗi lớp, với hai truy vấn kết hợp mã biển, tên tiếng Việt và bối cảnh đường phố. Đây là hạn mức thử nghiệm để đo tỷ lệ ảnh dùng được.

Chạy từ thư mục workspace bằng `python3 Cuoi_Ky/collect_google.py --per-class 10`. Script chạy tuần tự, dùng thư viện chuẩn Python và lưu ứng viên vào `data/google_candidates/`. Manifest JSONL lưu truy vấn, URL ảnh, lớp gợi ý và SHA-256. Các cột trang nguồn và giấy phép cần được điền khi duyệt. Lần chạy sau tiếp tục dựa trên manifest.

Chọn ảnh chụp thực địa, kiểm tra đúng mã biển, đa dạng địa điểm và góc chụp. Loại sơ đồ, ảnh minh họa, ảnh gần trùng và ảnh không xác minh được quyền dùng. Gán hộp cho từng biển thuộc phạm vi dự án trong ảnh rồi cắt từng hộp để phân loại. Dùng ảnh bổ sung đã duyệt cho train, giữ test nguồn để đánh giá.

Khi Google trả về trang cần JavaScript, dùng kết quả tìm ảnh đã lưu trong `data/google_candidates/search_queue.json`. Chạy `python3 Cuoi_Ky/download_candidates.py` để tải các URL đã lưu. Ảnh nằm trong `road_photos/` và trang nguồn nằm trong `road_manifest.jsonl`. Đây là ảnh ứng viên toàn cảnh, cần kiểm tra có biển thuộc lớp mục tiêu và xác minh quyền sử dụng trước khi gán nhãn.

### Tập phân loại một biển mỗi ảnh

Tập `data/classification_crops/` đã được tạo từ các hộp có nhãn gốc. Mỗi hộp tạo một PNG và nhận lớp từ nhãn gốc. Các hộp sát mép được giới hạn trong ảnh. Mỗi crop nhắm vào một biển, nhưng phần mép có thể chứa một phần biển lân cận. Kiểm tra trực quan trước khi lọc mẫu hoặc huấn luyện.

Tập gồm `train/<class_id>/` và `test/<class_id>/` theo danh sách nguồn. Dùng `manifest.jsonl` để truy ngược ảnh và tọa độ crop. Xem `class_counts.md` để chọn lớp theo số mẫu thực tế. Nếu cần validation, tách từ train theo ảnh gốc hoặc theo chuỗi chụp khi có thông tin. Chạy lại từ workspace với `.venv/bin/python3 Cuoi_Ky/prepare_sign_crops.py annotated`.

Ảnh toàn cảnh tải từ web và các vùng đề xuất tự động nằm ngoài tập phân loại. Khi bổ sung cho giai đoạn này, ưu tiên ảnh chụp có một biển rõ, kiểm tra mã lớp rồi cắt một biển cho mỗi mẫu.

### Cào ảnh mới cho phân loại một biển

Dùng Chrome Headless để tìm theo mã và tên biển. Pillow đọc và lưu ảnh. Bộ lọc tự viết dùng ngưỡng màu RGB, vùng điểm ảnh liên thông, tỷ lệ hình và kích thước để đề xuất một crop. ID trong manifest là lớp gợi ý theo truy vấn, cần duyệt đúng biển, số biển và quyền sử dụng.

```sh
.venv/bin/python3 Cuoi_Ky/crawl_single_signs.py --classes 21 33 44 47 51 --per-class 30
.venv/bin/python3 Cuoi_Ky/crawl_single_signs.py --queue Cuoi_Ky/data/web_single_signs/search_queue.json
```

Kết quả nằm trong `data/web_single_signs/`. Chạy lại để tải ứng viên chưa có trong manifest. `--per-class` là giới hạn ảnh được chấp nhận, số ảnh thực tế phụ thuộc kết quả tìm kiếm và bộ lọc.

### Ảnh mới đã phân lớp theo mã biển

`data/external_labeled/` chứa hình biển đơn mới theo ID lớp. `references/` là hình minh họa Wikimedia gán lớp theo mã chính xác trong tên nguồn. `product_images/` chứa hình biển tách riêng đã rà biểu tượng và trang nguồn. Manifest ghi nguồn, phương pháp gán nhãn và trường hợp tải thất bại. Quyền sử dụng ảnh sản phẩm chưa xác minh.

Có thể chạy lại trình tải hình tham chiếu bằng `.venv/bin/python3 Cuoi_Ky/import_sign_references.py`. Trình tải ưu tiên các lớp hiếm và kết thúc đợt khi máy chủ trả HTTP 429. Các mẫu ảnh minh họa hoặc ảnh sản phẩm phù hợp để đối chiếu biểu tượng. Tập đánh giá ảnh chụp đường phố dùng ảnh thực địa.
