# Slide thuyết trình

Mở `index.html` bằng trình duyệt (Chrome hoặc Edge). Bộ slide theo template DUT (`Template-DUT-Total - Copy.pptx`), mọi hình nằm trong `assets/` nên chạy được khi không có mạng.

- Đề tài: Phân loại biển báo giao thông Việt Nam bằng học sâu
- GVHD: PGS.TS. Phạm Công Thắng
- 32 slide, thời lượng mục tiêu khoảng **18–20 phút**, sau đó hỏi đáp

## Khung trình bày

| Slide | Phần | Người trình bày | Thời lượng |
|---|---|---|---:|
| 1–2 | Trang bìa, nội dung | Nguyễn Thị Huyền Trang | 1 phút |
| 3–8 | Phần 1 · Bài toán và dữ liệu: bài toán, thu thập, crop, khảo sát, chia tập | Nguyễn Thị Huyền Trang | 4 phút |
| 9–18 | Phần 2 · Mô hình 1 STN-SE-ResNet: ý tưởng, kiến trúc, STN, SE-ResBlock, huấn luyện, kết quả, ablation, phân tích STN, Grad-CAM | Đoàn Ngọc Minh | 6 phút |
| 19–23 | Phần 3 · Mô hình 2 SignCCT-Coord: kiến trúc, huấn luyện, kết quả, lớp dễ nhầm | Phạm Ngọc Hưng | 4 phút |
| 24–30 | Phần 4 · So sánh và kết luận: thiết lập, kết quả, lỗi, lựa chọn mô hình, demo, kết luận | Phạm Ngọc Hưng | 4 phút |
| 31–32 | Cảm ơn, tài liệu tham khảo | Cả nhóm | Hỏi đáp |

Mô hình 3 (Đặng Nguyễn Hữu Huy) không có trong bộ slide vì bạn Huy không tham gia buổi trình bày.

## Điều khiển

| Phím | Tác dụng |
|---|---|
| → / Space / bấm chuột | Sang slide sau |
| ← | Lùi lại |
| F | Toàn màn hình |
| N | Ẩn/hiện khung ghi chú người nói bên phải (tắt trước khi chiếu cho người xem) |
| Bấm vào ảnh | Phóng to ảnh |

- Mỗi slide có ghi chú người nói gồm **Cần nói**, **Nhận xét**, **Nếu bị hỏi** và câu chuyển ý, nằm trong thẻ `<aside class="notes">` của slide đó trong `index.html`.
- In PDF: mở `index.html?all` rồi Ctrl+P, bật "Background graphics"; mỗi slide một trang.
- Muốn mở thẳng một slide: thêm `#số` vào đường dẫn, ví dụ `index.html#15`.

## Cấu trúc thư mục

- `index.html`: nội dung slide và ghi chú
- `deck.css`: giao diện theo template DUT (xanh `#075289`, vàng `#FDDF08`)
- `deck.js`: chuyển slide, phóng to ảnh, ghi chú
- `assets/dut/`: nền và logo lấy từ template DUT
- `assets/m1/`: sơ đồ và hình phân tích của mô hình 1
