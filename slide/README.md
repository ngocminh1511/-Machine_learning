# Slide thuyết trình

Mở `index.html` bằng trình duyệt (Chrome hoặc Edge). Bộ slide theo template DUT (`Template-DUT-Total - Copy.pptx`), mọi hình nằm trong `assets/` nên chạy được khi không có mạng.

- Đề tài: Phân loại biển báo giao thông Việt Nam bằng học sâu
- GVHD: PGS.TS. Phạm Công Thắng
- 42 slide, thời lượng mục tiêu khoảng **24–26 phút**, sau đó hỏi đáp

## Khung trình bày

| Slide | Phần | Người trình bày | Thời lượng |
|---|---|---|---:|
| 1–2 | Trang bìa, nội dung | Nguyễn Thị Huyền Trang | 1 phút |
| 3–8 | Phần 1 · Bài toán và dữ liệu: bài toán, thu thập, crop, khảo sát, chia tập | Nguyễn Thị Huyền Trang | 4 phút |
| 9–18 | Phần 2 · Mô hình 1 SE-ResNet: ý tưởng, kiến trúc, SE-ResBlock, huấn luyện, đường cong huấn luyện, ablation có/không SE, kiến trúc ResNet-18, so sánh với ResNet-18, Grad-CAM | Đoàn Ngọc Minh | 6 phút |
| 19–27 | Phần 3 · Mô hình 2 SignCCT-Coord: ý tưởng, kiến trúc, huấn luyện, đường cong huấn luyện, kết quả, ablation có/không CoordAtt, so sánh với ViT-Tiny/16, lớp dễ nhầm | Phạm Ngọc Hưng | 6 phút |
| 28–34 | Phần 4 · Mô hình 3 Multi-Scale CNN: ý tưởng (Inception, Sermanet & LeCun), kiến trúc, MultiScaleBlock, huấn luyện, đường cong huấn luyện, kết quả | (cần phân công) | 4 phút |
| 35–40 | Phần 5 · So sánh và kết luận: thiết lập, kết quả 3 mô hình, lỗi, demo, kết luận | Phạm Ngọc Hưng | 4 phút |
| 41–42 | Cảm ơn, tài liệu tham khảo | Cả nhóm | Hỏi đáp |

Mô hình 3 (MultiScaleSignCNN) do Đặng Nguyễn Hữu Huy xây dựng; số liệu lấy từ `models/m3_multiscale_cnn/ARCHITECTURE.md` và `outputs/results.json`. Weighted-F1, top-5 và ma trận nhầm lẫn của M3 chưa có bản local nên ghi “—”.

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
- `assets/m3/`: sơ đồ mô hình 3 (`architecture.png`, `multiscale-block.png`, vẽ bằng `models/m3_multiscale_cnn/make_diagrams.py`) và hình tham khảo cắt từ bài báo gốc (`ref-inception.png`: Szegedy và cộng sự 2015, Hình 2; `ref-sermanet.png`: Sermanet và LeCun 2011, Hình 2)
- `assets/m3/history.png`: đường cong huấn luyện 60 epoch của M3, vẽ từ `models/m3_multiscale_cnn/history.csv` bằng `plot_history.py`
- Đường cong huấn luyện M2 (slide 22) là SVG nhúng thẳng trong `index.html`, sinh bằng `models/m2_signcct_coord/make_curves_svg.py` từ `models/m2_signcct_coord/history.csv` (epoch 12–20 lấy từ log notebook, epoch 1–11 đọc lại từ biểu đồ trong notebook, sai số < 0,01)
- `assets/results-3-models.png`: biểu đồ so sánh 3 mô hình, vẽ bằng `scripts/plot_results_3models.py`
