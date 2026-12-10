# Câu hỏi có thể bị hỏi về Mô hình 1 (SE-ResNet)

Số liệu lấy từ [RESULTS.md](../RESULTS.md) và [ARCHITECTURE.md](../ARCHITECTURE.md). Mỗi câu có ý chính để trả lời; nói ngắn, đưa số ra, rồi dừng.

**3 ý nên nhớ:**
1. Chênh lệch 1 ảnh (≈ 0,06 điểm) **không có ý nghĩa**: chạy lại cùng cấu hình đã lệch khoảng 0,4 điểm.
2. So sánh công bằng là **cùng điều kiện không pretrain**: SE-ResNet hơn ResNet-18 từ đầu 20 ảnh, với ít hơn 4 lần tham số.
3. ResNet-18 fine-tune chỉ là **mốc tham chiếu**: đề bài không cho dùng pretrain.

---

## A. Chọn mô hình

**A1. Vì sao chọn ResNet + SE?**
- Residual: mạng sâu vẫn train ổn định (gradient đi qua shortcut), là kiến trúc chuẩn, dễ giải thích.
- SE (channel attention): biển báo phân biệt chủ yếu bằng màu (đỏ/xanh/vàng), hình dạng và ký hiệu bên trong. SE học cách tăng trọng số cho các kênh quan trọng theo từng ảnh.
- SE rất rẻ: 23.488 tham số, chỉ 0,8% mô hình.
- Bản ResNet được thu nhỏ cho ảnh nhỏ: bỏ conv 7×7 stride 2 và maxpool ở đầu, chỉ 3 stage, ảnh vào 48×48.

**A2. Ban đầu có STN, sao lại bỏ?**
- Ablation: có STN 98,78%, không STN 99,01%; McNemar p = 0,39 → STN không giúp mà tốn thêm 61K tham số.
- Hình `10_stn.png`: STN chỉ phóng to ~1,35 lần và áp **cùng một phép nghiêng** cho mọi ảnh, không căn chỉnh theo từng ảnh.
- Lý do: ảnh đã crop sát biển, phần lớn nhìn thẳng; augmentation đã xử lý lệch nhỏ.
- Bản có STN còn nhầm cấm rẽ phải → cấm rẽ trái 3 lần.

**A3. Vì sao ảnh vào 48×48?**
- 44% ảnh test có cạnh ngắn < 32 px; phóng lên lớn hơn không thêm thông tin.
- 48 px là mức thường dùng cho biển báo (GTSRB), đủ đọc chữ số, rẻ.

## B. ResNet thường và SE-ResNet

**B1. Macro-F1 của ResNet (98,60%) cao hơn SE-ResNet (98,25%), vậy SE để làm gì?**
- Hai mô hình chỉ khác nhau **7 ảnh**: SE-ResNet đúng riêng 4, ResNet đúng riêng 3. McNemar **p = 1,0** → ngang nhau.
- Macro-F1 thấp hơn do **một lớp hiếm**: W.205c chỉ có 5 ảnh test, SE-ResNet sai 2 ảnh → macro-F1 tụt khoảng 0,48 điểm. Macro-F1 lấy trung bình đều 52 lớp, nên 1 lớp 5 ảnh nặng ngang 1 lớp 100 ảnh.
- Accuracy và weighted-F1 thì SE-ResNet nhỉnh hơn (99,01% vs 98,95%).
- Trả lời thật: **trên cấu hình cuối, SE không cho cải thiện có ý nghĩa thống kê**. Giữ SE vì: (1) gần như không tốn gì (0,8% tham số); (2) trong ablation có STN, bỏ SE làm macro-F1 giảm 0,58 điểm. Nhưng cần thêm nhiều seed mới kết luận chắc được.
- Đừng nói "SE tốt hơn rõ".

**B2. Nếu ngang nhau thì sao không chọn ResNet thường cho đơn giản?**
- Hoàn toàn hợp lý. Chọn SE-ResNet vì đó là thiết kế ban đầu, chi phí thêm không đáng kể, accuracy không kém. Nếu ưu tiên đơn giản thì ResNet thường cũng được.

**B3. Sao không chạy nhiều seed?**
- Giới hạn thời gian GPU (Colab). Đã ghi rõ ở phần giới hạn: chênh dưới ~0,4 điểm thì không kết luận.

## C. So sánh với ResNet-18

**C1. Vì sao so với ResNet-18?**
- Mốc chuẩn, phổ biến nhất, **cùng họ residual** → so sánh cho thấy tác dụng của các lựa chọn thiết kế (mạng nhỏ hơn, ảnh nhỏ, không giảm kích thước sớm, SE).
- Hai bản để tách hai yếu tố:
  - **Từ đầu**: so kiến trúc với kiến trúc, cùng điều kiện không pretrain.
  - **Fine-tune ImageNet**: xem pretrain giúp bao nhiêu, làm mốc trên.

**C2. Vì sao ResNet-18 fine-tune tốt nhất?**
- Trọng số pretrain trên ImageNet (1,2 triệu ảnh) đã có sẵn đặc trưng cạnh, góc, màu, hình dạng → chỉ cần điều chỉnh, không phải học từ ~10K ảnh.
- Lợi nhất ở **lớp hiếm**: F1 trung bình 20 lớp hiếm 98,43% so với 97,53% (SE-ResNet) và 95,48% (ResNet-18 từ đầu).
- Ảnh vào 112 px.
- Nhưng chỉ hơn SE-ResNet **1 ảnh** (1.705 vs 1.704) → coi là ngang nhau.
- Và nó dùng pretrain, đề bài không cho → chỉ để tham chiếu, không phải đối thủ chính.

**C3. Vì sao ResNet-18 từ đầu kém nhất (1.684 ảnh đúng, macro-F1 96,81%)?**
- 11,2 triệu tham số trên ~10K ảnh train: quá lớn so với dữ liệu, khó train từ đầu, nhất là lớp hiếm (95,48%).
- Stem conv 7×7 stride 2 + maxpool **giảm kích thước 4 lần ngay đầu mạng**. Với ảnh gốc nhỏ (phần lớn < 64 px, phóng lên 112), chi tiết nhỏ như chữ số tốc độ, hướng mũi tên bị mất sớm.
- SE-ResNet giữ nguyên 48×48 ở stage 1 nên còn chi tiết.

**C4. Sao ResNet-18 dùng 112 px mà SE-ResNet dùng 48 px? Có bất công không?**
- ResNet-18 giảm kích thước 32 lần. Ảnh 48 px → feature map cuối chỉ ~2×2, quá nhỏ. 112 px → ~4×4, hợp lý hơn.
- Mỗi mô hình dùng kích thước hợp với kiến trúc của nó. Đổi lại, ResNet-18 được nhiều pixel hơn, tức là lợi thế thuộc về ResNet-18.

**C5. SE-ResNet ít tham số hơn 4 lần, sao FLOPs lại gấp ~1,9 lần?**
- FLOPs phụ thuộc kích thước feature map, không chỉ số tham số. SE-ResNet chạy stage 1 (64 kênh) ở độ phân giải đầy đủ 48×48; ResNet-18 giảm còn 28×28 ngay từ đầu.
- Vì vậy SE-ResNet nhẹ hơn về **bộ nhớ** (11,2 MB vs 44,9 MB) nhưng chậm hơn chút trên CPU (18,3 ms vs 15,1 ms).

**C6. Có kiểm định thống kê giữa SE-ResNet và ResNet-18 không?**
- Chưa, vì chưa lưu file dự đoán của ResNet-18. Chênh 1 ảnh nằm trong dao động giữa các lần chạy (~0,4 điểm).

## D. Huấn luyện

**D1. Train loss (0,81) cao hơn val loss (0,16), có lỗi không?**
- Không. Train loss tính **có label smoothing 0,1**, với 52 lớp không thể xuống dưới ~0,71. Val loss là cross-entropy thường.

**D2. Train accuracy thấp hơn val accuracy gần như suốt quá trình?**
- Ảnh train có augmentation (khó hơn) và dropout đang bật; val dùng ảnh sạch, tắt dropout.

**D3. Có overfit không?**
- Val loss không tăng ở cuối; epoch tốt nhất 58/60. Không thấy dấu hiệu overfit.

**D4. Xử lý mất cân bằng lớp thế nào? Sao lại 1/√n?**
- `WeightedRandomSampler`, trọng số mỗi ảnh ∝ 1/√(số ảnh của lớp).
- 1/n cân bằng hoàn toàn nhưng lớp hiếm bị lặp quá nhiều → dễ overfit. 1/√n là mức giữa: lớp hiếm được thấy nhiều hơn mà không lặp quá mức.

**D5. Vì sao không lật ngang ảnh?**
- Lật ngang đổi nghĩa biển: cấm rẽ trái ↔ cấm rẽ phải, mũi tên đổi chiều, chữ số bị ngược.

**D6. Tách validation thế nào, sao phải chia theo nhóm?**
- `StratifiedGroupKFold`, nhóm theo ảnh gốc. Nhiều biển crop từ cùng một ảnh gốc rất giống nhau; nếu chia ngẫu nhiên thì val bị rò rỉ thông tin từ train → val cao giả.

**D7. Chọn checkpoint theo gì? Có dùng tập test không?**
- Theo **val macro-F1** cao nhất. Không dùng test để chọn → số test là đánh giá khách quan.
- Chọn macro-F1 vì dữ liệu lệch lớp; accuracy bị lớp nhiều ảnh chi phối.

**D8. Label smoothing, OneCycle, γ=0 ở BN cuối khối để làm gì?**
- Label smoothing: không ép mô hình tự tin 100%, giảm overfit, hợp với các lớp rất giống nhau (60/80 km/h).
- OneCycle (SGD, max_lr 0,1): lr tăng rồi giảm, hội tụ nhanh trong 60 epoch.
- γ=0: lúc đầu mỗi khối residual gần như phép đồng nhất → train ổn định hơn (Goyal et al., 2017).

**D9. Có tự cài mô hình hay dùng sẵn?**
- Tự định nghĩa bằng `torch.nn`, tự khởi tạo (Kaiming), train từ đầu. ResNet-18 torchvision chỉ dùng để so sánh.

## E. Phân tích lỗi

**E1. Mô hình hay sai ở đâu?**
- 17 ảnh sai / 1.721. Nhầm nhiều nhất: tốc độ 60 → 80 (3 lần), W.201b → P.123b (2 lần).
- Lỗi chủ yếu ở các biển chỉ khác **chi tiết nhỏ**: chữ số, hướng mũi tên.

**E2. Ảnh nhỏ có kém hơn không?**
- Không: < 32 px 99,34%, 32–64 px 98,74%, ≥ 64 px 98,78%. Ảnh nhỏ thậm chí tốt nhất, vì mọi ảnh đều được resize về 48 px nên ảnh nhỏ không bị thiệt.

**E3. Top-5 99,65% nghĩa là gì?**
- Gần như mọi ảnh, nhãn đúng nằm trong 5 dự đoán đầu. Khi sai, mô hình thường nhầm sang lớp rất giống.

**E4. Hướng cải thiện?**
- Chạy nhiều seed để có kết luận chắc chắn.
- Thêm dữ liệu cho lớp hiếm (W.205c…) và nhóm biển tốc độ.
- Ảnh lớn hơn (64 px) cho các biển có chữ số.
- Ensemble ResNet + SE-ResNet (hai mô hình sai ở những ảnh khác nhau).

---

## Gợi ý cho slide 16

Nên thêm 2–3 dòng nhận xét ngay dưới bảng (hoặc thêm một slide ngắn), vì thầy gần như chắc sẽ hỏi "sao fine-tune cao nhất". Ví dụ:

- Cùng điều kiện **không pretrain**: SE-ResNet đúng hơn ResNet-18 từ đầu **20 ảnh**, với ít hơn **4 lần** tham số.
- ResNet-18 fine-tune nhờ trọng số ImageNet nên tốt nhất, nhất là ở lớp hiếm, nhưng chỉ hơn SE-ResNet **1 ảnh**; đề bài không cho dùng pretrain nên đây chỉ là mốc tham chiếu.
- ResNet và SE-ResNet khác nhau 7 ảnh, McNemar p = 1,0: **ngang nhau**. Chạy lại cùng cấu hình có thể lệch ~0,4 điểm.
