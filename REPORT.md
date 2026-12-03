# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số tiền huấn luyện trên bộ dữ liệu COCO).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test với tổng cộng 109 box, gồm: `car`: 88 box, `truck`: 10 box, `pedestrian`: 11 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Sử dụng lệnh `python3 tools/al.py init --seed 42` để lấy mẫu ngẫu nhiên 20 ảnh từ tập pool nhằm đảm bảo tính khách quan ban đầu, không thiên lệch chủ quan, đồng thời đảm bảo các ảnh từ cùng một đoạn ghi cách nhau tối thiểu 3 giây để tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Tuân thủ chặt chẽ guideline gốc (bỏ qua xe buýt, rơ-moóc, ảnh phản chiếu trên kính lái, nắp capo xe ghi hình và các box có chiều cao dưới 16 px). Với các dãy xe đỗ nối đuôi hoặc phương tiện bị che khuất một phần ở mép ảnh, chỉ vẽ box ôm sát phần nhìn thấy nếu xác định rõ được loại xe và chiều cao đạt từ 16 px trở lên; bỏ qua các cụm xe ở quá xa hòa thành một khối mờ không tách biệt được từng xe.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.588 | 0.806 | 0.725 | 0.763 | 0.847 | 0.244 | 0.674 |
| round0 | 20 | 0.626 | 0.863 | 0.752 | 0.804 | 0.912 | 0.336 | 0.631 |
| round1 | 35 | 0.704 | 0.873 | 0.817 | 0.844 | 0.922 | 0.462 | 0.730 |
| round2 | 50 | 0.747 | 0.846 | 0.807 | 0.826 | 0.926 | 0.599 | 0.715 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 11 / 2 / 8 / 7 | `d19_188.jpg` (điểm bất định `0,9611`, 5 box) và `d19_288.jpg` (điểm bất định `0,9271`, 12 box). Sau vòng 0 mới chỉ train trên 20 ảnh nên model còn nhiều dự đoán dao động quanh ngưỡng tin cậy `0,5` ở khung hình đông xe đỗ chồng lấn, dễ nhầm ranh giới giữa `car` và `truck` (cần đổi lớp 2 box và xóa 7 box nhận nhầm). |
| round2 | 15 / 15 | 40 / 2 / 2 / 3 / 2 | `d19_207.jpg` (điểm bất định `0,8245`, 6 box) và `d19_057.jpg`, `d19_061.jpg` (điểm bất định `0,5000`, 0 box). Độ bất định giảm rõ rệt, số box phải chỉnh và xóa giảm mạnh (chỉ 2 box chỉnh, 2 box xóa), tập trung vào các xe góc khuất/xa và 2 ảnh không sinh box gợi ý. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau 2 vòng Active Learning (50 ảnh train), `mAP50` tăng **+0,159** so với `baseline` (từ `0,588` lên `0,747`), `Precision` tăng từ `0,806` lên `0,846` (+0,040), `Recall` tăng từ `0,725` lên `0,807` (+0,082) và `F1` tăng từ `0,763` lên `0,826` (+0,063). Cả ba lớp đều cải thiện rõ rệt: `car` tăng từ `0,847` lên `0,926` (+0,079), `truck` tăng từ `0,244` lên `0,599` (+0,355), và `pedestrian` tăng từ `0,674` lên `0,715` (+0,041).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
  - **Cải thiện nhiều nhất:** Lớp `truck` (**+0,355** AP50, từ `0,244` lên `0,599`). Trọng số COCO gốc thường gộp cả phần rơ-moóc phía sau hoặc nhầm xe tải/van thùng kín với `car` hay `bus`; qua 2 vòng Active Learning, các ca model phân vân giữa `car` và `truck` liên tục được chọn để sửa nhãn nên model nhanh chóng học đúng quy ước phân loại.
  - **Cải thiện ít nhất (và lớp đạt AP50 thấp nhất):** Lớp `pedestrian` có mức tăng ít nhất (**+0,041** AP50, đạt `0,715` ở vòng 2, giảm nhẹ so với `0,730` ở vòng 1) do người đi bộ xuất hiện ít trong dữ liệu (chỉ 11 box test), kích thước nhỏ ở xa (sát ngưỡng 16 px) và dễ bị che khuất bởi cột hoặc xe đỗ. Trong khi đó, `truck` vẫn là lớp có AP50 thấp nhất (`0,599`, còn 7 FP và 4 FN) do số lượng mẫu gốc ít (10 box test) và hình dáng đa dạng giữa xe bán tải lắp thùng cao, van giao hàng và xe đầu kéo.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - **Lỗi bỏ sót (False Negative):** Ảnh `d19_184.jpg` — model bỏ sót một đối tượng `[car / truck / pedestrian]` đã có nhãn chuẩn. Giả thuyết: đối tượng nằm ở khoảng cách xa, kích thước nhỏ sát ngưỡng 16 px hoặc bị che khuất một phần trong vùng bóng râm nên điểm tin cậy dưới ngưỡng phát hiện.
  - **Lỗi nhận nhầm (False Positive):** Ảnh `d19_253.jpg` — model dự đoán thừa một box `[car / truck / pedestrian]` không khớp nhãn chuẩn. Giả thuyết: hình dáng phương tiện ở góc nghiêng/xa hoặc phần thùng/vật thể ven đường có đặc trưng thị giác tương đồng nên model nhận nhầm.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? 20 ảnh vòng 0 lấy ngẫu nhiên theo seed 42 nên phần lớn là cảnh đường thông thoáng, nhiều `car` ở cự ly gần và rõ nét. Ngược lại, các ảnh ở vòng 1 và vòng 2 được chọn theo độ bất định cao (confidence quanh `0,5`) nên tập trung vào các ca biên khó: cảnh mật độ xe đỗ chồng lấn (`d19_288.jpg`), xe tải/van góc khuất dễ nhầm lớp, vật thể ở xa kích thước nhỏ và cả những ảnh trống không có box gợi ý (`d19_057.jpg`, `d19_061.jpg`).

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Quy mô 30 ảnh trích từ chỉ 3 đoạn video khiến bộ test có tính đa dạng bối cảnh hạn chế (góc camera, ánh sáng, thời tiết, mật độ giao thông), chưa phản ánh đầy đủ khả năng tổng quát hóa trong các điều kiện thực tế khác. Ngoài ra, số lượng mẫu test của lớp `truck` (10 box) và `pedestrian` (11 box) khá nhỏ nên chỉ cần model đoán đúng hoặc sai thêm 1–2 box cũng khiến chỉ số AP50 của lớp đó biến động mạnh.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau **vòng 2 (50 ảnh train)** vì `mAP50` đã tăng đều qua cả hai vòng (đạt `0,747`), hoàn thành đầy đủ quy trình Active Learning của bài lab và đảm bảo quỹ thời gian rà soát, hoàn thiện báo cáo trước hạn nộp. Nếu có thêm hai giờ, tôi sẽ tiếp tục chạy vòng 3–4 kết hợp ưu tiên lấy mẫu có trọng số cho các khung hình chứa `truck` và `pedestrian` để khắc phục tình trạng mất cân bằng lớp, đồng thời phân tích sâu các ca lỗi trên tập dữ liệu để tinh chỉnh ngưỡng độ tin cậy.