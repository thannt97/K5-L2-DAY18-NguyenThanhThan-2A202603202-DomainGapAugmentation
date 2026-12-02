# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603202
Link fork GitHub: https://github.com/thannt97/K5-L2-DAY18-NguyenThanhThan-2A202603202-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4. Rà nhãn và kiểm bài trên máy cá nhân (Windows).

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 112 | 38 | 130 | 5 | 15 | 8 |
| real_train (30 ảnh) | 151 | 13 | 138 | 9 | 17 | 30 |

Lỗi gặp nhiều nhất của YOLO26x là gán `car` cho nắp capo và vệt phản chiếu xanh trên kính của chính xe quay camera ở mép dưới ảnh. Ở tập train, mỗi ảnh r047, r053, r054, r058, r061 và r062 đều có hai đến ba box như vậy, nên phần lớn trong 30 box bị xóa thuộc loại này. Ở tập test, lỗi này còn sót trong r019 (box 182×26 pixel ở mép dưới). Box này được phát hiện sau đợt train đầu. Tôi xóa nó, rồi chạy lại `labels` và tất cả các lượt, nên mọi số liệu trong báo cáo dùng bộ nhãn đã sửa. Lỗi thứ hai là bỏ sót vật nhỏ hoặc ở xa. Tôi thêm hai người đứng xa trong r058, hai người bên trái trong r025, hai ô tô nhỏ ở xa trong r034, và trong r012 thay một box lệch bằng hai box ô tô sát hơn. Trong r013, một vật rất nhỏ ở cuối đường bị gán `car`; khi phóng to tôi thấy đó là người nên đổi lớp sang `person`.

Trường hợp khó quyết định là chiếc xe tải thùng cỡ lớn trong r011. Hình dáng và kích thước của nó gần với xe buýt (phải bỏ), nhưng quy tắc xếp xe tải vào `car`. Tôi giữ nó là `car` vì nhìn rõ cabin và thùng hàng, không có cửa sổ hành khách. Tập train sau khi rà chỉ còn 13 box person so với 151 box car. Sự mất cân bằng này ảnh hưởng đến các lượt thử ở mục 3.

Sau khi rà soát, tập train có 151 box car nhưng chỉ có 13 box person. Sự chênh lệch lớn này cho thấy dữ liệu đang mất cân bằng nghiêm trọng giữa hai lớp. Đây là một yếu tố quan trọng ảnh hưởng đến khả năng nhận diện người và được sử dụng làm cơ sở để xây dựng các thử nghiệm augmentation ở những phần tiếp theo.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 57.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 53.9 | 61.1 | 46.6 | 80.0 |
| synth_only | 42.6 | 49.3 | 35.9 | 100.0 |

Model chỉ học ảnh mô phỏng đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ đạt 42.6 trên ảnh thật, nên gap là 57.4 điểm. Ở ngưỡng 0,25, recall của synth_only chỉ là 33.3% trong khi precision là 90.9%. Như vậy model ít khi báo nhầm, nhưng không nhận ra khoảng hai phần ba số vật trên ảnh thật.

Trong `synth_only_misses.jpg`, ảnh r028 bị bỏ sót 14 trên 16 vật. Đó là hàng ô tô đỗ ở xa, rộng khoảng 11–36 pixel, ba người đứng trong vùng tối bên trái, và một ô tô bị chiếc bán tải trắng phía trước che một phần (real_only cũng bỏ sót xe này). Ảnh r020 cũng bị bỏ sót 9 ô tô nhỏ xếp hàng dọc lề đường.

Khác biệt rõ rệt nhất giữa ảnh mô phỏng CARLA và ảnh thực tế nằm ở đặc điểm bề mặt, ánh sáng và điều kiện môi trường. Ảnh CARLA, chẳng hạn m001, thường có bề mặt vật thể phẳng, màu sắc đồng đều, ít chi tiết và môi trường tương đối sạch. Trong khi đó, ảnh thực tế thường xuất hiện hiện tượng ngược sáng, bóng cây, phản chiếu trên kính chắn gió, nhòe do chuyển động và nắp capo của xe gắn camera ở mép dưới ảnh. Các đối tượng trong ảnh thật cũng thường có kích thước nhỏ hơn và bị che khuất nhiều hơn.

Một ví dụ đáng chú ý là ảnh r011: mô hình synth_only vẫn dự đoán một bounding box trên vùng nắp capo. Điều này cho thấy mô hình chưa học được đặc điểm của các chi tiết xuất hiện trong góc nhìn thực tế từ camera gắn trên xe. Những khác biệt trên là nguyên nhân chính khiến mô hình huấn luyện bằng dữ liệu mô phỏng chưa thể đạt hiệu quả tương đương khi chuyển sang dữ liệu thực tế.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Cách chọn ảnh mô phỏng: tôi không lọc theo ngày/đêm, mưa, sương và không dùng `synth.exclude`. Lab lấy ngẫu nhiên theo seed 0 từ 448 ảnh: 200 ảnh ở thu1, 100 ảnh ở thu2 đến thu4. Mọi lượt đều giữ `real: 1`, 400 bước, imgsz 480, freeze 10 để chỉ có một yếu tố thay đổi mỗi lần.

thu1, thêm 200 ảnh synth vào real_only. Giả thuyết là ảnh mô phỏng bổ sung nhiều ví dụ car và person mà 30 ảnh thật không có. AP50 thật tăng từ 53.9 lên 60.8 (+6.9), car lên 67.4 và person lên 54.2. Synth có ích, nên lượt sau tôi kiểm tra xem cần bao nhiêu synth.

thu2, giảm synth xuống 100. Giả thuyết là ít synth hơn thì model lệch về phía ảnh thật ít hơn. Kết quả ngược lại: AP50 còn 56.5 (giảm 4.3 so với thu1), person giảm từ 54.2 xuống 47.9, car gần như không đổi (65.2 so với 67.4). Như vậy với tập train chỉ có 13 person, synth là nguồn person quan trọng. Tôi giữ 100 synth ở các lượt sau để đo tác động của augmentation trên cùng một nền.

thu3, từ thu2 thêm lật ngang `fliplr: 0.5` (augmentation đơn giản). Giả thuyết là lật ngang giúp model gặp xe và người ở cả hai phía đường. AP50 tăng từ 56.5 lên 59.2 (+2.7), person tăng 4.4 điểm (47.9 lên 52.3), recall tăng từ 54.0 lên 56.7 nhưng precision giảm từ 79.4 xuống 76.6. Mức tăng nhỏ, nhưng không làm hỏng car, nên tôi giữ lật ngang cho lượt sau.

thu4, từ thu3 thêm augmentation nâng cao: một bản sao cho mỗi ảnh thật (`copies: 1`, `apply_to: real`), mỗi bản sao được dán 0–3 người cắt từ simulator (`paste_person: 3`). Giả thuyết là thiếu person là điểm yếu chính. AP50 đạt 62.8 (+3.6 so với thu3), person tăng từ 52.3 lên 58.7, car lên 66.8, precision hồi lại 80.4. Trong `thu4_misses.jpg`, ba người ở bên trái r028 mà real_only và synth_only đều bỏ sót nay đã được tìm thấy, nhưng hàng ô tô nhỏ ở xa trong r028 và r019 vẫn bị bỏ sót.

Soát ảnh sau biến đổi. Trong `thu4_augmented.jpg`, ở ảnh đầu tiên người được dán đứng giữa làn đường, to hơn các xe ở xa phía sau, và áo có tông xanh lệch với ánh sáng cảnh, nên trông không tự nhiên. Ảnh thứ hai không có người nào được dán vì số người là ngẫu nhiên từ 0. Ở ảnh thứ ba, người nhỏ được dán gần vỉa hè bên phải và trông hợp lý hơn. Trong `thu4_batch.jpg`, box của r058_c1 (bản sao bị lật) vẫn ôm sát ô tô và ba người sau khi lật. Ảnh synth m025 có xe buýt không gắn nhãn, chỉ người đứng trước được gán `person`, khớp quy tắc nhãn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 53.9 | 61.1 | 46.6 | 52.0 | 78.8 | 80.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 42.6 | 49.3 | 35.9 | 33.3 | 90.9 | 100.0 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 62.8 | 66.8 | 58.7 | 57.3 | 80.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.8 | 67.4 | 54.2 | 55.3 | 77.6 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 59.2 | 66.2 | 52.3 | 56.7 | 76.6 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 56.5 | 65.2 | 47.9 | 54.0 | 79.4 | 98.1 |

Cấu hình đã chọn: **thu4**. Cấu hình này đạt AP50 62.8 trên 24 ảnh thật, cao hơn real_only 8.9 điểm. Phần lớn mức tăng đến từ person (46.6 lên 58.7, +12.1), còn car tăng 5.7 điểm. Theo thứ tự trong chuỗi thu2 → thu3 → thu4, mỗi bước đều tăng: lật ngang +2.7, dán người +3.6. Tuy vậy, thu1 với 200 synth và không augmentation vẫn có car cao nhất (67.4), nên bước tiếp theo hợp lý là ghép dán người và lật ngang với 200 synth.

Giới hạn của kết quả và hướng cải thiện

Một giới hạn quan trọng là cùng một tập 24 ảnh thật đang được sử dụng vừa để đánh giá vừa để lựa chọn cấu hình tốt nhất. Vì vậy, kết quả AP50 62.8 có thể lạc quan hơn so với khả năng tổng quát hóa trên những ảnh thực tế chưa từng xuất hiện trong quá trình thử nghiệm.

Ngoài ra, tập test chỉ có 38 box person, nên một số ít dự đoán đúng hoặc sai cũng có thể khiến AP50 của lớp này thay đổi đáng kể. Độ dao động giữa các lần huấn luyện cũng là yếu tố cần lưu ý. Trước khi sửa nhãn r019, tôi đã chạy hai cấu hình thu3 và thu4 và lần lượt đạt 62.0 và 65.8. Sau khi sửa nhãn và huấn luyện lại, kết quả tương ứng là 59.2 và 62.8. Trong khi đó, các cấu hình real_only, synth_only và thu1 giữ nguyên kết quả. Như vậy, cùng một cấu hình có thể chênh lệch khoảng 3 điểm AP50 giữa các lần chạy trên GPU. Mức dao động này tương đương với chênh lệch kết quả giữa thu1, thu3 và thu4, nên chưa đủ cơ sở để khẳng định thu4 luôn vượt trội trong mọi điều kiện.

Để có kết luận đáng tin cậy hơn, cần xây dựng một tập ảnh thật độc lập để đánh giá cuối cùng, đồng thời thực hiện nhiều lần huấn luyện với các seed khác nhau nhằm kiểm tra tính ổn định của kết quả. Bên cạnh đó, dữ liệu synth hiện mới được lựa chọn ngẫu nhiên, chưa thử nghiệm lọc theo điều kiện ngày/đêm, mưa hoặc sương mù. Đây là những hướng cải thiện có thể giúp thu hẹp Domain Gap và nâng cao khả năng phát hiện đối tượng trong môi trường thực tế.
