# Báo cáo Day 18



Mã số: 2A202603255



Link fork GitHub: https://github.com/dpthao1810/K5-L2L3-Lab-Day18--2A202603255-DoanThiPhuongThao-DomainGap-Augmentation



Nơi train và thiết bị (CPU/GPU): Google Colab, CPU và GPU.



## 1. Dữ liệu và rà nhãn



Em thực hiện rà soát 24 ảnh test thật và 30 ảnh train thật dựa trên nhãn được YOLO26x gán sẵn. Hai lớp đối tượng cần nhận diện là car và person. Trong quá trình rà nhãn, em kiểm tra các trường hợp model bỏ sót vật thể, gán thừa, box chưa sát đối tượng và các vật thể có kích thước quá nhỏ.



| Tập dữ liệu | Car | Person | Giữ nguyên | Chỉnh sửa | Thêm | Xóa |

|---|---:|---:|---:|---:|---:|---:|

| Test | 111 | 26 | 134 | 2 | 1 | 7 |

| Train | 142 | 14 | 150 | 3 | 3 | 24 |

| Tổng | 253 | 40 | 284 | 5 | 4 | 31 |



Một số trường hợp cụ thể:



- Ảnh `r011.jpg`: bổ sung box person cho người bị model bỏ sót.

- Ảnh `r020.jpg`: điều chỉnh bounding box car để bao phủ sát hơn phần vật thể nhìn thấy.

- Ảnh `r047.jpg`: loại bỏ hai box car không phù hợp ở phần dưới ảnh.

- Ảnh `r075.jpg`: điều chỉnh box car từ kích thước 14×11 pixel thành 21×11 pixel. Đây là trường hợp khó quyết định vì chiều cao nhỏ hơn 12 pixel nhưng vật thể vẫn có thể nhận diện rõ là ô tô. Do guideline sử dụng ngưỡng khoảng 12×12 pixel, em quyết định giữ lại nhãn này.



Sau khi rà soát, tổng số nhãn của hai tập dữ liệu là 293 box, gồm 253 car và 40 person. Tập test được sử dụng để đánh giá và so sánh cấu hình, không được đưa vào quá trình huấn luyện.



## 2. Baseline và domain gap



Domain gap (điểm AP50): 67.2



| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |

|---|---:|---:|---:|---:|

| real_only | 47.5 | 62.2 | 32.9 | 80.8 |

| synth_only | 28.3 | 37.3 | 19.3 | 95.5 |



Domain gap = 95.5 - 28.3 = 67.2 điểm AP50.



Kết quả cho thấy model chỉ được huấn luyện bằng 448 ảnh synthetic đạt AP50 rất cao trên ảnh mô phỏng nhưng hiệu suất giảm đáng kể khi đánh giá trên ảnh thật. Trong khi đó, model chỉ sử dụng 30 ảnh thật đạt AP50 thật cao hơn 19.2 điểm so với synth_only.



Nguyên nhân có thể đến từ sự khác biệt về ánh sáng, màu sắc, kết cấu vật thể, mức độ che khuất và độ phức tạp của môi trường giao thông. Ảnh thật chứa nhiều chi tiết nền và điều kiện quan sát không đồng nhất, khiến model học từ dữ liệu mô phỏng khó tổng quát hóa.



Ví dụ, trong ảnh `r011.jpg`, model synth_only không phát hiện được các đối tượng person đã có trong nhãn chuẩn. Các đối tượng này có kích thước nhỏ và nằm trong khu vực có nhiều chi tiết nền, gây khó khăn cho quá trình nhận diện.



Ngoài ra, AP50 của lớp person thấp hơn lớp car ở cả hai baseline. Điều này có thể liên quan đến số lượng nhãn person ít hơn, kích thước vật thể nhỏ và mức độ che khuất cao hơn.



## 3. Quá trình thử nghiệm



Tất cả các thử nghiệm đều sử dụng YOLO26n với 400 iterations, imgsz bằng 480, freeze bằng 10 và seed mặc định bằng 0 nhằm duy trì điều kiện so sánh tương đối nhất quán.



### Thử nghiệm 1: thu1 – Trộn ảnh thật với 200 ảnh synthetic



- Giả thuyết: Bổ sung dữ liệu synthetic giúp tăng sự đa dạng của dữ liệu huấn luyện và cải thiện khả năng nhận diện trên ảnh thật.

- Thay đổi: Trộn 30 ảnh thật với 200 ảnh synthetic, không bổ sung augmentation.

- Kết quả: AP50 thật đạt 51.4, tăng 3.9 điểm so với real_only.

- Nhận xét: Cả hai lớp đều được cải thiện, trong đó car tăng từ 62.2 lên 68.5 và person tăng từ 32.9 lên 34.3.

- Quyết định: Tiếp tục giảm số lượng ảnh synthetic để kiểm tra ảnh hưởng của tỷ lệ trộn dữ liệu.



### Thử nghiệm 2: thu2 – Giảm số lượng ảnh synthetic



- Giả thuyết: Giảm số lượng synthetic có thể tăng tỷ trọng ảnh thật và hạn chế ảnh hưởng tiêu cực của domain gap.

- Thay đổi: Giảm từ 200 xuống 100 ảnh synthetic, giữ nguyên 30 ảnh thật và các thông số huấn luyện.

- Kết quả: AP50 thật đạt 47.8, giảm 3.6 điểm so với thu1 nhưng vẫn cao hơn real_only 0.3 điểm.

- Nhận xét: Giảm số lượng ảnh mô phỏng chưa mang lại hiệu quả như kỳ vọng. Trong các cấu hình đã thử, 200 ảnh synthetic mang lại kết quả tốt hơn 100 ảnh.

- Quyết định: Giữ tỷ lệ 30 ảnh thật và 100 ảnh synthetic để thử nghiệm augmentation đơn giản.



### Thử nghiệm 3: thu3 – Augmentation đơn giản



- Giả thuyết: Lật ngang ảnh giúp model tiếp xúc với nhiều vị trí và hướng xuất hiện khác nhau của vật thể.

- Thay đổi: Bổ sung fliplr = 0.5 vào cấu hình thu2.

- Kết quả: AP50 thật đạt 49.8, tăng 2.0 điểm so với thu2.

- Nhận xét: AP50 car tăng từ 63.0 lên 67.3, trong khi AP50 person giảm nhẹ từ 32.6 xuống 32.4. Lật ngang có tác động tích cực đến AP50 chung nhưng hiệu quả không đồng đều giữa hai lớp.

- Quyết định: Tiếp tục thử nghiệm augmentation nâng cao để giảm sự khác biệt về phong cách hình ảnh.



### Thử nghiệm 4: thu4 – Augmentation nâng cao FDA



- Giả thuyết: Điều chỉnh phong cách ảnh synthetic dựa trên ảnh train thật có thể giúp thu hẹp domain gap.

- Thay đổi: Giữ cấu hình thu3 và bổ sung FDA cho 100 ảnh synthetic, tạo thêm 100 ảnh đã biến đổi. Tổng dữ liệu huấn luyện gồm 230 ảnh.

- Kết quả: AP50 thật đạt 48.8, giảm 1.0 điểm so với thu3. Precision tăng từ 74.2 lên 76.6, trong khi Recall giữ nguyên ở mức 52.6.

- Nhận xét: FDA chưa cải thiện AP50 thật trong cấu hình này. AP50 synthetic đạt 100.0 nhưng hiệu quả trên ảnh thật vẫn thấp hơn thu1 và thu3.

- Quyết định: Không lựa chọn thu4 làm cấu hình cuối cùng vì mục tiêu chính là cải thiện khả năng nhận diện trên ảnh thật.



### Cách chọn lọc dữ liệu synthetic



Nguồn dữ liệu mô phỏng ban đầu gồm 448 ảnh. Em sử dụng tham số synth.count để lấy các tập con gồm 200 hoặc 100 ảnh với seed mặc định bằng 0. Không bổ sung điều kiện lọc riêng theo thời tiết, số lượng đối tượng hoặc danh sách loại bỏ ảnh, nhằm tập trung đánh giá tác động của số lượng dữ liệu và augmentation.



Các ảnh minh họa quá trình huấn luyện được lưu tại `results/thu1_batch.jpg`, `results/thu2_batch.jpg`, `results/thu3_batch.jpg` và `results/thu4_batch.jpg`. Ảnh `results/thu4_augmented.jpg` thể hiện kết quả biến đổi FDA. Lật ngang cần biến đổi vị trí box tương ứng với vật thể, trong khi FDA chủ yếu thay đổi đặc điểm màu sắc và phong cách mà không chủ động thay đổi vị trí hình học của box. Cần kiểm tra trực quan các ảnh minh họa để bảo đảm vật thể vẫn nhận diện được và nhãn còn phù hợp sau biến đổi.



## 4. Kết quả và kết luận



| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |

|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

| real_only | 30+0+0 | 400 | 480 | 10 | 47.5 | 62.2 | 32.9 | 54.7 | 73.5 | 80.8 |

| synth_only | 0+448+0 | 400 | 480 | 10 | 28.3 | 37.3 | 19.3 | 24.1 | 78.6 | 95.5 |

| thu1 | 30+200+0 | 400 | 480 | 10 | 51.4 | 68.5 | 34.3 | 49.6 | 78.2 | 99.6 |

| thu3 | 30+100+0 | 400 | 480 | 10 | 49.8 | 67.3 | 32.4 | 52.6 | 74.2 | 99.8 |

| thu4 | 30+100+100 | 400 | 480 | 10 | 48.8 | 64.6 | 32.9 | 52.6 | 76.6 | 100.0 |

| thu2 | 30+100+0 | 400 | 480 | 10 | 47.8 | 63.0 | 32.6 | 54.0 | 71.2 | 99.8 |



Cấu hình được chọn: thu1.



Chênh lệch AP50 so với real_only: +3.9 điểm.



Sau sáu lượt huấn luyện, thu1 là cấu hình đạt AP50 cao nhất trên tập ảnh thật với 51.4 điểm, tương đương mức cải thiện tương đối khoảng 8.2% so với baseline real_only.



Kết quả cho thấy dữ liệu synthetic có thể hỗ trợ cải thiện model khi được kết hợp với dữ liệu thật theo tỷ lệ phù hợp. Tuy nhiên, chỉ sử dụng synthetic hoặc áp dụng augmentation phức tạp không đảm bảo model sẽ hoạt động tốt hơn trên ảnh thật.



Mặc dù thu1 đạt AP50 cao nhất, Recall chỉ đạt 49.6%, thấp hơn real_only là 54.7%. Vì vậy, model vẫn còn hạn chế về khả năng phát hiện đầy đủ vật thể. Đối với các ứng dụng giao thông, cần đặc biệt quan tâm đến những trường hợp bỏ sót người đi bộ.



Một hạn chế của bài thực nghiệm là cả sáu cấu hình đều được so sánh trên cùng 24 ảnh thật. Việc lựa chọn cấu hình tốt nhất trên tập dữ liệu nhỏ này có thể dẫn đến thiên lệch lựa chọn và chưa phản ánh đầy đủ khả năng tổng quát hóa trong thực tế. Ngoài ra, mỗi cấu hình mới chỉ được đánh giá với một seed và thu4 làm thay đổi cả phong cách lẫn số lượng ảnh train, nên chưa thể tách biệt hoàn toàn tác động riêng của FDA.



Trong tương lai, em đề xuất tăng số lượng ảnh thật, bổ sung dữ liệu người đi bộ, chọn lọc synthetic theo điều kiện giao thông, thử nghiệm nhiều seed và đánh giá trên một tập ảnh thật độc lập để kiểm chứng kết quả.

