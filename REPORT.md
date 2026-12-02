# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính.

Mã số: 2A202603337
Link fork GitHub: https://github.com/kminhphu/K5-L2-DAY18-KhuuMinhPhu-2A202603337-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU Tesla T4)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả thống kê từ lệnh `python scripts/lab.py labels` trên hai tập ảnh thật sau khi rà soát thủ công từng ảnh:
- Tập `test_real` (24 ảnh): còn **105 `car`, 22 `person`** — so với nhãn gán sẵn: **giữ nguyên 126, chỉnh 0, thêm 1, xóa 17**.
- Tập `real_train` (30 ảnh): còn **135 `car`, 11 `person`** — so với nhãn gán sẵn: **giữ nguyên 143, chỉnh 2, thêm 1, xóa 32**.

Các lỗi điển hình của nhãn sơ bộ do YOLO26x tạo ra gồm:
- **Gán nhầm người đi xe đạp thành `person`:** Đã xóa các khung `person` của người đang đạp xe ở `r011.jpg`, `r014.jpg`, `r018.jpg`, `r025.jpg`, `r027.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg` và `r034.jpg` theo đúng quy tắc chỉ gán người đi bộ hoặc đứng.
- **Gán nhầm vật thể nền và gán trùng khung:** Ở tập train, mô hình đánh nhầm hàng rào thành `car` trong `r067.jpg` và bụi cây ven đường thành `car` trong `r077.jpg` (đã xóa). Ở `r075.jpg`, một chiếc xe bị gán chồng thành 2 box nên đã xóa box thừa và chỉnh lại kích thước 2 khung `car`; ở `r058.jpg` đã chỉnh lại khung `person` cho ôm sát phần nhìn thấy.
- **Bỏ sót vật nhỏ:** Đã vẽ thêm 1 box `person` bị sót trong `r011.jpg` (ở `r030.jpg` cũng có thử vẽ thêm một xe rất xa nhưng diện tích nhỏ hơn ngưỡng 12×12 pixel nên công cụ tự lọc bỏ).

**Trường hợp khó quyết định:** Ở `r024.jpg` (khung `car` nằm trong vùng bóng râm rất tối) và `r056.jpg` (khung `car` ở xa bị mờ, khó tách ranh giới với nền), sau khi phóng to đối chiếu vị trí trên làn đường thì vẫn nhận ra hình khối ô tô nên tôi quyết định giữ lại nhãn ở cả hai ảnh.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.0 | 60.3 | 23.7 | 84.9 |
| synth_only | 31.0 | 39.1 | 22.9 | 95.5 |

Mô hình `synth_only` đạt AP50 tới `95.5` trên `test_synth` nhưng rơi xuống `31.0` trên `test_real` (chênh lệch domain gap là `64.5` điểm AP50, Recall trên ảnh thật chỉ đạt `26.0%`). Đối chiếu `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót toàn bộ các xe và người đi bộ trên đường (chỉ toàn khung đỏ, không có khung xanh hay khung dự đoán vàng nào đạt ngưỡng tin cậy). Ở ảnh `r020.jpg`, mô hình chỉ phát hiện trúng 3 vật thể gần và rõ (2 `car` và 1 `person`, khung xanh trùng khung vàng), trong khi toàn bộ hàng xe nối đuôi nhau ở xa và hai bên lề đều bị bỏ sót (khung đỏ).

Nguyên nhân chính đến từ sự khác biệt miền hiển thị giữa hai nguồn dữ liệu: ảnh đường phố thật có độ sắc nét quang học của camera thực, chi tiết kết cấu mặt đường, tán cây, bóng râm phức tạp và nhiều xe nhỏ che khuất nhau ở xa; ngược lại, ảnh mô phỏng CARLA trông nhẵn bóng mang màu sắc hoạt hình/đồ họa 3D, vật thể `person` thường ở gần với kích thước lớn hơn nhiều so với người đi bộ nhỏ trên vỉa hè ảnh thật, đồng thời một nửa tập `synth` là cảnh ban đêm, mưa hoặc sương mù không xuất hiện trong tập ảnh thật ban ngày.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi thực hiện 5 lượt thử nghiệm nối tiếp nhau, mỗi bước kiểm tra một giả thuyết cụ thể trước khi kết hợp:

- **`thu1` (Trộn thô 200 ảnh mô phỏng):**
  - *Giả thuyết & thay đổi:* Tập `real_train` chỉ có 30 ảnh (với vỏn vẹn 11 box `person` khiến `real_only` chỉ đạt `23.7` ở lớp `person`), nên trộn thêm `synth.count = 200` ảnh CARLA ngẫu nhiên (`real = 1`, không lọc, không augmentation) sẽ bổ sung mẫu vật thể cho cả hai lớp.
  - *Kết quả & quyết định:* AP50 thật tăng từ `42.0` lên **`52.9`** (`car` tăng `60.3 → 69.6`, `person` tăng `23.7 → 36.2`). Tuy nhiên 200 ảnh ngẫu nhiên chứa nhiều ảnh đêm/sương mù và chiếm tỉ trọng áp đảo so với 30 ảnh thật, nên lượt sau thử lọc điều kiện thời tiết và giảm số lượng synth.

- **`thu2` (Lọc điều kiện ban ngày không sương mù và giảm còn 100 ảnh synth):**
  - *Giả thuyết & thay đổi:* Dựa trên `data/synth.csv` (có 224/448 ảnh `night=1`), đặt bộ lọc `night = 0, fog = 0` để chỉ giữ cảnh ban ngày không sương mù giống bối cảnh ảnh thật và giảm `synth.count` từ `200` xuống `100` (`real = 1`).
  - *Kết quả & quyết định:* AP50 thật đạt **`46.5`** (`car = 63.9`, `person = 29.1`), vẫn cao hơn `real_only` (`+4.5`) nhưng thấp hơn `thu1` do chưa có augmentation nên giảm nửa số ảnh làm giảm độ đa dạng mẫu. Giữ cố định tập dữ liệu đã lọc sạch của `thu2` (30 thật + 100 synth ban ngày) làm nền để đo tác động riêng của augmentation.

- **`thu3` (Chỉ bật Augmentation đơn giản lúc train):**
  - *Giả thuyết & thay đổi:* Giữ nguyên dữ liệu `thu2`, bật nhóm biến đổi đơn giản `fliplr = 0.5`, `hsv_h = 0.015`, `hsv_s = 0.4`, `hsv_v = 0.3`, `translate = 0.1`, `scale = 0.5` nhằm đa dạng hóa màu sắc/ánh sáng, hướng nhìn và co giãn kích thước vật thể CARLA về gần kích thước vật nhỏ trên ảnh thật.
  - *Kết quả & quyết định:* AP50 thật tăng vọt `+9.7` điểm so với `thu2`, từ `46.5` lên **`56.2`** (`car = 70.7`, `person` nhảy vọt từ `29.1` lên `41.6`, Recall tăng lên `57.5%`). Giữ bộ tham số này và thử thêm augmentation ghép ảnh nâng cao ở lượt kế tiếp.

- **`thu4` (Thêm Augmentation nâng cao `mosaic`):**
  - *Giả thuyết & thay đổi:* Từ cấu hình `thu3`, bật thêm `mosaic = 0.8` để ghép 4 ảnh (trộn cả nền thật lẫn mô phỏng trong cùng một khung hình) và thu nhỏ tỉ lệ vật thể xuống một nửa, giúp học tốt hơn các vật thể `person` và `car` cỡ nhỏ.
  - *Kết quả & quyết định:* AP50 thật đạt mức cao nhất **`57.1`** (`+15.1` điểm so với `real_only`), trong đó lớp khó nhất là `person` tăng tiếp từ `41.6` lên **`46.7`** và Precision cải thiện từ `73.0%` lên `76.8%`. Tiếp tục thử kết hợp thêm offline style transfer và dán vật thể ở `thu5` để xem có vượt tiếp được `thu4` không.

- **`thu5` (Kết hợp Offline FDA + dán vật thể + lọc nắng ráo + tăng `real=4`, `imgsz=640`):**
  - *Giả thuyết & thay đổi:* Lặp 4 lần ảnh thật (`120` ảnh), lọc `60` ảnh synth nắng ráo (`night=0, rain=0, fog=0`), tạo 60 bản sao offline (`copies=1, apply_to="synth"`) đổi màu `style="fda"` theo ảnh train thật kèm `paste_person=2, paste_car=1, blur=0.8`, tăng `imgsz=640` và `iterations=600`.
  - *Kết quả & quyết định:* Lớp `car` vọt lên đỉnh **`78.5`**, Recall đạt `63.8%` và Precision đạt `83.5%` (cao nhất toàn bộ các lượt), nhưng `person` giảm xuống `33.9` khiến AP50 chung dừng ở **`56.2`** (thấp hơn `thu4` 0.9 điểm). Vì vậy quyết định chọn **`thu4`** làm cấu hình tốt nhất.

**Nhận xét ảnh và nhãn sau biến đổi:**
- Ở `results/thu3_batch.jpg` và `results/thu4_batch.jpg` (ví dụ ô ghép `r046.jpg` và `r059.jpg`), sau khi đổi màu HSV, thu phóng và ghép Mosaic 4 góc, các vật thể `car` và `person` vẫn nhận diện rõ ràng bằng mắt và khung nhãn bám khớp vật thể; chỉ có một vài trường hợp nằm sát rìa cắt ghép như ô `val-s-03-0002.jpg` trong `results/thu4_batch.jpg` có khung một người đi bộ ở cạnh dưới bị cắt bớt ở mép ảnh nhưng phần thân trên vẫn nhìn rõ.
- Ngược lại, khi soát `results/thu5_augmented.jpg` (cột phải), phép đổi biên độ tần số thấp `FDA` tạo ra quầng nhiễu màu loang lổ bất thường trên mặt đường và thân xe buýt, đồng thời các mẫu `person`/`car` cắt từ simulator dán đè lên nền (như xe con màu đỏ/đen dán trước hông xe buýt CARLA) lộ rõ đường viền cắt ghép và thiếu bóng đổ tự nhiên, giải thích vì sao `thu5` bị giảm AP50 lớp `person` so với `thu4`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.0 | 60.3 | 23.7 | 49.6 | 71.6 | 84.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.0 | 39.1 | 22.9 | 26.0 | 78.6 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 57.1 | 67.4 | 46.7 | 57.5 | 76.8 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.2 | 70.7 | 41.6 | 57.5 | 73.0 | 100.0 |
| thu5 | 120+60+60 | 600 | 640 | 10 | 56.2 | 78.5 | 33.9 | 63.8 | 83.5 | 99.9 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.9 | 69.6 | 36.2 | 50.4 | 80.0 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 46.5 | 63.9 | 29.1 | 51.2 | 73.9 | 99.8 |

- **Cấu hình đã chọn:** Chọn **`thu4`** (`experiments/thu4.json`: trộn 30 ảnh thật với 100 ảnh synthetic ban ngày không sương mù `night=0, fog=0`, kết hợp augmentation đơn giản `fliplr, hsv, translate, scale` và augmentation nâng cao `mosaic=0.8`).
- **Mức cải thiện so với baseline:** `thu4` đạt AP50 trên tập ảnh thật là **`57.1`**, tăng **`+15.1` điểm AP50** so với `real_only` (`42.0`), trong đó lớp `car` tăng `+7.1` điểm (`60.3 → 67.4`) và đặc biệt lớp thiếu dữ liệu `person` tăng gần gấp đôi (`+23.0` điểm, từ `23.7 → 46.7`), đồng thời vẫn giữ độ chính xác rất cao trên miền mô phỏng (`99.8`).
- **Giới hạn của bằng chứng thực nghiệm:** Tập `test_real` chỉ gồm 24 ảnh (105 `car` và đặc biệt chỉ có 22 `person`) và được dùng lặp đi lặp lại sau mỗi lượt để ra quyết định giữ hay bỏ siêu tham số. Cỡ mẫu nhỏ (nhất là lớp `person` chỉ cần đúng/sai thêm 1–2 khung là AP50 đã dao động vài điểm) kết hợp với việc so sánh nhiều cấu hình trên cùng một tập đánh giá dễ dẫn đến phương sai ước lượng lớn và nguy cơ khớp quá mức (selection overfitting) vào đúng 24 khung cảnh này; do đó mức tăng `+15.1` điểm cần được kiểm chứng độc lập trên tập chấm riêng chưa từng nhìn thấy và qua nhiều `seed` khác nhau.
