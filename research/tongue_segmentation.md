# Segment ảnh lưỡi: Báo cáo nghiên cứu

| Cập nhật | Giai đoạn | Mức độ kết quả |
|---|---|---|
| 26/11/2026 (code và số liệu mới nhất: 11/11/2026) | Đã chọn research gap, chuẩn bị làm thí nghiệm chính | **Sơ bộ**, chưa dùng để công bố |

---

## Mục lục

| Phần | Mục | Đọc khi |
|---|---|---|
| **A. Tổng quan** | [1. Tóm tắt đề tài](#1-tóm-tắt-đề-tài) · [2. Bài toán và thuật ngữ](#2-bài-toán-và-thuật-ngữ) · [3. Research gap](#3-research-gap) | Ngày đầu tiên |
| **B. Nền tảng** | [4. Literature](#4-literature) · [5. Dữ liệu](#5-dữ-liệu) | Trước khi đụng vào code |
| **C. Hiện trạng** | [6. Kết quả đã có](#6-kết-quả-đã-có) | Trước khi trích bất kỳ con số nào |
| **D. Thực hành** | [7. Cài đặt và chạy](#7-cài-đặt-và-chạy) · [8. Quy tắc làm việc](#8-quy-tắc-làm-việc) | Khi bắt đầu chạy thí nghiệm |
| **E. Kế hoạch** | [9. Việc tiếp theo](#9-việc-tiếp-theo) · [10. Tài liệu liên quan](#10-tài-liệu-liên-quan) |  

---

# A. Tổng quan

## 1. Tóm tắt đề tài

> **Nhiệm vụ gvhd giao:** tập trung vào các model dùng cho bước segment của các giải pháp phân tích lưỡi tiêu biểu; tìm và chọn research gap để giải quyết.

> **Hướng đã chọn:** đánh giá và cải thiện độ bền của segment lưỡi khi đổi nguồn ảnh, và đo ảnh hưởng của lỗi segment lên nhận dạng dấu hiệu lưỡi. Sau buổi báo cáo, gvhd đánh giá hướng này tốt.

![Bức tranh tổng thể: ảnh chụp, bước segment, phân tích dấu hiệu và ba tầng công việc](figures/01_overview.png)

**Tên đề tài tạm**

- *Robustness of Tongue Segmentation Across Capture Sources: A Multi-Dataset Benchmark and Its Impact on Tongue Sign Recognition*
- Độ bền của phân đoạn ảnh lưỡi khi đổi nguồn dữ liệu: benchmark đa tập dữ liệu và ảnh hưởng đến nhận dạng dấu hiệu lưỡi

### Tiến độ

| Hạng mục | Trạng thái |
|---|---|
| Khảo sát literature | Xong bước đầu (5 paper đọc full text) |
| Audit 3 bộ dữ liệu có mask, split cố định | Xong |
| Baseline cross-dataset và đo dao động giữa các lần chạy | Xong, quy mô nhỏ |
| Pilot phương pháp thích nghi (G6) | Xong 1 lần chạy, **cần xác nhận** |
| Benchmark nhiều model | Chưa làm |
| Phân tích nguyên nhân mức tụt | Chưa làm |
| Thí nghiệm nhận dạng dấu hiệu lưỡi | Chưa làm |

### Ba điều dễ sai nhất

| # | Sai lầm | Cách tránh |
|---|---|---|
| 1 | Tin vào con số từ **một lần chạy** | Chạy nhiều seed ([mục 6.2](#62-dao-động-giữa-các-lần-chạy)) |
| 2 | Quên **ảnh trùng** trong SM-Tongue | Dùng split có sẵn ([mục 5](#5-dữ-liệu)) |
| 3 | Coi mask Tongue-Expert **chắc chắn là người vẽ** | Báo cáo kết quả có và không có bộ này |

## 2. Bài toán và thuật ngữ

### Vấn đề

- Model học trên một nguồn ảnh thì tốt trên nguồn đó, nhưng **tụt khi gặp nguồn khác** (thiết bị, ánh sáng, nền, khung hình, cách vẽ mask).
- Trong cùng nguồn, các model đều đạt Dice khoảng trên 0,95 nên **khó phân biệt**.
- Câu hỏi còn mở: **khi đổi nguồn thì sao?**

### Câu hỏi nghiên cứu

| Mã | Câu hỏi |
|---|---|
| **Q1** | Khi đổi nguồn ảnh, các model tiêu biểu tụt bao nhiêu, và thứ hạng thay đổi ra sao? |
| **Q2** | Yếu tố nào giải thích phần lớn mức tụt (khung hình, màu và ánh sáng, nền, nguồn mask)? |
| **Q3** | Lỗi segment làm sai nhận dạng dấu răng và nứt tới mức nào? |
| **Q4** | Có thể thu hẹp mức tụt mà không cần vẽ thêm mask không? |

### Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **Mask** | Ảnh đánh dấu pixel nào là lưỡi |
| **Dice / IoU** | Độ khớp giữa mask dự đoán và mask thật: 0 là sai hoàn toàn, 1 là khớp hoàn toàn |
| **Cùng miền / khác miền** | Ảnh test thuộc cùng bộ dữ liệu với ảnh train, hay thuộc bộ khác |
| **Mức tụt** | Dice cùng miền trừ Dice khác miền |
| **Seed** | Số cố định các lựa chọn ngẫu nhiên khi huấn luyện |
| **SAM** | Segment Anything Model của Meta; cần gợi ý (hộp hoặc điểm) để biết cắt vật nào |
| **Pseudo-label** (nhãn tạm) | Mask do model sinh ra, không phải người vẽ |
| **Pilot** | Thí nghiệm thử nhỏ để quyết định có nên đầu tư hay không |

## 3. Research gap

Ba tầng công việc (sơ đồ ở [mục 1](#1-tóm-tắt-đề-tài)):

| Tầng | Gap | Trả lời |
|---|---|---|
| 3 · Phương pháp | G6 (dự phòng G7) | Q4 |
| 2 · Phân tích | G3, G4/G9 | Q2, Q3 |
| 1 · Nền | G1, G2 | Q1 |

Mỗi tầng tạo ra kết quả dùng được độc lập. Nếu tầng trên thất bại, tầng dưới vẫn đứng.

### Bảng mã gap

| Mã | Nội dung | Quyết định |
|---|---|---|
| **G1** | So sánh model trên nhiều nguồn (train nguồn này, test nguồn khác) | **Chọn** · Tầng 1 |
| **G2** | Thứ hạng model đảo lộn giữa các nguồn; cần protocol thống nhất | **Chọn** · Tầng 1 |
| **G3** | Ảnh hưởng của nguồn mask (người vẽ hay SAM sinh) | **Chọn** · Tầng 2 (yếu tố phân tích) |
| **G4/G9** | Lỗi segment ảnh hưởng nhận dạng dấu hiệu (G9 là bản cụ thể của G4) | **Chọn** · Tầng 2 |
| **G6** | Thích nghi nguồn mới không cần mask, bằng nhãn tạm do SAM sinh | **Chọn** · Tầng 3 (pilot đạt, cần xác nhận) |
| G7 | Ước lượng mask nào đáng tin khi không có nhãn thật | Dự phòng cho G6 |
| G8 | Học với nhãn nhiễu ở vùng biên (môi, răng) | Không ưu tiên |
| G5 | Model nhẹ cho mobile hoặc không cần prompt | Bỏ: hướng đã đông |
| G10 | Độ bền của nhận dạng dấu hiệu khi đổi thiết bị | Bỏ: cần ảnh điện thoại có nhãn dấu hiệu (ví dụ TongueDx), team quyết định không dùng |

---

# B. Nền tảng

## 4. Literature

> **Lưu ý:** số liệu được trích bằng công cụ đọc web. **Phải đối chiếu lại trên bản gốc** trước khi đưa vào bài.

### 4.1 Năm nhóm model ở bước segment

| Nhóm | Đại diện | Nhận xét |
|---|---|---|
| CNN encoder-decoder | U-Net, DeepLabV3/V3+ | Baseline phổ biến nhất |
| Transformer | SegFormer, Swin | Thường dùng để so sánh |
| SAM-based | TongueSAM, Tongue-LiteSAM, MEAT-SAM, Memory-SAM, SATM, TonguExpert (Grounding DINO + SAM) | Đang tăng nhanh |
| Phát hiện rồi segment | YOLO → U-Net, YOLO → MobileSAM | Phổ biến trong hệ thống ứng dụng |
| Model nhẹ / distillation | TOM, Tongue-LiteSAM, MEAT-SAM | Đã đông |

### 4.2 Paper đã đọc full text

| Paper | Thiết lập | Điểm cần nhớ |
|---|---|---|
| [**GA-TongueNet**](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2025.1617647/full) (2025) | Train BioHit, test thêm 100 ảnh web | Trên 8 model: Dice cùng miền 0,948–0,991, khác miền 0,817–0,955. Swin hạng 3 → 7, TongueSAM 8 → 3. RTC_TongueNet có số liệu mâu thuẫn (Dice thấp hơn IoU) nên team loại khỏi so sánh |
| [**TongueSAM**](https://arxiv.org/abs/2308.06444) (2023) | Train 1 nguồn (3.192 ảnh), test zero-shot | mIoU 96,24% (BioHit), 95,23% (1.000 ảnh web). Thứ hạng baseline đổi giữa hai tập. Tác giả chọn model trên tập test |
| [**Memory-SAM**](https://arxiv.org/abs/2510.15849) (2025) | SAM2 + truy xuất ảnh mẫu | Đo chéo BioHit ↔ SM-Tongue: U-Net train BioHit đạt mIoU 0,585 trên SM; chiều ngược 0,910. Abstract và full text không khớp ở một số số liệu |
| [**TOM**](https://arxiv.org/abs/2508.14932) (2025) | Multi-teacher distillation | Gộp 4 nguồn rồi chia ngẫu nhiên 80/10/10, nên không đo chéo nguồn. Có Hausdorff distance. Có cặp Dice/mIoU không nhất quán |
| [**Dr. Tongue**](https://arxiv.org/abs/2501.03053) (AAAI 2025) | Nhận dạng 8 dấu hiệu lưỡi | MobileSAM segment tự động, không có metric segment. Ablation: thêm bước segment F1 69,94 → 69,80. Không đánh giá chéo thiết bị. Dataset TongueDx phải điền form xin |

<details>
<summary><b>Paper chưa đọc full text</b></summary>

- Tongue-LiteSAM, MEAT-SAM (IEEE Access)
- [SSC-Net](https://journals.sagepub.com/doi/10.1177/20552076251343696)
- [TonguExpert](https://pmc.ncbi.nlm.nih.gov/articles/PMC12209108/)
- SATM, RTC_TongueNet

</details>

### 4.3 Điểm mới của đề tài

| | Nội dung |
|---|---|
| **Đã có người làm** | Đo chéo nguồn ở quy mô nhỏ (GA-TongueNet, TongueSAM, Memory-SAM) |
| **Team nhắm tới** | 3 nguồn, nhiều kiến trúc, nhiều seed, cùng protocol, phân tích nguyên nhân, ảnh hưởng lên dấu hiệu |
| **Mức chắc chắn** | Team **chưa thấy** paper nào làm đủ các phần này, nhưng tìm kiếm còn hạn chế |
| **Về G6** | Kỹ thuật đã có trong ảnh y tế ([SRPL-SFDA](https://arxiv.org/pdf/2506.09403), [SeCo](https://arxiv.org/pdf/2312.06331)); độ mới ở mức thấp đến trung bình |

## 5. Dữ liệu

### 5.1 Năm bộ được giao

| Bộ | File | Số lượng | Nhãn | Dùng cho segment |
|---|---|---|---|---|
| **BioHit** | `BioHit_Tongue.zip` | 300 | Mask PNG | Có |
| **Tongue-Expert** | `Tongue-Expert.zip` | 5.992 cặp (README ghi 5.993) | Mask JPEG, phenotype | Có |
| **SM-Tongue** | `SM-Tongue.gz` | 2.155 | Mask PNG | Có |
| TMC-Tongue | `TMC-Tongue.zip` | khoảng 6.700 | Box, 20 lớp | Không |
| Roboflow | `Tongue.v1i.multiclass.zip` | khoảng 9.900 | Phân loại | Không |

### 5.2 So sánh ba bộ có mask

| Đặc điểm | BioHit | Tongue-Expert | SM-Tongue |
|---|---|---|---|
| Kích thước ảnh | 768×576 | Thay đổi (~550–720 px) | 512×512 |
| Điều kiện chụp | Lab, nền khăn giấy | Crop sát lưỡi | Điện thoại, ngoài thực tế |
| Lưỡi chiếm ảnh (median) | 22% | 56% | 20% |

### 5.3 Split cố định

Nằm ở `research/splits/` (seed 0, tỷ lệ 70/10/20).

| Bộ | Train | Val | Test | Tổng |
|---|---|---|---|---|
| BioHit | 210 | 30 | 60 | 300 |
| Tongue-Expert | 4.194 | 599 | 1.199 | 5.992 |
| SM-Tongue | 1.430 | 205 | 409 | 2.044 |

### 5.4 Cảnh báo bắt buộc đọc

| Vấn đề | Chi tiết | Việc phải làm |
|---|---|---|
| **Ảnh trùng** | SM-Tongue có 111 cặp trùng hệt cả ảnh lẫn mask | Split của team đã bỏ một bản mỗi cặp. Không tự chia lại mà bỏ bước này |
| **Mask JPEG** | Mask Tongue-Expert có nhiễu nén | Binarize ở ngưỡng 127 |
| **Nguồn gốc mask** | TonguExpert mô tả dùng Grounding DINO + SAM; **chưa xác minh** mask công bố. Hai phép thử của team không phân biệt được | Báo cáo kết quả có và không có bộ này |
| **Chuẩn annotation** | Ba bộ trông nhất quán (chỉ thân lưỡi), mới xem 12 ảnh mỗi bộ | Kiểm tra thêm |
| **Quyền sử dụng** | Mới ghi nhận giấy phép của Roboflow (CC BY 4.0) | Kiểm tra giấy phép các bộ còn lại |
| **Riêng tư** | Ảnh có khuôn mặt, kể cả trẻ em (SM-Tongue) | **Không chia sẻ lại, không đưa lên nơi công khai** |

### 5.5 Nhãn dấu hiệu lưỡi

Nguồn: Tongue-Expert, `Phenotypes/L1_Labels_Manual.txt` (1.747 dòng nhãn thủ công). File `L2_Labels_Predict.txt` là nhãn do model dự đoán, **không dùng làm ground truth**.

| Nhãn | Tên cột | Số ảnh khác `NA` | Phân bố lớp |
|---|---|---|---|
| Màu rêu | `labels_tai` | 378 | light_yellow 162 · white 112 · yellow 104 |
| Màu thân | `labels_zhi` | 339 | dark 140 · regular 108 · light 91 |
| Nứt | `labels_fissure` | 572 | light 306 · severe 266 |
| Dấu răng | `labels_tooth_mk` | 656 | light 430 · severe 226 |

> **Chưa rõ:** `NA` nghĩa là "không có dấu hiệu" hay "chưa gán nhãn". Phải xác nhận trước khi làm G9.

---

# C. Hiện trạng

## 6. Kết quả đã có

### Bức tranh chung

| Thí nghiệm | Kết luận ngắn | Độ tin cậy |
|---|---|---|
| 6.1 Baseline 3×3 | Hiệu năng tụt khi đổi miền | Thấp: 1 lần chạy |
| 6.2 Dao động giữa các lần chạy | Khác miền dao động mạnh | Vừa: 6 lần chạy |
| 6.3 Pilot G6 | Nhãn tạm SAM giúp thu hẹp mức tụt | Thấp: 1 lần chạy, 1 cặp miền |

### 6.1 Baseline cross-dataset

Thiết lập: U-Net train từ đầu, 210 ảnh train mỗi nguồn, **1 lần chạy**. Giá trị là Dice.

![Ma trận Dice train trên một nguồn, test trên ba nguồn](figures/03_cross_dataset.png)

| Train ↓ \ Test → | BioHit | Tongue-Expert | SM-Tongue |
|---|---|---|---|
| **BioHit** | **0,967** | 0,833 | 0,580 |
| **Tongue-Expert** | 0,841 | **0,985** | 0,681 |
| **SM-Tongue** | 0,784 | 0,752 | **0,934** |

> Bảng này chỉ cho thấy **hiện tượng**. Không dùng từng ô làm con số chính xác (xem 6.2).

### 6.2 Dao động giữa các lần chạy

Thiết lập: train trên BioHit, 5 seed khác nhau.

![Dice của từng lần chạy trên ba tập test](figures/04_seed_variance.png)

| Test trên | Dice trung bình | Độ lệch chuẩn | Khoảng |
|---|---|---|---|
| BioHit (cùng miền) | 0,965 | 0,0007 | 0,964–0,966 |
| Tongue-Expert | 0,902 | 0,016 | 0,878–0,921 |
| SM-Tongue | 0,735 | **0,064** | 0,638–0,814 |

**Rút ra:** mọi so sánh phải chạy nhiều seed.

<details>
<summary><b>Chi tiết và điểm chưa giải thích được</b></summary>

- Cùng seed 0 chạy hai lần vẫn chênh 0,185 trên SM-Tongue. Giả thuyết: GPU không tất định, và việc chọn epoch bằng 30 ảnh val. **Chưa kiểm chứng.**
- Lấy epoch cuối thay cho epoch tốt nhất: độ lệch chuẩn trên SM-Tongue còn 0,022, nhưng có lần Dice trên BioHit tụt còn 0,835.
- Ô BioHit → Tongue-Expert ở bảng 6.1 (0,833) thấp hơn cả 6 lần chạy mới; chưa giải thích được.

</details>

### 6.3 Pilot G6: thích nghi BioHit sang SM-Tongue

**Quy trình**

![Sơ đồ sáu bước của pilot G6](figures/02_pilot_flow.png)

Mask thật của SM-Tongue **không** dùng để train hay chọn model.

**Kết quả (Dice)**

![Dice trên SM-Tongue của năm biến thể trong pilot](figures/05_pilot_results.png)

| Biến thể | SM-Tongue | BioHit |
|---|---|---|
| 0 · Không thích nghi | 0,789 | 0,964 |
| 1 · Tự huấn luyện bằng mask U-Net | 0,773 | 0,968 |
| 2 · Nhãn SAM, không lọc | 0,914 | 0,966 |
| 3 · **Nhãn SAM, có lọc** | **0,928** | 0,969 |
| 4 · Đối chứng: chỉ fine-tune thêm trên BioHit | 0,776 | 0,970 |

| Chỉ số phụ | Giá trị |
|---|---|
| Tiêu chí đặt trước (tăng ≥ 0,10 và hơn biến thể 1) | **Đạt** |
| Chất lượng nhãn so với mask thật | U-Net 0,80 → SAM 0,89 → SAM đã lọc 0,96 |
| Chi phí | SAM khoảng 3 giây/ảnh; cả pilot khoảng 66 phút |

**Chưa biết**

- Dao động của bước thích nghi giữa các seed.
- Kết quả trên cặp nguồn khác, và khi model nguồn yếu hơn.
- G6 so với **dùng thẳng SAM** lúc suy luận.
- G6 so với augmentation màu và ánh sáng mạnh.

---


## 7. Quy tắc làm việc

| Quy tắc | Nghĩa là |
|---|---|
| **Đặt tiêu chí trước** | Viết ra điều kiện đạt hoặc không đạt trước khi chạy |
| **Nhiều seed** | Báo cáo trung bình và độ lệch chuẩn |
| **Ghi cả kết quả xấu** | Hạn chế và thất bại cũng là thông tin |
| **Phân biệt mức bằng chứng** | Đã đo · đã đọc full text · mới đọc abstract · suy đoán |
| **Không nói quá** | Tránh "đã chứng minh", "chưa ai làm", "G6 hiệu quả" khi chưa đủ bằng chứng |

---

# E. Kế hoạch

## 8. Việc tiếp theo

Các mốc thời gian là ước lượng.

![Lộ trình ba giai đoạn và điểm quyết định về G6](figures/06_roadmap.png)

### Giai đoạn 1: ngay bây giờ (xác nhận G6)

- [ ] So G6 với **dùng thẳng SAM** lúc suy luận
- [ ] Thêm đối chứng **augmentation màu và ánh sáng mạnh** (không dùng SAM)
- [ ] Lặp pilot G6 với **ít nhất 3 seed**
- [ ] Xác nhận ý nghĩa `NA` trong nhãn Tongue-Expert
- [ ] Kiểm tra chế độ tất định của PyTorch (hai lần cùng seed)

> **Điểm quyết định:** nếu G6 không hơn rõ so với dùng thẳng SAM hoặc augmentation, xem lại tầng 3 (chuyển sang G7 hoặc bỏ).

### Giai đoạn 2 (tầng nền)

- [ ] Viết lại pipeline: file cấu hình, seed, split có hash, letterbox
- [ ] Thêm DeepLabV3+, SegFormer, một model SAM-based
- [ ] Ma trận train × test và bỏ-một-nguồn, 3–5 seed
- [ ] Báo cáo Dice, mức tụt, Dice phân vị 5%, Hausdorff distance

### Giai đoạn 3 (phân tích và viết bài)

- [ ] Tách nguyên nhân mức tụt bằng cách đổi từng yếu tố
- [ ] G9: co, giãn, làm nhiễu mask rồi đo ảnh hưởng lên nhận dạng dấu răng và nứt
- [ ] Hoàn thiện tầng phương pháp, viết bản thảo

### Câu hỏi còn mở

| Câu hỏi | Ghi chú |
|---|---|
| Nơi công bố và hạn nộp? | |
| Có dùng được GPU của lab không? | Máy hiện tại chỉ có 4 GB |
| Mask Tongue-Expert có do SAM sinh không? | Có thể nhờ gvhd liên hệ tác giả |
| Giấy phép sử dụng từng bộ dữ liệu? | |

## 10. Tài liệu liên quan

| Thứ tự đọc | Tài liệu | Nội dung |
|---|---|---|
| 1 | [dataset_audit.md](dataset_audit.md) | Chi tiết dữ liệu |
| 2 | [baseline_results.md](baseline_results.md) | Baseline 1 lần chạy |
| 3 | [seed_variance_results.md](seed_variance_results.md) | Dao động giữa các lần chạy |
| 4 | [pilot_g6_results.md](pilot_g6_results.md) | Pilot G6 |

