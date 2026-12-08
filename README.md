# Tongue Segmentation — Single-Source Domain Generalization (SDG)

Nghiên cứu và xây dựng mô hình phân đoạn ảnh lưỡi theo hướng **Single-Source Domain Generalization (SDG)**: huấn luyện trên **một nguồn dữ liệu duy nhất** (ví dụ ảnh phòng lab `BioHit`) và tổng quát hóa **zero-shot** sang các nguồn ảnh chưa từng thấy (ví dụ ảnh điện thoại ngoài thực tế `SM-Tongue`), không cần thu thập ảnh đích hay huấn luyện lại.

> **Trạng thái hiện tại:** Đã hoàn tất audit dữ liệu, cố định bộ split loại trùng, đo xong baseline cross-dataset + seed variance. Đang bước vào **Giai đoạn 1 trên Colab Pro** (kiểm tra trần `SAM2` zero-shot vs `SAM2-LoRA` và baseline `SegFormer`).

---

## 1. Bối cảnh & Bài toán

Trong cùng một nguồn ảnh, các mô hình segmentation phổ biến đều đạt Dice > 0,95. Tuy nhiên, khi chuyển sang nguồn ảnh khác (thay đổi thiết bị chụp, ánh sáng, nền, tỷ lệ khung hình), hiệu năng sụt giảm mạnh và dao động lớn giữa các lần chạy:

- **Kết quả đo thực tế (U-Net train trên `BioHit` 210 ảnh, 5 seeds):**
  - Cùng miền (`BioHit`): `0,965 ± 0,0007`
  - Khác miền (`Tongue-Expert`): `0,902 ± 0,016`
  - Khác miền (`SM-Tongue`): `0,735 ± 0,064` (khoảng `0,638 – 0,814`)

Ba nguyên nhân lệch miền chính của ảnh lưỡi gồm:
1. **Lệch khung hình (Framing/Scale shift):** `BioHit` và `SM-Tongue` lưỡi chiếm ~20–22% ảnh, còn `Tongue-Expert` crop sát ~56%.
2. **Lệch ánh sáng & màu camera (Photometric/Frequency shift):** Ánh sáng phòng lab ổn định khác xa ảnh điện thoại ngoài thực tế.
3. **Mờ ranh giới (Boundary ambiguity):** Vùng rìa lưỡi tiếp giáp răng, môi và bóng khoang miệng dễ bị cắt lẹm hoặc dính nền.

Chi tiết xem tại [docs/sdg_plan.md](docs/sdg_plan.md).

---

## 2. Hướng tiếp cận (SDG Architecture)

Trên nền **SAM2 + LoRA** (chạy trên Colab Pro), mô hình tập trung vào 3 thành phần:

1. **Framing Normalization:** Chuẩn hóa vùng lưỡi về tỷ lệ khung hình thống nhất trước khi cắt (có thể tận dụng tập `TMC-Tongue` có bounding box).
2. **Frequency / Style Decoupling Adapter:** Tách đặc trưng hình học bất biến khỏi nhiễu tần số thấp (màu sắc, ánh sáng thiết bị nguồn) để tránh *source overfitting*.
3. **Boundary-Guided Refinement:** Kết hợp đặc trưng biên mức thấp và Boundary/HD95 loss để giữ sắc nét ranh giới lưỡi–răng–môi.

---

## 3. Cấu trúc Repository

```text
tongue-segmentation/
├── configs/                # Cấu hình thí nghiệm (YAML/JSON)
├── splits/                 # Bộ split cố định (seed 0, 70/10/20, đã lọc trùng SM-Tongue)
├── src/
│   ├── data/               # Dataset loader thống nhất
│   ├── models/             # Kiến trúc model (U-Net, DeepLabV3+, SAM2 adapters...)
│   ├── losses/             # Dice, BCE, Boundary/HD95 losses
│   ├── training/           # Vòng lặp train chuẩn deterministic
│   └── evaluation/         # Metrics (Dice, IoU, HD95, 5th-pct) & đối chứng
├── scripts/                # Script audit, tạo split và benchmark phụ trợ
├── docs/                   # Tài liệu nghiên cứu cho team
│   ├── sdg_plan.md         # Kế hoạch nghiên cứu & protocol thí nghiệm SDG
│   ├── dataset_audit.md    # Báo cáo audit 3 bộ dữ liệu có mask
│   ├── baseline_results.md # Kết quả baseline cross-dataset 3×3
│   ├── seed_variance_results.md # Đo dao động giữa các seeds
│   └── literature_review.md     # Tổng hợp các bài báo liên quan
├── outputs/
│   ├── checkpoints/        # (gitignore) Weights mô hình
│   ├── logs/               # (gitignore) Log chạy thực nghiệm
│   └── metrics/            # Kết quả CSV/JSON đã tổng hợp
├── dataset/                # (gitignore) Ảnh BioHit cục bộ
└── groundtruth/            # (gitignore) Mask BioHit cục bộ
```

---

## 4. Dữ liệu & Quy tắc bắt buộc cho Team

### Bộ dữ liệu sử dụng
| Bộ dữ liệu | Số lượng | Đặc điểm | Dùng cho |
|---|---:|---|---|
| **BioHit** | 300 | Lab, nền khăn giấy, 768×576, mask PNG | Train nguồn sạch / Test |
| **SM-Tongue** | 2.044 *(đã bỏ 111 cặp trùng)* | Điện thoại ngoài thực tế, 512×512, mask PNG | Train / Test khác miền |
| **Tongue-Expert** | 5.992 | Crop sát (56%), mask **JPEG** | Test tách riêng *(xem lưu ý)* |
| **TMC-Tongue** | ~6.700 | Bounding box (20 lớp), không có mask | Hỗ trợ Framing / Detector |

### 5 quy tắc làm việc bắt buộc
1. **Dùng đúng `splits/` có sẵn:** Không tự chia lại `SM-Tongue` vì tập gốc có 111 cặp trùng y hệt dễ gây data leakage.
2. **Binarize mask `Tongue-Expert` ở ngưỡng 127:** Do mask lưu dạng JPEG có nhiễu nén.
3. **Báo cáo tách riêng `Tongue-Expert`:** Vì có khả năng mask công bố được sinh tự động bằng Grounding DINO + SAM.
4. **Bật chế độ tất định & chạy nhiều seed:** Luôn bật deterministic PyTorch và báo cáo `Mean ± Std` qua tối thiểu **3–5 seeds** (vì kết quả ngoài miền dao động mạnh).
5. **Bảo mật & Đạo đức (`SM-Tongue`):** Dữ liệu có khuôn mặt người thật (kể cả trẻ em). **Tuyệt đối không** đẩy ảnh gốc lên GitHub/nơi công khai; khi đưa hình vào báo cáo/paper phải **crop sát vùng miệng/lưỡi hoặc che mờ toàn bộ mặt**.

---

## 5. Tài liệu đọc theo thứ tự cho thành viên mới

1. [docs/sdg_plan.md](docs/sdg_plan.md) — Bài toán, kiến trúc đề xuất, các baseline và lộ trình 4 giai đoạn.
2. [docs/dataset_audit.md](docs/dataset_audit.md) — Chi tiết dữ liệu, các lỗi đã phát hiện và cách xử lý.
3. [docs/baseline_results.md](docs/baseline_results.md) & [docs/seed_variance_results.md](docs/seed_variance_results.md) — Số liệu baseline ban đầu và lý do bắt buộc phải chạy nhiều seed.
4. [docs/literature_review.md](docs/literature_review.md) — Tổng hợp các paper đã đọc.
