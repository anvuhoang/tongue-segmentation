# Báo cáo tiến độ nghiên cứu: Single-Source Domain Generalization (SDG) cho Tongue Segmentation

> **Cập nhật:** 09/12/2026 · **Nhánh code:** `feat/sdg-sam2` · **Mục tiêu đầu ra:** Bài báo khoa học (Conference / Journal quốc tế)

---

## 1. Hướng nghiên cứu & Đặt vấn đề

### 1.1 Bối cảnh và khoảng trống nghiên cứu
- Trong điều kiện **cùng miền (in-domain)**, các mô hình phân đoạn ảnh lưỡi phổ biến đều đạt Dice > 0,95 nên khó phân biệt giá trị thực tiễn.
- Tuy nhiên, khi triển khai sang **nguồn ảnh khác (cross-source)** — thay đổi thiết bị chụp, ánh sáng, nền và khoảng cách — hiệu năng sụt giảm nghiêm trọng và dao động lớn giữa các lần chạy.
- Các nghiên cứu phân đoạn lưỡi gần đây (2023–2025) chủ yếu tập trung vào nén mô hình nhẹ (*Tongue-LiteSAM, MEAT-SAM, TOM*) hoặc test chéo sơ sài (*GA-TongueNet, Memory-SAM*), chưa giải quyết bài bản bài toán **Single-Source Domain Generalization (SDG)** và còn tồn tại các lỗ hổng phương pháp luận (ảnh trùng, đánh giá 1 seed, chưa đo sai số đường biên).

### 1.2 Chuyển dịch hướng tiếp cận
- **Hướng cũ (G6 — Source-Free Domain Adaptation):** Phải thu thập tập ảnh đích về để sinh pseudo-label bằng SAM và huấn luyện lại mô hình mỗi khi đổi nguồn. Tính ứng dụng thực tế và độ mới học thuật thấp.
- **Hướng đã chốt (Prompt-Free Single-Source Domain Generalization — SDG):**
  - Chỉ huấn luyện trên **một nguồn dữ liệu duy nhất** (ví dụ `BioHit` — 210 ảnh phòng lab).
  - Suy luận **zero-shot** sang mọi nguồn ảnh lạ (`SM-Tongue`, `Tongue-Expert`) **không cần thu thập ảnh đích trước, không cần huấn luyện lại, và không dùng Ground-Truth (GT) bounding box lúc test**.

### 1.3 Dữ liệu sử dụng & Quy chuẩn sạch
| Bộ dữ liệu | Số lượng | Đặc điểm | Vai trò trong thí nghiệm |
|---|---:|---|---|
| **BioHit** | 300 *(210 / 30 / 60)* | Ảnh phòng lab, nền khăn giấy, 768×576, tỷ lệ lưỡi median 22% | Nguồn train sạch / Test |
| **SM-Tongue** | 2.044 *(1.430 / 205 / 409)* | Ảnh điện thoại ngoài thực tế, 512×512, tỷ lệ lưỡi median 20% *(đã loại 111 cặp trùng)* | Nguồn test thực tế / Train chiều ngược |
| **Tongue-Expert** | 5.992 *(1.199 test)* | Crop sát lưỡi (median 56%), mask JPEG *(binarize ngưỡng 127)* | Báo cáo tách riêng *(nghi vấn mask do SAM sinh)* |

---

## 2. Phương pháp đề xuất (`SDGSAM2`)

Trên nền tảng **SAM2.1 (`hiera_small`) + LoRA** (`rank=8` trên `qkv`, `proj` của `image_encoder`, mở khóa `sam_mask_decoder`), mô hình đề xuất giải quyết 3 nguyên nhân lệch miền đặc thù của ảnh lưỡi:

1. **Frequency / Style Decoupling (`fft_amplitude_mix`):**
   - Trong lúc huấn luyện, biến đổi Fourier (FFT) và trộn ngẫu nhiên **biên độ tần số thấp** (tỷ lệ `0,15`, cường độ tối đa `0,35`) giữa các mẫu trong batch, giữ nguyên **pha (phase)**.
   - *Tác dụng:* Tách cấu trúc hình học bất biến của lưỡi (pha) khỏi nhiễu ánh sáng, nhiệt độ màu và đặc trưng camera của nguồn train (biên độ), hạn chế *source overfitting*.
2. **Foreground-Attended Auto-Prompting (`AutoPromptHead`):**
   - Dự đoán bản đồ tiền cảnh thô (`coarse_logits`) từ đặc trưng encoder và dùng **Foreground-Attended Pooling** (lấy trọng số theo `sigmoid(coarse_logits)`) để hồi quy bounding box chuẩn hóa `[x1, y1, x2, y2]` đưa vào `sam_prompt_encoder`.
   - *Tác dụng:* Loại bỏ hoàn toàn sự phụ thuộc vào GT box lúc suy luận (**100% Prompt-Free**).
3. **Boundary-Guided Refinement & Loss (`BoundaryRefinementHead` + `BoundaryAwareLoss`):**
   - Hợp nhất logits từ decoder với đặc trưng FPN độ phân giải cao (`256×256`) và bản đồ biên Sobel của ảnh gốc để tinh chỉnh phần rìa lưỡi.
   - Tối ưu hàm mất mát kết hợp: **Soft Dice + Rim-weighted BCE** (`rim_weight=2,0`, vùng biên `kernel=11`) + **Sobel Edge Alignment Loss** (`edge_weight=0,5`).
   - Áp dụng hậu xử lý giữ thành phần liên thông lớn nhất (`keep_largest_cc`) khi đánh giá để loại bỏ đốm nhiễu rời ngoài lưỡi.

---

## 3. Thiết lập đánh giá & Kết quả thực nghiệm hiện tại

### 3.1 Protocol đánh giá
- **Tiền xử lý:** Letterbox giữ nguyên tỷ lệ ảnh (`1024×1024` cho SAM2; `512×512` cho U-Net/SegFormer).
- **Tính tất định:** Bật PyTorch Deterministic Mode (`src/utils/repro.py`), sử dụng bộ `splits/` cố định (seed 0, đã loại trùng `SM-Tongue`).
- **Thước đo:** `Dice` (trung bình), `p5` (5th-percentile Dice — 5% ca tệ nhất), `IoU`, và `HD95` (sai số đường biên tính bằng pixel, càng nhỏ càng tốt).

### 3.2 Bảng 1 — Mốc trần Oracle (khi CÓ GT bounding box lúc test)
Mục đích: kiểm tra giới hạn lý tưởng của `SAM2` khi đã biết chính xác vị trí lưỡi.

| Mô hình *(Nguồn train)* | Test trên | Dice | `p5` | IoU | `HD95` (px) |
|---|---|---:|---:|---:|---:|
| `sam2_zeroshot` *(không train, 1 run)* | `BioHit` | 0,9582 | 0,9462 | 0,9273 | 73,86 |
| `sam2_zeroshot` *(không train, 1 run)* | `SM-Tongue` | 0,9758 | 0,9301 | 0,9541 | 62,93 |
| `sam2_zeroshot` *(không train, 1 run)* | `Tongue-Expert` | 0,9789 | 0,9659 | 0,9587 | 30,50 |
| `sam2_lora` *(`BioHit`, 3 seeds)* | `BioHit` *(cùng miền)* | 0,9916 | 0,9845 | 0,9836 | 5,10 |
| `sam2_lora` *(`BioHit`, 3 seeds)* | `SM-Tongue` *(khác miền)* | 0,9854 | 0,9702 | 0,9714 | 12,53 |
| `sam2_lora` *(`BioHit`, 3 seeds)* | `Tongue-Expert` | 0,9885 | 0,9807 | 0,9774 | 13,44 |
| `sam2_lora` *(`SM-Tongue`, seed 0, 5 ep)* | `SM-Tongue` *(cùng miền)* | 0,9932 | 0,9861 | 0,9866 | 6,92 |
| `sam2_lora` *(`SM-Tongue`, seed 0, 5 ep)* | `BioHit` *(khác miền)* | 0,9716 | 0,9727 | 0,9532 | 12,01 |
| `sam2_lora` *(`SM-Tongue`, seed 0, 5 ep)* | `Tongue-Expert` | 0,9825 | 0,9740 | 0,9657 | 13,66 |

> **Nhận xét:** Dù có GT box chuẩn, `sam2_zeroshot` vẫn có lỗi biên rất lớn (`HD95 = 62,9–73,9 px`). Khi fine-tune `sam2_lora`, `HD95` giảm mạnh nhưng khi sang miền lạ vẫn tăng gấp 2–2,5 lần so với cùng miền (`5,10 → 12,53 px`). Thực tế triển khai không có GT box lúc test nên bài toán cốt lõi phải đánh giá ở chế độ **Prompt-Free**.

### 3.3 Bảng 2 — Kết quả Prompt-Free (`BioHit → các bộ`, KHÔNG dùng GT box lúc test)

| Mô hình | `BioHit` *(Dice / `HD95`)* | `SM-Tongue` *(Dice / `p5` / `HD95`)* | `Tongue-Expert` *(Dice / `p5` / `HD95`)* |
|---|---|---|---|
| `U-Net` *(3 seeds)* | 0,9757 / 9,74 | 0,6709 ± 0,106 / 0,2260 / 148,95 | 0,8018 / 0,4845 / 102,12 |
| **`SDGSAM2` v1** *(seed 0)* | 0,9802 / 15,81 | **0,9564** / 0,9144 / 40,25 | **0,9828** / **0,9613** / **23,96** |
| **`SDGSAM2` v2** *(seed 0)* | **0,9806** / **15,44** | 0,9558 / **0,9157** / **36,76** | 0,9792 / 0,9456 / 34,67 |

*(Tham khảo thêm `U-Net` chiều ngược train trên `SM-Tongue` 3 seeds: `SM` `0,9637 / HD95=15,52`, `BioHit` `0,9211 / HD95=78,01`, `Expert` `0,9165 / HD95=57,93`).*

### 3.4 Bảng 3 — Ablation Study sơ bộ (`BioHit`, seed 0, Prompt-Free)

| Biến thể | `SM-Tongue` *(Dice / `p5` / `HD95`)* | `Tongue-Expert` *(Dice / `p5` / `HD95`)* |
|---|---|---|
| Bỏ Boundary (`no_boundary`) | 0,9436 / **0,8117** / 47,12 | 0,9541 / **0,8582** / **82,03** |
| Bỏ Frequency (`no_freq`) | 0,9547 / 0,9140 / 43,35 | **0,9837** / **0,9637** / **21,59** |
| Đầy đủ v1 (`full`) | **0,9564** / 0,9144 / 40,25 | 0,9828 / 0,9613 / 23,96 |
| Đầy đủ v2 *(Spatial AutoPrompt + LCC)* | 0,9558 / **0,9157** / **36,76** | 0,9792 / 0,9456 / 34,67 |

> **Phân tích sơ bộ:**
> - So với `U-Net`, `SDGSAM2` v2 tăng **+0,285 Dice**, tăng **+0,690 `p5`** (ca khó), và giảm **`HD95` 4 lần** (`148,95 → 36,76 px`) trên `SM-Tongue`.
> - Nhánh **Boundary** đóng vai trò quyết định ở các ca khó: khi bỏ Boundary, `p5` sập **-10%** trên cả hai tập ngoài miền và `HD95` trên `Expert` tăng gấp 3,4 lần (`23,96 → 82,03 px`).
> - Nhánh **Frequency** giúp cải thiện thêm trên miền lệch nặng `SM-Tongue` (`0,9547 → 0,9564`, `HD95`: `43,35 → 40,25 px`).

---

## 4. Kế hoạch tiếp theo & Điểm xin ý kiến Thầy/Cô hướng dẫn

### Công việc sắp tới
1. Hoàn tất **3 seeds** cho `SDGSAM2` v2 (`BioHit → các bộ` và chiều ngược `SM-Tongue → các bộ`), cùng Ablation 3 seeds.
2. Hoàn tất bảng baselines đối chứng (`SegFormer`, `DeepLabV3+`, `MobileSAM`, `MixStyle` / `TENT`) và chạy kiểm định thống kê (**Wilcoxon $p$-value**).
3. Đo bảng chi phí tính toán (`Params`, `FLOPs`, `VRAM`, `Inference time ms/ảnh`) và xuất hình minh họa các ca biên khó (che mặt/crop sát đối với `SM-Tongue`).

### Điểm xin ý kiến Thầy/Cô
1. Định hướng **thuần Single-Source Domain Generalization (SDG)** cho bài toán phân đoạn lưỡi để nhắm **IEEE ISBI / MICCAI DART / BSPC / CBM** đã đủ sắc nét chưa?
2. Nếu muốn nhắm tới các venue cao hơn (như MICCAI Main Track / IEEE TMI), có cần mở rộng kiểm chứng phương pháp trên thêm 1–2 bộ dữ liệu 2D RGB y tế đa nguồn khác (ví dụ Polyp hoặc Fundus) không?
