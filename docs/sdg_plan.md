# Kế hoạch nghiên cứu: Single-Source Domain Generalization (SDG) cho Tongue Segmentation

> **Mục tiêu:** Xây dựng bài báo khoa học (Conference/Journal quốc tế) thuần về **Domain Segmentation** trên ảnh lưỡi, tận dụng tài nguyên tính toán **Colab Pro**.

---

## 1. Định nghĩa bài toán & Câu hỏi nghiên cứu

- **Thiết lập Single-Source Domain Generalization (SDG):** Mô hình chỉ được huấn luyện trên **một nguồn dữ liệu duy nhất** (Source Domain), sau đó đánh giá **zero-shot** trên các nguồn dữ liệu hoàn toàn lạ (Target Domains) mà không được truy cập ảnh đích trước hay huấn luyện lại.
- **Hai chiều đánh giá chính:**
  - `BioHit (Train) → SM-Tongue (Test)`: Từ nguồn phòng lab nhỏ, sạch (210 ảnh train) sang nguồn điện thoại ngoài thực tế (409 ảnh test).
  - `SM-Tongue (Train) → BioHit (Test)`: Từ nguồn điện thoại đa dạng (1.430 ảnh train) sang nguồn phòng lab (60 ảnh test).
  - *Báo cáo tách riêng:* `Tongue-Expert` (1.199 ảnh test) được báo cáo ở bảng riêng do nghi ngờ mask công bố có thể được sinh tự động bằng Grounding DINO + SAM.

### Câu hỏi nghiên cứu
| Mã | Câu hỏi |
|---|---|
| **Q1** | Các kiến trúc tiêu biểu (`U-Net`, `DeepLabV3+`, `SegFormer`, `MobileSAM`, `SAM2-LoRA`) tụt hiệu năng và dao động theo seed như thế nào trong kịch bản SDG? |
| **Q2** | Fine-tune `SAM2-LoRA` trên 1 nguồn nhỏ có gây *source overfitting* (tụt hơn `SAM2` zero-shot trên miền lạ) không, và 3 yếu tố (*khung hình, ánh sáng/tần số, ranh giới*) đóng góp bao nhiêu vào mức tụt? |
| **Q3** | Việc kết hợp **Framing Normalization + Frequency/Style Decoupling + Boundary-Guided Refinement** cải thiện độ bền miền lạ (`Dice`, `HD95`, `5th-pct Dice`) và độ ổn định qua các seed tới mức nào? |

---

## 2. Kiến trúc đề xuất (3 thành phần kỹ thuật)

Trên nền **SAM2 + LoRA**, mô hình đề xuất giải quyết trực tiếp 3 nguyên nhân lệch miền của ảnh lưỡi:

1. **Framing Normalization (Chuẩn hóa khung hình):**
   - Huấn luyện một nhánh định vị nhẹ (có thể tận dụng `TMC-Tongue` ~6.700 ảnh có bounding box kết hợp box từ tập nguồn) để phát hiện vùng lưỡi và crop/auto-prompt theo tỷ lệ chuẩn trước khi cắt.
   - *Mục tiêu:* Triệt tiêu chênh lệch tỷ lệ diện tích lưỡi giữa các bộ (`20–22%` ở `BioHit`/`SM-Tongue` so với `56%` ở `Tongue-Expert`) và loại bỏ nhiễu nền xung quanh.
2. **Frequency / Style Decoupling Adapter (Tách miền tần số & style):**
   - Chèn module tách đặc trưng tần số (hoặc style perturbation) kết hợp LoRA vào image encoder của SAM2 (tham khảo hướng tiếp cận *FreeSAM* / *MixStyleFlow*).
   - *Mục tiêu:* Tách cấu trúc hình học bất biến của lưỡi khỏi thông tin ánh sáng, nhiệt độ màu và đặc tính camera của nguồn train, giảm hiện tượng *source overfitting*.
3. **Boundary-Guided Refinement (Tinh chỉnh vùng biên):**
   - Hợp nhất đặc trưng biên mức thấp (low-level edge features) vào mask decoder và tối ưu hàm mất mát kết hợp **Dice + BCE + Boundary/HD95 Loss** (tham khảo hướng tiếp cận *DAPSAM*).
   - *Mục tiêu:* Giữ đường cắt sắc nét ở vùng rìa lưỡi tiếp giáp răng, môi và bóng khoang miệng.

---

## 3. Protocol thực nghiệm & Bộ thước đo chuẩn

### Quy chuẩn dữ liệu, Hyperparameters & Tái lập
- **Splits cố định:** Sử dụng toàn bộ file trong `splits/` (seed 0, tỷ lệ 70/10/20; `SM-Tongue` đã loại 111 cặp ảnh–mask trùng). Mask JPEG của `Tongue-Expert` được binarize tại ngưỡng 127.
- **Tính tất định & Multi-seed:** Bật chế độ deterministic của PyTorch (`src/utils/repro.py`). Mọi cấu hình huấn luyện chạy tối thiểu **3 seeds (`0, 1, 2`)**, báo cáo `Mean ± Std` và kiểm định thống kê **Wilcoxon signed-rank test ($p$-value)**.
- **Thông số huấn luyện cố định (bắt buộc giữ giống nhau giữa các seed của cùng một model và giữa các biến thể Ablation):**
  - Nhóm **`512×512`** (`U-Net`, `DeepLabV3+`, `SegFormer`, `MobileSAM`): `--epochs 25 --batch-size 8 --lr 1e-4 --seeds 0 1 2`
  - Nhóm **`1024×1024`** (`SAM2-LoRA`, `SDGSAM2`): `--epochs 20 --batch-size 2 --lr 1e-4 --seeds 0 1 2` *(riêng `batch-size >= 2` là bắt buộc cho `fft_amplitude_mix`)*

### Thước đo đánh giá
- **Độ khớp vùng (Region):** `Dice`, `IoU`, và `5th-percentile Dice` (đo hiệu năng trên 5% ca khó nhất).
- **Độ chính xác biên (Boundary):** `HD95` (95th-percentile Hausdorff Distance) và `Boundary F1`.
- **Hiệu năng tính toán (Efficiency):** `Params (M)`, `FLOPs (G)`, `VRAM (GB)`, và `Inference time (ms/ảnh)`.

### Danh sách Baselines đối chứng
1. **CNN / Transformer chuẩn:** `U-Net`, `DeepLabV3+`, `SegFormer`.
2. **SAM-based:** `MobileSAM` (auto-prompt), `SAM2` Zero-shot (kiểm tra trần ban đầu), `SAM2-LoRA` thuần.
3. **Domain Generalization / Test-Time Adaptation & SOTA 2024–2025:** `MixStyle` (hoặc `ADA`), `TENT`, và đại diện SDG trên Foundation Model (`FreeSAM` / `DAPSAM`).
4. **Mô hình đề xuất (Proposed SDG)** + **Ablation Study** (bật/tắt từng thành phần: Framing, Frequency, Boundary).

---

## 4. Lộ trình thực hiện chi tiết theo 4 giai đoạn

### Giai đoạn 1 — Dựng mốc chuẩn & Kiểm tra trần `SAM2`
- [x] Chuẩn hóa DataLoader dùng chung `splits/` (`src/data/sdg_dataset.py`), bộ metrics (`src/evaluation/metrics.py`), và bật PyTorch Deterministic Mode (`src/utils/repro.py`).
- [x] Viết script tự động giải nén dữ liệu từ Google Drive (`scripts/prepare_colab_data.py`) và script chạy mốc chuẩn (`scripts/run_phase1_baselines.py`).
- [ ] Chạy `SAM2` Zero-shot (`sam2_zeroshot`) trên tập test của `BioHit`, `SM-Tongue`, `Tongue-Expert` để xác định trần zero-shot.
- [ ] Chạy `SAM2-LoRA` thuần cho cả 2 chiều (`BioHit → các bộ` và `SM-Tongue → các bộ`, 3 seeds) để kiểm tra mức độ *source overfitting* và lỗi biên `HD95`.
- [ ] Chạy baseline `SegFormer` và `U-Net` cho cả 2 chiều (`BioHit → các bộ` và `SM-Tongue → các bộ`, 3 seeds).
- [ ] Tổng hợp kết quả Giai đoạn 1 để xác định chính xác điểm yếu cần giải quyết ở Giai đoạn 2.

### Giai đoạn 2 — Phát triển mô hình SDG
- [ ] Xây dựng nhánh **Framing Normalization** (tận dụng bounding box từ `TMC-Tongue` và tập train để huấn luyện detector nhẹ / nhánh auto-prompt).
- [ ] Cài đặt **Frequency / Style Decoupling Adapter** vào encoder của `SAM2-LoRA`.
- [ ] Cài đặt **Boundary-Guided Refinement** và các hàm Boundary/HD95 Loss trong `src/losses/`.
- [ ] Thử nghiệm và tinh chỉnh từng module trên tập validation nguồn và kiểm tra tính ổn định qua nhiều seed.

### Giai đoạn 3 — Thực nghiệm toàn diện, Ablation & Kiểm định
- [ ] Chạy đầy đủ các baselines còn lại (`DeepLabV3+`, `MobileSAM`, `MixStyle` / `ADA`, `TENT`, `FreeSAM` / `DAPSAM`) trên cùng `splits/` với 3–5 seeds.
- [ ] Chạy mô hình SDG hoàn chỉnh trên cả 2 chiều (`BioHit ↔ SM-Tongue`) với 3–5 seeds.
- [ ] Thực hiện **Ablation Study** (tắt/bật lần lượt Framing, Frequency Adapter, Boundary Refinement) để đo đóng góp của từng thành phần.
- [ ] Đo bảng chi phí tính toán (`Params`, `FLOPs`, `VRAM`, `Inference time`) cho toàn bộ các mô hình.
- [ ] Thực hiện kiểm định thống kê **Wilcoxon signed-rank test ($p$-value)** giữa mô hình đề xuất và các baselines mạnh nhất.
- [ ] Báo cáo bảng kết quả tách riêng trên `Tongue-Expert`.
- [ ] *(Tùy chọn mở rộng cho venue top như MICCAI Main / IEEE TMI)*: Đánh giá bổ sung phương pháp trên 1 bộ 2D RGB y tế đa nguồn chuẩn khác (ví dụ Polyp hoặc Fundus).

### Giai đoạn 4 — Trực quan hóa & Hoàn thiện bản thảo Paper
- [ ] Xuất hình định tính (qualitative comparison) đặt cạnh nhau ảnh gốc, Ground Truth, baselines và mô hình đề xuất (*bắt buộc che mờ mặt hoặc crop sát vùng miệng/lưỡi đối với ảnh `SM-Tongue`*).
- [ ] Rà soát đầy đủ full text các paper liên quan (2024–2026) để hoàn thiện mục *Related Work*.
- [ ] Kiểm tra và ghi rõ giấy phép sử dụng (License) của từng bộ dữ liệu cho mục *Ethics / Data Availability*.
- [ ] Tổng hợp bảng LaTeX và viết bản thảo hoàn chỉnh hướng tới hội nghị/tạp chí mục tiêu (**IEEE ISBI 2027**, **MICCAI DART 2027**, **IEEE EMBC 2027**, hoặc **BSPC / CBM**).
