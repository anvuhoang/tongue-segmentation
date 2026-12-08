# Kế hoạch nghiên cứu: Single-Source Domain Generalization (SDG) cho Tongue Segmentation

> **Mục tiêu:** Xây dựng bài báo khoa học (Conference/Journal quốc tế) thuần về **Domain Segmentation** trên ảnh lưỡi, tận dụng tài nguyên tính toán **Colab Pro**.

---

## 1. Định nghĩa bài toán & Câu hỏi nghiên cứu

- **Thiết lập Single-Source Domain Generalization (SDG):** Mô hình chỉ được huấn luyện trên **một nguồn dữ liệu duy nhất** (Source Domain), sau đó đánh giá **zero-shot** trên các nguồn dữ liệu hoàn toàn lạ (Target Domains) mà không được truy cập ảnh đích trước hay huấn luyện lại.
- **Hai chiều đánh giá chính:**
  - `BioHit (Train) → SM-Tongue (Test)`: Từ nguồn lab nhỏ, sạch (210 ảnh train) sang nguồn điện thoại ngoài thực tế (409 ảnh test).
  - `SM-Tongue (Train) → BioHit (Test)`: Từ nguồn điện thoại đa dạng sang nguồn phòng lab.
  - *Báo cáo tách riêng:* `Tongue-Expert` (1.199 ảnh test) được báo cáo ở bảng riêng do nghi ngờ mask công bố có thể được sinh tự động bằng Grounding DINO + SAM.

### Câu hỏi nghiên cứu
| Mã | Câu hỏi |
|---|---|
| **Q1** | Các kiến trúc tiêu biểu (`U-Net`, `DeepLabV3+`, `SegFormer`, `MobileSAM`, `SAM2-LoRA`) tụt hiệu năng và dao động theo seed như thế nào trong kịch bản SDG? |
| **Q2** | Fine-tune `SAM2-LoRA` trên 1 nguồn nhỏ có gây *source overfitting* (tụt hơn `SAM2` zero-shot trên miền lạ) không, và 3 yếu tố (*khung hình, ánh sáng/tần số, ranh giới*) đóng góp bao nhiêu vào mức tụt? |
| **Q3** | Việc kết hợp **Framing Normalization + Frequency/Style Decoupling + Boundary-Guided Refinement** cải thiện độ bền miền lạ (`Dice`, `HD95`, `5th-pct Dice`) và độ ổn định qua các seed tới mức nào? |

---

## 2. Kiến trúc đề xuất (3 thành phần)

Trên nền **SAM2 + LoRA**:
1. **Framing Normalization:** Chuẩn hóa vùng lưỡi về tỷ lệ khung hình thống nhất (có thể tận dụng `TMC-Tongue` ~6.700 ảnh có bounding box để huấn luyện nhánh định vị/auto-prompt nhẹ), triệt tiêu lệch scale (`20%` vs `56%`).
2. **Frequency / Style Decoupling Adapter:** Tích hợp module tách miền ở không gian tần số / style perturbation (tham khảo hướng tiếp cận *FreeSAM / MixStyleFlow*) vào encoder để tách hình dáng lưỡi bất biến khỏi ánh sáng và tông màu thiết bị nguồn.
3. **Boundary-Guided Refinement:** Kết hợp đặc trưng biên mức thấp vào decoder và tối ưu hàm loss gồm **Dice + BCE + Boundary/HD95 Loss** (tham khảo *DAPSAM*) để giữ sạch ranh giới lưỡi–răng–môi.

---

## 3. Protocol thực nghiệm chuẩn (bắt buộc tuân thủ)

- **Dữ liệu & Splits:** Dùng 100% file trong `splits/` (seed 0, tỷ lệ 70/10/20; `SM-Tongue` đã loại 111 cặp trùng). Mask `Tongue-Expert` binarize ở ngưỡng 127.
- **Tính tất định & Multi-seed:** Bật chế độ deterministic của PyTorch; mọi cấu hình chính chạy tối thiểu **3–5 seeds**, báo cáo `Mean ± Std` và kiểm định **Wilcoxon signed-rank test ($p$-value)**.
- **Thước đo bắt buộc:**
  - *Vùng (Region):* **Dice**, **IoU**, và **5th-percentile Dice** (đánh giá 5% ca khó nhất).
  - *Biên (Boundary):* **HD95 (Hausdorff Distance 95%)** và/hoặc **Boundary F1**.
  - *Hiệu năng tính toán:* **Params (M)**, **FLOPs (G)**, **VRAM**, **Inference time (ms/ảnh)**.

### Danh sách Baselines đối chứng
1. **CNN / Transformer chuẩn:** `U-Net`, `DeepLabV3+`, `SegFormer`.
2. **SAM-based:** `MobileSAM` (auto-prompt), `SAM2` Zero-shot (ceiling check), `SAM2-LoRA` thuần.
3. **DG / TTA chuẩn:** `MixStyle` (hoặc `ADA`), `TENT`.
4. **Mô hình đề xuất (Proposed SDG)** + **Ablation Study** (tắt/bật từng thành phần: Framing, Frequency, Boundary).

---

## 4. Lộ trình thực hiện theo 4 giai đoạn

### Giai đoạn 1 — Dựng mốc chuẩn & Kiểm tra trần `SAM2` (Ưu tiên ngay)
- [ ] Chuẩn hóa loader dùng chung `splits/` và bật PyTorch Deterministic Mode.
- [ ] Chạy `SAM2` Zero-shot (với box/auto-prompt) trên `BioHit` và `SM-Tongue` để biết trần ban đầu.
- [ ] Chạy `SAM2-LoRA` thuần (train `BioHit → test SM-Tongue` và ngược lại, 3 seeds) để kiểm tra hiện tượng *source overfitting* và lỗi biên `HD95`.
- [ ] Chạy baseline `SegFormer` và `DeepLabV3+` pretrained (3 seeds).

### Giai đoạn 2 — Phát triển mô hình SDG
- [ ] Xây dựng nhánh **Framing Normalization** (tận dụng box từ `TMC-Tongue` và tập train).
- [ ] Cài đặt **Frequency / Style Decoupling Adapter** vào `SAM2-LoRA`.
- [ ] Cài đặt **Boundary-Guided Refinement** + Boundary Loss trong `src/losses/`.

### Giai đoạn 3 — Thí nghiệm đầy đủ & Ablation
- [ ] Chạy toàn bộ bảng so sánh với các baselines (3–5 seeds) + kiểm định Wilcoxon.
- [ ] Chạy bảng **Ablation Study** (tách đóng góp của Framing, Frequency, Boundary).
- [ ] Đo bảng chi phí tính toán (Params, FLOPs, Latency, VRAM).
- [ ] Báo cáo bảng tách riêng trên `Tongue-Expert`.
- [ ] *(Tùy chọn nếu nhắm MICCAI Main / IEEE TMI)*: Đánh giá bổ sung trên 1 bộ 2D RGB y tế đa nguồn chuẩn (ví dụ Polyp hoặc Fundus).

### Giai đoạn 4 — Hình ảnh & Bản thảo Paper
- [ ] Xuất hình qualitative (ảnh `SM-Tongue` **bắt buộc che mờ mặt hoặc crop sát vùng miệng/lưỡi**).
- [ ] Tổng hợp bảng LaTeX và viết bản thảo hướng tới hội nghị/tạp chí mục tiêu (ví dụ **IEEE ISBI 2027**, **MICCAI DART 2027**, **IEEE EMBC 2027**, hoặc **BSPC / CBM**).
