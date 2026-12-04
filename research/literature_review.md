# Khảo sát model segment trong các giải pháp phân tích lưỡi và chọn research gap

Giai đoạn: gvhd giao "focus vào các model dùng cho bước segment của các giải pháp phân tích lưỡi tiêu biểu; tìm và chọn research gap".

**Mức độ kiểm chứng:** số liệu đánh dấu (F) đã đọc trực tiếp trong full text; (A) chỉ đọc abstract hoặc kết quả tìm kiếm, cần đối chiếu lại bản gốc trước khi trích dẫn. Mọi paper dưới đây cần được đọc full text trước khi đưa vào bài.

## 1. Các giải pháp tiêu biểu và model ở bước segment

| Giải pháp | Năm | Model segment | Dataset / kết quả báo cáo | Kiểm chứng |
|---|---|---|---|---|
| TonguExpert (Phenomics) | 2025 | Grounding DINO + SAM tạo mask; SAM-Adapter; so với Mask R-CNN (biên lượn sóng, cản trở trích dấu răng) | Cơ sở dữ liệu 5.992 người; downstream dùng YOLOv8, ResNet50 | A |
| Hệ thống Android (PMC9600321) | 2022 | YOLOv5s6 (phát hiện) → U-Net (segment) → MobileNetV3 (phân loại) | — | A |
| Hệ thống phân tích lưỡi hỗ trợ chẩn đoán YHCT (PMC12066954) | 2025 | DeepLabV3+ | Dice 0,959 | A |
| SSC-Net (SAGE Digital Health) | 2025 | Multi-task segment + phân loại nhiều nhãn | BUCM: DeepLabv3+ 0,9946 vs U-Net 0,9869; BioHit: U-Net 0,9292 vs DeepLabv3+ 0,9147 | A |
| SATM (Information, MDPI) | 2025 | SAM tích hợp vào mạng segment + phân loại màu | IoU > 0,95 trên 3 dataset | A |
| TongueSAM | 2023 | SAM + detector sinh prompt, không cần prompt tay | zero-shot mIoU 95,23% (nền khó) | A |
| Tongue-LiteSAM (IEEE Access) | 2025 | SAM thay encoder bằng 2 ViT-Tiny, distillation | 6 dataset, báo cáo vượt CNN/transformer/SAM gốc | A |
| MEAT-SAM (IEEE Access) | 2025 | SAM nhẹ | IoU 96,63 / 95,58 / 95,07% trên 3 dataset | A |
| TOM | 2025 | Multi-teacher distillation + diffusion augmentation, student nhẹ | mIoU 95,22%, giảm 96,6% tham số; có tool online/offline | A |
| Memory-SAM | 2025 | SAM2 + prompt sinh bằng retrieval, không cần prompt tay | 300 ảnh controlled + 300 in-the-wild: mIoU 0,9863; FCN 0,8188; box-SAM 0,1839 | A |
| GA-TongueNet (Front. Physiol.) | 2025 | SegFormer + DiFP + MDi | Xem mục 2 | **F** |
| RTC_TongueNet | 2024 | DeepLabV3 cải tiến | mIoU 0,950 vs DeepLabV3 0,941, U-Net 0,936 (dataset riêng) | A |
| TR_Unet, VDAU-Net, QA-TSN, mạng nhẹ self-attention | 2024–26 | U-Net/biến thể | dataset riêng | A |

### Phân nhóm model
1. **CNN encoder-decoder:** U-Net và biến thể, DeepLabV3/V3+, SegNet, PSPNet. Phổ biến nhất, làm baseline cho gần như mọi paper.
2. **Transformer:** SegFormer, Swin, SegNeXt, PoolFormer. Thường chỉ xuất hiện như đối thủ so sánh.
3. **Foundation model (SAM):** hoặc gắn detector/retrieval để sinh prompt, hoặc nhẹ hóa bằng distillation. Đây là hướng đang tăng nhanh nhất.
4. **Pipeline detect-rồi-segment** (YOLO → U-Net/SAM) trong các hệ thống ứng dụng.
5. **Mạng nhẹ/distillation cho mobile** (TOM, Tongue-LiteSAM, MEAT-SAM, QA-TSN): hướng đã khá đông.

## 2. Bằng chứng định lượng đọc trực tiếp: GA-TongueNet (F)

Train trên Dataset A (BioHit 300 ảnh, 270 train / 30 test). Dataset B: 100 ảnh lấy từ bài đăng chẩn đoán lưỡi trên mạng, chỉ dùng để test tổng quát hóa.

| Model | A Dice | B Dice | Thứ hạng A → B |
|---|---|---|---|
| GA-TongueNet | 0,9906 | 0,9553 | 1 → 1 |
| SegNeXt | 0,9890 | 0,8757 | 2 → 6 |
| Swin Transformer | 0,9863 | 0,8587 | 3 → 7 |
| DeepLabV3+ | 0,9851 | 0,8953 | 4 → 5 |
| PoolFormer | 0,9845 | 0,9358 | 5 → 2 |
| U-Net | 0,9765 | 0,8171 | 6 → 8 |
| SegFormer | 0,9734 | 0,9339 | 7 → 4 |
| TongueSAM | 0,9476 | 0,9356 | 8 → 3 |

Thứ hạng tính trong 8 model ở bảng trên. RTC_TongueNet (A: 0,9640; B: 0,4975) bị loại khỏi bảng vì ở Dataset B paper ghi Dice (0,4975) thấp hơn IoU (0,6463), tức số liệu mâu thuẫn nội tại. Paper cũng có khoảng tin cậy không chứa trung bình ở Dataset A.

**Kết luận từ bảng này:**
- Thứ hạng trong miền **không dự đoán được** thứ hạng ngoài miền. Ví dụ Swin xếp 3 ở A nhưng xếp 7 ở B; TongueSAM xếp cuối ở A nhưng xếp 3 ở B.
- Trong miền, các model chỉ cách nhau vài phần nghìn đến phần trăm. Ngoài miền, chênh lệch lên đến 0,1–0,15 Dice.
- Số liệu cross-domain này khớp với baseline của mình (U-Net train BioHit, test SM-Tongue: Dice 0,58), dù không so sánh trực tiếp được vì khác dataset và model.
- Hạn chế của paper: chỉ 1 nguồn train, test chỉ 100 ảnh, test set dùng cả để so sánh model, chưa tách nguyên nhân gap.
- Chính tác giả nêu điểm yếu còn lại: biên tiếp giáp răng/môi, vùng thiếu sáng ở gốc lưỡi, vật lạ (khuyên lưỡi).

## 3. Quan sát của mình về dữ liệu (liên quan trực tiếp đến thiết kế gap)

- Tongue-Expert là sản phẩm của nền tảng TonguExpert, mà nền tảng này mô tả dùng SAM/SAM-Adapter/Grounding DINO cho bước segment. **Rất có thể mask của bộ này do model sinh ra, không phải người vẽ tay.** Trang web không nói rõ, và mình chưa đọc được methods của bài gốc (PMC chặn truy cập tự động). **Chưa xác minh**, cần đọc paper hoặc hỏi tác giả.
- Nếu đúng, ba bộ có nguồn gốc nhãn khác nhau (BioHit: thủ công; SM-Tongue: thủ công, nhìn lỏng; Tongue-Expert: có thể do SAM), nên mức sụt cross-dataset gồm cả khác biệt do nhãn, không chỉ do ảnh.
- Cảnh báo thêm: SM-Tongue có 111 cặp ảnh trùng hệt; Tongue-Expert crop sát khác hẳn khung hình hai bộ còn lại (xem `dataset_audit.md`).

## 4. Các gap ứng viên

| # | Gap | Bằng chứng trong literature | Rủi ro trùng | Khả thi |
|---|---|---|---|---|
| G1 | Đánh giá tổng quát hóa có hệ thống trên **nhiều nguồn** (≥3 dataset công khai, leave-one-domain-out) | GA-TongueNet chỉ có 1 nguồn train và 100 ảnh test; Memory-SAM trộn controlled và in-the-wild thành 1 tập; hầu hết paper dùng dataset riêng | Trung bình: có công trình một phần | Cao, dữ liệu đã sẵn sàng |
| G2 | **Thứ hạng model không ổn định giữa các miền** và cần protocol đánh giá thống nhất | Bảng GA-TongueNet (mục 2); SSC-Net đảo thứ hạng U-Net/DeepLabV3+ giữa hai dataset | Thấp đến trung bình | Cao |
| G3 | **Ảnh hưởng của nguồn gốc/chất lượng nhãn** (thủ công vs sinh bởi SAM) lên huấn luyện và đánh giá | Chưa thấy paper nào về lưỡi; TonguExpert dùng SAM mask làm dữ liệu | Thấp, nhưng cần xác minh giả thuyết về Tongue-Expert | Trung bình |
| G4 | **Chất lượng biên** (răng/môi) và ảnh hưởng của lỗi segment lên bước downstream (màu, dấu răng, nứt) | TonguExpert nói biên lượn sóng của Mask R-CNN cản trở trích dấu răng; GA-TongueNet nêu yếu biên | Thấp | Trung bình, tận dụng nhãn phenotype của Tongue-Expert |
| G5 | Model nhẹ cho mobile / không cần prompt | TOM, Tongue-LiteSAM, MEAT-SAM, QA-TSN, Memory-SAM | **Cao** | — nên tránh |

## 5. Gap đề xuất

**Chọn G1 + G2 làm trục chính, dùng G4 làm metric bổ sung và G3 làm một yếu tố được phân tích:**

> Thứ hạng và mức độ tin cậy của các model segment lưỡi tiêu biểu thay đổi thế nào khi đổi nguồn dữ liệu (thiết bị, điều kiện chụp, nguồn nhãn)? Yếu tố nào giải thích phần lớn mức sụt, và nó ảnh hưởng ra sao tới các đặc trưng phân tích phía sau?

Đóng góp dự kiến:
1. Benchmark thống nhất: 3 bộ công khai có mask, split đã loại trùng, cùng protocol cho các đại diện CNN, transformer, SAM-based.
2. Phân tích nguyên nhân: khung hình, màu/ánh sáng, nền, nguồn gốc nhãn.
3. Đo ảnh hưởng downstream và chất lượng biên, thay vì chỉ Dice/IoU.

**Lý do không chọn G5:** hướng đã đông, ít chỗ cho đóng góp mới với tài nguyên hiện có (GPU 4 GB).

**Điều chỉnh so với đánh giá trước của mình:** trước đây mình nói cross-dataset gần như chưa ai làm. Thực tế GA-TongueNet đã làm ở quy mô nhỏ, nên điểm mới nằm ở **tính hệ thống (nhiều nguồn, quy mô lớn, có phân tích nguyên nhân)** chứ không phải ở bản thân ý tưởng cross-dataset.

## 6. Việc cần làm tiếp

1. Đọc full text và lập bảng chi tiết cho: GA-TongueNet (đã đọc), Memory-SAM, TongueSAM, Tongue-LiteSAM, MEAT-SAM, SSC-Net, TonguExpert (xác minh nguồn gốc mask).
2. Xác minh nguồn gốc mask của Tongue-Expert (đọc methods hoặc hỏi tác giả; thử đo: mask có "giống SAM" không bằng cách chạy SAM trên mẫu ảnh).
3. Chốt câu hỏi nghiên cứu với gvhd.
4. Chạy lại baseline với 3 seed, pretrained, letterbox, rồi thêm DeepLabV3+, SegFormer, một SAM-based.

## 7. Cập nhật sau khi đọc full text (11/11/2026)

Đã đọc full text: GA-TongueNet (Frontiers), TongueSAM (arXiv HTML), Memory-SAM (arXiv HTML), TOM (PDF). Số liệu trích bằng công cụ đọc trang, **cần đối chiếu lại trên bản gốc** trước khi trích dẫn. Chưa đọc được: Tongue-LiteSAM, MEAT-SAM (IEEE Access, bị chặn), SSC-Net (SAGE, lỗi kết nối), TonguExpert (PMC chặn), SATM, RTC_TongueNet.

### Memory-SAM (arXiv 2510.15849)
- Dataset: HIT-Tongue (=BioHit) 300 ảnh, SM-Tongue 2.155 ảnh; chia ngẫu nhiên 70/30 seed 42. Abstract nêu "600 ảnh, mIoU 0,9863", **không khớp** với full text.
- **Có đo chéo BioHit↔SM-Tongue (Bảng 4).** U-Net train 210 ảnh BioHit → test SM-Tongue: mIoU 0,585. U-Net train toàn bộ SM-Tongue → test BioHit: mIoU 0,910. Memory-SAM (memory 20 ảnh từ miền kia, không train lại): 0,922–0,934 mIoU.
- Cặp mIoU 0,585 / Dice 0,491 tự mâu thuẫn (Dice trung bình phải ≥ mIoU), dùng mIoU.
- In-domain, U-Net giám sát (0,990 / 0,983 mIoU) **vượt** Memory-SAM trên cả hai bộ; điểm mạnh của Memory-SAM là ít nhãn và chuyển miền.
- Không có phân tích nhiễu nhãn, không có Tongue-Expert; baseline giám sát trong thí nghiệm chéo chỉ là U-Net.
- Khớp hướng với baseline của nhóm (U-Net train BioHit → SM-Tongue: Dice 0,58; train 210 ảnh), dù khác model và cách tính.

### TongueSAM (arXiv 2308.06444)
- TongueSet1 3.192 ảnh (máy TFDA-1, 400×400, chưa rõ có công khai), BioHit 300, TongueSet3 1.000 ảnh web.
- Zero-shot (Bảng III, train TongueSet1): TongueSAM 96,24% (BioHit) / 95,23% (web). Baseline: U2Net 92,77/93,61; FCN 92,35/89,43; DeepLabv3 90,76/92,37; UNet 85,06/87,41; UNet++ 84,84/82,62. **Thứ hạng baseline đổi giữa hai tập test** (ví dụ FCN vs DeepLabv3 đảo).
- Tự nêu: chọn model tốt nhất trên chính tập test (có thể thiên lệch); chỉ 1 nguồn train.

### TOM (arXiv 2508.14932)
- Gộp 4 nguồn: thiết bị chuyên dụng 7.561 ảnh, app iTongue 5.319, web 5.526, ảnh tổng hợp (diffusion) 5.200; nhãn LabelMe + 2 bác sĩ YHCT kiểm tra; chia ngẫu nhiên 80/10/10 → **không đo chéo nguồn**.
- Teacher: SAM (LoRA, ViT-H), U-Net ResNet-34, DeepLabV3 ResNet-50; student TinyViT. Có báo Hausdorff distance.
- Dice 0,9981 đi cùng mIoU 0,9765 là không nhất quán (mIoU ≥ ~0,996 nếu Dice trung bình 0,998). Dùng thận trọng.
- Nhận xét của TOM về các paper khác: Tongue-LiteSAM "gặp khó khi khái quát qua nhiều hình thái lưỡi", MEAT-SAM "mất chi tiết khi tương phản thấp" (đây là lời của TOM, chưa kiểm chứng).

### Ảnh hưởng tới gap
- Cross-dataset đã có ở quy mô nhỏ trong **ba** paper (GA-TongueNet, TongueSAM, Memory-SAM), đều chỉ 1–2 nguồn, vài kiến trúc, không phân tích nguyên nhân, không dùng Tongue-Expert. Gap G1+G2 vẫn đứng được nhưng phải nhấn "hệ thống + phân tích nguyên nhân", không phải ý tưởng cross-dataset.
- Thứ hạng đổi giữa các miền xuất hiện **độc lập** ở GA-TongueNet và TongueSAM: bằng chứng cho G2 mạnh hơn trước.
- Giả định "ít paper đo biên" cần chỉnh: TOM báo Hausdorff. G4 nên nhấn vào **tác động downstream**, không chỉ metric biên.
- Rủi ro rò rỉ: SM-Tongue có 111 cặp ảnh trùng hệt; Memory-SAM chia ngẫu nhiên 70/30 (suy luận, chưa kiểm chứng rằng họ không loại trùng).
