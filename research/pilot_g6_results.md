# Pilot G6: thích nghi BioHit → SM-Tongue bằng nhãn tạm do SAM sinh

Script: `research/pilot_g6.py`. Kết quả thô: `research/outputs/pilot_g6.csv`, log `pilot_g6.log`. Chạy 11/11/2026, tổng 3.936 giây (~66 phút; bước SAM sinh nhãn cho 600 ảnh mất ~31 phút, lâu hơn ước tính).

**Đây là pilot: 1 seed, 1 cặp miền, chỉ cho biết hướng đi.**

## Thiết lập
- Model nguồn: U-Net train từ đầu trên BioHit (210 ảnh, 15 epoch), như baseline.
- Nhãn tạm: model nguồn dự đoán mask trên 600 ảnh train của SM-Tongue → lấy bbox thành phần lớn nhất → SAM ViT-B với box đó → mask. Không dùng mask thật của SM-Tongue để huấn luyện hay chọn model; mask thật chỉ để chấm điểm cuối và chẩn đoán chất lượng nhãn tạm.
- Lọc (cố định trước, không chỉnh): giữ ảnh có IoU(mask SAM, mask U-Net) ≥ 0,6 (444/600 ảnh được giữ).
- Fine-tune từ model nguồn, 8 epoch, lr 3e-4, trên BioHit train (210) + tối đa 420 ảnh SM-Tongue gán nhãn tạm. Lấy epoch cuối.
- Test: 409 ảnh test của SM-Tongue (và 60 ảnh test BioHit để kiểm tra quên kiến thức cũ).

## Tiêu chí quyết định (đặt trước khi chạy)
Giữ G6 nếu Dice (SM test) của biến thể SAM ≥ biến thể không thích nghi + 0,10 **và** cao hơn biến thể tự huấn luyện bằng mask của chính U-Net.

## Kết quả

| Biến thể | SM test Dice | SM test IoU | SM Dice p5 | BioHit test Dice | Dice của nhãn tạm so với mask thật |
|---|---|---|---|---|---|
| 0. Không thích nghi | 0,789 | 0,678 | 0,425 | 0,964 | |
| 1. Tự huấn luyện (nhãn = mask U-Net) | 0,773 | 0,661 | 0,427 | 0,968 | 0,799 |
| 2. Nhãn SAM, không lọc | 0,914 | 0,861 | 0,686 | 0,966 | 0,890 |
| 3. Nhãn SAM, có lọc | **0,928** | 0,884 | 0,727 | 0,969 | 0,963 |
| 4. Đối chứng: chỉ fine-tune thêm trên BioHit | 0,776 | 0,667 | 0,347 | 0,970 | |

Chẩn đoán nhãn tạm trên 600 ảnh (so với mask thật): mask U-Net 0,798; SAM không lọc 0,893; SAM sau lọc 0,964 (444 ảnh).

## Đọc kết quả
- Theo tiêu chí đặt trước, G6 **đạt**: biến thể SAM cao hơn biến thể không thích nghi 0,125–0,139 Dice và cao hơn biến thể tự huấn luyện ~0,14–0,155.
- Hai đối chứng (1 và 4) không cải thiện, nên mức tăng không đến từ việc huấn luyện thêm hay từ chính mask của U-Net.
- SAM nâng chất lượng nhãn từ 0,80 lên 0,89; bộ lọc nâng tiếp lên 0,96 và loại ~26% ảnh.
- Không thấy quên kiến thức cũ: Dice trên BioHit giữ 0,964–0,970.
- Đuôi phân phối cải thiện: Dice phân vị 5% tăng từ 0,425 lên 0,727.

## Cảnh báo quan trọng
1. **Baseline "không thích nghi" lần này là 0,789, không phải 0,58.** Cùng thiết lập (U-Net train BioHit 210 ảnh, 15 epoch, test SM-Tongue) đã cho 0,643 (lần 1), 0,580 (lần 2) và 0,789 (pilot). **Chênh giữa các lần chạy giống hệt nhau lên tới ~0,2 Dice.** Mọi con số cross-dataset một seed trong báo cáo (kể cả 0,58) rất nhiễu và không nên dùng làm bằng chứng định lượng khi chưa chạy nhiều seed.
2. Các biến thể trong pilot cùng xuất phát từ một model nguồn, nên so sánh giữa chúng là cùng điều kiện. Nhưng mức tăng có thể phụ thuộc chất lượng model nguồn (box SAM lấy từ mask U-Net); chưa thử với model nguồn yếu hơn.
3. Mới một cặp miền (BioHit → SM-Tongue), một seed. Chưa biết có tổng quát sang cặp khác không.
4. Chi phí: sinh nhãn bằng SAM ViT-B trên GPU này ~3 giây/ảnh.
5. So sánh với "mức trần có nhãn thật" (Dice 0,934 khi train 210 ảnh SM có nhãn thật, từ baseline trước) chỉ mang tính tham khảo vì thiết lập khác (số ảnh, epoch, seed).
6. Một câu hỏi reviewer chắc chắn đặt: vì sao không dùng thẳng SAM (kèm box từ U-Net) lúc suy luận? Chưa có thí nghiệm trả lời; cần chạy để so (nhãn SAM không lọc đạt 0,893 trên tập train; model sau thích nghi 0,914 trên tập test, nhưng đây là hai tập khác nhau).

## Việc tiếp theo nếu đi tiếp G6
- Chạy ≥3 seed (cả model nguồn lẫn thích nghi) để có khoảng tin cậy.
- Thêm các cặp miền khác (Tongue-Expert → SM-Tongue, SM-Tongue → BioHit...).
- So với SAM suy luận trực tiếp, và thử ngưỡng lọc trên tập val (không dùng test).
- Thử model nguồn yếu hơn để xem phương pháp có phụ thuộc chất lượng box không.
