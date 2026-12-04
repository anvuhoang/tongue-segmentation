# Baseline cross-dataset (U-Net, train một bộ, test cả ba)

Script: `research/baseline_cross.py`. Kết quả thô: `research/outputs/baseline_cross_unet.csv`, log `baseline_cross.log`.

## Thiết lập
- Model: U-Net tự viết trong `src/models/unet.py` (base_channels=16), train từ đầu, không pretrained.
- Dữ liệu: split cố định `research/splits/` (SM đã bỏ 111 bản trùng). Mỗi nguồn train đúng **210 ảnh** (bằng BioHit) để ngân sách như nhau; val và test dùng toàn bộ split.
- Ảnh và mask resize về 256×256 (không giữ tỷ lệ), mask nhị phân ngưỡng 127.
- 15 epoch, batch 16, Adam lr 1e-3, loss BCE + Dice, chỉ augmentation lật ngang. Chọn checkpoint theo Dice trên val của bộ nguồn.
- **1 seed duy nhất.**

## Dice trung bình trên test (hàng = train, cột = test)

| train \ test | BioHit (n=60) | Tongue-Expert (n=1199) | SM-Tongue (n=409) |
|---|---|---|---|
| **BioHit** | **0,967** | 0,833 | 0,580 |
| **Tongue-Expert** | 0,841 | **0,985** | 0,681 |
| **SM-Tongue** | 0,784 | 0,752 | **0,934** |

IoU và độ lệch chuẩn theo ảnh có trong file CSV.

## Nhận xét
- Trong miền: 0,93–0,985. Ngoài miền: 0,58–0,84. Mức sụt lớn nhất là BioHit → SM-Tongue (−0,39 Dice).
- SM-Tongue vừa là đích khó nhất (0,58–0,68 khi train từ bộ khác), vừa khó cả trong miền (0,934, độ lệch chuẩn theo ảnh 0,125, p5 chỉ 0,79).
- Model train trên SM-Tongue tổng quát đều nhất sang hai bộ lab (0,78 và 0,75), dù trong miền thấp hơn hai bộ kia. Gợi ý rằng dữ liệu đa dạng giúp ích, nhưng cần thí nghiệm riêng để kết luận.
- BioHit → BioHit có 1 ảnh test Dice ≈ 0,003 (thất bại hoàn toàn) kéo độ lệch chuẩn lên 0,126.

## Hạn chế (cần nêu khi báo cáo)
- 1 seed, model nhỏ train từ đầu, 210 ảnh, 15 epoch. Chưa có khoảng tin cậy. BioHit test chỉ 60 ảnh.
- Resize ép về vuông làm biến dạng tỷ lệ, và Tongue-Expert là ảnh crop sát. Một phần mức sụt có thể đến từ khác biệt khung hình chứ không chỉ khác ngoại hình. Chưa tách được hai yếu tố này.
- Chưa so sánh với model pretrained, nên chưa biết pretraining thu hẹp gap được bao nhiêu.
- Kết quả hiện chỉ cho thấy khoảng cách tồn tại, chưa đủ để chọn phương pháp khắc phục.
