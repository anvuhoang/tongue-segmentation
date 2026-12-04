# Dao động giữa các lần huấn luyện (baseline U-Net, train BioHit)

Script: `research/seed_variance.py`. Kết quả thô: `research/outputs/seed_variance.csv` (nếu đã chạy xong và lưu), log do người dùng tự chạy ngày 11/11/2026.
Thiết lập như `baseline_cross.py`: U-Net từ đầu, 210 ảnh BioHit, 15 epoch, BCE+Dice, Adam 1e-3, lật ngang. 6 lần chạy, seed [0, 0, 1, 2, 3, 4]. Mỗi lần đo Dice trên test của BioHit (n=60), Tongue-Expert (n=1.199), SM-Tongue (n=409), theo hai cách chọn checkpoint: `best_val` (epoch tốt nhất trên 30 ảnh val của BioHit) và `last` (epoch cuối).

## Kết quả thô

| Run | Seed | Epoch tốt nhất | best_val: BioHit / Expert / SM | last: BioHit / Expert / SM |
|---|---|---|---|---|
| 0 | 0 | 14 | 0,9648 / 0,8962 / 0,7487 | 0,9614 / 0,8861 / 0,7353 |
| 1 | 0 | 12 | 0,9637 / 0,9090 / 0,5641 | 0,9627 / 0,8534 / 0,6656 |
| 2 | 1 | 11 | 0,9655 / 0,9210 / 0,8135 | 0,9650 / 0,8836 / 0,7777 |
| 3 | 2 | 12 | 0,9657 / 0,9109 / 0,6382 | 0,8351 / 0,9157 / 0,7651 |
| 4 | 3 | 9 | 0,9640 / 0,9022 / 0,7529 | 0,9665 / 0,8782 / 0,7296 |
| 5 | 4 | 14 | 0,9647 / 0,8780 / 0,7216 | 0,9647 / 0,9422 / 0,7744 |

## Tóm tắt (5 seed khác nhau 0–4, lấy lần đầu của mỗi seed)

| Chỉ số | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Lớn nhất |
|---|---|---|---|---|
| best_val, BioHit | 0,9649 | 0,0007 | 0,9640 | 0,9657 |
| best_val, Tongue-Expert | 0,9017 | 0,0162 | 0,8780 | 0,9210 |
| best_val, SM-Tongue | 0,7350 | 0,0637 | 0,6382 | 0,8135 |
| last, BioHit | 0,9385 | 0,0579 | 0,8351 | 0,9665 |
| last, Tongue-Expert | 0,9012 | 0,0271 | 0,8782 | 0,9422 |
| last, SM-Tongue | 0,7564 | 0,0224 | 0,7296 | 0,7777 |

Cùng seed 0 chạy hai lần: chênh Dice SM-Tongue **0,185** (best_val) và **0,070** (last).

## Đọc kết quả

1. **Trong miền ổn định, ngoài miền dao động mạnh.** BioHit gần như cố định (độ lệch chuẩn 0,0007 với best_val). Tongue-Expert lệch chuẩn 0,016; SM-Tongue 0,064, với khoảng 0,64–0,81 chỉ giữa 5 seed (0,56–0,81 nếu tính cả lần chạy lặp).
2. **Cùng seed vẫn khác nhau.** Hai lần seed 0 chênh 0,185 (best_val), lớn hơn cả độ lệch chuẩn giữa các seed. Điều này gợi ý phần lớn dao động không đến từ giá trị seed mà từ tính không tất định của GPU (và cách epoch tốt nhất rơi vào epoch khác nhau: 14 so với 12). Mới có một cặp lặp, chưa kiểm chứng bằng chế độ tất định của PyTorch.
3. **Cách chọn checkpoint ảnh hưởng.** Với SM-Tongue, `last` ổn định hơn `best_val` (độ lệch chuẩn 0,022 so với 0,064). Chọn epoch bằng 30 ảnh val của BioHit thêm nhiễu cho miền khác. Ngược lại, `last` có lần tụt mạnh trên miền nguồn (seed 2: BioHit 0,835), tức huấn luyện chưa ổn định ở epoch cuối.
4. **So sánh với số liệu trước đó.** Các lần baseline cũ (0,643, 0,580, 0,789 trên SM-Tongue) đều nằm cạnh khoảng này. Riêng ô BioHit → Tongue-Expert của bảng ma trận cũ (0,833) thấp hơn cả 6 lần chạy mới (0,878–0,921); chưa giải thích được chênh này.

## Hệ quả cho đề tài

- Một lần chạy ở ngoài miền có sai số cỡ ±0,13 Dice (hai độ lệch chuẩn) trên SM-Tongue. Chênh lệch giữa hai model dưới khoảng 0,15 Dice không đáng tin nếu chỉ chạy một lần. Phải dùng nhiều seed và khoảng tin cậy.
- Câu "thứ hạng model đảo lộn" trong các paper khác có thể một phần là nhiễu huấn luyện. Đây là suy đoán, chưa kiểm chứng paper nào đã tính đến điều này.
- Pilot G6: biến thể SAM đạt 0,914–0,928, cao hơn mọi giá trị baseline đã đo (lớn nhất 0,8135 trong số 12 con số ngoài miền SM-Tongue của các lần chạy; mức tăng lớn hơn 0,10). Nên mức tăng khó chỉ là nhiễu huấn luyện của baseline. Nhưng bản thân các biến thể thích nghi chưa được lặp seed, nên độ dao động của chúng chưa biết.

## Hạn chế
- Chỉ 6 lần chạy, trong đó 1 cặp lặp seed. Độ lệch chuẩn từ 5 giá trị có độ tin cậy thấp.
- Chưa bật chế độ tất định nên chưa tách được đóng góp của GPU và của seed.
- Cùng một cấu hình model nhỏ, từ đầu, 210 ảnh; các model/cấu hình khác có thể dao động khác.
