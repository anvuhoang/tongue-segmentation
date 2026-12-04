# Audit dataset (3 bộ có mask)

Script: `research/audit_datasets.py`. Dữ liệu giải nén tại `C:/tongue-data/{biohit,expert,sm}` (ngoài repo).
Chi tiết: `research/outputs/audit_summary.json`, `audit_per_image.csv`, `audit_duplicates.csv`.

| | BioHit | Tongue-Expert | SM-Tongue |
|---|---|---|---|
| Số cặp ảnh-mask | 300 | 5.992 (README nói 5.993) | 2.155 |
| Kích thước ảnh | 768×576 (cố định) | thay đổi, ~550–720 px | 512×512 (cố định) |
| Định dạng mask | PNG nhị phân {0,255} | **JPEG** grayscale, có nhiễu nén | PNG nhị phân {0,255} |
| Tỷ lệ vùng lưỡi (median) | 0,22 | **0,56** | 0,20 (p5–p95: 0,05–0,34) |
| Mask rỗng | 0 | 0 | 0 |
| Ảnh trùng trong bộ | 0 | 0 | **111 cặp trùng y hệt** (222 ảnh) |

Trùng giữa các bộ (dHash, ngưỡng Hamming ≤ 10): **0**.

## Phát hiện

1. **SM-Tongue có 111 cặp ảnh giống hệt từng pixel, mask cũng giống hệt.** Nếu split ngẫu nhiên thì một bản có thể nằm ở train, bản kia ở test, làm kết quả bị thổi phồng. Cần loại trùng hoặc split theo nhóm trước khi train.
2. **Mask của Tongue-Expert lưu dạng JPEG,** có tới ~100 giá trị xám khác nhau do nén. Phải binarize (ngưỡng 127) khi nạp. Biên mask có sai số nhỏ do nén, đáng lưu ý khi đo boundary metric.
3. **Khung hình rất khác nhau giữa các bộ.** Tongue-Expert là ảnh crop sát lưỡi (lưỡi chiếm ~56% ảnh, kích thước thay đổi). BioHit và SM-Tongue lưỡi chiếm ~20%. Đây là domain shift thật, thuận lợi cho Gap A, nhưng cũng là biến nhiễu: cần resize/crop thống nhất và báo cáo riêng.
4. **Chuẩn annotation nhất quán** (xem 12 mẫu ngẫu nhiên mỗi bộ, `research/outputs/montage_*.png`): cả ba bộ chỉ lấy thân lưỡi, không gồm môi và răng, biên trên đi theo mép miệng.
   - BioHit: ảnh lab có nền khăn giấy, mask mượt nhưng khá thô, một số biên trên cắt phẳng.
   - Tongue-Expert: crop sát, lưỡi chạm mép ảnh nên biên trên trùng mép ảnh. Mask bám biên tốt.
   - SM-Tongue: nền, ánh sáng, góc chụp và khẩu trang rất đa dạng, có cả trẻ em. Mask nhìn như vẽ tay, biên hơi lỏng và lởm chởm.
   - Mới xem 12 ảnh/bộ nên chưa kết luận được tỷ lệ lỗi annotation.
5. Trùng giữa các bộ dựa trên dHash 256 bit trên ảnh thu nhỏ, bắt được bản sao và gần-sao, nhưng có thể bỏ sót ảnh cùng người chụp lại ở góc khác.

## Việc tiếp theo

- (Đã xong) xem trực quan 12 ảnh/bộ.
- (Đã xong) split cố định tại `research/splits/` (seed 0, 70/10/20, SM đã bỏ 111 bản trùng).
- Chạy baseline cross-dataset nhỏ (U-Net) để đo mức sụt hiệu năng.

## Kiểm tra nguồn gốc mask của Tongue-Expert (11/11/2026)

**Kết luận: chưa xác minh được. Có bằng chứng gián tiếp ủng hộ giả thuyết "mask do SAM sinh", nhưng không có bằng chứng trực tiếp.**

- Bài gốc ([TonguExpert, Phenomics 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12209108/)), theo tóm tắt và đoạn trích tìm được: thân lưỡi được phân vùng bằng Grounding DINO (phát hiện) + SAM (sinh mask), "không cần tập huấn luyện", và họ so với Mask R-CNN (biên lượn sóng). Mình chưa đọc được phần methods đầy đủ (PMC chặn truy cập tự động), và trang web biosino.org không nói mask công bố được tạo thế nào.
- Phép thử 1 (`check_mask_provenance.py`, 60 ảnh/bộ, SAM ViT-B, box = bbox của mask): Dice với mask gốc là BioHit 0,978, Tongue-Expert 0,977, SM-Tongue 0,986. Cả ba đều cao như nhau nên **không phân biệt được**: một box chặt đủ để SAM tái tạo cả mask vẽ tay. (Box nới 5% làm Expert sụp về 0,50 do ảnh crop sát, phản ánh khung hình, không phải nguồn gốc.)
- Phép thử 2 (`mask_topology.py`, ≤400 mask/bộ): tỷ lệ mask có mảnh rời / lỗ hổng và độ gồ ghề biên đều tương đương giữa ba bộ (mảnh rời: 1,7% / 1,2% / 0%; lỗ hổng: 0% / 0,8% / 1,0%). **Không phân biệt được.**
- Hệ quả thực tế: dù nguồn gốc là gì, mask Tongue-Expert nhất quán cao với SAM, nên chất lượng khó là vấn đề. Nhưng nếu là nhãn tự động, các thí nghiệm train trên Tongue-Expert thực chất là học lại đầu ra của SAM, cần nêu rõ khi báo cáo.
- Việc còn lại: đọc methods đầy đủ của bài gốc, hoặc hỏi tác giả; trong lúc chờ, coi Tongue-Expert là "nhãn có thể tự động" và báo cáo kết quả có/không có bộ này.
