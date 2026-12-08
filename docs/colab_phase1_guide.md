# Hướng dẫn chạy Giai đoạn 1 trên Google Colab Pro

Giai đoạn 1 kiểm tra 3 mốc chuẩn trên cùng bộ `splits/` (đã loại trùng) với chế độ tất định:
1. `SAM2` Zero-shot (với GT box prompt) — kiểm tra trần ban đầu.
2. `SAM2-LoRA` (train 1 nguồn, test zero-shot sang nguồn khác) — kiểm tra *source overfitting*.
3. `SegFormer (mit-b2)` — baseline Transformer không dùng SAM.

---

## 1. Cài đặt môi trường & giải nén dữ liệu (chạy 1 lần đầu mỗi phiên Colab)

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
# Clone repo của bạn (thay bằng URL repo thực tế)
git clone <YOUR_REPO_URL> /content/tongue-segmentation
cd /content/tongue-segmentation

# Cài thư viện còn thiếu + SAM2
pip install -q scipy transformers peft
pip install -q git+https://github.com/facebookresearch/sam2.git

# Tải checkpoint SAM2.1 Small
mkdir -p checkpoints
wget -q -O checkpoints/sam2.1_hiera_small.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

# Giải nén 3 bộ dữ liệu từ Drive vào SSD tạm của Colab (/content/data)
python scripts/prepare_colab_data.py \
  --drive-dir /content/drive/MyDrive/tongue-data \
  --out-dir /content/data
```

---

## 2. Chạy 3 thí nghiệm Giai đoạn 1

```bash
# Mốc 1: SAM2 Zero-shot (kiểm tra trần ban đầu)
python scripts/run_phase1_baselines.py \
  --model sam2_zeroshot \
  --targets biohit sm expert \
  --data-root /content/data

# Mốc 2: SAM2-LoRA (train BioHit -> test BioHit, SM-Tongue, Tongue-Expert, 3 seeds)
python scripts/run_phase1_baselines.py \
  --model sam2_lora \
  --source biohit \
  --targets biohit sm expert \
  --seeds 0 1 2 \
  --epochs 20 \
  --batch-size 4 \
  --lr 1e-4 \
  --data-root /content/data

# Mốc 3: SegFormer baseline (train BioHit -> test 3 nguồn, 3 seeds)
python scripts/run_phase1_baselines.py \
  --model segformer \
  --source biohit \
  --targets biohit sm expert \
  --seeds 0 1 2 \
  --epochs 25 \
  --batch-size 8 \
  --lr 1e-4 \
  --data-root /content/data
```

*(Sau khi chạy chiều `biohit → sm`, chạy thêm chiều ngược `--source sm` để có đủ 2 chiều).*

---

## 3. Lưu kết quả về Drive
Các file CSV tổng hợp nằm trong `outputs/metrics/phase1_*.csv`. Cuối phiên nhớ copy về Drive để không mất khi Colab tắt runtime:

```bash
mkdir -p /content/drive/MyDrive/tongue-results
cp outputs/metrics/phase1_*.csv /content/drive/MyDrive/tongue-results/
```
