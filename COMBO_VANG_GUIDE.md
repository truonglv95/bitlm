# Hướng Dẫn Kiểm Chứng & Train BitLM Combo Vàng (`2.125 bits/weight`)

Tài liệu hướng dẫn từng bước để:
1. **Kiểm chứng khoa học A/B/C/D (0 đồng)** trên máy **RTX 4060 (8 GB VRAM)** hoặc **Apple Silicon (MPS)** với `Qwen/Qwen3-0.6B`.
2. **Đánh giá tiêu chí Go / No-Go** trước khi thuê GPU mạnh.
3. **Train Production `Qwen/Qwen3-4B` Combo Vàng (`--bits 2g`)** trên **RTX 4090 (24 GB)** hoặc **A100 / L40S (48–80 GB)** và chạy inference tốc độ cao bằng Rust (CUDA / Metal / CPU NEON).

---

## 1. Combo Vàng (`--bits 2g`) gồm những gì?

Trên cùng khung lưu trữ 2-bit/trọng số (`+0.125 bit` scale FP16 = **`2.125 bits/weight`**, nhẹ hơn FP16 **~7.2×**), Combo Vàng kết hợp 3 kỹ thuật tương trợ:
- **Block-128 FWHT (`H_128 / sqrt(128)`):** xoay trực giao đầu vào & trọng số để tán đều outlier (đặc biệt ở SwiGLU `down_proj`).
- **Group-128 FP16 Scale:** mỗi 128 trọng số dùng 1 scale FP16 riêng thay vì 1 scale chung cả hàng `2560–9728` phần tử.
- **Learnable Symmetric Non-Uniform 4-Level LUT `[-30, -c_lo, +c_lo, +30]`:** khởi tạo chuẩn Lloyd-Max Gaussian (`c_lo = 9`, tỉ lệ `3.33:1`) và học tiếp trong QAT, không tràn `i16` trên ARM64 NEON, giải mã SWAR 1 nhịp trên Metal & `__dp4a` trên CUDA.

### Kết quả Tầng 1 (0 bước QAT — Zero-Shot) đã đo thực tế trên `Qwen/Qwen3-0.6B` (BF16 gốc: Val PPL = `29.28`)

| Phương pháp (đều đã qua Full SmoothQuant, **0 bước QAT**) | Avg SQNR | Cosine | `down_proj` SQNR | `o_proj` SQNR | Zero-Shot Val PPL |
|---|---:|---:|---:|---:|---:|
| `1.58-bit` cũ (`{-1, 0, +1}`) | `4.72 dB` | `0.8569` | `1.88 dB` | `5.40 dB` | `5,836,956.1` |
| `2.0-bit ParetoQ` (`{-3, -1, +1, +3}`) | `8.01 dB` | `0.9146` | `3.04 dB` | `8.22 dB` | `3,806,043.1` |
| `2g-noFWHT` (chỉ Group-128 + LUT) | `9.18 dB` | `0.9355` | `3.82 dB` | `8.82 dB` | `4,002,466.7` |
| `Combo Vàng 2g` RTN (`FWHT-128 + G128 + LUT`) | `12.40 dB` | `0.9588` | `11.87 dB` | `8.95 dB` | `3,558.3` *(1,640×)* |
| **Combo Vàng `2g` + GPTQ/LDLQ Hessian** | **`17.24 dB`** | **`0.9774`** | **`20.82 dB`** | **`12.08 dB`** | **`87.88`** *(tốt hơn **66,420×**, `0%` chậm đi!)* |

*(Trên Apple M2 Metal GPU, file `.bitnet` Zero-Shot `210.4 MB` vừa xuất ra chạy **`70–78 tok/s`** và sinh được tiếng Việt có ngữ pháp ngay cả khi chưa train 1 bước QAT nào!)*

---

## 2. Chuẩn bị môi trường trên máy RTX 4060 (hoặc máy GPU mới)

### 2.1. Clone / Pull nhánh mới nhất
```bash
# Nếu chưa có repo trên máy mới:
git clone -b research/bitlm-zero-v2 https://github.com/truonglv95/bitlm.git
cd bitlm

# Nếu đã clone rồi:
git pull origin research/bitlm-zero-v2
```

### 2.2. Cài thư viện Python (khuyến nghị tạo virtualenv)
```bash
python3 -m venv .venv
source .venv/bin/activate   # Trên Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets accelerate tokenizers huggingface_hub numpy
```

### 2.3. Kiểm tra nhanh CUDA & VRAM
```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', f'{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB' if torch.cuda.is_available() else '')"
```

---

## 3. Chạy kiểm chứng A/B/C/D trên RTX 4060 (8 GB VRAM)

Script `scripts/ablation_combo_vang.py` **tự động tải mẫu dữ liệu Anh + Việt + Code** nếu máy chưa có `data/qat_en_vi_code/`, chạy lần lượt:
- **Tầng 1:** Đo SQNR (dB), Cosine, và Zero-Shot Val PPL của 4 biến thể.
- **Tầng 2:** Chạy Mini-QAT giống hệt nhau (cùng seed, LR, batch, dữ liệu) cho `1.58-bit`, `ParetoQ 2.0-bit`, và `Combo Vàng 2g`.
- **Xuất file `.bitnet` (`BITNV704`)** vào thư mục `checkpoints/ablation_06b/`.

### 3.1. Chạy bản chuẩn trên RTX 4060 8 GB (có Online KL+CE, ~3–5 phút)
```bash
python3 scripts/ablation_combo_vang.py \
  --model Qwen/Qwen3-0.6B \
  --steps 100 \
  --use-kl
```
*(Mức dùng VRAM: ~5.0–5.5 GB trên RTX 4060.)*

### 3.2. Nếu máy RTX 4060 đang dùng màn hình / chỉ trống ~4–5 GB VRAM
Giảm micro-batch xuống `1` (tăng `grad-accum` lên `8` để giữ nguyên batch hiệu dụng):
```bash
python3 scripts/ablation_combo_vang.py \
  --model Qwen/Qwen3-0.6B \
  --steps 100 \
  --batch 1 \
  --grad-accum 8 \
  --use-kl
```
*(Hoặc bỏ cờ `--use-kl` để chạy CE-only chỉ tốn ~2.8 GB VRAM.)*

### 3.3. Chạy sâu hơn (250 bước) để thấy rõ độ bám sát BF16
```bash
python3 scripts/ablation_combo_vang.py \
  --model Qwen/Qwen3-0.6B \
  --steps 250 \
  --use-kl
```

### 3.4. (Tuỳ chọn) Build Rust Native CUDA & test sinh chữ thực tế ngay trên RTX 4060
Nếu máy có cài Rust (`cargo`) và CUDA Toolkit (`nvcc`):
```bash
cargo build --release --features cuda

# Chạy tự động cả Stage 1 + 2 + 3 (chat đối chứng 3 model trên Rust CUDA):
python3 scripts/ablation_combo_vang.py \
  --model Qwen/Qwen3-0.6B \
  --steps 100 \
  --use-kl \
  --run-rust
```

Hoặc tự chat / benchmark tốc độ thủ công với các file vừa xuất ra:
```bash
# Test bản Combo Vàng 2g + GPTQ/LDLQ trên RTX 4060 CUDA:
./target/release/bitlm v7-chat --load checkpoints/ablation_06b/qwen3_06b_2g_combovang_gptq.bitnet \
  --device cuda --prompt "Việt Nam là một quốc gia" --len 64 --temp 0.0

# So sánh với bản 1.58-bit cũ:
./target/release/bitlm v7-chat --load checkpoints/ablation_06b/qwen3_06b_158.bitnet \
  --device cuda --prompt "Việt Nam là một quốc gia" --len 64 --temp 0.0

# Đo tốc độ thuần trên RTX 4060 CUDA cho kiến trúc 4B Combo Vàng:
./target/release/bitlm v7-bench --device cuda --combo --swiglu \
  --d-model 2560 --layers 36 --heads 32 --kv-heads 8 --ffn 9728 \
  --experts 1 --top-k 1 --vocab 4096 --tokens 32
```

---

## 4. Cách đọc bảng kết quả & Tiêu chí Go / No-Go

Sau khi chạy xong, xem bảng `FINAL ABLATION SUMMARY` ở cuối log:
```text
FINAL ABLATION SUMMARY (Qwen/Qwen3-0.6B | BF16 Baseline Val PPL = XX.XX)
  1.58-bit Ternary     | Step0=... -> Mid=... -> Final=... | vs BF16: X.XXx (+...)
  2.0-bit ParetoQ      | Step0=... -> Mid=... -> Final=... | vs BF16: X.XXx (+...)
  Combo Vang 2g        | Step0=... -> Mid=... -> Final=... | vs BF16: X.XXx (+...)
```

- **GO (đáng thuê RTX 4090 / A100 train `Qwen3-4B`):**
  1. `Combo Vàng 2g` có **Val PPL cuối thấp hơn rõ rệt cả `1.58-bit` và `2.0-bit ParetoQ`** (giảm ít nhất **35–50% khoảng cách `PPL - BF16`** so với `1.58-bit`).
  2. Không có `NaN` / nổ gradient (`gn` giảm mượt, không có cảnh báo `skipped non-finite`).
  3. `LUT c_lo min/med/max` di chuyển ổn định quanh `[6..14]` (không bị dính cứng ở biên `3` hoặc `20`).
  4. Sinh chữ ở Stage 3 mạch lạc hơn hẳn `1.58-bit` trên cùng số bước train.
- **NO-GO (dừng lại tinh chỉnh trước khi thuê GPU):**
  - Nếu `Combo Vàng 2g` không vượt rõ `ParetoQ 2.0-bit` hoặc đường loss dao động → dán toàn bộ log lên để tinh chỉnh LR / `lut_ratio` / `SmoothQuant alpha` miễn phí trên RTX 4060 trước.

---

## 5. Lệnh Train Production `Qwen/Qwen3-4B` Combo Vàng (`--bits 2g`) khi đã GO

### 5.1. Trên 1× RTX 4090 (24 GB VRAM) — có `--gptq-init` (khuyên dùng!)
```bash
git pull origin research/bitlm-zero-v2
huggingface-cli login   # nếu muốn tự động push checkpoint lên HF

python3 scripts/bitlm_kl_qat.py \
  --model Qwen/Qwen3-4B \
  --bits 2g \
  --gptq-init \
  --gptq-seqs 64 \
  --data-dir data/qat_en_vi_code \
  --seq-len 512 \
  --steps 2500 \
  --warmup-q-steps 100 \
  --batch 1 \
  --grad-accum 16 \
  --lr 1.5e-4 \
  --min-lr 2.0e-5 \
  --kl-weight 1.0 \
  --ce-weight 0.2 \
  --kl-every 2 \
  --trim-non-en-vi \
  --out checkpoints/bitlm2g_qwen3_4b_combovang_gptq.bitnet \
  --hf-repo truonglv4/bitlm-unified-vi \
  --hf-subdir bitlm2g_qwen3_4b_combovang_gptq
```

### 5.2. Trên 1× A100 / L40S (48–80 GB VRAM — nhanh hơn ~3–4×)
```bash
python3 scripts/bitlm_kl_qat.py \
  --model Qwen/Qwen3-4B \
  --bits 2g \
  --gptq-init \
  --gptq-seqs 128 \
  --data-dir data/qat_en_vi_code \
  --seq-len 1024 \
  --steps 3000 \
  --warmup-q-steps 100 \
  --batch 2 \
  --grad-accum 8 \
  --lr 1.5e-4 \
  --min-lr 2.0e-5 \
  --kl-weight 1.0 \
  --ce-weight 0.2 \
  --kl-every 2 \
  --trim-non-en-vi \
  --out checkpoints/bitlm2g_qwen3_4b_combovang_gptq.bitnet \
  --hf-repo truonglv4/bitlm-unified-vi \
  --hf-subdir bitlm2g_qwen3_4b_combovang_gptq
```

### 5.3. Chạy file `.bitnet` sau khi train xong
- **Apple Silicon (M1/M2/M3/M4 Metal GPU — ~33 tok/s cho 4B, ~75 tok/s cho 0.6B trên M2):**
  ```bash
  cargo build --release --features gpu
  ./target/release/bitlm v7-chat --load checkpoints/bitlm2g_qwen3_4b_combovang_gptq.bitnet --device gpu
  ```
- **NVIDIA GPU (CUDA `__dp4a`):**
  ```bash
  cargo build --release --features cuda
  ./target/release/bitlm v7-chat --load checkpoints/bitlm2g_qwen3_4b_combovang_gptq.bitnet --device cuda
  ```
- **CPU thuần (0 thư viện ngoài, ARM64 NEON / x86_64):**
  ```bash
  cargo build --release
  ./target/release/bitlm v7-chat --load checkpoints/bitlm2g_qwen3_4b_combovang_gptq.bitnet --device cpu
  ```
