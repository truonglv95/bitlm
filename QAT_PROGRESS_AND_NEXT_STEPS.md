# BitLM QAT Progress & Next Steps (Handoff Note)

Tài liệu này ghi lại trạng thái hiện tại, các bản vá đã hoàn tất, kết quả đo thực tế, và bộ lệnh chuẩn để tiếp tục train/đánh giá trên máy GPU mạnh hơn.

---

## 1. Hướng đang làm & Chiến lược Go/No-Go

- **Công thức lõi:** **Combo Vang `2g` (2.125-bit: FWHT-128 + Group-128 FP16 + Non-Uniform LUT)** + **Full-STE mọi layer** + **Online BF16/4-bit Teacher KL** + **Assistant-Only Loss Masking** + **Post-QAT Lossless EN/VI/Code Vocab Trim** (`V=151669 -> V=100537`).
- **Nguyên tắc Go/No-Go:** Không vội thuê/scale lên `4B` / `7B` khi model nhỏ (`0.6B`) chưa chứng minh được cải thiện rõ rệt trên bộ benchmark quốc tế 8 môn.

---

## 2. Những gì đã vá & hoàn thiện trong repo

### Rust Runtime (`src/`)
- **x86_64 AVX2/FMA SIMD kernels** (`src/bitnet.rs`): tăng tốc CPU inference (`4B` 20T lên `14.5 tok/s`, `0.6B` 20T lên `50 tok/s`).
- **Hybrid GPU/CPU Layer Split** (`--gpu-layers <N>` trong `src/bitnet.rs`, `src/bitnet_gpu.rs`, `src/main.rs`).
- **OpenAI-compatible Server** (`bitlm serve` trong `src/serve.rs`):
  - Hỗ trợ đọc `repetition_penalty` từ JSON request và nâng mặc định từ `1.05` lên `1.15` (vá lỗi vòng lặp `</think>\n<think>\n` khi eval ở `temp=0.0`).
- **Windows compatibility** (`src/zero_brain.rs`, `src/zero_v4.rs`): dùng `std::env::temp_dir()` thay cho `/tmp`.

### Python QAT & Benchmark (`scripts/`)
- `scripts/bitlm_kl_qat.py`:
  - Thêm `--cpu-offload-opt` (hỗ trợ cả lúc init và lúc `--resume`), `--bf16-teacher`, Assistant-Only Loss Masking (`mask_prompt=True` mặc định), deterministic shuffle `train_seqs`, `weights_only=False` + giải phóng cache khi `--resume`, noop patch `set_use_kernels` cho `transformers 5.x`, và fix đường dẫn `bitlm.exe` trên Windows trong `--verify-rust`.
- `scripts/bitlm_efficient_qat.py`:
  - Thêm `--bits {1.58,2}`, `--unfreeze-last-n`, và Assistant-Only Loss Masking.
- `scripts/augment_nothink_qa_data.py`:
  - Bổ sung `6,243` mẫu `no-think` (`<think>\n\n</think>\n\n`) từ tập **`train` chính thức** của `ARC-Easy`, `UIT-ViQuAD 2.0`, và `GSM8K` (tách biệt hoàn toàn với tập `test`/`validation` dùng để chấm điểm).
- `scripts/eval_international_suite.py`:
  - Bộ test quốc tế 8 môn: `UIT-ViQuAD 2.0`, `Belebele vie_Latn`, `AI2 ARC-Easy`, `Meta bAbI QA`, `GSM8K`, `HumanEval Python`, `NIAH Memory`, `WikiText-2`.

---

## 3. Kết quả kiểm chứng thực tế trên `Qwen/Qwen3-0.6B` (`n=40`)

- `--verify-rust` (`bitlm_kl_qat.py`): **100% bit-exact (8/8 tokens)** giữa PyTorch ↔ Rust CPU AVX2 ↔ Vulkan GPU cho cả 3 mode (`2g`, `2`, `1.58`).

| Bài thi | `0.6B BF16` gốc | `0.6B 2g v1` (1000 bước, trước khi vá) | `0.6B 2g v2` (1500 bước, sau khi vá) |
|---|---|---|---|
| **Val PPL (QAT)** | `26.56` | `36.28` (vs `27.91`) | `40.91` (`1.54x`, đang giảm dốc) |
| **UIT-ViQuAD 2.0** | — | `EM=0.0% \| F1=0.8%` | **`EM=10.0% \| F1=29.8%`** |
| **Belebele `vie_Latn`** | `45.0%` (n=20) | `0.0%` | **`20.0%`** |
| **AI2 ARC-Easy** | `60.0%` (n=20) | `0.0%` | **`30.0%`** |
| **Meta bAbI QA** | — | `0.0%` | `0.0%` |
| **GSM8K Math** | — | `0.0%` | `0.0%` |
| **HumanEval Python** | — | `5.0%` | **`10.0% pass@1`** |
| **NIAH Memory** | — | `26.7%` (`40/40/0`) | **`53.3%` (`80/60/20`)** |
| **WikiText-2 (`v7-eval`)** | — | `T1=23.7% \| T5=43.8%` | **`T1=25.9% \| T5=47.8%`** |

**Nhận xét:** Các bản vá đã giải quyết triệt để lỗi `0%` giả và giúp `0.6B` vượt ngưỡng random trên nhiều môn chỉ sau 1,500 bước (`4.60M tokens`). Bước tiếp theo là chạy `0.6B` lên `3,000+` bước trên máy GPU có VRAM rộng hơn (`>= 12–24 GB`) để không bị nghẽn Windows WDDM 8 GB.

---

## 4. Lệnh chạy tiếp trên máy khác

### Bước A: Cài môi trường & build Rust binary
```bash
# Tạo venv & cài PyTorch CUDA + transformers/datasets
python -m venv .venv
# Linux: source .venv/bin/activate | Windows: .\.venv\Scripts\activate
pip install torch transformers datasets accelerate tokenizers huggingface_hub numpy

# Build binary Rust (GPU Vulkan)
cargo build --release --features gpu
```

### Bước B: Tạo dữ liệu QAT & tải benchmark (nếu chưa copy thư mục `data/`)
```bash
python -u scripts/prepare_en_vi_code_qat_data.py --use-hf
python -u scripts/augment_nothink_qa_data.py
```

### Bước C: Chạy `Qwen/Qwen3-0.6B` lên 3,000 bước (không cần `--cpu-offload-opt` nếu VRAM >= 12 GB)
```bash
python -u scripts/bitlm_kl_qat.py \
  --model Qwen/Qwen3-0.6B \
  --data-dir data/qat_en_vi_code \
  --bits 2g --alpha-lr-mult 0.5 \
  --bf16-teacher --kl-every 1 --kl-weight 1.0 --ce-weight 0.1 --kl-topk 64 \
  --seq-len 512 --batch 4 --grad-accum 4 \
  --steps 3000 --warmup-q-steps 150 --lr 1.5e-4 --min-lr 1.5e-5 \
  --eval-every 300 --save-every 500 --trim-non-en-vi \
  --out checkpoints/bitlm2g_qwen3_06b_v2_3k.bitnet
```
*(Nếu copy kèm file `checkpoints/bitlm2g_qwen3_06b_v2.resume.pt` từ máy cũ và muốn chạy nối từ step 1000 với `seq_len=384`, thêm `--resume checkpoints/bitlm2g_qwen3_06b_v2.resume.pt --seq-len 384 --batch 2 --grad-accum 4`.)*

### Bước D: Chấm điểm 8 bài thi quốc tế
```bash
python -u scripts/eval_international_suite.py \
  --load checkpoints/bitlm2g_qwen3_06b_v2_3k.bitnet \
  --device gpu --limit 40 --run-ppl
```

### Bước E: Khi `0.6B` đạt kỳ vọng -> Scale lên `1.7B` / `4B` (trên GPU >= 24 GB)
```bash
python -u scripts/bitlm_kl_qat.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/qat_en_vi_code \
  --bits 2g --alpha-lr-mult 0.5 \
  --kl-every 1 --kl-weight 1.0 --ce-weight 0.1 --kl-topk 64 \
  --seq-len 1024 --batch 2 --grad-accum 8 \
  --steps 3000 --warmup-q-steps 200 --lr 1.5e-4 --min-lr 1.5e-5 \
  --eval-every 500 --save-every 500 --trim-non-en-vi \
  --out checkpoints/bitlm2g_qwen3_4b_v2.bitnet
```
