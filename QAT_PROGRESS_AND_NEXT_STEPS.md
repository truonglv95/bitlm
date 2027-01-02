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
python3 scripts/augment_nothink_qa_data.py --data-dir data/qat_en_vi_code_4b --viquad-limit 4000 --gsm8k-limit 2500

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/bitlm_kl_qat.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/qat_en_vi_code_4b \
  --bits 2g --gptq-init --gptq-seqs 64 --gptq-damp 0.01 \
  --alpha-lr-mult 0.5 --kl-every 2 --loss-chunk 128 \
  --seq-len 512 --batch 4 --grad-accum 4 \
  --steps 1000 --warmup-q-steps 40 --lr-warmup 60 \
  --lr 6e-5 --min-lr 8e-6 \
  --trim-non-en-vi --cpu-offload-opt --compile \
  --eval-every 250 --save-every 0 \
  --out checkpoints/bitlm2g_qwen3_4b_v4_gptq_1k.bitnet \
  --hf-repo truonglv4/bitlm-unified-vi \
  --hf-subdir bitlm2g_qwen3_4b_v4_gptq_1k
```

---

## 5. Kết quả thực nghiệm mới nhất (`0.6B v3 GPTQ 5k` & `4B Pilot`)

### 5.1. `Qwen/Qwen3-0.6B` Combo Vàng `2g` + GPTQ/LDLQ 5,000 steps (`222.65 MB`, sau bản vá Qwen3 `cl100k` BPE `7c0f320`)
- **QAT Val PPL:** `27.40` vs BF16 `21.31` (**`1.286×`**).
- **8 Bài thi Quốc tế (`n=50 / n=40`, Rust Native CUDA `__dp4a` nhanh gấp `2.68×` HF PyTorch BF16 — `101–127 tok/s`):**
  - `UIT-ViQuAD 2.0`: **`EM 14.0% | F1 33.9%`** vs BF16 `EM 12.0% | F1 35.1%` (**116.7% EM / 96.6% F1**)
  - `NIAH Memory (350–1050w)`: **`100.0%`** (`100/100/100`) vs BF16 `100.0%`
  - `Belebele vie_Latn`: **`28.0%`** vs BF16 `34.0%` (`82.4%`)
  - `AI2 ARC-Easy`: **`52.0%`** vs BF16 `76.0%` (`68.4%`)
  - `WikiText-2`: `BPB 1.5222 | Word PPL 229.4 | T1 32.1% | T5 54.1%` (trước khi vá Qwen3 BPE là `2296.9` — giảm **10×**!)

### 5.2. `Qwen/Qwen3-4B` Combo Vàng `2g` + GPTQ/LDLQ (`1.23 GB`)
- **Step-0 GPTQ/LDLQ (0 steps QAT!):** `Val PPL = 27.79` vs BF16 `17.71` (**`1.57×`** — ngang ngửa bản 1.58-bit cũ sau 5.2 giờ train 2,000 steps!).
- **Step-250 (chạy thử trước khi bổ sung `--no-think`):** `Val PPL = 17.54` vs BF16 `17.71` (**`0.99×`**), `WikiText-2 Word PPL = 83.6 | T1 = 36.6% | T5 = 60.4%`, tốc độ CUDA **`55 tok/s`**, giải đúng từng bước bài toán GSM8K (`16 - 7 = 9, 9 × $2 = $18`), nhưng gặp lỗi rò rỉ thẻ `</think>` & tràn đĩa ở bước lưu `.resume.pt` (xem Checklist mục 6 bên dưới).

---

## 6. Checklist Bắt Buộc Khi Scale Lên `4B` / `30B-A3B` / `35B-A3B` (Bài Học Thực Chiến — Không Lặp Lại Lỗi!)

| # | Lỗi đã gặp ở `0.6B` / `4B` | Nguyên nhân gốc rễ | Quy tắc bắt buộc khi scale lên `30B–35B` |
|---|---|---|---|
| **1** | **Rò rỉ thẻ `</think>` lặp vô hạn & không dừng `<|im_end|>`** (làm `ViQuAD EM=0%`, `ARC=34%`, `NIAH=46.7%` dù model hiểu đúng đáp án!) | `augment_nothink_qa_data.py` cũ hardcode `data/qat_en_vi_code` nên thư mục data mới `data/qat_en_vi_code_4b` **không có** mẫu `<think>\n\n</think>\n\n<short_answer><|im_end|>`! | **LUÔN chạy** `python3 scripts/augment_nothink_qa_data.py --data-dir <DATA_DIR>` trước khi train (giữ ~10–15% mẫu `--no-think` sạch từ tập TRAIN chính thức, 0% leak test). |
| **2** | **Tràn ổ đĩa crash ở bước lưu `.resume.pt`** (`RuntimeError: iostream error` tại `14.98 GB` trên `4B`) | Mỗi file `.resume.pt` nặng **`~4 bytes/param`** (`2B` BF16 weights + `2B` 8-bit AdamW states): `4B ≈ 15.6 GB`, **`35B ≈ 140 GB`!!** Trong khi file `.best.bitnet` 2.125-bit chỉ nặng `~1.23 GB` (`4B`) / **`~9.5 GB` (`35B`)**. | 1) Khi thuê máy cho `35B`, đặt ổ đĩa trống **>= `250 GB`** nếu muốn giữ `.resume.pt`, HOẶC truyền **`--save-every 0`** để chỉ xuất `.best.bitnet` và push thẳng lên HuggingFace.<br>2) `bitlm_kl_qat.py` (`2ad5e9d`) đã bọc `try/except` tự xóa `.resume.pt` hỏng và chạy tiếp không crash. |
| **3** | **Learning Rate quá cao phá format ChatML & dừng ngang ở đỉnh Cosine LR** | `0.6B` chịu được `lr=1.5e-4`, nhưng `4B` dùng `1e-4` dừng ở Step 250 (LR vẫn ở `9.1e-5`) làm loạn thẻ `</think>` và `<|im_end|>`. | Hạ đỉnh LR theo quy mô model + luôn chạy hết chu kỳ Cosine LR:<br>• `0.6B`: `--lr 1.5e-4 --min-lr 1.5e-5`<br>• `4B`: `--lr 6e-5 --min-lr 8e-6`<br>• **`30B–35B (MoE)`**: **`--lr 2e-5 .. 3e-5 --min-lr 3e-6 --alpha-lr-mult 0.5`** |
| **4** | **Micro-batch quá nhỏ (`--batch 2 --grad-accum 8`) chậm gấp 1.5×–2×** | Với `gradient_checkpointing`, mỗi microbatch lượng tử hóa 2× toàn bộ trọng số → `grad-accum=8` phải lượng tử hóa tới `16×/step` và gọi Teacher 4-bit quá nhiều lần. | Đẩy `--batch` lên mức cao nhất vừa khít VRAM (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), giảm `--grad-accum` tương ứng để giữ nguyên `toks/step`, và bật `--compile` + `--kl-every 2`. |
| **5** | **Đo benchmark mù mà không soi text output & không kiểm parity CPU/CUDA** | Tốn 10–15 phút chạy full suite mới thấy điểm thấp mà không biết do lỗi kernel, lỗi tokenizer hay lỗi format `</think>`. | **Trước khi chạy full 8 bài đo quốc tế**, LUÔN chạy script soi nhanh 15 giây kiểm tra: **(a) CPU == CUDA greedy parity**, và **(b) in text thực tế 1 mẫu ViQuAD + ARC + GSM8K** xem có thẻ `</think>` lạc / bị cắt `max_tokens` không. |
| **6** | **Pre-tokenization Qwen3 (`cl100k`) & cờ CLI** | `U32BpeTokenizer::encode` cũ không tách theo regex `cl100k` của Qwen3 khiến WikiText-2 Word PPL tệ gấp 10× (đã vá tại `7c0f320`). Ngoài ra `--bits 2g` đã bật sẵn FWHT-128 (không có cờ `--hadamard-128`). | Đảm bảo binary Rust trên máy GPU luôn build từ commit `>= 7c0f320` (`cargo build --release --features cuda`) và kiểm khớp cờ với `bitlm_kl_qat.py --help` trước khi chạy. |
| **7** | **Lưu ý riêng cho MoE `35B-A3B` (128 experts / top-8)** | Router weights (`mlp.gate`) cực nhạy với lượng tử hóa (phải giữ FP32/FP16 — `BITNV704` đã giữ FP32 `router_w` sẵn!). Ngoài ra GPTQ Hessian cần đủ calibration tokens (`--gptq-seqs 128..256`) để mọi expert đều có đủ mẫu `H = X^T X` khác 0 (tránh dead experts). | Khi chạy GPTQ/QAT cho `30B-A3B` / `35B-A3B`: tăng `--gptq-seqs 128` (hoặc `256`), giữ `router_w` FP32 nguyên bản, dùng `damp=0.05` nếu thấy expert hiếm bị ill-conditioned, và cân nhắc `H100/H200 (80–141 GB)` để không nghẽn PCIe `--cpu-offload-opt`. |
