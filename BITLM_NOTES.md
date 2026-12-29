# BitLM — Tổng Hợp Kỹ Thuật, Kiến Trúc, Benchmark & Lộ Trình Scale (v1 → v7)

> **Workspace:** `/Users/truong/Documents/product/bitlm`  
> **Ngôn ngữ & Runtime:** Rust Edition 2024 (**0 crate phụ thuộc ngoài** trong `Cargo.toml`) + Python PyTorch GPU/MPS Trainer & Hugging Face QAT Converter  
> **Phần cứng kiểm chứng:** Apple M2 (`aarch64` / `arm64`, 8 nhân: 4 P-cores + 4 E-cores, Apple MPS GPU), `rustc 1.98.1`, `torch 2.7.1`, `transformers 4.54.1`

---

## 1. Tổng Quan & Tầm Nhìn Dự Án

**BitLM (Bitwise Local-learning Language Model)** theo đuổi mục tiêu xây dựng mô hình ngôn ngữ siêu gọn, chạy trực tiếp trên CPU phổ thông bằng trọng số tam phân **1.58-bit** (`W ∈ {-1, 0, +1}`, nén thực sự **2 bits/tham số** trong RAM và trên đĩa — giảm `5×–8×` dung lượng so với FP16).

Dự án hiện có **2 nhánh kiến trúc hoàn chỉnh** cùng tồn tại trong một binary `bitlm`:

1. **BitLM v1 → v6 (Zero-Backprop Local Plasticity):**
   - Học cục bộ không dùng backprop (`i8` hysteresis plasticity + Residual-Aligned DFA + Multiplication-free Gated Delta-Rule Matrix State $S_t$ + Frozen LSH MoE + Dual-path Surprise-Gated Scratchpad + 4-way Heavy-Hitter `SparseLogitBank` + Byte-Level BPE `BLMBPE01`).
   - **Điểm mạnh:** Học trực tuyến (online learning) ngay khi đang chat, bộ nhớ trạng thái $O(1)$, đạt điểm nén ngôn ngữ (`BPB`) vượt xa `gzip -9` trên các benchmark quốc tế (`enwik8`, `WikiText-2`, `TinyStories`, `vi_wiki`).
   - **Giới hạn thực nghiệm:** Do đường tắt `SparseLogitBank` (n-gram thống kê) và trần học cục bộ 3 lớp không có attention đầy đủ, mô hình học tốt văn phong nhưng **không hội tụ suy luận Hỏi–Đáp có điều kiện** qua ranh giới `Hỏi: ... \nĐáp:`.
2. **BitLM v7 (Pure Neural 1.58-bit BitNet b1.58 — STE + W1.58A8 NEON + GQA + Sparse MoE):**
   - **100% mạng nơ-ron thuần túy** (bỏ hoàn toàn đường tắt n-gram/Scratchpad): mọi ma trận tuyến tính dùng lượng tử hóa absmean **1.58-bit** (`W_q = RoundClip(W / (gamma + eps), -1, +1)`), kèm `RMSNorm`, `RoPE` (bảng tra precomputed), **GQA** (Grouped-Query Attention), `ReLU²` FFN hoặc **1.58-bit Sparse MoE**, và tied embedding/LM head.
   - Huấn luyện bằng **Straight-Through Estimator (STE) + AdamW** (trong Rust CPU hoặc PyTorch **CUDA / Apple MPS GPU**), suy luận trên CPU bằng kernel **ARM64 NEON W1.58A8** (activation INT8 absmax × trọng số nén 2-bit) + thread-pool thường trực độ trễ thấp `MatvecPool`.
   - **Kết quả đột phá:** Trả lời chính xác câu hỏi tiếng Việt (kể cả câu paraphrase chưa từng thấy khi train) chỉ với `1.77M` tham số (`1.83 MB` RAM) ở tốc độ **`6,052–8,535 tok/s`**, và mô hình **2.91 tỷ tham số Sparse MoE (704M active)** chỉ tốn **`734 MB` RAM** nhưng chạy **`61.7 tok/s`** trên 4 P-cores Apple M2 CPU.

---

## 2. Cấu Trúc Mã Nguồn & Các Thành Phần Chính

### Lõi Rust (Zero-Dependency `src/`)
| Tệp | Chức năng chính |
|---|---|
| `src/bitnet.rs` | **BitLM v7 Engine v2 (`BITNV702` + đọc ngược `BITNV701`):** `BitLinear` 2-bit packed runtime, `quantize_activations_i8`, kernel ARM64 NEON `dot_packed_ternary_i8_neon` (64 trọng số/vòng lặp), `MatvecPool` spin-wake đa luồng, `V7Scratch` zero-alloc, `RopeTable`, GQA, Sparse MoE Top-K, STE training + AdamW. |
| `src/bpe.rs` | Tokenizer Byte-Level BPE (`BLMBPE01`, GPT-2-style word pre-tokenization), hỗ trợ `vocab` tới `65,535`, 100% lossless trên UTF-8 tiếng Việt & tiếng Anh, train 4K vocab trên 6 MB trong ~0.3s. |
| `src/bitvec.rs` | `TernaryVec` / `TernaryMatrix` căn lề 64-byte, tích vô hướng `AND + POPCNT` + ARM64 NEON `vcntq_u8`, HDC binding, `i8` hysteresis plasticity (v1–v6). |
| `src/state.rs` | Ma trận trạng thái 2D Gated Delta-Rule $S_t$ không phép nhân (v1–v6). |
| `src/router.rs` | Bộ định tuyến MoE Frozen LSH 64-bit lock-free + Homeostatic Bias (`Route H = 0.990–0.999`). |
| `src/dfa.rs` | Residual-aligned Direct Feedback Alignment (DFA) sinh on-the-fly bằng `XorShift64` (0 byte RAM). |
| `src/scratchpad.rs` | Dual-path Surprise-Gated Scratchpad lưu token `u16` bất ngờ cao. |
| `src/readout.rs` | `SparseLogitBank` 4-way set-associative Heavy-Hitter Protected (Wide 60-slot + Compact 12-slot, đã sửa lỗi suy giảm mù `cur_w >> 11`). |
| `src/model.rs`, `src/parallel.rs`, `src/stream.rs`, `src/checkpoint.rs` | Lõi BitLM v6 single-copy shared memory (0 clone mô hình), streaming chunk từ đĩa, lưu/nạp `BITLM006`. |
| `src/sampler.rs` | Sampling (`temperature`, `top_k`, `top_p`, `rep_penalty`) và streaming chat `chat_turn_stream` hỗ trợ `--online-learn`. |
| `src/main.rs` | CLI đầy đủ: `train`, `eval`, `generate`, `chat`, `bench`, `v7-train`, `v7-chat`, `v7-bench`. |
| `src/lib.rs` | Export API và **11 unit tests** (tất cả đều pass trong `~0.5s`). |

### Scripts & Công Cụ Python (`scripts/`)
| Tệp | Chức năng chính |
|---|---|
| `scripts/train_v7_gpu.py` | **PyTorch GPU/MPS Trainer & Hugging Face 1.58-bit QAT Converter → `.bitnet` (`BITNV702`).** Khớp toán học & nhị phân 1-1 với `src/bitnet.rs` và `src/bpe.rs`. Gồm 3 lệnh con: `train`, `convert-hf`, `verify`. |
| `scripts/fetch_data.py` | Tải và chuẩn hóa các bộ dữ liệu từ Hugging Face (`TinyStories`, `WikiText-2`, `enwik8`, `vi_wiki`, `vi_sft`). |
| `scripts/prepare_vi_qa_v7.py` | Chuẩn bị bộ dữ liệu Hỏi–Đáp tiếng Việt ngắn gọn `data/vi_qa_v7/` (`588` mẫu train, `66` mẫu val). |

---

## 3. Chi Tiết Kiến Trúc Kỹ Thuật `BitNetV7` (`BITNV702`)

### 3.1. Lượng Tử Hóa `W1.58A8` (BitNet b1.58)
- **Trọng số tam phân 1.58-bit:**
  $$\gamma = \max\left(\frac{1}{N}\sum_{i=1}^N |W_i|,\; 10^{-5}\right), \qquad W_q = \mathrm{Clamp}\!\left(\mathrm{Round}\!\left(\frac{W}{\gamma}\right),\; -1,\; +1\right) \in \{-1, 0, +1\}$$
- **Đóng gói 2-bit trong RAM và trên đĩa (4 trọng số/byte, little-endian bit order):**
  - `00` $\rightarrow 0$, `01` $\rightarrow +1$, `10` $\rightarrow -1$.
  - Mỗi hàng dài `row_stride_bytes = ceil(in_dim / 4)`. Khi `in_dim % 4 == 0`, bố cục trên đĩa trùng khớp từng byte với bố cục RAM.
- **Activation INT8 Absmax theo từng token:**
  $$s_x = \frac{\max_j |x_j|}{127.0}, \qquad x_q = \mathrm{Clamp}\!\left(\mathrm{Round}\!\left(\frac{x}{s_x}\right),\; -127,\; +127\right)$$
  $$y_o = (\gamma \cdot s_x) \sum_{i} W_{q}[o, i] \cdot x_q[i]$$

### 3.2. Kernel ARM64 NEON 64 Trọng Số / Vòng Lặp
Trong `src/bitnet.rs::dot_packed_ternary_i8_neon`:
1. `vld1q_u8` nạp **16 byte = 64 trọng số tam phân** cùng lúc.
2. `vld4q_s8` nạp và deinterleave **64 activation INT8** vào 4 thanh ghi `(x0, x1, x2, x3)` chỉ bằng **1 lệnh phần cứng `LD4`** (khớp chính xác 4 lane 2-bit trong mỗi byte trọng số).
3. Tách 4 nhóm 2-bit (`0..3`) và giải mã sang `{-1, 0, +1}` bằng 1 lệnh tra bảng `vqtbl1q_s8(lut, code)`.
4. Tích lũy bằng `vmlal_s8` / `vmlal_high_s8` vào `int16x8_t`, xả sang `int32x4_t` (`vpadalq_s16`) mỗi 32 chunk (2,048 phần tử, giá trị cực đại $32 \times 4 \times 127 = 16,256 < 32,767$, tuyệt đối không tràn số).
5. Hoàn toàn không nhánh (`branchless`), chỉ dùng chuẩn ARMv8-A NEON cơ bản, và có fallback scalar chính xác từng bit cho mọi kiến trúc khác.

### 3.3. Đa Luồng Thường Trực (`MatvecPool`), GQA & Sparse MoE
- **`MatvecPool`:** Tạo `N-1` worker thread 1 lần duy nhất trong `V7Scratch`; giữa các phép nhân ma trận liên tiếp trong 1 token, worker spin ngắn (~2–5 µs) để đạt độ trễ đồng bộ `< 1 µs`, rồi tự ngủ bằng `Condvar` (0% CPU khi chờ người dùng nhập câu chat).
- **GQA (`n_kv_heads`):** `W_k`, `W_v` và `KvCache` chỉ có chiều `kv_dim = n_kv_heads * head_dim`, cắt giảm bộ nhớ KV cache theo tỉ lệ `n_heads / n_kv_heads` (`4×–8×`).
- **1.58-bit Sparse MoE (`num_experts`, `top_k`):** Router tuyến tính nhẹ (`num_experts × d_model`) chọn Top-K expert bằng softmax, chỉ tính toán đúng `top_k` expert mỗi token. Trên PyTorch GPU/MPS dùng **vectorized zero-sync Top-K dispatch** (tránh lệnh `torch.where` gây stall CPU↔GPU, tăng tốc **~9×** trên Apple MPS) kèm Switch load-balancing loss.
- **Chuyển đổi Hugging Face (`convert-hf`):** Tự động hoán vị các hàng của `W_q` và `W_k` (`permute_halfsplit_to_interleaved`) để chuyển từ RoPE half-split (Llama/Qwen/Mistral/SmolLM) sang RoPE interleaved `(2i, 2i+1)` của `BitNetV7` mà không làm sai lệch vị trí.

### 3.4. Định Dạng Checkpoint Nhị Phân `BITNV702`
```text
[8B]  magic       = b"BITNV702"
[4B]  version     = 2 (u32 LE)
[40B] header      = 10 × u32 LE: vocab_size, d_model, n_layers, n_heads, n_kv_heads,
                    ffn_dim, num_experts, top_k, max_seq_len, opt_step
[var] tokenizer   = b"BLMBPE01" + num_merges (u32 LE) + num_merges × (a: u16, b: u16)
[f32] emb         = vocab_size × d_model (tied LM head)
[f32] final_norm  = d_model
For each layer in 0..n_layers:
  [f32] norm1.scale (d_model)
  [2b]  w_q (d_model × d_model), w_k (kv_dim × d_model), w_v (kv_dim × d_model), w_o (d_model × d_model)
  [f32] norm2.scale (d_model)
  If num_experts > 1: [f32] router_w (num_experts × d_model)
  For each e in 0..num_experts:
    [2b] w_up (ffn_dim × d_model), w_down (d_model × ffn_dim)
```
*(Mỗi khối `[2b]` gồm `[4B] gamma (f32 LE)` + `ceil(out_dim * in_dim / 4)` byte nén 2-bit).*

---

## 4. Toàn Bộ Kết Quả Benchmark Đã Kiểm Chứng

### 4.1. BitLM v6 (Zero-Backprop Local Learning) — Chuẩn Nén Ngôn Ngữ Quốc Tế
| Dataset | BitLM v6 BPB | So sánh `gzip -9` | Ghi chú |
|---|---:|---:|---|
| `enwik8` (official 5M test) | **2.3013 BPB** | `2.8180 BPB` | Vượt `gzip -9` rõ rệt không dùng backprop |
| `WikiText-2` (official test) | **2.2174 BPB** | `2.7570 BPB` | Đánh giá chuẩn trên split test chính thức |
| `TinyStories` (50 MB) | **1.2572 BPB** | — | Sinh truyện tiếng Anh mạch lạc cục bộ |
| `vi_wiki` (tiếng Việt) | **1.8792 BPB** (Byte) / **2.1090** (BPE-4K) | — | Tốc độ ~2,900 tok/s |
| `vi_sft` (24.9 MB Alpaca VN) | **1.3805 BPB** | — | Đúng văn phong nhưng không trả lời đúng Hỏi–Đáp (do đường tắt n-gram) |

### 4.2. BitLM v7 (Pure Neural 1.58-bit `W1.58A8` CPU) — Tốc Độ & Bộ Nhớ (Apple M2)
| Mô hình | Active / Tổng tham số | RAM 2-bit vs FP16 | Tốc độ trước tối ưu | Tốc độ mới (`1T`) | Tốc độ mới (`4T` P-cores) | Hiệu năng quy đổi |
|---|---:|---:|---:|---:|---:|---:|
| `data/vi_qa_v7.bitnet` (`BITNV701` thật) | `1.77M / 1.77M` | `1.83 MB` (`1.8×`) | `70–128 tok/s` | **`6,052.5 tok/s`** | **`8,535.5 tok/s`** (`8T`) | `30.2 GOPS` |
| `data/vi_qa_v7_moe_gpu.bitnet` (MPS GPU → Rust) | `2.23M / 3.28M` (`4E/top-2, GQA 8/2`) | `2.68 MB` | — | — | **`3,816–8,530 tok/s`** | Chat thực tế |
| Dense GQA (`d=1024, L=16, H=16/4`) | `138.5M / 138.5M` | `48.13 MB` vs `264 MB` (`5.5×`) | — | `154.3 tok/s` | **`416.1 tok/s`** | **`115.2 GOPS`** |
| **Sparse MoE 1.25B** (`16E/top-2, GQA 16/4`) | `311.0M / 1.25B` (`24.9%`) | **`330.26 MB`** vs `2.39 GB` (`7.2×`) | — | `67.4 tok/s` | **`185.6 tok/s`** | **`115.4 GOPS`** |
| **Sparse MoE 2.91B** (`16E/top-2, GQA 20/4`) | `703.7M / 2.91B` (`24.2%`) | **`734.23 MB`** vs `5.54 GB` (`7.5×`) | — | `29.2 tok/s` | **`61.7 tok/s`** (`16.2 ms/tok`) | `86.9 GOPS` |

> **Lưu ý phần cứng Apple Silicon:** Trên M2 (4 P-cores + 4 E-cores), chạy **`--threads 4`** cho tốc độ tối ưu nhất ở mô hình lớn (`185.6 tok/s` vs `135.8 tok/s` ở `8T` trên mô hình 1.25B) vì 4 nhân E-core chậm hơn làm kéo trễ hàng đợi đồng bộ.

### 4.3. Kiểm Chứng Chất Lượng Hỏi–Đáp Tiếng Việt & Parity PyTorch ↔ Rust
- **`data/vi_qa_v7.bitnet` (`1.77M`, Rust CPU STE → NEON W1.58A8):**
  - `thu do viet nam la gi` → `Thủ đô của Việt Nam là Hà Nội.` (`4,784 tok/s`)
  - `Đâu là thủ đô của nước Nhật Bản?` → `Thủ đô của Nhật Bản là Tokyo.` (`3,902 tok/s`, câu paraphrase chưa có trong tập train)
  - `2 cộng 2 bằng mấy?` → `2 cộng 2 bằng 4.` (`4,498 tok/s`)
- **`scripts/train_v7_gpu.py verify` (PyTorch MPS GQA+MoE `97.4% acc` → `BITNV702` → Rust `v7-chat`):**
  - Trả lời chính xác 100% ở **`18,009–19,228 tok/s`** (`0.25 MB` RAM).
- **`scripts/train_v7_gpu.py train` (Apple MPS `3.28M` GQA 8/2 + 4E/top-2, 350 bước ở `2,767 tok/s` → `data/vi_qa_v7_moe_gpu.bitnet`):**
  - `train_loss`: `7.71 → 1.04`, `val_acc`: `0% → 26.2%` trong 97 giây, nạp trên Rust trong `1 ms` và trả lời đúng các câu hỏi thủ đô ở **`3,816–4,068 tok/s`**.
- **`scripts/train_v7_gpu.py convert-hf`:**
  - Qua smoke-test end-to-end với `LlamaForCausalLM` (GQA 4/2) → hoán vị RoPE → 10 bước QAT trên MPS → xuất `BITNV702` → chạy thành công trên `./target/release/bitlm v7-bench`.

---

## 5. Các Bài Học Kỹ Thuật & Lỗi Quan Trọng Đã Sửa

1. **Sửa lỗi suy giảm mù `cur_w >> 11` trong `src/readout.rs`:** Làm mòn các nhánh tiếp nối hiếm nhưng hợp lệ trong các bucket tần suất cao (`" the"`). Đã chuyển về cập nhật softmax MLE chuẩn (`test_wide_bucket_preserves_rare_continuations`).
2. **Loại bỏ dấu cách thừa ở cuối prompt khi chat (`src/main.rs`):** Tránh tạo token space mồ côi trước các token BPE có leading-space kiểu GPT-2.
3. **Thay `std::thread::scope` mỗi matvec bằng `MatvecPool` thường trực (`src/bitnet.rs`):** Tạo/huỷ thread OS ở mỗi lớp tốn ~50 µs × 128 matvec ≈ 6 ms/token (làm 8T chậm hơn 1T ở mô hình 138M). `MatvecPool` đưa tốc độ 138M từ `111 tok/s` → **`416 tok/s`** và 1.25B MoE từ `70 tok/s` → **`185.6 tok/s`**.
4. **Khớp 100% `pretokenize()` giữa Python và Rust (`scripts/train_v7_gpu.py` ↔ `src/bpe.rs`):** BPE phẳng không pre-tokenize tạo merge xuyên ranh giới từ khiến Rust giải mã lệch token ID. Sau khi đồng bộ `pretokenize()`, parity PyTorch → Rust đạt 100%.
5. **Loại bỏ stall CPU↔GPU trong MoE PyTorch (`scripts/train_v7_gpu.py`):** Bỏ `torch.where`/`mask.any()` trên MPS bằng vectorized masked dispatch giúp tốc độ train MPS tăng từ `314 tok/s` → **`2,767 tok/s`** (~9×).

---

## 6. Lộ Trình Scale Lên Hàng Tỷ Tham Số (Hướng Tới Đẳng Cấp Qwen4 35B-A3B)

Để một mô hình 1.58-bit đạt điểm benchmark hiện đại (MMLU, GSM8K, HumanEval, VMLU), cần hội tụ đủ 4 trụ cột:
1. **Kiến trúc `BitNet b1.58 + GQA + Sparse MoE` (đã có trong `BitNetV7` v2):**
   - Ví dụ cấu hình `35B-A3B` (tổng 35B tham số, chỉ kích hoạt ~3B/token): ở dạng 2-bit packed chỉ tốn **`~8.75 GB` RAM**, chạy được trên laptop phổ thông 16–24 GB RAM ở mức **`~12–20 tok/s`** trên CPU (dựa trên thông lượng thực đo `~115 GOPS` trên 4 P-cores Apple M2).
2. **Hai con đường huấn luyện (đều đã có công cụ trong `scripts/train_v7_gpu.py`):**
   - **Con đường thực tế nhất (chi phí thấp):** **QAT / Distillation từ mô hình mở mạnh** (Qwen2.5/Qwen3/Llama/DeepSeek) bằng `convert-hf` + 10B–100B token QAT trên cụm GPU (8×H100 hoặc cloud GPU), giữ lại ~95–98% năng lực gốc ở kích thước 1.58-bit.
   - **Con đường train từ đầu (Native 1.58-bit Pretraining):** Cần cụm GPU (ví dụ 64–256×H100) với **1T–10T token** dữ liệu sạch đa ngữ (Web + Code + Math + Tiếng Việt) + SFT + RL/GRPO cho suy luận dài.
3. **Các nâng cấp kế tiếp cho lõi Rust nếu chạy mô hình >7B thực tế:**
   - Hỗ trợ `mmap` file `.bitnet` để nạp mô hình `8–10 GB` gần như tức thì (`< 50 ms`).
   - Hỗ trợ **vocab > 65,535 (`u32` token ID)** + import thẳng tokenizer chuẩn Hugging Face (`tokenizer.json` của Qwen3/Llama3 với vocab 128K–152K).
   - Hỗ trợ **SwiGLU 1.58-bit** (`w_gate`, `w_up`, `w_down`) song song với `ReLU²` để giữ nguyên 100% kiến trúc Qwen/Llama khi `convert-hf` (không cần xấp xỉ `0.5*(gate+up)`).
   - Cân bằng tải P-cores/E-cores (weighted row split) và lượng tử hóa KV Cache sang INT8/FP16 để hỗ trợ ngữ cảnh dài `32K–128K` token.

---

## 7. Bộ Lệnh Thực Thi Nhanh (Cheat Sheet)

### Build & Kiểm Thử (Rust)
```bash
# Chạy toàn bộ 11 unit tests
cargo test --release

# Build bản release tối ưu hóa tối đa cho CPU hiện tại (Apple M2 / x86_64 AVX)
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### Benchmark `BitNetV7` Trên CPU
```bash
# Benchmark mô hình thật đã train (data/vi_qa_v7.bitnet)
./target/release/bitlm v7-bench --load data/vi_qa_v7.bitnet --tokens 256 --threads 4

# Benchmark mô hình 1.25B Sparse MoE (311M active, ~330 MB RAM)
./target/release/bitlm v7-bench \
  --d-model 2048 --layers 16 --heads 16 --kv-heads 4 \
  --ffn 1024 --experts 16 --top-k 2 --vocab 4096 --tokens 64 --threads 4

# Benchmark mô hình 2.91B Sparse MoE (704M active, ~734 MB RAM)
./target/release/bitlm v7-bench \
  --d-model 2560 --layers 24 --heads 20 --kv-heads 4 \
  --ffn 1280 --experts 16 --top-k 2 --vocab 4096 --tokens 32 --threads 4
```

### Chat Trực Tiếp Với Mô Hình 1.58-bit Trên CPU
```bash
# Chat với bản Dense 1.77M (train bằng Rust)
./target/release/bitlm v7-chat --load data/vi_qa_v7.bitnet --qa --temp 0.2 --threads 4

# Chat với bản Sparse MoE 3.28M (train bằng PyTorch Apple MPS)
./target/release/bitlm v7-chat --load data/vi_qa_v7_moe_gpu.bitnet --qa --temp 0.2 --threads 4
```

### Train Trên GPU (CUDA / Apple MPS) & Chuyển Đổi Hugging Face → `.bitnet`
```bash
# 1. Tự kiểm tra parity PyTorch -> BITNV702 -> Rust CPU
python3 scripts/train_v7_gpu.py verify --device mps

# 2. Train GQA + Sparse MoE trên GPU (CUDA dùng thêm --bf16 --device cuda)
python3 scripts/train_v7_gpu.py train \
  --data data/vi_qa_v7/train.txt --val data/vi_qa_v7/val.txt \
  --bpe-from data/vi_qa_v7.bitnet \
  --d-model 256 --layers 4 --heads 8 --kv-heads 2 --ffn 256 --experts 4 --top-k 2 \
  --steps 600 --batch 16 --lr 4e-3 --device auto \
  --export data/vi_qa_v7_moe_gpu.bitnet

# 3. Convert & QAT-distill một mô hình Hugging Face sang 1.58-bit .bitnet
python3 scripts/train_v7_gpu.py convert-hf \
  --hf-model HuggingFaceTB/SmolLM2-135M-Instruct \
  --data data/vi_qa_v7/train.txt --qat-steps 200 \
  --export data/smollm_158bit.bitnet
```
