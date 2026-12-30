# BitLM-Unified — Kiến Trúc, Công Thức Toán Học & Hướng Dẫn Huấn Luyện Đa Máy (100% Pure CPU | 0 Dense MatMul)

> **Trạng thái:** Đã triển khai & xác minh trên nhánh `research/bitlm-zero-v2` (`37/37` unit tests pass, `0` warnings, `0` external crates, `0` `unsafe`, `0` phép nhân ma trận dày `MatMul` ở cả Forward lẫn Backward).
> **Mã nguồn cốt lõi:** [`src/zero_wht_unified.rs`](src/zero_wht_unified.rs) · [`src/zero_v4.rs`](src/zero_v4.rs) · [`src/bpe.rs`](src/bpe.rs) · [`src/main.rs`](src/main.rs)

---

## 1. Tổng Quan Kiến Trúc `BitLM-Unified`

`BitLM-Unified` là kiến trúc mô hình ngôn ngữ thuần CPU thay thế toàn bộ các phép nhân ma trận dày `O(D²)` của Transformer (cả ở Attention, FFN lẫn Softmax đầu ra) bằng các phép toán **trực giao nhị phân (`FWHT`), truy cập bảng tra cứu siêu thưa `99.7%` (`Smooth3ResLut`), bộ nhớ ma trận 2D cập nhật thưa `O(4·D)` (`Sparse Top-4 2D WHT-DeltaNet`) và cây phân lớp ngữ nghĩa `O(log V)` (`Semantic-Clustered Binary Tree`)**.

Toàn bộ trọng số được học trực tiếp trên đa nhân CPU bằng **Exact Reverse-Mode Sparse BPTT** kết hợp **Lock-Free Hogwild! (`AtomicF32`)** và **Surprise-Gated Backprop**.

```text
Token Stream (cur = x_t, t-1, t-2)  [Byte-Level BPE-4096, 100% lossless UTF-8]
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 1. Multi-Tap Input Embedding + FWHT Mix                                   │
│    x^(0)_t = FWHT( E[cur] + 0.45 * s_m1 ⊙ E[t-1] + 0.22 * s_m2 ⊙ E[t-2] ) │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼   (Lặp qua EVERY layer l = 0 .. L-1 — Interleaved Time-Mix + Channel-Mix!)
┌───────────────────────────────────────────────────────────────────────────┐
│ SUB-BLOCK 1: Pre-RMSNorm Time-Mix (O(4·D) + O(D log D), 0 MatMul)         │
│   n_t = RMSNorm(x_t)                                                      │
│   ├── 1A. Selective Mamba WHT-SSM (nhớ chuỗi dài 1D):                     │
│   │       r_t = FWHT(s_rec ⊙ h_{t-1})                                     │
│   │       g_t = σ(α ⊙ n_t + β)                                            │
│   │       h_t = (1 - g_t) ⊙ r_t + g_t ⊙ n_t                               │
│   └── 1B. Sparse Top-4 2D WHT-DeltaNet (35,960 khóa/head, nhớ 2D):        │
│           q_t, k_t, v_t = SplitHalf-FWHT(n_t, n_{t-1}, n_{t-2})           │
│           S_t[:, k_j] = γ_h S_{t-1}[:, k_j] + β_h (v - S_{t-1} k) k_j     │
│           o_t = s_o ⊙ SplitHalf-FWHT( Σ_{j=0..3} S_t[:, q_j] · q_val[j] ) │
│   Residual: x_t ← x_t + (1/√(2L)) · (ssm_scale ⊙ h_t + delta_scale ⊙ o_t) │
├───────────────────────────────────────────────────────────────────────────┤
│ SUB-BLOCK 2: Pre-RMSNorm Channel-Mix (O(D log D) + O(1) LUT, 0 MatMul)    │
│   u_t = FWHT(s_c_in ⊙ RMSNorm(x_t))                                       │
│   y_t = Smooth3ResLut(u_t)     [4×4 + 16×16 + 64×64, C¹ Smoothstep]       │
│   Residual: x_t ← x_t + (1/√(2L)) · (s_c_out ⊙ FWHT(y_t))                 │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 3. Final RMSNorm + O(log V) Semantic-Clustered Binary Tree Softmax        │
│    z_t = RMSNorm(x^(L)_t)                                                 │
│    P(v | z_t) = Π_{(nid, bit) ∈ path(v)} σ((2·bit-1)(w_nid·z_t/√D + b))   │
│    Đảm bảo chính xác tuyệt đối: Σ_{v=0}^{V-1} P(v | z_t) ≡ 1.000000       │
└───────────────────────────────────────────────────────────────────────────┘
        │
        ▼ (Tùy chọn ở tầng Chat / Suy luận)
┌───────────────────────────────────────────────────────────────────────────┐
│ 4. Trí Nhớ Ngoài Lõi 0-MatMul: `.zero3` (Delta-Varint Paged Brain)        │
│    + `Kanerva SDM` (1-shot /add) -> nạp vào `[MEM] ... [/MEM]` (< 4 ms)   │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Toàn Bộ Công Thức Toán Học (Forward & Exact Backward)

### 2.1. Biến Đổi Trực Giao Tự Liên Hợp (`FWHT`) — Thay Thế Ma Trận Chiếu

Thay vì nhân ma trận $y = W x$ tốn $O(D^2)$ phép nhân dấu phẩy động, mọi phép trộn chiều trong `BitLM-Unified` dùng **Fast Walsh–Hadamard Transform chuẩn hóa**:

$$H_D = \frac{1}{\sqrt{D}} \begin{pmatrix} H_{D/2} & H_{D/2} \\ H_{D/2} & -H_{D/2} \end{pmatrix}, \qquad H_D^\top = H_D, \qquad H_D^2 = I_D$$

Khi kết hợp với vector dấu ngẫu nhiên cố định $s \in \{-1, +1\}^D$ sinh tất định từ `seed`:

- **Forward:** $y = H_D (s \odot x)$ — chỉ tốn $D \log_2 D$ phép **cộng/trừ** (0 phép nhân ma trận!).
- **Backward (chính xác tuyệt đối do $H_D^\top = H_D$):**
  $$\frac{\partial L}{\partial x} = s \odot H_D\!\left(\frac{\partial L}{\partial y}\right)$$

---

### 2.2. Pre-RMSNorm & DeepNorm Residual Scaling

Để tránh sập biên độ ở độ sâu $L = 4, 8$ (vấn đề đã phát hiện ở Bài Test 10 với RevNet không chuẩn hóa), mọi tiểu khối đều dùng **Pre-RMSNorm** và hệ số DeepNorm $r_s = \frac{1}{\sqrt{2L}}$:

- **Forward:**
  $$\text{inv\_rms} = \left(\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \varepsilon\right)^{-1/2}, \qquad y = \text{inv\_rms} \cdot x \quad (\varepsilon = 10^{-4})$$
- **Exact Backward Jacobian:**
  $$\frac{\partial L}{\partial x_i} = \text{inv\_rms} \cdot \left( g_i - y_i \cdot \frac{1}{D}\sum_{j=1}^{D} g_j y_j \right), \qquad g = \frac{\partial L}{\partial y}$$

---

### 2.3. Tầng Đầu Vào (Multi-Tap Input Mixing)

Với bộ 3 token liền kề $(c_t, c_{t-1}, c_{t-2})$ và bảng nhúng $E \in \mathbb{R}^{V \times D}$:

$$x^{(0)}_t = H_D\!\left(E[c_t] + 0.45 \cdot s_{m1} \odot E[c_{t-1}] + 0.22 \cdot s_{m2} \odot E[c_{t-2}]\right)$$

Lan truyền ngược qua $H_D^\top = H_D$ cho phép cập nhật trực tiếp đồng thời cả 3 hàng $E[c_t], E[c_{t-1}], E[c_{t-2}]$ trong $O(D)$.

---

### 2.4. Sub-Block 1A: Selective Mamba `WHT-SSM` (Chuỗi 1D, Exact Chunk BPTT `T = 16`)

Ở mỗi tầng $l$, đầu vào đã chuẩn hóa là $n_t = \text{RMSNorm}(x_t)$:

- **Forward:**
  $$r_t = H_D(s_{\text{rec}} \odot h_{t-1})$$
  $$g_t = \sigma(\alpha \odot n_t + \beta), \qquad \sigma(u) = \frac{1}{1 + e^{-\text{clamp}(u, -14, 14)}}$$
  $$h_t = (1 - g_t) \odot r_t + g_t \odot n_t$$
  - Khởi tạo $\alpha_i = 0$ và $\beta_i$ theo phân bố đa thang thời gian giảm dần theo tầng $l$ (tầng thấp nhớ cú pháp ngắn, tầng cao nhớ mạch ngữ cảnh dài).

- **Exact Chunk BPTT Backward ($t = T-1 \to 0$):**
  Đặt $g_{h,t} = g_{\text{out},t} \cdot r_s \cdot \text{ssm\_scale} + \delta h_{\text{carry}}$:
  $$d_{\text{logit},t} = g_{h,t} \odot (n_t - r_t) \odot g_t \odot (1 - g_t)$$
  $$\frac{\partial L}{\partial n_t} \mathrel{+}= g_t \odot g_{h,t} + d_{\text{logit},t} \odot \alpha$$
  $$\frac{\partial L}{\partial \alpha} = d_{\text{logit},t} \odot n_t, \qquad \frac{\partial L}{\partial \beta} = d_{\text{logit},t}$$
  $$\delta h_{\text{carry}} \leftarrow s_{\text{rec}} \odot H_D\!\left((1 - g_t) \odot g_{h,t}\right)$$

---

### 2.5. Sub-Block 1B: Sparse Top-4 `32×32` 2D `WHT-DeltaNet` — Full Differentiable `Q + K + V + S_t + β` BPTT!

Đây là bộ nhớ liên kết 2D thay thế Attention với kích thước mỗi head $d_h = 32$, số head $H = D / 32$, độ thưa khóa/truy vấn $K = 4$ (tạo $\binom{32}{4} = 35{,}960$ địa chỉ khóa trực giao mỗi head — gấp `2,247×` số chiều đầu vào mà chỉ tốn `O(4·D)` phép tính!).

#### A. Split-Half WHT Isolation (Cách ly hoàn toàn 1-Token Heads & Bigram Heads)
Chia vector $D$ chiều làm 2 nửa $I_0 = [0, D/2)$ (cảm ứng 1-token) và $I_1 = [D/2, D)$ (cảm ứng bigram):
- **Nửa $I_0$:**
  $$\tilde{q} = H_{D/2}(s_{qk} \odot n_t), \qquad \tilde{k} = H_{D/2}(s_{qk} \odot n_{t-1}), \qquad v = H_{D/2}(s_v \odot n_t)$$
- **Nửa $I_1$:**
  $$\tilde{q} = H_{D/2}\!\left(s_{qk} \odot (n_t + 0.5\, s_{bi} \odot n_{t-1})\right), \quad \tilde{k} = H_{D/2}\!\left(s_{qk} \odot (n_{t-1} + 0.5\, s_{bi} \odot n_{t-2})\right), \quad v = H_{D/2}(s_v \odot n_t)$$

#### B. Chọn Top-4 Thưa & Chuẩn Hóa Cầu L2
Trên mỗi head $h \in \{0, \dots, H-1\}$ (khối con $32$ chiều), lấy đúng $K = 4$ chỉ số lớn nhất phân biệt $c_0, c_1, c_2, c_3$:
$$u_j = \max(a_{c_j},\; 0.05), \qquad \text{inv\_norm} = \left(\sum_{j=0}^{3} u_j^2\right)^{-1/2}, \qquad \hat{a}_j = u_j \cdot \text{inv\_norm}$$
Áp dụng cho cả khóa $(k_{\text{idx}}, k_{\text{val}})$ và truy vấn $(q_{\text{idx}}, q_{\text{val}})$.

#### C. Delta-Rule Write & Read trên Ma Trận Trạng Thái $S^{(h)}_t \in \mathbb{R}^{32 \times 32}$
Với hệ số suy hao $\gamma_h \in [0.975, 0.997]$ và tốc độ ghi học được theo từng head $\beta_h = \sigma(\text{delta\_beta\_logit}_h)$ (khởi tạo $\text{logit} = 0.20 \Rightarrow \beta_h \approx 0.55$):

1. **Dự đoán giá trị cũ đã lưu tại khóa $k_t$:**
   $$\hat{v}^{(h)}_t = \sum_{j=0}^{3} S^{(h)}_{t-1}[:, k_{\text{idx}}[j]] \cdot k_{\text{val}}[j]$$
2. **Sai số Delta-Rule:**
   $$\text{diff}^{(h)}_t = v^{(h)}_t - \hat{v}^{(h)}_t$$
3. **Cập nhật CHỈ 4 cột đang bật ($c = k_{\text{idx}}[j]$), 28 cột còn lại giữ nguyên $O(0)$:**
   $$S^{(h)}_t[:, c] = \text{clamp}\!\left(\gamma_h \cdot S^{(h)}_{t-1}[:, c] + \beta_h \cdot \text{diff}^{(h)}_t \cdot k_{\text{val}}[j],\; -3.0,\; 3.0\right)$$
4. **Đọc 4 cột theo truy vấn $q_t$ & chiếu ngược ra không gian chung:**
   $$o^{(h)}_t = \sum_{j=0}^{3} S^{(h)}_t[:, q_{\text{idx}}[j]] \cdot q_{\text{val}}[j], \qquad o_{\text{out},t} = s_o \odot \text{SplitHalf-}H_{D/2}(o_t)$$

#### D. Exact Sparse Reverse-Mode Matrix-State BPTT ($t = \text{last\_t} \to 0$, `O(4·D)`/bước!)
Duy trì ma trận gradient ngược $dS^{(h)} \in \mathbb{R}^{32 \times 32}$ (chỉ `64 KB` ở `D=512`, nằm gọn trong L1/L2 cache!) khởi tạo bằng $0$ ở cuối chunk $T=16$, cùng 2 bộ đệm trễ `dn_delay1`, `dn_delay2` cho gradient hướng về $n_{t-1}$ và $n_{t-2}$:

1. **Lan truyền ngược bước ĐỌC (`Read Backward`):**
   Với $do_t = \text{SplitHalf-}H_{D/2}(g_t \cdot r_s \cdot \text{delta\_scale} \odot s_o)$:
   $$dq_{\text{raw}}[j] = \langle do^{(h)}_t,\; S^{(h)}_t[:, q_{\text{idx}}[j]] \rangle$$
   $$dS^{(h)}[:, q_{\text{idx}}[j]] \leftarrow \text{clamp}\!\left(dS^{(h)}[:, q_{\text{idx}}[j]] + do^{(h)}_t \cdot q_{\text{val}}[j],\; -6,\; 6\right)$$
   Áp dụng Jacobian chuẩn hóa L2 + mặt nạ `raw > 0.05`:
   $$dq_{\text{in}}[j] = \mathbf{1}_{q_{\text{raw}} > 0.05} \cdot \left(dq_{\text{raw}}[j] - q_{\text{val}}[j] \sum_{m=0}^{3} dq_{\text{raw}}[m]\, q_{\text{val}}[m]\right) \cdot q_{\text{inv\_norm}}$$
   Chiếu ngược qua $\text{SplitHalf-}H_{D/2}$ cộng vào $dn_t$ (và cộng $0.5\, s_{bi}$ vào `dn_delay1` ở nửa bigram $I_1$).

2. **Lan truyền ngược bước GHI (`Delta-Rule Write Backward`):**
   Đặt $d_{\text{eff}}[r, j] = dS^{(h)}[r, k_{\text{idx}}[j]] \cdot \mathbf{1}_{|S_{\text{raw}}| < 3.0}$ (dùng `sat_mask` 32-bit lưu ở Forward):
   - **Gradient vào Giá trị $v_t$ (và $-\hat{v}_t$):**
     $$dv^{(h)}_t[r] = \sum_{j=0}^{3} \beta_h \cdot d_{\text{eff}}[r, j] \cdot k_{\text{val}}[j]$$
   - **Gradient vào tốc độ ghi $\beta_h$ (học theo từng head!):**
     $$\frac{\partial L}{\partial \text{delta\_beta\_logit}_h} = \beta_h (1 - \beta_h) \sum_{j=0}^{3} \langle d_{\text{eff}}[:, j],\; \text{diff}^{(h)}_t \rangle \cdot k_{\text{val}}[j]$$
   - **Gradient vào Khóa $k_t$ (gồm cả nhánh ghi trực tiếp $+\beta_h \text{diff} \cdot k$ lẫn nhánh xóa $-\hat{v} = -S_{t-1} k$):**
     $$dk_{\text{raw}}[j] = \beta_h \langle d_{\text{eff}}[:, j],\; \text{diff}^{(h)}_t \rangle - \langle dv^{(h)}_t,\; S^{(h)}_{t-1}[:, k_{\text{idx}}[j]] \rangle$$
     Qua Jacobian L2-norm + `raw > 0.05` → $dk_{\text{in}}[j]$, rồi $\text{SplitHalf-}H_{D/2}$ cộng vào `dn_delay1` ($n_{t-1}$) và `dn_delay2` ($n_{t-2}$ ở nửa $I_1$)!
   - **Truyền ngược trạng thái ma trận $dS_t \to dS_{t-1}$ CHỈ trên 4 cột $c = k_{\text{idx}}[j]$ (28 cột khác giữ nguyên $O(0)$!):**
     $$dS^{(h)}_{t-1}[:, c] = \text{clamp}\!\left(\gamma_h \cdot d_{\text{eff}}[:, j] - dv^{(h)}_t \cdot k_{\text{val}}[j],\; -6,\; 6\right)$$
   - Chiếu ngược $dv_t$ qua $\text{SplitHalf-}H_{D/2}$ và $s_v$ cộng trực tiếp vào $dn_t$!

> **Kiểm chứng độ chính xác:** Unit test `test_deltanet_full_qkv_beta_bptt_finite_diff` so sánh gradient giải tích trên với sai phân hữu hạn $\varepsilon = 2\times 10^{-4}$ trên chuỗi $T = 6$ bước đạt **`cos > 0.999`** và **`median_err < 3e-3`** cho cả `x[0]` (khóa $k$), `x[1]` (giá trị $v$), `x[5]` (truy vấn $q$) và toàn bộ `delta_beta_logit[h]`.

---

### 2.6. Sub-Block 2: `Smooth3ResLut` (`4×4 + 16×16 + 64×64`, `99.7%` Sparse, `C¹` Smoothstep)

Thay thế hoàn toàn lớp FFN dày `O(8 D²)` bằng $D/2$ nhóm bảng tra cứu 2D đa phân giải ($R \in \{4, 16, 64\}$). Mỗi cặp chiều $(u_{2g}, u_{2g+1}) = (H_D(s_{c,\text{in}} \odot \text{RMSNorm}(x)))_{2g..2g+1}$:

1. **Nén mượt về $(0, 1)$:**
   $$s(t) = \frac{1}{2}\!\left(1 + \frac{t}{1 + |t|}\right), \qquad s'(t) = \frac{1}{2(1 + |t|)^2}$$
2. **Nội suy song tuyến tính bậc ba $C^1$ (Cubic Hermite Smoothstep — đạo hàm liên tục qua ranh giới ô!):**
   Với $p_x = s(u_{2g})(R-1)$, $i_x = \lfloor p_x \rfloor$, $f_x = p_x - i_x$:
   $$\phi(f) = f^2(3 - 2f), \qquad \phi'(f) = 6f(1 - f)$$
   $$y_R = (1-\phi_x)(1-\phi_y) T_{00} + \phi_x(1-\phi_y) T_{10} + (1-\phi_x)\phi_y T_{01} + \phi_x\phi_y T_{11}$$
   $$y_{\text{LUT}} = y_{4\times 4} + y_{16\times 16} + y_{64\times 64}$$
3. **Cập nhật siêu thưa (`O(1)` = chỉ 12 ô / nhóm / bước!):**
   - Gradient tham số bảng: $\frac{\partial L}{\partial T_{ab}} = w_{ab} \cdot g_{\text{out}}$ (giữ chính xác $100\%$ trên cả 3 độ phân giải; dùng `rms_update_pair` dùng chung 1 biến `sq` cho mỗi cặp `[f32; 2]` để tiết kiệm `33%` RAM/băng thông).
   - Gradient tọa độ vào $u$: lưới `4×4` và `16×16` dùng hệ số $1.0$, còn lưới siêu mịn `64×64` **giảm chấn tọa độ `0.08×`** (`coord_damp = 0.08`) để tránh hệ số $R - 1 = 63$ gây bùng nổ gradient.

---

### 2.7. Đầu Ra `O(log V)` Semantic-Clustered Binary Tree Softmax

Thay vì nhân ma trận Softmax dày $O(V \cdot D)$ (`4096 × 512 = 2.1M` phép nhân/token), từ vựng $V = 4096$ được tổ chức thành cây nhị phân ngữ nghĩa xây trong `< 0.5s` trên CPU:

1. **Nhúng ngữ cảnh phân phối 64 chiều (0-MatMul):** tích lũy vector dấu trực giao của token trái/phải $(t-1, t+1)$ rồi chuẩn hóa L2 lên mặt cầu đơn vị.
2. **Phân đôi K-Means cầu cân bằng `[30%, 70%]` có bảo vệ tần suất:** nếu 1 token chiếm $\ge 38\%$ khối lượng nút thì tách thành lá nông ngay (giữ độ sâu trung bình $\approx 10.7 - 11.4$ như Huffman), phần còn lại phân đôi theo trục 2-means cầu `(c0 - c1)` trong khoảng cân bằng `[30%, 70%]` (đảm bảo độ sâu tối đa $\le 20$).
3. **Xác suất chính xác chuẩn hóa tuyệt đối:**
   $$\log P(v \mid z) = \sum_{(n, b) \in \text{path}(v)} \log \sigma\!\left((2b - 1)\left(\frac{w_n \cdot z}{\sqrt{D}} + b_n\right)\right), \qquad \sum_{v=0}^{V-1} P(v \mid z) \equiv 1.000000$$
4. **Suy luận Exact Top-K:** dùng thuật toán **Best-First Branch-and-Bound (`BinaryHeap`)** mở rộng ít hơn ~120 nút để lấy đúng Top-K có xác suất cao nhất (khớp tuyệt đối với brute-force trên toàn bộ $V$ từ!).

---

### 2.8. Tối Ưu Hóa Đa Nhân CPU (`AtomicF32` Hogwild! + Surprise-Gated Backprop)

- **100% Safe Lock-Free Hogwild!:** mọi tham số và bộ tích lũy `sq` đều là `AtomicF32(AtomicU32)` (`Ordering::Relaxed`). Do bảng LUT thưa `99.7%`, 8 luồng CPU gần như **không bao giờ va chạm ô nhớ**, đạt hiệu suất song song `91.8%` trên 4 P-core và `4.1×` trên 8 nhân M2 mà **không mất BPB**.
- **RMSProp nhanh không nhánh (`rms_update_fast`):**
  $$g_c = \text{clamp}(g, -3, 3), \quad s_t = \text{clamp}(0.998\, s_{t-1} + 0.002\, g_c^2,\; 10^{-4},\; 10^4)$$
  $$\theta_t = \text{clamp}\!\left(\theta_{t-1}\cdot(1 - \text{wd}) - \text{clamp}\!\left(\frac{\eta\, g_c}{\sqrt{s_t} + 10^{-2}},\; -0.08,\; 0.08\right),\; -\text{clip},\; \text{clip}\right)$$
- **Surprise-Gated Backprop:** nếu token mục tiêu đã được dự đoán với $P(\text{target} \mid z) \ge \tau_{\text{skip}}$ (mặc định `0.70`), bỏ qua tiêm gradient loss ở bước đó (chỉ giữ nguyên lan truyền ngược BPTT từ các bước khó phía sau).

---

### 2.9. Trí Nhớ Ngoài Lõi 0-MatMul (`.zero3` + `Kanerva SDM`)

Trong `unified-chat`, tri thức sự kiện dài hạn được tách khỏi trọng số nơ-ron:
- **`.zero3` (`BITZ0301`, [`src/zero_v4.rs`](src/zero_v4.rs)):** chỉ mục đảo khái niệm nén Delta-LEB128 Varint + bảng byte-offset trỏ thẳng file văn bản gốc + re-rank Top-40 bằng fingerprint trên đĩa (`Zero3Brain::query_text`, truy xuất 343K–1.25M tài liệu trong **0.3–3.6 ms**, `0` MatMul).
- **`KanervaSdm` (`dim=4096, k=48`):** lưu tức thì 1-shot các sự kiện từ `--doc` hoặc lệnh `/add <fact>`.
- Bằng chứng tìm được đưa thẳng vào `[MEM] ... [/MEM]\nHỏi: <q>\nĐáp:` để `2D WHT-DeltaNet` đọc và tổng hợp câu trả lời.

---

## 3. Định Dạng Checkpoint Nhị Phân `.unified` (`BLMUNIF1`)

Checkpoint được lưu **nguyên tử** (ghi vào `<path>.unified.tmp`, `flush`, sau đó `fs::rename`) để có thể tạm dừng / chuyển sang máy khác (macOS ↔ Linux ↔ Windows, mọi kiến trúc little-endian) và tiếp tục train **khớp bit-exact**:

| Khu vực | Nội dung | Ghi chú |
| :--- | :--- | :--- |
| **Header (61 B, v2)** | `magic="BLMUNIF1"`, `version=2` *(v1 backward-compatible)*, `dim`, `n_layers`, `vocab_size`, `seed`, `tokens_seen`, `data_cursor`, `best_bpb`, `include_optim (0/1)`, `l1_window (u32)` | `seed` tái tạo tất định toàn bộ vector dấu `±1` và `gamma`; `l1_window=0` tương thích ngược hoàn toàn với file v1 |
| **Tokenizer** | `BpeTokenizer` (`BLMBPE01`, danh sách merges `u16`) | 100% lossless UTF-8 |
| **Output Tree** | `root`, `n_nodes`, `avg_depth`, bảng `(left, right, init_bias)` | Tái tạo chính xác `paths` & xác suất cây |
| **Embeddings** | `in_emb` (`V × D f32`) + `[in_sq]` | Little-endian `f32`, ghi theo khối 64 KB |
| **Layers `0..L-1`** | `gate_alpha/beta`, `ssm_scale`, `delta_scale`, `delta_beta_logit`, `[attn_log2_tau, attn_sink_bias, attn_scale khi l1_window>0]` + `[_sq]`, `Smooth3ResLut (c/m/u_val + [_sq])` | Toàn bộ trạng thái RMSProp được giữ nguyên |
| **Output Head** | `out_w` (`(V-1)×D`), `out_b` (`V-1`) + `[_sq]` | Lưu kèm bản `.best.unified` khi đạt `best_bpb` mới |

**Dung lượng & tốc độ lưu/nạp thực đo (trên Apple M2):**

| Cấu hình | Tổng tham số | Dung lượng `.unified` (có RMSProp) | Dung lượng chỉ suy luận | Thời gian nạp |
| :--- | ---: | ---: | ---: | ---: |
| `D=512, L=2, V=4096` | `8.67M` | **`57.7 MB`** | `~34.7 MB` | **`0.02 – 0.03s`** |
| `D=512, L=4, V=4096` | `13.15M` | **`~85 MB`** | `~52.6 MB` | **`~0.05s`** |
| `D=1024, L=4, V=4096` | `~26.3M` | **`~170 MB`** | `~105 MB` | **`~0.10s`** |

---

## 4. Lịch Sử Tiến Hóa Thực Nghiệm (Apples-to-Apples trên `data/vi_wiki/val.txt`, 200 KB unseen)

Tất cả các phép đo BPB bên dưới đều thỏa mãn chuẩn xác suất nghiêm ngặt $\sum_{v} P(v) \equiv 1.000000$:

| Thế hệ / Bài Test | Kiến trúc (100% CPU, 0 Dense MatMul) | Params | Pure BPB | +FW BPB | Top-1 | Top-5 | Tốc độ Train (8 nhân M2) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test 6 (0-BP) | `BitLM-WHT-LUT v2` (Byte-level, InfoNCE) | Sparse | `2.610` | — | — | — | `438 KB/s` (1 nhân) |
| Test 7 (0-BP) | `BitLM-WHT-LM v3` (Word + Fast-Weight) | Sparse | `1.555` | — | `24.5%` | `41.8%` | `34,000 tok/s` |
| Test 9 (`SparseBP v1`) | `Rev-WHT` + `16×16` LUT + Huffman | `2.24M` | `1.862` | `1.686` | `12.6%` | `26.5%` | `141K tok/s` (`D=128`) |
| Test 10 (`SparseBP v2`) | `Mamba-WHT-SSM` + `64×64` LUT (`D=512 L=2`) | `8.67M` | `1.725` | `1.580` | `14.5%` | `29.6%` | `~28K tok/s` |
| Test 10 (`L=4` sập) | RevNet không chuẩn hóa (`D=512 L=4`) | `13.15M` | `1.867` | — | — | — | Sập độ sâu |
| Test 11 (`SparseBP v3`) | Pre-RMSNorm + `C¹` Smoothstep + L0 `2D DeltaNet` (`L=2`) | `8.67M` | `1.670` | `1.537` | `15.2%` | `30.9%` | `26,637 tok/s` |
| Test 12 (`12-A1`) | Interleaved `2D DeltaNet` mọi tầng + Huffman (`L=2`) | `8.67M` | `1.658` | `1.529` | `16.1%` | `31.2%` | `18,096 tok/s` |
| **Test 12 (`12-A2`)** | **`BitLM-Unified` Interleaved + Semantic Tree (`D=512 L=2`)** | **`8.67M`** | **`1.631`** | **`1.509`** | **`16.2%`** | **`32.0%`** | **`19,021 tok/s`** |
| **Test 12 (`12-B`)** | **`BitLM-Unified` Full (`D=512 L=4`, `6.8M` steps)** | **`13.15M`** | **`1.637`** | **`1.514`** | **`16.0%`** | **`31.8%`** | **`9,400 tok/s`** |
| **Smoke v2 (1.5M tok)** | **Full `Q+K+V+β` BPTT + Lọc `212K` bot-stub (`D=512 L=2`)** | **`8.67M`** | **`1.813`** *(vs `1.939` thô)* | **`1.646`** *(vs `1.737` thô)* | **`11.9%`** | **`25.1%`** | **`17,668 – 20,318 tok/s`** |
| **Test 13 (`13-3/13-4`)** | **`Upgraded 4-Tech L1 (W=64)` & `Hybrid DeltaNet+L1` (2.4M tok sạch)** | **`8.68M`** | **`1.7030`** *(vs Dot `1.7091`)* | **`1.5585`** *(vs Dot `1.5619`)* | **16-KV: `89.8%`** *(vs Delta `42.1%`, Dot `88.3%`)* | — | **`12,540 – 15,251 tok/s`** |

> **Lưu ý về dữ liệu:** Lọc tự động `212,755` dòng bot-stub Wikipedia tiếng Việt (*"là một loài thực vật..."*, *"là một xã thuộc huyện..."*) giúp giảm ngay **`-0.1259 BPB`** (`-40.8%` PPL) ngay tại mốc 1.5M token và loại bỏ hoàn toàn hiện tượng sinh spam tên loài cây/xã!

---

## 5. Hướng Dẫn Build, Train & Resume Trên Mọi Máy Khác (macOS / Linux / Windows)

### Bước 1: Cài đặt & Build (0 phụ thuộc ngoài — chỉ cần `rustc`/`cargo`!)

```bash
git clone https://github.com/truonglv95/bitlm.git
cd bitlm
git checkout research/bitlm-zero-v2

# Kiểm tra 37/37 unit test & build tối ưu hóa bản phát hành
cargo test --release
cargo build --release
```

*(Trên Windows dùng `.\target\release\bitlm.exe` thay cho `./target/release/bitlm`. Không cần Python, không cần CUDA, không cần BLAS/LAPACK!)*

### Bước 2: Chuẩn bị dữ liệu huấn luyện (`.txt` UTF-8)

`--data` hỗ trợ **một file**, **danh sách nhiều file ngăn cách bằng dấu phẩy**, hoặc **cả thư mục chứa các file `.txt`**.
- Tự động loại bỏ mọi dòng trùng với `--val` (chống rò rỉ dữ liệu đánh giá).
- Tự động lọc bài bot-stub Wikipedia tiếng Việt (tắt bằng `--keep-stubs` nếu muốn giữ nguyên).
- Nếu có tập Hỏi–Đáp dạng `Hỏi: ... / Đáp: ...` ngăn cách bằng `<|endoftext|>`, truyền vào `--mem-sft` để trộn tự động cả dạng `[MEM] ... [/MEM]\nHỏi: ...\nĐáp:` lẫn dạng hỏi đáp trực tiếp.

### Bước 3: Train từng chặng Resumable (`50M → 200M → 500M` token)

**Chặng 1 — Khởi tạo & train `0 → 50M` token (lưu & đánh giá mỗi `5M` token):**

```bash
./target/release/bitlm unified-train \
  --data data/vi_wiki/train.txt,data/zero_pretrain/vi_large.txt,data/zero_pretrain/vi_knowledge.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/vi_sft/train.txt \
  --mem-mix 0.12 \
  --dim 512 --layers 4 --vocab 4096 \
  --tokens 50000000 --stage-tokens 5000000 \
  --lr-start 0.0060 --lr-end 0.0015 \
  --threads 0 \
  --save checkpoints/bitlm_unified_d512_l4.unified
```

- `--threads 0` tự động dùng toàn bộ số nhân CPU của máy (ví dụ: 8 nhân trên M2, 16–32 nhân trên máy bàn/server Linux!).
- Trên máy 16–32 nhân CPU hiện đại, tốc độ dự kiến đạt **20,000 – 45,000 tok/s** ở `D=512 L=4` (`50M` token chỉ mất **~20–40 phút**, `500M` token chạy gọn qua đêm!).

**Chặng 2 — Copy file `.unified` sang máy khác & train tiếp `50M → 200M` token:**

Chỉ cần copy duy nhất **1 file** `bitlm_unified_d512_l4.unified` (`~85 MB`) sang máy mới (cùng thư mục dữ liệu `--data`), rồi chạy với `--resume`:

```bash
./target/release/bitlm unified-train \
  --data data/vi_wiki/train.txt,data/zero_pretrain/vi_large.txt,data/zero_pretrain/vi_knowledge.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/vi_sft/train.txt \
  --mem-mix 0.12 \
  --resume checkpoints/bitlm_unified_d512_l4.unified \
  --tokens 150000000 --stage-tokens 10000000 \
  --lr-start 0.0015 --lr-end 0.0004 \
  --threads 0 \
  --save checkpoints/bitlm_unified_d512_l4.unified
```

**Chặng 3 — Fine-tune hạ nhiệt `200M → 500M` token:**

```bash
./target/release/bitlm unified-train \
  --data data/vi_wiki/train.txt,data/zero_pretrain/vi_large.txt,data/zero_pretrain/vi_knowledge.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/vi_sft/train.txt \
  --mem-mix 0.15 \
  --resume checkpoints/bitlm_unified_d512_l4.unified \
  --tokens 300000000 --stage-tokens 15000000 \
  --lr-start 0.0004 --lr-end 0.0001 \
  --threads 0 \
  --save checkpoints/bitlm_unified_d512_l4.unified
```

### Bước 4: Chat tiếng Việt & Kiểm chứng trực tiếp với `.zero3` `[MEM]` (100% CPU)

```bash
./target/release/bitlm unified-chat \
  --load checkpoints/bitlm_unified_d512_l4.best.unified \
  --zero3 data/zero_pretrain/vi_large.zero3 \
  --doc data/zero_pretrain/vi_knowledge.txt \
  --top-mem 2 --len 80 --temp 0.45 --fw
```

Các lệnh tương tác trong phiên chat:
- `/add <sự kiện>` — nạp 1-shot sự kiện mới vào `Kanerva SDM` (`< 1 ms`, 0 MatMul)
- `/raw <đoạn mở đầu>` — sinh nối tiếp văn bản thuần không bọc khung `Hỏi:/Đáp:`
- `/fw` — bật/tắt Fast-Weight Induction Boost
- `/temp <số>` — chỉnh nhiệt độ lấy mẫu (ví dụ `/temp 0.35`)
- `/mem` — xem số lượng tài liệu đang nạp trong `.zero3` và `Kanerva SDM`
- `/quit` — thoát

**Chạy nhanh 1 câu hỏi từ dòng lệnh (non-interactive):**
```bash
./target/release/bitlm unified-chat \
  --load checkpoints/bitlm_unified_d512_l4.best.unified \
  --zero3 data/zero_pretrain/vi_large.zero3 \
  --top-mem 2 --len 64 --temp 0.45 --fw \
  --prompt "Thủ đô của Việt Nam là gì?"
```

### Bảng Tham Số Chính Của `unified-train`

| Cờ | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--data` | `data/vi_wiki/train.txt,data/zero_pretrain/vi_large.txt` | File, danh sách file (phẩy) hoặc thư mục `.txt` |
| `--val` | `data/vi_wiki/val.txt` | Tập đánh giá ẩn (`none` để tắt) |
| `--mem-sft` | *(tắt)* | File Q&A định dạng `Hỏi:/Đáp:` + `<\|endoftext\|>` để trộn `[MEM]` |
| `--mem-mix` | `0.12` | Tỷ lệ token `[MEM]`-QA trộn trong mỗi chặng |
| `--dim` | `512` | Chiều ẩn $D$ (bắt buộc chia hết cho `32` và $D/2$ là lũy thừa của `2`: `256`, `512`, `1024`) |
| `--layers` | `2` | Số tầng Interleaved `2D DeltaNet + WHT-SSM + Smooth-LUT` (`2`, `4`, `6`, `8`) |
| `--vocab` | `4096` | Kích thước từ vựng Byte-Level BPE (`<= 32768`) |
| `--tokens` | `50000000` | Số token sẽ huấn luyện thêm trong lần chạy này |
| `--stage-tokens` | `5000000` | Chu kỳ đánh giá Val BPB + lưu checkpoint nguyên tử |
| `--lr-start` / `--lr-end` | `0.006` / `0.0005` | Lịch Cosine LR decay xuyên suốt `--tokens` |
| `--skip-thr` | `0.70` | Ngưỡng xác suất Surprise-Gated Backprop |
| `--keep-stubs` | *(lọc bật)* | Giữ nguyên bài bot-stub Wikipedia nếu cần |
| `--save` / `--resume` | `checkpoints/bitlm_unified.unified` | Đường dẫn lưu / nạp tiếp checkpoint (hỗ trợ `--resume hf` để tự tải từ HF Hub!) |
| `--hf-repo` / `--hf-run` | *(tắt)* / `d512_l4` | Tự động đẩy `.unified` + `.best.unified` + `unified_state.json` lên HF Hub sau mỗi chặng lưu |
| `--corpus-dir` | *(tắt)* | Thư mục chứa `manifest.json` để gắn & kiểm tra `corpus_sha256` giữa các máy |
| `--device` | `auto` | Chọn thiết bị chạy: `auto`, `cpu`, `gpu`, `metal`, `vulkan`, `dx12`, `cuda` |
| `--gpu-batch` | `128` | Số luồng chuỗi chạy song song trên GPU (tự co giãn theo VRAM của card) |
| `--l1-window` | `64` | Kích thước cửa sổ trượt `Upgraded 4-Tech L1 Attention` (`0` = chỉ dùng `2D DeltaNet`, `64` = Hybrid mặc định) |

---

## 6. Bộ Dữ Liệu Tiếng Việt Sạch Từ Hugging Face & Đồng Bộ Đa Máy Tự Động

Để tránh rác web crawl và bảo đảm **mọi máy (Mac / Linux / Windows) dùng đúng 100% cùng bộ dữ liệu & cùng `data_cursor` (khớp `SHA256`)**, repo đi kèm 2 script chuẩn hóa:

### 6.1. Pipeline Lọc Dữ Liệu 6 Lớp ([`scripts/prepare_clean_vi_corpus.py`](scripts/prepare_clean_vi_corpus.py))

Stream trực tiếp từng row-group Parquet qua HTTP Range-Request (`HfFileSystem` + `pyarrow`, không cần tải file 4–5 GB) từ các nguồn sạch mở công khai trên Hugging Face:
- **`wikimedia/wikipedia` (`20231101.vi`)** + **`HuggingFaceFW/fineweb-2` (`vie_Latn`, lọc `language_score >= 0.92` & `minhash_cluster_size <= 5`)** → `train_clean.txt`
- **`taidng/UIT-ViQuAD2.0` (`train` only)** + **`bkai-foundation-models/vi-alpaca`** → `mem_qa_clean.txt` (giữ nguyên định dạng đọc hiểu thật `[MEM] <đoạn văn gốc> [/MEM]\nHỏi: ...\nĐáp: ...`)
- **6 lớp lọc chất lượng:** (1) Chống rò rỉ `val`/`Belebele`/`ViQuAD val` (Zero-Leakage), (2) Lọc bài bot-stub Wikipedia & spam quảng cáo/cá cược, (3) Kiểm định tỷ lệ dấu tiếng Việt UTF-8 thật (`12%–52%`), (4) Kiểm định cấu trúc câu & lọc lặp 4-gram SEO, (5) Khử trùng lặp 2 tầng (Exact + Shingle 9 từ), (6) Xuất `manifest.json` kèm `SHA256`.

**Bản 120 MB + 43.5 MB QA sạch đã được build & đẩy sẵn lên HF Dataset riêng:**
- `truonglv4/bitlm-clean-vi-corpus` (`train_clean.txt` = `120.00 MB` / `254,693` đoạn sạch / `~35.3M` unique BPE-4K token, `mem_qa_clean.txt` = `43.48 MB` gồm `18,697` `UIT-ViQuAD2.0` `[MEM]` + `25,000` `vi-alpaca`).
- Muốn nâng quy mô lên `500 MB` hay `1.5 GB` sạch (và tự đẩy lên HF):
  ```bash
  python3 -u scripts/prepare_clean_vi_corpus.py \
    --target-mb 500 --wiki-frac 0.25 --max-fw2-shards 6 \
    --out-dir data/clean_vi_corpus \
    --push-hf truonglv4/bitlm-clean-vi-corpus
  ```

### 6.2. Quy Trình Train & Chuyển Máy Trong 2 Lệnh (`--hf-repo` + `--resume hf`)

**Trên Máy A (bắt đầu train & tự động push lên HF sau mỗi 5M token):**
```bash
# 1. Tải đúng bộ dữ liệu sạch (khớp SHA256)
python3 scripts/prepare_clean_vi_corpus.py \
  --pull-hf truonglv4/bitlm-clean-vi-corpus \
  --out-dir data/clean_vi_corpus

# 2. Chạy train (tự động lưu & đồng bộ lên truonglv4/bitlm-unified-vi sau mỗi chặng!)
./target/release/bitlm unified-train \
  --data data/clean_vi_corpus/train_clean.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/clean_vi_corpus/mem_qa_clean.txt \
  --mem-mix 0.15 \
  --dim 512 --layers 4 --vocab 4096 \
  --tokens 50000000 --stage-tokens 5000000 \
  --lr-start 0.0060 --lr-end 0.0015 \
  --threads 0 \
  --save checkpoints/bitlm_unified_d512_l4.unified \
  --hf-repo truonglv4/bitlm-unified-vi \
  --hf-run d512_l4 \
  --corpus-dir data/clean_vi_corpus
```

**Sang Máy B (Mac / Linux / Windows — chỉ cần đăng nhập `hf auth login` cùng tài khoản):**
```bash
# 1. Kéo đúng bộ dữ liệu sạch (tự kiểm tra SHA256 khớp tuyệt đối!)
python3 scripts/prepare_clean_vi_corpus.py \
  --pull-hf truonglv4/bitlm-clean-vi-corpus \
  --out-dir data/clean_vi_corpus

# 2. Tiếp tục train với `--resume hf` (tự kéo latest.unified, kiểm tra SHA256, nối đúng data_cursor & RMSProp!)
./target/release/bitlm unified-train \
  --data data/clean_vi_corpus/train_clean.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/clean_vi_corpus/mem_qa_clean.txt \
  --mem-mix 0.15 \
  --resume hf \
  --tokens 150000000 --stage-tokens 10000000 \
  --lr-start 0.0015 --lr-end 0.0004 \
  --threads 0 \
  --save checkpoints/bitlm_unified_d512_l4.unified \
  --hf-repo truonglv4/bitlm-unified-vi \
  --hf-run d512_l4 \
  --corpus-dir data/clean_vi_corpus
```

**Kiểm tra trạng thái hoặc tải tay bản tốt nhất (`best.unified`) bất kỳ lúc nào ([`scripts/unified_sync.py`](scripts/unified_sync.py)):**
```bash
python3 scripts/unified_sync.py status --repo truonglv4/bitlm-unified-vi --run-name d512_l4
python3 scripts/unified_sync.py pull   --repo truonglv4/bitlm-unified-vi --run-name d512_l4 --best --ckpt checkpoints/best.unified
```

---

## 7. Universal Cross-Vendor GPU Backend (`--features gpu` — Metal / Vulkan / DirectX 12)

`BitLM-Unified` hỗ trợ chạy **cả CPU thuần lẫn mọi loại GPU từ mọi hãng** qua cùng 1 Fused WGSL Compute Shader ([`src/shaders/bitlm_unified.wgsl`](src/shaders/bitlm_unified.wgsl)) và trình quản lý thiết bị ([`src/zero_wht_gpu.rs`](src/zero_wht_gpu.rs)) — **KHÔNG cần cài CUDA Toolkit, KHÔNG cần `nvcc`, KHÔNG cần Triton/Python**:

| Môi trường / Hãng Card | Backend tự động chọn | Yêu cầu cài đặt |
| :--- | :--- | :--- |
| **macOS Apple Silicon (M1 / M2 / M3 / M4)** | **Metal** (native) | Chỉ cần `cargo build --release --features gpu` |
| **Windows — NVIDIA RTX (4060, 3060, 4090...)** | **Vulkan** hoặc **DirectX 12** | Chỉ cần driver GPU bình thường + `--features gpu` |
| **Windows — AMD Radeon / Intel Arc** | **Vulkan** hoặc **DirectX 12** | Chỉ cần driver GPU bình thường + `--features gpu` |
| **Linux — NVIDIA / AMD / Intel** | **Vulkan** | Driver Vulkan tiêu chuẩn + `--features gpu` |
| **Máy chỉ có CPU (hoặc bản mặc định)** | **100% Safe Rust CPU (`0` crates)** | `cargo build --release` (hoặc truyền `--device cpu`) |

### Kết quả kiểm chứng trực tiếp trên Apple M2 (cùng tập 120 MB sạch, `1.5M` token)

| Cấu hình & Thiết bị | Tham số | Tốc độ Train | Thời gian `1.5M` tok | Val Pure / +FW BPB | Ghi chú |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `D=512 L=2` — CPU 8 nhân M2 (`--device cpu`) | `8.67M` | `18,354 tok/s` | `81.7s` | `1.825 / 1.642` | 100% Safe Rust, `0` crates |
| **`D=512 L=2` — Apple M2 Metal GPU (`--device gpu`)** | **`8.67M`** | **`32,807 tok/s`** | **`45.7s` (`1.79×`)** | `1.905 / 1.704` | Chạy `128` chuỗi song song |
| **`D=512 L=4` — Apple M2 Metal GPU (`W_L1=0`)** | **`13.15M`** | **`17,486 tok/s`** | **`85.8s` (`1.86×`)** | `1.906 / 1.704` | `L=2 -> L=4` lệch `+0.0007` BPB |
| **`D=512 L=2` — Hybrid `W_L1=64` Apple M2 Metal GPU (`1.0M` tok)** | **`8.68M`** | **`11,701 tok/s`** | **`85.5s`** | **`1.844 / 1.662`** | Song song `128/128` luồng WGSL, hội tụ sâu hơn `W_L1=0` |
| **Cross-Device Resume (Metal GPU `W_L1=64` → CPU 8 nhân)** | `8.68M` | `12,336 tok/s` | Nạp `0.02s` | `1.886 → 1.839` | Chung 100% file `.unified` v2 (`BLMUNIF1`) |

### Cách build & chọn thiết bị trên mọi máy

```bash
# 1. Build bản hỗ trợ cả CPU + mọi loại GPU (Metal / Vulkan / DX12)
cargo build --release --features gpu

# 2. Liệt kê tất cả CPU & GPU phát hiện được trên máy
./target/release/bitlm devices

# 3. Train tự động chọn GPU rời mạnh nhất (RTX 4060 / AMD / Metal), fallback về CPU nếu không có GPU:
./target/release/bitlm unified-train \
  --device auto --gpu-batch 128 \
  --data data/clean_vi_corpus/train_clean.txt \
  --val data/vi_wiki/val.txt \
  --mem-sft data/clean_vi_corpus/mem_qa_clean.txt \
  --mem-mix 0.15 \
  --dim 512 --layers 4 --vocab 4096 \
  --tokens 50000000 --stage-tokens 5000000 \
  --lr-start 0.014 --lr-end 0.002 \
  --save checkpoints/bitlm_unified_d512_l4.unified \
  --hf-repo truonglv4/bitlm-unified-vi --hf-run d512_l4 \
  --corpus-dir data/clean_vi_corpus

# Ép chạy CPU thuần (mọi lúc):      --device cpu
# Ép chạy Vulkan / DX12 / Metal:    --device vulkan   (hoặc --device dx12 / --device metal)
```
