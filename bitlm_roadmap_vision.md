# Dự án BitLM (Bitwise Local-learning Language Model)

## 1. Tầm nhìn & Sứ mệnh
**BitLM** là một kiến trúc AI thế hệ mới được thiết kế lại từ nguyên lý vật lý cơ bản (First Principles) nhằm phá vỡ sự phụ thuộc vào cụm GPU đắt đỏ. 

Mục tiêu cốt lõi của dự án là xây dựng một hệ thống AI có thể **huấn luyện (train) và suy luận (inference) ngay trên CPU + RAM phổ thông** với tốc độ đạt **hàng nghìn token/giây**, tiêu thụ bộ nhớ cố định $O(1)$ và không cần đến Backpropagation.

---

## 2. Kiến trúc Cốt lõi (4 Trụ cột + 3 Cơ chế Bổ trợ)

### 4 Trụ cột Toán học
1. **Số học Không-Nhân (Multiplication-Free Algebra):** Trọng số tam phân $W \in \{-1, 0, +1\}$ (1.58-bit), lưu trữ dạng 2 mặt phẳng bit (`pos`/`neg`), tính tích vô hướng hoàn toàn bằng lệnh phần cứng `AND` + `POPCNT`.
2. **Trạng thái Nén Cố định $O(1)$ (Linear Recurrence):** Thay thế cơ chế Attention $O(N^2)$ và KV Cache bằng hệ động lực học tuyến tính cập nhật qua phép dịch bit (`>>`).
3. **Độ thưa Cực đoan (Hash-Routed Extreme Sparsity):** Chỉ kích hoạt $1\% - 6\%$ tổng số tham số cho mỗi token nhờ định tuyến LSH, giữ toàn bộ dữ liệu tính toán nằm gọn trong L2/L3 Cache của CPU.
4. **Học Cục bộ Không-Backprop (Local Predictive Plasticity):** Cập nhật trọng số trực tiếp bằng bộ tích lũy xung số nguyên (`i8`), giúp RAM khi train gần tương đương RAM khi inference.

### 3 Cơ chế Khắc phục Nhược điểm
1. **Direct Feedback Alignment (DFA) On-the-Fly:** Chiếu thẳng sai số đầu ra về mọi tầng bằng ma trận cố định sinh trực tiếp trên thanh ghi CPU (`xorshift64`, tốn 0 byte RAM) để giải quyết bài toán suy luận sâu.
2. **Bộ nhớ Kép (Surprise-Gated Scratchpad):** Kết hợp trạng thái nén $O(1)$ với một bảng băm kích thước cố định chỉ ghi lại các thông tin có độ bất ngờ cao (tên riêng, mã định danh, con số) để nhớ chi tiết chính xác.
3. **Cân bằng tải Nội môi (Homeostatic Bias + Frozen LSH):** Đóng băng chữ ký hàm băm và áp dụng điểm phạt cho các vùng nhớ quá tải để triệt tiêu hiện tượng "chết nhánh" (routing collapse).

---

## 3. Lộ trình Phát triển (Roadmap)

### Giai đoạn 1: Khởi tạo Lõi & Xác thực Lý thuyết (Hoàn thành ✅)
- [x] Thiết kế bộ công thức toán học không phép nhân, không Backprop.
- [x] Xây dựng prototype bằng Rust thuần (zero-dependency), căn chỉnh bộ nhớ 64-byte Cache Line.
- [x] Tích hợp Byte-Level Tokenizer (`0..255`), hàm đo Loss (Bits-per-Byte) và vòng lặp train/generate trên văn bản thực tế.

### Giai đoạn 2: Lưu trữ & Tối ưu Hóa Phần cứng (Tiếp theo 🚀)
- [ ] **Checkpoint Nhị phân (`.bitlm`):** Viết bộ đọc/ghi trọng số tam phân trực tiếp ra đĩa (không cần `serde`) để lưu và tiếp tục train.
- [ ] **Tối ưu SIMD Tường minh:** Viết kernel chuyên biệt cho `AVX2`/`AVX-512` (x86_64) và `NEON` (ARM64/Apple Silicon).
- [ ] **Đa luồng & Pipeline (Multi-threading):** Tận dụng tính độc lập của DFA để chạy song song giữa các tầng và chia hàng tính toán trên nhiều nhân CPU (dùng `rayon` hoặc `std::thread`).

### Giai đoạn 3: Nâng cấp Chất lượng Học & Mở rộng Quy mô (Scaling)
- [ ] **Cải tiến Sampling khi sinh văn bản:** Thêm Temperature, Top-K / Top-P sampling thay vì Greedy Decoding để văn bản tự nhiên hơn.
- [ ] **Thử nghiệm trên Tập dữ liệu Lớn:** Đánh giá độ hội tụ (BPB Loss) trên các bộ dữ liệu chuẩn như TinyStories, WikiText hoặc kho văn bản tiếng Việt (10MB – 100MB).
- [ ] **Tinh chỉnh Siêu tham số:** Tối ưu hóa tỷ lệ quên ($\gamma$), ngưỡng lật trọng số (`FLIP_THRESHOLD`), và kích thước `D_BITS` (512 / 1024 / 2048).

### Giai đoạn 4: Đóng gói & Ứng dụng Thực tế (Edge AI)
- [ ] **Giao diện CLI & Thư viện Rust Crate:** Đóng gói thành công cụ dòng lệnh (`bitlm train`, `bitlm chat`, `bitlm bench`).
- [ ] **Biên dịch WebAssembly (WASM):** Cho phép chạy và tự học trực tiếp trên trình duyệt web của người dùng mà không cần server.
- [ ] **Triển khai trên Thiết bị Nhúng:** Thử nghiệm chạy trên Raspberry Pi, điện thoại cũ hoặc máy tính cấu hình thấp (RAM < 4GB).

---

## 4. Chỉ số Mục tiêu (Target Metrics)

| Hạng mục | Mục tiêu ngắn hạn (Giai đoạn 2) | Mục tiêu dài hạn (Giai đoạn 4) |
| :--- | :--- | :--- |
| **Tốc độ Inference (CPU)** | $> 5.000$ bytes/giây (đa luồng) | $> 20.000$ bytes/giây |
| **Tốc độ Training (CPU)** | $> 1.500$ bytes/giây | $> 5.000$ bytes/giây |
| **Dung lượng RAM (100M params)** | $< 150$ MB | $< 50$ MB (Inference) |
| **Phụ thuộc phần cứng** | 100% CPU (x86/ARM) | CPU + WASM + Edge Devices |