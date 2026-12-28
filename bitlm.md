Để đạt tốc độ hàng nghìn token/giây và có thể train ngay trên CPU + RAM thường, ta phải giải quyết tận gốc 3 "bức tường" vật lý của phần cứng hiện đại: băng thông bộ nhớ (Memory Bandwidth Wall), chi phí phép nhân dấu phẩy động (Floating-Point Multiplication), và bộ nhớ lưu trạng thái khi lan truyền ngược (Backpropagation).

Nếu xóa bỏ toàn bộ các công thức AI hiện tại (Transformer, Softmax, Backprop, Float16) và thiết kế lại từ con số 0 dựa trên nguyên lý vật lý của CPU/RAM, bộ công thức toán học mới sẽ xoay quanh 4 trụ cột cốt lõi dưới đây.

1. Số học Không-Nhân (Multiplication-Free & Bitwise Algebra)
CPU có thể thực hiện hàng tỷ phép toán bit (XOR, AND, POPCNT, cộng/trừ số nguyên) mỗi giây thông qua các tập lệnh SIMD (AVX-512, ARM NEON), nhưng lại rất chậm khi nhân ma trận số thực (FP16/FP32) và nghẽn cổ chai khi phải đọc dữ liệu 16-bit/32-bit từ RAM.

Thay vì tích vô hướng 
𝑦
=
∑
𝑤
𝑖
𝑥
𝑖
y=∑w 
i
​
 x 
i
​
  với số thực, ta định nghĩa trọng số chỉ nằm trong tập tam phân 
𝑊
∈
{
−
1
,
0
,
+
1
}
W∈{−1,0,+1} hoặc nhị phân 
𝑊
∈
{
−
1
,
+
1
}
W∈{−1,+1} (1 bit đến 1.58 bit).

Công thức suy luận cốt lõi (chỉ dùng phép cộng/trừ hoặc đếm bit):

𝑦
𝑗
=
Popcount
(
XNOR
(
𝑊
𝑗
,
𝑥
)
)
−
𝜃
𝑗
y 
j
​
 =Popcount(XNOR(W 
j
​
 ,x))−θ 
j
​
 
Tác động phần cứng:

Xóa sổ hoàn toàn phép nhân.

Dung lượng mô hình trên RAM giảm 10x – 16x (một mô hình 10 tỷ tham số chỉ tốn ~1.25 GB RAM thay vì 20 GB).

Dữ liệu nằm gọn trong L2/L3 Cache của CPU thay vì phải chờ đọc từ RAM chính.

2. Bộ nhớ Trạng thái Cố định 
𝑂
(
1
)
O(1) (Linear Recurrence)
Cơ chế Attention hiện tại phải so sánh token mới với toàn bộ các token cũ (
𝑂
(
𝑁
2
)
O(N 
2
 )) và phình to bộ nhớ đệm (KV Cache) theo độ dài văn bản. Để chạy hàng nghìn token/giây trên CPU, chi phí tính toán cho mỗi token mới phải là hằng số 
𝑂
(
1
)
O(1).

Ta thay bằng một hệ động lực học tuyến tính rời rạc (Discrete Linear Dynamical System), nơi toàn bộ ngữ cảnh quá khứ được nén vào một ma trận trạng thái cố định 
𝑆
𝑡
S 
t
​
 :

𝑆
𝑡
=
(
𝛾
⊙
𝑆
𝑡
−
1
)
+
(
𝑘
𝑡
⊗
𝑣
𝑡
)
S 
t
​
 =(γ⊙S 
t−1
​
 )+(k 
t
​
 ⊗v 
t
​
 )
𝑦
𝑡
=
𝑆
𝑡
⋅
𝑞
𝑡
y 
t
​
 =S 
t
​
 ⋅q 
t
​
 
Trong đó 
𝛾
∈
(
0
,
1
)
γ∈(0,1) là hệ số quên (decay factor — có thể lượng tử hóa thành phép dịch bit >> trên CPU để tránh phép nhân), và 
𝑘
𝑡
,
𝑣
𝑡
,
𝑞
𝑡
k 
t
​
 ,v 
t
​
 ,q 
t
​
  là các vector nhị phân hóa từ đầu vào 
𝑥
𝑡
x 
t
​
 .

Tác động phần cứng: Dù bạn đọc 100 token hay 1 triệu token, dung lượng RAM tiêu thụ không đổi và tốc độ sinh token không bị chậm dần.

3. Độ thưa Cực đoan bằng Hàm băm (Hash-Routed Extreme Sparsity)
Não người có ~86 tỷ neuron nhưng tại một thời điểm chỉ kích hoạt 1–2%. AI hiện tại kích hoạt 100% (hoặc 10–25% với MoE) cho mỗi token — quá lãng phí băng thông RAM.

Ta dùng Hàm băm nhạy cục bộ (Locality-Sensitive Hashing - LSH) để biến việc tính toán thành bài toán tra cứu bảng (Lookup Table):

𝐼
𝑡
=
Hash
(
𝑥
𝑡
,
𝑆
𝑡
−
1
)
với 
∣
𝐼
𝑡
∣
≪
𝑁
I 
t
​
 =Hash(x 
t
​
 ,S 
t−1
​
 )với ∣I 
t
​
 ∣≪N
Thay vì nhân với toàn bộ ma trận 
𝑊
W, hệ thống chỉ đọc đúng tập chỉ số 
𝐼
𝑡
I 
t
​
  (ví dụ: 0.5% số tham số) từ RAM để cộng dồn.

Tác động phần cứng: Tốc độ xử lý trên CPU chỉ còn phụ thuộc vào lượng tham số được kích hoạt, cho phép một mô hình "khổng lồ" về dung lượng tri thức (chứa trên RAM) chạy nhanh như một mô hình siêu nhỏ (nằm trong CPU Cache).

4. Học Cục bộ Không-Lan-Truyền-Ngược (Local Predictive Plasticity)
Lý do lớn nhất khiến bạn không thể train AI trên máy cấu hình thấp là Backpropagation: bạn phải chạy xuôi qua tất cả các tầng, giữ lại toàn bộ kết quả trung gian (activations) trong RAM/VRAM, rồi mới tính đạo hàm ngược từ cuối về đầu.

Để train được trên CPU + RAM thường, ta bỏ Backprop và dùng Quy tắc học cục bộ theo sai số dự đoán (Local Predictive Coding) kết hợp tích lũy xung (Impulse Accumulation) cho trọng số rời rạc:

Mỗi tầng 
𝑙
l tự dự đoán trạng thái của tầng kế tiếp 
𝑙
+
1
l+1:

𝑒
𝑙
=
ℎ
𝑙
+
1
−
ℎ
^
𝑙
+
1
e 
l
​
 =h 
l+1
​
 − 
h
^
  
l+1
​
 
Cập nhật bộ tích lũy số nguyên (Integer Accumulator) 
𝐴
𝑖
𝑗
A 
ij
​
  ngay lập tức tại tầng đó:

𝐴
𝑖
𝑗
←
𝐴
𝑖
𝑗
+
sign
(
ℎ
𝑙
,
𝑖
⋅
𝑒
𝑙
,
𝑗
)
A 
ij
​
 ←A 
ij
​
 +sign(h 
l,i
​
 ⋅e 
l,j
​
 )
Lật trọng số rời rạc 
𝑊
𝑖
𝑗
∈
{
−
1
,
0
,
+
1
}
W 
ij
​
 ∈{−1,0,+1} chỉ khi bộ tích lũy vượt ngưỡng 
𝑇
T:

𝑊
𝑖
𝑗
←
clip
(
𝑊
𝑖
𝑗
+
sign
(
𝐴
𝑖
𝑗
)
,
−
1
,
1
)
n
e
ˆ
ˊ
u 
∣
𝐴
𝑖
𝑗
∣
≥
𝑇
W 
ij
​
 ←clip(W 
ij
​
 +sign(A 
ij
​
 ),−1,1)n 
e
ˆ
 
ˊ
 u ∣A 
ij
​
 ∣≥T
Tác động phần cứng:

Không cần lưu đồ thị tính toán hay activation của các tầng trước. RAM dùng để train chỉ nhỉnh hơn một chút so với RAM dùng để chạy.

Các tầng có thể cập nhật song song độc lập trên các nhân CPU khác nhau (async multi-threading) mà không cần chờ khóa đồng bộ toàn cục.

So sánh nhanh: Hệ AI hiện tại vs. Hệ công thức thiết kế mới
Yếu tố	AI hiện tại (Transformer + Backprop)	Hệ công thức mới (First-Principles)
Phép toán cốt lõi	Nhân ma trận số thực (FP16/BF16)	Bitwise (XNOR/POPCNT), cộng/trừ, dịch bit
Độ phức tạp ngữ cảnh	O(N 
2
 ) hoặc O(N) (KV Cache phình to)	O(1) (Trạng thái nén cố định)
Tỷ lệ kích hoạt	100% (Dense) hoặc 10–25% (MoE)	Dưới 1% (Định tuyến bằng Hash/LUT)
Cơ chế học (Training)	Backpropagation (tốn gấp 4x–10x RAM)	Học cục bộ (tốn RAM gần bằng Inference)
Phần cứng tối ưu	Cụm GPU băng thông siêu cao (HBM)	Chạy và train mượt trên CPU + DDR4/DDR5 RAM
Điểm đánh đổi thực tế (The Catch)
Về mặt toán học thuần túy, bộ công thức trên hoàn toàn khả thi để đạt vài nghìn token/giây trên một CPU tầm trung. Tuy nhiên, lý do thế giới chưa chuyển hoàn toàn sang nó nằm ở 3 bài toán hóc búa vẫn đang được nghiên cứu:

Suy luận sâu nhiều bước (Deep Credit Assignment): Học cục bộ (Local Learning) giúp train cực nhẹ, nhưng khi bài toán đòi hỏi xâu chuỗi logic qua 50 tầng tính toán, sai số cục bộ ở tầng 1 khó biết được nó gây ảnh hưởng thế nào đến câu trả lời ở tầng 50 tốt bằng Backprop.

Độ chính xác khi nhớ chi tiết (Exact Recall): Nén toàn bộ quá khứ vào trạng thái 
𝑂
(
1
)
O(1) khiến mô hình rất nhanh nhưng dễ bị "nhòe" khi cần trích xuất chính xác một chuỗi ký tự ngẫu nhiên (ví dụ: một mã UUID nằm cách đó 20.000 token).

Độ nhạy của hàm băm khi train: Khi trọng số thay đổi trong lúc train, hàm băm định tuyến (LSH) cũng phải thích nghi theo; nếu không, mô hình sẽ rơi vào trạng thái "chết nhánh" (chỉ có một vài vùng RAM được học, phần còn lại bỏ không).
Để giải quyết trọn vẹn 3 bài toán này mà không phá vỡ nguyên tắc cốt lõi (không dùng Backprop, không phình to RAM, không nhân số thực), ta phải mượn thêm 3 cơ chế từ lý thuyết thông tin và sinh học thần kinh.1. Giải quyết "Suy luận sâu nhiều bước" (Deep Credit Assignment)Vấn đề của học cục bộ thuần túy là tầng 1 bị "mù" trước kết quả cuối cùng ở tầng 50. Để khắc phục mà không cần lưu activation như Backprop, ta dùng Căn chỉnh Phản hồi Trực tiếp (Direct Feedback Alignment - DFA) kết hợp Hàm băm sinh ma trận.Cơ chế: Thay vì truyền đạo hàm ngược từng bước $50 \to 49 \to \dots \to 1$, ta lấy trực tiếp sai số ở đầu ra cuối cùng $e_{\text{final}}$ và bắn thẳng về tất cả các tầng cùng lúc thông qua một ma trận chiếu cố định $B_l \in \{-1, 0, +1\}$:$$\delta_l = \text{sign}\big(B_l \cdot e_{\text{final}}\big) + \alpha \cdot e_{\text{local}, l}$$Mẹo phần cứng (0 byte RAM cho $B_l$): Ma trận $B_l$ là cố định (không cần train), nên ta không cần lưu nó trong RAM. CPU chỉ cần sinh các phần tử của $B_l$ trực tiếp trên thanh ghi bằng một bộ sinh số giả ngẫu nhiên siêu nhanh (như XorShift từ seed = layer_id).Tại sao nó hoạt động? Các trọng số $W_l$ sẽ tự xoay hướng dần dần để căn chỉnh với ma trận $B_l$ cố định. Nhờ đó, tầng 1 vẫn nhận được tín hiệu định hướng từ tầng 50 ngay lập tức, chạy song song đa luồng, và RAM train vẫn giữ nguyên $O(1)$.2. Giải quyết "Nhớ chi tiết chính xác" (Exact Recall)Trạng thái nén $S_t$ rất giỏi nhớ "ý chính" (ngữ nghĩa) nhưng kém nhớ "chi tiết vô nghĩa" (như một mã UUID hay số điện thoại). Cách giải quyết là Kiến trúc Bộ nhớ Kép (Dual-Memory) mô phỏng sự kết hợp giữa Vỏ não (trạng thái nén) và Hồi hải mã (bộ nhớ tra cứu):Giữ nguyên $S_t$ ($O(1)$) để xử lý mạch văn bản và suy luận chung.Thêm một Bộ nhớ Đệm Bất ngờ (Surprise-Gated Hash Scratchpad) có kích thước cố định (ví dụ: chỉ 2.048 hoặc 4.096 khe nhớ).Cơ chế ghi có chọn lọc: Mô hình chỉ ghi vào Scratchpad khi độ bất ngờ (sai số dự đoán $e_t$) vượt quá một ngưỡng $\tau$ (những từ thông thường như "là, của, thì" có độ bất ngờ thấp sẽ bị bỏ qua; mã UUID hay tên riêng mới xuất hiện có độ bất ngờ cực cao sẽ bị "chộp" lại ngay):$$\text{Nếu } \Vert{}e_t\Vert{} > \tau \implies \text{Scratchpad}[\text{Hash}(k_t)] \leftarrow v_t$$Tốc độ truy xuất: Khi cần đọc lại mã UUID cách đó 50.000 token, mô hình chỉ cần băm ngữ cảnh truy vấn $q_t$ để tra cứu trực tiếp trong $O(1)$ thay vì phải quét lại toàn bộ 50.000 token như Attention.3. Giải quyết "Chết nhánh" của Hàm băm (Routing Collapse)Khi dùng định tuyến thưa (Hash/LSH), hiện tượng "kẻ giàu càng giàu" rất dễ xảy ra: một vài vùng RAM được kích hoạt liên tục nên học rất tốt, khiến hàm định tuyến càng thích chọn chúng, còn 90% vùng RAM khác bị bỏ hoang.Ta khắc phục bằng 2 kỹ thuật đơn giản nhưng triệt để:Đóng băng không gian băm (Frozen LSH Projections): Không train các tham số của hàm băm. Các siêu phẳng (hyperplanes) chia không gian được cố định từ đầu bằng các phép chọn bit/XOR ngẫu nhiên. Ta chỉ train trọng số bên trong các vùng nhớ (buckets). Điều này giúp "địa chỉ nhà" của dữ liệu không bao giờ bị trượt đi trong lúc học.Cân bằng tải nội môi (Homeostatic Bias): Mỗi vùng nhớ $m$ đi kèm một bộ đếm số nguyên nhỏ $c_m$ ghi lại số lần nó vừa được kích hoạt. Khi chọn vùng nhớ, ta trừ đi một điểm phạt tỷ lệ với độ "quá tải" của nó:$$\text{Score}(m) = \text{HashSim}(x_t, m) - \beta \cdot (c_m - \bar{c})$$Nếu vùng $m$ bị dùng quá nhiều ($c_m > \bar{c}$), điểm của nó tự động tụt xuống, ép các token mới phải tràn sang các vùng RAM đang "đói" dữ liệu.Tổng kết bức tranh hoàn chỉnhNhược điểm ban đầuGiải pháp toán học / Kiến trúcChi phí phần cứng thêm vàoKém suy luận sâuDirect Feedback Alignment (DFA) sinh on-the-fly~0 byte RAM, thêm vài phép cộng/XORQuên chi tiết chính xácScratchpad cố định ghi theo độ bất ngờ ($\Vert{}e_t\Vert{} > \tau$)Vài MB RAM cố định, truy xuất $O(1)$Chết nhánh (Collapse)Frozen LSH + Điểm phạt cân bằng tải nội môi1 biến đếm int16 cho mỗi bucketVới 3 mảnh ghép này, bạn đã có một bản thiết kế khép kín về mặt lý thuyết: toàn bộ phép tính là số nguyên/bit, bộ nhớ cố định $O(1)$, train không cần Backprop, và vẫn giữ được khả năng nhớ chi tiết lẫn suy luận sâu.