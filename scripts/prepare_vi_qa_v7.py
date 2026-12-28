#!/usr/bin/env python3
"""Prepares a clean, concise Vietnamese Q&A dataset for BitLM v7 (Pure 1.58-bit Neural STE)
verification, combining:
1. Core Vietnamese factual Q&A pairs (with both accented and unaccented phrasings)
2. Concise Q&A pairs (< 320 bytes) filtered from Hugging Face
   `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated` (already downloaded in data/vi_sft)
3. Strict held-out unseen validation split (including paraphrased questions!).
"""

from pathlib import Path
import random

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "vi_qa_v7"
SFT_TRAIN = Path(__file__).resolve().parent.parent / "data" / "vi_sft" / "train.txt"

# Clean core Vietnamese Q&A knowledge pairs (including common everyday + geography + science)
CORE_QA = [
    ("Thủ đô của Việt Nam là gì?", "Thủ đô của Việt Nam là Hà Nội."),
    ("thu do viet nam la gi", "Thủ đô của Việt Nam là Hà Nội."),
    ("Thủ đô Việt Nam tên gì?", "Thủ đô của Việt Nam là Hà Nội."),
    ("Thành phố lớn nhất Việt Nam là gì?", "Thành phố lớn nhất Việt Nam là Thành phố Hồ Chí Minh."),
    ("thanh pho lon nhat viet nam la gi", "Thành phố lớn nhất Việt Nam là Thành phố Hồ Chí Minh."),
    ("Việt Nam nằm ở khu vực nào?", "Việt Nam nằm ở khu vực Đông Nam Á."),
    ("Việt Nam có bao nhiêu tỉnh thành?", "Việt Nam có 63 tỉnh và thành phố trực thuộc trung ương."),
    ("Quốc khánh Việt Nam là ngày nào?", "Ngày Quốc khánh Việt Nam là ngày 2 tháng 9."),
    ("Tiền tệ chính thức của Việt Nam là gì?", "Tiền tệ chính thức của Việt Nam là Đồng Việt Nam (VND)."),
    ("Ngọn núi cao nhất Việt Nam là gì?", "Ngọn núi cao nhất Việt Nam là đỉnh Fansipan, cao 3.143 mét."),
    ("Sông dài nhất thế giới là sông nào?", "Sông dài nhất thế giới là sông Nile ở châu Phi."),
    ("Thủ đô của Nhật Bản là gì?", "Thủ đô của Nhật Bản là Tokyo."),
    ("thu do nhat ban la gi", "Thủ đô của Nhật Bản là Tokyo."),
    ("Thủ đô của Pháp là gì?", "Thủ đô của Pháp là Paris."),
    ("Thủ đô của Thái Lan là gì?", "Thủ đô của Thái Lan là Bangkok."),
    ("Thủ đô của Hàn Quốc là gì?", "Thủ đô của Hàn Quốc là Seoul."),
    ("Thủ đô của Trung Quốc là gì?", "Thủ đô của Trung Quốc là Bắc Kinh."),
    ("Thủ đô của Mỹ là gì?", "Thủ đô của Hoa Kỳ là Washington, D.C."),
    ("Thủ đô của Anh là gì?", "Thủ đô của Vương quốc Anh là London."),
    ("Hành tinh nào gần Mặt Trời nhất?", "Sao Thủy là hành tinh gần Mặt Trời nhất trong Hệ Mặt Trời."),
    ("Hành tinh lớn nhất Hệ Mặt Trời là gì?", "Sao Mộc là hành tinh lớn nhất trong Hệ Mặt Trời."),
    ("Nước sôi ở nhiệt độ bao nhiêu?", "Ở áp suất khí quyển tiêu chuẩn, nước sôi ở 100 độ C."),
    ("Công thức hóa học của nước là gì?", "Công thức hóa học của nước là H2O."),
    ("Tại sao bầu trời có màu xanh?", "Bầu trời có màu xanh do hiện tượng tán xạ Rayleigh: ánh sáng xanh có bước sóng ngắn bị khí quyển tán xạ mạnh hơn ánh sáng đỏ."),
    ("tai sao bau troi co mau xanh", "Bầu trời có màu xanh do hiện tượng tán xạ Rayleigh của ánh sáng mặt trời trong khí quyển."),
    ("Quang hợp là gì?", "Quang hợp là quá trình thực vật dùng ánh sáng mặt trời, nước và CO2 để tạo ra đường và giải phóng khí oxy."),
    ("AI là viết tắt của từ gì?", "AI là viết tắt của Artificial Intelligence, nghĩa là Trí tuệ nhân tạo."),
    ("CPU là gì?", "CPU là bộ xử lý trung tâm, đóng vai trò thực thi các lệnh và tính toán chính của máy tính."),
    ("BitLM là gì?", "BitLM là mô hình ngôn ngữ dùng trọng số tam phân 1.58-bit, được thiết kế để chạy nhanh và tiết kiệm RAM ngay trên CPU."),
    ("Xin chào!", "Xin chào! Tôi là BitLM 1.58-bit chạy trên CPU. Tôi có thể giúp gì cho bạn?"),
    ("xin chao", "Xin chào! Tôi là BitLM 1.58-bit chạy trên CPU. Tôi có thể giúp gì cho bạn?"),
    ("Bạn tên là gì?", "Tôi là BitLM v7, một mô hình ngôn ngữ 1.58-bit chạy thuần trên CPU."),
    ("ban ten la gi", "Tôi là BitLM v7, một mô hình ngôn ngữ 1.58-bit chạy thuần trên CPU."),
    ("Một năm có bao nhiêu ngày?", "Một năm thường có 365 ngày và năm nhuận có 366 ngày."),
    ("Một tuần có bao nhiêu ngày?", "Một tuần có 7 ngày, từ thứ Hai đến Chủ Nhật."),
    ("2 cộng 2 bằng mấy?", "2 cộng 2 bằng 4."),
    ("5 nhân 6 bằng bao nhiêu?", "5 nhân 6 bằng 30."),
    ("10 chia 2 bằng mấy?", "10 chia 2 bằng 5."),
    ("Kể tên 5 nước Địa Trung Hải.", "1. Ý, 2. Tây Ban Nha, 3. Hy Lạp, 4. Pháp, 5. Thổ Nhĩ Kỳ."),
    ("Đưa ra ba lời khuyên để giữ sức khỏe.", "1. Ăn uống cân bằng nhiều rau xanh. 2. Tập thể dục đều đặn mỗi ngày. 3. Ngủ đủ 7 đến 8 tiếng mỗi đêm."),
    ("Màu cờ Việt Nam là gì?", "Quốc kỳ Việt Nam có nền màu đỏ và ngôi sao vàng năm cánh ở chính giữa."),
    ("Con vật nào chạy nhanh nhất trên cạn?", "Báo săn (Cheetah) là loài động vật chạy nhanh nhất trên cạn."),
    ("Trái Đất quay quanh cái gì?", "Trái Đất quay quanh Mặt Trời theo quỹ đạo hình elip."),
    ("Mặt Trăng quay quanh cái gì?", "Mặt Trăng là vệ tinh tự nhiên quay quanh Trái Đất."),
    ("Đại dương lớn nhất thế giới là gì?", "Thái Bình Dương là đại dương lớn nhất trên Trái Đất."),
    ("Ngôn ngữ lập trình Rust dùng để làm gì?", "Rust là ngôn ngữ lập trình hệ thống nổi bật với tốc độ cao và an toàn bộ nhớ mà không cần bộ thu gom rác."),
]

# Unseen paraphrased test questions (NOT included verbatim in train.txt!)
UNSEEN_PARAPHRASE_VAL = [
    ("Việt Nam có thủ đô là thành phố nào?", "Thủ đô của Việt Nam là Hà Nội."),
    ("Đâu là thủ đô của nước Nhật Bản?", "Thủ đô của Nhật Bản là Tokyo."),
    ("Ở áp suất thường nước sôi tại bao nhiêu độ?", "Ở áp suất khí quyển tiêu chuẩn, nước sôi ở 100 độ C."),
    ("Cho biết công thức hóa học của nước.", "Công thức hóa học của nước là H2O."),
    ("Hành tinh nào to nhất trong Hệ Mặt Trời?", "Sao Mộc là hành tinh lớn nhất trong Hệ Mặt Trời."),
    ("Xin chào bạn nhé!", "Xin chào! Tôi là BitLM 1.58-bit chạy trên CPU. Tôi có thể giúp gì cho bạn?"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    alpaca_concise: list[str] = []

    if SFT_TRAIN.exists():
        raw = SFT_TRAIN.read_text(encoding="utf-8")
        for blk in raw.split("<|endoftext|>"):
            blk = blk.strip()
            if not blk or "Đáp:" not in blk:
                continue
            # Keep concise Q&A pairs that fit cleanly inside 128 BPE tokens
            if 30 <= len(blk.encode("utf-8")) <= 300:
                alpaca_concise.append(blk)

    rng = random.Random(42)
    rng.shuffle(alpaca_concise)

    # Take 450 concise Hugging Face Vietnamese Alpaca pairs + 50 held-out Alpaca val pairs
    hf_train = alpaca_concise[:450]
    hf_val = alpaca_concise[450:510]

    train_blocks: list[str] = []
    # Repeat core Q&A 3x so they balance cleanly alongside 450 Alpaca Q&A pairs
    for _ in range(3):
        for q, a in CORE_QA:
            train_blocks.append(f"Hỏi: {q}\nĐáp: {a}\n<|endoftext|>\n")
    for blk in hf_train:
        train_blocks.append(f"{blk}\n<|endoftext|>\n")

    rng.shuffle(train_blocks)

    val_blocks: list[str] = []
    for q, a in UNSEEN_PARAPHRASE_VAL:
        val_blocks.append(f"Hỏi: {q}\nĐáp: {a}\n<|endoftext|>\n")
    for blk in hf_val:
        val_blocks.append(f"{blk}\n<|endoftext|>\n")

    (OUT_DIR / "train.txt").write_text("".join(train_blocks), encoding="utf-8")
    (OUT_DIR / "val.txt").write_text("".join(val_blocks), encoding="utf-8")
    print(
        f"[vi_qa_v7] Built {len(train_blocks)} train blocks "
        f"({len(CORE_QA)} core VN x3 + {len(hf_train)} HF Alpaca concise) and "
        f"{len(val_blocks)} val blocks ({len(UNSEEN_PARAPHRASE_VAL)} unseen paraphrases + {len(hf_val)} HF val) "
        f"-> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
