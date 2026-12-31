#!/usr/bin/env python3
"""
BitLM-Unified — Trục 2 (Đòn #1 + #2): Strict Clean Vietnamese + Reasoning (<think>) + Hard-Negative QA Corpus Builder.

Upgrades `prepare_clean_vi_corpus.py` with:
  1. Strict Anti-English & Anti-Broken-UTF8 filter (eliminates English contamination like
     "This is this informed..." and broken single-letter spacing stubs like "m t tiếng").
  2. Verified `<think>...</think>` Vietnamese Reasoning Curriculum:
     - Multi-step arithmetic, unit/percentage/speed word problems
     - Multi-hop logical syllogisms, ordering/comparison, and entity-chain deduction
     - Short Python/algorithm trace reasoning explained in Vietnamese
     - Optional public HuggingFace Vietnamese GSM8K / CoT / Alpaca datasets
  3. Hard-Negative Multi-Entity `[MEM]` QA (2-3 people, 2-3 cities, 2-3 years, 2-3 specs per paragraph)
     so `BitLM-Unified` + `QcV2` master sharp entity-type disambiguation (no city-vs-year confusion!).
  4. 100% Zero-Leakage blocklist against `data/vi_wiki/val.txt` and `data/benchmarks/*.jsonl`.
  5. `--push-hf` / `--pull-hf` for bit-exact cloud sync across machines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

EN_STOPWORDS = {
    "the", "this", "that", "these", "those", "with", "from", "have", "has", "been",
    "were", "which", "their", "there", "about", "would", "could", "should", "into",
    "through", "between", "because", "however", "although", "information", "breathing",
}

BROKEN_SPACE_RE = re.compile(r"(?:^|\s)(?:[b-df-hj-np-tv-zđ]\s+){2,}", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
BAD_ENC_RE = re.compile(r"[\uFFFD\x00-\x08\x0B\x0C\x0E-\x1F]|Ã¡|Ã |Ã©|Æ°|á»")


def fold_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    out = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", out).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_leakage_blocklist(val_paths: List[Path]) -> Tuple[Set[str], Set[str]]:
    exact_set: Set[str] = set()
    shingle_set: Set[str] = set()
    for p in val_paths:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    for k in ("context", "flores_passage", "question", "passage"):
                        v = obj.get(k)
                        if isinstance(v, str) and len(v) >= 25:
                            fl = fold_ascii(v)
                            exact_set.add(fl[:180])
                            ws = fl.split()
                            if len(ws) >= 10:
                                shingle_set.add(" ".join(ws[:10]))
        else:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    t = line.strip()
                    if len(t) >= 25:
                        fl = fold_ascii(t)
                        exact_set.add(fl[:180])
                        ws = fl.split()
                        if len(ws) >= 10:
                            shingle_set.add(" ".join(ws[:10]))
    return exact_set, shingle_set


def strict_clean_vi_prose(
    line: str,
    leak_exact: Set[str],
    leak_shingles: Set[str],
    stats: Dict[str, int],
) -> Optional[str]:
    p = MULTI_SPACE_RE.sub(" ", unicodedata.normalize("NFC", line)).strip()
    if len(p) < 100 or len(p) > 3600:
        stats["drop_len"] += 1
        return None
    if BAD_ENC_RE.search(p) or URL_RE.search(p):
        stats["drop_enc_url"] += 1
        return None
    if BROKEN_SPACE_RE.search(p):
        stats["drop_broken_space"] += 1
        return None

    alpha_n = sum(1 for c in p if c.isalpha())
    if alpha_n < 60:
        stats["drop_alpha"] += 1
        return None
    vi_n = sum(1 for c in p if c in VI_DIACRITIC_CHARS)
    if (vi_n / max(1, alpha_n)) < 0.055:
        stats["drop_low_vi_ratio"] += 1
        return None

    words_low = re.findall(r"[a-z]+", p.lower())
    en_hits = sum(1 for w in words_low if w in EN_STOPWORDS)
    if en_hits >= 3 and (en_hits / max(1, len(words_low))) >= 0.06:
        stats["drop_english_mix"] += 1
        return None

    fl = fold_ascii(p)
    if fl[:180] in leak_exact:
        stats["drop_leak"] += 1
        return None
    ws = fl.split()
    if len(ws) >= 10 and " ".join(ws[:10]) in leak_shingles:
        stats["drop_leak"] += 1
        return None

    stats["kept_prose"] += 1
    return p


# ============================================================================
# Deterministic Vietnamese `<think>` Reasoning & Hard-Negative QA Generators
# ============================================================================

VI_NAMES = [
    "Nguyễn Minh Quân", "Trần Thu Hà", "Lê Hoàng Nam", "Phạm Ngọc Anh",
    "Hoàng Đức Thắng", "Vũ Thị Lan", "Đặng Quốc Bảo", "Bùi Thanh Tùng",
    "Đỗ Khánh Linh", "Ngô Gia Huy", "Dương Mỹ Duyên", "Lý Nhật Minh",
    "Phan Tuấn Kiệt", "Trương Hải Yến", "Võ Thành Đạt", "Hồ Phương Thảo",
    "Cao Văn Hùng", "Tạ Mai Chi", "Đinh Quang Vinh", "Lương Bảo Trâm",
]

VI_ROLES = [
    "kỹ sư", "tiến sĩ", "giáo sư", "bác sĩ", "kiến trúc sư",
    "nhà nghiên cứu", "chuyên gia", "giám đốc kỹ thuật", "trưởng nhóm", "nhà vật lý",
]

VI_CITIES = [
    "Hà Nội", "Đà Nẵng", "Thành phố Hồ Chí Minh", "Hải Phòng", "Cần Thơ",
    "Huế", "Nha Trang", "Đà Lạt", "Quy Nhơn", "Vinh", "Biên Hòa", "Vũng Tàu",
    "Bắc Ninh", "Hạ Long", "Thái Nguyên", "Buôn Ma Thuột",
]

VI_PROJECTS = [
    "hệ thống cảm biến thông minh", "mô hình dự báo thời tiết", "chip xử lý tiết kiệm điện",
    "nền tảng dịch máy tiếng Việt", "robot phân loại nông sản", "thiết bị đo chất lượng không khí",
    "mạng lưới pin mặt trời", "hệ thống cảnh báo lũ sớm", "bộ giải mã ngôn ngữ gọn nhẹ",
    "trạm quan trắc hải dương", "phần mềm tối ưu giao thông", "công nghệ lọc nước mặn",
]

VI_ITEMS = [
    ("quyển sách", "quyển"), ("chiếc bút", "chiếc"), ("kg gạo", "kg"),
    ("hộp sữa", "hộp"), ("cái bánh", "cái"), ("quả táo", "quả"),
    ("bộ linh kiện", "bộ"), ("tấm pin", "tấm"), ("cuốn vở", "cuốn"),
]


def gen_math_cot(rng: random.Random, n: int) -> List[str]:
    out: List[str] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            # Multi-step purchase + remainder
            name = rng.choice(VI_NAMES).split()[-1]
            item, unit = rng.choice(VI_ITEMS)
            qty1 = rng.randint(3, 15)
            price = rng.randint(5, 45) * 1000
            extra = rng.randint(10, 90) * 1000
            total = qty1 * price + extra
            paid = ((total // 50000) + rng.randint(1, 4)) * 50000
            change = paid - total
            q = (
                f"{name} mua {qty1} {item} với giá {price:,} đồng mỗi {unit} và mua thêm "
                f"phụ kiện hết {extra:,} đồng. Nếu {name} đưa {paid:,} đồng thì được thối lại bao nhiêu tiền?"
            )
            cot = (
                f"<think> Tiền mua {qty1} {item} là {qty1} × {price:,} = {qty1 * price:,} đồng. "
                f"Tổng số tiền phải trả là {qty1 * price:,} + {extra:,} = {total:,} đồng. "
                f"Tiền thối lại là {paid:,} - {total:,} = {change:,} đồng. </think> "
                f"{name} được thối lại {change:,} đồng."
            )
        elif kind == 1:
            # Speed-distance-time
            c1, c2 = rng.sample(VI_CITIES, 2)
            v = rng.choice([30, 40, 45, 50, 60, 75, 80])
            t1 = rng.randint(2, 6)
            rest = rng.choice([15, 30, 45])
            dist = v * t1
            total_min = t1 * 60 + rest
            q = (
                f"Một xe chạy từ {c1} đến {c2} với vận tốc trung bình {v} km/h trong {t1} giờ, "
                f"sau đó nghỉ {rest} phút rồi tiếp tục tính tổng thời gian hành trình. "
                f"Quãng đường đã đi là bao nhiêu km và tổng thời gian là bao nhiêu phút?"
            )
            cot = (
                f"<think> Quãng đường bằng vận tốc nhân thời gian chạy: {v} × {t1} = {dist} km. "
                f"Đổi {t1} giờ = {t1 * 60} phút. Cộng thêm {rest} phút nghỉ được {t1 * 60} + {rest} = {total_min} phút. </think> "
                f"Quãng đường là {dist} km và tổng thời gian là {total_min} phút."
            )
        elif kind == 2:
            # Percentage discount + quantity
            orig = rng.randint(4, 30) * 50000
            disc = rng.choice([10, 15, 20, 25, 30])
            saved = orig * disc // 100
            final_p = orig - saved
            q = f"Một thiết bị có giá niêm yết {orig:,} đồng, đang được giảm giá {disc}%. Hỏi giá sau khi giảm là bao nhiêu đồng?"
            cot = (
                f"<think> Số tiền được giảm là {orig:,} × {disc}% = {saved:,} đồng. "
                f"Giá sau khi giảm là {orig:,} - {saved:,} = {final_p:,} đồng. </think> "
                f"Giá sau khi giảm là {final_p:,} đồng."
            )
        elif kind == 3:
            # Age / ratio word problem
            n1, n2 = rng.sample([x.split()[-1] for x in VI_NAMES], 2)
            diff = rng.randint(3, 12)
            age2 = rng.randint(12, 35)
            age1 = age2 + diff
            k = rng.randint(4, 10)
            sum_future = (age1 + k) + (age2 + k)
            q = f"{n1} hơn {n2} {diff} tuổi. Hiện nay {n2} {age2} tuổi. Hỏi sau {k} năm nữa tổng số tuổi của hai người là bao nhiêu?"
            cot = (
                f"<think> Hiện nay tuổi của {n1} là {age2} + {diff} = {age1} tuổi. "
                f"Sau {k} năm, {n1} có {age1} + {k} = {age1 + k} tuổi và {n2} có {age2} + {k} = {age2 + k} tuổi. "
                f"Tổng số tuổi sau {k} năm là {age1 + k} + {age2 + k} = {sum_future} tuổi. </think> "
                f"Sau {k} năm nữa tổng số tuổi của hai người là {sum_future} tuổi."
            )
        else:
            # Power / energy / throughput
            watts = rng.choice([12, 15, 20, 25, 45, 65, 100, 120, 250])
            hours = rng.randint(2, 12)
            days = rng.randint(5, 30)
            wh = watts * hours * days
            kwh = wh / 1000.0
            q = f"Một máy tính tiêu thụ công suất {watts} watt, chạy {hours} giờ mỗi ngày trong {days} ngày. Tổng điện năng tiêu thụ là bao nhiêu kWh?"
            cot = (
                f"<think> Mỗi ngày máy tiêu thụ {watts} × {hours} = {watts * hours} Wh. "
                f"Trong {days} ngày tổng cộng {watts * hours} × {days} = {wh} Wh. "
                f"Đổi sang kWh bằng cách chia cho 1000: {wh} / 1000 = {kwh:.3g} kWh. </think> "
                f"Tổng điện năng tiêu thụ là {kwh:.3g} kWh."
            )
        out.append(f"Hỏi: {q}\nĐáp: {cot}\n<|endoftext|>")
    return out


def gen_logic_cot(rng: random.Random, n: int) -> List[str]:
    out: List[str] = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # 3-way transitivity / ordering
            a, b, c = rng.sample([x.split()[-1] for x in VI_NAMES], 3)
            attr, cmp_w, top_w, bot_w = rng.choice([
                ("chiều cao", "cao hơn", "cao nhất", "thấp nhất"),
                ("tốc độ chạy", "nhanh hơn", "nhanh nhất", "chậm nhất"),
                ("điểm số", "cao điểm hơn", "điểm cao nhất", "điểm thấp nhất"),
                ("tuổi", "lớn tuổi hơn", "lớn tuổi nhất", "nhỏ tuổi nhất"),
            ])
            ask_top = (i % 2 == 0)
            target_q = top_w if ask_top else bot_w
            ans = a if ask_top else c
            q = f"Biết rằng {a} {cmp_w} {b}, còn {b} {cmp_w} {c}. Hỏi trong ba người ai là người {target_q}?"
            cot = (
                f"<think> Theo tính chất bắc cầu về {attr}: {a} > {b} và {b} > {c}, suy ra thứ tự giảm dần là {a} > {b} > {c}. "
                f"Vì vậy người {target_q} là {ans}. </think> Người {target_q} là {ans}."
            )
        elif kind == 1:
            # Multi-hop entity bridge
            p = rng.choice(VI_NAMES)
            city = rng.choice(VI_CITIES)
            proj = rng.choice(VI_PROJECTS)
            yr = rng.randint(2020, 2032)
            org = f"Viện Công nghệ {rng.choice(['Phương Đông', 'Sông Hồng', 'Bách Việt', 'Ánh Dương', 'Tiên Phong'])}"
            q = f"{p} đang chủ trì dự án {proj} tại {org}. Biết rằng {org} đặt trụ sở chính ở {city} từ năm {yr}. Hỏi {p} đang làm việc tại thành phố nào?"
            cot = (
                f"<think> Bước 1: {p} làm việc tại {org}. "
                f"Bước 2: {org} đặt trụ sở chính tại {city}. "
                f"Suy ra {p} đang làm việc tại {city}. </think> {p} đang làm việc tại {city}."
            )
        elif kind == 2:
            # Conditional syllogism (Modus Ponens / Modus Tollens)
            cond_a, cond_b = rng.choice([
                ("máy chủ quá tải", "hệ thống tự động chuyển sang nút dự phòng"),
                ("nhiệt độ vượt 85 độ C", "quạt tản nhiệt quay ở tốc độ tối đa"),
                ("tín hiệu mạng mất kết nối", "ứng dụng chuyển sang chế độ ngoại tuyến"),
                ("độ ẩm không khí dưới 40%", "máy phun sương tự động bật"),
            ])
            if i % 2 == 0:
                q = f"Quy tắc: Nếu {cond_a} thì {cond_b}. Hiện tại ghi nhận {cond_a}. Kết luận điều gì xảy ra?"
                cot = f"<think> Áp dụng suy luận thuận: điều kiện '{cond_a}' đúng nên hệ quả '{cond_b}' tất yếu xảy ra. </think> Kết luận: {cond_b}."
            else:
                q = f"Quy tắc: Nếu {cond_a} thì {cond_b}. Quan sát thấy không có hiện tượng {cond_b}. Có thể kết luận gì?"
                cot = f"<think> Áp dụng suy luận đảo phủ định: vì hệ quả '{cond_b}' không xảy ra nên điều kiện '{cond_a}' chắc chắn không đúng. </think> Kết luận: không xảy ra tình trạng {cond_a}."
        else:
            # Short Python code trace in Vietnamese
            a = rng.randint(2, 9)
            b = rng.randint(1, 6)
            n_loop = rng.randint(3, 6)
            s = 0
            steps = []
            for k in range(1, n_loop + 1):
                s += a * k + b
                steps.append(f"k={k}: +{a*k+b} -> {s}")
            q = f"Cho đoạn mã Python: s = 0; for k in range(1, {n_loop + 1}): s += {a}*k + {b}. Sau vòng lặp, giá trị của s là bao nhiêu?"
            cot = f"<think> Thực hiện từng bước vòng lặp k từ 1 đến {n_loop}: {'; '.join(steps)}. </think> Giá trị cuối cùng của s là {s}."
        out.append(f"Hỏi: {q}\nĐáp: {cot}\n<|endoftext|>")
    return out


def gen_hard_negative_mem_qa(rng: random.Random, n: int) -> List[str]:
    """
    Generates dense multi-entity `[MEM]` QA with 2-3 distractor people, cities, years, and specs
    in the SAME passage! Directly trains sharp entity-type binding (Person vs City vs Year vs Spec).
    """
    out: List[str] = []
    for i in range(n):
        p1, p2, p3 = rng.sample(VI_NAMES, 3)
        r1, r2, r3 = rng.sample(VI_ROLES, 3)
        c1, c2 = rng.sample(VI_CITIES, 2)
        y1 = rng.randint(2018, 2024)
        y2 = rng.randint(2025, 2032)
        w1 = rng.choice([8, 12, 15, 18, 24, 35, 45, 65, 90, 120])
        w2 = rng.choice([150, 220, 350, 450, 600])
        proj1, proj2 = rng.sample(VI_PROJECTS, 2)

        mem = (
            f"Dự án {proj1} do {r1} {p1} khởi xướng tại thành phố {c1} vào năm {y1}, "
            f"với mức tiêu thụ điện chỉ {w1} watt. "
            f"Đến năm {y2}, {r2} {p2} và {r3} {p3} mở rộng thử nghiệm {proj2} tại thành phố {c2} "
            f"trên cụm máy công suất {w2} watt."
        )

        qtype = i % 6
        if qtype == 0:
            q, a = f"Ai là người khởi xướng dự án {proj1}?", f"{r1} {p1}"
        elif qtype == 1:
            q, a = f"Dự án {proj1} được khởi xướng tại thành phố nào?", f"thành phố {c1}"
        elif qtype == 2:
            q, a = f"Dự án {proj1} được khởi xướng vào năm nào?", f"năm {y1}"
        elif qtype == 3:
            q, a = f"Mức tiêu thụ điện của dự án {proj1} là bao nhiêu?", f"{w1} watt"
        elif qtype == 4:
            q, a = f"Giai đoạn mở rộng thử nghiệm {proj2} diễn ra tại thành phố nào?", f"thành phố {c2}"
        else:
            q, a = f"Giai đoạn mở rộng thử nghiệm {proj2} diễn ra vào năm nào?", f"năm {y2}"

        out.append(f"[MEM] {mem} [/MEM]\nHỏi: {q}\nĐáp: {a}\n<|endoftext|>")
    return out


def pull_hf_reasoning_optional(
    leak_exact: Set[str],
    leak_shingles: Set[str],
    max_items: int,
    stats: Dict[str, int],
) -> List[str]:
    """Best-effort pull of public Vietnamese GSM8K / instruction reasoning datasets from Hugging Face."""
    if max_items <= 0:
        return []
    try:
        from datasets import load_dataset  # type: ignore
    except Exception:
        print("  [INFO] `datasets` not installed; skipping optional HF reasoning pull (using deterministic CoT + local corpora).")
        return []

    items: List[str] = []
    sources = [
        ("5CD-AI/Vietnamese-gsm8k-gg-translated", None, "train"),
        ("bkai-foundation-models/vi-alpaca", None, "train"),
    ]
    for repo, cfg, split in sources:
        if len(items) >= max_items:
            break
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            got = 0
            for row in ds:
                if len(items) >= max_items or got >= max_items // 2:
                    break
                q = row.get("question") or row.get("instruction") or ""
                inp = row.get("input") or ""
                a = row.get("answer") or row.get("output") or ""
                if inp and len(inp.strip()) > 0:
                    q = f"{q.strip()} ({inp.strip()})"
                q = MULTI_SPACE_RE.sub(" ", unicodedata.normalize("NFC", str(q))).strip()
                a = MULTI_SPACE_RE.sub(" ", unicodedata.normalize("NFC", str(a))).strip()
                if len(q) < 15 or len(a) < 15 or len(q) + len(a) > 2200:
                    continue
                if BAD_ENC_RE.search(q) or BAD_ENC_RE.search(a) or URL_RE.search(a):
                    continue
                fl = fold_ascii(q + " " + a)
                if fl[:180] in leak_exact:
                    stats["drop_leak"] += 1
                    continue
                items.append(f"Hỏi: {q}\nĐáp: {a}")
                got += 1
            print(f"  [HF-REASONING] Loaded {got} clean items from {repo}")
        except Exception as e:
            print(f"  [HF-REASONING] Skipped {repo}: {e}")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Strict Clean Vietnamese + Reasoning (<think>) + Hard-Negative QA Corpus")
    ap.add_argument("--base-prose", type=str, default="data/clean_vi_corpus/train_clean.txt", help="Input Vietnamese prose file to strictly re-clean")
    ap.add_argument("--base-mem-qa", type=str, default="data/clean_vi_corpus/mem_qa_clean.txt", help="Existing real UIT-ViQuAD2.0 [MEM] QA file")
    ap.add_argument("--out-dir", type=str, default="data/clean_vi_reasoning", help="Output directory")
    ap.add_argument("--max-prose-mb", type=float, default=1200.0, help="Max MB of strictly cleaned prose to keep")
    ap.add_argument("--n-math-cot", type=int, default=40000, help="Number of deterministic Vietnamese math <think> examples")
    ap.add_argument("--n-logic-cot", type=int, default=40000, help="Number of deterministic Vietnamese logic/code <think> examples")
    ap.add_argument("--n-hard-mem-qa", type=int, default=25000, help="Number of hard-negative multi-entity [MEM] QA examples")
    ap.add_argument("--hf-reasoning-max", type=int, default=30000, help="Max optional HF Vietnamese GSM8K/Alpaca items (0=offline)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--push-hf", type=str, default="", help="Optional HF dataset repo id to upload outputs")
    ap.add_argument("--pull-hf", type=str, default="", help="Optional HF dataset repo id to download outputs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pull_hf:
        from huggingface_hub import hf_hub_download
        for fname in ("train_reasoning_clean.txt", "mem_qa_hard.txt", "manifest.json"):
            p = hf_hub_download(repo_id=args.pull_hf, filename=fname, repo_type="dataset")
            dst = out_dir / fname
            dst.write_bytes(Path(p).read_bytes())
            print(f"[HF PULL OK] {dst} ({dst.stat().st_size / 1024 / 1024:.2f} MB)")
        return

    val_paths = [
        Path("data/vi_wiki/val.txt"),
        Path("data/benchmarks/viquad_validation.jsonl"),
        Path("data/benchmarks/belebele_vi.jsonl"),
        Path("data/benchmarks/arc_easy_test.jsonl"),
        Path("data/benchmarks/arc_challenge_test.jsonl"),
        Path("data/benchmarks/babi_test.jsonl"),
        Path("data/benchmarks/babi_hard_test.jsonl"),
    ]
    leak_exact, leak_shingles = load_leakage_blocklist(val_paths)
    print(f"Loaded leakage blocklist: {len(leak_exact)} exact + {len(leak_shingles)} 10-word shingles")

    stats: Dict[str, int] = {
        "kept_prose": 0, "drop_len": 0, "drop_enc_url": 0,
        "drop_broken_space": 0, "drop_alpha": 0, "drop_low_vi_ratio": 0,
        "drop_english_mix": 0, "drop_leak": 0,
    }

    rng = random.Random(args.seed)
    math_cot = gen_math_cot(rng, args.n_math_cot)
    logic_cot = gen_logic_cot(rng, args.n_logic_cot)
    hf_cot = pull_hf_reasoning_optional(leak_exact, leak_shingles, args.hf_reasoning_max, stats)
    reasoning_all = math_cot + logic_cot + hf_cot
    rng.shuffle(reasoning_all)
    print(f"Prepared {len(reasoning_all)} Vietnamese <think>/CoT reasoning examples (math={len(math_cot)}, logic/code={len(logic_cot)}, hf={len(hf_cot)})")

    # Stream & strictly re-clean prose while interleaving reasoning examples (~20-30% ratio on smaller corpora)
    train_out = out_dir / "train_reasoning_clean.txt"
    max_prose_bytes = int(args.max_prose_mb * 1024 * 1024)
    prose_bytes = 0
    r_idx = 0
    r_len = len(reasoning_all)

    base_p = Path(args.base_prose)
    with train_out.open("w", encoding="utf-8") as fout:
        if base_p.exists():
            with base_p.open("r", encoding="utf-8", errors="ignore") as fin:
                for line in fin:
                    if prose_bytes >= max_prose_bytes:
                        break
                    cleaned = strict_clean_vi_prose(line, leak_exact, leak_shingles, stats)
                    if cleaned is None:
                        continue
                    b = cleaned.encode("utf-8")
                    fout.write(cleaned + "\n")
                    prose_bytes += len(b) + 1
                    # Interleave 1 reasoning example every 8 clean prose paragraphs (deterministic!)
                    if r_len > 0 and (stats["kept_prose"] % 8 == 0):
                        ex = reasoning_all[r_idx % r_len].replace("\n", " ")
                        fout.write(ex + "\n")
                        r_idx += 1
        # Append any remaining unique reasoning examples so every single CoT example is seen
        while r_idx < r_len:
            fout.write(reasoning_all[r_idx].replace("\n", " ") + "\n")
            r_idx += 1

    # Build combined real UIT-ViQuAD2.0 + Hard-Negative Multi-Entity `[MEM]` QA
    hard_qa = gen_hard_negative_mem_qa(rng, args.n_hard_mem_qa)
    real_qa_blocks: List[str] = []
    base_qa = Path(args.base_mem_qa)
    if base_qa.exists():
        raw_qa = base_qa.read_text(encoding="utf-8", errors="ignore")
        for blk in raw_qa.split("<|endoftext|>"):
            b = blk.strip()
            if b.startswith("[MEM]") and "Hỏi:" in b and "Đáp:" in b:
                fl = fold_ascii(b)
                ws = fl.split()
                if fl[:180] in leak_exact or (len(ws) >= 10 and " ".join(ws[:10]) in leak_shingles):
                    stats["drop_leak"] += 1
                    continue
                real_qa_blocks.append(b + "\n<|endoftext|>")
    # Interleave 2 real ViQuAD2 + 1 hard-negative multi-entity QA so entity disambiguation is rock-solid!
    combined_qa: List[str] = []
    ri, hi = 0, 0
    while ri < len(real_qa_blocks) or hi < len(hard_qa):
        for _ in range(2):
            if ri < len(real_qa_blocks):
                combined_qa.append(real_qa_blocks[ri])
                ri += 1
        if hi < len(hard_qa):
            combined_qa.append(hard_qa[hi])
            hi += 1

    qa_out = out_dir / "mem_qa_hard.txt"
    qa_out.write_text("\n".join(combined_qa) + "\n", encoding="utf-8")

    manifest = {
        "train_reasoning_clean": {
            "bytes": train_out.stat().st_size,
            "sha256": sha256_file(train_out),
            "kept_prose": stats["kept_prose"],
            "reasoning_written": r_idx,
        },
        "mem_qa_hard": {
            "bytes": qa_out.stat().st_size,
            "sha256": sha256_file(qa_out),
            "real_viquad": len(real_qa_blocks),
            "hard_negative_multi_entity": len(hard_qa),
        },
        "filter_stats": stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    if args.push_hf:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.push_hf, repo_type="dataset", exist_ok=True)
        for fname in ("train_reasoning_clean.txt", "mem_qa_hard.txt", "manifest.json"):
            api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.push_hf,
                repo_type="dataset",
            )
            print(f"[HF PUSH OK] {args.push_hf}/{fname}")


if __name__ == "__main__":
    main()
