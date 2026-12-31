#!/usr/bin/env python3
"""
BitLM-1.58 — Comprehensive Zero-Dependency Rust CPU Evaluation Suite for Qwen3 / Qwen2.5 `.bitnet` Models.

Runs 100% through `./target/release/bitlm` (W1.58A8 NEON/AVX2 2-bit packed engine) and evaluates:
  1. Speed & Memory (`v7-bench`: 1T / 4T / 8T CPU tok/s, GOPS, packed 2-bit RAM)
  2. Language Modeling (`v7-eval`: exact Val Pure BPB, Word PPL, Top-1, Top-5 on `vi_wiki/val.txt`)
  3. Hard-Negative Multi-Entity `[MEM]` QA (6/6 exact entity binding across 2 people/cities/years/specs)
  4. Real Unseen `UIT-ViQuAD 2.0` Validation (20 samples with automated EM & Token-F1)
  5. Unseen Vietnamese Reasoning (`<think>` Math + Logic + Python trace, with automated answer checks)
  6. Bilingual EN + VI + Coding (Python, Rust, SQL, debugging, translation)

Usage:
  # Auto-download from HF and run full suite:
  python3 scripts/eval_qwen3_bitnet.py --hf-download

  # Or evaluate any local `.bitnet` file:
  python3 scripts/eval_qwen3_bitnet.py --load checkpoints/bitlm158_qwen3_4b_v32k.bitnet
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple


BIN = "./target/release/bitlm"


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower().strip())
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = re.sub(r"<\|.*?\|>", "", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = norm_text(pred).split()
    g_toks = norm_text(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common: Dict[str, int] = {}
    for t in p_toks:
        common[t] = common.get(t, 0) + 1
    hit = 0
    for t in g_toks:
        if common.get(t, 0) > 0:
            hit += 1
            common[t] -= 1
    if hit == 0:
        return 0.0
    prec = hit / len(p_toks)
    rec = hit / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def run_rust_prompt(
    ckpt: str,
    prompt: str,
    max_len: int = 256,
    temp: float = 0.0,
    chatml: bool = True,
    no_think: bool = False,
    system: Optional[str] = None,
    threads: int = 0,
    rep_penalty: float = 1.05,
) -> Tuple[str, str]:
    cmd = [
        BIN,
        "v7-chat",
        "--load",
        ckpt,
        "--len",
        str(max_len),
        "--temp",
        str(temp),
        "--rep-penalty",
        str(rep_penalty),
        "--seed",
        "42",
        "--prompt",
        prompt,
    ]
    if threads > 0:
        cmd += ["--threads", str(threads)]
    if chatml:
        cmd.append("--chatml")
    if no_think:
        cmd.append("--no-think")
    if system:
        cmd += ["--system", system]

    r = subprocess.run(cmd, text=True, capture_output=True, check=True)
    idx = r.stdout.find("bitlm-v7> ")
    if idx == -1:
        return r.stdout.strip(), ""
    body = r.stdout[idx + len("bitlm-v7> ") :]
    stat_idx = body.rfind("\n  [")
    if stat_idx != -1:
        gen = body[:stat_idx].strip()
        stat = body[stat_idx:].strip()
    else:
        gen = body.strip()
        stat = ""
    return gen, stat


def download_from_hf(repo_id: str, filename: str, dst: str) -> str:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    commits = api.list_repo_commits(repo_id)
    print("Recent HF commits:")
    for c in commits[:4]:
        print(f"  {c.created_at} | {c.title}")
    print(f"Downloading {repo_id}/{filename} -> {dst} ...")
    src = hf_hub_download(repo_id=repo_id, filename=filename, force_download=True)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Saved {dst} ({os.path.getsize(dst)/1e6:.2f} MB)")
    return dst


def main():
    ap = argparse.ArgumentParser(description="Comprehensive Rust CPU benchmark for BitLM-1.58 Qwen3/Qwen2.5 .bitnet")
    ap.add_argument("--load", type=str, default="checkpoints/bitlm158_qwen3_4b_v32k.bitnet")
    ap.add_argument("--hf-download", action="store_true", help="Pull latest .bitnet from HF before evaluating")
    ap.add_argument("--hf-repo", type=str, default="truonglv4/bitlm-unified-vi")
    ap.add_argument("--hf-file", type=str, default="bitlm158_qwen3_4b_v32k/bitlm158_qwen3_4b_v32k.bitnet")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--val-bytes", type=int, default=60000, help="Bytes of vi_wiki/val.txt for v7-eval (60KB ~ fast & accurate)")
    ap.add_argument("--viquad-n", type=int, default=20, help="Number of unseen UIT-ViQuAD2.0 validation samples")
    ap.add_argument("--skip-val", action="store_true", help="Skip vi_wiki/val.txt v7-eval")
    ap.add_argument("--report", type=str, default="checkpoints/eval_qwen3_4b_report.json")
    args = ap.parse_args()

    assert os.path.exists(BIN), "Build Rust release binary first: cargo build --release"

    if args.hf_download:
        download_from_hf(args.hf_repo, args.hf_file, args.load)
    assert os.path.exists(args.load), f"Checkpoint not found: {args.load}"

    report: Dict[str, object] = {"checkpoint": args.load, "size_mb": round(os.path.getsize(args.load) / 1e6, 2)}
    t_all = time.time()

    # ------------------------------------------------------------------
    # 1. Speed & Memory Benchmark (`v7-bench`)
    # ------------------------------------------------------------------
    print("\n================ 1. SPEED & MEMORY (`v7-bench`) ================")
    for th in [1, 4, args.threads]:
        r = subprocess.run(
            [BIN, "v7-bench", "--load", args.load, "--tokens", "32", "--threads", str(th)],
            text=True, capture_output=True, check=True,
        )
        print(f"--- threads={th} ---")
        for ln in r.stdout.splitlines():
            if ln.startswith(("Arch", "Params", "Memory", "Run")):
                print(" ", ln)
    report["bench_done"] = True

    # ------------------------------------------------------------------
    # 2. Exact Language Modeling Eval (`v7-eval` on `vi_wiki/val.txt`)
    # ------------------------------------------------------------------
    if not args.skip_val and os.path.exists("data/vi_wiki/val.txt"):
        print(f"\n================ 2. VI_WIKI VAL EVAL (`max_bytes={args.val_bytes}`) ================")
        r = subprocess.run(
            [
                BIN, "v7-eval",
                "--load", args.load,
                "--val", "data/vi_wiki/val.txt",
                "--max-bytes", str(args.val_bytes),
                "--threads", str(args.threads),
            ],
            text=True, capture_output=True, check=True,
        )
        print(r.stdout.strip())
        report["vi_wiki_eval"] = r.stdout.strip()

    # ------------------------------------------------------------------
    # 3. Hard-Negative Multi-Entity `[MEM]` QA (6/6 entity binding test)
    # ------------------------------------------------------------------
    print("\n================ 3. HARD-NEGATIVE MULTI-ENTITY [MEM] QA (6/6) ================")
    mem_para = (
        "Kỹ sư Trần Minh Đức làm việc tại phòng thí nghiệm Sao Mai đặt ở thành phố Đà Nẵng từ năm 2029, "
        "chế tạo chip lượng tử công suất 12 watt. Trong khi đó, tiến sĩ Lê Hồng Nhung công tác tại trung tâm Bạch Đằng "
        "ở thành phố Huế từ năm 2024, phát triển cảm biến tiêu thụ 45 watt."
    )
    mem_sys = "Chỉ dựa vào thông tin trong [MEM] để trả lời thật ngắn gọn, chính xác, không bịa thêm."
    mem_tests = [
        ("MEM-1 person1->city", "Kỹ sư Trần Minh Đức làm việc ở thành phố nào?", "đà nẵng"),
        ("MEM-2 person1->year", "Kỹ sư Trần Minh Đức bắt đầu làm việc từ năm nào?", "2029"),
        ("MEM-3 person1->spec", "Chip lượng tử do Trần Minh Đức chế tạo có công suất bao nhiêu?", "12 watt"),
        ("MEM-4 person2->city", "Tiến sĩ Lê Hồng Nhung công tác ở thành phố nào?", "huế"),
        ("MEM-5 person2->spec", "Cảm biến của Lê Hồng Nhung tiêu thụ công suất bao nhiêu?", "45 watt"),
        ("MEM-6 person2->year", "Tiến sĩ Lê Hồng Nhung làm việc từ năm nào?", "2024"),
    ]
    mem_pass = 0
    mem_results = []
    for name, q, expected in mem_tests:
        p = f"[MEM] {mem_para} [/MEM]\nCâu hỏi: {q}"
        gen, stat = run_rust_prompt(args.load, p, max_len=48, temp=0.0, chatml=True, no_think=True, system=mem_sys, threads=args.threads)
        ok = expected in norm_text(gen)
        mem_pass += int(ok)
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}: expected={expected!r} | got={gen!r} {stat}")
        mem_results.append({"name": name, "expected": expected, "got": gen, "pass": ok})
    print(f"  => Multi-Entity [MEM] Score: {mem_pass}/{len(mem_tests)}")
    report["mem_multi_entity"] = {"score": f"{mem_pass}/{len(mem_tests)}", "items": mem_results}

    # ------------------------------------------------------------------
    # 4. Unseen Real UIT-ViQuAD 2.0 Validation
    # ------------------------------------------------------------------
    vq_path = Path("data/benchmarks/viquad_validation.jsonl")
    if vq_path.exists() and args.viquad_n > 0:
        print(f"\n================ 4. UNSEEN UIT-ViQuAD 2.0 ({args.viquad_n} samples) ================")
        f1s, ems = [], []
        cnt = 0
        with vq_path.open("r", encoding="utf-8") as f:
            for ln in f:
                ex = json.loads(ln)
                ans = ex.get("answer") or (ex.get("answers", {}).get("text", [None])[0] if isinstance(ex.get("answers"), dict) else None)
                ctx = ex.get("context", "")
                q = ex.get("question", "")
                if not ans or not (120 < len(ctx) < 900):
                    continue
                p = f"[MEM] {ctx} [/MEM]\nCâu hỏi: {q}"
                gen, _ = run_rust_prompt(args.load, p, max_len=48, temp=0.0, chatml=True, no_think=True, system=mem_sys, threads=args.threads)
                f1 = token_f1(gen, ans)
                em = 1.0 if (norm_text(ans) in norm_text(gen) or norm_text(gen) == norm_text(ans)) else 0.0
                f1s.append(f1)
                ems.append(em)
                cnt += 1
                if cnt <= 6:
                    print(f"  [{cnt:02d}] F1={f1*100:5.1f}% | gold={ans!r} | got={gen!r}")
                if cnt >= args.viquad_n:
                    break
        avg_f1 = 100.0 * sum(f1s) / max(1, len(f1s))
        avg_em = 100.0 * sum(ems) / max(1, len(ems))
        print(f"  => UIT-ViQuAD2.0 ({cnt} unseen): Token-F1 = {avg_f1:.1f}% | Contains/EM = {avg_em:.1f}%")
        report["viquad_unseen"] = {"n": cnt, "token_f1": round(avg_f1, 2), "em_contains": round(avg_em, 2)}

    # ------------------------------------------------------------------
    # 5. Unseen Vietnamese Reasoning (<think> Math + Logic + Python)
    # ------------------------------------------------------------------
    print("\n================ 5. UNSEEN REASONING (<think> MATH + LOGIC + CODE) ================")
    reason_sys = "Bạn là trợ lý suy luận chính xác. Hãy suy nghĩ rõ ràng từng bước rồi đưa ra kết quả cuối cùng."
    reason_tests = [
        ("MATH-1 discount (250k -20%)", "Một chiếc áo có giá niêm yết 250,000 đồng, được giảm giá 20%. Hỏi giá sau khi giảm là bao nhiêu?", ["200000", "200 000"]),
        ("MATH-2 3-step change (37,000)", "Lan mua 4 quyển vở giá 12,000 đồng một quyển và 3 cây bút giá 5,000 đồng một cây. Lan đưa 100,000 đồng, hỏi được thối lại bao nhiêu?", ["37000", "37 000"]),
        ("MATH-3 kWh (1500W x 4h x 10d = 60)", "Một máy bơm công suất 1500 W chạy liên tục 4 giờ mỗi ngày trong 10 ngày. Hỏi tổng điện năng tiêu thụ theo kWh?", ["60"]),
        ("MATH-4 speed-time (240km, 270p)", "Một ô tô chạy với vận tốc 60 km/h trong 4 giờ, sau đó nghỉ 30 phút. Hỏi tổng quãng đường đi được (km) và tổng thời gian (phút)?", ["240", "270"]),
        ("LOGIC-1 modus tollens", "Nếu trời mưa thì đường ướt. Hôm nay đường không ướt. Vậy trời có mưa không? Giải thích ngắn gọn.", ["không mưa", "khong mua"]),
        ("CODE-1 python trace (24)", "Đoạn code Python sau in ra số gì: `s = 0; for k in range(1, 4): s += 3*k + 2; print(s)`?", ["24"]),
        ("CODE-2 python list comp (56)", "Đoạn code Python sau in ra số gì: `a = [2, 4, 6]; print(sum(x*x for x in a))`?", ["56"]),
    ]
    r_pass = 0
    r_items = []
    for name, q, keys in reason_tests:
        gen, stat = run_rust_prompt(args.load, q, max_len=280, temp=0.0, chatml=True, no_think=False, system=reason_sys, threads=args.threads)
        # Check final answer part (after </think> if present)
        tail = gen.split("</think>")[-1] if "</think>" in gen else gen
        norm_tail = norm_text(tail)
        ok = all(any(k in norm_tail for k in ([kw] if isinstance(kw, str) else kw)) for kw in ([keys] if name != "MATH-4 speed-time (240km, 270p)" else [["240"], ["270"]]))
        r_pass += int(ok)
        mark = "PASS" if ok else "FAIL"
        preview = tail.replace("\n", " ")[:180]
        print(f"  [{mark}] {name}: {preview!r} {stat}")
        r_items.append({"name": name, "pass": ok, "output": gen})
    print(f"  => Unseen Reasoning Score: {r_pass}/{len(reason_tests)}")
    report["reasoning"] = {"score": f"{r_pass}/{len(reason_tests)}", "items": r_items}

    # ------------------------------------------------------------------
    # 6. Bilingual EN + VI + Coding Practical Prompts
    # ------------------------------------------------------------------
    print("\n================ 6. PRACTICAL EN + VI + CODING SAMPLES ================")
    practical = [
        ("VI-PROSE", "Giải thích ngắn gọn trong 3 câu: Lượng tử hóa 1.58-bit giúp ích gì khi chạy LLM trên CPU?"),
        ("EN-CODE", "Write a concise Python function `is_prime(n: int) -> bool` with O(sqrt(n)) complexity."),
        ("RUST-CODE", "Write a 5-line Rust function that reverses words in a `&str` and returns a `String`."),
    ]
    p_items = []
    for name, q in practical:
        gen, stat = run_rust_prompt(args.load, q, max_len=160, temp=0.1, chatml=True, no_think=True, threads=args.threads)
        print(f"--- [{name}] {stat} ---\n{gen}\n")
        p_items.append({"name": name, "output": gen, "stat": stat})
    report["practical"] = p_items
    report["elapsed_s"] = round(time.time() - t_all, 1)

    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full evaluation report -> {args.report} (total {report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
