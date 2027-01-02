#!/usr/bin/env python3
"""
BitLM International Standard Benchmark Suite for `.bitnet` Models (`BITNV701`–`BITNV704`).

Evaluates any `.bitnet` checkpoint via `bitlm serve` (single model load in VRAM/RAM) across:
  1. UIT-ViQuAD 2.0        (Vietnamese Reading Comprehension — EM & Token-F1)
  2. Meta Belebele vie_Latn (Vietnamese 4-Choice Reading Comprehension — Accuracy)
  3. AI2 ARC-Easy          (English Science 4-Choice — Accuracy)
  4. Meta bAbI QA          (Multi-hop & Deduction Tasks 1,2,3,15 — Accuracy)
  5. GSM8K                 (Grade School Math Reasoning — Numeric EM)
  6. HumanEval             (Python Code Generation — Subprocess Unit-Test pass@1)
  7. NIAH                  (Needle-in-a-Haystack Long-Context Memory 512..1536 tok — EM)
  8. WikiText-2 Test       (Official Language Modeling BPB / Word PPL via `bitlm v7-eval`)

Usage:
  python scripts/eval_international_suite.py --load checkpoints/bitlm2bit_qwen3_1.7b_v48k.bitnet --device gpu --limit 40
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


BENCH_DIR = Path("data/benchmarks")


def get_bin() -> str:
    if os.name == "nt" and Path("target/release/bitlm.exe").exists():
        return str(Path("target/release/bitlm.exe").resolve())
    return str(Path("target/release/bitlm").resolve())


def ensure_extra_benchmarks() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset

    gsm_path = BENCH_DIR / "gsm8k_test.jsonl"
    if not gsm_path.exists():
        print("[Download] Fetching openai/gsm8k (test)...", flush=True)
        ds = load_dataset("openai/gsm8k", "main", split="test")
        with gsm_path.open("w", encoding="utf-8") as f:
            for row in ds:
                ans = row["answer"].split("####")[-1].strip().replace(",", "")
                f.write(json.dumps({"question": row["question"].strip(), "answer": ans}, ensure_ascii=False) + "\n")
        print(f"Saved -> {gsm_path}", flush=True)

    he_path = BENCH_DIR / "humaneval_test.jsonl"
    if not he_path.exists():
        print("[Download] Fetching openai/openai_humaneval (test)...", flush=True)
        ds = load_dataset("openai/openai_humaneval", split="test")
        with he_path.open("w", encoding="utf-8") as f:
            for row in ds:
                f.write(
                    json.dumps(
                        {
                            "task_id": row["task_id"],
                            "prompt": row["prompt"],
                            "test": row["test"],
                            "entry_point": row["entry_point"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"Saved -> {he_path}", flush=True)

    wt_path = BENCH_DIR / "wikitext2_test.txt"
    if not wt_path.exists():
        print("[Download] Fetching Salesforce/wikitext (wikitext-2-raw-v1 test)...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        with wt_path.open("w", encoding="utf-8") as f:
            for row in ds:
                t = row["text"].strip()
                if t:
                    f.write(t + "\n")
        print(f"Saved -> {wt_path}", flush=True)


def load_jsonl(path: Path, limit: int = 0) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit > 0 and len(rows) >= limit:
                    break
    return rows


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


def clean_reply(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = re.sub(r"<\|.*?\|>", "", s)
    return s.strip()


def chat_api(port: int, prompt: str, max_tokens: int = 64, temp: float = 0.0) -> str:
    payload = json.dumps(
        {
            "model": "bitlm",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temp,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return clean_reply(data["choices"][0]["message"]["content"])


def extract_choice_abcd(reply: str) -> str:
    r = reply.strip().upper()
    m = re.search(r"\b([ABCD])\b", r)
    if m:
        return m.group(1)
    for ch in r:
        if ch in "ABCD":
            return ch
    return ""


def eval_viquad(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "viquad_validation.jsonl", limit)
    ems, f1s = [], []
    for r in rows:
        p = f"Đoạn văn: {r['context'][:1800]}\nCâu hỏi: {r['question']}\nTrả lời ngắn gọn bằng cụm từ chính xác trong đoạn văn:"
        pred = chat_api(port, p, max_tokens=48)
        golds = r.get("all_answers") or [r["answer"]]
        em = max(1.0 if norm_text(pred) == norm_text(g) else 0.0 for g in golds)
        f1 = max(token_f1(pred, g) for g in golds)
        ems.append(em)
        f1s.append(f1)
    n = max(1, len(rows))
    return {"n": len(rows), "em": 100.0 * sum(ems) / n, "f1": 100.0 * sum(f1s) / n}


def eval_belebele(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "belebele_vi.jsonl", limit)
    ok = 0
    letters = ["A", "B", "C", "D"]
    for r in rows:
        p = (
            f"Đoạn văn: {r['passage'][:1800]}\nCâu hỏi: {r['question']}\n"
            f"A. {r['choices'][0]}\nB. {r['choices'][1]}\nC. {r['choices'][2]}\nD. {r['choices'][3]}\n"
            f"Chỉ trả lời 1 chữ cái (A, B, C hoặc D):"
        )
        pred = extract_choice_abcd(chat_api(port, p, max_tokens=16))
        gold = letters[int(r["answer_idx"])]
        if pred == gold:
            ok += 1
    n = max(1, len(rows))
    return {"n": len(rows), "acc": 100.0 * ok / n}


def eval_arc_easy(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "arc_easy_test.jsonl", limit)
    ok = 0
    letters = ["A", "B", "C", "D"]
    for r in rows:
        ch = r["choices"]
        opts = "\n".join(f"{letters[i]}. {ch[i]}" for i in range(min(4, len(ch))))
        p = f"Question: {r['question']}\n{opts}\nAnswer with one letter only (A, B, C, or D):"
        pred = extract_choice_abcd(chat_api(port, p, max_tokens=16))
        gold = letters[int(r["answer_idx"])]
        if pred == gold:
            ok += 1
    n = max(1, len(rows))
    return {"n": len(rows), "acc": 100.0 * ok / n}


def eval_babi(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "babi_test.jsonl", limit)
    ok = 0
    for r in rows:
        p = f"Story:\n{r['passage']}\nQuestion: {r['question']}\nAnswer in one word:"
        pred = norm_text(chat_api(port, p, max_tokens=16))
        gold = norm_text(r["answer"])
        if gold and (pred == gold or gold in pred.split()[:3]):
            ok += 1
    n = max(1, len(rows))
    return {"n": len(rows), "acc": 100.0 * ok / n}


def eval_gsm8k(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "gsm8k_test.jsonl", limit)
    ok = 0
    for r in rows:
        p = f"Solve step by step and end with the final number.\nQuestion: {r['question']}\nAnswer:"
        pred = chat_api(port, p, max_tokens=128)
        nums = re.findall(r"-?\d+(?:\.\d+)?", pred.replace(",", ""))
        pred_num = nums[-1] if nums else ""
        if pred_num == r["answer"]:
            ok += 1
    n = max(1, len(rows))
    return {"n": len(rows), "acc": 100.0 * ok / n}


def eval_humaneval(port: int, limit: int) -> Dict[str, float]:
    rows = load_jsonl(BENCH_DIR / "humaneval_test.jsonl", limit)
    ok = 0
    for r in rows:
        p = f"Complete the following Python function. Output only Python code.\n{r['prompt']}"
        gen = chat_api(port, p, max_tokens=160)
        m = re.search(r"```(?:python)?\n(.*?)```", gen, flags=re.DOTALL)
        code_body = m.group(1) if m else gen
        if f"def {r['entry_point']}" not in code_body:
            code_body = r["prompt"] + "\n    " + code_body.lstrip()
        full_prog = f"{code_body}\n\n{r['test']}\n\ncheck({r['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(full_prog)
            tpath = tf.name
        try:
            res = subprocess.run([sys.executable, tpath], capture_output=True, timeout=3)
            if res.returncode == 0:
                ok += 1
        except Exception:
            pass
        finally:
            try:
                os.unlink(tpath)
            except OSError:
                pass
    n = max(1, len(rows))
    return {"n": len(rows), "pass1": 100.0 * ok / n}


def eval_niah(port: int, trials_per_len: int = 10) -> Dict[str, float]:
    rng = random.Random(2027)
    filler = "The quick brown fox jumps over the lazy dog while researchers analyze distributed systems and neural quantization. "
    res_map: Dict[str, float] = {}
    for target_words in (350, 700, 1050):
        ok = 0
        for _ in range(trials_per_len):
            code = str(rng.randint(10000, 99999))
            words = (filler * ((target_words // 18) + 2)).split()[:target_words]
            ins = rng.randint(len(words) // 10, (len(words) * 9) // 10)
            needle = f"The secret passkey for this session is {code}."
            ctx = " ".join(words[:ins]) + " " + needle + " " + " ".join(words[ins:])
            p = f"Context:\n{ctx}\nQuestion: What is the secret passkey? Reply with the 5-digit number only:"
            pred = chat_api(port, p, max_tokens=16)
            if code in pred:
                ok += 1
        res_map[f"w{target_words}"] = 100.0 * ok / max(1, trials_per_len)
    res_map["avg"] = sum(res_map.values()) / len(res_map)
    return res_map


def main() -> None:
    ap = argparse.ArgumentParser(description="BitLM International Standard Benchmark Suite")
    ap.add_argument("--load", type=str, required=True, help="Path to .bitnet checkpoint")
    ap.add_argument("--device", type=str, default="gpu", help="gpu | cpu | auto")
    ap.add_argument("--gpu-layers", type=int, default=-1, help="Optional --gpu-layers N")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--limit", type=int, default=50, help="Max items per suite (0 = full official split)")
    ap.add_argument("--run-ppl", action="store_true", help="Also run WikiText-2 test PPL via v7-eval")
    args = ap.parse_args()

    ensure_extra_benchmarks()
    bin_path = get_bin()
    assert Path(bin_path).exists(), f"Missing binary {bin_path}; run cargo build --release --features gpu"

    if args.run_ppl:
        print("\n=== [8] WikiText-2 Official Test (`v7-eval`) ===", flush=True)
        subprocess.run(
            [bin_path, "v7-eval", "--load", args.load, "--val", str(BENCH_DIR / "wikitext2_test.txt"), "--max-bytes", "30000"],
            check=False,
        )

    cmd = [bin_path, "serve", "--load", args.load, "--device", args.device, "--port", str(args.port), "--no-think"]
    if args.gpu_layers >= 0:
        cmd += ["--gpu-layers", str(args.gpu_layers)]

    print(f"\n[Server] Starting `{args.load}` on `{args.device}` (port {args.port})...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("bitlm serve failed to start within 30s")

        t0 = time.time()
        r_viquad = eval_viquad(args.port, args.limit)
        r_bele = eval_belebele(args.port, args.limit)
        r_arc = eval_arc_easy(args.port, args.limit)
        r_babi = eval_babi(args.port, args.limit)
        r_gsm = eval_gsm8k(args.port, args.limit)
        r_he = eval_humaneval(args.port, min(args.limit, 40) if args.limit > 0 else 0)
        r_niah = eval_niah(args.port, trials_per_len=5 if args.limit > 0 else 10)
        dt = time.time() - t0

        print("\n" + "=" * 78)
        print(f"INTERNATIONAL BENCHMARK SUMMARY | {args.load} | {dt:.1f}s")
        print("=" * 78)
        print(f"  1. UIT-ViQuAD 2.0   (n={r_viquad['n']:>3}) | EM = {r_viquad['em']:5.1f}% | F1 = {r_viquad['f1']:5.1f}%")
        print(f"  2. Belebele vie_Latn(n={r_bele['n']:>3}) | Acc = {r_bele['acc']:5.1f}% (rand=25.0%)")
        print(f"  3. AI2 ARC-Easy     (n={r_arc['n']:>3}) | Acc = {r_arc['acc']:5.1f}% (rand=25.0%)")
        print(f"  4. Meta bAbI QA     (n={r_babi['n']:>3}) | Acc = {r_babi['acc']:5.1f}%")
        print(f"  5. GSM8K Math       (n={r_gsm['n']:>3}) | EM  = {r_gsm['acc']:5.1f}%")
        print(f"  6. HumanEval Python (n={r_he['n']:>3}) | pass@1 = {r_he['pass1']:5.1f}%")
        print(
            f"  7. NIAH Memory      | 350w={r_niah['w350']:5.1f}% | 700w={r_niah['w700']:5.1f}% | "
            f"1050w={r_niah['w1050']:5.1f}% | Avg={r_niah['avg']:5.1f}%"
        )
        print("=" * 78)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
