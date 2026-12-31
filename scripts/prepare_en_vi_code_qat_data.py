#!/usr/bin/env python3
"""
BitLM-1.58 — EN + VI + Code + Reasoning (<think>) + [MEM] QA Dataset Builder for EfficientQAT.

Produces compact, high-density calibration & E2E recovery JSONL splits tailored for
1.58-bit QAT + Vocab Pruning (152K -> 32K EN+VI+Code) on Qwen2.5 (3B/7B/32B) and
Qwen3 (4B/8B/30B-A3B):

  Output directory (default: `data/qat_en_vi_code/`):
    - `calib.jsonl`   : Balanced calibration sequences for Channel Smoothing + Block-wise QAT
    - `train.jsonl`   : High-quality mixed EN + VI + Code + <think> + [MEM] QA for E2E Recovery
    - `val.jsonl`     : Held-out EN + VI + Code validation set (zero overlap with train/calib)
    - `manifest.json` : Mix breakdown & exact statistics

Works 100% offline using existing local `data/` corpora + built-in synthetic code/reasoning
generators, and optionally streams clean EN/Code/VI subsets from HuggingFace (`--use-hf`)
for maximum diversity when preparing the full 100M-200M token cloud QAT run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_reasoning_vi_corpus import (
    gen_hard_negative_mem_qa,
    gen_logic_cot,
    gen_math_cot,
)


def fmt_chatml(system_msg: str, user_msg: str, assistant_msg: str) -> str:
    return (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_msg}<|im_end|>"
    )


def collect_local_code_snippets(repo_root: Path, max_chunks: int = 800) -> List[str]:
    """Extracts clean Python/Rust/CUDA/Markdown code chunks from the local repository + standard patterns."""
    chunks: List[str] = []
    exts = {".py", ".rs", ".cu", ".toml", ".md"}
    skip_dirs = {"target", ".git", "__pycache__", ".venv", "data", "checkpoints"}

    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in sorted(files):
            p = Path(root) / fname
            if p.suffix not in exts:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lines = txt.splitlines()
            step = 48
            for i in range(0, len(lines), step):
                blk = "\n".join(lines[i : i + 64]).strip()
                if len(blk) >= 180:
                    rel = p.relative_to(repo_root)
                    chunks.append(f"```text\n# File: {rel}\n{blk}\n```")
                if len(chunks) >= max_chunks:
                    return chunks
    return chunks


def gen_bilingual_code_qa(rng: random.Random, n: int) -> List[str]:
    """Generates clean EN & VI algorithmic / Python / Rust / SQL / JS coding Q&A pairs."""
    out: List[str] = []
    sys_vi = "Bạn là trợ lý lập trình thông minh, trả lời ngắn gọn và chính xác bằng tiếng Việt kèm code."
    sys_en = "You are a concise, accurate software engineering assistant."

    for i in range(n):
        kind = i % 5
        if kind == 0:
            d = rng.choice([3, 4, 5, 7])
            nmax = rng.randint(20, 200)
            m = nmax // d
            ans = d * m * (m + 1) // 2
            out.append(
                fmt_chatml(
                    sys_vi,
                    f"Viết hàm Python tính tổng các số chia hết cho {d} trong khoảng từ 1 đến {nmax} và cho biết kết quả.",
                    (
                        f"<think>Ta cần tính tổng các số k trong [1, {nmax}] sao cho k % {d} == 0. "
                        f"Số lượng bội là m = {nmax} // {d} = {m}. "
                        f"Tổng cấp số cộng = {d} * m * (m + 1) // 2 = {ans}.</think>\n"
                        f"```python\ndef sum_multiples(n: int, d: int) -> int:\n"
                        f"    m = n // d\n    return d * m * (m + 1) // 2\n\n"
                        f"print(sum_multiples({nmax}, {d}))  # {ans}\n```"
                    ),
                )
            )
        elif kind == 1:
            out.append(
                fmt_chatml(
                    sys_en,
                    "Write a zero-allocation Rust function to find the maximum absolute value in an `&[f32]` slice and quantize it to `i8` in `[-127, 127]`.",
                    (
                        "```rust\npub fn quantize_absmax_i8(x: &[f32], out: &mut [i8]) -> f32 {\n"
                        "    let max_abs = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));\n"
                        "    let scale = (max_abs / 127.0).max(1e-8);\n"
                        "    let inv = 1.0 / scale;\n"
                        "    for (dst, &src) in out.iter_mut().zip(x.iter()) {\n"
                        "        *dst = (src * inv).round().clamp(-127.0, 127.0) as i8;\n"
                        "    }\n"
                        "    scale\n}\n```"
                    ),
                )
            )
        elif kind == 2:
            k = rng.choice([5, 10, 20])
            yr = rng.randint(2022, 2026)
            out.append(
                fmt_chatml(
                    sys_vi,
                    f"Viết câu truy vấn SQL lấy top {k} khách hàng có tổng chi tiêu cao nhất trong năm {yr} từ bảng `orders(customer_id, amount, created_at)`.",
                    (
                        f"```sql\nSELECT customer_id, SUM(amount) AS total_spent\n"
                        f"FROM orders\n"
                        f"WHERE created_at >= '{yr}-01-01' AND created_at < '{yr + 1}-01-01'\n"
                        f"GROUP BY customer_id\n"
                        f"ORDER BY total_spent DESC\n"
                        f"LIMIT {k};\n```"
                    ),
                )
            )
        elif kind == 3:
            out.append(
                fmt_chatml(
                    sys_en,
                    "Explain why `def append_item(x, buf=[]): buf.append(x); return buf` is a bug in Python and show the safe fix.",
                    (
                        "Default argument expressions are evaluated **once** at function definition time, so all calls share the same list object.\n\n"
                        "```python\ndef append_item(x, buf=None):\n"
                        "    if buf is None:\n"
                        "        buf = []\n"
                        "    buf.append(x)\n"
                        "    return buf\n```"
                    ),
                )
            )
        else:
            r = rng.choice([3, 5])
            out.append(
                fmt_chatml(
                    sys_vi,
                    f"Viết hàm TypeScript `fetchWithRetry` thử lại tối đa {r} lần với exponential backoff.",
                    (
                        f"```ts\nasync function fetchWithRetry(url: string, retries = {r}, delayMs = 300): Promise<Response> {{\n"
                        "  for (let i = 0; i < retries; i++) {\n"
                        "    try {\n"
                        "      const res = await fetch(url);\n"
                        "      if (res.ok) return res;\n"
                        "    } catch (err) {\n"
                        "      if (i === retries - 1) throw err;\n"
                        "    }\n"
                        "    await new Promise((r) => setTimeout(r, delayMs * (2 ** i)));\n"
                        "  }\n"
                        "  throw new Error(`Failed after ${retries} retries`);\n}\n```"
                    ),
                )
            )
    return out


def read_paragraphs(path: Path, max_docs: int, min_chars: int = 160, max_chars: int = 2400) -> List[str]:
    if not path.exists():
        return []
    docs: List[str] = []
    buf: List[str] = []
    buf_len = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("="):
                if buf_len >= min_chars:
                    docs.append("\n".join(buf)[:max_chars])
                    if len(docs) >= max_docs:
                        break
                buf.clear()
                buf_len = 0
                continue
            buf.append(s)
            buf_len += len(s) + 1
            if buf_len >= max_chars:
                docs.append("\n".join(buf)[:max_chars])
                buf.clear()
                buf_len = 0
                if len(docs) >= max_docs:
                    break
    if buf_len >= min_chars and len(docs) < max_docs:
        docs.append("\n".join(buf)[:max_chars])
    return docs


def load_local_mem_qa_chatml(path: Path, max_docs: int) -> List[str]:
    if not path.exists():
        return []
    sys_msg = "Bạn là trợ lý AI tiếng Việt chính xác. Chỉ dựa vào thông tin trong [MEM] để trả lời ngắn gọn, đúng sự thật."
    out: List[str] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for blk in text.split("<|endoftext|>"):
        blk = blk.strip()
        if "[MEM]" not in blk or "Hỏi:" not in blk or "\nĐáp:" not in blk:
            continue
        q_part, a_part = blk.split("\nĐáp:", 1)
        a_clean = a_part.strip()
        if not a_clean or len(q_part) > 2200:
            continue
        out.append(fmt_chatml(sys_msg, q_part.strip(), a_clean))
        if len(out) >= max_docs:
            break
    return out


def stream_hf_en_code_vi(max_en: int, max_code: int, max_vi: int) -> Tuple[List[str], List[str], List[str]]:
    """Optional HuggingFace streaming loader for larger cloud QAT runs (`--use-hf`)."""
    from datasets import load_dataset

    en_docs: List[str] = []
    code_docs: List[str] = []
    vi_docs: List[str] = []

    if max_en > 0:
        print(f"  [HF] Streaming up to {max_en} clean EN docs (HuggingFaceFW/fineweb-edu sample-10BT)...")
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for row in ds:
                t = (row.get("text") or "").strip()
                if len(t) >= 240:
                    en_docs.append(t[:2800])
                    if len(en_docs) >= max_en:
                        break
        except Exception as e:
            print(f"  [HF WARN] fineweb-edu stream skipped: {e}")

    if max_code > 0:
        print(f"  [HF] Streaming up to {max_code} clean Code docs (iamtarun/python_code_instructions_18k_alpaca & bigcode)...")
        try:
            ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
            for row in ds:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out:
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    code_docs.append(fmt_chatml("You are an expert Python programmer.", u, out)[:2800])
                    if len(code_docs) >= max_code:
                        break
        except Exception as e:
            print(f"  [HF WARN] code stream skipped: {e}")

    if max_vi > 0:
        print(f"  [HF] Streaming up to {max_vi} clean VI docs (wikimedia/wikipedia 20231101.vi)...")
        try:
            ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
            for row in ds:
                t = (row.get("text") or "").strip()
                if len(t) >= 240:
                    vi_docs.append(t[:2800])
                    if len(vi_docs) >= max_vi:
                        break
        except Exception as e:
            print(f"  [HF WARN] vi-wiki stream skipped: {e}")

    return en_docs, code_docs, vi_docs


def main():
    ap = argparse.ArgumentParser(description="Build balanced EN + VI + Code + <think> + [MEM] dataset for EfficientQAT")
    ap.add_argument("--out-dir", type=str, default="data/qat_en_vi_code")
    ap.add_argument("--calib-size", type=int, default=2048, help="Calibration docs for SmoothQuant + Block-wise QAT")
    ap.add_argument("--train-size", type=int, default=24000, help="E2E Recovery training docs")
    ap.add_argument("--val-size", type=int, default=600, help="Held-out EN+VI+Code validation docs")
    ap.add_argument("--use-hf", action="store_true", help="Also stream clean EN (FineWeb-Edu) + Code + VI from HF")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent

    total_need = args.calib_size + args.train_size + args.val_size
    n_vi = int(total_need * 0.35)
    n_code = int(total_need * 0.25)
    n_en = int(total_need * 0.20)
    n_reason = total_need - n_vi - n_code - n_en

    print(f"Building EN+VI+Code+Reasoning QAT dataset -> {out_dir} (target={total_need} docs)...")

    # 1. Vietnamese clean prose + real UIT-ViQuAD [MEM] QA
    vi_prose = read_paragraphs(Path("data/clean_vi_corpus_600m/train_clean.txt"), max_docs=n_vi)
    if len(vi_prose) < n_vi // 2:
        vi_prose += read_paragraphs(Path("data/clean_vi_corpus/train_clean.txt"), max_docs=n_vi)
    vi_mem = load_local_mem_qa_chatml(Path("data/clean_vi_corpus_600m/mem_qa_clean.txt"), max_docs=n_vi // 2)
    if not vi_mem:
        vi_mem = load_local_mem_qa_chatml(Path("data/clean_vi_corpus/mem_qa_clean.txt"), max_docs=n_vi // 2)

    # 2. English clean prose + ARC/bAbI
    en_docs = read_paragraphs(Path("data/enwik8/train.txt"), max_docs=n_en)
    if len(en_docs) < n_en:
        en_docs += read_paragraphs(Path("data/tinystories/train.txt"), max_docs=n_en - len(en_docs))
    arc_p = Path("data/benchmarks/arc_easy_train.jsonl")
    if arc_p.exists():
        for ln in arc_p.read_text(encoding="utf-8").splitlines()[:2000]:
            r = json.loads(ln)
            en_docs.append(
                fmt_chatml(
                    "You are a concise, accurate science assistant.",
                    r["question"],
                    r["choices"][r["answer_idx"]],
                )
            )

    # 3. Code (local repo + bilingual code Q&A)
    code_docs = collect_local_code_snippets(repo_root, max_chunks=1200)
    code_docs += gen_bilingual_code_qa(rng, max(2000, n_code // 2))

    # Optional HF streaming boost (recommended for cloud 3B/7B/30B runs!)
    if args.use_hf:
        hf_en, hf_code, hf_vi = stream_hf_en_code_vi(
            max_en=max(0, n_en),
            max_code=max(0, n_code),
            max_vi=max(0, n_vi // 2),
        )
        en_docs = hf_en + en_docs
        code_docs = hf_code + code_docs
        vi_prose = hf_vi + vi_prose

    # 4. Reasoning (<think> math + logic/code + hard-negative multi-entity [MEM] QA)
    sys_reason = "Bạn là trợ lý suy luận thông minh. Hãy suy nghĩ từng bước trong <think>...</think> rồi đưa ra đáp án chính xác."
    math_raw = gen_math_cot(rng, n_reason // 3)
    logic_raw = gen_logic_cot(rng, n_reason // 3)
    hard_mem_raw = gen_hard_negative_mem_qa(rng, max(500, n_reason // 3))

    reason_docs: List[str] = []
    for item in math_raw + logic_raw:
        clean = item.replace("<|endoftext|>", "").strip()
        if "Hỏi:" in clean and "\nĐáp:" in clean:
            q, a = clean.split("\nĐáp:", 1)
            q = q.replace("Hỏi:", "", 1).strip()
            reason_docs.append(fmt_chatml(sys_reason, q, a.strip()))
    for item in hard_mem_raw:
        clean = item.replace("<|endoftext|>", "").strip()
        if "[MEM]" in clean and "\nĐáp:" in clean:
            q, a = clean.split("\nĐáp:", 1)
            reason_docs.append(
                fmt_chatml(
                    "Bạn là trợ lý AI tiếng Việt chính xác. Chỉ dựa vào thông tin trong [MEM] để trả lời ngắn gọn.",
                    q.strip(),
                    a.strip(),
                )
            )

    # Deduplicate by hash and tag domain
    seen = set()

    def dedup(items: List[str], domain: str, cap: int) -> List[Dict[str, str]]:
        rng.shuffle(items)
        kept = []
        for s in items:
            s = s.strip()
            if len(s) < 60:
                continue
            h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            kept.append({"domain": domain, "text": s})
            if len(kept) >= cap:
                break
        return kept

    vi_all = dedup(vi_prose, "vi_prose", int(n_vi * 0.65)) + dedup(vi_mem, "vi_mem_qa", int(n_vi * 0.35))
    en_all = dedup(en_docs, "en", n_en)
    code_all = dedup(code_docs, "code", n_code)
    reason_all = dedup(reason_docs, "reasoning", n_reason)

    combined = vi_all + en_all + code_all + reason_all
    rng.shuffle(combined)

    n_val = min(args.val_size, max(60, len(combined) // 20))
    n_cal = min(args.calib_size, max(128, (len(combined) - n_val) // 5))
    val_split = combined[:n_val]
    calib_split = combined[n_val : n_val + n_cal]
    train_split = combined[n_val + n_cal : n_val + n_cal + args.train_size]

    def write_jsonl(p: Path, rows: List[Dict[str, str]]) -> int:
        total_bytes = 0
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                line = json.dumps(r, ensure_ascii=False) + "\n"
                f.write(line)
                total_bytes += len(r["text"].encode("utf-8"))
        return total_bytes

    val_b = write_jsonl(out_dir / "val.jsonl", val_split)
    cal_b = write_jsonl(out_dir / "calib.jsonl", calib_split)
    tr_b = write_jsonl(out_dir / "train.jsonl", train_split)

    def count_domains(rows):
        d: Dict[str, int] = {}
        for r in rows:
            d[r["domain"]] = d.get(r["domain"], 0) + 1
        return d

    manifest = {
        "calib_docs": len(calib_split),
        "calib_mb": round(cal_b / 1e6, 2),
        "train_docs": len(train_split),
        "train_mb": round(tr_b / 1e6, 2),
        "val_docs": len(val_split),
        "val_mb": round(val_b / 1e6, 2),
        "domains_train": count_domains(train_split),
        "domains_calib": count_domains(calib_split),
        "use_hf": args.use_hf,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
