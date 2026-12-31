#!/usr/bin/env python3
"""
BitLM-1.58 — 100% Natural, Zero-Template-Repetition EN + VI + Code + Real ViQuAD Dataset Builder
for Full-STE Online KL-Distillation QAT (`scripts/bitlm_kl_qat.py`).

Why ZERO synthetic templates here?
  In Pilot 1 we proved that repetitive synthetic templates (`Nguyễn Minh Quân`, repeated toy code)
  pollute QAT recovery. Because Online KL-Distillation preserves Qwen3-4B's 36T-token reasoning,
  ChatML, and <think> abilities directly via Teacher soft-targets, the calibration/QAT stream must
  be **100% diverse, natural, real-world English + Vietnamese + Code + real UIT-ViQuAD2.0**!

Outputs (`data/kl_qat_en_vi_code/`):
  - `train.jsonl`   : Diverse natural EN + VI + Code + real ChatML QA (~20M-40M tokens)
  - `val.jsonl`     : Held-out natural EN + VI + Code validation set
  - `manifest.json` : Domain mix & exact counts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, List


def fmt_chatml(sys_msg: str, user_msg: str, asst_msg: str) -> str:
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n{asst_msg}<|im_end|>"
    )


def read_local_paragraphs(path: Path, max_docs: int, min_chars: int = 240, max_chars: int = 3200) -> List[str]:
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


def load_real_viquad(path: Path, max_docs: int) -> List[str]:
    if not path.exists():
        return []
    sys_msg = "Bạn là trợ lý AI tiếng Việt chính xác. Dựa vào đoạn văn bản được cung cấp để trả lời ngắn gọn, đúng sự thật."
    out: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            try:
                ex = json.loads(ln)
            except json.JSONDecodeError:
                continue
            ctx = (ex.get("context") or "").strip()
            q = (ex.get("question") or "").strip()
            ans = ex.get("answer")
            if not ans and isinstance(ex.get("answers"), dict):
                texts = ex["answers"].get("text") or []
                ans = texts[0] if texts else None
            if ctx and q and ans and 100 <= len(ctx) <= 2000:
                out.append(fmt_chatml(sys_msg, f"[MEM] {ctx} [/MEM]\nCâu hỏi: {q}", str(ans).strip()))
                if len(out) >= max_docs:
                    break
    return out


def stream_hf_natural(n_en: int, n_vi: int, n_code: int, n_math_chat: int) -> Dict[str, List[str]]:
    from datasets import load_dataset

    res: Dict[str, List[str]] = {"en": [], "vi": [], "code": [], "chat": []}

    # 1. Clean Natural English (FineWeb-Edu)
    if n_en > 0:
        print(f"  [HF] Streaming {n_en} natural EN docs (HuggingFaceFW/fineweb-edu sample-10BT)...")
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for row in ds:
                t = (row.get("text") or "").strip()
                if len(t) >= 300:
                    res["en"].append(t[:3200])
                    if len(res["en"]) >= n_en:
                        break
        except Exception as e:
            print(f"  [HF WARN] fineweb-edu failed: {e}")

    # 2. Clean Natural Vietnamese (Wikimedia Wikipedia VI + CulturaX/OSCAR fallback)
    if n_vi > 0:
        print(f"  [HF] Streaming {n_vi} natural VI docs (wikimedia/wikipedia 20231101.vi)...")
        try:
            ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
            for row in ds:
                t = (row.get("text") or "").strip()
                if len(t) >= 300:
                    res["vi"].append(t[:3200])
                    if len(res["vi"]) >= n_vi:
                        break
        except Exception as e:
            print(f"  [HF WARN] vi wikipedia failed: {e}")

    # 3. Clean Real Code (multi-source fallback: python_code_instructions + CodeAlpaca + code_search_net)
    if n_code > 0:
        code_sources = [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "alpaca"),
            ("sahil2801/CodeAlpaca-20k", None, "alpaca"),
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "evol"),
        ]
        for repo, cfg, fmt in code_sources:
            if len(res["code"]) >= n_code:
                break
            print(f"  [HF] Streaming real Code from {repo} (need {n_code - len(res['code'])} more)...")
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                for row in ds:
                    if fmt == "alpaca":
                        inst = (row.get("instruction") or "").strip()
                        inp = (row.get("input") or "").strip()
                        out = (row.get("output") or "").strip()
                        if inst and out and len(out) >= 40:
                            u = f"{inst}\n{inp}".strip() if inp else inst
                            res["code"].append(fmt_chatml("You are an expert software engineer.", u, out)[:3200])
                    else:
                        inst = (row.get("instruction") or "").strip()
                        out = (row.get("output") or "").strip()
                        if inst and out and len(out) >= 40:
                            res["code"].append(fmt_chatml("You are an expert software engineer.", inst, out)[:3200])
                    if len(res["code"]) >= n_code:
                        break
            except Exception as e:
                print(f"  [HF WARN] {repo} skipped: {e}")

    # 4. Natural Bilingual Chat & Reasoning (OpenHermes / GSM8K / Vietnamese QA)
    if n_math_chat > 0:
        print(f"  [HF] Streaming natural reasoning/chat (openai/gsm8k + teknium/OpenHermes-2.5)...")
        try:
            ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
            for row in ds:
                q = (row.get("question") or "").strip()
                a = (row.get("answer") or "").strip()
                if q and a:
                    res["chat"].append(
                        f"<|im_start|>system\nYou are a helpful math reasoning assistant.<|im_end|>\n"
                        f"<|im_start|>user\n{q}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n{a}\n</think>\n{a.split('####')[-1].strip()}<|im_end|>"
                    )
                    if len(res["chat"]) >= n_math_chat // 2:
                        break
        except Exception as e:
            print(f"  [HF WARN] gsm8k skipped: {e}")
        try:
            ds = load_dataset("bkai-foundation-models/vi-alpaca", split="train", streaming=True)
            for row in ds:
                inst = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                out = (row.get("output") or "").strip()
                if inst and out and len(out) >= 30:
                    u = f"{inst}\n{inp}".strip() if inp else inst
                    res["chat"].append(fmt_chatml("Bạn là trợ lý AI tiếng Việt hữu ích và chính xác.", u, out)[:2800])
                    if len(res["chat"]) >= n_math_chat:
                        break
        except Exception as e:
            print(f"  [HF WARN] vi-alpaca skipped: {e}")

    return res


def main():
    ap = argparse.ArgumentParser(description="Build 100% natural EN+VI+Code dataset for Online KL-QAT")
    ap.add_argument("--out-dir", type=str, default="data/kl_qat_en_vi_code")
    ap.add_argument("--total-docs", type=int, default=45000, help="Target total natural docs (~25M-40M tokens)")
    ap.add_argument("--val-docs", type=int, default=500, help="Held-out natural EN+VI+Code val docs")
    ap.add_argument("--no-hf", action="store_true", help="Offline mode using only local data/")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_en = int(args.total_docs * 0.32)
    n_vi = int(args.total_docs * 0.32)
    n_code = int(args.total_docs * 0.24)
    n_chat = args.total_docs - n_en - n_vi - n_code

    print(f"Building 100% natural KL-QAT corpus -> {out_dir} (target={args.total_docs} docs, no_hf={args.no_hf})...")

    en_docs: List[str] = []
    vi_docs: List[str] = []
    code_docs: List[str] = []
    chat_docs: List[str] = []

    if not args.no_hf:
        hf = stream_hf_natural(n_en, n_vi, n_code, n_chat)
        en_docs.extend(hf["en"])
        vi_docs.extend(hf["vi"])
        code_docs.extend(hf["code"])
        chat_docs.extend(hf["chat"])

    # Supplement with local clean corpora (never repetitive templates!)
    if len(vi_docs) < n_vi:
        vi_docs.extend(read_local_paragraphs(Path("data/clean_vi_corpus_600m/train_clean.txt"), n_vi - len(vi_docs)))
    if len(vi_docs) < n_vi:
        vi_docs.extend(read_local_paragraphs(Path("data/clean_vi_corpus/train_clean.txt"), n_vi - len(vi_docs)))
    if len(en_docs) < n_en:
        en_docs.extend(read_local_paragraphs(Path("data/enwik8/train.txt"), n_en - len(en_docs)))

    # Always mix in real UIT-ViQuAD 2.0 training passages (real Vietnamese reading comprehension)
    chat_docs.extend(load_real_viquad(Path("data/benchmarks/viquad_train.jsonl"), max_docs=max(2500, n_chat // 2)))

    seen = set()

    def dedup(items: List[str], domain: str, cap: int) -> List[Dict[str, str]]:
        rng.shuffle(items)
        kept = []
        for s in items:
            s = s.strip()
            if len(s) < 80:
                continue
            h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if h in seen:
                continue
            seen.add(h)
            kept.append({"domain": domain, "text": s})
            if len(kept) >= cap:
                break
        return kept

    all_rows = (
        dedup(en_docs, "en", n_en)
        + dedup(vi_docs, "vi", n_vi)
        + dedup(code_docs, "code", n_code)
        + dedup(chat_docs, "chat_qa", n_chat)
    )
    rng.shuffle(all_rows)

    n_val = min(args.val_docs, max(60, len(all_rows) // 25))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]

    def write_jsonl(p: Path, rows: List[Dict[str, str]]) -> int:
        nb = 0
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                nb += len(r["text"].encode("utf-8"))
        return nb

    vb = write_jsonl(out_dir / "val.jsonl", val_rows)
    tb = write_jsonl(out_dir / "train.jsonl", train_rows)

    def dom_counts(rows):
        d: Dict[str, int] = {}
        for r in rows:
            d[r["domain"]] = d.get(r["domain"], 0) + 1
        return d

    manifest = {
        "train_docs": len(train_rows),
        "train_mb": round(tb / 1e6, 2),
        "val_docs": len(val_rows),
        "val_mb": round(vb / 1e6, 2),
        "domains_train": dom_counts(train_rows),
        "domains_val": dom_counts(val_rows),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
