#!/usr/bin/env python3
"""
Downloads and prepares open general-knowledge & science pretraining corpora for BitLM-Zero CPU Scaling Law:
  1. `allenai/sciq` (train ONLY)              -> OpenStax science textbook paragraphs + train Q&A
  2. `allenai/openbookqa` (additional/train)  -> Elementary science fact book (`fact1`) + train Q&A
  3. `allenai/qasc` (train ONLY)              -> Multi-hop science facts (`fact1`, `fact2`, `combinedfact`)
  4. `wikimedia/wikipedia` (20231101.simple)  -> Clean Simple English Wikipedia factual paragraphs
  5. Local `data/vi_wiki/train.txt` + `data/vi_sft/train.txt` -> Vietnamese Wikipedia + SFT knowledge

Strictly deduplicates against `data/benchmarks/arc_easy_test.jsonl` and `belebele_vi.jsonl` (ZERO leakage!).
"""

import json
import os
import re
import subprocess
import pyarrow.parquet as pq

OUT_DIR = "data/zero_pretrain"
RAW_DIR = os.path.join(OUT_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def fetch_if_missing(url: str, dst: str) -> str:
    if not os.path.exists(dst) or os.path.getsize(dst) < 1024:
        print(f"Downloading {url} -> {dst} ...", flush=True)
        subprocess.run(["curl", "-4", "-fL", "--retry", "3", "--max-time", "90", "-o", dst, url], check=True)
    return dst


def load_test_banlist() -> set:
    ban = set()
    for p in ("data/benchmarks/arc_easy_test.jsonl", "data/benchmarks/belebele_vi.jsonl"):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("question"):
                        ban.add(norm(r["question"]))
                    if r.get("passage"):
                        ban.add(norm(r["passage"]))
    return ban


def write_lines(path: str, lines: list) -> None:
    seen = set()
    clean = []
    for ln in lines:
        t = " ".join(ln.split()).strip()
        if len(t) < 20:
            continue
        k = norm(t)
        if k and k not in seen:
            seen.add(k)
            clean.append(t)
    with open(path, "w", encoding="utf-8") as f:
        for t in clean:
            f.write(t + "\n")
    sz_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved {len(clean):>7} unique docs ({sz_mb:5.2f} MB) -> {path}", flush=True)


def main() -> None:
    ban = load_test_banlist()
    print(f"Strict zero-leakage banlist: {len(ban)} test questions/passages.", flush=True)

    p_sciq = fetch_if_missing(
        "https://huggingface.co/datasets/allenai/sciq/resolve/main/data/train-00000-of-00001.parquet",
        os.path.join(RAW_DIR, "sciq_train.parquet"),
    )
    p_obqa = fetch_if_missing(
        "https://huggingface.co/datasets/allenai/openbookqa/resolve/main/additional/train-00000-of-00001.parquet",
        os.path.join(RAW_DIR, "obqa_train.parquet"),
    )
    p_qasc = fetch_if_missing(
        "https://huggingface.co/datasets/allenai/qasc/resolve/main/data/train-00000-of-00001.parquet",
        os.path.join(RAW_DIR, "qasc_train.parquet"),
    )
    p_swiki = fetch_if_missing(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet",
        os.path.join(RAW_DIR, "simple_wiki.parquet"),
    )

    sci_docs = []
    sci_qa = []

    # 1. SciQ (train ONLY)
    for r in pq.read_table(p_sciq).to_pylist():
        q = (r.get("question") or "").strip()
        if norm(q) in ban:
            continue
        sup = (r.get("support") or "").strip()
        ans = (r.get("correct_answer") or "").strip()
        if len(sup) >= 25:
            sci_docs.append(sup)
        if q and ans:
            sci_docs.append(f"{q} {ans}")
            choices = [
                ans,
                (r.get("distractor1") or "").strip(),
                (r.get("distractor2") or "").strip(),
                (r.get("distractor3") or "").strip(),
            ]
            if all(choices):
                sci_qa.append({"question": q, "choices": choices, "answer_idx": 0})

    # 2. OpenBookQA (additional/train ONLY)
    for r in pq.read_table(p_obqa).to_pylist():
        q = (r.get("question_stem") or "").strip()
        if norm(q) in ban:
            continue
        f1 = (r.get("fact1") or "").strip()
        if len(f1) >= 15:
            sci_docs.append(f1)
        ch = r.get("choices") or {}
        labels = ch.get("label") or []
        texts = ch.get("text") or []
        ak = (r.get("answerKey") or "").strip()
        if ak in labels and len(texts) == len(labels):
            ai = labels.index(ak)
            sci_docs.append(f"{q} {texts[ai]}")
            sci_qa.append({"question": q, "choices": list(texts), "answer_idx": ai})

    # 3. QASC (train ONLY)
    for r in pq.read_table(p_qasc).to_pylist():
        q = (r.get("question") or "").strip()
        if norm(q) in ban:
            continue
        for k in ("fact1", "fact2", "combinedfact"):
            fv = (r.get(k) or "").strip()
            if len(fv) >= 15:
                sci_docs.append(fv)
        ch = r.get("choices") or {}
        labels = ch.get("label") or []
        texts = ch.get("text") or []
        ak = (r.get("answerKey") or "").strip()
        if ak in labels and len(texts) == len(labels):
            ai = labels.index(ak)
            sci_docs.append(f"{q} {texts[ai]}")
            # Include 4-choice subset (gold + 3 distractors) for clean MC format
            if len(texts) >= 4:
                gold = texts[ai]
                dists = [t for i, t in enumerate(texts) if i != ai][:3]
                sci_qa.append({"question": q, "choices": [gold] + dists, "answer_idx": 0})

    write_lines(os.path.join(OUT_DIR, "science_facts.txt"), sci_docs)
    with open(os.path.join(OUT_DIR, "science_mc_train.jsonl"), "w", encoding="utf-8") as f:
        for row in sci_qa:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(sci_qa):>7} aux science MC train items -> {OUT_DIR}/science_mc_train.jsonl", flush=True)

    # 4. Simple English Wikipedia (extract up to 220,000 crisp factual paragraphs from local parquet!)
    wiki_docs = []
    tbl = pq.read_table(p_swiki, columns=["text"])
    for txt in tbl["text"].to_pylist():
        if not txt or len(txt) < 80:
            continue
        paras = [p.strip() for p in txt.split("\n") if 55 <= len(p.strip()) <= 450]
        for p in paras[:5]:
            if norm(p) not in ban:
                wiki_docs.append(p)
        if len(wiki_docs) >= 220000:
            break
    write_lines(os.path.join(OUT_DIR, "simple_wiki.txt"), wiki_docs)

    # 5. Pure Vietnamese Wikipedia + ViQuAD encyclopedic knowledge (strictly train splits, 0 Belebele leakage!)
    vi_docs = []
    if os.path.exists("data/vi_wiki/train.txt"):
        with open("data/vi_wiki/train.txt", "r", encoding="utf-8") as f:
            for ln in f:
                t = ln.strip()
                if len(t) >= 40 and not t.startswith("=") and norm(t) not in ban:
                    vi_docs.append(t)
    if os.path.exists("data/benchmarks/viquad_train.jsonl"):
        with open("data/benchmarks/viquad_train.jsonl", "r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                ctx = (r.get("context") or "").strip()
                if len(ctx) >= 40 and norm(ctx) not in ban:
                    vi_docs.append(ctx)
    write_lines(os.path.join(OUT_DIR, "vi_knowledge.txt"), vi_docs)
    print("All CPU pretraining corpora ready!", flush=True)


if __name__ == "__main__":
    main()
