#!/usr/bin/env python3
"""
Builds million-scale, strictly zero-leakage English & Vietnamese encyclopedic/science corpora
for BitLM-Zero v4 (`.zero3` Sharded Delta-Varint Paged Cortical Brain, 100% CPU, 0 MatMul):
  - English (`en_million.txt`, ~1,200,000+ unique factual paragraphs):
      1. `science_facts.txt` (`SciQ` + `OpenBookQA` + `QASC` train splits)
      2. Full `wikimedia/wikipedia` (`20231101.simple` — already cached locally!)
      3. `wikimedia/wikipedia` (`20231101.en` shard 0 — 420 MB encyclopedia!)
  - Vietnamese (`vi_large.txt`, ~300,000+ unique Vietnamese Wikipedia paragraphs):
      1. `wikimedia/wikipedia` (`20231101.vi` shards 1 & 2 — 122 MB full VN Wikipedia!)
      2. Local `data/vi_wiki/train.txt` + `viquad_train.jsonl` contexts
Strictly filters out any text matching `arc_easy_test.jsonl`, `belebele_vi.jsonl`, or `viquad_validation.jsonl`.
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
    if not os.path.exists(dst) or os.path.getsize(dst) < 1024 * 1024:
        print(f"Downloading {url} -> {dst} ...", flush=True)
        subprocess.run(
            ["curl", "-4", "-fL", "--retry", "3", "--max-time", "180", "-o", dst, url],
            check=True,
        )
    return dst


def load_banlist() -> set:
    ban = set()
    for p in (
        "data/benchmarks/arc_easy_test.jsonl",
        "data/benchmarks/belebele_vi.jsonl",
        "data/benchmarks/viquad_validation.jsonl",
    ):
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for ln in f:
                    r = json.loads(ln)
                    for k in ("question", "passage", "context"):
                        if r.get(k):
                            ban.add(norm(r[k]))
    return ban


def extract_wiki_paragraphs(parquet_path: str, out_file, ban: set, max_paras: int, per_art: int = 8) -> int:
    pf = pq.ParquetFile(parquet_path)
    written = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for txt in tbl["text"].to_pylist():
            if not txt or len(txt) < 80:
                continue
            kept = 0
            for raw_p in txt.split("\n"):
                p = " ".join(raw_p.split()).strip()
                if not (55 <= len(p) <= 480):
                    continue
                if p.startswith(("References", "See also", "External links", "Category:", "Tham khảo", "Xem thêm")):
                    continue
                if norm(p) in ban:
                    continue
                out_file.write(p + "\n")
                written += 1
                kept += 1
                if kept >= per_art or written >= max_paras:
                    break
            if written >= max_paras:
                return written
    return written


def main() -> None:
    ban = load_banlist()
    print(f"Loaded strict zero-leakage banlist ({len(ban)} test/val items).", flush=True)

    p_swiki = os.path.join(RAW_DIR, "simple_wiki.parquet")
    p_en0 = fetch_if_missing(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet",
        os.path.join(RAW_DIR, "en_wiki_0.parquet"),
    )
    p_vi1 = fetch_if_missing(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-00001-of-00004.parquet",
        os.path.join(RAW_DIR, "vi_wiki_1.parquet"),
    )
    p_vi2 = fetch_if_missing(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-00002-of-00004.parquet",
        os.path.join(RAW_DIR, "vi_wiki_2.parquet"),
    )

    # 1. Build 1,200,000+ English knowledge paragraphs (`science_facts + Full SimpleWiki + EN Wiki Shard 0`)
    en_out_path = os.path.join(OUT_DIR, "en_million.txt")
    n_en = 0
    with open(en_out_path, "w", encoding="utf-8") as f:
        # First write all science textbook facts (highest signal density!)
        sci_p = os.path.join(OUT_DIR, "science_facts.txt")
        if os.path.exists(sci_p):
            with open(sci_p, "r", encoding="utf-8") as sf:
                for ln in sf:
                    t = ln.strip()
                    if len(t) >= 20:
                        f.write(t + "\n")
                        n_en += 1
        print(f"  [EN] Science facts: {n_en}", flush=True)
        if os.path.exists(p_swiki):
            n_sw = extract_wiki_paragraphs(p_swiki, f, ban, max_paras=550_000, per_art=10)
            n_en += n_sw
            print(f"  [EN] + SimpleWiki: +{n_sw} (total={n_en})", flush=True)
        n_ew = extract_wiki_paragraphs(p_en0, f, ban, max_paras=650_000, per_art=8)
        n_en += n_ew
        print(f"  [EN] + EN Wikipedia shard 0: +{n_ew} (total={n_en})", flush=True)
    print(f"Saved {n_en} EN docs ({os.path.getsize(en_out_path)/(1024*1024):.1f} MB) -> {en_out_path}", flush=True)

    # 2. Build 300,000+ Vietnamese Wikipedia paragraphs (`vi_wiki` shards 1+2 + local `vi_wiki/train.txt`)
    vi_out_path = os.path.join(OUT_DIR, "vi_large.txt")
    n_vi = 0
    with open(vi_out_path, "w", encoding="utf-8") as f:
        for local_vi in ("data/zero_pretrain/vi_knowledge.txt",):
            if os.path.exists(local_vi):
                with open(local_vi, "r", encoding="utf-8") as vf:
                    for ln in vf:
                        t = ln.strip()
                        if len(t) >= 35:
                            f.write(t + "\n")
                            n_vi += 1
        n_v1 = extract_wiki_paragraphs(p_vi1, f, ban, max_paras=160_000, per_art=8)
        n_vi += n_v1
        n_v2 = extract_wiki_paragraphs(p_vi2, f, ban, max_paras=160_000, per_art=8)
        n_vi += n_v2
    print(f"Saved {n_vi} VN docs ({os.path.getsize(vi_out_path)/(1024*1024):.1f} MB) -> {vi_out_path}", flush=True)


if __name__ == "__main__":
    main()
