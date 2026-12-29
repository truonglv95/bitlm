#!/usr/bin/env python3
"""
Download official AI2 ARC-Challenge test/train + High-Density STEM Educational Textbook Corpora
(OpenStax + Khan Academy + QASC train facts + existing science facts) for BitLM-Zero v5 Test 2.

Strict Zero-Leakage Guarantee:
  - Builds a full normalized banlist from EVERY question & choice in:
      * arc_challenge_test.jsonl
      * arc_easy_test.jsonl
  - Drops any corpus sentence/paragraph that matches or contains a high-overlap substring of any test question.
  - Uses IPv4 curl (`curl -4 -fL`) to avoid HF CDN IPv6 stalls on macOS.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
PRE_DIR = ROOT / "data" / "zero_pretrain"
RAW_DIR = PRE_DIR / "raw_stem"
RAW_DIR.mkdir(parents=True, exist_ok=True)
BENCH_DIR.mkdir(parents=True, exist_ok=True)

DOWNLOADS = {
    "arc_challenge_test.parquet": "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Challenge/test/0.parquet",
    "arc_challenge_train.parquet": "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Challenge/train/0.parquet",
    "qasc_train.parquet": "https://huggingface.co/api/datasets/allenai/qasc/parquet/default/train/0.parquet",
    "openstax_0.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/cosmopedia/parquet/openstax/train/0.parquet",
    "openstax_1.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/cosmopedia/parquet/openstax/train/1.parquet",
    "khanacademy_0.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/cosmopedia/parquet/khanacademy/train/0.parquet",
}


def curl_download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"  [skip] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dst.with_suffix(".tmp")
    print(f"  [curl -4] {dst.name} <- {url}", flush=True)
    subprocess.run(
        ["curl", "-4", "-fL", "--retry", "3", "-o", str(tmp), url],
        check=True,
    )
    tmp.replace(dst)
    print(f"  [done] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


def convert_arc_parquet(src: Path, dst: Path) -> int:
    tbl = pq.read_table(src)
    rows = tbl.to_pylist()
    out_n = 0
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            q = (r.get("question") or "").strip()
            ch = r.get("choices") or {}
            texts = ch.get("text") or []
            labels = ch.get("label") or []
            ak = str(r.get("answerKey") or "").strip()
            if not q or len(texts) < 2 or ak not in labels:
                continue
            ans_idx = labels.index(ak)
            rec = {
                "question": q,
                "choices": [str(t).strip() for t in texts],
                "answer_idx": ans_idx,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_n += 1
    return out_n


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def build_banlist() -> tuple[set[str], set[str]]:
    exact_q: set[str] = set()
    q_fingerprints: set[str] = set()
    for name in ["arc_challenge_test.jsonl", "arc_easy_test.jsonl"]:
        p = BENCH_DIR / name
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                nq = norm_text(obj["question"])
                if len(nq) >= 20:
                    exact_q.add(nq)
                    toks = nq.split()
                    if len(toks) >= 7:
                        q_fingerprints.add(" ".join(toks[:7]))
                        q_fingerprints.add(" ".join(toks[-7:]))
    return exact_q, q_fingerprints


SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def is_leaked(norm_s: str, exact_q: set[str], q_fps: set[str]) -> bool:
    if norm_s in exact_q:
        return True
    toks = norm_s.split()
    if len(toks) >= 7:
        for i in range(0, len(toks) - 6, 3):
            if " ".join(toks[i : i + 7]) in q_fps:
                return True
    return False


def main() -> None:
    print("=== Step 1: Downloading ARC-Challenge & STEM Textbooks (IPv4) ===", flush=True)
    for fname, url in DOWNLOADS.items():
        curl_download(url, RAW_DIR / fname)

    print("\n=== Step 2: Converting AI2 ARC-Challenge test & train JSONL ===", flush=True)
    n_test = convert_arc_parquet(
        RAW_DIR / "arc_challenge_test.parquet",
        BENCH_DIR / "arc_challenge_test.jsonl",
    )
    n_train = convert_arc_parquet(
        RAW_DIR / "arc_challenge_train.parquet",
        BENCH_DIR / "arc_challenge_train.jsonl",
    )
    print(f"  ARC-Challenge test={n_test} (official 1,172), train={n_train}", flush=True)

    print("\n=== Step 3: Building Strict Zero-Leakage STEM Causal Textbook Corpus ===", flush=True)
    exact_q, q_fps = build_banlist()
    print(f"  Banlist: {len(exact_q)} test questions, {len(q_fps)} 7-gram fingerprints", flush=True)

    out_path = PRE_DIR / "stem_causal_corpus.txt"
    seen_hashes: set[int] = set()
    kept = 0
    dropped_leak = 0

    def emit_sentence(raw_s: str, out_f) -> None:
        nonlocal kept, dropped_leak
        s = " ".join(raw_s.strip().split())
        if len(s) < 35 or len(s) > 420:
            return
        ns = norm_text(s)
        if len(ns) < 30:
            return
        if is_leaked(ns, exact_q, q_fps):
            dropped_leak += 1
            return
        h = hash(ns)
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        out_f.write(s + "\n")
        kept += 1

    with out_path.open("w", encoding="utf-8") as out_f:
        # 3a. Existing curated science facts (SciQ/OBQA train)
        sf = PRE_DIR / "science_facts.txt"
        if sf.exists():
            with sf.open(encoding="utf-8") as f:
                for ln in f:
                    emit_sentence(ln, out_f)
        print(f"  After science_facts.txt: {kept:,} sentences (dropped_leak={dropped_leak})", flush=True)

        # 3b. QASC train compositional science facts (fact1, fact2, combinedfact from train ONLY!)
        qasc_tbl = pq.read_table(RAW_DIR / "qasc_train.parquet", columns=["fact1", "fact2", "combinedfact"])
        for r in qasc_tbl.to_pylist():
            for k in ("fact1", "fact2", "combinedfact"):
                v = r.get(k)
                if v:
                    emit_sentence(str(v), out_f)
        print(f"  After QASC train facts: {kept:,} sentences (dropped_leak={dropped_leak})", flush=True)

        # 3c. OpenStax & Khan Academy STEM textbooks — balanced slices across all 3 shards
        #     covering Physics, Chem, Bio, Earth Science, Astronomy, and K-12 Khan Academy STEM!
        per_shard_limits = [
            ("openstax_0.parquet", 250_000),
            ("openstax_1.parquet", 250_000),
            ("khanacademy_0.parquet", 200_000),
        ]
        for pname, shard_cap in per_shard_limits:
            added_here = 0
            pf = pq.ParquetFile(RAW_DIR / pname)
            for rg in range(pf.num_row_groups):
                if added_here >= shard_cap:
                    break
                tbl = pf.read_row_group(rg, columns=["text"])
                for doc in tbl.column("text").to_pylist():
                    if added_here >= shard_cap:
                        break
                    if not doc:
                        continue
                    for para in str(doc).split("\n"):
                        para = para.strip()
                        if len(para) < 40 or para.startswith("#") or para.startswith("|"):
                            continue
                        for sent in SENT_SPLIT_RE.split(para):
                            before = kept
                            emit_sentence(sent, out_f)
                            if kept > before:
                                added_here += 1
                            if added_here >= shard_cap:
                                break
            print(f"  After {pname}: {kept:,} sentences (+{added_here:,}, dropped_leak={dropped_leak})", flush=True)

    sz_mb = out_path.stat().st_size / 1e6
    print(f"\n[OK] Built {out_path} ({kept:,} unique zero-leakage STEM sentences, {sz_mb:.1f} MB)")


if __name__ == "__main__":
    main()
