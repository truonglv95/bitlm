#!/usr/bin/env python3
"""
Downloads human-translated `facebook/xnli` (vi + en) NLI entailment/contradiction corpora
(7,500 human-translated gold pairs per language; strictly distinct from Belebele, ARC-Easy, ViQuAD!)
for BitLM-Zero Step 1 Polarity & Causal Local Cortical NLI learning.
"""

import json
import os
import subprocess
import pyarrow.parquet as pq

OUT_DIR = "data/zero_pretrain"
RAW_DIR = os.path.join(OUT_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def fetch(url: str, dst: str) -> str:
    if not os.path.exists(dst) or os.path.getsize(dst) < 1024:
        print(f"Downloading {url} -> {dst} ...", flush=True)
        subprocess.run(["curl", "-4", "-fL", "--retry", "3", "--max-time", "45", "-o", dst, url], check=True)
    return dst


def export_combined(parquets: list, out_jsonl: str) -> None:
    counts = {0: 0, 1: 0, 2: 0}
    rows = []
    for p_path in parquets:
        tbl = pq.read_table(p_path, columns=["premise", "hypothesis", "label"])
        for p, h, y in zip(tbl["premise"].to_pylist(), tbl["hypothesis"].to_pylist(), tbl["label"].to_pylist()):
            yi = int(y)
            ps = (p or "").strip()
            hs = (h or "").strip()
            if len(ps) < 10 or len(hs) < 6 or yi not in counts:
                continue
            counts[yi] += 1
            rows.append({"premise": ps, "hypothesis": hs, "label": yi})
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} gold human-translated NLI pairs ({counts}) -> {out_jsonl}", flush=True)


def main() -> None:
    for lang in ("vi", "en"):
        p_val = fetch(
            f"https://huggingface.co/datasets/facebook/xnli/resolve/main/{lang}/validation-00000-of-00001.parquet",
            os.path.join(RAW_DIR, f"xnli_{lang}_val.parquet"),
        )
        p_test = fetch(
            f"https://huggingface.co/datasets/facebook/xnli/resolve/main/{lang}/test-00000-of-00001.parquet",
            os.path.join(RAW_DIR, f"xnli_{lang}_test.parquet"),
        )
        export_combined([p_val, p_test], os.path.join(OUT_DIR, f"xnli_{lang}_train.jsonl"))
    print("Done preparing gold XNLI vi + en NLI corpora!", flush=True)


if __name__ == "__main__":
    main()
