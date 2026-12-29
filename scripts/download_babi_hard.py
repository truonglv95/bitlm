#!/usr/bin/env python3
"""
Download official Meta bAbI Hard Reasoning Tasks (T4, T16, T17, T18, T19) from Hugging Face
(`Muennighoff/babi`, official Facebook AI bAbI 20-task suite) via IPv4 curl.

Tasks extracted (strictly official train vs test splits):
  - T4  (Two-Arg Relations): asymmetric directional predicates ("the office is north of the kitchen")
  - T16 (Basic Induction): attribute transfer via shared latent category ("Lily is a swan; Greg is a swan; Greg is gray -> What color is Lily?")
  - T17 (Positional Reasoning): 2D spatial composition ("A is left of B; C is above B -> Is A below/left of C?")
  - T18 (Size Reasoning): transitive size inequality chains ("A fits inside B; B fits inside C -> Does A fit in C?")
  - T19 (Path Finding): multi-hop 2D spatial graph shortest path ("How do you go from the kitchen to the garden? -> s,e")
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
RAW_DIR = ROOT / "data" / "zero_pretrain" / "raw_babi"
RAW_DIR.mkdir(parents=True, exist_ok=True)
BENCH_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "babi_train_full.jsonl": "https://huggingface.co/datasets/Muennighoff/babi/resolve/main/babi_train.jsonl",
    "babi_test_full.jsonl": "https://huggingface.co/datasets/Muennighoff/babi/resolve/main/babi_test.jsonl",
}
HARD_TASKS = {4, 16, 17, 18, 19}


def curl_download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"  [skip] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    tmp = dst.with_suffix(".tmp")
    subprocess.run(["curl", "-4", "-fL", "--retry", "3", "-o", str(tmp), url], check=True)
    tmp.replace(dst)
    print(f"  [done] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")


def export_split(src: Path, dst: Path, max_per_task: int) -> dict[int, int]:
    counts: dict[int, int] = {t: 0 for t in sorted(HARD_TASKS)}
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for ln in fin:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            t = int(r["task"])
            if t not in HARD_TASKS or counts[t] >= max_per_task:
                continue
            rec = {
                "task": t,
                "passage": str(r["passage"]).strip(),
                "question": str(r["question"]).strip(),
                "answer": str(r.get("answer") or r.get("target") or "").strip(),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[t] += 1
    return counts


def main() -> None:
    for name, url in URLS.items():
        curl_download(url, RAW_DIR / name)
    tr_c = export_split(RAW_DIR / "babi_train_full.jsonl", BENCH_DIR / "babi_hard_train.jsonl", max_per_task=500)
    te_c = export_split(RAW_DIR / "babi_test_full.jsonl", BENCH_DIR / "babi_hard_test.jsonl", max_per_task=250)
    print(f"Exported babi_hard_train.jsonl: {tr_c} (total={sum(tr_c.values())})")
    print(f"Exported babi_hard_test.jsonl : {te_c} (total={sum(te_c.values())})")


if __name__ == "__main__":
    main()
