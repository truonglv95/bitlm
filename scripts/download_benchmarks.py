#!/usr/bin/env python3
"""
Downloads and caches 4 official Hugging Face benchmarks into `data/benchmarks/` (JSONL):
  1. Muennighoff/babi       (Tasks 1, 2, 3, 15 — train & test)
  2. taidng/UIT-ViQuAD2.0   (Vietnamese Reading Comprehension — train & validation)
  3. facebook/belebele      (vie_Latn — 900 Vietnamese 4-choice reading comprehension questions)
  4. allenai/ai2_arc        (ARC-Easy — train & test 4-choice science questions)
"""

import json
import os
from datasets import load_dataset

OUT_DIR = "data/benchmarks"
os.makedirs(OUT_DIR, exist_ok=True)


def save_jsonl(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows):>6} rows -> {path}")


def main() -> None:
    # 1. bAbI QA (Tasks 1, 2, 3, 15 — classic multi-hop & deduction tasks)
    target_tasks = {1, 2, 3, 15}
    for split, limit_per_task in [("train", 1000), ("test", 250)]:
        ds = load_dataset("Muennighoff/babi", split=split)
        counts = {t: 0 for t in target_tasks}
        rows = []
        for item in ds:
            t = int(item["task"])
            if t in target_tasks and counts[t] < limit_per_task:
                rows.append({
                    "task": t,
                    "passage": item["passage"].strip(),
                    "question": item["question"].strip(),
                    "answer": item["answer"].strip(),
                })
                counts[t] += 1
        save_jsonl(f"{OUT_DIR}/babi_{split}.jsonl", rows)

    # 2. UIT-ViQuAD 2.0 (Vietnamese Reading Comprehension — answerable questions)
    for split, limit in [("train", 4000), ("validation", 500)]:
        ds = load_dataset("taidng/UIT-ViQuAD2.0", split=split)
        rows = []
        for item in ds:
            if item.get("is_impossible", False):
                continue
            ans_list = item.get("answers", {}).get("text", [])
            if not ans_list:
                continue
            rows.append({
                "context": item["context"].strip(),
                "question": item["question"].strip(),
                "answer": ans_list[0].strip(),
                "all_answers": [a.strip() for a in ans_list if a.strip()],
            })
            if len(rows) >= limit:
                break
        save_jsonl(f"{OUT_DIR}/viquad_{split}.jsonl", rows)

    # 3. Meta Belebele (vie_Latn — all 900 Vietnamese 4-choice reading comprehension items)
    ds = load_dataset("facebook/belebele", "vie_Latn", split="test")
    rows = []
    for item in ds:
        rows.append({
            "passage": item["flores_passage"].strip(),
            "question": item["question"].strip(),
            "choices": [
                item["mc_answer1"].strip(),
                item["mc_answer2"].strip(),
                item["mc_answer3"].strip(),
                item["mc_answer4"].strip(),
            ],
            "answer_idx": int(item["correct_answer_num"]) - 1,
        })
    save_jsonl(f"{OUT_DIR}/belebele_vi.jsonl", rows)

    # 4. AI2 ARC-Easy (English 4-choice science benchmark)
    for split, limit in [("train", 2500), ("test", 500)]:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)
        rows = []
        for item in ds:
            labels = item["choices"]["label"]
            texts = item["choices"]["text"]
            ak = item["answerKey"]
            if len(texts) != 4 or ak not in labels:
                continue
            rows.append({
                "question": item["question"].strip(),
                "choices": [t.strip() for t in texts],
                "answer_idx": labels.index(ak),
            })
            if len(rows) >= limit:
                break
        save_jsonl(f"{OUT_DIR}/arc_easy_{split}.jsonl", rows)


if __name__ == "__main__":
    main()
