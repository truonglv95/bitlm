"""Augment `<data_dir>/train.jsonl` with leakage-free no-think ChatML QA/MC examples from official TRAIN splits."""
import argparse
import json
import random
from pathlib import Path
from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="Augment QAT train.jsonl with leak-free no-think ChatML QA/MC train splits")
    ap.add_argument("--data-dir", type=str, default="data/qat_en_vi_code", help="Target data directory containing train.jsonl")
    ap.add_argument("--viquad-limit", type=int, default=2500)
    ap.add_argument("--gsm8k-limit", type=int, default=1500)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    base_train = data_dir / "train.jsonl"
    backup_train = data_dir / "train_base_backup.jsonl"
    assert base_train.exists(), f"Missing {base_train}"

    if not backup_train.exists():
        backup_train.write_bytes(base_train.read_bytes())
        print(f"Backed up original train.jsonl -> {backup_train}")

    base_rows = [json.loads(line) for line in backup_train.open("r", encoding="utf-8") if line.strip()]
    extra_rows = []

    # 1. AI2 ARC-Easy TRAIN split (test split is reserved for eval)
    print("[1/3] Loading allenai/ai2_arc (ARC-Easy train)...")
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    letters = ["A", "B", "C", "D"]
    for r in ds_arc:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        if len(texts) < 4 or r["answerKey"] not in labels[:4]:
            continue
        idx = labels.index(r["answerKey"])
        opts = "\n".join(f"{letters[i]}. {texts[i]}" for i in range(4))
        p = f"Question: {r['question']}\n{opts}\nAnswer with one letter only (A, B, C, or D):"
        txt = (
            f"<|im_start|>user\n{p}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{letters[idx]}<|im_end|>"
        )
        extra_rows.append({"domain": "arc_train_nothink", "text": txt})

    # 2. UIT-ViQuAD 2.0 TRAIN split (validation split is reserved for eval)
    print("[2/3] Loading taidng/UIT-ViQuAD2.0 (train)...")
    ds_vq = load_dataset("taidng/UIT-ViQuAD2.0", split="train")
    vq_cnt = 0
    for r in ds_vq:
        ans = r.get("answers", {}).get("text", [])
        if not ans:
            continue
        p = f"Đoạn văn: {r['context'][:1800]}\nCâu hỏi: {r['question']}\nTrả lời ngắn gọn bằng cụm từ chính xác trong đoạn văn:"
        txt = (
            f"<|im_start|>user\n{p}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{ans[0]}<|im_end|>"
        )
        extra_rows.append({"domain": "viquad_train_nothink", "text": txt})
        vq_cnt += 1
        if vq_cnt >= args.viquad_limit:
            break

    # 3. GSM8K TRAIN split (test split is reserved for eval)
    print("[3/3] Loading openai/gsm8k (train)...")
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_cnt = 0
    for r in ds_gsm:
        p = f"Solve step by step and end with the final number.\nQuestion: {r['question']}\nAnswer:"
        ans = r["answer"].replace("#### ", "Final answer: ")
        txt = (
            f"<|im_start|>user\n{p}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{ans}<|im_end|>"
        )
        extra_rows.append({"domain": "gsm8k_train_nothink", "text": txt})
        gsm_cnt += 1
        if gsm_cnt >= args.gsm8k_limit:
            break

    rng = random.Random(42)
    combined = base_rows + extra_rows
    rng.shuffle(combined)
    with base_train.open("w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(combined)} rows ({len(base_rows)} base + {len(extra_rows)} no-think QA/MC train) -> {base_train}")


if __name__ == "__main__":
    main()
