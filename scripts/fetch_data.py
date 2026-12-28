#!/usr/bin/env python3
"""Zero-dependency dataset downloader for BitLM benchmarks.

Downloads byte-level UTF-8 datasets from Hugging Face (and GitHub for tiny_shakespeare)
into ./data/ with clean train/val splits and optional synthetic associative recall benchmark.
"""

import argparse
import os
import random
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINYSTORIES_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
)
TINYSTORIES_VALID_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)


def download_range(url: str, max_bytes: int | None = None) -> bytes:
    headers = {"User-Agent": "BitLM-DataFetcher/0.1"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if max_bytes is not None:
            return resp.read(max_bytes)
        return resp.read()


def trim_to_boundary(raw: bytes, marker: bytes = b"<|endoftext|>") -> bytes:
    idx = raw.rfind(marker)
    if idx != -1:
        return raw[: idx + len(marker)] + b"\n"
    idx = raw.rfind(b"\n")
    if idx != -1:
        return raw[: idx + 1]
    return raw


def fetch_tiny_shakespeare(out_dir: Path) -> None:
    target_dir = out_dir / "tiny_shakespeare"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[tiny_shakespeare] Downloading from {TINY_SHAKESPEARE_URL} ...")
    raw = download_range(TINY_SHAKESPEARE_URL)
    split = int(len(raw) * 0.9)
    # Align split to newline boundary
    nl = raw.find(b"\n", split)
    if nl != -1:
        split = nl + 1
    (target_dir / "train.txt").write_bytes(raw[:split])
    (target_dir / "val.txt").write_bytes(raw[split:])
    print(
        f"[tiny_shakespeare] Saved train.txt ({split:,} bytes), "
        f"val.txt ({len(raw) - split:,} bytes) -> {target_dir}"
    )


def fetch_tinystories(out_dir: Path, train_mb: int = 10, val_mb: int = 1) -> None:
    target_dir = out_dir / "tinystories"
    target_dir.mkdir(parents=True, exist_ok=True)
    train_bytes = train_mb * 1024 * 1024
    val_bytes = val_mb * 1024 * 1024

    print(
        f"[tinystories] Streaming {train_mb} MB train slice from Hugging Face "
        f"(roneneldan/TinyStories) ..."
    )
    train_raw = trim_to_boundary(download_range(TINYSTORIES_TRAIN_URL, train_bytes))
    (target_dir / "train.txt").write_bytes(train_raw)

    print(
        f"[tinystories] Streaming {val_mb} MB val slice from Hugging Face "
        f"(roneneldan/TinyStories) ..."
    )
    val_raw = trim_to_boundary(download_range(TINYSTORIES_VALID_URL, val_bytes))
    (target_dir / "val.txt").write_bytes(val_raw)

    print(
        f"[tinystories] Saved train.txt ({len(train_raw):,} bytes), "
        f"val.txt ({len(val_raw):,} bytes) -> {target_dir}"
    )


def generate_recall_benchmark(out_dir: Path, num_samples: int = 2000) -> None:
    """Generates a compact associative recall dataset to stress-test Surprise-Gated Scratchpad."""
    target_dir = out_dir / "recall"
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    filler_sentences = [
        "The quick brown fox jumps over the lazy dog near the quiet river. ",
        "Sunlight filtered through the tall trees while birds sang softly. ",
        "A small wooden boat drifted slowly across the calm blue lake. ",
        "Children laughed in the meadow as clouds moved across the sky. ",
    ]

    lines = []
    for _ in range(num_samples):
        pairs = []
        for _ in range(3):
            key = f"K{rng.randint(100, 999)}"
            val = f"{rng.randint(1000, 9999)}"
            pairs.append((key, val))
        header = " ".join(f"{k}={v}" for k, v in pairs)
        filler = "".join(rng.choices(filler_sentences, k=2))
        q_key, q_val = rng.choice(pairs)
        lines.append(f"MEM: {header} | {filler}QUERY: {q_key}={q_val}\n")

    split = int(len(lines) * 0.9)
    train_data = "".join(lines[:split]).encode("utf-8")
    val_data = "".join(lines[split:]).encode("utf-8")
    (target_dir / "train.txt").write_bytes(train_data)
    (target_dir / "val.txt").write_bytes(val_data)
    print(
        f"[recall] Generated train.txt ({len(train_data):,} bytes), "
        f"val.txt ({len(val_data):,} bytes) -> {target_dir}"
    )


def fetch_vi_wiki(out_dir: Path, train_mb: int = 10, val_mb: int = 1) -> None:
    """Streams Vietnamese Wikipedia (wikimedia/wikipedia, 20231101.vi) UTF-8 articles from HF."""
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "[vi_wiki] Error: 'datasets' package is required for streaming parquet "
            "(pip install datasets)",
            file=sys.stderr,
        )
        sys.exit(1)

    target_dir = out_dir / "vi_wiki"
    target_dir.mkdir(parents=True, exist_ok=True)
    train_limit = train_mb * 1024 * 1024
    val_limit = val_mb * 1024 * 1024

    print(
        f"[vi_wiki] Streaming {train_mb} MB train + {val_mb} MB val from Hugging Face "
        f"(wikimedia/wikipedia 20231101.vi) ..."
    )
    ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)

    train_chunks: list[bytes] = []
    val_chunks: list[bytes] = []
    train_size = 0
    val_size = 0
    articles = 0

    for row in ds:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 200:
            continue
        article_bytes = f"=== {title} ===\n{text}\n\n".encode("utf-8")
        articles += 1
        if train_size < train_limit:
            train_chunks.append(article_bytes)
            train_size += len(article_bytes)
        elif val_size < val_limit:
            val_chunks.append(article_bytes)
            val_size += len(article_bytes)
        else:
            break

    train_data = b"".join(train_chunks)
    val_data = b"".join(val_chunks)
    (target_dir / "train.txt").write_bytes(train_data)
    (target_dir / "val.txt").write_bytes(val_data)
    print(
        f"[vi_wiki] Saved {articles} articles: train.txt ({len(train_data):,} bytes), "
        f"val.txt ({len(val_data):,} bytes) -> {target_dir}"
    )


def fetch_wikitext2(out_dir: Path) -> None:
    """Downloads official Salesforce/wikitext (wikitext-2-raw-v1) train/val/test splits."""
    from datasets import load_dataset

    target_dir = out_dir / "wikitext2"
    target_dir.mkdir(parents=True, exist_ok=True)
    print("[wikitext2] Downloading Salesforce/wikitext (wikitext-2-raw-v1) from Hugging Face ...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    for split_name, fname in [("train", "train.txt"), ("validation", "val.txt"), ("test", "test.txt")]:
        text = "\n".join(row["text"] for row in ds[split_name] if row["text"])
        raw = (text + "\n").encode("utf-8")
        (target_dir / fname).write_bytes(raw)
        print(f"[wikitext2] Saved {fname} ({len(raw):,} bytes)")


def fetch_enwik8(out_dir: Path) -> None:
    """Downloads the official 100,000,000-byte Hutter Prize enwik8 benchmark and splits
    it into the standard 90M train / 5M val / 5M test splits."""
    import io
    import zipfile

    target_dir = out_dir / "enwik8"
    target_dir.mkdir(parents=True, exist_ok=True)
    url = "https://mattmahoney.net/dc/enwik8.zip"
    print(f"[enwik8] Downloading official Hutter Prize enwik8 from {url} ...")
    zip_bytes = download_range(url)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        raw = zf.read("enwik8")
    assert len(raw) == 100_000_000, f"Unexpected enwik8 size: {len(raw)}"
    (target_dir / "train.txt").write_bytes(raw[:90_000_000])
    (target_dir / "val.txt").write_bytes(raw[90_000_000:95_000_000])
    (target_dir / "test.txt").write_bytes(raw[95_000_000:100_000_000])
    print(
        f"[enwik8] Saved official splits: train.txt (90,000,000 B), "
        f"val.txt (5,000,000 B), test.txt (5,000,000 B) -> {target_dir}"
    )


def fetch_vi_sft(out_dir: Path, max_mb: int = 25) -> None:
    """Downloads 5CD-AI/Vietnamese-alpaca-gpt4-gg-translated and formats as clean Hỏi/Đáp SFT."""
    from datasets import load_dataset

    target_dir = out_dir / "vi_sft"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[vi_sft] Downloading 5CD-AI/Vietnamese-alpaca-gpt4-gg-translated from Hugging Face (up to {max_mb} MB) ..."
    )
    ds = load_dataset("5CD-AI/Vietnamese-alpaca-gpt4-gg-translated", split="train")

    limit_bytes = max_mb * 1024 * 1024
    samples: list[bytes] = []
    total_b = 0

    for row in ds:
        inst = (row.get("instruction_vi") or "").strip()
        inp = (row.get("input_vi") or "").strip()
        out = (row.get("output_vi") or "").strip()
        if not inst or not out:
            continue
        q = f"{inst}\n{inp}" if inp else inst
        block = f"Hỏi: {q}\nĐáp: {out}\n<|endoftext|>\n".encode("utf-8")
        samples.append(block)
        total_b += len(block)
        if total_b >= limit_bytes:
            break

    split = int(len(samples) * 0.95)
    train_data = b"".join(samples[:split])
    val_data = b"".join(samples[split:])
    (target_dir / "train.txt").write_bytes(train_data)
    (target_dir / "val.txt").write_bytes(val_data)
    print(
        f"[vi_sft] Saved {len(samples):,} Q&A pairs: train.txt ({len(train_data):,} bytes, {split:,} pairs), "
        f"val.txt ({len(val_data):,} bytes, {len(samples) - split:,} pairs) -> {target_dir}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch datasets for BitLM")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["tiny_shakespeare", "tinystories", "recall"],
        choices=[
            "tiny_shakespeare",
            "tinystories",
            "recall",
            "vi_wiki",
            "vi_sft",
            "wikitext2",
            "enwik8",
        ],
        help="Which datasets to fetch/generate",
    )
    parser.add_argument("--tinystories-train-mb", type=int, default=10)
    parser.add_argument("--tinystories-val-mb", type=int, default=1)
    parser.add_argument("--vi-train-mb", type=int, default=10)
    parser.add_argument("--vi-val-mb", type=int, default=1)
    parser.add_argument("--vi-sft-mb", type=int, default=25)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if "tiny_shakespeare" in args.datasets:
        fetch_tiny_shakespeare(DATA_DIR)
    if "tinystories" in args.datasets:
        fetch_tinystories(DATA_DIR, args.tinystories_train_mb, args.tinystories_val_mb)
    if "recall" in args.datasets:
        generate_recall_benchmark(DATA_DIR)
    if "vi_wiki" in args.datasets:
        fetch_vi_wiki(DATA_DIR, args.vi_train_mb, args.vi_val_mb)
    if "vi_sft" in args.datasets:
        fetch_vi_sft(DATA_DIR, args.vi_sft_mb)
    if "wikitext2" in args.datasets:
        fetch_wikitext2(DATA_DIR)
    if "enwik8" in args.datasets:
        fetch_enwik8(DATA_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
