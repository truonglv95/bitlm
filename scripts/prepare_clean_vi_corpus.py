#!/usr/bin/env python3
"""
BitLM-Unified — Clean Multi-Source Vietnamese Corpus Pipeline (6-Layer Filter + HF Sync).

Builds a strictly clean, leakage-free, deterministic Vietnamese pretraining + grounded `[MEM]` QA
dataset from verified public Hugging Face sources (zero web-scraping junk!):
  1. `HuggingFaceFW/fineweb-2` (`vie_Latn`): pre-deduped & language-scored Vietnamese web prose
     (filtered by `language_score >= 0.92` & `minhash_cluster_size <= 5` + 6-layer hygiene!)
  2. `wikimedia/wikipedia` (`20231101.vi`): clean Vietnamese encyclopedia articles (bot-stubs removed!)
  3. `taidng/UIT-ViQuAD2.0` (`train` split ONLY): real grounded `[MEM] <context> [/MEM]\\nHỏi: ...\\nĐáp: ...`
  4. `bkai-foundation-models/vi-alpaca`: clean Vietnamese instruction/QA pairs
  5. Optional bilingual educational boost (`--en-edu-mb`): `HuggingFaceFW/fineweb-edu` (`int_score >= 4`)

Outputs under `--out-dir` (default `data/clean_vi_corpus/`):
  - `train_clean.txt`   : Clean pretraining prose (1 paragraph per line, deterministic order)
  - `mem_qa_clean.txt`  : Grounded `[MEM]` reading comprehension + direct Vietnamese QA
  - `manifest.json`     : Exact counts, per-layer filter rejection stats, SHA256 checksums

Supports `--push-hf <repo_id>` and `--pull-hf <repo_id>` so any second machine downloads the
bit-identical corpus (same SHA256 -> exact `data_cursor` alignment across machines!).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# ============================================================================
# 1. Layer 1-5 Text Hygiene & Vietnamese Quality Filters (0 GPU, Fast Pure Python)
# ============================================================================

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

BOT_STUB_PATTERNS = (
    "là một loài thực vật có hoa trong họ",
    "là một loài bọ cánh cứng",
    "là một loài nhện",
    "là một loài côn trùng",
    "là một loài bướm",
    "là một loài cá",
    "là một loài dương xỉ",
    "là một loài rêu",
    "là một loài nấm",
    "miêu tả khoa học đầu tiên năm",
    "miêu tả khoa học năm",
    "là một xã thuộc huyện",
    "là một phường thuộc",
    "là một thị trấn thuộc",
    "là một xã của huyện",
    "là một xã thuộc thị xã",
    "là một phường thuộc thị xã",
    "là một phường thuộc thành phố",
)

SPAM_AD_PATTERNS = (
    "liên hệ ngay",
    "hotline:",
    "đăng ký nhận tin",
    "bản quyền thuộc về",
    "chính sách bảo mật",
    "sử dụng cookie",
    "nhấn vào đây để",
    "click vào đây",
    "xem thêm tại đây",
    "giỏ hàng của bạn",
    "thanh toán khi nhận hàng",
    "miễn phí vận chuyển",
    "mua ngay kẻo lỡ",
    "khuyến mãi cực sốc",
    "nhà cái uy tín",
    "cá cược bóng đá",
    "lô đề online",
    "tài xỉu online",
    "nổ hũ đổi thưởng",
    "slot game",
    "xổ số kiến thiết hôm nay",
    "kqxs",
    "quay thử xsmb",
    "trực tiếp xsmn",
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:\+?84|0)(?:[\s.\-]?\d){8,10}")
MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
BAD_ENCODING_RE = re.compile(r"[\uFFFD\x00-\x08\x0B\x0C\x0E-\x1F]|Ã¡|Ã |Ã©|Æ°|á»")


def fold_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower().replace("đ", "d"))
    out = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", out).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_leakage_blocklist(val_paths: List[Path]) -> Tuple[Set[str], Set[str]]:
    """Loads exact folded lines + 10-word leading shingles from all val/benchmark files."""
    exact_set: Set[str] = set()
    shingle_set: Set[str] = set()
    for p in val_paths:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    for key in ("context", "flores_passage", "question", "passage"):
                        val = obj.get(key)
                        if isinstance(val, str) and len(val) >= 30:
                            fl = fold_ascii(val)
                            exact_set.add(fl[:180])
                            ws = fl.split()
                            if len(ws) >= 10:
                                shingle_set.add(" ".join(ws[:10]))
        else:
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    t = line.strip()
                    if len(t) >= 25:
                        fl = fold_ascii(t)
                        exact_set.add(fl[:180])
                        ws = fl.split()
                        if len(ws) >= 10:
                            shingle_set.add(" ".join(ws[:10]))
    return exact_set, shingle_set


def normalize_paragraph(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def check_clean_vietnamese(
    para: str,
    leak_exact: Set[str],
    leak_shingles: Set[str],
    seen_exact: Set[bytes],
    seen_shingles: Set[bytes],
    stats: Dict[str, int],
    require_vi: bool = True,
) -> Optional[str]:
    """Applies all 6 quality gates to a single paragraph. Returns cleaned paragraph or None."""
    p = normalize_paragraph(para)
    n = len(p)
    if n < 120 or n > 3600:
        stats["drop_len"] += 1
        return None

    if BAD_ENCODING_RE.search(p):
        stats["drop_encoding"] += 1
        return None

    low = p.lower()
    for pat in BOT_STUB_PATTERNS:
        if pat in low:
            stats["drop_bot_stub"] += 1
            return None

    for pat in SPAM_AD_PATTERNS:
        if pat in low:
            stats["drop_spam_ad"] += 1
            return None

    if len(URL_RE.findall(p)) >= 1 or len(PHONE_RE.findall(p)) >= 2:
        stats["drop_url_phone"] += 1
        return None

    # Character composition hygiene
    alpha = 0
    vi_dia = 0
    digits = 0
    upper = 0
    punct_end = 0
    for ch in p:
        if ch.isalpha():
            alpha += 1
            if ch in VI_DIACRITIC_CHARS:
                vi_dia += 1
            if ch.isupper():
                upper += 1
        elif ch.isdigit():
            digits += 1
        elif ch in ".?!":
            punct_end += 1

    if alpha < 70 or (alpha / n) < 0.58:
        stats["drop_non_alpha"] += 1
        return None
    if (digits / n) > 0.14 or (upper / alpha) > 0.25:
        stats["drop_digit_caps"] += 1
        return None
    if punct_end == 0:
        stats["drop_no_sentence_end"] += 1
        return None

    if require_vi:
        dia_ratio = vi_dia / alpha
        # Real Vietnamese UTF-8 prose has ~14%..48% accented/toned letters
        if dia_ratio < 0.12 or dia_ratio > 0.52:
            stats["drop_vi_diacritic"] += 1
            return None

    words = p.split()
    n_words = len(words)
    if n_words < 22:
        stats["drop_len"] += 1
        return None

    # Repeated 4-gram SEO spam detector
    if n_words >= 32:
        seen_4g = set()
        dup_4g = 0
        for i in range(n_words - 3):
            g = (words[i].lower(), words[i + 1].lower(), words[i + 2].lower(), words[i + 3].lower())
            if g in seen_4g:
                dup_4g += 1
            else:
                seen_4g.add(g)
        if dup_4g / max(1, n_words - 3) > 0.18:
            stats["drop_repeat_spam"] += 1
            return None

    # Zero leakage check vs validation & benchmarks
    fl = fold_ascii(p)
    fl_words = fl.split()
    if fl[:180] in leak_exact or (len(fl_words) >= 10 and " ".join(fl_words[:10]) in leak_shingles):
        stats["drop_val_leak"] += 1
        return None

    # 2-Level deduplication (exact hash + leading & mid 9-word shingle hash)
    h_exact = hashlib.blake2b(fl.encode("utf-8"), digest_size=8).digest()
    if h_exact in seen_exact:
        stats["drop_dup"] += 1
        return None
    h_head = hashlib.blake2b(" ".join(fl_words[:9]).encode("utf-8"), digest_size=8).digest()
    mid = len(fl_words) // 2
    h_mid = hashlib.blake2b(" ".join(fl_words[mid : mid + 9]).encode("utf-8"), digest_size=8).digest()
    if h_head in seen_shingles or h_mid in seen_shingles:
        stats["drop_dup"] += 1
        return None

    seen_exact.add(h_exact)
    seen_shingles.add(h_head)
    seen_shingles.add(h_mid)
    stats["kept"] += 1
    return p


# ============================================================================
# 2. Fast HTTP Range-Request Parquet Streaming via `HfFileSystem` + `pyarrow`
#    (Downloads ONLY the exact row-groups needed — e.g. 150 MB out of a 4.84 GB shard!
#     Falls back to small-file `hf_hub_download` for compact repos like Wikipedia/ViQuAD.)
# ============================================================================


def iter_hf_parquet_rows(
    repo_id: str,
    prefix: str,
    columns: List[str],
    max_shards: int = 8,
    stream_remote: bool = False,
    cache_dir: Optional[str] = None,
) -> Iterable[Dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"No parquet files found for {repo_id} prefix={prefix}")

    fs = HfFileSystem() if stream_remote else None
    for shard_idx, rel_path in enumerate(files[:max_shards]):
        t0 = time.time()
        if stream_remote:
            hf_path = f"datasets/{repo_id}/{rel_path}"
            print(f"  [HF range-stream {shard_idx+1}/{min(len(files), max_shards)}] {hf_path}", flush=True)
            with fs.open(hf_path, "rb") as fobj:
                pf = pq.ParquetFile(fobj)
                avail_cols = [c for c in columns if c in pf.schema_arrow.names]
                for rg_idx in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg_idx, columns=avail_cols)
                    pydict = tbl.to_pydict()
                    n_rows = len(pydict[avail_cols[0]])
                    for i in range(n_rows):
                        yield {c: pydict[c][i] for c in avail_cols}
        else:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                cache_dir=cache_dir,
            )
            print(
                f"  [HF shard {shard_idx+1}/{min(len(files), max_shards)}] {repo_id}/{rel_path} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            pf = pq.ParquetFile(local_path)
            avail_cols = [c for c in columns if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=4096, columns=avail_cols):
                pydict = batch.to_pydict()
                n_rows = len(pydict[avail_cols[0]])
                for i in range(n_rows):
                    yield {c: pydict[c][i] for c in avail_cols}


def split_into_clean_paragraphs(doc_text: str) -> List[str]:
    out = []
    for raw in doc_text.split("\n"):
        t = raw.strip()
        if len(t) >= 120 and not t.startswith("=") and not t.startswith("|") and not t.startswith("*"):
            out.append(t)
    return out


# ============================================================================
# 3. Main Builder + HF Push / Pull Sync
# ============================================================================


def build_clean_corpus(args: argparse.Namespace) -> Path:
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_clean.txt"
    mem_qa_path = out_dir / "mem_qa_clean.txt"
    manifest_path = out_dir / "manifest.json"

    val_blocklist_paths = [
        Path("data/vi_wiki/val.txt"),
        Path("data/benchmarks/viquad_val.jsonl"),
        Path("data/benchmarks/viquad_validation.jsonl"),
        Path("data/benchmarks/belebele_vi.jsonl"),
        Path("data/vi_sft/val.txt"),
    ]
    leak_exact, leak_shingles = load_leakage_blocklist(val_blocklist_paths)
    print(f"Loaded Zero-Leakage blocklist: {len(leak_exact)} lines, {len(leak_shingles)} shingles", flush=True)

    seen_exact: Set[bytes] = set()
    seen_shingles: Set[bytes] = set()
    stats: Dict[str, int] = {
        "kept": 0,
        "drop_len": 0,
        "drop_encoding": 0,
        "drop_bot_stub": 0,
        "drop_spam_ad": 0,
        "drop_url_phone": 0,
        "drop_non_alpha": 0,
        "drop_digit_caps": 0,
        "drop_no_sentence_end": 0,
        "drop_vi_diacritic": 0,
        "drop_repeat_spam": 0,
        "drop_val_leak": 0,
        "drop_dup": 0,
        "drop_meta_score": 0,
    }
    source_bytes: Dict[str, int] = {}
    source_docs: Dict[str, int] = {}

    total_target_bytes = int(args.target_mb * 1_000_000)
    wiki_budget = int(total_target_bytes * args.wiki_frac)
    en_budget = int(args.en_edu_mb * 1_000_000)
    fw2_budget = max(0, total_target_bytes - wiki_budget - en_budget)

    print(
        f"\nTarget clean pretraining corpus: {args.target_mb:.1f} MB "
        f"(Wikipedia-VI={wiki_budget/1e6:.1f} MB, FineWeb2-VI={fw2_budget/1e6:.1f} MB, "
        f"FineWeb-Edu-EN={en_budget/1e6:.1f} MB)\n",
        flush=True,
    )

    if args.qa_only and train_path.exists():
        print("Reusing existing train_clean.txt (--qa-only); rebuilding mem_qa_clean.txt...", flush=True)
        existing_mf = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        source_bytes = existing_mf.get("source_bytes", {})
        source_docs = existing_mf.get("source_docs", {})
        stats = existing_mf.get("filter_stats", stats)
    else:
        fout = train_path.open("w", encoding="utf-8")
        try:
            # ---- SOURCE 1: Clean Vietnamese Wikipedia (wikimedia/wikipedia 20231101.vi) ----
            if wiki_budget > 0:
                print(">>> [1/4] Streaming wikimedia/wikipedia (20231101.vi)...", flush=True)
                b_written = 0
                n_written = 0
                for row in iter_hf_parquet_rows(
                    "wikimedia/wikipedia",
                    "20231101.vi/train-",
                    ["title", "text"],
                    max_shards=4,
                ):
                    txt = row.get("text") or ""
                    for para in split_into_clean_paragraphs(txt):
                        cleaned = check_clean_vietnamese(
                            para, leak_exact, leak_shingles, seen_exact, seen_shingles, stats, require_vi=True
                        )
                        if cleaned is not None:
                            line_b = cleaned.encode("utf-8")
                            fout.write(cleaned + "\n")
                            b_written += len(line_b) + 1
                            n_written += 1
                            if b_written >= wiki_budget:
                                break
                    if b_written >= wiki_budget:
                        break
                source_bytes["wikimedia_vi"] = b_written
                source_docs["wikimedia_vi"] = n_written
                print(f"    Wikipedia-VI kept: {n_written:,} clean paragraphs ({b_written/1e6:.2f} MB)", flush=True)

            # ---- SOURCE 2: HuggingFaceFW/fineweb-2 (vie_Latn, language_score >= 0.92 & cluster <= 5) ----
            if fw2_budget > 0:
                print(">>> [2/4] Streaming HuggingFaceFW/fineweb-2 (vie_Latn, high-score deduped)...", flush=True)
                b_written = 0
                n_written = 0
                for row in iter_hf_parquet_rows(
                    "HuggingFaceFW/fineweb-2",
                    "data/vie_Latn/train/",
                    ["text", "language_score", "minhash_cluster_size"],
                    max_shards=args.max_fw2_shards,
                    stream_remote=True,
                ):
                    lscore = row.get("language_score")
                    csize = row.get("minhash_cluster_size")
                    if (lscore is not None and lscore < 0.92) or (csize is not None and csize > 5):
                        stats["drop_meta_score"] += 1
                        continue
                    txt = row.get("text") or ""
                    for para in split_into_clean_paragraphs(txt):
                        cleaned = check_clean_vietnamese(
                            para, leak_exact, leak_shingles, seen_exact, seen_shingles, stats, require_vi=True
                        )
                        if cleaned is not None:
                            line_b = cleaned.encode("utf-8")
                            fout.write(cleaned + "\n")
                            b_written += len(line_b) + 1
                            n_written += 1
                            if b_written >= fw2_budget:
                                break
                    if b_written >= fw2_budget:
                        break
                source_bytes["fineweb2_vi"] = b_written
                source_docs["fineweb2_vi"] = n_written
                print(f"    FineWeb2-VI kept: {n_written:,} clean paragraphs ({b_written/1e6:.2f} MB)", flush=True)

            # ---- SOURCE 3 (Optional): HuggingFaceFW/fineweb-edu (int_score >= 4, bilingual science/logic) ----
            if en_budget > 0:
                print(">>> [3/4] Streaming HuggingFaceFW/fineweb-edu (sample-10BT, int_score >= 4)...", flush=True)
                b_written = 0
                n_written = 0
                for row in iter_hf_parquet_rows(
                    "HuggingFaceFW/fineweb-edu",
                    "sample/10BT/",
                    ["text", "int_score"],
                    max_shards=2,
                    stream_remote=True,
                ):
                    isc = row.get("int_score")
                    if isc is None or isc < 4:
                        stats["drop_meta_score"] += 1
                        continue
                    txt = row.get("text") or ""
                    for para in split_into_clean_paragraphs(txt):
                        cleaned = check_clean_vietnamese(
                            para, leak_exact, leak_shingles, seen_exact, seen_shingles, stats, require_vi=False
                        )
                        if cleaned is not None:
                            line_b = cleaned.encode("utf-8")
                            fout.write(cleaned + "\n")
                            b_written += len(line_b) + 1
                            n_written += 1
                            if b_written >= en_budget:
                                break
                    if b_written >= en_budget:
                        break
                source_bytes["fineweb_edu_en"] = b_written
                source_docs["fineweb_edu_en"] = n_written
                print(f"    FineWeb-Edu-EN kept: {n_written:,} clean paragraphs ({b_written/1e6:.2f} MB)", flush=True)
        finally:
            fout.close()

    # ---- SOURCE 4: Real Grounded `[MEM]` QA (`taidng/UIT-ViQuAD2.0` train ONLY + `bkai-foundation-models/vi-alpaca`) ----
    print(">>> [4/4] Building real grounded `[MEM]` QA corpus (UIT-ViQuAD2.0 train + vi-alpaca)...", flush=True)
    qa_count_viquad = 0
    qa_count_alpaca = 0
    seen_qa: Set[bytes] = set()

    with mem_qa_path.open("w", encoding="utf-8") as fqa:
        # 4A. UIT-ViQuAD2.0 train (real passage -> question -> answer!)
        try:
            for row in iter_hf_parquet_rows(
                "taidng/UIT-ViQuAD2.0",
                "data/train-",
                ["context", "question", "answers", "is_impossible"],
                max_shards=2,
            ):
                imp = row.get("is_impossible")
                if imp is True or str(imp).strip().lower() == "true":
                    continue
                ctx = normalize_paragraph(str(row.get("context") or ""))
                q = normalize_paragraph(str(row.get("question") or ""))
                ans_obj = row.get("answers")
                if isinstance(ans_obj, str):
                    try:
                        ans_obj = ast.literal_eval(ans_obj)
                    except Exception:
                        ans_obj = {}
                texts = ans_obj.get("text") if isinstance(ans_obj, dict) else None
                if not texts or not ctx or not q:
                    continue
                ans = normalize_paragraph(str(texts[0]))
                if len(ctx) < 50 or len(q) < 8 or len(ans) < 1:
                    continue
                fl_ctx = fold_ascii(ctx)
                if fl_ctx[:180] in leak_exact:
                    continue
                hk = hashlib.blake2b((q + "|" + ans).encode("utf-8"), digest_size=8).digest()
                if hk in seen_qa:
                    continue
                seen_qa.add(hk)
                ctx_clip = ctx[:900]
                fqa.write(f"[MEM] {ctx_clip} [/MEM]\nHỏi: {q}\nĐáp: {ans}\n<|endoftext|>\n")
                qa_count_viquad += 1
        except Exception as e:
            print(f"    [WARN] UIT-ViQuAD2.0 skipped: {e}", flush=True)

        # 4B. bkai-foundation-models/vi-alpaca (clean Vietnamese instruction/QA)
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi()
            alp_files = [
                f for f in api.list_repo_files("bkai-foundation-models/vi-alpaca", repo_type="dataset")
                if f.endswith(".json") or f.endswith(".jsonl") or f.endswith(".parquet")
            ]
            for rf in alp_files[:2]:
                lp = hf_hub_download("bkai-foundation-models/vi-alpaca", filename=rf, repo_type="dataset")
                rows_iter = []
                if rf.endswith(".parquet"):
                    import pyarrow.parquet as pq
                    rows_iter = pq.read_table(lp).to_pylist()
                elif rf.endswith(".json"):
                    with open(lp, "r", encoding="utf-8") as fj:
                        rows_iter = json.load(fj)
                else:
                    with open(lp, "r", encoding="utf-8") as fj:
                        rows_iter = [json.loads(x) for x in fj if x.strip()]
                for row in rows_iter:
                    inst = normalize_paragraph(str(row.get("instruction") or ""))
                    inp = normalize_paragraph(str(row.get("input") or ""))
                    out = normalize_paragraph(str(row.get("output") or ""))
                    if len(inst) < 10 or len(out) < 12 or len(out) > 1500:
                        continue
                    q_full = f"{inst} {inp}".strip() if inp else inst
                    hk = hashlib.blake2b(q_full.encode("utf-8"), digest_size=8).digest()
                    if hk in seen_qa:
                        continue
                    seen_qa.add(hk)
                    if inp and len(inp) >= 30:
                        fqa.write(f"[MEM] {inp[:700]} [/MEM]\nHỏi: {inst}\nĐáp: {out}\n<|endoftext|>\n")
                    else:
                        fqa.write(f"Hỏi: {q_full}\nĐáp: {out}\n<|endoftext|>\n")
                    qa_count_alpaca += 1
                    if qa_count_alpaca >= args.max_alpaca:
                        break
                if qa_count_alpaca >= args.max_alpaca:
                    break
        except Exception as e:
            print(f"    [WARN] vi-alpaca skipped: {e}", flush=True)

    train_sz = train_path.stat().st_size
    qa_sz = mem_qa_path.stat().st_size
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t_start, 2),
        "train_clean_bytes": train_sz,
        "train_clean_sha256": sha256_file(train_path),
        "est_bpe4k_tokens": int(train_sz / 3.4),
        "mem_qa_clean_bytes": qa_sz,
        "mem_qa_clean_sha256": sha256_file(mem_qa_path),
        "qa_counts": {"viquad2_train": qa_count_viquad, "vi_alpaca": qa_count_alpaca},
        "source_bytes": source_bytes,
        "source_docs": source_docs,
        "filter_stats": stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ CLEAN CORPUS SUMMARY ================", flush=True)
    print(f"  train_clean.txt  : {train_sz/1e6:.2f} MB (~{manifest['est_bpe4k_tokens']/1e6:.1f}M unique BPE-4K tokens)")
    print(f"  mem_qa_clean.txt : {qa_sz/1e6:.2f} MB (ViQuAD2={qa_count_viquad:,} + vi-alpaca={qa_count_alpaca:,})")
    print(f"  train SHA256     : {manifest['train_clean_sha256'][:16]}...")
    print(f"  Filter stats     : {json.dumps(stats)}")
    print(f"  Elapsed          : {manifest['elapsed_sec']}s", flush=True)
    return out_dir


def push_corpus_hf(out_dir: Path, repo_id: str, private: bool = True, qa_only: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    fnames = ("mem_qa_clean.txt", "manifest.json") if qa_only else ("train_clean.txt", "mem_qa_clean.txt", "manifest.json", "val.txt")
    for fname in fnames:
        fp = out_dir / fname
        if fp.exists():
            print(f"Uploading {fp} -> hf://datasets/{repo_id}/{fname} ...", flush=True)
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Update clean corpus {fname}",
            )
    print(f"Pushed clean corpus to https://huggingface.co/datasets/{repo_id}", flush=True)


def pull_corpus_hf(out_dir: Path, repo_id: str) -> None:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("manifest.json", "train_clean.txt", "mem_qa_clean.txt"):
        print(f"Downloading hf://datasets/{repo_id}/{fname} -> {out_dir / fname} ...", flush=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
    try:
        print(f"Downloading hf://datasets/{repo_id}/val.txt -> {out_dir / 'val.txt'} ...", flush=True)
        hf_hub_download(
            repo_id=repo_id,
            filename="val.txt",
            repo_type="dataset",
            local_dir=str(out_dir),
        )
    except Exception as e:
        print(f"  [INFO] Optional val.txt not present in dataset repo ({e})", flush=True)
    mf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    got_sha = sha256_file(out_dir / "train_clean.txt")
    assert got_sha == mf["train_clean_sha256"], (
        f"SHA256 mismatch! expected={mf['train_clean_sha256']} got={got_sha}"
    )
    print(f"Verified SHA256={got_sha[:16]}... ({mf['train_clean_bytes']/1e6:.2f} MB) OK!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="BitLM-Unified 6-Layer Clean Vietnamese HF Corpus Pipeline")
    ap.add_argument("--out-dir", default="data/clean_vi_corpus")
    ap.add_argument("--target-mb", type=float, default=200.0, help="Target clean pretraining size in MB (e.g. 200..1500)")
    ap.add_argument("--wiki-frac", type=float, default=0.25, help="Fraction of pretraining corpus from clean Wikipedia-VI")
    ap.add_argument("--en-edu-mb", type=float, default=0.0, help="Optional FineWeb-Edu EN science/logic MB (int_score>=4)")
    ap.add_argument("--max-fw2-shards", type=int, default=6, help="Max FineWeb-2 vie_Latn parquet shards to scan")
    ap.add_argument("--max-alpaca", type=int, default=25000, help="Max vi-alpaca QA items")
    ap.add_argument("--push-hf", default="", help="Optional HF dataset repo_id to upload clean corpus")
    ap.add_argument("--pull-hf", default="", help="Pull existing clean corpus from HF dataset repo_id instead of rebuilding")
    ap.add_argument("--qa-only", action="store_true", help="Only rebuild mem_qa_clean.txt and update manifest.json (keeps existing train_clean.txt)")
    ap.add_argument("--public", action="store_true", help="Make created HF dataset repo public (default private)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.pull_hf:
        pull_corpus_hf(out_dir, args.pull_hf)
        return

    build_clean_corpus(args)
    if args.push_hf:
        push_corpus_hf(out_dir, args.push_hf, private=not args.public, qa_only=args.qa_only)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
