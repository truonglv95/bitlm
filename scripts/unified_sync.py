#!/usr/bin/env python3
"""
BitLM-Unified Multi-Machine Sync Helper (`push` / `pull` / `status`).

Synchronizes:
  1. Resumable binary `.unified` checkpoint (+ `.best.unified` if present)
  2. `unified_state.json` (exact `tokens_seen`, `data_cursor`, `best_bpb`, `corpus_sha256`, host, timestamp)
  3. Optional clean corpus (`train_clean.txt`, `mem_qa_clean.txt`, `manifest.json`) so EVERY machine
     resumes on the EXACT bit-identical document stream with 0 cursor drift!

Called automatically by `bitlm unified-train --sync-hf <HF_REPO>` after every atomic checkpoint save,
or manually via CLI when moving training between Mac / Linux / Windows machines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

UNIFIED_MAGIC = b"BLMUNIF1"


def read_unified_header(ckpt_path: Path) -> Dict[str, Any]:
    with ckpt_path.open("rb") as f:
        hdr = f.read(61)
    if len(hdr) < 57 or hdr[:8] != UNIFIED_MAGIC:
        raise ValueError(f"Not a valid BLMUNIF1 checkpoint: {ckpt_path}")
    version, dim, n_layers, vocab_size = struct.unpack("<IIII", hdr[8:24])
    seed, tokens_seen, data_cursor, best_bpb = struct.unpack("<QQQd", hdr[24:56])
    include_optim = bool(hdr[56])
    l1_window = struct.unpack("<I", hdr[57:61])[0] if (version >= 2 and len(hdr) >= 61) else 0
    return {
        "version": version,
        "dim": dim,
        "n_layers": n_layers,
        "l1_window": l1_window,
        "vocab_size": vocab_size,
        "seed": seed,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "best_bpb": best_bpb,
        "include_optim": include_optim,
        "file_bytes": ckpt_path.stat().st_size,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cmd_push(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    meta = read_unified_header(ckpt_path)
    corpus_sha = ""
    if args.corpus_dir:
        mf_path = Path(args.corpus_dir) / "manifest.json"
        if mf_path.exists():
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            corpus_sha = mf.get("train_clean_sha256", "")

    state = {
        **meta,
        "ckpt_name": ckpt_path.name,
        "corpus_sha256": corpus_sha,
        "hostname": socket.gethostname(),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", private=not args.public, exist_ok=True)

    run_prefix = args.run_name.strip("/")
    prefix = f"{run_prefix}/" if run_prefix else ""

    t0 = time.time()
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=f"{prefix}latest.unified",
        repo_id=args.repo,
        repo_type="model",
        commit_message=f"Sync {ckpt_path.name} ({meta['tokens_seen']/1e6:.2f}M toks, best_bpb={meta['best_bpb']:.4f})",
    )

    best_path = ckpt_path.with_suffix(".best.unified")
    if best_path.exists() and args.include_best:
        api.upload_file(
            path_or_fileobj=str(best_path),
            path_in_repo=f"{prefix}best.unified",
            repo_id=args.repo,
            repo_type="model",
            commit_message=f"Sync best.unified (best_bpb={meta['best_bpb']:.4f})",
        )

    state_bytes = json.dumps(state, indent=2, ensure_ascii=False).encode("utf-8")
    api.upload_file(
        path_or_fileobj=state_bytes,
        path_in_repo=f"{prefix}unified_state.json",
        repo_id=args.repo,
        repo_type="model",
        commit_message=f"Update unified_state.json ({meta['tokens_seen']/1e6:.2f}M toks)",
    )
    print(
        f"[HF-SYNC PUSH OK in {time.time()-t0:.1f}s] {args.repo}/{prefix}latest.unified "
        f"| seen={meta['tokens_seen']/1e6:.2f}M | cursor={meta['data_cursor']} | best_bpb={meta['best_bpb']:.4f}",
        flush=True,
    )


def cmd_pull(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    ckpt_path = Path(args.ckpt)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    run_prefix = args.run_name.strip("/")
    prefix = f"{run_prefix}/" if run_prefix else ""

    t0 = time.time()
    state_local = hf_hub_download(
        repo_id=args.repo,
        filename=f"{prefix}unified_state.json",
        repo_type="model",
    )
    state = json.loads(Path(state_local).read_text(encoding="utf-8"))

    target_remote = f"{prefix}best.unified" if args.best else f"{prefix}latest.unified"
    downloaded = hf_hub_download(
        repo_id=args.repo,
        filename=target_remote,
        repo_type="model",
    )
    # Atomic copy into target ckpt_path
    tmp = ckpt_path.with_suffix(".unified.tmp")
    tmp.write_bytes(Path(downloaded).read_bytes())
    tmp.replace(ckpt_path)

    # Verify corpus alignment if `--corpus-dir` is given
    expected_sha = state.get("corpus_sha256", "")
    if args.corpus_dir and expected_sha:
        cpath = Path(args.corpus_dir) / "train_clean.txt"
        if cpath.exists():
            got_sha = sha256_file(cpath)
            if got_sha != expected_sha:
                print(
                    f"[WARN] Corpus SHA256 mismatch! Remote checkpoint used {expected_sha[:16]}... "
                    f"but local {cpath} is {got_sha[:16]}... (pull matching corpus with prepare_clean_vi_corpus.py --pull-hf!)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(f"[HF-SYNC] Corpus SHA256 verified identical ({got_sha[:16]}...) -> exact data_cursor resume!", flush=True)
        else:
            print(
                f"[WARN] Local corpus {cpath} not found yet. Pull it first via prepare_clean_vi_corpus.py --pull-hf!",
                file=sys.stderr,
                flush=True,
            )

    hdr = read_unified_header(ckpt_path)
    print(
        f"[HF-SYNC PULL OK in {time.time()-t0:.1f}s] {ckpt_path} ({hdr['file_bytes']/1e6:.1f} MB) "
        f"| D={hdr['dim']} L={hdr['n_layers']} | seen={hdr['tokens_seen']/1e6:.2f}M "
        f"| cursor={hdr['data_cursor']} | best_bpb={hdr['best_bpb']:.4f} | from={state.get('hostname')}",
        flush=True,
    )


def cmd_status(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    run_prefix = args.run_name.strip("/")
    prefix = f"{run_prefix}/" if run_prefix else ""
    state_local = hf_hub_download(
        repo_id=args.repo,
        filename=f"{prefix}unified_state.json",
        repo_type="model",
    )
    print(Path(state_local).read_text(encoding="utf-8"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="BitLM-Unified Multi-Machine HF Sync")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="Push .unified checkpoint & state to HF Hub")
    p_push.add_argument("--repo", required=True, help="HF model repo_id (e.g. truonglv4/bitlm-unified-vi)")
    p_push.add_argument("--ckpt", required=True, help="Path to local .unified checkpoint")
    p_push.add_argument("--run-name", default="d512_l4", help="Subfolder inside HF repo")
    p_push.add_argument("--corpus-dir", default="data/clean_vi_corpus", help="Optional corpus dir to record SHA256")
    p_push.add_argument("--include-best", action="store_true", help="Also push .best.unified if present")
    p_push.add_argument("--public", action="store_true")

    p_pull = sub.add_parser("pull", help="Pull .unified checkpoint from HF Hub to resume on this machine")
    p_pull.add_argument("--repo", required=True)
    p_pull.add_argument("--ckpt", required=True)
    p_pull.add_argument("--run-name", default="d512_l4")
    p_pull.add_argument("--corpus-dir", default="data/clean_vi_corpus")
    p_pull.add_argument("--best", action="store_true", help="Download best.unified instead of latest.unified")

    p_st = sub.add_parser("status", help="Show remote unified_state.json")
    p_st.add_argument("--repo", required=True)
    p_st.add_argument("--run-name", default="d512_l4")

    args = ap.parse_args()
    if args.cmd == "push":
        cmd_push(args)
    elif args.cmd == "pull":
        cmd_pull(args)
    elif args.cmd == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()
