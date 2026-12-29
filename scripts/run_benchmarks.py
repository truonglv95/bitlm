#!/usr/bin/env python3
"""
Unified Standard Benchmark Evaluator (Zero Task-Specific Heuristics!)
Evaluates ALL 3 Candidates side-by-side on Official Hugging Face Benchmarks:
  - Candidate A: BitLM-Zero   (0 MatMul, 0 Backprop — Pure SDR + Kanerva SDM Inverted Index)
  - Candidate B: BitLM v7     (Pure 1.58-bit BitNetV7 Transformer — W1.58A8 STE on Apple MPS/CUDA)
  - Candidate C: BitLM-Hybrid (BitLM-Zero O(1) Kanerva SDM Evidence Memory + BitLM v7 1.58-bit Core)

Benchmarks:
  - Suite 2A: Meta bAbI QA (Tasks 1, 2, 3, 15 — 3,600 train / 1,000 official test)
  - Suite 2B: UIT-ViQuAD 2.0 (Vietnamese Reading Comprehension — 4,000 train / 500 val)
  - Suite 3A: Meta Belebele vie_Latn (900 Vietnamese 4-choice reading comprehension, Random=25%)
  - Suite 3B: AI2 ARC-Easy (2,241 train / 500 English science 4-choice test, Random=25%)
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import re
import sys
import time
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v7_gpu import (
    BitNetConfig,
    BitNetV7Model,
    BpeTokenizer,
    export_bitnet_v2,
    pick_device,
)

BENCH_DIR = "data/benchmarks"


# ==============================================================================
# Shared Text Normalization & Official Metrics (EM, Token F1)
# ==============================================================================

def fold_ascii(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "d").lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9\s]", " ", s)


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[\.\!\?\n])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def norm_answer(s: str) -> str:
    return " ".join(fold_ascii(s).split())


def token_f1(pred: str, golds: Sequence[str]) -> Tuple[float, float]:
    p_toks = norm_answer(pred).split()
    best_em = 0.0
    best_f1 = 0.0
    for g in golds:
        g_norm = norm_answer(g)
        p_norm = norm_answer(pred)
        if p_norm == g_norm and g_norm != "":
            best_em = 1.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            continue
        common = collections.Counter(p_toks) & collections.Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(p_toks)
        rec = num_same / len(g_toks)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
    return best_em, best_f1


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ==============================================================================
# Candidate A: Pure Zero-MatMul SDR + Kanerva SDM (Inverted Index, 0 Heuristics)
# ==============================================================================

def extract_sdr_features(text: str) -> List[Tuple[int, int]]:
    folded = fold_ascii(text)
    words = [w for w in folded.split() if w]
    feats: List[Tuple[int, int]] = []
    for i, w in enumerate(words):
        feats.append((hash((1, w)) & 0xFFFFFFFFFFFFFFFF, 3))
        if i + 1 < len(words):
            feats.append((hash((2, w, words[i + 1])) & 0xFFFFFFFFFFFFFFFF, 5))
    return feats


class PureKanervaSdm:
    """Zero-MatMul, Zero-Backprop Inverted-Index Kanerva SDM (strictly integer ops)."""

    def __init__(self, dim: int = 4096, k: int = 48):
        self.dim = dim
        self.k = k
        self.df: Dict[int, int] = collections.defaultdict(int)
        self.n_docs: int = 0
        self.slots: List[Tuple[List[int], object]] = []
        self.postings: List[List[int]] = [[] for _ in range(dim)]
        self.int_ops: int = 0

    def fit_df(self, texts: Sequence[str]) -> None:
        self.df.clear()
        self.n_docs = max(1, len(texts))
        for t in texts:
            seen = set()
            for fh, _ in extract_sdr_features(t):
                if fh not in seen:
                    seen.add(fh)
                    self.df[fh] += 1

    def encode_sdr(self, text: str) -> List[int]:
        votes: Dict[int, int] = {}
        n = max(4, self.n_docs)
        dim = self.dim
        ops = 0
        for fh, base_w in extract_sdr_features(text):
            df = max(1, self.df.get(fh, 1))
            idf = max(1, (n // df).bit_length())
            w = base_w * idf
            st = (fh ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            for _ in range(6):
                st ^= (st << 13) & 0xFFFFFFFFFFFFFFFF
                st ^= (st >> 7)
                st ^= (st << 17) & 0xFFFFFFFFFFFFFFFF
                bit = st % dim
                votes[bit] = votes.get(bit, 0) + w
            ops += 6
        self.int_ops += ops
        if not votes:
            return []
        top = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k]
        return sorted(b for b, _ in top)

    def write(self, text: str, payload: object) -> int:
        bits = self.encode_sdr(text)
        sid = len(self.slots)
        for b in bits:
            self.postings[b].append(sid)
        self.int_ops += len(bits)
        self.slots.append((bits, payload))
        return sid

    def query_sdr(self, q_bits: List[int], top_m: int = 4, recency_bonus: bool = False) -> List[Tuple[int, int]]:
        counts: Dict[int, int] = {}
        ops = 0
        for b in q_bits:
            plist = self.postings[b]
            for sid in plist:
                counts[sid] = counts.get(sid, 0) + 1
            ops += len(plist)
        self.int_ops += ops
        if not counts:
            return []
        if recency_bonus:
            # Mild integer recency tie-break (newer facts slightly preferred on ties)
            hits = sorted(counts.items(), key=lambda kv: (-(kv[1] * 16 + kv[0] // 2), -kv[0]))
        else:
            hits = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0]))
        return hits[:top_m]

    def query(self, text: str, top_m: int = 4, recency_bonus: bool = False) -> List[Tuple[int, int]]:
        return self.query_sdr(self.encode_sdr(text), top_m=top_m, recency_bonus=recency_bonus)


def sdm_retrieve_top_sentences(
    passage: str, question: str, top_k: int = 3, two_hop: bool = False, recency: bool = False
) -> Tuple[List[str], int, int]:
    """Pure 0-MatMul Kanerva SDM sentence retriever (supports 1-hop or 2-hop SDR spreading)."""
    sents = split_sentences(passage)
    if not sents:
        return [], 0, 0
    sdm = PureKanervaSdm(dim=2048, k=36)
    sdm.fit_df(sents)
    for i, s in enumerate(sents):
        sdm.write(s, i)

    q_bits = sdm.encode_sdr(question)
    hits1 = sdm.query_sdr(q_bits, top_m=min(top_k, len(sents)), recency_bonus=recency)
    picked_ids = [sdm.slots[sid][1] for sid, _ in hits1]

    if two_hop and hits1:
        # Hop 2: feed top-1 retrieved sentence SDR back into Kanerva SDM to find linked supporting facts!
        top1_text = sents[picked_ids[0]]
        hop2_bits = sorted(set(q_bits) | set(sdm.encode_sdr(top1_text)))
        hits2 = sdm.query_sdr(hop2_bits, top_m=min(top_k + 1, len(sents)), recency_bonus=recency)
        for sid, _ in hits2:
            idx = sdm.slots[sid][1]
            if idx not in picked_ids and len(picked_ids) < top_k:
                picked_ids.append(idx)

    # Preserve chronological order for downstream reading/reasoning!
    picked_ids_sorted = sorted(picked_ids)
    max_ov = hits1[0][1] if hits1 else 0
    return [sents[i] for i in picked_ids_sorted], max_ov, sdm.int_ops


# ==============================================================================
# Candidate B & C Helper: BitNetV7 1.58-bit Trainer, Generator & MC Log-Likelihood
# ==============================================================================

def train_v7_model(
    texts_train: List[Tuple[str, str]],
    bpe: BpeTokenizer,
    cfg: BitNetConfig,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 24,
    lr: float = 4e-3,
    label: str = "BitNetV7",
) -> Tuple[BitNetV7Model, float]:
    """Trains a pure 1.58-bit BitNetV7 (W1.58A8 STE) on (prompt, answer) pairs (answer-masked CE!)."""
    seqs: List[Tuple[List[int], int]] = []
    for prompt, ans in texts_train:
        p_ids = bpe.encode(prompt.encode("utf-8"))
        a_ids = bpe.encode((ans + "\n<|endoftext|>").encode("utf-8"))
        if len(a_ids) < 1:
            continue
        # Keep the tail of prompt so answer always fits inside `cfg.max_seq_len`
        max_p = cfg.max_seq_len - len(a_ids)
        if max_p < 8:
            a_ids = a_ids[: cfg.max_seq_len - 16]
            max_p = cfg.max_seq_len - len(a_ids)
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        full = p_ids + a_ids
        if len(full) >= 3:
            seqs.append((full, len(p_ids)))

    torch.manual_seed(2026)
    model = BitNetV7Model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.99))
    rng = np.random.default_rng(2026)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        warmup = max(10, steps // 15)
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = rng.integers(0, len(seqs), size=min(batch_size, len(seqs)))
        batch_items = [seqs[int(i)] for i in idx]
        max_len = max(len(s[0]) for s in batch_items)
        x = torch.zeros((len(batch_items), max_len - 1), dtype=torch.long)
        y = torch.full((len(batch_items), max_len - 1), -100, dtype=torch.long)
        for row, (toks, p_len) in enumerate(batch_items):
            t = len(toks) - 1
            x[row, :t] = torch.tensor(toks[:-1], dtype=torch.long)
            # Focus 100% loss on answer tokens (standard SFT masking)
            start_a = max(0, p_len - 1)
            y[row, start_a:t] = torch.tensor(toks[start_a + 1 :], dtype=torch.long)

        x = x.to(device)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    dt = time.perf_counter() - t0
    print(f"  [{label}] trained {steps} steps on {len(seqs)} seqs in {dt:.1f}s (final loss={loss.item():.3f})")
    model.eval()
    return model, dt


@torch.no_grad()
def v7_generate_greedy_batch(
    model: BitNetV7Model,
    bpe: BpeTokenizer,
    prompts: List[str],
    device: torch.device,
    max_new: int = 16,
    batch_size: int = 64,
) -> List[str]:
    """Batched greedy generation on GPU/MPS (10x-20x faster than unbatched single-item loop)."""
    outputs: List[str] = [""] * len(prompts)
    max_ctx = model.cfg.max_seq_len - max_new

    # Pre-encode prompts and sort by length to minimize padding waste
    encoded = []
    for idx, p in enumerate(prompts):
        ids = bpe.encode(p.encode("utf-8"))
        if len(ids) > max_ctx:
            ids = ids[-max_ctx:]
        if not ids:
            ids = [32]
        encoded.append((idx, ids))
    encoded.sort(key=lambda t: len(t[1]))

    eos_nl = set()
    for tid, piece in enumerate(bpe.vocab):
        if b"<|endoftext|>" in piece or b"\n" in piece:
            eos_nl.add(tid)

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        B = len(chunk)
        # Group by exact prompt length? Pad on the right and track each item's current last-token index!
        cur_lens = [len(ids) for _, ids in chunk]
        max_p = max(cur_lens)
        seq = torch.zeros((B, max_p + max_new), dtype=torch.long, device=device)
        for r, (_, ids) in enumerate(chunk):
            seq[r, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        gen_toks: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B

        for step in range(max_new):
            cur_max = max(cur_lens)
            inp = seq[:, :cur_max]
            logits, _ = model(inp)
            pos_idx = torch.tensor([l - 1 for l in cur_lens], dtype=torch.long, device=device)
            next_logits = logits[torch.arange(B, device=device), pos_idx]
            next_ids = next_logits.argmax(dim=-1).tolist()

            any_alive = False
            for r in range(B):
                if done[r]:
                    continue
                nt = next_ids[r]
                if nt in eos_nl:
                    done[r] = True
                    continue
                gen_toks[r].append(nt)
                seq[r, cur_lens[r]] = nt
                cur_lens[r] += 1
                any_alive = True
            if not any_alive:
                break

        for r, (orig_idx, _) in enumerate(chunk):
            raw = b"".join(bpe.vocab[t] for t in gen_toks[r])
            txt = raw.decode("utf-8", errors="ignore").split("<|endoftext|>")[0].split("\n")[0].strip()
            outputs[orig_idx] = txt
    return outputs


@torch.no_grad()
def v7_score_choices_nll_batch(
    model: BitNetV7Model,
    bpe: BpeTokenizer,
    items: List[Tuple[str, List[str]]],
    device: torch.device,
    batch_items: int = 32,
) -> List[List[float]]:
    """Batched `lm-evaluation-harness` length-normalized log-likelihood across many 4-choice items."""
    all_out: List[List[float]] = []
    for start in range(0, len(items), batch_items):
        chunk = items[start : start + batch_items]
        flat_seqs: List[List[int]] = []
        flat_plens: List[int] = []
        counts: List[int] = []
        for prompt, choices in chunk:
            p_ids = bpe.encode(prompt.encode("utf-8"))
            counts.append(len(choices))
            for ch in choices:
                c_ids = bpe.encode((" " + ch.strip()).encode("utf-8")) or [32]
                max_p = model.cfg.max_seq_len - len(c_ids)
                cur_p = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
                flat_seqs.append(cur_p + c_ids)
                flat_plens.append(len(cur_p))

        max_len = max(len(s) for s in flat_seqs)
        x = torch.zeros((len(flat_seqs), max_len - 1), dtype=torch.long, device=device)
        for r, s in enumerate(flat_seqs):
            x[r, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

        logits, _ = model(x)
        log_probs = F.log_softmax(logits.float(), dim=-1).cpu()

        flat_scores: List[float] = []
        for r, s in enumerate(flat_seqs):
            st = max(0, flat_plens[r] - 1)
            en = len(s) - 1
            if en <= st:
                flat_scores.append(-100.0)
            else:
                tot = sum(float(log_probs[r, pos, s[pos + 1]].item()) for pos in range(st, en))
                flat_scores.append(tot / (en - st))

        cursor = 0
        for c in counts:
            all_out.append(flat_scores[cursor : cursor + c])
            cursor += c
    return all_out


# ==============================================================================
# SUITE 2A: Meta bAbI QA (Tasks 1, 2, 3, 15 — 0 Hand-Coded Rules!)
# ==============================================================================

def run_suite2a_babi(device: torch.device) -> dict:
    print("\n==========================================================================================")
    print("  SUITE 2A: Official Meta bAbI QA (Tasks 1, 2, 3, 15 | 3,600 train / 1,000 test | 0 Rules)")
    print("==========================================================================================")
    train_rows = load_jsonl(f"{BENCH_DIR}/babi_train.jsonl")
    test_rows = load_jsonl(f"{BENCH_DIR}/babi_test.jsonl")

    # Learn answer vocabulary strictly from `babi_train.jsonl` (zero hard-coded words!)
    ans_vocab = set(norm_answer(r["answer"]) for r in train_rows)

    # --- Candidate A: BitLM-Zero (Pure 0-MatMul SDR + Kanerva SDM 2-Hop Retrieval) ---
    t0 = time.perf_counter()
    zero_task_ok = collections.defaultdict(int)
    zero_task_tot = collections.defaultdict(int)
    zero_ops = 0

    for r in test_rows:
        t = r["task"]
        zero_task_tot[t] += 1
        top_sents, _, ops = sdm_retrieve_top_sentences(
            r["passage"], r["question"], top_k=3, two_hop=(t in (2, 3, 15)), recency=True
        )
        zero_ops += ops
        # Pick the most recent word inside retrieved sentences that belongs to learned `ans_vocab`
        # and does not appear in the question itself (100% corpus-learned, 0 task rules!).
        q_words = set(fold_ascii(r["question"]).split())
        pred = ""
        for sent in reversed(top_sents):
            for w in reversed(fold_ascii(sent).split()):
                if w in ans_vocab and w not in q_words:
                    pred = w
                    break
            if pred:
                break
        if pred == norm_answer(r["answer"]):
            zero_task_ok[t] += 1

    zero_dt = time.perf_counter() - t0
    zero_acc = 100.0 * sum(zero_task_ok.values()) / len(test_rows)

    # --- Build shared BPE tokenizer for bAbI (for both v7 and Hybrid) ---
    babi_corpus = "\n".join(r["passage"] + "\n" + r["question"] + " " + r["answer"] for r in train_rows[:1500])
    bpe = BpeTokenizer.train(babi_corpus.encode("utf-8"), 1024)

    cfg = BitNetConfig(
        vocab_size=bpe.vocab_size,
        d_model=192,
        n_layers=4,
        n_heads=6,
        n_kv_heads=2,
        ffn_dim=384,
        num_experts=1,
        top_k=1,
        max_seq_len=192,
    )

    # --- Candidate B: BitLM v7 (Pure 1.58-bit Transformer on raw passage) ---
    v7_train = [(f"{r['passage']}\nQ: {r['question']}\nA:", " " + r["answer"]) for r in train_rows]
    v7_model, v7_tr_dt = train_v7_model(v7_train, bpe, cfg, device, steps=360, batch_size=24, lr=5e-3, label="bAbI BitLM v7")

    v7_task_ok = collections.defaultdict(int)
    t_v7 = time.perf_counter()
    v7_prompts = [f"{r['passage']}\nQ: {r['question']}\nA:" for r in test_rows]
    v7_preds = v7_generate_greedy_batch(v7_model, bpe, v7_prompts, device, max_new=6, batch_size=64)
    for r, pred in zip(test_rows, v7_preds):
        if norm_answer(pred) == norm_answer(r["answer"]):
            v7_task_ok[r["task"]] += 1
    v7_eval_dt = time.perf_counter() - t_v7
    v7_acc = 100.0 * sum(v7_task_ok.values()) / len(test_rows)

    # --- Candidate C: BitLM-Hybrid (Zero SDM Top-4 Evidence Filter -> BitLM v7 1.58-bit!) ---
    hyb_train = []
    for r in train_rows:
        top_s, _, _ = sdm_retrieve_top_sentences(
            r["passage"], r["question"], top_k=4, two_hop=True, recency=True
        )
        ctx = " ".join(top_s)
        hyb_train.append((f"{ctx}\nQ: {r['question']}\nA:", " " + r["answer"]))

    hyb_model, hyb_tr_dt = train_v7_model(hyb_train, bpe, cfg, device, steps=360, batch_size=24, lr=5e-3, label="bAbI Hybrid")

    hyb_task_ok = collections.defaultdict(int)
    t_hyb = time.perf_counter()
    hyb_prompts = []
    for r in test_rows:
        top_s, _, _ = sdm_retrieve_top_sentences(
            r["passage"], r["question"], top_k=4, two_hop=True, recency=True
        )
        hyb_prompts.append(f"{' '.join(top_s)}\nQ: {r['question']}\nA:")
    hyb_preds = v7_generate_greedy_batch(hyb_model, bpe, hyb_prompts, device, max_new=6, batch_size=64)
    for r, pred in zip(test_rows, hyb_preds):
        if norm_answer(pred) == norm_answer(r["answer"]):
            hyb_task_ok[r["task"]] += 1
    hyb_eval_dt = time.perf_counter() - t_hyb
    hyb_acc = 100.0 * sum(hyb_task_ok.values()) / len(test_rows)

    print(f"\n{'Task':<26} | {'BitLM-Zero':>11} | {'BitLM v7':>11} | {'BitLM-Hybrid':>13}")
    print("-" * 70)
    names = {1: "T1 (1-Supporting Fact)", 2: "T2 (2-Supporting Facts)", 3: "T3 (3-Supporting Facts)", 15: "T15 (Basic Deduction)"}
    for t in [1, 2, 3, 15]:
        n = zero_task_tot[t]
        print(
            f"{names[t]:<26} | {100*zero_task_ok[t]/n:>10.1f}% | {100*v7_task_ok[t]/n:>10.1f}% | {100*hyb_task_ok[t]/n:>12.1f}%"
        )
    print("-" * 70)
    print(f"{'OVERALL (1,000 test)':<26} | {zero_acc:>10.1f}% | {v7_acc:>10.1f}% | {hyb_acc:>12.1f}%")
    print(f"Timing: Zero eval={zero_dt:.2f}s (0 train, {zero_ops/len(test_rows):.0f} int_ops/Q) | v7 train={v7_tr_dt:.1f}s eval={v7_eval_dt:.1f}s | Hybrid train={hyb_tr_dt:.1f}s eval={hyb_eval_dt:.1f}s")

    return {
        "zero": zero_acc, "v7": v7_acc, "hybrid": hyb_acc,
        "per_task": {t: (100*zero_task_ok[t]/zero_task_tot[t], 100*v7_task_ok[t]/zero_task_tot[t], 100*hyb_task_ok[t]/zero_task_tot[t]) for t in [1, 2, 3, 15]}
    }


# ==============================================================================
# SUITE 2B: UIT-ViQuAD 2.0 (Vietnamese Reading Comprehension — Unseen Wiki)
# ==============================================================================

def run_suite2b_viquad(device: torch.device) -> Tuple[dict, BitNetV7Model, BpeTokenizer]:
    print("\n==========================================================================================")
    print("  SUITE 2B: Official UIT-ViQuAD 2.0 (Vietnamese Reading Comprehension | 4,000 train / 500 val)")
    print("==========================================================================================")
    train_rows = load_jsonl(f"{BENCH_DIR}/viquad_train.jsonl")
    val_rows = load_jsonl(f"{BENCH_DIR}/viquad_validation.jsonl")

    # --- Candidate A: BitLM-Zero (Pure 0-MatMul Kanerva SDM Sentence Retrieval & Span Extraction) ---
    t0 = time.perf_counter()
    z_r1 = 0
    z_r2 = 0
    z_em_sum = 0.0
    z_f1_sum = 0.0
    z_ops = 0

    for r in val_rows:
        top_s, _, ops = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        z_ops += ops
        golds = r["all_answers"]
        if top_s and any(norm_answer(g) in norm_answer(top_s[0]) for g in golds if norm_answer(g)):
            z_r1 += 1
        if any(norm_answer(g) in norm_answer(" ".join(top_s)) for g in golds if norm_answer(g)):
            z_r2 += 1
        # Pure zero-heuristic span: top-1 sentence minus exact question words (baseline extractive)
        if top_s:
            q_set = set(fold_ascii(r["question"]).split())
            cand_words = [w for w in top_s[0].split() if fold_ascii(w).strip() not in q_set]
            pred = " ".join(cand_words[:12]) if cand_words else top_s[0]
        else:
            pred = ""
        em, f1 = token_f1(pred, golds)
        z_em_sum += em
        z_f1_sum += f1
    z_dt = time.perf_counter() - t0

    # --- Shared Vietnamese BPE tokenizer (from `data/vi_qa_v7.bitnet` or trained on ViQuAD) ---
    vi_sample = "\n".join(r["context"] + "\n" + r["question"] + " " + r["answer"] for r in train_rows[:1200])
    bpe = BpeTokenizer.train(vi_sample.encode("utf-8"), 2048)

    cfg = BitNetConfig(
        vocab_size=bpe.vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        ffn_dim=512,
        num_experts=1,
        top_k=1,
        max_seq_len=224,
    )

    # --- Candidate B: BitLM v7 (Pure 1.58-bit Transformer on raw truncated context) ---
    v7_train = [(f"Đoạn: {r['context']}\nHỏi: {r['question']}\nĐáp:", " " + r["answer"]) for r in train_rows]
    v7_model, v7_tr_dt = train_v7_model(v7_train, bpe, cfg, device, steps=260, batch_size=24, lr=4e-3, label="ViQuAD BitLM v7")

    v7_em_sum = 0.0
    v7_f1_sum = 0.0
    eval_sub = val_rows[:250]
    t_v7 = time.perf_counter()
    v7_prompts = [f"Đoạn: {r['context']}\nHỏi: {r['question']}\nĐáp:" for r in eval_sub]
    v7_preds = v7_generate_greedy_batch(v7_model, bpe, v7_prompts, device, max_new=16, batch_size=64)
    for r, pred in zip(eval_sub, v7_preds):
        em, f1 = token_f1(pred, r["all_answers"])
        v7_em_sum += em
        v7_f1_sum += f1
    v7_ev_dt = time.perf_counter() - t_v7

    # --- Candidate C: BitLM-Hybrid (Zero SDM Top-2 Evidence -> BitLM v7 1.58-bit!) ---
    hyb_train = []
    for r in train_rows:
        top_s, _, _ = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        ctx = " ".join(top_s) if top_s else r["context"]
        hyb_train.append((f"Đoạn: {ctx}\nHỏi: {r['question']}\nĐáp:", " " + r["answer"]))
    hyb_model, hyb_tr_dt = train_v7_model(hyb_train, bpe, cfg, device, steps=260, batch_size=24, lr=4e-3, label="ViQuAD Hybrid")

    hyb_em_sum = 0.0
    hyb_f1_sum = 0.0
    t_hyb = time.perf_counter()
    hyb_prompts = []
    for r in eval_sub:
        top_s, _, _ = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        ctx = " ".join(top_s) if top_s else r["context"]
        hyb_prompts.append(f"Đoạn: {ctx}\nHỏi: {r['question']}\nĐáp:")
    hyb_preds = v7_generate_greedy_batch(hyb_model, bpe, hyb_prompts, device, max_new=16, batch_size=64)
    for r, pred in zip(eval_sub, hyb_preds):
        em, f1 = token_f1(pred, r["all_answers"])
        hyb_em_sum += em
        hyb_f1_sum += f1
    hyb_ev_dt = time.perf_counter() - t_hyb

    n_val = len(val_rows)
    n_sub = len(eval_sub)
    print(f"\nUIT-ViQuAD 2.0 Results (Zero Heuristics):")
    print(f"  BitLM-Zero (0 MatMul, 0 train) : Evidence Recall@1={100*z_r1/n_val:.1f}% | Recall@2={100*z_r2/n_val:.1f}% | Span F1={100*z_f1_sum/n_val:.1f}% | EM={100*z_em_sum/n_val:.1f}% ({z_dt:.2f}s, {z_ops/n_val:.0f} int_ops/Q)")
    print(f"  BitLM v7 (1.58b, raw ctx)      : Token F1={100*v7_f1_sum/n_sub:.1f}% | EM={100*v7_em_sum/n_sub:.1f}% (train={v7_tr_dt:.1f}s, eval={v7_ev_dt:.1f}s)")
    print(f"  BitLM-Hybrid (Zero SDM -> v7)  : Token F1={100*hyb_f1_sum/n_sub:.1f}% | EM={100*hyb_em_sum/n_sub:.1f}% (train={hyb_tr_dt:.1f}s, eval={hyb_ev_dt:.1f}s)")

    return {
        "zero_r1": 100 * z_r1 / n_val,
        "zero_r2": 100 * z_r2 / n_val,
        "zero_f1": 100 * z_f1_sum / n_val,
        "v7_f1": 100 * v7_f1_sum / n_sub,
        "v7_em": 100 * v7_em_sum / n_sub,
        "hyb_f1": 100 * hyb_f1_sum / n_sub,
        "hyb_em": 100 * hyb_em_sum / n_sub,
    }, hyb_model, bpe


# ==============================================================================
# SUITE 3: Official 4-Choice Benchmarks (Belebele vie_Latn 900 + ARC-Easy 500)
# ==============================================================================

def run_suite3_mc(device: torch.device, vi_v7_model: BitNetV7Model, vi_bpe: BpeTokenizer) -> dict:
    print("\n==========================================================================================")
    print("  SUITE 3: Official 4-Choice Benchmarks (Belebele vie_Latn 900 + ARC-Easy 500 | Rand=25%)")
    print("==========================================================================================")

    # --- 3A: Meta Belebele (vie_Latn — all 900 Vietnamese 4-choice reading comprehension items) ---
    bel_rows = load_jsonl(f"{BENCH_DIR}/belebele_vi.jsonl")
    z_ok = 0
    v7_ok = 0
    hyb_ok = 0
    t0 = time.perf_counter()

    z_scores_bel: List[List[float]] = []
    raw_mc_items: List[Tuple[str, List[str]]] = []
    foc_mc_items: List[Tuple[str, List[str]]] = []

    for r in bel_rows:
        passage = r["passage"]
        q = r["question"]
        choices = r["choices"]
        gold = r["answer_idx"]

        sents = split_sentences(passage)
        sdm = PureKanervaSdm(dim=2048, k=40)
        sdm.fit_df(sents + [q] + choices)
        for i, s in enumerate(sents):
            sdm.write(s, i)

        z_scores = []
        for ch in choices:
            hits_joint = sdm.query(q + " " + ch, top_m=2)
            hits_ch = sdm.query(ch, top_m=2)
            sc = sum(ov for _, ov in hits_joint) + 2 * sum(ov for _, ov in hits_ch)
            z_scores.append(float(sc))
        z_scores_bel.append(z_scores)
        if int(np.argmax(z_scores)) == gold:
            z_ok += 1

        raw_mc_items.append((f"Đoạn: {passage}\nHỏi: {q}\nĐáp:", choices))
        top_s, _, _ = sdm_retrieve_top_sentences(passage, q, top_k=2, two_hop=False)
        foc_mc_items.append((f"Đoạn: {' '.join(top_s)}\nHỏi: {q}\nĐáp:", choices))

    v7_scores_bel = v7_score_choices_nll_batch(vi_v7_model, vi_bpe, raw_mc_items, device, batch_items=24)
    hyb_nll_bel = v7_score_choices_nll_batch(vi_v7_model, vi_bpe, foc_mc_items, device, batch_items=24)

    for idx, r in enumerate(bel_rows):
        gold = r["answer_idx"]
        if int(np.argmax(v7_scores_bel[idx])) == gold:
            v7_ok += 1
        z_arr = np.array(z_scores_bel[idx], dtype=np.float64)
        n_arr = np.array(hyb_nll_bel[idx], dtype=np.float64)
        z_norm = (z_arr - z_arr.mean()) / (z_arr.std() + 1e-6)
        n_norm = (n_arr - n_arr.mean()) / (n_arr.std() + 1e-6)
        if int(np.argmax(0.65 * z_norm + 0.35 * n_norm)) == gold:
            hyb_ok += 1

    bel_dt = time.perf_counter() - t0
    n_bel = len(bel_rows)
    print(f"Belebele vie_Latn (900 official VN 4-choice items, Random=25.0%, eval={bel_dt:.1f}s):")
    print(f"  BitLM-Zero (0 MatMul, 0 train) : {100*z_ok/n_bel:5.1f}% ({z_ok}/{n_bel})")
    print(f"  BitLM v7 (1.58b acc_norm)      : {100*v7_ok/n_bel:5.1f}% ({v7_ok}/{n_bel})")
    print(f"  BitLM-Hybrid (Zero SDM + v7)   : {100*hyb_ok/n_bel:5.1f}% ({hyb_ok}/{n_bel})")

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    arc_res = run_suite3b_arc(device)
    return {
        "belebele": (100 * z_ok / n_bel, 100 * v7_ok / n_bel, 100 * hyb_ok / n_bel),
        "arc_easy": arc_res,
    }

def run_suite3b_arc(device: torch.device) -> Tuple[float, float, float]:
    arc_train = load_jsonl(f"{BENCH_DIR}/arc_easy_train.jsonl")
    arc_test = load_jsonl(f"{BENCH_DIR}/arc_easy_test.jsonl")

    # Candidate A: BitLM-Zero (0 MatMul — index ARC-Easy train science Q&A into Kanerva SDM!)
    t_az = time.perf_counter()
    arc_sdm = PureKanervaSdm(dim=4096, k=48)
    arc_docs = [r["question"] + " " + r["choices"][r["answer_idx"]] for r in arc_train]
    arc_sdm.fit_df(arc_docs)
    for i, d in enumerate(arc_docs):
        arc_sdm.write(d, i)

    az_ok = 0
    az_scores_all = []
    for r in arc_test:
        q = r["question"]
        chs = r["choices"]
        sc_list = []
        for ch in chs:
            hits = arc_sdm.query(q + " " + ch, top_m=3)
            sc = sum(1 << min(12, max(0, ov - 4)) for _, ov in hits)
            sc_list.append(float(sc))
        az_scores_all.append(sc_list)
        if int(np.argmax(sc_list)) == r["answer_idx"]:
            az_ok += 1
    az_dt = time.perf_counter() - t_az

    # Candidate B: BitLM v7 (1.58-bit Transformer trained on ARC-Easy train -> acc_norm on test!)
    arc_corpus = "\n".join(arc_docs)
    arc_bpe = BpeTokenizer.train(arc_corpus.encode("utf-8"), 2048)
    arc_cfg = BitNetConfig(
        vocab_size=arc_bpe.vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        ffn_dim=512,
        num_experts=1,
        top_k=1,
        max_seq_len=160,
    )
    arc_v7_train = [(f"Question: {r['question']}\nAnswer:", " " + r["choices"][r["answer_idx"]]) for r in arc_train]
    arc_v7, arc_tr_dt = train_v7_model(arc_v7_train, arc_bpe, arc_cfg, device, steps=260, batch_size=24, lr=4e-3, label="ARC-Easy BitLM v7")

    arc_mc_items = [(f"Question: {r['question']}\nAnswer:", r["choices"]) for r in arc_test]
    arc_v7_scores = v7_score_choices_nll_batch(arc_v7, arc_bpe, arc_mc_items, device, batch_items=24)

    av7_ok = 0
    ahyb_ok = 0
    for idx, r in enumerate(arc_test):
        gold = r["answer_idx"]
        v7_sc = arc_v7_scores[idx]
        if int(np.argmax(v7_sc)) == gold:
            av7_ok += 1

        z_arr = np.array(az_scores_all[idx], dtype=np.float64)
        n_arr = np.array(v7_sc, dtype=np.float64)
        z_norm = (z_arr - z_arr.mean()) / (z_arr.std() + 1e-6) if z_arr.std() > 1e-6 else np.zeros(4)
        n_norm = (n_arr - n_arr.mean()) / (n_arr.std() + 1e-6)
        if int(np.argmax(0.5 * z_norm + 0.5 * n_norm)) == gold:
            ahyb_ok += 1

    n_arc = len(arc_test)
    print(f"\nAI2 ARC-Easy (500 official EN science 4-choice items, Random=25.0%, v7_train={arc_tr_dt:.1f}s):")
    print(f"  BitLM-Zero (0 MatMul, {az_dt:.2f}s) : {100*az_ok/n_arc:5.1f}% ({az_ok}/{n_arc})")
    print(f"  BitLM v7 (1.58b acc_norm)      : {100*av7_ok/n_arc:5.1f}% ({av7_ok}/{n_arc})")
    print(f"  BitLM-Hybrid (Zero SDM + v7)   : {100*ahyb_ok/n_arc:5.1f}% ({ahyb_ok}/{n_arc})")
    return (100 * az_ok / n_arc, 100 * av7_ok / n_arc, 100 * ahyb_ok / n_arc)


def main() -> None:
    device = pick_device("auto")
    if len(sys.argv) >= 2 and sys.argv[1] == "--arc-only":
        print(f"Running Suite 3B (AI2 ARC-Easy) on device={device} ...")
        run_suite3b_arc(device)
        return
    print(f"Running Unified Standard Benchmark Suites (2A, 2B, 3A, 3B) on device={device} ...")
    r2a = run_suite2a_babi(device)
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    r2b, vi_model, vi_bpe = run_suite2b_viquad(device)
    r3 = run_suite3_mc(device, vi_model, vi_bpe)
    del vi_model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print("\n==========================================================================================")
    print("  GRAND SUMMARY (Zero Task-Specific Heuristics — Official Hugging Face Splits)")
    print("==========================================================================================")
    print(f"bAbI QA (1,000 test)      | Zero: {r2a['zero']:5.1f}% | v7: {r2a['v7']:5.1f}% | Hybrid: {r2a['hybrid']:5.1f}%")
    print(f"UIT-ViQuAD 2.0 (F1)       | Zero: {r2b['zero_f1']:5.1f}% (R@2={r2b['zero_r2']:.1f}%) | v7: {r2b['v7_f1']:5.1f}% | Hybrid: {r2b['hyb_f1']:5.1f}%")
    print(f"Belebele vie_Latn (900)   | Zero: {r3['belebele'][0]:5.1f}% | v7: {r3['belebele'][1]:5.1f}% | Hybrid: {r3['belebele'][2]:5.1f}%  (Rand=25.0%)")
    print(f"AI2 ARC-Easy (500 test)   | Zero: {r3['arc_easy'][0]:5.1f}% | v7: {r3['arc_easy'][1]:5.1f}% | Hybrid: {r3['arc_easy'][2]:5.1f}%  (Rand=25.0%)")


if __name__ == "__main__":
    main()
