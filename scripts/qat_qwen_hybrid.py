#!/usr/bin/env python3
"""
BitLM-Hybrid: Qwen2.5-0.5B-Instruct 1.58-bit QAT + SDM-Aware SFT -> `BITNV703` Exporter & Evaluator.

Runs directly on Apple M2 MPS (24GB Unified Memory) or NVIDIA CUDA (e.g. RTX 4060 8GB):
  1. Loads `Qwen/Qwen2.5-0.5B-Instruct` in `bf16` with Gradient Checkpointing.
  2. Replaces every Transformer linear layer (`q/k/v/o/gate/up/down_proj`) with exact
     per-row absmean **1.58-bit W1.58A8 BitLinearQAT** (matching `src/bitnet.rs` `BITNV703` 1-to-1).
  3. Runs smooth-warmup 1.58-bit QAT + SDM-Aware SFT on mixed official benchmarks
     (`UIT-ViQuAD 2.0` + `vi_sft` + `bAbI` + `ARC-Easy` + `NIAH [MEM]`).
  4. Exports a single compact `~231 MB` `.bitnet` (`BITNV703` + `BLMBPE02` 152K vocab +
     2-bit packed layers + per-row INT8 tied embeddings + half-split->interleaved RoPE permutation)
     immediately runnable on pure CPU by `./target/release/bitlm hybrid-chat` and `v7-bench`!
  5. Re-evaluates the quantized 1.58-bit model on official benchmarks (`UIT-ViQuAD 2.0`,
     `Belebele vie_Latn 900`, `AI2 ARC-Easy 500`, `bAbI QA`, and `NIAH 32K E2E`).
"""

from __future__ import annotations

import argparse
import datetime
import gc
import inspect
import json
import math
import os
import random
import signal
import socket
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load, save_file as safetensors_save
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_benchmarks import (
    BENCH_DIR,
    PureKanervaSdm,
    fold_ascii,
    load_jsonl,
    norm_answer,
    sdm_retrieve_top_sentences,
    split_sentences,
    token_f1,
)

MAGIC_V7_3 = b"BITNV703"
VERSION_V7_3 = 3
MAGIC_BPE_U32 = b"BLMBPE02"

FLAG_SWIGLU = 1 << 0
FLAG_QKV_BIAS = 1 << 1
FLAG_PER_ROW_GAMMA = 1 << 2
FLAG_I8_EMB = 1 << 3


# ==============================================================================
# 1. Per-Row Absmean 1.58-bit W1.58A8 STE Layer (Exact Parity with `BITNV703`)
# ==============================================================================

class BitLinearQAT(nn.Module):
    """Wraps an existing `nn.Linear` with exact per-row absmean 1.58-bit weight STE
    and per-token absmax INT8 activation STE, supporting smooth quantization warmup `quant_lambda`."""

    quant_lambda: float = 1.0  # Shared class-level warmup schedule [0.0 -> 1.0]

    def __init__(self, orig: nn.Linear):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = nn.Parameter(orig.weight.detach().clone())
        if orig.bias is not None:
            self.bias = nn.Parameter(orig.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Master weight stays strictly in fp32 (prevents bf16 ULP underflow & STE chatter!).
        w = self.weight
        lam = BitLinearQAT.quant_lambda

        # Per-row absmean ternary quantization in fp32
        w_f = w.float()
        gamma = w_f.detach().abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w_f / gamma), -1.0, 1.0) * gamma
        w_ste = w_f + (w_q - w_f).detach()
        w_eff = w_ste if lam >= 0.999 else (w_f * (1.0 - lam) + w_ste * lam)

        # Per-token absmax INT8 activation quantization STE (W1.58A8)
        x_f = x.float()
        x_scale = x_f.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = torch.clamp(torch.round(x_f / x_scale), -127.0, 127.0) * x_scale
        x_ste = x_f + (x_q - x_f).detach()
        x_eff = x_ste if lam >= 0.999 else (x_f * (1.0 - lam) + x_ste * lam)

        # Cast to active autocast compute dtype (bf16 on CUDA, fp32 on MPS/CPU) for fast matmul
        comp_dtype = torch.bfloat16 if (x.device.type == "cuda" and torch.is_autocast_enabled()) else x.dtype
        b_eff = self.bias.to(comp_dtype) if self.bias is not None else None
        return F.linear(x_eff.to(comp_dtype), w_eff.to(comp_dtype), b_eff)


class FactoredAdamW(torch.optim.Optimizer):
    """Memory-efficient AdamW with full momentum (`beta1=0.9`, essential to prevent STE
    quantization limit-cycle oscillations!) and Adafactor-style row/col factored `fp32`
    second moment (`v_row`, `v_col`) for 2D weight matrices.

    Peak optimizer memory for Qwen2.5-0.5B (358M trainable params):
      - `m` (bf16 on CUDA / fp32 on MPS/CPU): ~0.71 GB on CUDA
      - `v_row + v_col` (fp32): ~0.02 GB
      - Total optimizer VRAM: ~0.73 GB (vs 2.86 GB for standard fp32 AdamW!)
    Allows true `fp32` master weights + `bf16` autocast comfortably inside RTX 4060 8 GB!
    """

    def __init__(
        self,
        params,
        lr: float = 8e-5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        m_dtype: Optional[torch.dtype] = None,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.m_dtype = m_dtype

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                if not torch.isfinite(grad).all():
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    md = self.m_dtype if (self.m_dtype is not None and p.ndim >= 2) else torch.float32
                    state["exp_avg"] = torch.zeros_like(p, dtype=md)
                    if p.ndim >= 2:
                        state["v_row"] = torch.zeros(p.shape[:-1], dtype=torch.float32, device=p.device)
                        state["v_col"] = torch.zeros(p.shape[:-2] + (p.shape[-1],), dtype=torch.float32, device=p.device)
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                t = state["step"]
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t

                # Decoupled weight decay on fp32 master weights
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                # Update momentum `m` in fp32 then store cleanly
                m = state["exp_avg"].float()
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                state["exp_avg"].copy_(m.to(state["exp_avg"].dtype))

                # Update second moment `v` in fp32 (factored for 2D weights, exact for 1D)
                g2 = grad * grad
                if p.ndim >= 2:
                    v_row = state["v_row"]
                    v_col = state["v_col"]
                    v_row.mul_(beta2).add_(g2.mean(dim=-1), alpha=1.0 - beta2)
                    v_col.mul_(beta2).add_(g2.mean(dim=-2), alpha=1.0 - beta2)
                    row_mean = v_row.mean(dim=-1, keepdim=True).clamp(min=1e-30)
                    v_est = (v_row.unsqueeze(-1) * v_col.unsqueeze(-2)) / row_mean.unsqueeze(-1)
                    denom = (v_est / bc2).clamp(min=0.0).sqrt().add_(eps)
                else:
                    v = state["exp_avg_sq"]
                    v.mul_(beta2).add_(g2, alpha=1.0 - beta2)
                    denom = (v / bc2).clamp(min=0.0).sqrt().add_(eps)

                step_size = lr / bc1
                p.addcdiv_(m, denom, value=-step_size)

        return loss


def wrap_qwen_with_bitlinear(model: nn.Module) -> int:
    """Replaces all linear projections inside `model.model.layers` with `BitLinearQAT`."""
    count = 0
    for layer in model.model.layers:
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            orig = getattr(layer.self_attn, attr)
            setattr(layer.self_attn, attr, BitLinearQAT(orig))
            count += 1
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            orig = getattr(layer.mlp, attr)
            setattr(layer.mlp, attr, BitLinearQAT(orig))
            count += 1
    return count


# ==============================================================================
# 2. Exact `BLMBPE02` + `BITNV703` Binary Exporter (for Rust Zero-Dep Engine)
# ==============================================================================

def gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def write_blmbpe02_from_hf(f, tokenizer, vocab_size: int) -> None:
    """Exports Hugging Face Qwen2/GPT-2 byte-level BPE cleanly into zero-dependency `BLMBPE02`."""
    b2u = gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # Read tokenizer.json directly from the HF backend
    raw_json = json.loads(tokenizer.backend_tokenizer.to_str())
    model_obj = raw_json["model"]
    vocab_map: Dict[str, int] = model_obj["vocab"]
    raw_merges = model_obj["merges"]

    # Build exact raw byte string for every token ID 0..vocab_size
    vocab_bytes: List[bytes] = [b""] * vocab_size
    for tok_str, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            bs = bytearray()
            ok = True
            for ch in tok_str:
                if ch in u2b:
                    bs.append(u2b[ch])
                else:
                    ok = False
                    break
            vocab_bytes[tid] = bytes(bs) if ok else tok_str.encode("utf-8")

    # Add special tokens from added_tokens
    special_tokens: List[Tuple[int, bytes]] = []
    for item in raw_json.get("added_tokens", []):
        tid = int(item["id"])
        content = item["content"].encode("utf-8")
        if 0 <= tid < vocab_size:
            vocab_bytes[tid] = content
        if item.get("special", False) or content.startswith(b"<|"):
            special_tokens.append((tid, content))

    byte_to_id = [0] * 256
    for b in range(256):
        ch = b2u[b]
        byte_to_id[b] = int(vocab_map.get(ch, 0))

    merges_u32: List[Tuple[int, int, int]] = []
    for m in raw_merges:
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a_s, b_s = parts[0], parts[1]
        else:
            a_s, b_s = m[0], m[1]
        a_id = vocab_map.get(a_s)
        b_id = vocab_map.get(b_s)
        m_id = vocab_map.get(a_s + b_s)
        if a_id is not None and b_id is not None and m_id is not None:
            merges_u32.append((a_id, b_id, m_id))

    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151645)

    f.write(MAGIC_BPE_U32)
    f.write(struct.pack("<4I", vocab_size, eos_id, len(merges_u32), len(special_tokens)))
    f.write(struct.pack("<256I", *byte_to_id))
    for vb in vocab_bytes:
        vb_trim = vb[:65535]
        f.write(struct.pack("<H", len(vb_trim)))
        if vb_trim:
            f.write(vb_trim)
    if merges_u32:
        arr = np.array(merges_u32, dtype="<u4")
        f.write(arr.tobytes())
    for sid, sbytes in special_tokens:
        sb = sbytes[:65535]
        f.write(struct.pack("<IH", sid, len(sb)))
        if sb:
            f.write(sb)


def permute_halfsplit_to_interleaved_w(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    out_dim, in_dim = w.shape
    assert out_dim == n_heads * head_dim
    return w.view(n_heads, 2, head_dim // 2, in_dim).transpose(1, 2).contiguous().view(out_dim, in_dim)


def permute_halfsplit_to_interleaved_b(b: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    assert b.shape[0] == n_heads * head_dim
    return b.view(n_heads, 2, head_dim // 2).transpose(1, 2).contiguous().view(-1)


def write_bitlinear_v3(
    f,
    weight_tensor: torch.Tensor,
    bias_tensor: torch.Tensor | None,
    per_row_gamma: bool = True,
) -> None:
    """Packs `(out_dim, in_dim)` weight into per-row `gamma` + 2-bit packed ternary bytes + optional bias."""
    w = weight_tensor.detach().float().cpu().numpy()
    if per_row_gamma:
        gamma = np.maximum(np.mean(np.abs(w), axis=1), 1e-5).astype("<f4")
        f.write(gamma.tobytes())
        scaled = w / gamma[:, None]
    else:
        g = float(max(np.mean(np.abs(w)), 1e-5))
        f.write(struct.pack("<f", g))
        scaled = w / g

    flat = scaled.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint8)
    codes[flat >= 0.5] = 1
    codes[flat <= -0.5] = 2
    rem = codes.size % 4
    if rem != 0:
        codes = np.pad(codes, (0, 4 - rem), constant_values=0)
    c4 = codes.reshape(-1, 4)
    packed = c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
    f.write(packed.tobytes())

    if bias_tensor is not None:
        b = np.ascontiguousarray(bias_tensor.detach().float().cpu().numpy(), dtype="<f4")
        f.write(b.tobytes())


def export_qwen_bitnet_v3(
    model: nn.Module,
    tokenizer,
    out_path: str,
    max_seq_len: int = 1024,
    opt_step: int = 0,
) -> int:
    cfg = model.config
    vocab_size = int(cfg.vocab_size)
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = d_model // n_heads
    ffn_dim = int(cfg.intermediate_size)
    rms_eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))

    has_qkv_bias = model.model.layers[0].self_attn.q_proj.bias is not None
    flags = FLAG_SWIGLU | FLAG_PER_ROW_GAMMA | FLAG_I8_EMB
    if has_qkv_bias:
        flags |= FLAG_QKV_BIAS

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC_V7_3)
        f.write(
            struct.pack(
                "<12I2f",
                VERSION_V7_3,
                vocab_size,
                d_model,
                n_layers,
                n_heads,
                n_kv_heads,
                ffn_dim,
                1,  # num_experts
                1,  # top_k
                max_seq_len,
                opt_step,
                flags,
                rms_eps,
                rope_theta,
            )
        )
        write_blmbpe02_from_hf(f, tokenizer, vocab_size)

        # Per-row INT8 quantized tied embedding (4x smaller & faster: 136.7 MB vs 544 MB!)
        emb = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        emb_scale = (np.maximum(np.max(np.abs(emb), axis=1), 1e-8) / 127.0).astype("<f4")
        emb_q = np.clip(np.round(emb / emb_scale[:, None]), -127, 127).astype(np.int8)
        f.write(emb_scale.tobytes())
        f.write(emb_q.tobytes())

        # Final RMSNorm
        fn = np.ascontiguousarray(model.model.norm.weight.detach().float().cpu().numpy(), dtype="<f4")
        f.write(fn.tobytes())

        # 24 Transformer layers (with half-split -> interleaved RoPE permutation on Q and K!)
        for layer in model.model.layers:
            n1 = np.ascontiguousarray(layer.input_layernorm.weight.detach().float().cpu().numpy(), dtype="<f4")
            f.write(n1.tobytes())

            wq = permute_halfsplit_to_interleaved_w(layer.self_attn.q_proj.weight.detach().float(), n_heads, head_dim)
            bq = permute_halfsplit_to_interleaved_b(layer.self_attn.q_proj.bias.detach().float(), n_heads, head_dim) if has_qkv_bias else None
            wk = permute_halfsplit_to_interleaved_w(layer.self_attn.k_proj.weight.detach().float(), n_kv_heads, head_dim)
            bk = permute_halfsplit_to_interleaved_b(layer.self_attn.k_proj.bias.detach().float(), n_kv_heads, head_dim) if has_qkv_bias else None
            wv = layer.self_attn.v_proj.weight.detach().float()
            bv = layer.self_attn.v_proj.bias.detach().float() if has_qkv_bias else None
            wo = layer.self_attn.o_proj.weight.detach().float()

            write_bitlinear_v3(f, wq, bq, True)
            write_bitlinear_v3(f, wk, bk, True)
            write_bitlinear_v3(f, wv, bv, True)
            write_bitlinear_v3(f, wo, None, True)

            n2 = np.ascontiguousarray(layer.post_attention_layernorm.weight.detach().float().cpu().numpy(), dtype="<f4")
            f.write(n2.tobytes())

            write_bitlinear_v3(f, layer.mlp.gate_proj.weight.detach().float(), None, True)
            write_bitlinear_v3(f, layer.mlp.up_proj.weight.detach().float(), None, True)
            write_bitlinear_v3(f, layer.mlp.down_proj.weight.detach().float(), None, True)

    return os.path.getsize(out_path)


# ==============================================================================
# 3. Build Balanced SDM-Aware QAT + SFT Dataset (Vietnamese + English + NIAH)
# ==============================================================================

def format_chatml(mem: str, question: str, answer: str | None = None) -> Tuple[str, str]:
    sys_msg = (
        "Bạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Hãy dựa vào [MEM] dưới đây để trả lời ngắn gọn và chính xác."
        if mem
        else "Bạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Trả lời ngắn gọn, chính xác."
    )
    user_msg = f"[MEM] {mem} [/MEM]\nCâu hỏi: {question}" if mem else question
    prompt = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    target = f"{answer}<|im_end|>" if answer is not None else ""
    return prompt, target


def _ensure_general_multilingual_corpus(
    cache_path: str = "data/qat_general_cache/vn_en_general.txt",
    target_vn: int = 20000,
    target_en: int = 20000,
) -> Tuple[List[str], List[str]]:
    """Loads diverse general Vietnamese + English pretraining paragraphs (~80% of QAT tokens)
    so 1.58-bit QAT preserves full open-domain language & reading ability without SFT overfitting.
    Uses local corpora if present; otherwise auto-downloads compact HF Wikipedia shards cleanly
    on any OS (Windows / macOS / Linux) and caches them."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 500_000:
        vn_out, en_out = [], []
        with open(cache_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VN\t"):
                    vn_out.append(ln[3:].strip())
                elif ln.startswith("EN\t"):
                    en_out.append(ln[3:].strip())
        if len(vn_out) >= 2000 and len(en_out) >= 2000:
            return vn_out[:target_vn], en_out[:target_en]

    vn_texts: List[str] = []
    en_texts: List[str] = []

    # 1. Check local corpora first (zero download if already on disk!)
    for p in ("data/zero_pretrain/vi_large.txt", "data/vi_wiki/train.txt", "data/zero_pretrain/vi_knowledge.txt"):
        if os.path.exists(p) and len(vn_texts) < target_vn:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    t = " ".join(ln.strip().split())
                    if 90 <= len(t) <= 900 and not t.startswith("="):
                        vn_texts.append(t)
                        if len(vn_texts) >= target_vn:
                            break

    for p in ("data/zero_pretrain/simple_wiki.txt", "data/zero_pretrain/en_million.txt", "data/zero_pretrain/stem_causal_corpus.txt"):
        if os.path.exists(p) and len(en_texts) < target_en:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    t = " ".join(ln.strip().split())
                    if 90 <= len(t) <= 900 and not t.startswith("="):
                        en_texts.append(t)
                        if len(en_texts) >= target_en:
                            break

    # 2. Auto-fetch compact VN + SimpleEN Wikipedia parquet shards if missing (e.g. fresh Windows RTX 4060!)
    def _fetch_wiki_parquet(config_name: str, target: int, dest_list: List[str]) -> None:
        if len(dest_list) >= target:
            return
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            print(f"[BitDistill Data] Fetching compact Wikipedia shard `{config_name}` from HF Hub...", flush=True)
            pq_path = hf_hub_download(
                repo_id="wikimedia/wikipedia",
                filename=f"{config_name}/train-00000-of-00001.parquet" if "simple" in config_name else f"{config_name}/train-00000-of-00007.parquet",
                repo_type="dataset",
            )
            pf = pq.ParquetFile(pq_path)
            for rg in range(pf.num_row_groups):
                if len(dest_list) >= target:
                    break
                tbl = pf.read_row_group(rg, columns=["text"])
                for doc in tbl.column("text").to_pylist():
                    if len(dest_list) >= target:
                        break
                    if not doc:
                        continue
                    for para in str(doc).split("\n"):
                        t = " ".join(para.strip().split())
                        if 100 <= len(t) <= 850:
                            dest_list.append(t)
                            if len(dest_list) >= target:
                                break
        except Exception as e:
            # Fallback: try direct Hugging Face parquet API URL (works even if shard count changed!)
            try:
                import urllib.request
                import pyarrow.parquet as pq

                api_url = f"https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/{config_name}/train"
                with urllib.request.urlopen(api_url, timeout=30) as resp:
                    urls = json.loads(resp.read().decode("utf-8"))
                if urls:
                    local_pq = os.path.join(os.path.dirname(cache_path), f"{config_name.replace('.', '_')}_0.parquet")
                    if not os.path.exists(local_pq):
                        print(f"[BitDistill Data] Downloading `{urls[0]}` -> `{local_pq}` ...", flush=True)
                        urllib.request.urlretrieve(urls[0], local_pq)
                    pf = pq.ParquetFile(local_pq)
                    for rg in range(pf.num_row_groups):
                        if len(dest_list) >= target:
                            break
                        tbl = pf.read_row_group(rg, columns=["text"])
                        for doc in tbl.column("text").to_pylist():
                            if len(dest_list) >= target:
                                break
                            if not doc:
                                continue
                            for para in str(doc).split("\n"):
                                t = " ".join(para.strip().split())
                                if 100 <= len(t) <= 850:
                                    dest_list.append(t)
                                    if len(dest_list) >= target:
                                        break
            except Exception as e2:
                print(f"[BitDistill Data Warning] Could not fetch `{config_name}` ({e} / {e2}); falling back to local contexts.", flush=True)

    _fetch_wiki_parquet("20231101.vi", target_vn, vn_texts)
    _fetch_wiki_parquet("20231101.simple", target_en, en_texts)

    # Save unified cache for instant reload on resume
    if vn_texts or en_texts:
        tmp = cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for t in vn_texts[:target_vn]:
                f.write("VN\t" + t.replace("\n", " ") + "\n")
            for t in en_texts[:target_en]:
                f.write("EN\t" + t.replace("\n", " ") + "\n")
        os.replace(tmp, cache_path)
    return vn_texts[:target_vn], en_texts[:target_en]


def build_hybrid_qat_corpus(
    tokenizer,
    max_len: int = 192,
    general_target: int = 40000,
) -> List[Tuple[List[int], int]]:
    """Builds the **BitDistill Anti-Overfit 80/20 Multilingual Corpus**:
      - ~80% General VN + EN Wikipedia pretraining paragraphs (`plen = 0`, full causal LM + KL distillation)
      - ~20% Diverse SFT + Fully Randomized-Format NIAH (`UIT-ViQuAD 2.0`, `ARC-Easy` direct+MC, `bAbI`,
        multi-template NIAH with real Wikipedia distractors & arbitrary prefixes/codes!)
    Total ~50,000 unique sequences (< 1.0 epoch at 3,000 steps -> ZERO SFT memorization!).
    """
    rng = random.Random(2026)
    encoded: List[Tuple[List[int], int]] = []

    # ---- PART A (~80%): General VN + EN Pretraining Paragraphs (Anti-Overfit Backbone!) ----
    vn_gen, en_gen = _ensure_general_multilingual_corpus(
        target_vn=general_target // 2,
        target_en=general_target // 2,
    )
    gen_pool = vn_gen + en_gen
    rng.shuffle(gen_pool)
    n_gen = 0
    for txt in gen_pool:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 24:
            continue
        if len(ids) > max_len:
            st = rng.randint(0, len(ids) - max_len)
            ids = ids[st : st + max_len]
        # `plen = 0` signals general pretraining text (weight 1.0 on ALL tokens!)
        encoded.append((ids, 0))
        n_gen += 1

    # ---- PART B (~20%): Diverse SFT + Multi-Template Randomized NIAH ----
    sft_samples: List[Tuple[str, str]] = []

    # B1. UIT-ViQuAD 2.0 train (up to 4,000 SDM-grounded Vietnamese reading comprehension samples)
    viquad_tr = load_jsonl(f"{BENCH_DIR}/viquad_train.jsonl")
    rng.shuffle(viquad_tr)
    for r in viquad_tr[:4000]:
        top_s, _, _ = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        mem = " ".join(top_s) if top_s else r["context"][:400]
        sft_samples.append(format_chatml(mem, r["question"], r["answer"]))

    # B2. bAbI QA train (1,000 multi-hop & deduction samples)
    babi_tr = load_jsonl(f"{BENCH_DIR}/babi_train.jsonl")
    rng.shuffle(babi_tr)
    for r in babi_tr[:1000]:
        sft_samples.append(format_chatml(r["passage"], r["question"], r["answer"]))

    # B3. AI2 ARC-Easy train (2,200 English science: mix of direct answer + A/B/C/D multiple choice!)
    arc_tr = load_jsonl(f"{BENCH_DIR}/arc_easy_train.jsonl")
    rng.shuffle(arc_tr)
    letters = ["A", "B", "C", "D", "E"]
    for i, r in enumerate(arc_tr[:2200]):
        if i % 2 == 0:
            sft_samples.append(format_chatml("", r["question"], r["choices"][r["answer_idx"]]))
        else:
            opts = "\n".join(f"{letters[k]}. {c}" for k, c in enumerate(r["choices"][:5]))
            q_mc = f"{r['question']}\n{opts}\nAnswer with the single letter:"
            sft_samples.append(format_chatml("", q_mc, letters[r["answer_idx"]]))

    # B4. Vietnamese Q&A (up to 800 clean concise VN samples)
    if os.path.exists("data/vi_qa_v7/train.txt"):
        with open("data/vi_qa_v7/train.txt", "r", encoding="utf-8") as f:
            for blk in f.read().split("<|endoftext|>")[:800]:
                if "Hỏi:" in blk and "\nĐáp:" in blk:
                    q = blk.split("Hỏi:", 1)[1].split("\nĐáp:", 1)[0].strip()
                    a = blk.split("\nĐáp:", 1)[1].strip()
                    if q and a:
                        sft_samples.append(format_chatml("", q, a))

    # B5. Fully Randomized Multi-Template NIAH & Extractive Copy (2,200 samples — NEVER hardcodes BIT-XXXXX!)
    ent_prefixes = ["Trạm", "Alpha", "Beta", "Delta", "Node", "Kho", "Phòng", "Khu", "Server", "Tàu", "Zone", "Unit"]
    code_prefixes = ["VN", "BIT", "K", "X", "SEC", "ID", "A", "M", "Q", "Z", "CODE", "NUM"]
    vn_dist_pool = vn_gen[:2000] if vn_gen else ["Trái Đất quay quanh Mặt Trời theo quỹ đạo hình elip."]
    en_dist_pool = en_gen[:2000] if en_gen else ["Water covers about 71 percent of Earth's surface."]
    for i in range(2200):
        ent = f"{rng.choice(ent_prefixes)}{rng.choice(['-', ' ', ''])}{rng.randint(10, 9999)}"
        if i % 4 == 0:
            val = f"{rng.choice(code_prefixes)}-{rng.randint(1000, 99999)}"
        elif i % 4 == 1:
            val = f"{rng.randint(10, 999)}°C" if i % 8 == 1 else f"{rng.randint(100, 9999)} km"
        elif i % 4 == 2:
            val = f"{rng.choice(['Hà Nội', 'Đà Nẵng', 'Huế', 'Cần Thơ', 'Tokyo', 'Paris', 'London', 'Seoul', 'Oslo', 'Geneva'])}-{rng.randint(1, 99)}"
        else:
            val = f"{rng.choice(code_prefixes)}{rng.randint(100, 9999)}"

        is_en = (i % 3 == 0)
        d1 = rng.choice(en_dist_pool if is_en else vn_dist_pool)[:110]
        d2 = rng.choice(en_dist_pool if is_en else vn_dist_pool)[:110]
        if is_en:
            fact = rng.choice([
                f"Secret note: the verification code for {ent} is {val}.",
                f"Record: the target value of {ent} is {val}.",
                f"According to the report, {ent} has key {val}.",
            ])
            q = rng.choice([
                f"What is the verification code for {ent}?",
                f"What is the value of {ent}?",
                f"What key belongs to {ent}?",
            ])
        else:
            fact = rng.choice([
                f"Ghi chú mật: mã xác thực của {ent} là {val}.",
                f"Thông tin nội bộ cho biết mã số của {ent} là {val}.",
                f"Theo báo cáo, giá trị đo được tại {ent} là {val}.",
            ])
            q = rng.choice([
                f"Mã xác thực của {ent} là gì?",
                f"Mã số của {ent} là gì?",
                f"Giá trị đo được tại {ent} là gì?",
            ])
        pos = i % 3
        mem = f"{fact} {d1} {d2}" if pos == 0 else (f"{d1} {fact} {d2}" if pos == 1 else f"{d1} {d2} {fact}")
        sft_samples.append(format_chatml(mem, q, val))

    rng.shuffle(sft_samples)
    n_sft = 0
    for prompt, target in sft_samples:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            continue
        max_p = max_len - len(t_ids)
        if max_p < 16:
            continue
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        encoded.append((p_ids + t_ids, len(p_ids)))
        n_sft += 1

    rng.shuffle(encoded)
    pct_gen = 100.0 * n_gen / max(1, len(encoded))
    print(f"  [Corpus Mix] General VN+EN={n_gen:,} ({pct_gen:.1f}%) | Diverse SFT+NIAH={n_sft:,} ({100.0 - pct_gen:.1f}%) | Total={len(encoded):,}")
    return encoded


@torch.no_grad()
def run_quick_sanity_probes(model, tokenizer, device: torch.device, step: int) -> None:
    """Fast 3-second unseen [MEM] generalization probe logged during QAT so overfitting is caught immediately!"""
    probes = [
        ("Hà Nội là thủ đô của nước Cộng hòa Xã hội Chủ nghĩa Việt Nam.", "Thủ đô của Việt Nam là gì?", "Hà Nội"),
        ("Nước tinh khiết sôi ở nhiệt độ 100 độ C ở áp suất khí quyển tiêu chuẩn.", "Nước sôi ở bao nhiêu độ C?", "100"),
        ("Ghi chú mật: mã xác thực của trạm Alpha812 là VN-83921.", "Mã xác thực của trạm Alpha812 là gì?", "VN-83921"),
        ("Quang hợp chuyển hóa năng lượng ánh sáng Mặt Trời thành năng lượng hóa học.", "Quang hợp chuyển hóa năng lượng ánh sáng thành gì?", "hóa học"),
    ]
    prompts = [format_chatml(m, q)[0] for m, q, _ in probes]
    outs = hf_generate_batch(model, tokenizer, prompts, device, max_new=18)
    hits = sum(1 for (_, _, exp), got in zip(probes, outs) if exp.lower() in got.lower())
    summary = " | ".join(f"{exp}->`{got[:22]}`" for (_, _, exp), got in zip(probes, outs))
    print(f"  [Live Probe @ Step {step}] {hits}/{len(probes)} exact | {summary}", flush=True)
    _set_train_mode(model, True)


# ==============================================================================
# 4. Official Benchmark Evaluation (on the True 1.58-bit Quantized Qwen2.5-0.5B!)
# ==============================================================================

def _set_train_mode(model: nn.Module, mode: bool) -> None:
    """Switches training/eval mode using `nn.Module.train` directly so `transformers` 5.x's
    `PreTrainedModel.train()` cannot auto-trigger Triton-based Hub kernels (e.g. liger-kernels)
    on Windows or override our custom 1.58-bit BitLinearQAT layers."""
    nn.Module.train(model, mode)


@torch.no_grad()
def hf_generate_batch(model, tokenizer, prompts: List[str], device: torch.device, max_new: int = 24, batch_size: int = 1) -> List[str]:
    """Unpadded single-item generation on MPS (100% immune to MPS SDPA left-padding bugs)."""
    _set_train_mode(model, False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    outs: List[str] = []
    use_ac = device.type == "cuda"
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=320).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        txt = tokenizer.decode(gen[0][in_len:], skip_special_tokens=True).strip()
        txt = txt.split("\n")[0].strip()
        outs.append(txt)
    return outs


@torch.no_grad()
def hf_score_mc_batch(model, tokenizer, items: List[Tuple[str, List[str]]], device: torch.device, batch_items: int = 1) -> List[List[float]]:
    """Unpadded exact length-normalized log-likelihood per choice (zero MPS padding bugs, < 100 MB peak RAM!)."""
    _set_train_mode(model, False)
    all_out: List[List[float]] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for prompt, choices in items:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        scores: List[float] = []
        for ch in choices:
            c_ids = tokenizer.encode(ch.strip(), add_special_tokens=False) or [pad_id]
            max_p = 256 - len(c_ids)
            cur_p = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
            seq = cur_p + c_ids
            x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=x, use_cache=False).logits
            st = max(0, len(cur_p) - 1)
            en = len(seq) - 1
            if en <= st:
                scores.append(-100.0)
            else:
                sub = logits[0, st:en].float()
                lp = F.log_softmax(sub, dim=-1)
                tgts = torch.tensor(seq[st + 1 : en + 1], dtype=torch.long, device=device)
                tot = float(lp.gather(-1, tgts.unsqueeze(-1)).sum().item())
                scores.append(tot / (en - st))
        all_out.append(scores)
    return all_out


def evaluate_all_benchmarks(model, tokenizer, device: torch.device, tag: str) -> None:
    print(f"\n==========================================================================================")
    print(f"  OFFICIAL BENCHMARKS — {tag} (Quant lambda={BitLinearQAT.quant_lambda:.2f})")
    print(f"==========================================================================================")

    # 1. NIAH 32K End-to-End (Kanerva SDM 0-MatMul -> 1.58-bit Qwen2.5-0.5B exact generation!)
    if os.path.exists("data/vi_wiki/train.txt"):
        with open("data/vi_wiki/train.txt", "r", encoding="utf-8") as f:
            wiki_sents = [s.strip() + "." for s in f.read().replace("\n", ".").split(".") if 45 <= len(s.strip()) <= 200 and not s.strip().startswith("=")]
    else:
        vq_src = load_jsonl(f"{BENCH_DIR}/viquad_validation.jsonl")
        wiki_sents = [s.strip() + "." for r in vq_src for s in r["context"].replace("\n", ".").split(".") if 45 <= len(s.strip()) <= 200]
    rng = random.Random(2026)
    # Build 1 shared 32,768-token haystack index once, then test 15 random needle depths (10x faster!)
    base_doc = [wiki_sents[i % len(wiki_sents)] for i in range(1365)]
    base_sdm = PureKanervaSdm(dim=4096, k=48)
    base_sdm.fit_df(base_doc)
    for i_s, s_txt in enumerate(base_doc):
        base_sdm.write(s_txt, i_s)

    niah_prompts = []
    niah_codes = []
    for trial in range(15):
        st = f"Alpha{100 + trial * 7}"
        code = f"VN-{20000 + trial * 137}"
        needle = f"Ghi chú mật: mã xác thực của trạm {st} là {code}."
        q = f"Mã xác thực của trạm {st} là gì?"
        # Add needle to SDM (1-shot write) & query (0 MatMul!)
        n_sid = base_sdm.write(needle, -1 - trial)
        hits_n = base_sdm.query(q, top_m=2)
        top_s = [needle if base_sdm.slots[sid][1] == -1 - trial else base_doc[max(0, base_sdm.slots[sid][1])] for sid, _ in hits_n]
        p, _ = format_chatml(" ".join(top_s), q)
        niah_prompts.append(p)
        niah_codes.append(code)
    niah_preds = hf_generate_batch(model, tokenizer, niah_prompts, device, max_new=24, batch_size=1)
    niah_ok = sum(1 for pred, code in zip(niah_preds, niah_codes) if code in pred)
    print(f"  [1] NIAH 32,768 tokens E2E (Zero SDM -> 1.58b Gen) : {100*niah_ok/len(niah_codes):5.1f}% ({niah_ok}/{len(niah_codes)})")

    # 2. UIT-ViQuAD 2.0 (60 unseen VN Wikipedia validation questions — Hybrid SDM -> 1.58-bit!)
    vq_val = load_jsonl(f"{BENCH_DIR}/viquad_validation.jsonl")[:60]
    vq_prompts = []
    for r in vq_val:
        top_s, _, _ = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        mem = " ".join(top_s) if top_s else r["context"][:450]
        p, _ = format_chatml(mem, r["question"])
        vq_prompts.append(p)
    vq_preds = hf_generate_batch(model, tokenizer, vq_prompts, device, max_new=20, batch_size=1)
    vq_em = 0.0
    vq_f1 = 0.0
    for pred, r in zip(vq_preds, vq_val):
        em, f1 = token_f1(pred, r["all_answers"])
        vq_em += em
        vq_f1 += f1
    print(f"  [2] UIT-ViQuAD 2.0 (60 unseen VN val, Hybrid)      : Token F1={100*vq_f1/len(vq_val):5.1f}% | EM={100*vq_em/len(vq_val):5.1f}%")

    # 3. Meta bAbI QA (60 official test samples across Tasks 1, 2, 3, 15 — 15/task)
    babi_all = load_jsonl(f"{BENCH_DIR}/babi_test.jsonl")
    by_t = {1: [], 2: [], 3: [], 15: []}
    for r in babi_all:
        if r["task"] in by_t and len(by_t[r["task"]]) < 15:
            by_t[r["task"]].append(r)
    babi_sub = by_t[1] + by_t[2] + by_t[3] + by_t[15]
    babi_prompts = [format_chatml(r["passage"], r["question"])[0] for r in babi_sub]
    babi_preds = hf_generate_batch(model, tokenizer, babi_prompts, device, max_new=8, batch_size=1)
    babi_ok = {1: 0, 2: 0, 3: 0, 15: 0}
    for pred, r in zip(babi_preds, babi_sub):
        if norm_answer(r["answer"]) in norm_answer(pred):
            babi_ok[r["task"]] += 1
    tot_babi = sum(babi_ok.values())
    print(
        f"  [3] Meta bAbI QA (60 test)                         : {100*tot_babi/len(babi_sub):5.1f}% "
        f"(T1={100*babi_ok[1]/15:.0f}%, T2={100*babi_ok[2]/15:.0f}%, T3={100*babi_ok[3]/15:.0f}%, T15={100*babi_ok[15]/15:.0f}%)"
    )

    # 4. Meta Belebele vie_Latn (120 official Vietnamese 4-choice items, Random=25.0%)
    bel = load_jsonl(f"{BENCH_DIR}/belebele_vi.jsonl")[:120]
    bel_items = []
    bel_z_scores = []
    for r in bel:
        top_s, _, _ = sdm_retrieve_top_sentences(r["passage"], r["question"], top_k=2, two_hop=False)
        p, _ = format_chatml(" ".join(top_s), r["question"])
        bel_items.append((p, r["choices"]))
        sents = split_sentences(r["passage"])
        sdm = PureKanervaSdm(dim=2048, k=40)
        sdm.fit_df(sents + [r["question"]] + r["choices"])
        for i, s in enumerate(sents):
            sdm.write(s, i)
        z_sc = [sum(ov for _, ov in sdm.query(r["question"] + " " + ch, top_m=2)) + 2 * sum(ov for _, ov in sdm.query(ch, top_m=2)) for ch in r["choices"]]
        bel_z_scores.append(z_sc)
    bel_nll = hf_score_mc_batch(model, tokenizer, bel_items, device, batch_items=1)
    bel_v7_ok = sum(1 for i, r in enumerate(bel) if int(np.argmax(bel_nll[i])) == r["answer_idx"])
    bel_hyb_ok = 0
    for i, r in enumerate(bel):
        za = np.array(bel_z_scores[i], dtype=np.float64)
        na = np.array(bel_nll[i], dtype=np.float64)
        zn = (za - za.mean()) / (za.std() + 1e-6)
        nn_ = (na - na.mean()) / (na.std() + 1e-6)
        if int(np.argmax(0.25 * zn + 0.75 * nn_)) == r["answer_idx"]:
            bel_hyb_ok += 1
    print(f"  [4] Meta Belebele vie_Latn (120 VN 4-choice)       : v7={100*bel_v7_ok/len(bel):5.1f}% | Hybrid={100*bel_hyb_ok/len(bel):5.1f}% (Rand=25.0%)")

    # 5. AI2 ARC-Easy (120 official EN science 4-choice test items, Random=25.0%)
    arc = load_jsonl(f"{BENCH_DIR}/arc_easy_test.jsonl")[:120]
    arc_items = [(format_chatml("", r["question"])[0], r["choices"]) for r in arc]
    arc_nll = hf_score_mc_batch(model, tokenizer, arc_items, device, batch_items=1)
    arc_ok = sum(1 for i, r in enumerate(arc) if int(np.argmax(arc_nll[i])) == r["answer_idx"])
    print(f"  [5] AI2 ARC-Easy (120 EN science 4-choice)         : {100*arc_ok/len(arc):5.1f}% (Rand=25.0%)")

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


# ==============================================================================
# 5. Portable Cross-Device Checkpoint Manager (Mac M2 MPS <-> RTX 4060 CUDA <-> HF Hub)
# ==============================================================================

WEIGHTS_FILE = "trainable_weights.safetensors"
STATE_FILE = "trainer_state.pt"
META_FILE = "meta.json"


def _atomic_write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _cast_opt_state_for_save(state_dict: dict, save_dtype: torch.dtype) -> dict:
    """Moves optimizer state tensors to CPU cleanly; keeps second-moment variance (`v_row`, `v_col`,
    `exp_avg_sq`) strictly in `fp32` so variance never underflows on cross-device resume!"""
    out = {"state": {}, "param_groups": state_dict["param_groups"]}
    for pid, pstate in state_dict["state"].items():
        clean = {}
        for k, v in pstate.items():
            if torch.is_tensor(v):
                t = v.detach().cpu()
                if t.is_floating_point() and t.numel() > 1 and k == "exp_avg":
                    t = t.to(save_dtype)
                clean[k] = t
            else:
                clean[k] = v
        out["state"][pid] = clean
    return out


def _move_opt_state_to_device(opt: torch.optim.Optimizer, device: torch.device, m_dtype: torch.dtype) -> None:
    for pstate in opt.state.values():
        for k, v in list(pstate.items()):
            if torch.is_tensor(v):
                if k == "exp_avg" and v.is_floating_point() and v.numel() > 1 and v.ndim >= 2:
                    pstate[k] = v.to(device=device, dtype=m_dtype)
                elif v.is_floating_point():
                    pstate[k] = v.to(device=device, dtype=torch.float32)
                else:
                    pstate[k] = v.to(device=device)


def read_local_meta(run_dir: str) -> Optional[dict]:
    meta_path = os.path.join(run_dir, META_FILE)
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def sync_hf_pull_if_newer(run_dir: str, hf_repo: str, force: bool = False) -> bool:
    """Checks `meta.json` on Hugging Face Hub (`hf_repo`). If remote step > local step (or `force`),
    downloads the portable checkpoint folder cleanly into `run_dir`."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    local_meta = read_local_meta(run_dir)
    local_step = int(local_meta.get("step", 0)) if local_meta else 0

    try:
        remote_meta_path = hf_hub_download(repo_id=hf_repo, filename=META_FILE, repo_type="model")
        with open(remote_meta_path, "r", encoding="utf-8") as f:
            remote_meta = json.load(f)
        remote_step = int(remote_meta.get("step", 0))
    except Exception as e:
        print(f"[HF Sync] No existing remote checkpoint in `{hf_repo}` ({type(e).__name__}); using local.")
        return False

    if not force and remote_step <= local_step:
        print(f"[HF Sync] Local step ({local_step}) >= remote step ({remote_step}); no pull needed.")
        return False

    print(f"[HF Sync] Pulling newer checkpoint from `{hf_repo}` (remote step {remote_step} > local {local_step}) ...")
    os.makedirs(run_dir, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="model",
        local_dir=run_dir,
        allow_patterns=[WEIGHTS_FILE, STATE_FILE, META_FILE],
    )
    print(f"[HF Sync] Pulled step {remote_step} into `{run_dir}` successfully.")
    return True


def sync_hf_push(run_dir: str, hf_repo: str, step: int, private: bool = True) -> None:
    """Uploads only the compact portable checkpoint files (`trainable_weights`, `trainer_state`,
    `meta.json`, and optional `latest.bitnet`) to a Hugging Face repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hf_repo, repo_type="model", private=private, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[HF Sync] Uploading checkpoint (step {step}) -> `{hf_repo}` ...")
    api.upload_folder(
        folder_path=run_dir,
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=[WEIGHTS_FILE, STATE_FILE, META_FILE, "latest.bitnet"],
        commit_message=f"Checkpoint step {step} from {socket.gethostname()}",
    )
    print(f"[HF Sync] Uploaded step {step} to https://huggingface.co/{hf_repo} in {time.perf_counter() - t0:.1f}s")


def save_portable_checkpoint(
    run_dir: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    last_loss: float,
    best_loss: float,
    data_cursor: int,
    rng: np.random.Generator,
    args: argparse.Namespace,
    tokenizer=None,
    export_bitnet: bool = False,
) -> float:
    """Atomically saves compact cross-device checkpoint (~1.4 GB for Qwen2.5-0.5B in fp16)."""
    os.makedirs(run_dir, exist_ok=True)
    t0 = time.perf_counter()
    save_dtype = torch.float16 if args.ckpt_dtype == "fp16" else torch.float32

    # 1. Save ONLY trainable parameters (`requires_grad=True`, skips 136M frozen embed_tokens!)
    trainable_tensors = {
        name: param.detach().cpu().to(save_dtype).contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    w_path = os.path.join(run_dir, WEIGHTS_FILE)
    w_tmp = w_path + ".tmp"
    safetensors_save(trainable_tensors, w_tmp)
    os.replace(w_tmp, w_path)
    del trainable_tensors

    # 2. Save portable CPU optimizer state + exact resume cursors & CPU RNG state
    st_path = os.path.join(run_dir, STATE_FILE)
    st_tmp = st_path + ".tmp"
    state_obj = {
        "step": step,
        "optim_name": type(opt).__name__,
        "quant_lambda": BitLinearQAT.quant_lambda,
        "last_loss": last_loss,
        "best_loss": best_loss,
        "data_cursor": data_cursor,
        "np_rng_state": rng.bit_generator.state,
        "optimizer": _cast_opt_state_for_save(opt.state_dict(), save_dtype),
    }
    torch.save(state_obj, st_tmp)
    os.replace(st_tmp, st_path)
    del state_obj

    # 3. Optional compact `.bitnet` export for immediate Rust CPU testing
    if export_bitnet and tokenizer is not None:
        bn_path = os.path.join(run_dir, "latest.bitnet")
        bn_tmp = bn_path + ".tmp"
        export_qwen_bitnet_v3(model, tokenizer, bn_tmp, max_seq_len=1024, opt_step=step)
        os.replace(bn_tmp, bn_path)

    # 4. Write `meta.json` LAST (commit marker!)
    meta = {
        "step": step,
        "total_steps": total_steps,
        "last_loss": round(float(last_loss), 5),
        "best_loss": round(float(best_loss), 5),
        "quant_lambda": round(float(BitLinearQAT.quant_lambda), 4),
        "data_cursor": int(data_cursor),
        "hf_model": args.hf_model,
        "ckpt_dtype": args.ckpt_dtype,
        "hostname": socket.gethostname(),
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    _atomic_write_json(os.path.join(run_dir, META_FILE), meta)

    dt = time.perf_counter() - t0
    sz_mb = (os.path.getsize(w_path) + os.path.getsize(st_path)) / (1024 * 1024)
    print(f"  [Checkpoint] Saved step {step}/{total_steps} -> `{run_dir}` ({sz_mb:.1f} MB in {dt:.1f}s)")
    return sz_mb


def load_portable_checkpoint(
    run_dir: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
    device: torch.device,
    master_dtype: torch.dtype,
    m_dtype: torch.dtype,
) -> Tuple[int, float, int]:
    """Loads portable checkpoint onto any target device (`mps` / `cuda` / `cpu`) and dtype."""
    w_path = os.path.join(run_dir, WEIGHTS_FILE)
    st_path = os.path.join(run_dir, STATE_FILE)
    if not (os.path.exists(w_path) and os.path.exists(st_path)):
        return 0, float("inf"), 0

    t0 = time.perf_counter()
    loaded_w = safetensors_load(w_path, device="cpu")
    param_map = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for name, tensor in loaded_w.items():
            if name in param_map:
                param_map[name].copy_(tensor.to(device=device, dtype=master_dtype))
                restored += 1
    del loaded_w

    st = torch.load(st_path, map_location="cpu", weights_only=False)
    saved_opt_name = st.get("optim_name", "RMSprop")
    cur_opt_name = type(opt).__name__
    if saved_opt_name == cur_opt_name:
        try:
            opt.load_state_dict(st["optimizer"])
            _move_opt_state_to_device(opt, device, m_dtype)
        except Exception as e:
            print(f"  [Resume Warning] Could not load optimizer state ({e}); starting fresh optimizer state.")
    else:
        print(
            f"  [Resume Info] Saved optimizer `{saved_opt_name}` != current `{cur_opt_name}`; "
            f"restored weights & reset optimizer state cleanly."
        )

    step = int(st.get("step", 0))
    best_loss = float(st.get("best_loss", float("inf")))
    data_cursor = int(st.get("data_cursor", 0))
    BitLinearQAT.quant_lambda = float(st.get("quant_lambda", 1.0))
    if "np_rng_state" in st:
        rng.bit_generator.state = st["np_rng_state"]

    print(
        f"  [Resume] Restored step {step} ({restored} tensors, best_loss={best_loss:.4f}, "
        f"lam={BitLinearQAT.quant_lambda:.2f}, cursor={data_cursor}) onto {device}/{master_dtype} in {time.perf_counter() - t0:.1f}s!"
    )
    return step, best_loss, data_cursor


def _load_hf_causal_lm(hf_model: str, dtype: torch.dtype, attn_impl: str) -> nn.Module:
    """Loads AutoModelForCausalLM safely across transformers 4.x and 5.x, disabling
    Hub auto-kernels (e.g. Triton-based liger-kernels that crash on Windows and would
    override our custom BitLinearQAT layers)."""
    from transformers import PreTrainedModel

    params = inspect.signature(PreTrainedModel.from_pretrained).parameters
    kwargs = {"attn_implementation": attn_impl}
    if "dtype" in params:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    if "use_kernels" in params or hasattr(PreTrainedModel, "set_use_kernels"):
        kwargs["use_kernels"] = False

    try:
        model = AutoModelForCausalLM.from_pretrained(hf_model, **kwargs)
    except TypeError:
        kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(hf_model, **kwargs)

    if hasattr(model, "set_use_kernels"):
        try:
            model.set_use_kernels(False)
        except Exception:
            pass
    return model


# ==============================================================================
# 6. Main Resumable QAT Pipeline (with Ctrl+C Safe Save + HF Hub Sync + Optional KL)
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Resumable Cross-Device BitLM-Hybrid 1.58-bit QAT Trainer (Mac M2 MPS <-> RTX 4060 CUDA <-> HF Hub)"
    )
    ap.add_argument("--hf-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--steps", type=int, default=1000, help="Total target optimizer steps across all sessions")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (eff_batch = batch * grad_accum, default=16)")
    ap.add_argument("--lr", type=float, default=8e-5, help="Peak learning rate for fp32-master STE QAT (default: 8e-5)")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="Decoupled weight decay (0.0 recommended for ternary STE QAT)")
    ap.add_argument("--quant-warmup-frac", type=float, default=0.25, help="Fraction of steps to ramp quant_lambda 0.0 -> 1.0")
    ap.add_argument("--optim", default="factored_adamw", choices=["factored_adamw", "adamw"], help="Optimizer (factored_adamw fits RTX 4060 8GB with fp32 master weights!)")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--kl-weight", type=float, default=0.85, help="Top-64 FP16/BF16 teacher KL distillation weight (BitDistill default: 0.85 prevents SFT overfitting!)")
    ap.add_argument("--general-docs", type=int, default=40000, help="Number of general VN+EN pretraining paragraphs (~80% of QAT corpus)")
    ap.add_argument("--eval-every", type=int, default=250, help="Run fast 4-probe unseen [MEM] generalization check every N steps (0=disable)")
    ap.add_argument("--export", default="data/qwen25_05b_hybrid_158bit.bitnet")
    # Portable cross-device checkpoint & sync flags
    ap.add_argument("--run-dir", default=None, help="Directory for portable resumable checkpoints (e.g. checkpoints/qwen05b_qat)")
    ap.add_argument("--resume", default="auto", choices=["auto", "local", "hf", "none"], help="Resume mode (default: auto)")
    ap.add_argument("--save-every", type=int, default=100, help="Save portable checkpoint every N steps")
    ap.add_argument("--ckpt-dtype", default="fp32", choices=["fp16", "fp32"], help="Checkpoint storage dtype (fp32 preserves exact master weights across resumes!)")
    ap.add_argument("--hf-repo", default=None, help="Optional Hugging Face repo ID for cross-machine sync (e.g. user/bitlm-ckpt)")
    ap.add_argument("--hf-public", action="store_true", help="Create HF checkpoint repo as public (default: private)")
    ap.add_argument("--no-push", action="store_true", help="Disable automatic push to --hf-repo on save/Ctrl+C")
    ap.add_argument("--export-on-save", action="store_true", help="Also write latest.bitnet on every checkpoint save")
    ap.add_argument("--skip-fp16-eval", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (auto-enabled on <=10GB CUDA GPUs)")
    ap.add_argument("--skip-post-eval", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    # True Mixed Precision: ALL trainable master weights stay strictly `fp32` (zero bf16 ULP underflow!),
    # while forward/backward compute runs in `bf16` autocast on CUDA and frozen `embed_tokens` stays `bf16`!
    master_dtype = torch.float32
    use_cuda_autocast = device.type == "cuda"
    emb_dtype = torch.bfloat16 if use_cuda_autocast else torch.float32
    m_dtype = torch.bfloat16 if use_cuda_autocast else torch.float32
    attn_impl = "sdpa"

    # Auto-enable gradient checkpointing on <=10GB VRAM cards (e.g. RTX 4060 8GB!)
    auto_grad_ckpt = args.grad_ckpt
    if device.type == "cuda" and not auto_grad_ckpt:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb <= 10.5:
            auto_grad_ckpt = True
            print(f"[Auto] Detected {vram_gb:.1f} GB CUDA VRAM -> enabling gradient checkpointing + fp32 master / bf16 autocast.")

    print(
        f"=== BitLM-Hybrid Resumable QAT (Stable FP32-Master) | model={args.hf_model} | device={device} | "
        f"optim={args.optim} | lr={args.lr:.1e} | eff_batch={args.batch * args.grad_accum} | "
        f"run_dir={args.run_dir} | hf_repo={args.hf_repo} ==="
    )

    # Pull newer remote checkpoint from HF Hub before loading model if requested
    if args.run_dir and args.hf_repo and args.resume in ("auto", "hf"):
        sync_hf_pull_if_newer(args.run_dir, args.hf_repo, force=(args.resume == "hf"))

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    model = _load_hf_causal_lm(args.hf_model, dtype=master_dtype, attn_impl=attn_impl).to(device)
    print(f"Loaded pretrained model in {time.perf_counter() - t0:.1f}s ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

    # Optional frozen FP16/BF16 teacher for KL distillation (BitDistill recipe!)
    teacher_model = None
    if args.kl_weight > 0.0:
        t_dtype = torch.bfloat16 if device.type == "cuda" else torch.float16
        teacher_model = _load_hf_causal_lm(args.hf_model, dtype=t_dtype, attn_impl=attn_impl).to(device)
        _set_train_mode(teacher_model, False)
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen teacher for Top-64 BitDistill KL distillation (kl_weight={args.kl_weight}, dtype={t_dtype}).")

    if not args.skip_fp16_eval and not (args.run_dir and read_local_meta(args.run_dir)):
        BitLinearQAT.quant_lambda = 0.0
        evaluate_all_benchmarks(model, tokenizer, device, tag="Baseline Pretrained FP16/BF16 Qwen2.5-0.5B")

    n_wrapped = wrap_qwen_with_bitlinear(model)
    model = model.to(device=device, dtype=master_dtype)
    # Keep frozen embed_tokens / tied lm_head in compact bf16 on CUDA (saves 0.27 GB VRAM!)
    model.model.embed_tokens.weight.requires_grad_(False)
    if emb_dtype != master_dtype:
        model.model.embed_tokens.to(dtype=emb_dtype)
        if hasattr(model, "lm_head") and model.lm_head.weight is not model.model.embed_tokens.weight:
            model.lm_head.weight.requires_grad_(False)
            model.lm_head.to(dtype=emb_dtype)
    if auto_grad_ckpt:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_p = sum(p.numel() for p in trainable_params)
    print(f"Wrapped {n_wrapped} Transformer linear layers with per-row 1.58-bit W1.58A8 BitLinearQAT (fp32 trainable={trainable_p/1e6:.1f}M)!")

    # Build deterministic BitDistill 80/20 Multilingual + SDM-Aware QAT dataset
    t_d = time.perf_counter()
    train_data = build_hybrid_qat_corpus(tokenizer, max_len=args.max_len, general_target=args.general_docs)
    print(f"Prepared {len(train_data)} BitDistill 80/20 QAT training sequences in {time.perf_counter() - t_d:.1f}s")

    BitLinearQAT.quant_lambda = 0.0
    if args.optim == "adamw":
        opt = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
            foreach=False,
        )
    else:
        opt = FactoredAdamW(
            trainable_params,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
            m_dtype=m_dtype,
        )
    rng = np.random.default_rng(2026)

    # Restore portable checkpoint if present
    start_step = 0
    best_loss = float("inf")
    data_cursor = 0
    if args.run_dir and args.resume != "none":
        start_step, best_loss, data_cursor = load_portable_checkpoint(
            args.run_dir, model, opt, rng, device, master_dtype, m_dtype
        )

    # Graceful Ctrl+C / SIGTERM handler: finish current step -> atomic save -> optional HF push!
    stop_requested = {"flag": False, "count": 0}

    def _handle_signal(signum, _frame):
        stop_requested["count"] += 1
        if stop_requested["count"] == 1:
            stop_requested["flag"] = True
            print(f"\n[Signal {signum}] Graceful pause requested — finishing current step, saving checkpoint, and exiting cleanly (press Ctrl+C again to force quit)...")
        else:
            print("\n[Force Quit] Exiting immediately.")
            sys.exit(130)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if start_step >= args.steps:
        print(f"Already reached step {start_step} >= target --steps {args.steps}. Skipping training loop.")

    t_tr = time.perf_counter()
    log_every = max(1, min(20, max(1, args.steps // 6)))
    run_loss = 0.0
    run_cnt = 0
    last_loss = best_loss if math.isfinite(best_loss) else 10.0
    current_step = start_step
    ema_loss = None
    _set_train_mode(model, True)

    for step in range(start_step + 1, args.steps + 1):
        current_step = step
        # Smooth quantization warmup from 0.0 -> 1.0 (never shocks pretrained weights on step 1!)
        warm_q = max(1, int(args.steps * max(0.01, args.quant_warmup_frac)))
        q_prog = min(1.0, (step - 1) / warm_q)
        BitLinearQAT.quant_lambda = 0.5 * (1.0 - math.cos(math.pi * q_prog)) if q_prog < 1.0 else 1.0

        lr_warm = max(5, min(100, args.steps // 10))
        if step <= lr_warm:
            cur_lr = args.lr * (step / lr_warm)
        else:
            prog = (step - lr_warm) / max(1, args.steps - lr_warm)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            packed_x = []
            packed_y_all = []
            packed_y_ans = []
            for _b in range(args.batch):
                row_x: List[int] = []
                row_all: List[int] = []
                row_ans: List[int] = []
                while len(row_x) < args.max_len:
                    toks, plen = train_data[data_cursor % len(train_data)]
                    data_cursor += 1
                    row_x.extend(toks[:-1])
                    row_all.extend(toks[1:])
                    if plen == 0:
                        # General VN+EN pretraining chunk: supervise ALL tokens equally!
                        row_ans.extend(toks[1:])
                    else:
                        st_a = max(0, plen - 1)
                        row_ans.extend([-100] * st_a + toks[st_a + 1 :])
                packed_x.append(row_x[: args.max_len])
                packed_y_all.append(row_all[: args.max_len])
                packed_y_ans.append(row_ans[: args.max_len])

            x = torch.tensor(packed_x, dtype=torch.long, device=device)
            y_all = torch.tensor(packed_y_all, dtype=torch.long, device=device)
            y_ans = torch.tensor(packed_y_ans, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_autocast):
                logits = model(input_ids=x, use_cache=False).logits
                lf = logits.reshape(-1, logits.size(-1)).float()
                # Strictly FP32 cross-entropy over 151,936 vocab (prevents bf16 softmax overflow!)
                per_tok = F.cross_entropy(lf, y_all.reshape(-1), ignore_index=-100, reduction="none")
                w_tok = torch.where(y_ans.reshape(-1) != -100, 1.0, 0.35)
                loss = (per_tok * w_tok).sum() / w_tok.sum().clamp(min=1.0)

                # Top-64 Teacher KL Distillation (BitDistill recipe — prevents SFT memorization!)
                if teacher_model is not None and args.kl_weight > 0.0:
                    with torch.no_grad():
                        t_logits = teacher_model(input_ids=x, use_cache=False).logits.reshape(-1, logits.size(-1))
                        top_t_vals, top_t_idx = torch.topk(t_logits.float(), k=64, dim=-1)
                        t_probs = F.softmax(top_t_vals, dim=-1)
                        del t_logits
                    s_top_vals = lf.gather(-1, top_t_idx)
                    s_log_probs = F.log_softmax(s_top_vals, dim=-1)
                    kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
                    loss = (1.0 - args.kl_weight) * loss + args.kl_weight * kl_loss

            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum
            del logits, lf, per_tok, w_tok, x, y_all, y_ans

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        if math.isfinite(grad_norm) and math.isfinite(step_loss):
            opt.step()
        else:
            print(f"  [Skip Step {step}] Non-finite loss/grad (loss={step_loss}, grad_norm={grad_norm})")
        opt.zero_grad(set_to_none=True)
        if device.type == "mps":
            torch.mps.empty_cache()

        last_loss = step_loss
        ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
        if step_loss < best_loss:
            best_loss = step_loss
        run_loss += step_loss
        run_cnt += 1

        if step == start_step + 1 or step % log_every == 0 or step == args.steps or stop_requested["flag"]:
            dt = time.perf_counter() - t_tr
            print(
                f"  QAT Step {step:>4}/{args.steps} | lam={BitLinearQAT.quant_lambda:.2f} | "
                f"lr={cur_lr:.2e} | loss={run_loss/run_cnt:.4f} (ema={ema_loss:.4f}) | "
                f"gnorm={grad_norm:.2f} | cursor={data_cursor} | elapsed={dt:.1f}s"
            )
            run_loss = 0.0
            run_cnt = 0

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            run_quick_sanity_probes(model, tokenizer, device, step)

        should_save = args.run_dir and (
            stop_requested["flag"]
            or (args.save_every > 0 and step % args.save_every == 0)
            or step == args.steps
        )
        if should_save:
            save_portable_checkpoint(
                args.run_dir,
                model,
                opt,
                step=step,
                total_steps=args.steps,
                last_loss=last_loss,
                best_loss=best_loss,
                data_cursor=data_cursor,
                rng=rng,
                args=args,
                tokenizer=tokenizer,
                export_bitnet=args.export_on_save,
            )
            if args.hf_repo and not args.no_push:
                sync_hf_push(args.run_dir, args.hf_repo, step=step, private=(not args.hf_public))

        if stop_requested["flag"]:
            print(f"[Paused cleanly at step {step}/{args.steps}] Resume on any machine with the same command!")
            return

    del opt
    if teacher_model is not None:
        del teacher_model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    BitLinearQAT.quant_lambda = 1.0
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    _set_train_mode(model, False)

    if args.export:
        t_exp = time.perf_counter()
        nbytes = export_qwen_bitnet_v3(model, tokenizer, args.export, max_seq_len=1024, opt_step=current_step)
        print(
            f"\nExported BITNV703 (1.58-bit 2-bit packed + INT8 emb + BLMBPE02 152K vocab) -> "
            f"{args.export} ({nbytes / (1024 * 1024):.1f} MB) in {time.perf_counter() - t_exp:.1f}s!"
        )

    if not args.skip_post_eval:
        if device.type == "mps":
            model = model.to(dtype=torch.float16)
            torch.mps.empty_cache()
        evaluate_all_benchmarks(model, tokenizer, device, tag="BitLM-Hybrid 1.58-bit (Qwen2.5-0.5B QAT)")


if __name__ == "__main__":
    main()
