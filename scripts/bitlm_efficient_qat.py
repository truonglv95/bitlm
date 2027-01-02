#!/usr/bin/env python3
"""
BitLM-1.58 — Cost-Optimal End-to-End Pipeline:
  Vocab Pruning (152K -> 32K EN+VI+Code)
  + FP8 (128x128) / BF16 Block-Wise Loader
  + Exact Channel Smoothing (SmoothQuant)
  + Phase A: Block-Wise EfficientQAT (1 block on GPU at a time -> 7B on 1x4090, 30B-35B on 1xA100!)
  + Phase B: End-to-End Scale/Norm/Head Recovery (+ Optional Offline Top-K KL Distillation)
  + Bit-Exact `BITNV704` / `BITNV703` Exporter for Zero-Dep Rust CPU Engine (`src/bitnet.rs`)

Supports ALL target backbones out of the box:
  - Qwen2.5-3B-Instruct  (tied emb, QKV bias, SwiGLU)
  - Qwen2.5-7B-Instruct  (untied lm_head, QKV bias, SwiGLU)
  - Qwen2.5-32B-Instruct (untied lm_head, QKV bias, SwiGLU)
  - Qwen3-4B             (tied emb, QK-RMSNorm, head_dim=128 -> q_dim=4096 != d=2560)
  - Qwen3-8B / 32B       (untied lm_head, QK-RMSNorm)
  - Qwen3-30B-A3B        (Sparse MoE 128E/top-8, QK-RMSNorm, head_dim=128, BF16 or FP8!)

Quick local 0-USD end-to-end Rust parity verification:
  python3 scripts/bitlm_efficient_qat.py --verify-rust

Pilot 3B/4B/7B run on 1x RTX 4090 (~$3-$6):
  python3 scripts/bitlm_efficient_qat.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --data-dir data/qat_en_vi_code \
    --prune-vocab 32768 \
    --block-epochs 2 --e2e-steps 600 --e2e-mode scales \
    --out checkpoints/bitlm158_qwen25_3b_v32k.bitnet
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_V7_3 = b"BITNV703"
VERSION_V7_3 = 3
MAGIC_V7_4 = b"BITNV704"
VERSION_V7_4 = 4
MAGIC_BPE_U32 = b"BLMBPE02"

FLAG_SWIGLU = 1 << 0
FLAG_QKV_BIAS = 1 << 1
FLAG_PER_ROW_GAMMA = 1 << 2
FLAG_I8_EMB = 1 << 3
FLAG_QK_NORM = 1 << 4
FLAG_UNTIED_HEAD = 1 << 5
FLAG_SYMM_2BIT = 1 << 6


# ==============================================================================
# 1. FP8 (128x128 Block-Wise) Dequantization + Efficient 1.58-bit W1.58A8 Layer
# ==============================================================================

def dequantize_linear_weight(mod: nn.Module) -> torch.Tensor:
    """Returns float32 weight `(out_dim, in_dim)` whether source module is BF16/FP16/FP32 or FP8 block-wise."""
    w = mod.weight.detach()
    scale_inv = getattr(mod, "weight_scale_inv", None)
    if scale_inv is not None and str(w.dtype).startswith("torch.float8"):
        wf = w.float()
        s = scale_inv.detach().float()
        out_dim, in_dim = wf.shape
        if s.ndim == 2:
            bh = math.ceil(out_dim / s.shape[0])
            bw = math.ceil(in_dim / s.shape[1])
            s_exp = s.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)[:out_dim, :in_dim]
            return wf * s_exp
        return wf * s
    return w.float()


class EfficientBitLinear158(nn.Module):
    """
    Exact per-row 1.58-bit W1.58A8 linear layer matching `src/bitnet.rs` (`BITNV703`/`BITNV704`) 1-to-1.

    Supports TWO phases seamlessly:
      - Phase A (Block-wise QAT, `frozen_ternary=False`):
          Both full-precision shadow `weight` (via STE) AND per-row scale `gamma` are learnable!
      - Phase B (E2E Recovery, `frozen_ternary=True`):
          Drops shadow `weight` completely and stores ONLY `q_weight: int8 in {-1, 0, +1}` (buffer,
          no gradients/optimizer states!) + learnable `gamma: fp32` + optional `bias: fp32`.
          -> Cuts Phase B VRAM by >10x so 7B fits on 1x RTX 4090 and 30B-35B fits on 1x A100 80GB!
    """

    def __init__(self, orig_weight_f32: torch.Tensor, orig_bias: Optional[torch.Tensor] = None, symm_2bit: bool = False):
        super().__init__()
        out_dim, in_dim = orig_weight_f32.shape
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.out_features = out_dim
        self.in_features = in_dim
        self.frozen_ternary = False
        self.symm_2bit = bool(symm_2bit)

        if self.symm_2bit:
            row_std = orig_weight_f32.float().std(dim=-1, unbiased=False)
            init_gamma = (0.4978 * row_std).clamp(min=1e-5).contiguous()
        else:
            init_gamma = orig_weight_f32.abs().mean(dim=-1).clamp(min=1e-5).contiguous()
        self.gamma = nn.Parameter(init_gamma)  # (out_dim,) fp32
        self.weight = nn.Parameter(orig_weight_f32.contiguous())
        self.register_buffer("q_weight", torch.empty(0, dtype=torch.int8), persistent=True)

        if orig_bias is not None:
            self.bias = nn.Parameter(orig_bias.detach().float().contiguous())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Module, symm_2bit: bool = False) -> "EfficientBitLinear158":
        wf = dequantize_linear_weight(linear)
        b = getattr(linear, "bias", None)
        return cls(wf, b, symm_2bit=symm_2bit)

    @torch.no_grad()
    def freeze_to_ternary(self) -> None:
        """Locks `q_weight` (`{-1,0,+1}` or `{-3,-1,+1,+3}`) as int8 buffer and frees shadow fp32/bf16 `weight`."""
        if self.frozen_ternary:
            return
        g = self.gamma.detach().float().abs().clamp(min=1e-5).unsqueeze(-1)
        wf = self.weight.detach().float()
        if self.symm_2bit:
            q_idx = torch.clamp(torch.floor(0.5 * (wf / g) + 2.0), 0.0, 3.0)
            q = (2.0 * q_idx - 3.0).to(torch.int8)
        else:
            q = torch.clamp(torch.round(wf / g), -1.0, 1.0).to(torch.int8)
        self.q_weight = q.contiguous()
        self.register_parameter("weight", None)
        self.frozen_ternary = True

    def export_gamma_and_ternary(self) -> Tuple[np.ndarray, np.ndarray]:
        g = self.gamma.detach().float().abs().clamp(min=1e-5).cpu().numpy().astype("<f4")
        if self.frozen_ternary:
            q = self.q_weight.detach().cpu().numpy().astype(np.int8)
        else:
            wf = self.weight.detach().float().cpu().numpy()
            if self.symm_2bit:
                q_idx = np.clip(np.floor(0.5 * (wf / g[:, None]) + 2.0), 0.0, 3.0)
                q = (2.0 * q_idx - 3.0).astype(np.int8)
            else:
                q = np.clip(np.round(wf / g[:, None]), -1.0, 1.0).astype(np.int8)
        return g, q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Per-token absmax INT8 activation STE (exact parity with `quantize_activations_i8` in Rust)
        x_f = x.float()
        x_scale = x_f.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_q = torch.clamp(torch.round(x_f / x_scale), -127.0, 127.0) * x_scale
        x_ste = x + (x_q.to(x.dtype) - x).detach()

        g = self.gamma.abs().clamp(min=1e-5).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        if self.frozen_ternary:
            # Exact algebraic factorization: F.linear(x, q * g[:, None], b) == F.linear(x, q) * g + b
            # Avoids materializing `(out_dim, in_dim)` `w_eff` and its backward gradient every micro-batch!
            y = F.linear(x_ste, self.q_weight.to(x.dtype))
            y = y * g
            if b is not None:
                y = y + b
            return y
        else:
            w = self.weight.to(x.dtype)
            w_scaled = w / g.detach().unsqueeze(-1)
            if self.symm_2bit:
                q_idx = torch.clamp(torch.floor(0.5 * w_scaled + 2.0), 0.0, 3.0)
                q_hard = 2.0 * q_idx - 3.0
            else:
                q_hard = torch.clamp(torch.round(w_scaled), -1.0, 1.0)
            q_ste = w_scaled + (q_hard - w_scaled).detach()
            w_eff = q_ste * g.unsqueeze(-1)
            return F.linear(x_ste, w_eff, b)


def iter_layer_linears(layer: nn.Module) -> List[Tuple[nn.Module, str, nn.Module]]:
    """Collects all Attention + Dense/MoE FFN linear projections inside one Qwen2/Qwen3/Qwen3MoE layer."""
    found: List[Tuple[nn.Module, str, nn.Module]] = []
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if hasattr(layer.self_attn, attr):
            found.append((layer.self_attn, attr, getattr(layer.self_attn, attr)))

    mlp = layer.mlp
    if hasattr(mlp, "experts"):
        # Qwen3-MoE: quantize each expert's gate/up/down, KEEP router (`mlp.gate`) in FP32!
        for exp in mlp.experts:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(exp, attr):
                    found.append((exp, attr, getattr(exp, attr)))
    else:
        for attr in ("gate_proj", "up_proj", "down_proj"):
            if hasattr(mlp, attr):
                found.append((mlp, attr, getattr(mlp, attr)))
    return found


def wrap_layer_bitlinear(layer: nn.Module, symm_2bit: bool = False) -> int:
    cnt = 0
    for parent, attr, mod in iter_layer_linears(layer):
        if not isinstance(mod, EfficientBitLinear158):
            setattr(parent, attr, EfficientBitLinear158.from_linear(mod, symm_2bit=symm_2bit))
            cnt += 1
    return cnt


def freeze_layer_bitlinear(layer: nn.Module) -> None:
    for _, _, mod in iter_layer_linears(layer):
        if isinstance(mod, EfficientBitLinear158):
            mod.freeze_to_ternary()


# ==============================================================================
# 2. Exact Channel-Wise Smoothing (SmoothQuant Invariance Before 1.58-bit QAT)
# ==============================================================================

@torch.no_grad()
def apply_smoothquant_to_layer(
    layer: nn.Module,
    act_absmax_n1: torch.Tensor,
    act_absmax_n2: torch.Tensor,
    alpha: float = 0.5,
) -> None:
    """
    Exact mathematical invariance: `W @ (norm_w * x) == (W * s) @ ((norm_w / s) * x)`.
    Migrates activation outliers into weights right before 1.58-bit rounding so W1.58A8
    starts dramatically closer to FP16!
    """
    if alpha <= 0.0:
        return

    def _smooth_group(norm_mod: nn.Module, linears: List[nn.Module], act_max: torch.Tensor, extra_scale_mods=None):
        w_max = None
        for lin in linears:
            wf = dequantize_linear_weight(lin).to(act_max.device)
            col_m = wf.abs().amax(dim=0)
            w_max = col_m if w_max is None else torch.maximum(w_max, col_m)
        if w_max is None:
            return
        a = act_max.float().clamp(min=1e-5)
        w = w_max.float().clamp(min=1e-5)
        scales = (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=0.05, max=20.0)

        norm_mod.weight.data = (norm_mod.weight.data.float() / scales.to(norm_mod.weight.device)).to(
            norm_mod.weight.dtype
        )
        for lin in linears:
            wf = dequantize_linear_weight(lin)
            wf = wf * scales.to(wf.device).unsqueeze(0)
            if str(lin.weight.dtype).startswith("torch.float8"):
                # Replace FP8 module with BF16 nn.Linear carrying smoothed weights
                new_lin = nn.Linear(lin.in_features, lin.out_features, bias=(lin.bias is not None), dtype=torch.bfloat16)
                new_lin.weight.data.copy_(wf.to(torch.bfloat16))
                if lin.bias is not None:
                    new_lin.bias.data.copy_(lin.bias.data.to(torch.bfloat16))
                lin.weight = new_lin.weight
                if hasattr(lin, "weight_scale_inv"):
                    delattr(lin, "weight_scale_inv")
            else:
                lin.weight.data.copy_(wf.to(lin.weight.dtype))
        if extra_scale_mods:
            for lin in extra_scale_mods:
                lin.weight.data = (lin.weight.data.float() * scales.to(lin.weight.device).unsqueeze(0)).to(
                    lin.weight.dtype
                )

    qkv = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
    _smooth_group(layer.input_layernorm, qkv, act_absmax_n1)

    if hasattr(layer.mlp, "experts"):
        exp_lins = []
        for exp in layer.mlp.experts:
            exp_lins.extend([exp.gate_proj, exp.up_proj])
        router = [layer.mlp.gate] if hasattr(layer.mlp, "gate") else None
        _smooth_group(layer.post_attention_layernorm, exp_lins, act_absmax_n2, extra_scale_mods=router)
    else:
        _smooth_group(layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj], act_absmax_n2)


# ==============================================================================
# 3. Vocab Pruning (152K -> 32K EN + VI + Code) with Valid BPE Merge Closure
# ==============================================================================

def gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_VI_LATIN_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
    "—–…“”‘’×÷±°€£¥₫"
)


def is_en_vi_code_token(raw_bytes: bytes) -> bool:
    """True when decoded UTF-8 text is clean ASCII/Code/Math/English/Vietnamese (rejects CJK/Arabic/Cyrillic/etc.)."""
    try:
        s = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not s:
        return False
    for ch in s:
        cp = ord(ch)
        if cp < 128 or ch in _VI_LATIN_CHARS:
            continue
        # Reject CJK, Hangul, Kana, Arabic, Hebrew, Cyrillic, Greek, Thai, Devanagari, etc.
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S", "Z")):
            continue
        return False
    return True


@dataclass
class PrunedVocabBundle:
    old_to_new: Dict[int, int]
    keep_old_ids: List[int]  # new_id -> old_id
    vocab_bytes: List[bytes]
    byte_to_id: List[int]
    merges_u32: List[Tuple[int, int, int]]
    special_tokens: List[Tuple[int, bytes]]
    eos_id: int
    tokenizer_json_str: str


def build_pruned_bpe_bundle(
    tokenizer,
    target_vocab: int,
    sample_texts: Sequence[str],
) -> PrunedVocabBundle:
    """
    Prunes a Qwen2/Qwen3 GPT-2 byte-level BPE tokenizer from `151,936` down to `target_vocab`
    (e.g. `32,768` EN+VI+Code) while preserving 100% BPE merge-tree closure and byte fallback.
    If `target_vocab <= 0` or `target_vocab >= orig_vocab`, exports the full original vocabulary cleanly.
    """
    b2u = gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    raw_json = json.loads(tokenizer.backend_tokenizer.to_str())
    model_obj = raw_json["model"]
    vocab_map: Dict[str, int] = model_obj["vocab"]
    raw_merges = model_obj["merges"]
    added_tokens = raw_json.get("added_tokens", [])

    orig_vocab = max(
        int(getattr(tokenizer, "vocab_size", len(vocab_map))),
        max(vocab_map.values()) + 1,
        max((int(x["id"]) + 1 for x in added_tokens), default=0),
    )

    # Decode raw byte sequence for every token ID
    id_to_str: Dict[int, str] = {tid: s for s, tid in vocab_map.items()}
    id_to_bytes: Dict[int, bytes] = {}
    for s, tid in vocab_map.items():
        bs = bytearray()
        ok = True
        for ch in s:
            if ch in u2b:
                bs.append(u2b[ch])
            else:
                ok = False
                break
        id_to_bytes[tid] = bytes(bs) if ok else s.encode("utf-8")
    for item in added_tokens:
        tid = int(item["id"])
        id_to_bytes[tid] = item["content"].encode("utf-8")

    # Parse all merges and parent pointers for BPE merge-tree closure
    parsed_merges: List[Tuple[int, int, int, str, str]] = []
    parents: Dict[int, Tuple[int, int]] = {}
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
            parsed_merges.append((a_id, b_id, m_id, a_s, b_s))
            if m_id not in parents:
                parents[m_id] = (a_id, b_id)

    # Mandatory IDs: all 256 raw single-byte tokens + all special/added tokens
    mandatory: set[int] = set()
    for b in range(256):
        tid = vocab_map.get(b2u[b])
        if tid is not None:
            mandatory.add(tid)
    for item in added_tokens:
        mandatory.add(int(item["id"]))
    if tokenizer.eos_token_id is not None:
        mandatory.add(int(tokenizer.eos_token_id))
    if tokenizer.bos_token_id is not None:
        mandatory.add(int(tokenizer.bos_token_id))

    if target_vocab <= 0 or target_vocab >= orig_vocab:
        keep_old_ids = list(range(orig_vocab))
    else:
        # Score every token by real EN+VI+Code corpus frequency + clean EN/VI/Code prior
        freq: Dict[int, int] = {}
        for txt in sample_texts[:6000]:
            for tid in tokenizer.encode(txt, add_special_tokens=False):
                freq[tid] = freq.get(tid, 0) + 1

        candidates: List[Tuple[float, int]] = []
        for tid in range(orig_vocab):
            if tid in mandatory:
                continue
            raw_b = id_to_bytes.get(tid, b"")
            f = freq.get(tid, 0)
            clean = is_en_vi_code_token(raw_b)
            if not clean and f == 0:
                continue
            # Prefer observed EN/VI/Code tokens, then clean EN/VI/Code BPE merges (lower ID = higher BPE rank!)
            rank_bonus = max(0.0, 1.0 - tid / max(1, orig_vocab))
            score = (1000.0 + math.log1p(f) * 100.0 if f > 0 else 0.0) + (50.0 if clean else -500.0) + rank_bonus * 10.0
            candidates.append((score, tid))
        candidates.sort(reverse=True)

        kept: set[int] = set(mandatory)

        def add_with_ancestors(tid: int) -> List[int]:
            chain = []
            stack = [tid]
            while stack:
                cur = stack.pop()
                if cur in kept:
                    continue
                chain.append(cur)
                if cur in parents:
                    pa, pb = parents[cur]
                    stack.append(pa)
                    stack.append(pb)
            return chain

        for _, tid in candidates:
            if len(kept) >= target_vocab:
                break
            if tid in kept:
                continue
            needed = add_with_ancestors(tid)
            if len(kept) + len(needed) <= target_vocab:
                kept.update(needed)

        # Keep deterministic sorted order so low-rank merges stay early
        keep_old_ids = sorted(kept)

    old_to_new = {old: new for new, old in enumerate(keep_old_ids)}
    new_vocab_size = len(keep_old_ids)

    # Rebuild compact BLMBPE02 tables + HF tokenizer.json
    vocab_bytes = [id_to_bytes.get(old, b"") for old in keep_old_ids]
    byte_to_id = [old_to_new[vocab_map[b2u[b]]] for b in range(256)]

    new_vocab_map: Dict[str, int] = {}
    for old_id, new_id in old_to_new.items():
        if old_id in id_to_str:
            new_vocab_map[id_to_str[old_id]] = new_id

    new_merges_u32: List[Tuple[int, int, int]] = []
    new_merges_json = []
    is_list_merge = bool(raw_merges) and isinstance(raw_merges[0], list)
    for a_id, b_id, m_id, a_s, b_s in parsed_merges:
        if a_id in old_to_new and b_id in old_to_new and m_id in old_to_new:
            new_merges_u32.append((old_to_new[a_id], old_to_new[b_id], old_to_new[m_id]))
            new_merges_json.append([a_s, b_s] if is_list_merge else f"{a_s} {b_s}")

    special_tokens: List[Tuple[int, bytes]] = []
    new_added = []
    for item in added_tokens:
        old_id = int(item["id"])
        if old_id in old_to_new:
            new_id = old_to_new[old_id]
            it2 = dict(item)
            it2["id"] = new_id
            new_added.append(it2)
            cb = item["content"].encode("utf-8")
            if item.get("special", False) or cb.startswith(b"<|") or cb in (b"<think>", b"</think>"):
                special_tokens.append((new_id, cb))

    raw_json["model"]["vocab"] = new_vocab_map
    raw_json["model"]["merges"] = new_merges_json
    raw_json["added_tokens"] = new_added

    old_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else keep_old_ids[-1]
    eos_id = old_to_new.get(old_eos, new_vocab_size - 1)

    return PrunedVocabBundle(
        old_to_new=old_to_new,
        keep_old_ids=keep_old_ids,
        vocab_bytes=vocab_bytes,
        byte_to_id=byte_to_id,
        merges_u32=new_merges_u32,
        special_tokens=special_tokens,
        eos_id=eos_id,
        tokenizer_json_str=json.dumps(raw_json, ensure_ascii=False),
    )


@torch.no_grad()
def apply_vocab_pruning_to_model(model: nn.Module, bundle: PrunedVocabBundle) -> None:
    """Slices `embed_tokens` (and `lm_head` if untied) down to `len(bundle.keep_old_ids)` cleanly on CPU/GPU."""
    idx_cpu = torch.tensor(bundle.keep_old_ids, dtype=torch.long)
    new_v = len(bundle.keep_old_ids)
    tied = bool(getattr(model.config, "tie_word_embeddings", True))

    old_emb = model.model.embed_tokens.weight.detach().cpu()
    new_emb = nn.Embedding(new_v, old_emb.shape[1], dtype=old_emb.dtype)
    new_emb.weight.data.copy_(old_emb[idx_cpu])
    model.model.embed_tokens = new_emb

    if hasattr(model, "lm_head") and model.lm_head is not None:
        if tied:
            new_head = nn.Linear(old_emb.shape[1], new_v, bias=False, dtype=old_emb.dtype)
            new_head.weight = model.model.embed_tokens.weight
            model.lm_head = new_head
        else:
            old_h = model.lm_head.weight.detach().cpu()
            new_head = nn.Linear(old_h.shape[1], new_v, bias=False, dtype=old_h.dtype)
            new_head.weight.data.copy_(old_h[idx_cpu])
            model.lm_head = new_head

    model.config.vocab_size = new_v
    if hasattr(model.config, "eos_token_id"):
        model.config.eos_token_id = bundle.eos_id


def make_pruned_hf_tokenizer(bundle: PrunedVocabBundle, orig_tokenizer):
    from tokenizers import Tokenizer as RustHfTokenizer
    from transformers import PreTrainedTokenizerFast

    backend = RustHfTokenizer.from_str(bundle.tokenizer_json_str)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=orig_tokenizer.eos_token,
        pad_token=orig_tokenizer.pad_token or orig_tokenizer.eos_token,
        bos_token=orig_tokenizer.bos_token,
    )
    return tok


# ==============================================================================
# 4. Phase A: Block-Wise EfficientQAT (1 Layer at a Time -> Minimal VRAM!)
# ==============================================================================

def _build_position_embeddings(model: nn.Module, x: torch.Tensor, pos_ids: torch.Tensor):
    """Compat helper across transformers 4.44..5.x for Qwen2/Qwen3/Qwen3MoE rotary_emb."""
    if hasattr(model.model, "rotary_emb"):
        return model.model.rotary_emb(x, pos_ids)
    return None


def _call_decoder_layer(layer: nn.Module, h: torch.Tensor, pos_ids: torch.Tensor, pos_emb, causal_mask):
    kwargs: Dict[str, Any] = {"position_ids": pos_ids, "use_cache": False}
    if pos_emb is not None:
        kwargs["position_embeddings"] = pos_emb
    if causal_mask is not None:
        kwargs["attention_mask"] = causal_mask
    out = layer(h, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _make_causal_4d_mask(bsz: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    min_val = torch.finfo(dtype).min
    mask = torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len)


def run_phase_a_blockwise_qat(
    model: nn.Module,
    calib_tokens: List[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    block_epochs: int = 2,
    block_batch: int = 4,
    block_lr: float = 1e-4,
    gamma_lr: float = 5e-4,
    smooth_alpha: float = 0.5,
    resume_dir: Optional[Path] = None,
    symm_2bit: bool = False,
    unfreeze_last_n: int = 0,
) -> None:
    """
    Runs sequential layer-by-layer 1.58-bit QAT:
      - Keeps full model on CPU RAM; moves ONLY 1 layer to GPU at a time!
      - Applies SmoothQuant invariance -> wraps in EfficientBitLinear158 -> optimizes W + gamma
        against exact FP16 layer outputs (SmoothL1 + Cosine) -> freezes ternary int8 -> moves back to CPU!
    """
    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)

    n_layers = len(model.model.layers)

    # Fast-path: if ALL blocks already have saved checkpoints in resume_dir, load them directly in ~2s
    # without re-running calibration forward passes!
    if resume_dir is not None and unfreeze_last_n == 0 and all((resume_dir / f"block_{l:03d}.pt").exists() for l in range(n_layers)):
        t_res = time.time()
        for l_idx in range(n_layers):
            layer = model.model.layers[l_idx]
            wrap_layer_bitlinear(layer)
            freeze_layer_bitlinear(layer)
            layer.load_state_dict(torch.load(resume_dir / f"block_{l_idx:03d}.pt", map_location="cpu", weights_only=True))
        print(f"\n[Phase A] Fast-resumed all {n_layers}/{n_layers} completed blocks from {resume_dir} in {time.time()-t_res:.1f}s!")
        return

    # 1. Embed calibration sequences on CPU (cheap & zero GPU peak)
    print(f"\n[Phase A] Block-wise EfficientQAT on {len(calib_tokens)} calibration seqs (device={device}, dtype={amp_dtype})...")
    embed_mod = model.model.embed_tokens.to(device)
    with torch.no_grad():
        hs_cpu: List[torch.Tensor] = []
        for seq in calib_tokens:
            inp = seq.unsqueeze(0).to(device)
            h = embed_mod(inp).to(torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32).cpu()
            hs_cpu.append(h.squeeze(0))
    embed_mod.to("cpu")
    torch.cuda.empty_cache() if device.type == "cuda" else None

    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device)

    n_seqs = len(hs_cpu)

    for l_idx in range(n_layers):
        t0 = time.time()
        layer = model.model.layers[l_idx]
        ckpt_file = (resume_dir / f"block_{l_idx:03d}.pt") if resume_dir is not None else None

        # Check resume
        if ckpt_file is not None and ckpt_file.exists():
            wrap_layer_bitlinear(layer, symm_2bit=symm_2bit)
            if l_idx < n_layers - unfreeze_last_n:
                freeze_layer_bitlinear(layer)
            layer.load_state_dict(torch.load(ckpt_file, map_location="cpu", weights_only=True), strict=False)
            layer.to(device)
            with torch.no_grad():
                for i in range(0, n_seqs, block_batch):
                    hb = torch.stack(hs_cpu[i : i + block_batch]).to(device=device, dtype=amp_dtype)
                    B, T, _ = hb.shape
                    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                    pos_emb = _build_position_embeddings(model, hb, pos_ids)
                    mask = _make_causal_4d_mask(B, T, device, amp_dtype)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        ob = _call_decoder_layer(layer, hb, pos_ids, pos_emb, mask)
                    for j in range(B):
                        hs_cpu[i + j] = ob[j].to(hs_cpu[0].dtype).cpu()
            layer.to("cpu")
            print(f"  [Layer {l_idx:02d}/{n_layers}] Resumed from {ckpt_file.name} ({time.time()-t0:.1f}s)")
            continue

        layer.to(device)
        layer.eval()

        # Step 1: Collect exact FP16/BF16 reference outputs + input channel absmax for SmoothQuant
        targets_cpu: List[torch.Tensor] = [None] * n_seqs  # type: ignore
        act_max_n1 = torch.zeros(model.config.hidden_size, device=device, dtype=torch.float32)
        act_max_n2 = torch.zeros(model.config.hidden_size, device=device, dtype=torch.float32)

        def _hook_n1(_m, _inp, out):
            nonlocal act_max_n1
            act_max_n1 = torch.maximum(act_max_n1, out.detach().float().abs().amax(dim=(0, 1)))

        def _hook_n2(_m, _inp, out):
            nonlocal act_max_n2
            act_max_n2 = torch.maximum(act_max_n2, out.detach().float().abs().amax(dim=(0, 1)))

        h1 = layer.input_layernorm.register_forward_hook(_hook_n1)
        h2 = layer.post_attention_layernorm.register_forward_hook(_hook_n2)

        with torch.no_grad():
            for i in range(0, n_seqs, block_batch):
                hb = torch.stack(hs_cpu[i : i + block_batch]).to(device=device, dtype=amp_dtype)
                B, T, _ = hb.shape
                pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                pos_emb = _build_position_embeddings(model, hb, pos_ids)
                mask = _make_causal_4d_mask(B, T, device, amp_dtype)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    ob = _call_decoder_layer(layer, hb, pos_ids, pos_emb, mask)
                for j in range(B):
                    targets_cpu[i + j] = ob[j].to(hs_cpu[0].dtype).cpu()

        h1.remove()
        h2.remove()

        # Step 2: Apply exact SmoothQuant invariance + wrap linear projections in EfficientBitLinear158
        if smooth_alpha > 0.0:
            apply_smoothquant_to_layer(layer, act_max_n1, act_max_n2, alpha=smooth_alpha)
        wrap_layer_bitlinear(layer, symm_2bit=symm_2bit)
        layer.to(device)

        # Measure pre-QAT reconstruction error
        def _eval_block_err() -> Tuple[float, float]:
            mse_s, cos_s, cnt = 0.0, 0.0, 0
            with torch.no_grad():
                for i in range(0, min(n_seqs, block_batch * 4), block_batch):
                    hb = torch.stack(hs_cpu[i : i + block_batch]).to(device=device, dtype=amp_dtype)
                    tb = torch.stack(targets_cpu[i : i + block_batch]).to(device=device, dtype=amp_dtype)
                    B, T, _ = hb.shape
                    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                    pos_emb = _build_position_embeddings(model, hb, pos_ids)
                    mask = _make_causal_4d_mask(B, T, device, amp_dtype)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        ob = _call_decoder_layer(layer, hb, pos_ids, pos_emb, mask)
                    mse_s += float(F.mse_loss(ob.float(), tb.float()).item())
                    cos_s += float(F.cosine_similarity(ob.float(), tb.float(), dim=-1).mean().item())
                    cnt += 1
            return mse_s / max(1, cnt), cos_s / max(1, cnt)

        pre_mse, pre_cos = _eval_block_err()

        # Step 3: Optimize block weights + per-row gamma via STE
        if block_epochs > 0:
            layer.train()
            w_params, g_params = [], []
            for name, p in layer.named_parameters():
                if not p.requires_grad:
                    continue
                if name.endswith(".gamma") or "norm" in name or name.endswith(".bias"):
                    g_params.append(p)
                else:
                    w_params.append(p)

            opt = torch.optim.AdamW(
                [
                    {"params": w_params, "lr": block_lr, "weight_decay": 0.0},
                    {"params": g_params, "lr": gamma_lr, "weight_decay": 0.0},
                ]
            )
            total_steps = max(1, block_epochs * math.ceil(n_seqs / block_batch))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=block_lr * 0.05)

            order = list(range(n_seqs))
            for _ep in range(block_epochs):
                np.random.shuffle(order)
                for i in range(0, n_seqs, block_batch):
                    idxs = order[i : i + block_batch]
                    hb = torch.stack([hs_cpu[k] for k in idxs]).to(device=device, dtype=amp_dtype)
                    tb = torch.stack([targets_cpu[k] for k in idxs]).to(device=device, dtype=amp_dtype)
                    B, T, _ = hb.shape
                    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                    pos_emb = _build_position_embeddings(model, hb, pos_ids)
                    mask = _make_causal_4d_mask(B, T, device, amp_dtype)

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        ob = _call_decoder_layer(layer, hb, pos_ids, pos_emb, mask)
                    loss_l1 = F.smooth_l1_loss(ob.float(), tb.float())
                    loss_cos = 1.0 - F.cosine_similarity(ob.float(), tb.float(), dim=-1).mean()
                    loss = loss_l1 + 0.1 * loss_cos
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                    opt.step()
                    sched.step()
            del opt, sched

        layer.eval()
        # Step 4: Freeze ternary/2-bit weights to int8 (except last `unfreeze_last_n` layers for Phase B STE!)
        if l_idx < n_layers - unfreeze_last_n:
            freeze_layer_bitlinear(layer)
        post_mse, post_cos = _eval_block_err()

        with torch.no_grad():
            for i in range(0, n_seqs, block_batch):
                hb = torch.stack(hs_cpu[i : i + block_batch]).to(device=device, dtype=amp_dtype)
                B, T, _ = hb.shape
                pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                pos_emb = _build_position_embeddings(model, hb, pos_ids)
                mask = _make_causal_4d_mask(B, T, device, amp_dtype)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    ob = _call_decoder_layer(layer, hb, pos_ids, pos_emb, mask)
                for j in range(B):
                    hs_cpu[i + j] = ob[j].to(hs_cpu[0].dtype).cpu()

        layer.to("cpu")
        if ckpt_file is not None:
            torch.save(layer.state_dict(), ckpt_file)
        del targets_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"  [Layer {l_idx:02d}/{n_layers}] MSE {pre_mse:.5f}->{post_mse:.5f} | "
            f"Cos {pre_cos:.4f}->{post_cos:.4f} | {time.time()-t0:.1f}s"
        )


# ==============================================================================
# 5. Phase B: End-to-End Scale/Norm/Embedding/Head Recovery (+ Optional KL)
# ==============================================================================

@torch.no_grad()
def eval_val_ppl(
    model: nn.Module,
    val_seqs: List[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 2,
) -> Tuple[float, float]:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i in range(0, len(val_seqs), batch_size):
        batch = torch.stack(val_seqs[i : i + batch_size]).to(device)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(inp, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(tgt.numel())
    avg_nll = total_nll / max(1, total_toks)
    return avg_nll, math.exp(min(avg_nll, 20.0))


def run_phase_b_e2e_recovery(
    model: nn.Module,
    train_seqs: List[torch.Tensor],
    val_seqs: List[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    steps: int = 400,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    eval_every: int = 100,
    train_masks: Optional[List[torch.Tensor]] = None,
) -> float:
    """
    Fine-tunes ONLY the lightweight non-ternary parameters (`gamma`, `RMSNorm`, `q/k_norm`,
    `qkv_bias`, `router`, `embed_tokens`, `lm_head`) end-to-end while all 1.58-bit ternary
    matrices stay frozen as compact int8 buffers!
    -> Trainable params are <3% of total, so 7B runs effortlessly on 1x RTX 4090 and 30B on 1x A100!
    """
    if steps <= 0 or not train_seqs:
        return 0.0

    model.to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainable: List[nn.Parameter] = []
    n_train, n_total = 0, 0
    for name, p in model.named_parameters():
        n_total += p.numel()
        p.requires_grad = True
        trainable.append(p)
        n_train += p.numel()
    n_buf_ternary = sum(b.numel() for n, b in model.named_buffers() if n.endswith("q_weight"))

    init_nll, init_ppl = eval_val_ppl(model, val_seqs, device, amp_dtype, batch_size=batch_size) if val_seqs else (0.0, 0.0)
    print(
        f"\n[Phase B] E2E Scale/Norm/Emb/Head Recovery | steps={steps} (bs={batch_size}x{grad_accum}) | "
        f"trainable={n_train/1e6:.2f}M vs frozen_ternary={n_buf_ternary/1e6:.2f}M | "
        f"init Val NLL={init_nll:.4f} (PPL={init_ppl:.2f})"
    )

    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    model.train()
    n_seqs = len(train_seqs)
    cursor = 0
    t0 = time.time()
    best_ppl = init_ppl if init_ppl > 0 else 1e9

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            batch_list = []
            mask_list = []
            for _ in range(batch_size):
                idx = cursor % n_seqs
                batch_list.append(train_seqs[idx])
                if train_masks is not None:
                    mask_list.append(train_masks[idx])
                cursor += 1
            batch = torch.stack(batch_list).to(device)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            if train_masks is not None:
                mb_mask = torch.stack(mask_list).to(device)
                tgt = tgt.masked_fill(~mb_mask[:, 1:], -100)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(inp, use_cache=False).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100) / grad_accum
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 20 == 0 or step == steps:
            dt = max(time.time() - t0, 1e-6)
            toks_done = step * batch_size * grad_accum * (train_seqs[0].numel() - 1)
            print(
                f"  [E2E Step {step:4d}/{steps}] loss={loss_acc:.4f} | lr={sched.get_last_lr()[0]:.2e} | "
                f"{toks_done/dt:.0f} tok/s"
            )

        if val_seqs and (step % eval_every == 0 or step == steps):
            vnll, vppl = eval_val_ppl(model, val_seqs, device, amp_dtype, batch_size=batch_size)
            best_ppl = min(best_ppl, vppl)
            print(f"  [E2E VAL step={step}] Val NLL={vnll:.4f} | Val PPL={vppl:.2f} (best={best_ppl:.2f})")
            model.train()

    model.eval()
    return best_ppl


# ==============================================================================
# 6. Bit-Exact `BITNV704` / `BITNV703` Binary Exporter (Qwen2.5 & Qwen3 & MoE!)
# ==============================================================================

def permute_halfsplit_to_interleaved_w(w: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    out_dim, in_dim = w.shape
    assert out_dim == n_heads * head_dim, f"Expected {n_heads}*{head_dim}, got {out_dim}"
    return w.reshape(n_heads, 2, head_dim // 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)


def permute_halfsplit_to_interleaved_1d(v: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    assert v.shape[0] == n_heads * head_dim, f"Expected {n_heads}*{head_dim}, got {v.shape[0]}"
    return v.reshape(n_heads, 2, head_dim // 2).transpose(0, 2, 1).reshape(-1)


def permute_single_head_1d(v: np.ndarray) -> np.ndarray:
    """Permutes per-head QK-RMSNorm scale `(head_dim,)` from half-split -> interleaved RoPE layout."""
    hd = v.shape[0]
    return v.reshape(2, hd // 2).transpose(1, 0).reshape(-1)


def write_blmbpe02_from_bundle(f, bundle: PrunedVocabBundle) -> None:
    vocab_size = len(bundle.vocab_bytes)
    f.write(MAGIC_BPE_U32)
    f.write(struct.pack("<4I", vocab_size, bundle.eos_id, len(bundle.merges_u32), len(bundle.special_tokens)))
    f.write(struct.pack("<256I", *bundle.byte_to_id))
    for vb in bundle.vocab_bytes:
        vb_trim = vb[:65535]
        f.write(struct.pack("<H", len(vb_trim)))
        if vb_trim:
            f.write(vb_trim)
    if bundle.merges_u32:
        f.write(np.array(bundle.merges_u32, dtype="<u4").tobytes())
    for sid, sbytes in bundle.special_tokens:
        sb = sbytes[:65535]
        f.write(struct.pack("<IH", sid, len(sb)))
        if sb:
            f.write(sb)


def write_packed_bitlinear(
    f,
    gamma: np.ndarray,
    q_int8: np.ndarray,
    bias: Optional[np.ndarray],
    symm_2bit: bool = False,
) -> None:
    """Writes per-row gamma (f32) + 2-bit packed codes (`{-1,0,+1}` or `{-3,-1,+1,+3}`) + optional bias (f32)."""
    f.write(np.ascontiguousarray(gamma, dtype="<f4").tobytes())
    flat = q_int8.reshape(-1)
    if symm_2bit:
        codes = np.clip((flat.astype(np.int32) + 3) >> 1, 0, 3).astype(np.uint8)
    else:
        codes = np.zeros(flat.size, dtype=np.uint8)
        codes[flat > 0] = 1
        codes[flat < 0] = 2
    rem = codes.size % 4
    if rem != 0:
        codes = np.pad(codes, (0, 4 - rem), constant_values=0)
    c4 = codes.reshape(-1, 4)
    packed = c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
    f.write(packed.tobytes())
    if bias is not None:
        f.write(np.ascontiguousarray(bias, dtype="<f4").tobytes())


def extract_bitlinear_arrays(mod: nn.Module) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if isinstance(mod, EfficientBitLinear158):
        g, q = mod.export_gamma_and_ternary()
        b = mod.bias.detach().float().cpu().numpy() if mod.bias is not None else None
        return g, q, b
    wf = dequantize_linear_weight(mod).cpu().numpy()
    g = np.maximum(np.mean(np.abs(wf), axis=1), 1e-5).astype("<f4")
    q = np.clip(np.round(wf / g[:, None]), -1.0, 1.0).astype(np.int8)
    b = mod.bias.detach().float().cpu().numpy() if getattr(mod, "bias", None) is not None else None
    return g, q, b


def export_bitnv704(
    model: nn.Module,
    bundle: PrunedVocabBundle,
    out_path: str,
    max_seq_len: int = 2048,
    opt_step: int = 0,
    symm_2bit: bool = False,
) -> int:
    """
    Exports Qwen2.5 (3B/7B/32B) or Qwen3 (4B/8B/30B-A3B MoE) to bit-exact `BITNV704`
    (or `BITNV703` when no v4 features are needed).
    """
    cfg = model.config
    vocab_size = int(cfg.vocab_size)
    d_model = int(cfg.hidden_size)
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", d_model // n_heads))

    l0 = model.model.layers[0]
    is_moe = hasattr(l0.mlp, "experts")
    if is_moe:
        num_experts = len(l0.mlp.experts)
        top_k = int(getattr(cfg, "num_experts_per_tok", 2))
        ffn_dim = int(getattr(cfg, "moe_intermediate_size", l0.mlp.experts[0].up_proj.out_features))
    else:
        num_experts = 1
        top_k = 1
        ffn_dim = int(cfg.intermediate_size)

    rms_eps = float(cfg.rms_norm_eps)
    rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))

    has_qkv_bias = getattr(l0.self_attn.q_proj, "bias", None) is not None
    has_qk_norm = hasattr(l0.self_attn, "q_norm") and l0.self_attn.q_norm is not None
    tied = bool(getattr(cfg, "tie_word_embeddings", True))
    has_untied_head = (not tied) and hasattr(model, "lm_head") and (model.lm_head is not None)
    need_v4 = has_qk_norm or has_untied_head or (head_dim * n_heads != d_model) or symm_2bit

    flags = FLAG_SWIGLU | FLAG_PER_ROW_GAMMA | FLAG_I8_EMB
    if has_qkv_bias:
        flags |= FLAG_QKV_BIAS
    if has_qk_norm:
        flags |= FLAG_QK_NORM
    if has_untied_head:
        flags |= FLAG_UNTIED_HEAD
    if symm_2bit:
        flags |= FLAG_SYMM_2BIT

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        if need_v4:
            f.write(MAGIC_V7_4)
            f.write(
                struct.pack(
                    "<12I2fI",
                    VERSION_V7_4,
                    vocab_size,
                    d_model,
                    n_layers,
                    n_heads,
                    n_kv_heads,
                    ffn_dim,
                    num_experts,
                    top_k,
                    max_seq_len,
                    opt_step,
                    flags,
                    rms_eps,
                    rope_theta,
                    head_dim,
                )
            )
        else:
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
                    num_experts,
                    top_k,
                    max_seq_len,
                    opt_step,
                    flags,
                    rms_eps,
                    rope_theta,
                )
            )

        write_blmbpe02_from_bundle(f, bundle)

        def _write_i8_table(tensor: torch.Tensor) -> None:
            arr = tensor.detach().float().cpu().numpy()
            scales = (np.maximum(np.max(np.abs(arr), axis=1), 1e-8) / 127.0).astype("<f4")
            q_i8 = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
            f.write(scales.tobytes())
            f.write(q_i8.tobytes())

        _write_i8_table(model.model.embed_tokens.weight)
        if has_untied_head:
            _write_i8_table(model.lm_head.weight)

        fn = np.ascontiguousarray(model.model.norm.weight.detach().float().cpu().numpy(), dtype="<f4")
        f.write(fn.tobytes())

        for layer in model.model.layers:
            n1 = np.ascontiguousarray(layer.input_layernorm.weight.detach().float().cpu().numpy(), dtype="<f4")
            f.write(n1.tobytes())

            # Q & K: permute output rows + per-row gamma + bias from half-split -> interleaved RoPE!
            gq, qq, bq = extract_bitlinear_arrays(layer.self_attn.q_proj)
            gq = permute_halfsplit_to_interleaved_1d(gq, n_heads, head_dim)
            qq = permute_halfsplit_to_interleaved_w(qq, n_heads, head_dim)
            if bq is not None:
                bq = permute_halfsplit_to_interleaved_1d(bq, n_heads, head_dim)
            write_packed_bitlinear(f, gq, qq, bq if has_qkv_bias else None, symm_2bit=symm_2bit)

            gk, qk, bk = extract_bitlinear_arrays(layer.self_attn.k_proj)
            gk = permute_halfsplit_to_interleaved_1d(gk, n_kv_heads, head_dim)
            qk = permute_halfsplit_to_interleaved_w(qk, n_kv_heads, head_dim)
            if bk is not None:
                bk = permute_halfsplit_to_interleaved_1d(bk, n_kv_heads, head_dim)
            write_packed_bitlinear(f, gk, qk, bk if has_qkv_bias else None, symm_2bit=symm_2bit)

            gv, qv, bv = extract_bitlinear_arrays(layer.self_attn.v_proj)
            write_packed_bitlinear(f, gv, qv, bv if has_qkv_bias else None, symm_2bit=symm_2bit)

            go, qo, _ = extract_bitlinear_arrays(layer.self_attn.o_proj)
            write_packed_bitlinear(f, go, qo, None, symm_2bit=symm_2bit)

            if has_qk_norm:
                qn = permute_single_head_1d(layer.self_attn.q_norm.weight.detach().float().cpu().numpy())
                kn = permute_single_head_1d(layer.self_attn.k_norm.weight.detach().float().cpu().numpy())
                f.write(np.ascontiguousarray(qn, dtype="<f4").tobytes())
                f.write(np.ascontiguousarray(kn, dtype="<f4").tobytes())

            n2 = np.ascontiguousarray(layer.post_attention_layernorm.weight.detach().float().cpu().numpy(), dtype="<f4")
            f.write(n2.tobytes())

            if is_moe:
                rw = np.ascontiguousarray(layer.mlp.gate.weight.detach().float().cpu().numpy(), dtype="<f4")
                f.write(rw.tobytes())
                for exp in layer.mlp.experts:
                    for attr in ("gate_proj", "up_proj", "down_proj"):
                        ge, qe, _ = extract_bitlinear_arrays(getattr(exp, attr))
                        write_packed_bitlinear(f, ge, qe, None, symm_2bit=symm_2bit)
            else:
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    ge, qe, _ = extract_bitlinear_arrays(getattr(layer.mlp, attr))
                    write_packed_bitlinear(f, ge, qe, None, symm_2bit=symm_2bit)

    return os.path.getsize(out_path)


# ==============================================================================
# 7. Dataset Tokenization Helper & End-to-End Rust Parity Verifier (`--verify-rust`)
# ==============================================================================

def _encode_with_assistant_mask(text: str, tokenizer, eos: int, mask_prompt: bool) -> Tuple[List[int], List[bool]]:
    marker = "<|im_start|>assistant\n"
    if not mask_prompt or marker not in text:
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(eos)
        return ids, [True] * len(ids)
    ids: List[int] = []
    mask: List[bool] = []
    pos = 0
    while True:
        idx = text.find(marker, pos)
        if idx < 0:
            tail = tokenizer.encode(text[pos:], add_special_tokens=False)
            ids.extend(tail)
            mask.extend([False] * len(tail))
            break
        p_ids = tokenizer.encode(text[pos : idx + len(marker)], add_special_tokens=False)
        ids.extend(p_ids)
        mask.extend([False] * len(p_ids))
        end_marker = "<|im_end|>"
        end_idx = text.find(end_marker, idx + len(marker))
        if end_idx < 0:
            r_ids = tokenizer.encode(text[idx + len(marker) :], add_special_tokens=False)
            ids.extend(r_ids)
            mask.extend([True] * len(r_ids))
            break
        r_ids = tokenizer.encode(text[idx + len(marker) : end_idx + len(end_marker)], add_special_tokens=False)
        ids.extend(r_ids)
        mask.extend([True] * len(r_ids))
        pos = end_idx + len(end_marker)
    ids.append(eos)
    mask.append(True)
    return ids, mask


def load_packed_sequences_with_masks(
    jsonl_path: Path, tokenizer, seq_len: int, max_seqs: int, mask_prompt: bool = True
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if not jsonl_path.exists():
        return [], []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    buf: List[int] = []
    mbuf: List[bool] = []
    seqs: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids, m = _encode_with_assistant_mask(row["text"], tokenizer, eos, mask_prompt=mask_prompt)
            buf.extend(ids)
            mbuf.extend(m)
            while len(buf) >= seq_len:
                seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))
                masks.append(torch.tensor(mbuf[:seq_len], dtype=torch.bool))
                buf = buf[seq_len:]
                mbuf = mbuf[seq_len:]
                if len(seqs) >= max_seqs:
                    return seqs, masks
    return seqs, masks


def load_packed_sequences(jsonl_path: Path, tokenizer, seq_len: int, max_seqs: int) -> List[torch.Tensor]:
    seqs, _ = load_packed_sequences_with_masks(jsonl_path, tokenizer, seq_len, max_seqs, mask_prompt=False)
    return seqs


def run_verify_rust() -> None:
    """
    0-USD self-contained verification on Mac CPU:
      1. Builds tiny synthetic Qwen2.5-7B-style (QKV bias + untied lm_head) AND
         Qwen3-4B/30B-MoE-style (QK-RMSNorm + head_dim != d_model/H + 4E/top-2 Sparse MoE)
         models using real HuggingFace `Qwen2Config` / `Qwen3MoeConfig` + byte-level BPE!
      2. Runs Vocab Pruning + SmoothQuant + Phase A Block-wise EfficientQAT + Phase B E2E
         + `export_bitnv704`!
      3. Loads both exported `.bitnet` files directly in `./target/release/bitlm v7-chat` and
         verifies 100% EXACT greedy output parity between PyTorch 1.58-bit and Rust CPU NEON!
    """
    from tokenizers import Tokenizer as HfTok
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    print("=== [VERIFY-RUST] End-to-End Pipeline Parity Test (Qwen2.5 Untied + Qwen3 QK-Norm & MoE) ===")
    bin_path = "./target/release/bitlm.exe" if (os.name == "nt" and os.path.exists("./target/release/bitlm.exe")) else "./target/release/bitlm"
    assert os.path.exists(bin_path), f"Build Rust release binary first: cargo build --release"

    # Build a tiny real GPT-2 byte-level BPE tokenizer with EN + VI + Code + CJK junk to test Vocab Pruning!
    corpus = [
        "Việt Nam là một quốc gia xinh đẹp ở Đông Nam Á. Xin chào thế giới!",
        "def fib(n): return n if n < 2 else fib(n-1) + fib(n-2)",
        "Python and Rust are great languages for 1.58-bit neural inference.",
        "这是一段中文测试文本，用于验证词表裁剪功能。",
        "日本語のテストテキストです。",
    ] * 20

    tok_backend = HfTok(BPE())
    tok_backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok_backend.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=640,
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    )
    tok_backend.train_from_iterator(corpus, trainer=trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )

    def _quantize_emb_i8_inplace(mod: nn.Module):
        with torch.no_grad():
            for tensor in [mod.model.embed_tokens.weight, mod.lm_head.weight]:
                arr = tensor.float()
                s = arr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
                tensor.data.copy_((torch.clamp(torch.round(arr / s), -127.0, 127.0) * s).to(tensor.dtype))

    @torch.no_grad()
    def _py_greedy_text(mod: nn.Module, tok, prompt_s: str, n_steps: int) -> str:
        mod.eval()
        ids = tok.encode(prompt_s, add_special_tokens=False)
        gen = []
        for _ in range(n_steps):
            inp = torch.tensor([ids], dtype=torch.long)
            logits = mod(inp, use_cache=False).logits[0, -1].float()
            nxt = int(torch.argmax(logits).item())
            if nxt == bundle.eos_id:
                break
            ids.append(nxt)
            gen.append(nxt)
        return tok.decode(gen)

    def _extract_rust_gen(stdout: str) -> str:
        idx = stdout.find("bitlm-v7> ")
        assert idx != -1, stdout
        body = stdout[idx + len("bitlm-v7> "):]
        end = body.rfind("\n  [")
        return body[:end] if end != -1 else body.strip()

    # Test 1: Vocab Pruning (640 -> 384 EN+VI+Code) + Round-Trip Encoding Verification
    bundle = build_pruned_bpe_bundle(hf_tok, target_vocab=384, sample_texts=corpus[:3])
    pruned_tok = make_pruned_hf_tokenizer(bundle, hf_tok)
    test_str = "Việt Nam là một quốc gia! def add(a, b): return a + b"
    rt = pruned_tok.decode(pruned_tok.encode(test_str, add_special_tokens=False))
    assert rt == test_str, f"Pruned BPE round-trip mismatch: {rt!r} != {test_str!r}"
    print(f"  [PASS] Vocab Pruning {len(hf_tok)} -> {len(bundle.keep_old_ids)} | BPE closure & UTF-8 round-trip 100% exact!")

    # Test 2: Mini Qwen2.5-7B-style (QKV bias + UNTIED lm_head) -> BITNV704 -> Rust Parity!
    torch.manual_seed(42)
    q2_cfg = Qwen2Config(
        vocab_size=len(hf_tok),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
    )
    q2 = Qwen2ForCausalLM(q2_cfg).eval()
    apply_vocab_pruning_to_model(q2, bundle)

    calib = [
        torch.tensor(pruned_tok.encode(s, add_special_tokens=False)[:24], dtype=torch.long)
        for s in corpus[:3] * 4
    ]
    calib = [F.pad(t, (0, max(0, 24 - t.numel())), value=bundle.eos_id)[:24] for t in calib]

    run_phase_a_blockwise_qat(
        q2, calib, device=torch.device("cpu"), amp_dtype=torch.float32,
        block_epochs=1, block_batch=4, block_lr=1e-3, gamma_lr=2e-3, smooth_alpha=0.5,
    )
    run_phase_b_e2e_recovery(
        q2, calib, calib[:4], device=torch.device("cpu"), amp_dtype=torch.float32,
        steps=4, batch_size=2, grad_accum=2, lr=5e-4, eval_every=4,
    )

    with tempfile.TemporaryDirectory() as td:
        # Suppress EOS in synthetic random test so both PyTorch and Rust generate full 8 non-empty tokens!
        with torch.no_grad():
            q2.lm_head.weight[bundle.eos_id].fill_(-10.0)
        _quantize_emb_i8_inplace(q2)
        p1 = os.path.join(td, "mini_qwen25_untied.bitnet")
        sz = export_bitnv704(q2, bundle, p1, max_seq_len=128)
        print(f"  [PASS] Exported mini Qwen2.5-7B-style (untied lm_head + QKV bias) -> BITNV704 ({sz/1024:.1f} KB)")

        # Exact greedy output parity check between PyTorch (with INT8 emb/head) and Rust CPU NEON!
        prompt = "Việt Nam"
        py_out1 = _py_greedy_text(q2, pruned_tok, prompt, 8)
        r = subprocess.run(
            [bin_path, "v7-chat", "--load", p1, "--len", "8", "--temp", "0.0", "--rep-penalty", "1.0", "--prompt", prompt],
            text=True, capture_output=True, check=True,
        )
        rs_out1 = _extract_rust_gen(r.stdout)
        print(f"    Qwen2.5-untied PyTorch vs Rust greedy: py={py_out1!r} | rs={rs_out1!r}")
        assert len(py_out1) > 0 and py_out1 == rs_out1, (
            f"Qwen2.5-untied greedy parity mismatch!\n  py={py_out1!r}\n  rs={rs_out1!r}"
        )
        print(f"  [PASS] Rust `v7-chat` matched PyTorch BIT-EXACT (8/8 tokens) on BITNV704 Qwen2.5-untied!")

        # Test 3: Mini Qwen3 + QK-RMSNorm + head_dim != d_model/n_heads + Sparse MoE (4E/top-2)!
        try:
            from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

            q3_cfg = Qwen3MoeConfig(
                vocab_size=len(bundle.keep_old_ids),
                hidden_size=128,
                intermediate_size=128,
                moe_intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,  # 4 * 64 = 256 != hidden_size (128)! Tests explicit head_dim just like Qwen3-4B & 30B-A3B!
                num_experts=4,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                rms_norm_eps=1e-6,
                rope_theta=1_000_000.0,
                tie_word_embeddings=False,
            )
            q3 = Qwen3MoeForCausalLM(q3_cfg).eval()
            run_phase_a_blockwise_qat(
                q3, calib[:6], device=torch.device("cpu"), amp_dtype=torch.float32,
                block_epochs=1, block_batch=3, block_lr=1e-3, gamma_lr=2e-3, smooth_alpha=0.5,
            )
            with torch.no_grad():
                q3.lm_head.weight[bundle.eos_id].zero_()
                # Make non-EOS logits clearly separated and > 0 so EOS never wins at step 0
                q3.lm_head.weight[0:10] *= 2.0
            _quantize_emb_i8_inplace(q3)
            p2 = os.path.join(td, "mini_qwen3_moe.bitnet")
            sz2 = export_bitnv704(q3, bundle, p2, max_seq_len=128)
            py_out2 = _py_greedy_text(q3, pruned_tok, prompt, 8)
            r2 = subprocess.run(
                [bin_path, "v7-chat", "--load", p2, "--len", "8", "--temp", "0.0", "--rep-penalty", "1.0", "--prompt", prompt],
                text=True, capture_output=True, check=True,
            )
            rs_out2 = _extract_rust_gen(r2.stdout)
            print(f"    Qwen3-MoE PyTorch vs Rust greedy:      py={py_out2!r} | rs={rs_out2!r}")
            assert len(py_out2) > 0 and py_out2 == rs_out2, (
                f"Qwen3-MoE greedy parity mismatch!\n  py={py_out2!r}\n  rs={rs_out2!r}"
            )
            r3 = subprocess.run(
                [bin_path, "v7-bench", "--load", p2, "--tokens", "16", "--threads", "2"],
                text=True, capture_output=True, check=True,
            )
            assert "tok/s" in r3.stdout, r3.stdout
            print(f"  [PASS] Rust `v7-chat` & `v7-bench` matched PyTorch BIT-EXACT (8/8 tokens) on BITNV704 Qwen3-MoE ({sz2/1024:.1f} KB)!")
        except ImportError:
            print("  [INFO] Installed `transformers` lacks `Qwen3MoeConfig`; Qwen2.5-untied verified. Upgrade transformers>=4.51 for Qwen3-MoE.")

    print("=== ALL VERIFY-RUST CHECKS PASSED 100%! ===")


# ==============================================================================
# 8. CLI Entrypoint
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description="BitLM-1.58 Cost-Optimal Vocab-Pruned EfficientQAT -> BITNV704 Pipeline")
    ap.add_argument("--verify-rust", action="store_true", help="Run 0-USD local end-to-end Rust parity verification")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HF model ID or local path (BF16 or FP8)")
    ap.add_argument("--data-dir", type=str, default="data/qat_en_vi_code", help="Dir with calib.jsonl, train.jsonl, val.jsonl")
    ap.add_argument("--prune-vocab", type=int, default=32768, help="Target EN+VI+Code vocab size (0 = keep full 152K)")
    ap.add_argument("--seq-len", type=int, default=512, help="Sequence length for Phase A & Phase B")
    ap.add_argument("--calib-seqs", type=int, default=512, help="Number of calibration sequences for Phase A")
    ap.add_argument("--train-seqs", type=int, default=4000, help="Number of training sequences for Phase B")
    ap.add_argument("--val-seqs", type=int, default=64, help="Validation sequences")
    ap.add_argument("--smooth-alpha", type=float, default=0.5, help="SmoothQuant alpha (0 to disable)")
    ap.add_argument("--block-epochs", type=int, default=2, help="Phase A epochs per transformer layer")
    ap.add_argument("--block-batch", type=int, default=4, help="Phase A micro-batch size")
    ap.add_argument("--block-lr", type=float, default=1e-4, help="Phase A weight STE learning rate")
    ap.add_argument("--gamma-lr", type=float, default=5e-4, help="Phase A scale/norm learning rate")
    ap.add_argument("--e2e-steps", type=int, default=400, help="Phase B E2E recovery steps (0 to skip)")
    ap.add_argument("--e2e-batch", type=int, default=2, help="Phase B micro-batch size")
    ap.add_argument("--e2e-accum", type=int, default=8, help="Phase B gradient accumulation steps")
    ap.add_argument("--e2e-lr", type=float, default=2e-4, help="Phase B learning rate")
    ap.add_argument("--max-seq-export", type=int, default=2048, help="KV-cache max_seq_len stored in .bitnet header")
    ap.add_argument("--resume-dir", type=str, default="", help="Optional dir to checkpoint/resume each Phase A block")
    ap.add_argument("--bits", type=str, default="1.58", choices=["1.58", "2"], help="Weight quantization mode: 1.58-bit ternary or 2.0-bit ParetoQ")
    ap.add_argument("--unfreeze-last-n", type=int, default=0, help="Keep last N layers unfrozen for Full-STE in Phase B")
    ap.add_argument("--no-mask-prompt", action="store_true", help="Disable assistant-only loss masking on ChatML samples")
    ap.add_argument("--out", type=str, default="checkpoints/bitlm158_pruned.bitnet", help="Output .bitnet path")
    ap.add_argument("--hf-repo", type=str, default="", help="Optional HF repo to auto-upload final .bitnet")
    ap.add_argument("--hf-subdir", type=str, default="", help="Subfolder inside --hf-repo")
    args = ap.parse_args()

    if args.verify_rust:
        run_verify_rust()
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    data_dir = Path(args.data_dir)
    t_all = time.time()

    print("=" * 96)
    print(f"  BitLM-1.58 EfficientQAT Pipeline | Model={args.model}")
    print(f"  Device={device} ({amp_dtype}) | PruneVocab={args.prune_vocab} | SmoothAlpha={args.smooth_alpha}")
    print(f"  Phase A: calib={args.calib_seqs}x{args.seq_len}, ep={args.block_epochs} | Phase B: steps={args.e2e_steps}")
    print("=" * 96)

    # 1. Load tokenizer + sample texts for EN/VI/Code Vocab Pruning
    orig_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    calib_texts = []
    if (data_dir / "calib.jsonl").exists():
        with (data_dir / "calib.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                calib_texts.append(json.loads(ln)["text"])
    if (data_dir / "train.jsonl").exists() and len(calib_texts) < 6000:
        with (data_dir / "train.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                calib_texts.append(json.loads(ln)["text"])
                if len(calib_texts) >= 6000:
                    break

    t0 = time.time()
    bundle = build_pruned_bpe_bundle(orig_tok, args.prune_vocab, calib_texts)
    tok = make_pruned_hf_tokenizer(bundle, orig_tok)
    print(
        f"[Stage 1] Vocab ready in {time.time()-t0:.1f}s: {len(orig_tok)} -> {len(bundle.keep_old_ids)} tokens "
        f"(merges={len(bundle.merges_u32)}, specials={len(bundle.special_tokens)}, eos={bundle.eos_id})"
    )

    # Verify UTF-8 round-trip on EN + VI + Code
    for sample in [
        "Việt Nam là quốc gia ở Đông Nam Á.",
        "def quicksort(a): return a if len(a) <= 1 else quicksort([x for x in a[1:] if x < a[0]])",
    ]:
        rt = tok.decode(tok.encode(sample, add_special_tokens=False))
        assert rt == sample, f"Round-trip failed: {rt!r} != {sample!r}"

    # 2. Load source model on CPU RAM (supports BF16 or FP8!) and prune Embedding/lm_head
    t0 = time.time()
    print(f"[Stage 2] Loading {args.model} onto CPU RAM (low_cpu_mem_usage=True)...")
    load_kw: Dict[str, Any] = {
        "torch_dtype": "auto",
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    # Explicitly disable transformers 5.x HF Kernel Hub prebuilt `.so` loading (prevents CUDA/PyTorch ABI mismatch)
    if hasattr(PreTrainedModel, "set_use_kernels"):
        PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.eval()
    apply_vocab_pruning_to_model(model, bundle)
    print(f"[Stage 2] Loaded & pruned Embedding/LM-Head to V={model.config.vocab_size} in {time.time()-t0:.1f}s")

    # 3. Tokenize calibration, train, and validation splits with pruned tokenizer
    calib_seqs = load_packed_sequences(data_dir / "calib.jsonl", tok, args.seq_len, args.calib_seqs)
    train_seqs, train_masks = load_packed_sequences_with_masks(
        data_dir / "train.jsonl", tok, args.seq_len, args.train_seqs, mask_prompt=(not args.no_mask_prompt)
    )
    val_seqs = load_packed_sequences(data_dir / "val.jsonl", tok, args.seq_len, args.val_seqs)
    print(f"[Data] Packed seqs (T={args.seq_len}): calib={len(calib_seqs)}, train={len(train_seqs)}, val={len(val_seqs)}")

    # 4. Phase A — Block-wise EfficientQAT
    symm_2bit = (args.bits == "2")
    resume_dir = Path(args.resume_dir) if args.resume_dir else None
    run_phase_a_blockwise_qat(
        model=model,
        calib_tokens=calib_seqs,
        device=device,
        amp_dtype=amp_dtype,
        block_epochs=args.block_epochs,
        block_batch=args.block_batch,
        block_lr=args.block_lr,
        gamma_lr=args.gamma_lr,
        smooth_alpha=args.smooth_alpha,
        resume_dir=resume_dir,
        symm_2bit=symm_2bit,
        unfreeze_last_n=args.unfreeze_last_n,
    )

    # 5. Phase B — E2E Scale/Norm/Embedding/Head Recovery
    if args.e2e_steps > 0 and train_seqs:
        run_phase_b_e2e_recovery(
            model=model,
            train_seqs=train_seqs,
            val_seqs=val_seqs,
            device=device,
            amp_dtype=amp_dtype,
            steps=args.e2e_steps,
            batch_size=args.e2e_batch,
            grad_accum=args.e2e_accum,
            lr=args.e2e_lr,
            train_masks=train_masks,
        )

    # 6. Export compact 2-bit packed BITNV704/BITNV703 checkpoint for Rust CPU engine!
    model.to("cpu")
    out_bytes = export_bitnv704(model, bundle, args.out, max_seq_len=args.max_seq_export, opt_step=args.e2e_steps, symm_2bit=symm_2bit)
    print(
        f"\n[DONE in {(time.time()-t_all)/60:.1f}m] Exported {args.out} ({out_bytes/1e6:.2f} MB 2-bit packed BITNV704/03)"
    )

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        sub = args.hf_subdir.strip("/") or Path(args.out).stem
        remote_name = f"{sub}/{Path(args.out).name}"
        print(f"[HF-PUSH] Uploading {args.out} -> {args.hf_repo}/{remote_name} ...")
        api.upload_file(path_or_fileobj=args.out, path_in_repo=remote_name, repo_id=args.hf_repo)
        print(f"[HF-PUSH OK] {args.hf_repo}/{remote_name}")


if __name__ == "__main__":
    main()
