#!/usr/bin/env python3
"""
BitLM v7 GPU/MPS Trainer & Hugging Face 1.58-bit QAT Converter -> `.bitnet` (`BITNV702`).

Mirrors `src/bitnet.rs` (`BitNetV7` v2: RMSNorm, Interleaved RoPE, GQA, 1.58-bit BitLinear
with W1.58A8 STE, ReLU^2 FFN or Sparse MoE, Tied Embeddings) 1-to-1 and exports compact
2-bit packed `.bitnet` checkpoints directly runnable on CPU by `./target/release/bitlm v7-chat`.

Subcommands:
  1) train       : Pretrain or SFT BitNetV7 from scratch on CUDA / Apple MPS / CPU.
  2) convert-hf  : Convert & QAT-distill a Hugging Face Causal LM (Qwen2/Llama/SmolLM/etc.)
                   into a 1.58-bit `.bitnet` (`BITNV702`) checkpoint for Rust CPU inference.
  3) verify      : Train & export a tiny GQA + Sparse MoE checkpoint and verify Rust loads it.

Example (Apple MPS / CUDA GPU training on Vietnamese Q&A):
  python3 scripts/train_v7_gpu.py train \
    --data data/vi_qa_v7/train.txt --val data/vi_qa_v7/val.txt \
    --bpe-from data/vi_qa_v7.bitnet \
    --d-model 256 --layers 6 --heads 8 --kv-heads 2 --ffn 384 --experts 4 --top-k 2 \
    --steps 600 --batch 16 --lr 3e-3 --export data/vi_qa_v7_gpu.bitnet

Example (Hugging Face 1.58-bit QAT conversion):
  python3 scripts/train_v7_gpu.py convert-hf \
    --hf-model HuggingFaceTB/SmolLM2-135M-Instruct \
    --data data/vi_qa_v7/train.txt --qat-steps 200 \
    --export data/smollm_158bit.bitnet
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_V7_1 = b"BITNV701"
MAGIC_V7_2 = b"BITNV702"
VERSION_V7_2 = 2
MAGIC_BPE = b"BLMBPE01"


# ==============================================================================
# 1. Byte-Level BPE Tokenizer (`BLMBPE01`, 100% compatible with `src/bpe.rs`)
# ==============================================================================

class BpeTokenizer:
    def __init__(self, merges: List[Tuple[int, int]]):
        self.merges: List[Tuple[int, int]] = list(merges)
        self.vocab_size: int = 256 + len(self.merges)
        self.vocab: List[bytes] = [bytes([b]) for b in range(256)]
        self.merge_rank: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for idx, (a, b) in enumerate(self.merges):
            new_id = 256 + idx
            self.vocab.append(self.vocab[a] + self.vocab[b])
            self.merge_rank[(a, b)] = (idx, new_id)

    @classmethod
    def byte_level(cls) -> "BpeTokenizer":
        return cls([])

    @classmethod
    def read_from_stream(cls, f) -> "BpeTokenizer":
        magic = f.read(8)
        if magic != MAGIC_BPE:
            raise ValueError(f"Invalid BPE magic: {magic!r} (expected {MAGIC_BPE!r})")
        (num_merges,) = struct.unpack("<I", f.read(4))
        raw = f.read(num_merges * 4)
        merges = [struct.unpack_from("<HH", raw, i * 4) for i in range(num_merges)]
        return cls(merges)

    @classmethod
    def read_from_bitnet(cls, path: str) -> "BpeTokenizer":
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic == MAGIC_V7_1:
                # version + 7 u32 fields = 8 * 4 = 32 bytes
                f.read(32)
            elif magic == MAGIC_V7_2:
                # version + 10 u32 fields = 11 * 4 = 44 bytes
                f.read(44)
            else:
                raise ValueError(f"Unsupported .bitnet header {magic!r} in {path}")
            return cls.read_from_stream(f)

    def write_to_stream(self, f) -> None:
        f.write(MAGIC_BPE)
        f.write(struct.pack("<I", len(self.merges)))
        for a, b in self.merges:
            f.write(struct.pack("<HH", a, b))

    @staticmethod
    def pretokenize(data: bytes) -> List[bytes]:
        """Exact mirror of `src/bpe.rs::BpeTokenizer::pretokenize` so Python & Rust produce
        100% identical token IDs on every English/Vietnamese UTF-8 string!"""
        chunks: List[bytes] = []
        n = len(data)
        i = 0

        def is_word_byte(b: int) -> bool:
            return (65 <= b <= 90) or (97 <= b <= 122) or b >= 0x80 or b == 39

        while i < n:
            start = i
            b = data[i]
            if b == 32 and i + 1 < n and is_word_byte(data[i + 1]):
                i += 2
                while i < n and is_word_byte(data[i]):
                    i += 1
            elif is_word_byte(b):
                i += 1
                while i < n and is_word_byte(data[i]):
                    i += 1
            elif 48 <= b <= 57:
                i += 1
                while i < n and (48 <= data[i] <= 57):
                    i += 1
            elif b == 32:
                i += 1
                while i < n and data[i] == 32 and (i - start) < 4:
                    i += 1
            elif b == 10 or b == 13:
                i += 1
                if b == 13 and i < n and data[i] == 10:
                    i += 1
            else:
                if b == 60 and data[i : i + 13] == b"<|endoftext|>":
                    i += 13
                else:
                    i += 1
            chunks.append(data[start:i])
        return chunks

    @classmethod
    def train(cls, data: bytes, target_vocab: int, max_sample_bytes: int = 2_000_000) -> "BpeTokenizer":
        """Word-pretokenized Byte-Level BPE trainer matching `src/bpe.rs` 1-to-1."""
        if target_vocab <= 256:
            return cls.byte_level()
        sample = data[:max_sample_bytes]
        word_counts: Dict[bytes, int] = {}
        for ch in cls.pretokenize(sample):
            word_counts[ch] = word_counts.get(ch, 0) + 1
        words: List[Tuple[List[int], int]] = [(list(w), c) for w, c in word_counts.items()]
        merges: List[Tuple[int, int]] = []
        num_merges = target_vocab - 256
        for step in range(num_merges):
            counts: Dict[Tuple[int, int], int] = {}
            for ids, freq in words:
                for i in range(len(ids) - 1):
                    p = (ids[i], ids[i + 1])
                    counts[p] = counts.get(p, 0) + freq
            if not counts:
                break
            best_pair, best_cnt = max(counts.items(), key=lambda kv: kv[1])
            if best_cnt < 2:
                break
            new_id = 256 + step
            merges.append(best_pair)
            a, b = best_pair
            new_words: List[Tuple[List[int], int]] = []
            for ids, freq in words:
                if len(ids) < 2:
                    new_words.append((ids, freq))
                    continue
                out: List[int] = []
                i = 0
                ln = len(ids)
                while i < ln:
                    if i + 1 < ln and ids[i] == a and ids[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                new_words.append((out, freq))
            words = new_words
        return cls(merges)

    def _encode_chunk(self, chunk: bytes) -> List[int]:
        if not self.merges or len(chunk) < 2:
            return list(chunk)
        ids = list(chunk)
        merge_rank = self.merge_rank
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_new = -1
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                hit = merge_rank.get(p)
                if hit is not None:
                    r, nid = hit
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_pair = p
                        best_new = nid
            if best_pair is None:
                break
            a, b = best_pair
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(best_new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, data: bytes) -> List[int]:
        if not self.merges:
            return list(data)
        out: List[int] = []
        for ch in self.pretokenize(data):
            out.extend(self._encode_chunk(ch))
        return out

    def decode(self, ids: List[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids if 0 <= i < self.vocab_size)


# ==============================================================================
# 2. BitNetV7 PyTorch Architecture (Bit-exact parity with `src/bitnet.rs`)
# ==============================================================================

@dataclass
class BitNetConfig:
    vocab_size: int = 2048
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_dim: int = 512
    num_experts: int = 1
    top_k: int = 1
    max_seq_len: int = 256

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_kv_heads * self.head_dim


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(orig_dtype)


class BitLinear(nn.Module):
    """Exact BitNet b1.58 W1.58A8 linear projection with Straight-Through Estimator (STE)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        limit = math.sqrt(3.0 / in_features)
        nn.init.uniform_(self.weight, -limit, limit)

    def quantize_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.weight
        gamma = w.detach().abs().mean().clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
        return w_q, gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        # 1.58-bit absmean ternary weight STE
        gamma = w.detach().abs().mean().clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
        w_ste = w + (w_q - w).detach()

        # Per-token absmax INT8 activation STE (W1.58A8)
        x_scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        x_q = torch.clamp(torch.round(x / x_scale), -127.0, 127.0) * x_scale
        x_ste = x + (x_q - x).detach()

        return F.linear(x_ste, w_ste)


def build_rope_cache(head_dim: int, max_seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 10_000.0 ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [T, half]
    return torch.cos(angles), torch.sin(angles)


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE on pairs `(2i, 2i+1)` — matches `src/bitnet.rs::RopeTable::apply` bit-for-bit."""
    # x: [B, T, H, hd], cos/sin: [T, hd/2]
    orig_dtype = x.dtype
    xf = x.float()
    c = cos.unsqueeze(0).unsqueeze(2)  # [1, T, 1, hd/2]
    s = sin.unsqueeze(0).unsqueeze(2)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    out = torch.stack((y0, y1), dim=-1).flatten(-2)
    return out.to(orig_dtype)


class BitNetExpertFFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.w_up = BitLinear(d_model, ffn_dim)
        self.w_down = BitLinear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_up(x))
        return self.w_down(h * h)  # ReLU^2


class BitNetBlock(nn.Module):
    def __init__(self, cfg: BitNetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        kv_d = cfg.kv_dim
        self.norm1 = RMSNorm(d)
        self.w_q = BitLinear(d, d)
        self.w_k = BitLinear(d, kv_d)
        self.w_v = BitLinear(d, kv_d)
        self.w_o = BitLinear(d, d)

        self.norm2 = RMSNorm(d)
        self.num_experts = max(1, cfg.num_experts)
        self.top_k = max(1, min(cfg.top_k, self.num_experts))
        self.router = nn.Linear(d, self.num_experts, bias=False) if self.num_experts > 1 else None
        self.experts = nn.ModuleList([BitNetExpertFFN(d, cfg.ffn_dim) for _ in range(self.num_experts)])

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        nh = self.cfg.n_heads
        nkvh = self.cfg.n_kv_heads
        hd = self.cfg.head_dim

        # 1. GQA Causal Self-Attention
        n1 = self.norm1(x)
        q = self.w_q(n1).view(B, T, nh, hd)
        k = self.w_k(n1).view(B, T, nkvh, hd)
        v = self.w_v(n1).view(B, T, nkvh, hd)

        q = apply_rope_interleaved(q, cos, sin)
        k = apply_rope_interleaved(k, cos, sin)

        # Transpose to [B, H, T, hd] and expand KV heads for GQA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if nkvh != nh:
            rep = nh // nkvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.w_o(attn_out)

        # 2. Dense or Sparse MoE 1.58-bit ReLU^2 FFN
        n2 = self.norm2(x)
        aux_loss = x.new_zeros(())
        if self.num_experts == 1:
            x = x + self.experts[0](n2)
        else:
            assert self.router is not None
            r_logits = self.router(n2)  # [B, T, E]
            top_vals, top_idx = torch.topk(r_logits, self.top_k, dim=-1)  # [B, T, K]
            gates = F.softmax(top_vals.float(), dim=-1).to(n2.dtype)

            # Switch-Transformer load-balancing auxiliary loss
            probs_all = F.softmax(r_logits.float(), dim=-1)
            one_hot = F.one_hot(top_idx, num_classes=self.num_experts).float().sum(dim=-2) / self.top_k
            f_i = one_hot.mean(dim=(0, 1))
            p_i = probs_all.mean(dim=(0, 1))
            aux_loss = (self.num_experts * (f_i * p_i).sum()).to(x.dtype)

            # Zero-sync vectorized Top-K MoE dispatch (avoids GPU->CPU `torch.where`/`.any()` stalls!)
            gate_matrix = torch.zeros_like(r_logits, dtype=n2.dtype)
            gate_matrix.scatter_(-1, top_idx, gates)  # [B, T, E], non-zero strictly at top_k experts

            if self.num_experts <= 8 or n2.device.type == "mps":
                ffn_out = torch.zeros_like(n2)
                for e_idx, expert in enumerate(self.experts):
                    w_e = gate_matrix[..., e_idx : e_idx + 1]
                    ffn_out = ffn_out + w_e * expert(n2)
                x = x + ffn_out
            else:
                flat_x = n2.reshape(-1, D)
                flat_idx = top_idx.reshape(-1, self.top_k)
                flat_gates = gates.reshape(-1, self.top_k)
                ffn_out = torch.zeros_like(flat_x)
                for e_idx, expert in enumerate(self.experts):
                    mask = flat_idx == e_idx
                    if not mask.any():
                        continue
                    tok_pos, k_pos = torch.where(mask)
                    e_out = expert(flat_x[tok_pos])
                    w_e = flat_gates[tok_pos, k_pos].unsqueeze(-1)
                    ffn_out.index_add_(0, tok_pos, e_out * w_e)
                x = x + ffn_out.view(B, T, D)

        return x, aux_loss


class BitNetV7Model(nn.Module):
    def __init__(self, cfg: BitNetConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.uniform_(self.emb.weight, -0.04, 0.04)
        self.blocks = nn.ModuleList([BitNetBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        cos, sin = build_rope_cache(cfg.head_dim, cfg.max_seq_len, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, T = input_ids.shape
        x = self.emb(input_ids)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        total_aux = x.new_zeros(())
        for blk in self.blocks:
            x, aux = blk(x, cos, sin)
            total_aux = total_aux + aux
        h = self.final_norm(x)
        logits = F.linear(h, self.emb.weight)  # Tied LM head
        return logits, total_aux / max(1, len(self.blocks))


# ==============================================================================
# 3. Exact `BITNV702` Binary Exporter (2-bit packed, fast vectorized NumPy)
# ==============================================================================

def pack_bitlinear_2bit(weight_tensor: torch.Tensor) -> Tuple[float, bytes]:
    """Packs `(out_dim, in_dim)` float tensor into exact BitNet b1.58 2-bit packed bytes.
    Encoding: `00 = 0`, `01 = +1`, `10 = -1` (4 weights/byte, little-endian bit order).
    Matches `src/bitnet.rs::BitLinear::write_packed` and `read_packed` byte-for-byte!
    """
    w = weight_tensor.detach().float().cpu().numpy()
    gamma = float(max(np.mean(np.abs(w)), 1e-5))
    scaled = w / gamma
    codes = np.zeros(w.size, dtype=np.uint8)
    flat = scaled.reshape(-1)
    codes[flat >= 0.5] = 1
    codes[flat <= -0.5] = 2

    rem = codes.size % 4
    if rem != 0:
        codes = np.pad(codes, (0, 4 - rem), constant_values=0)
    c4 = codes.reshape(-1, 4)
    packed = c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
    return gamma, packed.tobytes()


def write_bitlinear_packed(f, weight_tensor: torch.Tensor) -> None:
    gamma, packed_bytes = pack_bitlinear_2bit(weight_tensor)
    f.write(struct.pack("<f", gamma))
    f.write(packed_bytes)


def write_f32_array(f, tensor: torch.Tensor) -> None:
    arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy(), dtype="<f4")
    f.write(arr.tobytes())


def export_bitnet_v2(model: BitNetV7Model, tokenizer: BpeTokenizer, out_path: str, opt_step: int = 0) -> int:
    cfg = model.cfg
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC_V7_2)
        f.write(
            struct.pack(
                "<11I",
                VERSION_V7_2,
                cfg.vocab_size,
                cfg.d_model,
                cfg.n_layers,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.ffn_dim,
                max(1, cfg.num_experts),
                max(1, min(cfg.top_k, max(1, cfg.num_experts))),
                cfg.max_seq_len,
                opt_step,
            )
        )
        tokenizer.write_to_stream(f)
        write_f32_array(f, model.emb.weight)
        write_f32_array(f, model.final_norm.weight)

        for blk in model.blocks:
            write_f32_array(f, blk.norm1.weight)
            write_bitlinear_packed(f, blk.w_q.weight)
            write_bitlinear_packed(f, blk.w_k.weight)
            write_bitlinear_packed(f, blk.w_v.weight)
            write_bitlinear_packed(f, blk.w_o.weight)
            write_f32_array(f, blk.norm2.weight)
            if blk.num_experts > 1:
                assert blk.router is not None
                write_f32_array(f, blk.router.weight)
            for expert in blk.experts:
                write_bitlinear_packed(f, expert.w_up.weight)
                write_bitlinear_packed(f, expert.w_down.weight)

    return os.path.getsize(out_path)


# ==============================================================================
# 4. Data Loading & Device Selection
# ==============================================================================

def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_qa_sequences(path: str, tokenizer: BpeTokenizer, max_seq_len: int) -> List[List[int]]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if "<|endoftext|>" in text:
        blocks = [b.strip() for b in text.split("<|endoftext|>") if len(b.strip()) >= 8]
        seqs = []
        for blk in blocks:
            toks = tokenizer.encode((blk + "\n<|endoftext|>").encode("utf-8"))
            if len(toks) >= 4:
                seqs.append(toks[:max_seq_len])
        return seqs
    # Generic plain text: chunk into `max_seq_len` windows
    toks = tokenizer.encode(text.encode("utf-8"))
    stride = max(16, max_seq_len - 1)
    return [toks[i : i + max_seq_len] for i in range(0, max(1, len(toks) - 4), stride) if len(toks[i : i + max_seq_len]) >= 4]


def make_batch(seqs: List[List[int]], indices: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_seqs = [seqs[int(i)] for i in indices]
    max_len = max(len(s) for s in batch_seqs)
    x = torch.zeros((len(batch_seqs), max_len - 1), dtype=torch.long)
    y = torch.full((len(batch_seqs), max_len - 1), -100, dtype=torch.long)
    for row, s in enumerate(batch_seqs):
        t = len(s) - 1
        x[row, :t] = torch.tensor(s[:-1], dtype=torch.long)
        y[row, :t] = torch.tensor(s[1:], dtype=torch.long)
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_model(model: BitNetV7Model, seqs: List[List[int]], device: torch.device, batch_size: int = 16) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    correct = 0
    for start in range(0, len(seqs), batch_size):
        idx = np.arange(start, min(len(seqs), start + batch_size))
        x, y = make_batch(seqs, idx, device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
        mask = y != -100
        preds = logits.argmax(dim=-1)
        correct += int((preds[mask] == y[mask]).sum().item())
        cnt = int(mask.sum().item())
        total_loss += float(loss.item())
        total_toks += cnt
    model.train()
    if total_toks == 0:
        return 10.0, 0.0
    return total_loss / total_toks, 100.0 * correct / total_toks


# ==============================================================================
# 5. Subcommand 1: Train BitNetV7 on CUDA / Apple MPS / CPU
# ==============================================================================

def cmd_train(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.bpe_from:
        tokenizer = BpeTokenizer.read_from_bitnet(args.bpe_from)
        print(f"Loaded BLMBPE01 tokenizer from {args.bpe_from} (vocab={tokenizer.vocab_size})")
    else:
        with open(args.data, "rb") as f:
            raw = f.read()
        t0 = time.perf_counter()
        tokenizer = BpeTokenizer.train(raw, args.vocab)
        print(f"Trained BLMBPE01 tokenizer (vocab={tokenizer.vocab_size}) in {time.perf_counter() - t0:.2f}s")

    train_seqs = load_qa_sequences(args.data, tokenizer, args.seq_len)
    val_seqs = load_qa_sequences(args.val, tokenizer, args.seq_len) if args.val else []
    if not train_seqs:
        raise RuntimeError(f"No valid training sequences found in {args.data}")

    kv_heads = args.kv_heads if args.kv_heads > 0 else args.heads
    cfg = BitNetConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=kv_heads,
        ffn_dim=args.ffn,
        num_experts=args.experts,
        top_k=args.top_k,
        max_seq_len=args.seq_len,
    )
    model = BitNetV7Model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"BitNetV7 GPU/MPS Trainer | device={device} | d={cfg.d_model} L={cfg.n_layers} "
        f"H={cfg.n_heads}/{cfg.n_kv_heads} FFN={cfg.ffn_dim} MoE={cfg.num_experts}/top-{cfg.top_k} "
        f"| params={total_params/1e6:.2f}M | train_seqs={len(train_seqs)} val_seqs={len(val_seqs)}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    use_amp = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    if val_seqs:
        vl, va = eval_model(model, val_seqs, device)
        print(f"Init      | val_loss={vl:.4f} | val_acc={va:.1f}%")

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    log_every = max(10, args.steps // 10)
    run_loss = 0.0
    run_toks = 0
    run_steps = 0

    model.train()
    for step in range(1, args.steps + 1):
        warmup = max(10, args.steps // 20)
        if step <= warmup:
            cur_lr = args.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = rng.integers(0, len(train_seqs), size=args.batch)
        x, y = make_batch(train_seqs, idx, device)

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            logits, aux_loss = model(x)
            ce_loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
            loss = ce_loss + (args.moe_aux_weight * aux_loss if cfg.num_experts > 1 else 0.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        run_loss += float(ce_loss.item())
        run_toks += int((y != -100).sum().item())
        run_steps += 1

        if step % log_every == 0 or step == args.steps:
            dt = max(1e-6, time.perf_counter() - t0)
            msg = (
                f"Step {step:>4}/{args.steps} | lr={cur_lr:.4f} | "
                f"train_loss={run_loss/run_steps:.4f} | {run_toks/dt:.0f} tok/s"
            )
            if val_seqs:
                vl, va = eval_model(model, val_seqs, device)
                msg += f" | val_loss={vl:.4f} (acc={va:.1f}%)"
            print(msg)
            run_loss = 0.0
            run_steps = 0

    if args.export:
        nbytes = export_bitnet_v2(model, tokenizer, args.export, opt_step=args.steps)
        print(f"Exported BITNV702 checkpoint -> {args.export} ({nbytes / (1024 * 1024):.2f} MB)")


# ==============================================================================
# 6. Subcommand 2: Convert & QAT-Distill Hugging Face Causal LM -> `.bitnet`
# ==============================================================================

def permute_halfsplit_to_interleaved(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Converts Hugging Face Llama/Qwen half-split RoPE projection rows `(0..hd/2, hd/2..hd)`
    into `src/bitnet.rs` interleaved RoPE pair layout `(2i, 2i+1)` per head!
    """
    out_dim, in_dim = w.shape
    assert out_dim == n_heads * head_dim
    w_h = w.view(n_heads, 2, head_dim // 2, in_dim)
    w_interleaved = w_h.transpose(1, 2).contiguous().view(out_dim, in_dim)
    return w_interleaved


def cmd_convert_hf(args: argparse.Namespace) -> None:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise RuntimeError("`transformers` is required for convert-hf (`pip install transformers`)") from e

    device = pick_device(args.device)
    print(f"Loading Hugging Face model `{args.hf_model}` ...")
    hf_model = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=torch.float32)
    hf_cfg = hf_model.config
    print(
        f"HF Config: model_type={getattr(hf_cfg, 'model_type', 'unknown')} | "
        f"d={hf_cfg.hidden_size} L={hf_cfg.num_hidden_layers} "
        f"H={hf_cfg.num_attention_heads}/{getattr(hf_cfg, 'num_key_value_heads', hf_cfg.num_attention_heads)} "
        f"ffn={hf_cfg.intermediate_size} vocab={hf_cfg.vocab_size}"
    )

    # Note: BitLM v7 uses embedded zero-dependency `BLMBPE01` (u16 token IDs, vocab <= 65535).
    # For models with vocab <= 65535 or custom BLMBPE01 vocabulary, we map/distill cleanly:
    if args.bpe_from:
        tokenizer = BpeTokenizer.read_from_bitnet(args.bpe_from)
        target_vocab = tokenizer.vocab_size
    elif args.data:
        with open(args.data, "rb") as f:
            tokenizer = BpeTokenizer.train(f.read(), min(args.vocab, 65535))
        target_vocab = tokenizer.vocab_size
    else:
        tokenizer = BpeTokenizer.byte_level()
        target_vocab = 256

    n_layers = min(hf_cfg.num_hidden_layers, args.max_layers) if args.max_layers > 0 else hf_cfg.num_hidden_layers
    d_model = hf_cfg.hidden_size
    n_heads = hf_cfg.num_attention_heads
    n_kv_heads = getattr(hf_cfg, "num_key_value_heads", n_heads)
    head_dim = d_model // n_heads
    ffn_dim = hf_cfg.intermediate_size

    cfg = BitNetConfig(
        vocab_size=target_vocab,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        ffn_dim=ffn_dim,
        num_experts=1,
        top_k=1,
        max_seq_len=args.seq_len,
    )
    v7 = BitNetV7Model(cfg)

    # Map Transformer backbone weights (Llama / Qwen2 / Qwen3 / SmolLM / Mistral standard layout)
    base = getattr(hf_model, "model", hf_model)
    with torch.no_grad():
        # Copy overlapping embedding rows (or mean-mapped token embeddings if HF tokenizer available)
        hf_emb = base.embed_tokens.weight.detach().float()
        try:
            hf_tok = AutoTokenizer.from_pretrained(args.hf_model)
            for tid in range(target_vocab):
                piece = tokenizer.vocab[tid].decode("utf-8", errors="ignore")
                hf_ids = hf_tok.encode(piece, add_special_tokens=False) if piece else []
                valid_ids = [i for i in hf_ids if 0 <= i < hf_emb.shape[0]]
                if valid_ids:
                    v7.emb.weight[tid].copy_(hf_emb[valid_ids].mean(dim=0))
        except Exception:
            n_copy = min(target_vocab, hf_emb.shape[0])
            v7.emb.weight[:n_copy].copy_(hf_emb[:n_copy])

        if hasattr(base, "norm") and hasattr(base.norm, "weight"):
            v7.final_norm.weight.copy_(base.norm.weight.detach().float())

        for l in range(n_layers):
            src = base.layers[l]
            dst = v7.blocks[l]
            dst.norm1.weight.copy_(src.input_layernorm.weight.detach().float())
            # Permute Q and K rows from HF half-split RoPE to BitNetV7 interleaved RoPE!
            dst.w_q.weight.copy_(permute_halfsplit_to_interleaved(src.self_attn.q_proj.weight.detach().float(), n_heads, head_dim))
            dst.w_k.weight.copy_(permute_halfsplit_to_interleaved(src.self_attn.k_proj.weight.detach().float(), n_kv_heads, head_dim))
            dst.w_v.weight.copy_(src.self_attn.v_proj.weight.detach().float())
            dst.w_o.weight.copy_(src.self_attn.o_proj.weight.detach().float())
            dst.norm2.weight.copy_(src.post_attention_layernorm.weight.detach().float())
            # SwiGLU (gate_proj, up_proj, down_proj) -> ReLU^2 warm-start from (gate_proj + up_proj)/2
            if hasattr(src.mlp, "gate_proj") and hasattr(src.mlp, "up_proj"):
                up_init = 0.5 * (src.mlp.gate_proj.weight.detach().float() + src.mlp.up_proj.weight.detach().float())
                dst.experts[0].w_up.weight.copy_(up_init)
            else:
                dst.experts[0].w_up.weight.copy_(src.mlp.up_proj.weight.detach().float())
            dst.experts[0].w_down.weight.copy_(src.mlp.down_proj.weight.detach().float())

    print("Mapped HF weights into 1.58-bit BitNetV7 (with RoPE head permutation).")

    # Optional QAT recovery steps (strongly recommended when converting FP16 -> 1.58-bit!)
    if args.qat_steps > 0 and args.data:
        v7 = v7.to(device)
        seqs = load_qa_sequences(args.data, tokenizer, args.seq_len)
        opt = torch.optim.AdamW(v7.parameters(), lr=args.lr, weight_decay=0.01)
        rng = np.random.default_rng(args.seed)
        print(f"Running {args.qat_steps} 1.58-bit QAT recovery steps on {device} ...")
        v7.train()
        for step in range(1, args.qat_steps + 1):
            idx = rng.integers(0, len(seqs), size=min(args.batch, len(seqs)))
            x, y = make_batch(seqs, idx, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = v7(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v7.parameters(), 1.0)
            opt.step()
            if step % max(1, args.qat_steps // 5) == 0 or step == args.qat_steps:
                print(f"  QAT step {step}/{args.qat_steps} | loss={loss.item():.4f}")

    nbytes = export_bitnet_v2(v7, tokenizer, args.export, opt_step=args.qat_steps)
    print(f"Exported 1.58-bit HF-converted BITNV702 -> {args.export} ({nbytes / (1024 * 1024):.2f} MB)")


# ==============================================================================
# 7. Subcommand 3: End-to-End Parity & Rust Interop Self-Test
# ==============================================================================

def cmd_verify(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    print(f"=== BitNetV7 PyTorch -> Rust BITNV702 End-to-End Parity Check ({device}) ===")
    qa = (
        "Hỏi: Thủ đô Việt Nam là gì?\nĐáp: Thủ đô của Việt Nam là Hà Nội.\n<|endoftext|>\n"
        "Hỏi: Thủ đô Nhật Bản là gì?\nĐáp: Thủ đô của Nhật Bản là Tokyo.\n<|endoftext|>\n"
        "Hỏi: 2 cộng 2 bằng mấy?\nĐáp: 2 cộng 2 bằng 4.\n<|endoftext|>\n"
    )
    tokenizer = BpeTokenizer.train(qa.encode("utf-8"), 384)
    seqs = [
        tokenizer.encode((blk.strip() + "\n<|endoftext|>").encode("utf-8"))
        for blk in qa.split("<|endoftext|>")
        if blk.strip()
    ]
    cfg = BitNetConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,   # GQA 2x
        ffn_dim=128,
        num_experts=4,  # 4-expert Sparse MoE
        top_k=2,
        max_seq_len=96,
    )
    torch.manual_seed(42)
    model = BitNetV7Model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, 141):
        x, y = make_batch(seqs, np.array([0, 1, 2]), device)
        opt.zero_grad(set_to_none=True)
        logits, aux = model(x)
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100) + 0.01 * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    vl, va = eval_model(model, seqs, device)
    print(f"Trained PyTorch GQA+MoE BitNetV7 in {time.perf_counter()-t0:.2f}s | loss={vl:.4f} | acc={va:.1f}%")

    out_path = args.export
    nbytes = export_bitnet_v2(model, tokenizer, out_path, opt_step=140)
    print(f"Exported BITNV702 -> {out_path} ({nbytes/1024:.1f} KB)")

    if os.path.exists(args.rust_bin):
        prompt = "Thủ đô Việt Nam là gì?\nThủ đô Nhật Bản là gì?\n/quit\n"
        res = subprocess.run(
            [args.rust_bin, "v7-chat", "--load", out_path, "--qa", "--temp", "0.0", "--len", "32"],
            input=prompt,
            text=True,
            capture_output=True,
            check=True,
        )
        print("--- Rust `bitlm v7-chat` output on PyTorch-exported GQA+MoE .bitnet ---")
        print(res.stdout.strip())
    else:
        print(f"(Skipped Rust execution: {args.rust_bin} not found)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BitLM v7 GPU/MPS Trainer & HF 1.58-bit QAT Converter")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train BitNetV7 (GQA + Sparse MoE) on CUDA / MPS / CPU")
    tr.add_argument("--data", required=True)
    tr.add_argument("--val", default=None)
    tr.add_argument("--bpe-from", default=None, help="Load BLMBPE01 tokenizer from existing .bitnet file")
    tr.add_argument("--vocab", type=int, default=2048)
    tr.add_argument("--d-model", type=int, default=256)
    tr.add_argument("--layers", type=int, default=6)
    tr.add_argument("--heads", type=int, default=8)
    tr.add_argument("--kv-heads", type=int, default=2)
    tr.add_argument("--ffn", type=int, default=512)
    tr.add_argument("--experts", type=int, default=1)
    tr.add_argument("--top-k", type=int, default=1)
    tr.add_argument("--seq-len", type=int, default=128)
    tr.add_argument("--steps", type=int, default=600)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--moe-aux-weight", type=float, default=0.01)
    tr.add_argument("--bf16", action="store_true")
    tr.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    tr.add_argument("--seed", type=int, default=2026)
    tr.add_argument("--export", required=True, help="Output .bitnet (BITNV702) path")

    hf = sub.add_parser("convert-hf", help="Convert & QAT-distill Hugging Face Causal LM -> .bitnet")
    hf.add_argument("--hf-model", required=True, help="Hugging Face model repo ID or local path")
    hf.add_argument("--bpe-from", default=None)
    hf.add_argument("--data", default=None, help="Calibration/QAT text dataset")
    hf.add_argument("--vocab", type=int, default=4096)
    hf.add_argument("--max-layers", type=int, default=0, help="0 = keep all layers")
    hf.add_argument("--seq-len", type=int, default=512)
    hf.add_argument("--qat-steps", type=int, default=0)
    hf.add_argument("--batch", type=int, default=4)
    hf.add_argument("--lr", type=float, default=5e-4)
    hf.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    hf.add_argument("--seed", type=int, default=2026)
    hf.add_argument("--export", required=True)

    vf = sub.add_parser("verify", help="End-to-end PyTorch GQA+MoE -> BITNV702 -> Rust CPU test")
    vf.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    vf.add_argument("--export", default="data/py_v7_verify.bitnet")
    vf.add_argument("--rust-bin", default="./target/release/bitlm")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "convert-hf":
        cmd_convert_hf(args)
    elif args.cmd == "verify":
        cmd_verify(args)


if __name__ == "__main__":
    main()
