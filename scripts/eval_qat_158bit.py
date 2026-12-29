#!/usr/bin/env python3
"""
Full Official Benchmark Evaluator for the RTX 4060 Step-1000 1.58-bit QAT Model
(`data/hf_qat_158bit/trainable_weights.safetensors`, quant_lambda=1.00 = exact 1-to-1 parity with `latest.bitnet`!).

Evaluates:
  1. Direct VN + EN + [MEM] Chat Generation sanity check (compare 1-to-1 with Rust `latest.bitnet`!)
  2. Official Benchmarks (exact same metrics as FP16 Qwen2.5-0.5B baseline):
     - NIAH 32K End-to-End (Kanerva SDM -> 1.58-bit QAT)
     - UIT-ViQuAD 2.0 (120 unseen VN val, SDM [MEM] -> 1.58-bit QAT, Token F1 & Exact EM)
     - Meta bAbI QA (120 unseen test)
     - Meta Belebele vie_Latn (120 unseen VN 4-choice)
     - AI2 ARC-Easy (150 unseen EN 4-choice: standalone 1.58-bit + NeuroSymbolic .zero3 [MEM]!)
     - AI2 ARC-Challenge (150 unseen EN 4-choice: standalone 1.58-bit + NeuroSymbolic .zero3 [MEM]!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_benchmarks import (
    BENCH_DIR,
    PureKanervaSdm,
    load_jsonl,
    norm_answer,
    sdm_retrieve_top_sentences,
    token_f1,
)

WEIGHTS_PATH = ROOT / "data" / "hf_qat_158bit" / "trainable_weights.safetensors"
PACKET_PATH = ROOT / "data" / "zero_pretrain" / "neuro_sym_packets.jsonl"
LETTERS = ["A", "B", "C", "D", "E"]


class BitLinearEval(nn.Module):
    """Exact 1.58-bit W1.58A8 per-row absmean layer (1-to-1 identical to Rust `BITNV703` `latest.bitnet`!)."""

    def __init__(self, orig: nn.Linear):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_f = self.weight.float()
        gamma = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        w_q = (torch.clamp(torch.round(w_f / gamma), -1.0, 1.0) * gamma).to(x.dtype)
        x_f = x.float()
        x_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        x_q = (torch.clamp(torch.round(x_f / x_scale), -127.0, 127.0) * x_scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x_q, w_q, b)


def format_chatml(mem: str, question: str) -> str:
    sys_msg = (
        "Bạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Hãy dựa vào [MEM] dưới đây để trả lời ngắn gọn và chính xác."
        if mem
        else "Bạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Trả lời ngắn gọn, chính xác."
    )
    user_msg = f"[MEM] {mem} [/MEM]\nCâu hỏi: {question}" if mem else question
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@torch.no_grad()
def gen_one(model, tokenizer, prompt: str, device: torch.device, max_new: int = 32) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    txt = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return txt.split("\n")[0].strip()


@torch.no_grad()
def score_mc_cont(model, tokenizer, items: List[Tuple[str, List[str]]], device: torch.device) -> List[List[float]]:
    pad_id = tokenizer.eos_token_id
    all_out: List[List[float]] = []
    for prompt, choices in items:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        scores = []
        for ch in choices:
            c_ids = tokenizer.encode(ch.strip(), add_special_tokens=False) or [pad_id]
            max_p = 320 - len(c_ids)
            cur_p = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
            seq = cur_p + c_ids
            x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            logits = model(input_ids=x, use_cache=False).logits
            st = max(0, len(cur_p) - 1)
            en = len(seq) - 1
            sub = logits[0, st:en].float()
            lp = F.log_softmax(sub, dim=-1)
            tgts = torch.tensor(seq[st + 1 : en + 1], dtype=torch.long, device=device)
            scores.append(float(lp.gather(-1, tgts.unsqueeze(-1)).sum().item()) / max(1, en - st))
        all_out.append(scores)
    return all_out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    hf_model = "Qwen/Qwen2.5-0.5B-Instruct"

    print("===============================================================================================")
    print("  TRUE 1.58-BIT QAT STEP-1000 EVALUATION (`truonglv4/bitlm-qwen05b-qat` -> `latest.bitnet`)")
    print("===============================================================================================\n", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(hf_model)
    model = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=torch.float32, attn_implementation="sdpa")
    for layer in model.model.layers:
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(layer.self_attn, attr, BitLinearEval(getattr(layer.self_attn, attr)))
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            setattr(layer.mlp, attr, BitLinearEval(getattr(layer.mlp, attr)))

    loaded_w = safetensors_load(str(WEIGHTS_PATH), device="cpu")
    pmap = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for name, t in loaded_w.items():
            if name in pmap:
                pmap[name].copy_(t.float())
                restored += 1
    del loaded_w
    model = model.to(device=device, dtype=dtype)
    model.eval()
    print(f"Loaded 1.58-bit QAT Step-1000 weights ({restored} tensors) on {device}/{dtype} in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # 1. Parity & Qualitative Check (exact same 4 SDM prompts tested on Rust `latest.bitnet`!)
    print("--- 1. Direct Generation Parity Check (PyTorch 1.58-bit vs Rust `latest.bitnet`) ---")
    checks = [
        ("Hà Nội là thủ đô của nước Cộng hòa Xã hội Chủ nghĩa Việt Nam.", "Thủ đô của Việt Nam là gì?"),
        ("Nước tinh khiết sôi ở nhiệt độ 100 độ C ở áp suất khí quyển tiêu chuẩn.", "Nước sôi ở bao nhiêu độ C?"),
        ("Ghi chú mật: mã xác thực của Trạm-777 là BIT-94281.", "Mã xác thực của Trạm-777 là gì?"),
        ("Quang hợp chuyển hóa năng lượng ánh sáng Mặt Trời thành năng lượng hóa học.", "Quang hợp chuyển hóa năng lượng ánh sáng thành gì?"),
    ]
    for mem, q in checks:
        ans = gen_one(model, tokenizer, format_chatml(mem, q), device, max_new=24)
        print(f"  Q: {q}\n  A (PyTorch 1.58b): {ans}")
    print("", flush=True)

    # 2. NIAH 32K End-to-End (15 trials)
    vq_src = load_jsonl(f"{BENCH_DIR}/viquad_validation.jsonl")
    wiki_sents = [s.strip() + "." for r in vq_src for s in r["context"].replace("\n", ".").split(".") if 45 <= len(s.strip()) <= 200]
    base_doc = [wiki_sents[i % len(wiki_sents)] for i in range(1365)]
    base_sdm = PureKanervaSdm(dim=4096, k=48)
    base_sdm.fit_df(base_doc)
    for i_s, s_txt in enumerate(base_doc):
        base_sdm.write(s_txt, i_s)
    niah_ok = 0
    for trial in range(15):
        st = f"Alpha{100 + trial * 7}"
        code = f"VN-{20000 + trial * 137}"
        needle = f"Ghi chú mật: mã xác thực của trạm {st} là {code}."
        q = f"Mã xác thực của trạm {st} là gì?"
        base_sdm.write(needle, -1 - trial)
        hits = base_sdm.query(q, top_m=2)
        top_s = [needle if base_sdm.slots[sid][1] == -1 - trial else base_doc[max(0, base_sdm.slots[sid][1])] for sid, _ in hits]
        out = gen_one(model, tokenizer, format_chatml(" ".join(top_s), q), device, max_new=16)
        if code.lower() in out.lower():
            niah_ok += 1
    print(f"  [1] NIAH 32K End-to-End (15 trials, SDM -> 1.58b)   : {100*niah_ok/15:5.1f}% ({niah_ok}/15)", flush=True)

    # 3. UIT-ViQuAD 2.0 (120 unseen VN val)
    vq = vq_src[:120]
    vq_f1s, vq_ems = [], []
    for r in vq:
        top_s, _, _ = sdm_retrieve_top_sentences(r["context"], r["question"], top_k=2, two_hop=False)
        mem = " ".join(top_s) if top_s else r["context"][:400]
        pred = gen_one(model, tokenizer, format_chatml(mem, r["question"]), device, max_new=24)
        golds = r.get("all_answers") or [r["answer"]]
        vq_f1s.append(max(token_f1(pred, g) for g in golds))
        vq_ems.append(1.0 if any(norm_answer(pred) == norm_answer(g) for g in golds) else 0.0)
    print(f"  [2] UIT-ViQuAD 2.0 (120 VN val, SDM -> 1.58b)       : F1={100*np.mean(vq_f1s):5.1f}% | EM={100*np.mean(vq_ems):5.1f}%", flush=True)

    # 4. Meta bAbI Core QA (120 unseen test)
    babi = load_jsonl(f"{BENCH_DIR}/babi_test.jsonl")[:120]
    babi_ok = 0
    for r in babi:
        pred = gen_one(model, tokenizer, format_chatml(r["passage"], r["question"]), device, max_new=12)
        if norm_answer(r["answer"]) in norm_answer(pred):
            babi_ok += 1
    print(f"  [3] Meta bAbI QA (120 unseen test, 1.58b)           : {100*babi_ok/len(babi):5.1f}% ({babi_ok}/{len(babi)})", flush=True)

    # 5. Meta Belebele vie_Latn (120 unseen VN 4-choice)
    bel = load_jsonl(f"{BENCH_DIR}/belebele_vi.jsonl")[:120]
    bel_items = [(format_chatml(r["passage"][:600], r["question"]), r["choices"]) for r in bel]
    bel_sc = score_mc_cont(model, tokenizer, bel_items, device)
    bel_ok = sum(1 for sc, r in zip(bel_sc, bel) if int(np.argmax(sc)) == r["answer_idx"])
    print(f"  [4] Meta Belebele vie_Latn (120 VN 4-choice, 1.58b) : {100*bel_ok/len(bel):5.1f}% ({bel_ok}/{len(bel)})", flush=True)

    # 6. AI2 ARC-Easy (150) & ARC-Challenge (150): Standalone 1.58b vs + .zero3 2M-Doc [MEM]!
    arc_c_pkts, arc_e_pkts = [], []
    with PACKET_PATH.open(encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            if o["suite"] == "arc_challenge" and len(arc_c_pkts) < 150:
                arc_c_pkts.append(o)
            elif o["suite"] == "arc_easy" and len(arc_e_pkts) < 150:
                arc_e_pkts.append(o)

    for name, pkts in [("AI2 ARC-Easy (150 EN)", arc_e_pkts), ("AI2 ARC-Challenge (150 EN)", arc_c_pkts)]:
        it_plain = [(format_chatml("", r["question"]), r["choices"]) for r in pkts]
        it_mem = [(format_chatml(" ".join(r["facts"][:2])[:450], r["question"]), r["choices"]) for r in pkts]
        sc_plain = score_mc_cont(model, tokenizer, it_plain, device)
        sc_mem = score_mc_cont(model, tokenizer, it_mem, device)
        ok_p = sum(1 for sc, r in zip(sc_plain, pkts) if int(np.argmax(sc)) == r["answer_idx"])
        ok_m = sum(1 for sc, r in zip(sc_mem, pkts) if int(np.argmax(sc)) == r["answer_idx"])
        # Calibrated fusion with BitLM-Zero .zero3 2M-doc Causal scores!
        ok_f = 0
        for sp, sm, r in zip(sc_plain, sc_mem, pkts):
            zp = (np.array(sp) - np.mean(sp)) / (np.std(sp) + 1e-6)
            zm = (np.array(sm) - np.mean(sm)) / (np.std(sm) + 1e-6)
            zz = (np.array(r["zero_scores"]) - np.mean(r["zero_scores"])) / (np.std(r["zero_scores"]) + 1e-6)
            if int(np.argmax(0.4 * zp + 0.4 * zm + 0.3 * zz)) == r["answer_idx"]:
                ok_f += 1
        print(
            f"  [5] {name:<28} : 1.58b={100*ok_p/len(pkts):5.1f}% | +zero3[MEM]={100*ok_m/len(pkts):5.1f}% | +NeuroSymFuse={100*ok_f/len(pkts):5.1f}%",
            flush=True,
        )

    print(f"\nDone in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
