#!/usr/bin/env python3
"""
BitLM Combo Vang Scientific A/B/C/D Ablation (`1.58-bit` vs `ParetoQ 2.0-bit` vs `Combo Vang 2g`).

Designed to run cleanly on:
  - 1x NVIDIA RTX 4060 (8 GB VRAM) / RTX 4090 / A100 (`--device cuda`, ~2-4 min for 100-step KL+CE QAT!)
  - Apple Silicon MPS (`--device mps`) or CPU (`--device cpu`)

Zero manual dataset setup required:
  - Uses `--data-dir` (`data/qat_en_vi_code/{calib,train,val}.jsonl`) if present.
  - Otherwise automatically downloads a balanced EN + VI + Code sample from HuggingFace `datasets`
    (with an offline built-in fallback if network is unavailable).

Usage on RTX 4060 (8 GB VRAM):
  python3 scripts/ablation_combo_vang.py --model Qwen/Qwen3-0.6B --steps 100 --use-kl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

# Bypass transformers 5.x HF Kernel Hub prebuilt `.so`/triton loading on Windows/non-triton envs
if hasattr(PreTrainedModel, "set_use_kernels"):
    PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bitlm_efficient_qat import apply_vocab_pruning_to_model, iter_layer_linears
from bitlm_kl_qat import (
    SmoothBitLinear,
    StochasticBF16AdamW8bit,
    apply_full_smoothquant_calibration,
    apply_gptq_hessian_init,
    build_lossless_en_vi_code_trim_bundle,
    chunked_kl_ce_loss,
    evaluate_val_ce_chunked,
    export_smooth_bitnv704,
    pack_jsonl_sequences,
    wrap_model_smooth_bitlinear,
)


def pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clear_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _pack_texts(texts: List[str], tokenizer, seq_len: int, max_seqs: int) -> List[torch.Tensor]:
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    buf: List[int] = []
    seqs: List[torch.Tensor] = []
    for txt in texts:
        if not txt or len(txt) < 20:
            continue
        buf.extend(tokenizer.encode(txt, add_special_tokens=False))
        buf.append(eos)
        while len(buf) >= seq_len:
            seqs.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
            if len(seqs) >= max_seqs:
                return seqs
    return seqs


def load_or_build_datasets(
    data_dir: Path,
    tokenizer,
    seq_len: int,
    val_seq_len: int,
    calib_n: int,
    val_n: int,
    train_n: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    if (data_dir / "train.jsonl").exists() and (data_dir / "val.jsonl").exists():
        calib_p = data_dir / "calib.jsonl" if (data_dir / "calib.jsonl").exists() else (data_dir / "train.jsonl")
        calib = pack_jsonl_sequences(calib_p, tokenizer, val_seq_len, calib_n)
        val = pack_jsonl_sequences(data_dir / "val.jsonl", tokenizer, val_seq_len, val_n)
        train = pack_jsonl_sequences(data_dir / "train.jsonl", tokenizer, seq_len, train_n)
        if calib and val and train:
            return calib, val, train

    print(f"[Data] `{data_dir}` not found locally -> streaming balanced EN+VI+Code sample via HuggingFace `datasets`...", flush=True)
    texts_train: List[str] = []
    texts_val: List[str] = []
    try:
        from datasets import load_dataset

        # 1. Vietnamese Wikipedia / Alpaca
        try:
            ds_vi = load_dataset("bkai-foundation-models/vi-alpaca", split="train", streaming=True)
            for i, row in enumerate(ds_vi):
                inst = row.get("instruction", "")
                inp = row.get("input", "")
                out = row.get("output", "")
                t = f"Câu hỏi: {inst}\n{inp}\nTrả lời: {out}".strip()
                (texts_val if i % 10 == 0 else texts_train).append(t)
                if i >= 600:
                    break
        except Exception as e:
            print(f"  [warn] vi-alpaca stream skipped ({e})", flush=True)

        # 2. English WikiText-2
        try:
            ds_en_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            ds_en_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            texts_train.extend([r["text"] for r in ds_en_tr if len(r["text"].strip()) > 60][:1200])
            texts_val.extend([r["text"] for r in ds_en_va if len(r["text"].strip()) > 60][:250])
        except Exception as e:
            print(f"  [warn] wikitext stream skipped ({e})", flush=True)

        # 3. Clean Python/Rust Code snippets
        code_samples = [
            "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n",
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
            "fn fwht_128(x: &mut [f32]) {\n    let mut h = 1usize;\n    while h < 128 {\n        for i in (0..128).step_by(h * 2) {\n            for j in i..(i + h) {\n                let (a, b) = (x[j], x[j + h]);\n                x[j] = a + b;\n                x[j + h] = a - b;\n            }\n        }\n        h <<= 1;\n    }\n}\n",
        ]
        texts_train.extend(code_samples * 40)
        texts_val.extend(code_samples * 4)
    except Exception as e:
        print(f"  [warn] HuggingFace datasets unavailable ({e}); using offline EN+VI+Code corpus.", flush=True)

    if len(texts_train) < 30 or len(texts_val) < 10:
        fallback = [
            "Việt Nam là một quốc gia nằm ở khu vực Đông Nam Á với thủ đô là Hà Nội và trung tâm kinh tế lớn nhất là Thành phố Hồ Chí Minh. Nền kinh tế số và trí tuệ nhân tạo đang phát triển mạnh mẽ.",
            "Quantization-aware training (QAT) enables large language models to run at 2 bits per weight with minimal perplexity degradation when combined with orthogonal Hadamard rotation and group-wise scaling.",
            "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        elif nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        ]
        texts_train = fallback * 300
        texts_val = fallback * 30

    # Interleave train texts for balanced EN + VI + Code batches
    interleaved = []
    n_t = len(texts_train)
    half = n_t // 2
    for i in range(max(half, n_t - half)):
        if i < half:
            interleaved.append(texts_train[i])
        if half + i < n_t:
            interleaved.append(texts_train[half + i])

    calib = _pack_texts(interleaved, tokenizer, val_seq_len, calib_n)
    val = _pack_texts(texts_val, tokenizer, val_seq_len, val_n)
    train = _pack_texts(interleaved, tokenizer, seq_len, train_n)
    return calib, val, train


@torch.no_grad()
def measure_layer_sqnr(
    model_fp: nn.Module,
    model_q: nn.Module,
    probe_seqs: List[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Tuple[float, float]]:
    SmoothBitLinear.quant_lambda = 1.0
    model_fp.eval()
    model_q.eval()

    sig_pow: Dict[str, float] = {}
    err_pow: Dict[str, float] = {}
    cos_sum: Dict[str, float] = {}
    cos_cnt: Dict[str, int] = {}

    q_map: Dict[Tuple[int, str], nn.Module] = {}
    for l_idx, layer in enumerate(model_q.model.layers):
        for _p, attr, mod in iter_layer_linears(layer):
            q_map[(l_idx, attr)] = mod

    n_layers = len(model_fp.model.layers)
    sample_layers = sorted(
        set([0, n_layers // 6, n_layers // 3, n_layers // 2, (2 * n_layers) // 3, (5 * n_layers) // 6, n_layers - 1])
    )
    handles = []
    for l_idx in sample_layers:
        layer = model_fp.model.layers[l_idx]
        for _p, attr, mod in iter_layer_linears(layer):
            q_mod = q_map[(l_idx, attr)]

            def _mk_hook(name, qm):
                def _hook(_m, inp, out):
                    x = inp[0].detach()
                    y_fp = out.detach().float()
                    y_q = qm(x).detach().float()
                    sig_pow[name] = sig_pow.get(name, 0.0) + float((y_fp * y_fp).sum().item())
                    err_pow[name] = err_pow.get(name, 0.0) + float(((y_fp - y_q) ** 2).sum().item())
                    c = float(F.cosine_similarity(y_fp.reshape(-1), y_q.reshape(-1), dim=0).item())
                    cos_sum[name] = cos_sum.get(name, 0.0) + c
                    cos_cnt[name] = cos_cnt.get(name, 0) + 1

                return _hook

            handles.append(mod.register_forward_hook(_mk_hook(attr, q_mod)))

    for i in range(0, min(4, len(probe_seqs)), 2):
        batch = torch.stack(probe_seqs[i : i + 2]).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = model_fp.model(batch, use_cache=False)

    for h in handles:
        h.remove()

    res: Dict[str, Tuple[float, float]] = {}
    tot_s, tot_e, tot_c, tot_n = 0.0, 0.0, 0.0, 0
    for name in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        if name in sig_pow:
            s_p = sig_pow[name]
            e_p = max(err_pow[name], 1e-12)
            res[name] = (10.0 * math.log10(max(s_p, 1e-12) / e_p), cos_sum[name] / max(1, cos_cnt[name]))
            tot_s += s_p
            tot_e += e_p
            tot_c += cos_sum[name]
            tot_n += cos_cnt[name]
    res["ALL_AVG"] = (10.0 * math.log10(max(tot_s, 1e-12) / max(tot_e, 1e-12)), tot_c / max(1, tot_n))
    return res


def run_mini_qat(
    model_id: str,
    base_state_cpu: Dict[str, torch.Tensor],
    teacher: Optional[nn.Module],
    mode_name: str,
    symm_2bit: bool,
    group128_lut: bool,
    hadamard_128: bool,
    train_seqs: List[torch.Tensor],
    val_seqs: List[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype,
    steps: int,
    warmup_q: int,
    batch_size: int,
    grad_accum: int,
    lr_base: float,
    lr_min: float,
    gptq_calib_seqs: Optional[List[torch.Tensor]] = None,
    gptq_damp: float = 0.01,
    export_path: Optional[Path] = None,
    tokenizer=None,
    scale_lr_mult: float = 3.0,
) -> Dict[str, object]:
    print(f"\n{'=' * 92}")
    print(
        f"[Stage 2 Mini-QAT] Mode: {mode_name} | steps={steps} (warmup_q={warmup_q}) | "
        f"bs={batch_size}x{grad_accum} | kl={'ON' if teacher is not None else 'OFF'} | "
        f"gptq={'ON' if gptq_calib_seqs else 'OFF'}"
    )
    print(f"{'=' * 92}", flush=True)

    torch.manual_seed(42)
    student = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    student.load_state_dict(base_state_cpu, strict=True)
    student.to(device)
    wrap_model_smooth_bitlinear(student, symm_2bit=symm_2bit, group128_lut=group128_lut, hadamard_128=hadamard_128)
    student.to(device)
    if gptq_calib_seqs:
        apply_gptq_hessian_init(student, gptq_calib_seqs, device, amp_dtype, damp_perc=gptq_damp, batch_size=2)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    for p in student.parameters():
        p.requires_grad = False
    w_params, scale_params, norm_params = [], [], []
    for name, p in student.named_parameters():
        if "embed_tokens" in name or "lm_head" in name:
            continue
        p.requires_grad = True
        if name.endswith(".alpha") or name.endswith(".lut_ratio"):
            scale_params.append(p)
        elif "norm" in name or name.endswith(".bias"):
            norm_params.append(p)
        else:
            w_params.append(p)

    optimizer = StochasticBF16AdamW8bit(
        [
            {"params": w_params, "lr": lr_base, "weight_decay": 0.01},
            {"params": scale_params, "lr": lr_base * scale_lr_mult, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_base * 0.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    SmoothBitLinear.quant_lambda = 1.0
    nll0, ppl0 = evaluate_val_ce_chunked(student, val_seqs, device, amp_dtype, batch_size=2)
    print(f"  [Step   0/{steps}] (Zero-shot 100%) Val NLL={nll0:.4f} | Val PPL={ppl0:.2f}", flush=True)

    t_head_w = (
        (teacher.lm_head.weight if hasattr(teacher, "lm_head") and teacher.lm_head is not None else teacher.model.embed_tokens.weight)
        if teacher is not None
        else None
    )
    s_head_w = student.lm_head.weight if hasattr(student, "lm_head") and student.lm_head is not None else student.model.embed_tokens.weight

    eval_points = sorted(set([max(1, steps // 2), steps]))
    log_every = max(1, steps // 5)
    history = [(0, nll0, ppl0)]
    t0 = time.time()
    cursor = 0
    n_train = len(train_seqs)
    seq_len = int(train_seqs[0].shape[0])

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        lr_cur = lr_min + 0.5 * (lr_base - lr_min) * (1.0 + math.cos(math.pi * prog))
        if warmup_q > 0 and step <= warmup_q:
            lr_cur *= step / float(warmup_q)
            SmoothBitLinear.quant_lambda = 0.2 + 0.8 * (step / float(warmup_q))
        else:
            SmoothBitLinear.quant_lambda = 1.0
        optimizer.param_groups[0]["lr"] = lr_cur
        optimizer.param_groups[1]["lr"] = lr_cur * scale_lr_mult
        optimizer.param_groups[2]["lr"] = lr_cur * 0.5

        student.train()
        optimizer.zero_grad(set_to_none=True)
        kl_sum, ce_sum = 0.0, 0.0

        for _ in range(grad_accum):
            batch = torch.stack([train_seqs[(cursor + k) % n_train] for k in range(batch_size)]).to(device)
            cursor += batch_size
            inp, tgt = batch[:, :-1], batch[:, 1:]

            t_h = None
            if teacher is not None:
                with torch.no_grad():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        t_h = teacher.model(inp, use_cache=False).last_hidden_state

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                s_h = student.model(inp, use_cache=False).last_hidden_state

            loss, kl_v, ce_v = chunked_kl_ce_loss(
                s_h,
                s_head_w,
                t_h,
                t_head_w,
                tgt,
                kl_weight=1.0 if teacher is not None else 0.0,
                ce_weight=0.2 if teacher is not None else 1.0,
                chunk_tokens=64 if device.type == "mps" else 128,
            )
            (loss / grad_accum).backward()
            kl_sum += kl_v / grad_accum
            ce_sum += ce_v / grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if math.isfinite(gn):
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            print(f"  [WARN step={step}] skipped non-finite grad_norm={gn}", flush=True)

        if step == 1 or step % log_every == 0 or step == steps:
            dt = max(time.time() - t0, 1e-6)
            tok_s = (step * batch_size * grad_accum * (seq_len - 1)) / dt
            vram_str = f" | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB" if device.type == "cuda" else ""
            kl_str = f"kl={kl_sum:.4f} | " if teacher is not None else ""
            print(
                f"  [Step {step:3d}/{steps}] q={SmoothBitLinear.quant_lambda:.2f} | {kl_str}ce={ce_sum:.4f} | "
                f"gn={gn:5.2f} | lr={lr_cur:.2e} | {tok_s:6.0f} tok/s{vram_str} | {dt:5.1f}s",
                flush=True,
            )

        if step in eval_points:
            nll_v, ppl_v = evaluate_val_ce_chunked(student, val_seqs, device, amp_dtype, batch_size=2)
            history.append((step, nll_v, ppl_v))
            extra = ""
            if group128_lut:
                clos = sorted(m.current_lut_pair()[0] for m in student.modules() if isinstance(m, SmoothBitLinear))
                extra = f" | LUT c_lo min/med/max={clos[0]}/{clos[len(clos)//2]}/{clos[-1]}"
            print(f"  --> [VAL step={step:3d} (100%)] Val NLL={nll_v:.4f} | Val PPL={ppl_v:.2f}{extra}", flush=True)

    exported_mb = 0.0
    if export_path is not None and tokenizer is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        student.eval()
        student.to("cpu")
        bundle = build_lossless_en_vi_code_trim_bundle(tokenizer)
        apply_vocab_pruning_to_model(student, bundle)
        sz = export_smooth_bitnv704(
            student,
            bundle,
            str(export_path),
            symm_2bit=symm_2bit,
            group128_lut=group128_lut,
            hadamard_128=hadamard_128,
            max_seq_len=1024,
            opt_step=steps,
        )
        exported_mb = sz / (1024.0 * 1024.0)
        print(f"  [Export OK] {export_path} ({exported_mb:.1f} MB | V={len(bundle.keep_old_ids)})", flush=True)

    del student, optimizer
    clear_mem(device)
    return {"mode": mode_name, "history": history, "elapsed_s": time.time() - t0, "exported_mb": exported_mb}


def main() -> None:
    ap = argparse.ArgumentParser(description="BitLM Combo Vang 0-USD Scientific A/B/C/D Ablation")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--data-dir", type=str, default="data/qat_en_vi_code")
    ap.add_argument("--steps", type=int, default=0, help="0 = auto (100 on CUDA, 25 on MPS/CPU)")
    ap.add_argument("--warmup-q", type=int, default=0, help="0 = auto (~10% of steps)")
    ap.add_argument("--seq-len", type=int, default=0, help="0 = auto (256 on CUDA, 128 on MPS/CPU)")
    ap.add_argument("--val-seq-len", type=int, default=256)
    ap.add_argument("--val-seqs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto (4 on CUDA, 2 on MPS/CPU)")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--min-lr", type=float, default=4.0e-5)
    ap.add_argument("--use-kl", action="store_true", help="Enable online BF16 Teacher KL+CE (recommended on 8GB+ CUDA)")
    ap.add_argument("--gptq-seqs", type=int, default=32, help="Calibration seqs for GPTQ/LDLQ Hessian H = X^T X")
    ap.add_argument("--gptq-damp", type=float, default=0.01, help="Hessian damping factor for GPTQ/LDLQ")
    ap.add_argument("--stage1-only", action="store_true", help="Run Stage 1 SQNR + Zero-Shot PTQ (incl. GPTQ/LDLQ) only")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--export-dir", type=str, default="checkpoints/ablation_06b")
    ap.add_argument("--modes", type=str, default="all", help="Comma-separated modes: all or subset of 158,2,2g,2g_gptq")
    ap.add_argument("--scale-lr-mult", type=float, default=3.0, help="LR multiplier for scale/alpha/lut_ratio params")
    ap.add_argument("--run-rust", action="store_true", help="Run ./target/release/bitlm v7-chat on exported models")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        dev_str = f"cuda ({gpu_name}, {vram_gb:.1f} GB)"
    else:
        dev_str = str(device)

    steps = args.steps if args.steps > 0 else (100 if device.type == "cuda" else 25)
    warmup_q = args.warmup_q if args.warmup_q > 0 else max(5, steps // 10)
    seq_len = args.seq_len if args.seq_len > 0 else (256 if device.type == "cuda" else 128)
    grad_accum = args.grad_accum if args.grad_accum > 0 else (4 if device.type == "cuda" else 2)
    amp_dtype = torch.bfloat16

    print(f"=== BitLM Combo Vang Scientific Ablation | model={args.model} | device={dev_str} ===", flush=True)
    t_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    calib_seqs, val_seqs, train_seqs = load_or_build_datasets(
        REPO_ROOT / args.data_dir,
        tokenizer,
        seq_len=seq_len,
        val_seq_len=args.val_seq_len,
        calib_n=max(16, args.gptq_seqs),
        val_n=args.val_seqs,
        train_n=max(640, steps * args.batch * grad_accum + 16),
    )
    print(
        f"[Data] calib={len(calib_seqs)} | val={len(val_seqs)} ({len(val_seqs)*(args.val_seq_len-1)} tok) | "
        f"train={len(train_seqs)} (seq={seq_len})",
        flush=True,
    )

    sq_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
    sq_model.eval()
    base_nll, base_ppl = evaluate_val_ce_chunked(sq_model, val_seqs, device, amp_dtype, batch_size=2)
    print(f"\n[BASELINE BF16] Val NLL={base_nll:.4f} | Val PPL={base_ppl:.2f}", flush=True)

    apply_full_smoothquant_calibration(sq_model, calib_seqs, device, amp_dtype, alpha=0.5, max_batches=8)
    sq_nll, sq_ppl = evaluate_val_ce_chunked(sq_model, val_seqs, device, amp_dtype, batch_size=2)
    print(f"[FULL-SMOOTHQUANT Check] Val NLL={sq_nll:.4f} | Val PPL={sq_ppl:.2f} (delta={abs(sq_nll-base_nll):.5f})", flush=True)
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in sq_model.state_dict().items()}

    if not args.skip_stage1:
        print(f"\n{'=' * 92}")
        print("[STAGE 1] Zero-Shot (Step 0) Layer Output SQNR (dB) / Cosine & Full-Model Val PPL")
        print(f"{'=' * 92}", flush=True)
        for label, s2, g128, fwht, use_gptq in [
            ("1.58-bit Ternary ({-1,0,+1})", False, False, False, False),
            ("2.0-bit ParetoQ ({-3,-1,+1,+3})", True, False, False, False),
            ("2g-noFWHT (Group-128+LUT only)", True, True, False, False),
            ("Combo Vang 2g RTN (FWHT+G128+LUT)", True, True, True, False),
            ("Combo Vang 2g + GPTQ/LDLQ", True, True, True, True),
        ]:
            mq = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
            mq.load_state_dict(base_state_cpu, strict=True)
            mq.to(device)
            wrap_model_smooth_bitlinear(mq, symm_2bit=s2, group128_lut=g128, hadamard_128=fwht)
            mq.to(device)
            if use_gptq:
                apply_gptq_hessian_init(
                    mq, calib_seqs[: args.gptq_seqs], device, amp_dtype, damp_perc=args.gptq_damp, batch_size=2
                )
            sqnr = measure_layer_sqnr(sq_model, mq, val_seqs, device, amp_dtype)
            nll_z, ppl_z = evaluate_val_ce_chunked(mq, val_seqs, device, amp_dtype, batch_size=2)
            avg_db, avg_cos = sqnr["ALL_AVG"]
            dn_db, _ = sqnr["down_proj"]
            o_db, _ = sqnr["o_proj"]
            print(
                f"  {label:35s} | Avg={avg_db:5.2f}dB (cos={avg_cos:.4f}) | "
                f"down={dn_db:5.2f}dB | o={o_db:5.2f}dB | ZeroShot PPL={ppl_z:10.2f} (NLL={nll_z:.4f})",
                flush=True,
            )
            if use_gptq and args.stage1_only:
                exp_dir = REPO_ROOT / args.export_dir
                exp_dir.mkdir(parents=True, exist_ok=True)
                ptq_out = exp_dir / "qwen3_06b_2g_gptq_ptq.bitnet"
                mq.to("cpu")
                bundle = build_lossless_en_vi_code_trim_bundle(tokenizer)
                apply_vocab_pruning_to_model(mq, bundle)
                sz = export_smooth_bitnv704(
                    mq, bundle, str(ptq_out), symm_2bit=True, group128_lut=True, hadamard_128=True, max_seq_len=1024
                )
                print(f"  [Export Zero-Shot GPTQ OK] {ptq_out} ({sz/1e6:.1f} MB | V={len(bundle.keep_old_ids)})", flush=True)
            del mq
            clear_mem(device)

    if args.stage1_only:
        print(f"\n[STAGE 1 DONE in {(time.time() - t_start)/60.0:.1f} min]", flush=True)
        return

    teacher = None
    if args.use_kl:
        teacher = sq_model
        for p in teacher.parameters():
            p.requires_grad = False
    else:
        del sq_model
        clear_mem(device)

    export_dir = REPO_ROOT / args.export_dir
    out_158 = export_dir / "qwen3_06b_158.bitnet"
    out_20 = export_dir / "qwen3_06b_paretoq2.bitnet"
    out_2g = export_dir / "qwen3_06b_2g_combovang.bitnet"
    out_2g_gptq = export_dir / "qwen3_06b_2g_combovang_gptq.bitnet"

    req_modes = set(args.modes.split(",")) if args.modes != "all" else {"158", "2", "2g", "2g_gptq"}
    s2_results = []
    for key, label, s2, g128, fwht, use_gptq, exp_p in [
        ("158", "1.58-bit Ternary", False, False, False, False, out_158),
        ("2", "2.0-bit ParetoQ", True, False, False, False, out_20),
        ("2g", "Combo Vang 2g (RTN)", True, True, True, False, out_2g),
        ("2g_gptq", "Combo Vang 2g+GPTQ", True, True, True, True, out_2g_gptq),
    ]:
        if key not in req_modes:
            continue
        res = run_mini_qat(
            args.model,
            base_state_cpu,
            teacher,
            label,
            s2,
            g128,
            fwht,
            train_seqs,
            val_seqs,
            device,
            amp_dtype,
            steps=steps,
            warmup_q=max(3, warmup_q // 2) if use_gptq else warmup_q,
            batch_size=args.batch,
            grad_accum=grad_accum,
            lr_base=args.lr,
            lr_min=args.min_lr,
            gptq_calib_seqs=calib_seqs[: args.gptq_seqs] if use_gptq else None,
            gptq_damp=args.gptq_damp,
            export_path=exp_p,
            tokenizer=tokenizer,
            scale_lr_mult=args.scale_lr_mult,
        )
        s2_results.append(res)

    print(f"\n{'=' * 92}")
    print(f"FINAL ABLATION SUMMARY ({args.model} | BF16 Baseline Val PPL = {base_ppl:.2f})")
    print(f"{'=' * 92}")
    for r in s2_results:
        h = r["history"]
        p0, pmid, pend = h[0][2], h[1][2], h[-1][2]
        ratio = pend / base_ppl
        gap = pend - base_ppl
        print(
            f"  {r['mode']:20s} | Step0={p0:10.2f} -> Mid={pmid:7.2f} -> Final={pend:7.2f} "
            f"| vs BF16: {ratio:.2f}x (+{gap:.2f}) | {r['exported_mb']:.1f} MB | {r['elapsed_s']:.0f}s"
        )

    if args.run_rust:
        bin_path = REPO_ROOT / "target" / "release" / "bitlm"
        if bin_path.exists():
            print(f"\n{'=' * 92}")
            print("[STAGE 3] Live Rust Inference Comparison (`1.58-bit` vs `2.0-bit` vs `Combo Vang 2g`)")
            print(f"{'=' * 92}", flush=True)
            rust_dev = "cuda" if device.type == "cuda" else ("gpu" if device.type == "mps" else "cpu")
            for label, p in [
                ("1.58-bit", out_158),
                ("ParetoQ 2.0-bit", out_20),
                ("Combo Vang 2g (RTN)", out_2g),
                ("Combo Vang 2g + GPTQ", out_2g_gptq),
            ]:
                print(f"\n--- {label} ({p.name}) ---")
                for pr in ["Việt Nam là một quốc gia", "def fibonacci(n):", "Thủ đô của Việt Nam là"]:
                    cmd = [str(bin_path), "v7-chat", "--load", str(p), "--device", rust_dev, "--prompt", pr, "--len", "48", "--temp", "0.0"]
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    print(f"  Prompt: {pr!r}\n  {r.stdout.strip()}", flush=True)
        else:
            print(f"[Stage 3] Skipped: build `{bin_path}` first (`cargo build --release --features cuda`).")

    print(f"\n[ALL DONE in {(time.time() - t_start)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
