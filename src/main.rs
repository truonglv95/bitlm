//! BitLM v5 CLI: Unified Byte-Level (`256`) + Byte-Level BPE (`4096`) Multi-Core Streaming Engine.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::process;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bitlm::checkpoint::{load_checkpoint, save_checkpoint};
use bitlm::rng::XorShift64;
use bitlm::{
    BitLm, BitLmConfig, BitNetConfig, BitNetV7, BpeTokenizer, DiskChunkStreamer, SamplingConfig,
    chat_turn_stream, evaluate_bytes_parallel, generate_text, train_chunk_shared,
    train_epoch_parallel,
};

fn print_usage() {
    eprintln!(
        r#"BitLM v5 — Bitwise Local-learning Language Model (Unified Byte + BPE-4K Shared-Memory Engine)

USAGE:
  bitlm train    --data <TRAIN_TXT> [--val <VAL_TXT>] [--vocab 4096] [--bpe-sample-mb 4]
                 [--epochs 1] [--max-bytes N] [--threads N] [--chunk-mb 4] [--log-every-mb 0]
                 [--d-bits 512] [--layers 3] [--experts 128] [--top-k 2]
                 [--flip 40] [--flip-max 112] [--readout-scale 1]
                 [--save <FILE.bitlm>] [--resume <FILE.bitlm>] [--sample-prompt <STR>]
                 [--no-dfa] [--no-local-pc] [--no-sparse-readout] [--no-scratchpad] [--no-homeostasis]
  bitlm eval     --load <FILE.bitlm> --data <FILE_TXT> [--max-bytes N] [--threads N]
  bitlm generate --load <FILE.bitlm> --prompt <STR> [--len 120]
                 [--temp 0.7] [--top-k 40] [--top-p 0.9] [--rep-penalty 1.08] [--seed 12345]
  bitlm chat     --load <FILE.bitlm> [--len 100] [--temp 0.7] [--top-k 40] [--top-p 0.9]
                 [--rep-penalty 1.08] [--qa] [--online-learn] [--save-on-exit <FILE.bitlm>]
  bitlm bench    --data <TRAIN_TXT> [--val <VAL_TXT>] [--vocab 4096] [--train-bytes 500000] [--val-bytes 100000]
                 [--threads 4] [--d-bits 512] [--layers 3] [--experts 128] [--top-k 2]
  bitlm v7-train --data <QA_TXT> [--val <VAL_TXT>] [--vocab 2048] [--d-model 192] [--layers 4]
                 [--heads 6] [--kv-heads 6] [--ffn 512] [--experts 1] [--top-k 1] [--seq-len 128]
                 [--steps 1200] [--batch 8] [--lr 0.004] [--save <FILE.bitnet>]
  bitlm v7-chat  --load <FILE.bitnet> [--len 80] [--temp 0.3] [--top-k 20] [--top-p 0.9]
                 [--rep-penalty 1.05] [--threads 0] [--device cpu|gpu|metal|cuda|auto]
                 [--qa | --chatml [--no-think] [--system <STR>]] [--prompt <STR>]
  bitlm v7-eval  --load <FILE.bitnet> [--val data/vi_wiki/val.txt] [--max-bytes 200000] [--threads 0]
  bitlm v7-bench [--load <FILE.bitnet>] [--d-model 2048] [--layers 16] [--heads 16] [--kv-heads 4]
                 [--ffn 1024] [--experts 16] [--top-k 2] [--vocab 4096] [--tokens 128] [--threads 0]
                 [--device cpu|gpu|metal|cuda|auto]
  bitlm zero-bench     [--data data/vi_qa_v7/train.txt] [--val data/vi_qa_v7/val.txt] [--v7 data/vi_qa_v7.bitnet]
  bitlm zero-scale     [--sft data/vi_sft/train.txt] [--wiki data/vi_wiki/train.txt] [--v7 data/vi_qa_v7.bitnet]
  bitlm zero-chat      --data <QA_TXT> [--epochs 3]
  bitlm zero-v2-bench  [--bench-dir data/benchmarks]
  bitlm zero-v2-scale  [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain] [--threads 0]
  bitlm zero-v2-chat   [--data data/vi_sft/train.txt] [--max-pairs 4000] [--epochs 2]
  bitlm zero-v3-bench  [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--sft-train data/vi_sft/train.txt] [--sft-val data/vi_sft/val.txt]
  bitlm zero-v3-chat   [--wiki-train data/vi_wiki/train.txt] [--sft-train data/vi_sft/train.txt]
  bitlm zero-step1-bench [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain]
  bitlm zero-v4-scale    [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain] [--threads 0]
  bitlm zero-depth-test  [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain]
  bitlm zero-causal-test [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain] [--threads 0]
  bitlm zero-world-test  [--bench-dir data/benchmarks]
  bitlm zero-neuro-export [--bench-dir data/benchmarks] [--pretrain-dir data/zero_pretrain] [--out data/zero_pretrain/neuro_sym_packets.jsonl] [--query-file <TXT>] [--threads 0]
  bitlm zero-wht-test     [--pretrain-dir data/zero_pretrain]
  bitlm zero-wht-v2-test  [--pretrain-dir data/zero_pretrain]
  bitlm zero-wht-lm-test  [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt]
  bitlm zero-wht-bp-test  [--pretrain-dir data/zero_pretrain] [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt]
  bitlm zero-wht-bp-lm-test [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--threads 0] [--max-tokens 6000000]
  bitlm zero-wht-scale-test [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--threads 0]
  bitlm zero-wht-delta-test [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--threads 0]
  bitlm zero-wht-unified-test [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--threads 0]
  bitlm zero-wht-l1-test      [--wiki-train data/vi_wiki/train.txt] [--wiki-val data/vi_wiki/val.txt] [--threads 0]
  bitlm devices        (list available CPU cores & Metal/Vulkan/DX12 GPU adapters)
  bitlm unified-train  --data <FILES_OR_DIR> [--val data/vi_wiki/val.txt] [--mem-sft data/clean_vi_corpus/mem_qa_clean.txt]
                       [--mem-mix 0.12] [--dim 512] [--layers 2] [--l1-window 64] [--vocab 4096] [--tokens 50000000]
                       [--stage-tokens 5000000] [--lr-start 0.006] [--lr-end 0.0005] [--wd 1e-5]
                       [--skip-thr 0.70] [--threads 0] [--device auto|cpu|gpu|metal|vulkan|dx12|cuda]
                       [--gpu-batch 128] [--save checkpoints/bitlm.unified]
                       [--resume <FILE.unified|hf>] [--hf-repo <USER/REPO>] [--hf-run d512_l4]
                       [--corpus-dir data/clean_vi_corpus] [--keep-stubs]
  bitlm unified-chat   --load <FILE.unified> [--zero3 data/zero_pretrain/vi_large.zero3]
                       [--zero3-corpus data/zero_pretrain/vi_large.txt] [--doc <DOC.txt>]
                       [--top-mem 2] [--len 80] [--temp 0.45] [--fw] [--raw] [--prompt <STR>]
  bitlm hybrid-chat    --load <FILE.bitnet> [--doc <DOC.txt>] [--len 120] [--temp 0.2] [--threads 4]
"#
    );
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    if *i >= args.len() {
        eprintln!("Error: missing value after {flag}");
        process::exit(1);
    }
    args[*i].clone()
}

fn read_prefix_bytes(path: &str, max_bytes: usize) -> Vec<u8> {
    let mut file = File::open(path).unwrap_or_else(|e| {
        eprintln!("Error opening {path}: {e}");
        process::exit(1);
    });
    let mut buf = vec![0u8; max_bytes];
    let n = file.read(&mut buf).unwrap_or_else(|e| {
        eprintln!("Error reading {path}: {e}");
        process::exit(1);
    });
    buf.truncate(n);
    buf
}

fn read_bytes_limited(path: &str, max_bytes: Option<usize>) -> Vec<u8> {
    let mut data = fs::read(path).unwrap_or_else(|e| {
        eprintln!("Error reading {path}: {e}");
        process::exit(1);
    });
    if let Some(limit) = max_bytes {
        if data.len() > limit {
            data.truncate(limit);
        }
    }
    if data.len() < 2 {
        eprintln!("Error: dataset {path} is too short ({} bytes)", data.len());
        process::exit(1);
    }
    data
}

fn parse_threads(raw: usize) -> usize {
    if raw == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        raw
    }
}

fn print_memory_report(model: &BitLm, threads: usize) {
    let r = model.memory_report();
    let multi_ctx_mb = (r.per_thread_ctx_bytes * threads) as f64 / (1024.0 * 1024.0);
    let mode_label = if model.tokenizer.is_byte_level() {
        "Byte-256".to_string()
    } else {
        format!("BPE-{}", model.cfg.vocab_size)
    };
    println!(
        "Model: vocab={} ({}) | d_bits={} | layers={} | experts={} (top_k={}, {:.2}% active) | flip={}..{} | readout_scale={:+}",
        model.cfg.vocab_size,
        mode_label,
        model.cfg.d_bits,
        model.cfg.num_layers,
        model.cfg.num_experts,
        model.cfg.top_k,
        model.cfg.active_sparsity_pct(),
        model.cfg.flip_threshold,
        model.cfg.flip_threshold_max,
        model.cfg.readout_scale_exp,
    );
    println!(
        "Flags: DFA={} | LocalPC={} | SparseReadout={} (4-way Heavy-Hitter) | Scratchpad={} | Homeostasis={}",
        model.cfg.use_dfa,
        model.cfg.use_local_pc,
        model.cfg.use_sparse_readout,
        model.cfg.use_scratchpad,
        model.cfg.use_homeostasis,
    );
    println!(
        "Params: {:.2}M total ({:.2}K active/tok) | Single-Copy RAM: {:.2} MB infer / {:.2} MB train (weights {:.2} MB, readout {:.2} MB, acc {:.2} MB, {}x ctx {:.2} MB)",
        r.total_params as f64 / 1e6,
        r.active_params_per_token as f64 / 1e3,
        r.inference_bytes() as f64 / (1024.0 * 1024.0),
        r.training_bytes() as f64 / (1024.0 * 1024.0),
        r.weight_bytes as f64 / (1024.0 * 1024.0),
        r.readout_bank_bytes as f64 / (1024.0 * 1024.0),
        r.acc_bytes as f64 / (1024.0 * 1024.0),
        threads,
        multi_ctx_mb,
    );
}

fn cmd_train(args: &[String]) {
    let mut data_path = String::new();
    let mut val_path: Option<String> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut resume_path: Option<PathBuf> = None;
    let mut epochs: usize = 1;
    let mut threads: usize = 0;
    let mut chunk_mb: usize = 4;
    let mut log_every_mb: u64 = 0;
    let mut bpe_sample_mb: usize = 4;
    let mut max_bytes: Option<u64> = None;
    let mut sample_prompt: Option<String> = None;
    let mut target_vocab: usize = 4096;
    let mut cfg = BitLmConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = Some(next_arg(args, &mut i, "--val")),
            "--save" => save_path = Some(PathBuf::from(next_arg(args, &mut i, "--save"))),
            "--resume" => resume_path = Some(PathBuf::from(next_arg(args, &mut i, "--resume"))),
            "--vocab" => target_vocab = next_arg(args, &mut i, "--vocab").parse().unwrap(),
            "--bpe-sample-mb" => bpe_sample_mb = next_arg(args, &mut i, "--bpe-sample-mb").parse().unwrap(),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            "--chunk-mb" => chunk_mb = next_arg(args, &mut i, "--chunk-mb").parse().unwrap(),
            "--log-every-mb" => log_every_mb = next_arg(args, &mut i, "--log-every-mb").parse().unwrap(),
            "--max-bytes" => max_bytes = Some(next_arg(args, &mut i, "--max-bytes").parse().unwrap()),
            "--d-bits" => cfg.d_bits = next_arg(args, &mut i, "--d-bits").parse().unwrap(),
            "--layers" => cfg.num_layers = next_arg(args, &mut i, "--layers").parse().unwrap(),
            "--experts" => cfg.num_experts = next_arg(args, &mut i, "--experts").parse().unwrap(),
            "--top-k" => cfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--flip" => cfg.flip_threshold = next_arg(args, &mut i, "--flip").parse().unwrap(),
            "--flip-max" => cfg.flip_threshold_max = next_arg(args, &mut i, "--flip-max").parse().unwrap(),
            "--readout-scale" => cfg.readout_scale_exp = next_arg(args, &mut i, "--readout-scale").parse().unwrap(),
            "--scratchpad-slots" => {
                cfg.scratchpad_slots = next_arg(args, &mut i, "--scratchpad-slots").parse().unwrap()
            }
            "--sample-prompt" => sample_prompt = Some(next_arg(args, &mut i, "--sample-prompt")),
            "--no-dfa" => cfg.use_dfa = false,
            "--no-local-pc" => cfg.use_local_pc = false,
            "--no-sparse-readout" => cfg.use_sparse_readout = false,
            "--no-scratchpad" => cfg.use_scratchpad = false,
            "--no-homeostasis" => cfg.use_homeostasis = false,
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if threads == 0 {
        threads = parse_threads(0);
    }

    if data_path.is_empty() {
        eprintln!("Error: --data is required");
        print_usage();
        process::exit(1);
    }

    let streamer = DiskChunkStreamer::new(&data_path, chunk_mb * 1024 * 1024, max_bytes)
        .unwrap_or_else(|e| {
            eprintln!("Error opening stream {data_path}: {e}");
            process::exit(1);
        });
    let val_data = val_path.as_ref().map(|p| read_bytes_limited(p, Some(2 * 1024 * 1024)));

    let model = if let Some(ref rp) = resume_path {
        println!("Resuming checkpoint from {} ...", rp.display());
        load_checkpoint(rp, true).unwrap_or_else(|e| {
            eprintln!("Failed to load checkpoint: {e}");
            process::exit(1);
        })
    } else {
        let tokenizer = if target_vocab > 256 {
            let t0 = Instant::now();
            let sample = read_prefix_bytes(&data_path, bpe_sample_mb * 1024 * 1024);
            let bpe = BpeTokenizer::train(&sample, target_vocab);
            let enc = bpe.encode(&sample[..sample.len().min(200_000)]);
            let ratio = sample.len().min(200_000) as f64 / enc.len().max(1) as f64;
            println!(
                "Trained Byte-Level BPE: vocab={} ({} merges) on {:.2} MB in {:.2}s | compression={:.2} bytes/tok",
                bpe.vocab_size,
                bpe.merges.len(),
                sample.len() as f64 / (1024.0 * 1024.0),
                t0.elapsed().as_secs_f64(),
                ratio
            );
            // Scale scratchpad surprise threshold smoothly for larger BPE vocab
            cfg.surprise_threshold_bits = ((bpe.vocab_size as f32).log2() * 0.38).max(2.5);
            bpe
        } else {
            BpeTokenizer::byte_level()
        };
        BitLm::with_tokenizer(cfg, tokenizer)
    };

    print_memory_report(&model, threads);
    let total_bytes_per_epoch = streamer.effective_bytes();
    println!(
        "Stream: train={:.2} MB ({} bytes, chunk={} MB){} | threads={} (0-clone shared memory)",
        total_bytes_per_epoch as f64 / (1024.0 * 1024.0),
        total_bytes_per_epoch,
        chunk_mb,
        val_data
            .as_ref()
            .map(|v| format!(", val={:.2} MB", v.len() as f64 / (1024.0 * 1024.0)))
            .unwrap_or_default(),
        threads,
    );
    println!("----------------------------------------------------------------------------------------------");

    let mut est_bytes_per_tok = 1.0f64;
    if let Some(ref vd) = val_data {
        let t0 = Instant::now();
        let (vbpb, vmain, vacc, vtoks) = evaluate_bytes_parallel(&model, vd, threads);
        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let b_spd = vd.len() as f64 / dt;
        let t_spd = vtoks as f64 / dt;
        est_bytes_per_tok = vd.len() as f64 / vtoks.max(1) as f64;
        println!(
            "Init   | val_bpb={vbpb:.4} (main={vmain:.4}) | tok_acc={vacc:.1}% | eval={b_spd:.0} B/s ({t_spd:.0} tok/s, {:.2} B/tok)",
            est_bytes_per_tok
        );
    }

    let est_tokens_total = ((total_bytes_per_epoch as f64 / est_bytes_per_tok) * epochs as f64) as u64;
    model.set_anneal_horizon(est_tokens_total);

    let log_interval_bytes = log_every_mb * 1024 * 1024;
    let mut cumulative_bytes: u64 = 0;
    let mut cumulative_tokens: u64 = 0;
    let mut next_log_at: u64 = log_interval_bytes;
    let global_t0 = Instant::now();

    for ep in 1..=epochs {
        model.reset_diagnostics();
        let ep_t0 = Instant::now();
        let mut ep_bits = 0.0f64;
        let mut ep_main = 0.0f64;
        let mut ep_corr = 0u64;
        let mut ep_toks = 0usize;
        let mut ep_bytes = 0usize;

        streamer
            .for_each_chunk(|chunk| {
                let (sb, sm, c, toks, bytes) = train_chunk_shared(&model, chunk, threads);
                ep_bits += sb;
                ep_main += sm;
                ep_corr += c;
                ep_toks += toks;
                ep_bytes += bytes;
                cumulative_bytes += bytes as u64;
                cumulative_tokens += toks as u64;

                if log_interval_bytes > 0 && cumulative_bytes >= next_log_at {
                    while next_log_at <= cumulative_bytes {
                        next_log_at += log_interval_bytes;
                    }
                    let elapsed = global_t0.elapsed().as_secs_f64().max(1e-9);
                    let b_spd = cumulative_bytes as f64 / elapsed;
                    let t_spd = cumulative_tokens as f64 / elapsed;
                    let mb_done = cumulative_bytes as f64 / (1024.0 * 1024.0);
                    if let Some(ref vd) = val_data {
                        let tv = Instant::now();
                        let (vbpb, vmain, vacc, vtoks) = evaluate_bytes_parallel(&model, vd, threads);
                        let vdt = tv.elapsed().as_secs_f64().max(1e-9);
                        let vb_spd = vd.len() as f64 / vdt;
                        let ppl = 2.0f64.powf(vbpb * (vd.len() as f64 / vtoks.max(1) as f64));
                        println!(
                            "Scale  | {:>5.1} MB ({:>5.2}M tok) | T={:>3} | {b_spd:.0} B/s ({t_spd:.0} tok/s) | H={:.3} | val_bpb={vbpb:.4} (main={vmain:.4}, PPL={ppl:.1}, acc={vacc:.1}%, {vb_spd:.0} B/s)",
                            mb_done,
                            cumulative_tokens as f64 / 1e6,
                            model.current_flip_threshold(),
                            model.avg_routing_entropy(),
                        );
                    }
                }
            })
            .unwrap_or_else(|e| {
                eprintln!("Stream read error: {e}");
                process::exit(1);
            });

        let dt = ep_t0.elapsed().as_secs_f64().max(1e-9);
        let b_spd = ep_bytes as f64 / dt;
        let t_spd = ep_toks as f64 / dt;
        let train_bpb = ep_bits / ep_bytes.max(1) as f64;
        let train_main = ep_main / ep_bytes.max(1) as f64;
        let train_acc = 100.0 * ep_corr as f64 / ep_toks.max(1) as f64;
        let routing_ent = model.avg_routing_entropy();
        let min_exp = model.min_active_experts();

        let mut line = format!(
            "Ep {:>2}  | T={:>3} | train_bpb={train_bpb:.4} (main={train_main:.4}, acc={train_acc:.1}%) | {b_spd:.0} B/s ({t_spd:.0} tok/s) | H={routing_ent:.3} ({min_exp}/{})",
            ep,
            model.current_flip_threshold(),
            model.cfg.num_experts
        );

        if let Some(ref vd) = val_data {
            let tv = Instant::now();
            let (vbpb, vmain, vacc, vtoks) = evaluate_bytes_parallel(&model, vd, threads);
            let vdt = tv.elapsed().as_secs_f64().max(1e-9);
            let vb_spd = vd.len() as f64 / vdt;
            let ppl = 2.0f64.powf(vbpb * (vd.len() as f64 / vtoks.max(1) as f64));
            line.push_str(&format!(
                " | val_bpb={vbpb:.4} (main={vmain:.4}, PPL={ppl:.1}, acc={vacc:.1}%, {vb_spd:.0} B/s)"
            ));
        }
        println!("{line}");
    }

    if let Some(ref sp) = save_path {
        let bytes = save_checkpoint(&model, sp, true).unwrap_or_else(|e| {
            eprintln!("Failed to save checkpoint: {e}");
            process::exit(1);
        });
        println!(
            "Saved checkpoint -> {} ({:.2} MB, with embedded BPE + i8 accumulators)",
            sp.display(),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }

    if let Some(ref prompt) = sample_prompt {
        let sample_cfg = SamplingConfig {
            temperature: 0.72,
            top_k: 40,
            top_p: 0.9,
            rep_penalty: 1.08,
            seed: 2026,
        };
        let gen_tokens = if model.tokenizer.is_byte_level() { 340 } else { 110 };
        let (generated, ntok) = generate_text(&model, prompt.as_bytes(), gen_tokens, &sample_cfg);
        println!(
            "\n--- Sample Generation ({} tokens / {} bytes) ---\n{}\n--------------------------------------------------",
            ntok,
            generated.len(),
            String::from_utf8_lossy(&generated)
        );
    }
}

fn cmd_eval(args: &[String]) {
    let mut load_path = String::new();
    let mut data_path = String::new();
    let mut max_bytes: Option<usize> = None;
    let mut threads: usize = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--max-bytes" => max_bytes = Some(next_arg(args, &mut i, "--max-bytes").parse().unwrap()),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if threads == 0 {
        threads = parse_threads(0);
    }
    if load_path.is_empty() || data_path.is_empty() {
        eprintln!("Error: --load and --data are required");
        process::exit(1);
    }

    let model = load_checkpoint(&load_path, false).unwrap_or_else(|e| {
        eprintln!("Failed to load checkpoint: {e}");
        process::exit(1);
    });
    let data = read_bytes_limited(&data_path, max_bytes);

    print_memory_report(&model, threads);
    let t0 = Instant::now();
    let (bpb, main_bpb, acc, toks) = evaluate_bytes_parallel(&model, &data, threads);
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    let b_spd = data.len() as f64 / dt;
    let t_spd = toks as f64 / dt;
    let ppl = 2.0f64.powf(bpb * (data.len() as f64 / toks.max(1) as f64));
    println!(
        "Eval ({} bytes / {} tok, {} threads in {:.2}s): bpb={bpb:.4} | main_bpb={main_bpb:.4} | PPL={ppl:.2} | tok_acc={acc:.2}% | speed={b_spd:.0} B/s ({t_spd:.0} tok/s)",
        data.len(),
        toks,
        threads,
        dt
    );
}

fn cmd_generate(args: &[String]) {
    let mut load_path = String::new();
    let mut prompt = String::from("Once upon a time");
    let mut len: usize = 120;
    let mut scfg = SamplingConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--prompt" => prompt = next_arg(args, &mut i, "--prompt"),
            "--len" => len = next_arg(args, &mut i, "--len").parse().unwrap(),
            "--temp" => scfg.temperature = next_arg(args, &mut i, "--temp").parse().unwrap(),
            "--top-k" => scfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--top-p" => scfg.top_p = next_arg(args, &mut i, "--top-p").parse().unwrap(),
            "--rep-penalty" => scfg.rep_penalty = next_arg(args, &mut i, "--rep-penalty").parse().unwrap(),
            "--seed" => scfg.seed = next_arg(args, &mut i, "--seed").parse().unwrap(),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if load_path.is_empty() {
        eprintln!("Error: --load is required");
        process::exit(1);
    }

    let model = load_checkpoint(&load_path, false).unwrap_or_else(|e| {
        eprintln!("Failed to load checkpoint: {e}");
        process::exit(1);
    });
    let t0 = Instant::now();
    let (out, ntok) = generate_text(&model, prompt.as_bytes(), len, &scfg);
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    println!("{}", String::from_utf8_lossy(&out));
    eprintln!(
        "\n[Generated {} tokens ({} bytes) in {:.3}s = {:.0} tok/s ({:.0} B/s)]",
        ntok,
        out.len().saturating_sub(prompt.len()),
        dt,
        ntok as f64 / dt,
        out.len().saturating_sub(prompt.len()) as f64 / dt
    );
}

fn cmd_chat(args: &[String]) {
    let mut load_path = String::new();
    let mut save_on_exit: Option<PathBuf> = None;
    let mut max_len: usize = 100;
    let mut online_learn = false;
    let mut qa_mode = false;
    let mut scfg = SamplingConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--len" => max_len = next_arg(args, &mut i, "--len").parse().unwrap(),
            "--temp" => scfg.temperature = next_arg(args, &mut i, "--temp").parse().unwrap(),
            "--top-k" => scfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--top-p" => scfg.top_p = next_arg(args, &mut i, "--top-p").parse().unwrap(),
            "--rep-penalty" => {
                scfg.rep_penalty = next_arg(args, &mut i, "--rep-penalty").parse().unwrap()
            }
            "--seed" => scfg.seed = next_arg(args, &mut i, "--seed").parse().unwrap(),
            "--qa" => qa_mode = true,
            "--online-learn" => online_learn = true,
            "--save-on-exit" => {
                save_on_exit = Some(PathBuf::from(next_arg(args, &mut i, "--save-on-exit")))
            }
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if load_path.is_empty() {
        eprintln!("Error: --load is required for `bitlm chat`");
        print_usage();
        process::exit(1);
    }

    let t_load = Instant::now();
    // Always load with accumulators if `--online-learn` is requested (or user can toggle `/learn on`
    // only when accumulators are loaded).
    let model = load_checkpoint(&load_path, online_learn).unwrap_or_else(|e| {
        eprintln!("Failed to load checkpoint {load_path}: {e}");
        process::exit(1);
    });
    println!(
        "=== BitLM Interactive Chat (loaded {} in {:.2}s) ===",
        load_path,
        t_load.elapsed().as_secs_f64()
    );
    print_memory_report(&model, 1);
    println!(
        "Mode: O(1) persistent Matrix State S_t + Scratchpad | qa_template={} | online_learn={} | len={} | temp={:.2}",
        if qa_mode { "Hỏi/Đáp" } else { "raw" },
        if online_learn { "ON" } else { "OFF" },
        max_len,
        scfg.temperature
    );
    println!(
        "Commands: /reset, /learn on|off, /temp <f>, /len <n>, /save <file.bitlm>, /stats, /help, /quit\n"
    );

    let mut ctx = model.new_context();
    let mut recent_history: Vec<u16> = Vec::with_capacity(64);
    let mut rng = XorShift64::new(scfg.seed);
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("you> ");
        let _ = stdout.flush();

        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break, // EOF
            Ok(_) => {}
            Err(e) => {
                eprintln!("Read error: {e}");
                break;
            }
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.starts_with('/') {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            match parts[0] {
                "/quit" | "/exit" => break,
                "/reset" => {
                    ctx.reset();
                    recent_history.clear();
                    println!("[State S_t and Scratchpad reset cleanly.]");
                }
                "/learn" => {
                    if parts.len() >= 2 {
                        match parts[1] {
                            "on" => {
                                if !model.cfg.trainable {
                                    println!("[Note: checkpoint loaded in inference-only mode; restart with --online-learn to update ternary i8 accumulators, or readout bank will still adapt live!]");
                                }
                                online_learn = true;
                                println!("[Online learning: ON]");
                            }
                            "off" => {
                                online_learn = false;
                                println!("[Online learning: OFF]");
                            }
                            _ => println!("Usage: /learn on|off"),
                        }
                    } else {
                        println!(
                            "[Online learning is currently {}]",
                            if online_learn { "ON" } else { "OFF" }
                        );
                    }
                }
                "/temp" => {
                    if let Some(Ok(v)) = parts.get(1).map(|s| s.parse::<f32>()) {
                        scfg.temperature = v.max(0.0);
                        println!("[Temperature set to {:.2}]", scfg.temperature);
                    } else {
                        println!("Usage: /temp <float> (e.g. /temp 0.7)");
                    }
                }
                "/len" => {
                    if let Some(Ok(v)) = parts.get(1).map(|s| s.parse::<usize>()) {
                        max_len = v.clamp(1, 2048);
                        println!("[Generation length set to {} tokens]", max_len);
                    } else {
                        println!("Usage: /len <int> (e.g. /len 120)");
                    }
                }
                "/save" => {
                    if let Some(path) = parts.get(1) {
                        match save_checkpoint(&model, path, model.cfg.trainable) {
                            Ok(bytes) => println!(
                                "[Saved checkpoint -> {} ({:.2} MB)]",
                                path,
                                bytes as f64 / (1024.0 * 1024.0)
                            ),
                            Err(e) => eprintln!("[Save failed: {e}]"),
                        }
                    } else {
                        println!("Usage: /save <path.bitlm>");
                    }
                }
                "/stats" => {
                    let r = model.memory_report();
                    println!(
                        "[Stats] steps={} | flip_T={} | scratchpad_writes={} hits={} | route_H={:.3} | RAM={:.2} MB ({})",
                        model.total_steps.load(Ordering::Relaxed),
                        model.current_flip_threshold(),
                        ctx.scratchpad.total_writes,
                        ctx.scratchpad.total_hits,
                        model.avg_routing_entropy(),
                        if model.cfg.trainable {
                            r.training_bytes() as f64 / (1024.0 * 1024.0)
                        } else {
                            r.inference_bytes() as f64 / (1024.0 * 1024.0)
                        },
                        if model.cfg.trainable { "train" } else { "infer" }
                    );
                }
                "/help" => {
                    println!(
                        "Commands:\n  /reset          Clear recurrent Matrix State S_t & Scratchpad\n  /learn on|off   Toggle live zero-backprop online learning on your prompts\n  /temp <float>   Adjust sampling temperature (0.0 = greedy, 0.7 = balanced)\n  /len <int>      Set max generated tokens per turn\n  /save <file>    Save current (online-adapted) weights to .bitlm\n  /stats          Show live memory, scratchpad, and routing stats\n  /quit           Exit chat"
                    );
                }
                other => println!("Unknown command: {other} (try /help)"),
            }
            continue;
        }

        print!("bitlm> ");
        let _ = stdout.flush();

        // In `--qa` mode, wrap user input cleanly with the Vietnamese SFT template
        // (`Hỏi: <prompt>\nĐáp:`) and reset state per independent question so answers stay crisp.
        let formatted_prompt: String;
        let prompt_bytes: &[u8] = if qa_mode {
            ctx.reset();
            recent_history.clear();
            formatted_prompt = format!("Hỏi: {trimmed}\nĐáp:");
            formatted_prompt.as_bytes()
        } else {
            trimmed.as_bytes()
        };

        let t0 = Instant::now();
        let mut utf8_pending: Vec<u8> = Vec::new();
        let (ntok, nbytes, prompt_bpb) = chat_turn_stream(
            &model,
            &mut ctx,
            &mut recent_history,
            &prompt_bytes,
            max_len,
            online_learn,
            &scfg,
            &mut rng,
            |chunk| {
                utf8_pending.extend_from_slice(chunk);
                match std::str::from_utf8(&utf8_pending) {
                    Ok(valid) => {
                        print!("{valid}");
                        let _ = stdout.flush();
                        utf8_pending.clear();
                    }
                    Err(e) => {
                        let valid_up_to = e.valid_up_to();
                        if valid_up_to > 0 {
                            if let Ok(valid) = std::str::from_utf8(&utf8_pending[..valid_up_to]) {
                                print!("{valid}");
                                let _ = stdout.flush();
                            }
                            utf8_pending.drain(..valid_up_to);
                        }
                        if e.error_len().is_some() {
                            // Truly invalid byte sequence; flush lossily and clear
                            print!("{}", String::from_utf8_lossy(&utf8_pending));
                            let _ = stdout.flush();
                            utf8_pending.clear();
                        }
                    }
                }
            },
        );
        if !utf8_pending.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_pending));
        }

        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let bpb_str = prompt_bpb
            .map(|b| format!(" | prompt_bpb={b:.2}"))
            .unwrap_or_default();
        println!(
            "\n  [{} tok / {} B in {:.3}s = {:.0} tok/s ({:.0} B/s){}{}]\n",
            ntok,
            nbytes,
            dt,
            ntok as f64 / dt,
            nbytes as f64 / dt,
            bpb_str,
            if online_learn { " | LEARNED" } else { "" }
        );
    }

    if let Some(ref sp) = save_on_exit {
        match save_checkpoint(&model, sp, model.cfg.trainable) {
            Ok(bytes) => println!(
                "Saved online-adapted checkpoint -> {} ({:.2} MB)",
                sp.display(),
                bytes as f64 / (1024.0 * 1024.0)
            ),
            Err(e) => eprintln!("Failed to save checkpoint on exit: {e}"),
        }
    }
    println!("Bye!");
}

fn cmd_bench(args: &[String]) {
    let mut data_path = String::new();
    let mut val_path: Option<String> = None;
    let mut train_bytes: usize = 500_000;
    let mut val_bytes: usize = 100_000;
    let mut threads: usize = 4;
    let mut target_vocab: usize = 4096;
    let mut base_cfg = BitLmConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = Some(next_arg(args, &mut i, "--val")),
            "--vocab" => target_vocab = next_arg(args, &mut i, "--vocab").parse().unwrap(),
            "--train-bytes" => train_bytes = next_arg(args, &mut i, "--train-bytes").parse().unwrap(),
            "--val-bytes" => val_bytes = next_arg(args, &mut i, "--val-bytes").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            "--d-bits" => base_cfg.d_bits = next_arg(args, &mut i, "--d-bits").parse().unwrap(),
            "--layers" => base_cfg.num_layers = next_arg(args, &mut i, "--layers").parse().unwrap(),
            "--experts" => base_cfg.num_experts = next_arg(args, &mut i, "--experts").parse().unwrap(),
            "--top-k" => base_cfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if data_path.is_empty() {
        eprintln!("Error: --data is required");
        process::exit(1);
    }

    let train_data = read_bytes_limited(&data_path, Some(train_bytes));
    let val_data = if let Some(ref vp) = val_path {
        read_bytes_limited(vp, Some(val_bytes))
    } else {
        let start = train_data.len().saturating_sub(val_bytes.min(train_data.len() / 5));
        train_data[start..].to_vec()
    };

    let bpe = if target_vocab > 256 {
        BpeTokenizer::train(&train_data, target_vocab)
    } else {
        BpeTokenizer::byte_level()
    };

    println!(
        "=== BitLM v5 Byte vs BPE-{} Benchmark ({threads} thread(s)) ===",
        bpe.vocab_size
    );
    println!("train={} bytes | val={} bytes\n", train_data.len(), val_data.len());

    let variants: [(&str, bool); 2] = [
        ("BitLM v5 Byte-256 (Baseline)", false),
        ("BitLM v5 BPE-Token (4x Horizon)", true),
    ];

    println!(
        "{:<34} | {:>8} | {:>8} | {:>10} | {:>10} | {:>7}",
        "Mode", "Val BPB", "Main BPB", "Train B/s", "Infer B/s", "Route H"
    );
    println!("{}", "-".repeat(92));

    for (name, use_bpe) in variants {
        let tok = if use_bpe {
            bpe.clone()
        } else {
            BpeTokenizer::byte_level()
        };
        let mut cfg = base_cfg.clone();
        cfg.surprise_threshold_bits = ((tok.vocab_size as f32).log2() * 0.38).max(2.5);
        let model = BitLm::with_tokenizer(cfg, tok);
        model.set_anneal_horizon(train_data.len() as u64);

        let t_tr = Instant::now();
        let (_, _, _, _, bytes_tr) = train_epoch_parallel(&model, &train_data, threads);
        let tr_speed = bytes_tr as f64 / t_tr.elapsed().as_secs_f64().max(1e-9);
        let route_h = model.avg_routing_entropy();

        let t_ev = Instant::now();
        let (vbpb, vmain, _, _) = evaluate_bytes_parallel(&model, &val_data, threads);
        let ev_speed = val_data.len() as f64 / t_ev.elapsed().as_secs_f64().max(1e-9);

        println!(
            "{:<34} | {:>8.4} | {:>8.4} | {:>10.0} | {:>10.0} | {:>7.3}",
            name, vbpb, vmain, tr_speed, ev_speed, route_h
        );
    }
}

/// Parses `<|endoftext|>`-separated Q&A samples into `(tokens, answer_loss_mask)` pairs.
/// When `"Đáp:"` appears in a sample, marks answer tokens with `true` (and optionally also
/// includes full-sequence loss for language fluency).
fn parse_v7_qa_samples(
    text: &str,
    tokenizer: &BpeTokenizer,
    max_seq_len: usize,
    answer_only_mask: bool,
) -> Vec<(Vec<u16>, Option<Vec<bool>>)> {
    let mut out = Vec::new();
    for raw_block in text.split("<|endoftext|>") {
        let block = raw_block.trim();
        if block.len() < 8 {
            continue;
        }
        let full = format!("{block}\n<|endoftext|>");
        let mut toks = tokenizer.encode(full.as_bytes());
        if toks.len() < 4 {
            continue;
        }
        if toks.len() > max_seq_len {
            toks.truncate(max_seq_len);
        }
        let mask = if answer_only_mask {
            if let Some(pos) = block.find("Đáp:") {
                let prefix = &block[..pos + "Đáp:".len()];
                let prefix_len = tokenizer.encode(prefix.as_bytes()).len();
                let mut m = vec![false; toks.len() - 1];
                let start = prefix_len.saturating_sub(1).min(m.len());
                for flag in &mut m[start..] {
                    *flag = true;
                }
                if m.iter().any(|&v| v) {
                    Some(m)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        out.push((toks, mask));
    }
    out
}

fn cmd_v7_train(args: &[String]) {
    let mut data_path = String::new();
    let mut val_path: Option<String> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut target_vocab: usize = 2048;
    let mut steps: usize = 1200;
    let mut batch_size: usize = 8;
    let mut lr: f32 = 4.0e-3;
    let mut answer_only = false;
    let mut cfg = BitNetConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = Some(next_arg(args, &mut i, "--val")),
            "--save" => save_path = Some(PathBuf::from(next_arg(args, &mut i, "--save"))),
            "--vocab" => target_vocab = next_arg(args, &mut i, "--vocab").parse().unwrap(),
            "--d-model" => cfg.d_model = next_arg(args, &mut i, "--d-model").parse().unwrap(),
            "--layers" => cfg.n_layers = next_arg(args, &mut i, "--layers").parse().unwrap(),
            "--heads" => cfg.n_heads = next_arg(args, &mut i, "--heads").parse().unwrap(),
            "--kv-heads" => cfg.n_kv_heads = next_arg(args, &mut i, "--kv-heads").parse().unwrap(),
            "--ffn" => cfg.ffn_dim = next_arg(args, &mut i, "--ffn").parse().unwrap(),
            "--experts" => cfg.num_experts = next_arg(args, &mut i, "--experts").parse().unwrap(),
            "--top-k" => cfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--seq-len" => cfg.max_seq_len = next_arg(args, &mut i, "--seq-len").parse().unwrap(),
            "--steps" => steps = next_arg(args, &mut i, "--steps").parse().unwrap(),
            "--batch" => batch_size = next_arg(args, &mut i, "--batch").parse().unwrap(),
            "--lr" => lr = next_arg(args, &mut i, "--lr").parse().unwrap(),
            "--answer-only" => answer_only = true,
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if data_path.is_empty() {
        eprintln!("Error: --data is required for v7-train");
        print_usage();
        process::exit(1);
    }

    let train_text = fs::read_to_string(&data_path).unwrap_or_else(|e| {
        eprintln!("Error reading {data_path}: {e}");
        process::exit(1);
    });
    let val_text = val_path.as_ref().map(|p| {
        fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("Error reading {p}: {e}");
            process::exit(1);
        })
    });

    let t_bpe = Instant::now();
    let bpe = BpeTokenizer::train(train_text.as_bytes(), target_vocab);
    println!(
        "BitLM v7 (Pure 1.58-bit Neural STE) | Trained BPE vocab={} in {:.2}s",
        bpe.vocab_size,
        t_bpe.elapsed().as_secs_f64()
    );

    let train_samples = parse_v7_qa_samples(&train_text, &bpe, cfg.max_seq_len, answer_only);
    let val_samples = val_text
        .as_ref()
        .map(|vt| parse_v7_qa_samples(vt, &bpe, cfg.max_seq_len, answer_only))
        .unwrap_or_default();

    if cfg.n_kv_heads == 0 || cfg.n_kv_heads > cfg.n_heads || cfg.n_heads % cfg.n_kv_heads != 0 {
        cfg.n_kv_heads = cfg.n_heads;
    }
    let mut model = BitNetV7::new(cfg, bpe);
    println!(
        "Model: d_model={} | layers={} | heads={}/{} (GQA) | ffn={} | experts={}/top-{} | seq_len={} | vocab={}",
        model.cfg.d_model,
        model.cfg.n_layers,
        model.cfg.n_heads,
        model.cfg.kv_heads(),
        model.cfg.ffn_dim,
        model.cfg.effective_experts(),
        model.cfg.effective_top_k(),
        model.cfg.max_seq_len,
        model.cfg.vocab_size
    );
    println!(
        "Params: {:.2}M total ({:.2}M active/tok, {:.2}M 1.58-bit ternary) | Packed Infer RAM: {:.2} MB",
        model.total_params() as f64 / 1e6,
        model.active_params() as f64 / 1e6,
        model.ternary_params() as f64 / 1e6,
        model.packed_inference_bytes() as f64 / (1024.0 * 1024.0),
    );
    println!(
        "Dataset: {} train Q&A samples, {} val samples | steps={} | batch={} | peak_lr={:.4}",
        train_samples.len(),
        val_samples.len(),
        steps,
        batch_size,
        lr
    );
    println!("----------------------------------------------------------------------------------------");

    if !val_samples.is_empty() {
        let (vl, vbpb, vacc) = model.evaluate_sequences(&val_samples);
        println!("Init      | val_loss={vl:.4} | val_bpb={vbpb:.4} | val_acc={vacc:.1}%");
    }

    let mut rng = XorShift64::new(2026);
    let mut indices: Vec<usize> = (0..train_samples.len()).collect();
    let mut cursor = 0usize;
    let t0 = Instant::now();
    let mut log_loss = 0.0f64;
    let mut log_acc = 0.0f64;
    let mut log_toks = 0usize;
    let mut log_steps = 0usize;
    let log_every = (steps / 12).max(25);

    for step in 1..=steps {
        // Warmup (5%) + cosine decay to 10% of peak lr
        let warmup = (steps / 20).max(10);
        let cur_lr = if step <= warmup {
            lr * (step as f32 / warmup as f32)
        } else {
            let prog = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
            let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            lr * (0.1 + 0.9 * cos)
        };

        let mut batch = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if cursor >= indices.len() {
                // Fisher-Yates shuffle each epoch
                for k in (1..indices.len()).rev() {
                    let j = (rng.next_u64() as usize) % (k + 1);
                    indices.swap(k, j);
                }
                cursor = 0;
            }
            batch.push(train_samples[indices[cursor]].clone());
            cursor += 1;
        }

        let (loss, acc, ntok) = model.train_batch_parallel(&batch, cur_lr, 0.01, 1.0);
        log_loss += loss;
        log_acc += acc;
        log_toks += ntok;
        log_steps += 1;

        if step % log_every == 0 || step == steps {
            let avg_l = log_loss / log_steps as f64;
            let avg_a = log_acc / log_steps as f64;
            let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
            let tok_s = log_toks as f64 / elapsed;
            let mut line = format!(
                "Step {:>4}/{steps} | lr={cur_lr:.4} | train_loss={avg_l:.4} (acc={avg_a:.1}%) | {:.0} tok/s",
                step, tok_s
            );
            if !val_samples.is_empty() && (step % (log_every * 2) == 0 || step == steps) {
                let (vl, vbpb, vacc) = model.evaluate_sequences(&val_samples);
                line.push_str(&format!(
                    " | val_loss={vl:.4} (bpb={vbpb:.4}, acc={vacc:.1}%)"
                ));
            }
            println!("{line}");
            log_loss = 0.0;
            log_acc = 0.0;
            log_steps = 0;
        }
    }

    if let Some(ref sp) = save_path {
        let bytes = model.save_packed(sp).unwrap_or_else(|e| {
            eprintln!("Save failed: {e}");
            process::exit(1);
        });
        println!(
            "Saved 1.58-bit packed checkpoint -> {} ({:.2} MB, 2 bits/ternary weight!)",
            sp.display(),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

fn cmd_v7_chat(args: &[String]) {
    use bitlm::bitnet_gpu::BitNetV7Accel;
    use bitlm::zero_wht_gpu::ComputeDevice;

    let mut load_path = String::new();
    let mut max_len: usize = 80;
    let mut threads: usize = 0;
    let mut gpu_layers: Option<usize> = None;
    let mut req_device = ComputeDevice::Cpu;
    let mut qa_mode = false;
    let mut chatml_mode = false;
    let mut no_think = false;
    let mut system_msg = "Bạn là trợ lý AI BitLM 1.58-bit thông minh, trả lời chính xác và ngắn gọn.".to_string();
    let mut one_shot_prompt: Option<String> = None;
    let mut scfg = SamplingConfig {
        temperature: 0.25,
        top_k: 20,
        top_p: 0.9,
        rep_penalty: 1.05,
        seed: 2026,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--len" => max_len = next_arg(args, &mut i, "--len").parse().unwrap(),
            "--temp" => scfg.temperature = next_arg(args, &mut i, "--temp").parse().unwrap(),
            "--top-k" => scfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--top-p" => scfg.top_p = next_arg(args, &mut i, "--top-p").parse().unwrap(),
            "--rep-penalty" => scfg.rep_penalty = next_arg(args, &mut i, "--rep-penalty").parse().unwrap(),
            "--seed" => scfg.seed = next_arg(args, &mut i, "--seed").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            "--gpu-layers" => gpu_layers = Some(next_arg(args, &mut i, "--gpu-layers").parse().unwrap()),
            "--device" => {
                let s = next_arg(args, &mut i, "--device");
                req_device = ComputeDevice::parse(&s).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
            }
            "--qa" => qa_mode = true,
            "--chatml" => chatml_mode = true,
            "--no-think" => no_think = true,
            "--system" => system_msg = next_arg(args, &mut i, "--system"),
            "--prompt" => one_shot_prompt = Some(next_arg(args, &mut i, "--prompt")),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if threads == 0 {
        threads = parse_threads(0);
    }

    if load_path.is_empty() {
        eprintln!("Error: --load is required for v7-chat");
        process::exit(1);
    }

    let t0 = Instant::now();
    let model = BitNetV7::load_packed(&load_path).unwrap_or_else(|e| {
        eprintln!("Failed to load v7 checkpoint {load_path}: {e}");
        process::exit(1);
    });
    let load_s = t0.elapsed().as_secs_f64();
    let mut gpu_accel = BitNetV7Accel::try_new_with_layers(&model, req_device, gpu_layers, threads).unwrap_or_else(|e| {
        eprintln!("Failed to initialize GPU backend ({}): {e}", req_device.label());
        process::exit(1);
    });
    let backend_str = if let Some(ref g) = gpu_accel {
        g.label()
    } else if model.cfg.use_group128_lut {
        format!("CPU W2g128+FWHT NEON ({threads}T)")
    } else if model.cfg.use_symm_2bit {
        format!("CPU W2A8 ParetoQ NEON ({threads}T)")
    } else {
        format!("CPU W1.58A8 NEON ({threads}T)")
    };
    let mode_lbl = if model.cfg.use_group128_lut {
        if model.cfg.use_hadamard_128 { "2.125-bit Combo Vang (FWHT-128+G128+LUT)" } else { "2.125-bit Group-128+LUT" }
    } else if model.cfg.use_symm_2bit {
        "2.0-bit ParetoQ"
    } else {
        "1.58-bit"
    };
    println!(
        "=== BitLM v7 Pure {} Neural Chat ({} | loaded {} in {:.3}s) ===",
        mode_lbl,
        backend_str,
        load_path,
        load_s
    );
    println!(
        "Arch: d={} L={} H={}/{} FFN={} MoE={}/top-{} | Params: {:.2}M ({:.2}M active) | 2-bit RAM: {:.2} MB | threads={} | qa={} | temp={:.2}",
        model.cfg.d_model,
        model.cfg.n_layers,
        model.cfg.n_heads,
        model.cfg.kv_heads(),
        model.cfg.ffn_dim,
        model.cfg.effective_experts(),
        model.cfg.effective_top_k(),
        model.total_params() as f64 / 1e6,
        model.active_params() as f64 / 1e6,
        model.packed_inference_bytes() as f64 / (1024.0 * 1024.0),
        threads,
        qa_mode,
        scfg.temperature
    );
    println!("Commands: /temp <f>, /len <n>, /quit\n");

    let format_turn = |user_text: &str| -> String {
        if chatml_mode {
            let suffix = if no_think { "<think>\n\n</think>\n" } else { "" };
            format!(
                "<|im_start|>system\n{system_msg}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n{suffix}"
            )
        } else if qa_mode {
            format!("Hỏi: {user_text}\nĐáp:")
        } else {
            user_text.to_string()
        }
    };

    let mut rng = XorShift64::new(scfg.seed);
    let mut stdout = io::stdout();

    if let Some(raw_prompt) = one_shot_prompt {
        let prompt_clean = raw_prompt.replace("\\n", "\n");
        let formatted = format_turn(&prompt_clean);
        print!("bitlm-v7> ");
        let _ = stdout.flush();
        let tg = Instant::now();
        let mut utf8_pending: Vec<u8> = Vec::new();
        let mut on_chunk = |chunk: &[u8]| {
            utf8_pending.extend_from_slice(chunk);
            match std::str::from_utf8(&utf8_pending) {
                Ok(valid) => {
                    print!("{valid}");
                    let _ = stdout.flush();
                    utf8_pending.clear();
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&utf8_pending[..valid_up_to]) {
                            print!("{valid}");
                            let _ = stdout.flush();
                        }
                        utf8_pending.drain(..valid_up_to);
                    }
                    if e.error_len().is_some() {
                        print!("{}", String::from_utf8_lossy(&utf8_pending));
                        let _ = stdout.flush();
                        utf8_pending.clear();
                    }
                }
            }
        };
        let (ntok, nbytes) = if let Some(ref mut g) = gpu_accel {
            g.generate_stream(&model, formatted.as_bytes(), max_len, &scfg, &mut rng, &mut on_chunk)
        } else {
            model.generate_stream(formatted.as_bytes(), max_len, &scfg, &mut rng, threads, &mut on_chunk)
        };
        if !utf8_pending.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_pending));
        }
        let dt = tg.elapsed().as_secs_f64().max(1e-9);
        println!(
            "\n  [{} tok / {} B in {:.3}s = {:.0} tok/s ({:.0} B/s)]",
            ntok,
            nbytes,
            dt,
            ntok as f64 / dt,
            nbytes as f64 / dt
        );
        return;
    }

    let stdin = io::stdin();

    loop {
        print!("you> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('/') {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            match parts[0] {
                "/quit" | "/exit" => break,
                "/temp" => {
                    if let Some(Ok(v)) = parts.get(1).map(|s| s.parse::<f32>()) {
                        scfg.temperature = v.max(0.0);
                        println!("[Temperature = {:.2}]", scfg.temperature);
                    }
                }
                "/len" => {
                    if let Some(Ok(v)) = parts.get(1).map(|s| s.parse::<usize>()) {
                        max_len = v.clamp(1, 2048);
                        println!("[Length = {}]", max_len);
                    }
                }
                _ => println!("Commands: /temp <f>, /len <n>, /quit"),
            }
            continue;
        }

        let unescaped = trimmed.replace("\\n", "\n");
        let formatted = format_turn(&unescaped);

        print!("bitlm-v7> ");
        let _ = stdout.flush();
        let tg = Instant::now();
        let mut utf8_pending: Vec<u8> = Vec::new();
        let mut on_chunk = |chunk: &[u8]| {
            utf8_pending.extend_from_slice(chunk);
            match std::str::from_utf8(&utf8_pending) {
                Ok(valid) => {
                    print!("{valid}");
                    let _ = stdout.flush();
                    utf8_pending.clear();
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&utf8_pending[..valid_up_to]) {
                            print!("{valid}");
                            let _ = stdout.flush();
                        }
                        utf8_pending.drain(..valid_up_to);
                    }
                    if e.error_len().is_some() {
                        print!("{}", String::from_utf8_lossy(&utf8_pending));
                        let _ = stdout.flush();
                        utf8_pending.clear();
                    }
                }
            }
        };
        let (ntok, nbytes) = if let Some(ref mut g) = gpu_accel {
            g.generate_stream(&model, formatted.as_bytes(), max_len, &scfg, &mut rng, &mut on_chunk)
        } else {
            model.generate_stream(formatted.as_bytes(), max_len, &scfg, &mut rng, threads, &mut on_chunk)
        };
        if !utf8_pending.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_pending));
        }
        let dt = tg.elapsed().as_secs_f64().max(1e-9);
        println!(
            "\n  [{} tok / {} B in {:.3}s = {:.0} tok/s ({:.0} B/s)]\n",
            ntok,
            nbytes,
            dt,
            ntok as f64 / dt,
            nbytes as f64 / dt
        );
    }
    println!("Bye!");
}

fn cmd_v7_eval(args: &[String]) {
    use bitlm::bitnet::{KvCache, V7Scratch};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut load_path = String::new();
    let mut val_path = "data/vi_wiki/val.txt".to_string();
    let mut max_bytes: usize = 200_000;
    let mut threads: usize = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--val" => val_path = next_arg(args, &mut i, "--val"),
            "--max-bytes" => max_bytes = next_arg(args, &mut i, "--max-bytes").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if load_path.is_empty() {
        eprintln!("Error: --load is required for v7-eval");
        process::exit(1);
    }
    if threads == 0 {
        threads = parse_threads(0);
    }

    let t0 = Instant::now();
    let model = BitNetV7::load_packed(&load_path).unwrap_or_else(|e| {
        eprintln!("Failed to load v7 checkpoint {load_path}: {e}");
        process::exit(1);
    });
    let load_s = t0.elapsed().as_secs_f64();
    let text = fs::read_to_string(&val_path).unwrap_or_else(|e| {
        eprintln!("Failed to read val file {val_path}: {e}");
        process::exit(1);
    });

    // Match `evaluate_vi_wiki_bpb` in `scripts/train_bitlm158.py` exactly.
    let mut docs: Vec<(Vec<u32>, usize)> = Vec::new();
    let mut cur_ids: Vec<u32> = Vec::new();
    let mut cur_words: usize = 0;
    let mut acc_bytes: usize = 0;
    for ln in text.lines() {
        if acc_bytes >= max_bytes {
            break;
        }
        let tr = ln.trim();
        if tr.len() < 20 || tr.starts_with('=') {
            if cur_ids.len() >= 4 {
                docs.push((std::mem::take(&mut cur_ids), cur_words));
            }
            cur_ids.clear();
            cur_words = 0;
            continue;
        }
        let ids = model.encode_u32(tr.as_bytes());
        if ids.len() < 4 {
            continue;
        }
        for &id in &ids[1..] {
            acc_bytes += model.token_bytes_u32(id).len().max(1);
        }
        cur_ids.extend_from_slice(&ids);
        cur_words += tr.split_whitespace().count();
    }
    if cur_ids.len() >= 4 {
        docs.push((cur_ids, cur_words));
    }

    let max_seq = model.cfg.max_seq_len;
    let mut chunks: Vec<Vec<u32>> = Vec::new();
    let mut total_words: usize = 0;
    for (ids, nw) in &docs {
        total_words += *nw;
        let mut start = 0usize;
        while start + 1 < ids.len() {
            let end = (start + max_seq + 1).min(ids.len());
            if end - start >= 2 {
                chunks.push(ids[start..end].to_vec());
            }
            start += max_seq;
        }
    }

    let te = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let workers = threads.min(chunks.len().max(1));
    let partials: Vec<(f64, f64, usize, usize, usize, usize)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let m_ref = &model;
            let c_ref = &chunks;
            let idx_ref = &next_idx;
            handles.push(s.spawn(move || {
                let mut sc = V7Scratch::new(&m_ref.cfg);
                let mut cache = KvCache::new(&m_ref.cfg);
                let mut logits = vec![0.0f32; m_ref.cfg.vocab_size];
                let mut sum_nll = 0.0f64;
                let mut sum_bits = 0.0f64;
                let mut n_bytes = 0usize;
                let mut top1_ok = 0usize;
                let mut top5_ok = 0usize;
                let mut n_toks = 0usize;
                let inv_ln2 = 1.0f64 / std::f64::consts::LN_2;

                loop {
                    let ci = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= c_ref.len() {
                        break;
                    }
                    let chunk = &c_ref[ci];
                    cache.clear();
                    for t in 0..(chunk.len() - 1) {
                        m_ref.forward_one_token_fast_u32(
                            chunk[t],
                            &mut cache,
                            &mut sc,
                            &mut logits,
                            1,
                        );
                        let target = chunk[t + 1] as usize;
                        let target_logit = logits[target];
                        let mut max_l = f32::NEG_INFINITY;
                        let mut better = 0usize;
                        for &l in &logits {
                            if l > max_l {
                                max_l = l;
                            }
                            if l > target_logit {
                                better += 1;
                            }
                        }
                        let mut sum_e = 0.0f64;
                        for &l in &logits {
                            sum_e += ((l - max_l) as f64).exp();
                        }
                        let nll = -((target_logit - max_l) as f64 - sum_e.ln());
                        sum_nll += nll;
                        sum_bits += nll * inv_ln2;
                        n_bytes += m_ref.token_bytes_u32(chunk[t + 1]).len().max(1);
                        if better == 0 {
                            top1_ok += 1;
                        }
                        if better < 5 {
                            top5_ok += 1;
                        }
                        n_toks += 1;
                    }
                }
                (sum_nll, sum_bits, n_bytes, top1_ok, top5_ok, n_toks)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut sum_nll = 0.0f64;
    let mut sum_bits = 0.0f64;
    let mut n_bytes = 0usize;
    let mut top1_ok = 0usize;
    let mut top5_ok = 0usize;
    let mut n_toks = 0usize;
    for (sn, sb, nb, t1, t5, nt) in partials {
        sum_nll += sn;
        sum_bits += sb;
        n_bytes += nb;
        top1_ok += t1;
        top5_ok += t5;
        n_toks += nt;
    }

    let bpb = sum_bits / n_bytes.max(1) as f64;
    let word_ppl = (sum_nll / total_words.max(1) as f64).min(20.0).exp();
    let t1 = 100.0 * top1_ok as f64 / n_toks.max(1) as f64;
    let t5 = 100.0 * top5_ok as f64 / n_toks.max(1) as f64;
    let dt = te.elapsed().as_secs_f64().max(1e-9);
    println!(
        "=== BitLM v7 Packed 1.58-bit Eval ({} | load {:.3}s | {} threads) ===",
        load_path,
        load_s,
        workers
    );
    println!(
        "Val={} | docs={} chunks={} toks={} bytes={} words={} | {:.1}s ({:.0} tok/s)",
        val_path,
        docs.len(),
        chunks.len(),
        n_toks,
        n_bytes,
        total_words,
        dt,
        n_toks as f64 / dt
    );
    println!(
        "Val Pure BPB={:.4} | Word PPL={:.1} | T1={:.1}% | T5={:.1}%",
        bpb, word_ppl, t1, t5
    );
}

fn cmd_serve(args: &[String]) {
    use bitlm::zero_wht_gpu::ComputeDevice;

    let mut load_path = String::new();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut threads: usize = 0;
    let mut gpu_layers: Option<usize> = None;
    let mut req_device = ComputeDevice::Auto;
    let mut no_think = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--host" => host = next_arg(args, &mut i, "--host"),
            "--port" => port = next_arg(args, &mut i, "--port").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            "--gpu-layers" => gpu_layers = Some(next_arg(args, &mut i, "--gpu-layers").parse().unwrap()),
            "--no-think" => no_think = true,
            "--device" => {
                let s = next_arg(args, &mut i, "--device");
                req_device = ComputeDevice::parse(&s).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
            }
            other => {
                eprintln!("Unknown flag for serve: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if load_path.is_empty() {
        eprintln!("Error: --load is required for serve");
        process::exit(1);
    }
    if threads == 0 {
        threads = parse_threads(0);
    }
    bitlm::serve::run_serve(&load_path, &host, port, req_device, gpu_layers, threads, no_think);
}

fn cmd_v7_bench(args: &[String]) {
    use bitlm::bitnet::{KvCache, V7Scratch};
    use bitlm::bitnet_gpu::BitNetV7Accel;
    use bitlm::zero_wht_gpu::ComputeDevice;

    let mut load_path: Option<String> = None;
    let mut tokens_to_gen: usize = 128;
    let mut threads: usize = 0;
    let mut gpu_layers: Option<usize> = None;
    let mut req_device = ComputeDevice::Cpu;
    let mut cfg = BitNetConfig {
        vocab_size: 4096,
        d_model: 2048,
        n_layers: 16,
        n_heads: 16,
        n_kv_heads: 4,
        ffn_dim: 1024,
        num_experts: 16,
        top_k: 2,
        max_seq_len: 512,
        seed: 2026,
        ..BitNetConfig::default()
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = Some(next_arg(args, &mut i, "--load")),
            "--d-model" => cfg.d_model = next_arg(args, &mut i, "--d-model").parse().unwrap(),
            "--layers" => cfg.n_layers = next_arg(args, &mut i, "--layers").parse().unwrap(),
            "--heads" => cfg.n_heads = next_arg(args, &mut i, "--heads").parse().unwrap(),
            "--kv-heads" => cfg.n_kv_heads = next_arg(args, &mut i, "--kv-heads").parse().unwrap(),
            "--ffn" => cfg.ffn_dim = next_arg(args, &mut i, "--ffn").parse().unwrap(),
            "--experts" => cfg.num_experts = next_arg(args, &mut i, "--experts").parse().unwrap(),
            "--top-k" => cfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--vocab" => cfg.vocab_size = next_arg(args, &mut i, "--vocab").parse().unwrap(),
            "--seq-len" => cfg.max_seq_len = next_arg(args, &mut i, "--seq-len").parse().unwrap(),
            "--tokens" => tokens_to_gen = next_arg(args, &mut i, "--tokens").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            "--gpu-layers" => gpu_layers = Some(next_arg(args, &mut i, "--gpu-layers").parse().unwrap()),
            "--swiglu" => cfg.use_swiglu = true,
            "--combo" => {
                cfg.use_symm_2bit = true;
                cfg.use_group128_lut = true;
                cfg.use_hadamard_128 = true;
                cfg.use_swiglu = true;
            }
            "--device" => {
                let s = next_arg(args, &mut i, "--device");
                req_device = ComputeDevice::parse(&s).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
            }
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if threads == 0 {
        threads = parse_threads(0);
    }

    let t_init = Instant::now();
    let model = if let Some(ref lp) = load_path {
        BitNetV7::load_packed(lp).unwrap_or_else(|e| {
            eprintln!("Failed to load {lp}: {e}");
            process::exit(1);
        })
    } else {
        BitNetV7::new_inference_random(cfg, BpeTokenizer::byte_level())
    };
    let init_dt = t_init.elapsed().as_secs_f64();

    let total_p = model.total_params();
    let active_p = model.active_params();
    let ternary_p = model.ternary_params();
    let ram_mb = model.packed_inference_bytes() as f64 / (1024.0 * 1024.0);
    let fp16_mb = (total_p * 2) as f64 / (1024.0 * 1024.0);

    println!("=== BitLM v7 W1.58A8 CPU Inference Benchmark ===");
    println!(
        "Source : {} (loaded/init in {:.3}s)",
        load_path.as_deref().unwrap_or("synthetic 2-bit packed model"),
        init_dt
    );
    println!(
        "Arch   : d={} | layers={} | heads={}/{} (GQA) | ffn={} | experts={}/top-{} | vocab={}",
        model.cfg.d_model,
        model.cfg.n_layers,
        model.cfg.n_heads,
        model.cfg.kv_heads(),
        model.cfg.ffn_dim,
        model.cfg.effective_experts(),
        model.cfg.effective_top_k(),
        model.cfg.vocab_size
    );
    let w_lbl = if model.cfg.use_group128_lut {
        if model.cfg.use_hadamard_128 { "2.125-bit Combo Vang (FWHT-128+G128+LUT)" } else { "2.125-bit Group-128+LUT" }
    } else if model.cfg.use_symm_2bit {
        "2.0-bit ParetoQ"
    } else {
        "1.58-bit ternary"
    };
    println!(
        "Params : {:.2}M total | {:.2}M active/tok ({:.1}%) | {:.2}M {}",
        total_p as f64 / 1e6,
        active_p as f64 / 1e6,
        100.0 * active_p as f64 / total_p.max(1) as f64,
        ternary_p as f64 / 1e6,
        w_lbl
    );
    println!(
        "Memory : {:.2} MB packed 2-bit RAM vs {:.2} MB FP16 ({:.1}x smaller!)",
        ram_mb,
        fp16_mb,
        fp16_mb / ram_mb.max(1e-6)
    );

    if let Some(mut gpu) = BitNetV7Accel::try_new_with_layers(&model, req_device, gpu_layers, threads).unwrap_or_else(|e| {
        eprintln!("Failed to initialize GPU backend ({}): {e}", req_device.label());
        process::exit(1);
    }) {
        println!("GPU    : {}", gpu.label());

        // Exact numerical parity check (CPU vs GPU on 3 consecutive tokens, verifying KV-cache + RoPE + QK-Norm!)
        let mut cache_cpu = KvCache::new(&model.cfg);
        let mut sc_cpu = V7Scratch::new(&model.cfg);
        let mut cpu_logits = vec![0.0f32; model.cfg.vocab_size];
        let mut gpu_logits = vec![0.0f32; model.cfg.vocab_size];
        gpu.clear_kv();
        let mut max_diff = 0.0f32;
        let mut all_top1_match = true;
        for &tok in &[1u32, 42u32.min((model.cfg.vocab_size - 1) as u32), 7u32.min((model.cfg.vocab_size - 1) as u32)] {
            model.forward_one_token_fast_u32(tok, &mut cache_cpu, &mut sc_cpu, &mut cpu_logits, threads);
            gpu.step_logits_model(&model, tok, &mut gpu_logits);
            let mut c_best = (0usize, f32::NEG_INFINITY);
            let mut g_best = (0usize, f32::NEG_INFINITY);
            for (idx, (&cv, &gv)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
                max_diff = max_diff.max((cv - gv).abs());
                if cv > c_best.1 { c_best = (idx, cv); }
                if gv > g_best.1 { g_best = (idx, gv); }
            }
            if c_best.0 != g_best.0 {
                all_top1_match = false;
            }
        }
        println!(
            "Parity : CPU vs GPU (3-step KV+RoPE) max_abs_diff={:.5} | top1_exact={}",
            max_diff, all_top1_match
        );

        // Warmup 4 tokens on GPU
        gpu.clear_kv();
        for t in 0..4u32 {
            let _ = gpu.step_greedy_model(&model, (t * 17 + 1) % model.cfg.vocab_size as u32);
        }

        // Measure GPU greedy decode throughput
        gpu.clear_kv();
        let mut next_tok: u32 = 1;
        let t0 = Instant::now();
        for _ in 0..tokens_to_gen {
            next_tok = gpu.step_greedy_model(&model, next_tok);
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let tok_s = tokens_to_gen as f64 / dt;
        let ms_tok = 1000.0 / tok_s;
        let active_gops = (active_p as f64 * 2.0 * tok_s) / 1e9;
        println!(
            "Run GPU: {:>4} tok in {:.3}s -> {:>8.1} tok/s ({:>6.2} ms/tok | {:>6.2} eff. GOPS | last_tok={})",
            tokens_to_gen, dt, tok_s, ms_tok, active_gops, next_tok
        );
        return;
    }

    let mut cache = KvCache::new(&model.cfg);
    let mut sc = V7Scratch::new(&model.cfg);
    let mut logits = vec![0.0f32; model.cfg.vocab_size];

    // Warmup 8 tokens
    for t in 0..8usize {
        let tok = ((t * 31 + 7) % model.cfg.vocab_size) as u16;
        model.forward_one_token_fast(tok, &mut cache, &mut sc, &mut logits, threads);
    }

    // Measure 1-thread vs N-thread throughput
    let thread_modes: Vec<usize> = if threads > 1 {
        vec![1, threads]
    } else {
        vec![1]
    };

    for &th in &thread_modes {
        cache.clear();
        let mut next_tok: u32 = 1;
        let t0 = Instant::now();
        for _ in 0..tokens_to_gen {
            model.forward_one_token_fast_u32(next_tok, &mut cache, &mut sc, &mut logits, th);
            // Greedy argmax to prevent dead-code elimination
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = idx;
                }
            }
            next_tok = best_i as u32;
        }
        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let tok_s = tokens_to_gen as f64 / dt;
        let ms_tok = 1000.0 / tok_s;
        let active_gops = (active_p as f64 * 2.0 * tok_s) / 1e9;
        println!(
            "Run {:>2}T: {:>4} tok in {:.3}s -> {:>8.1} tok/s ({:>6.2} ms/tok | {:>6.2} eff. GOPS)",
            th, tokens_to_gen, dt, tok_s, ms_tok, active_gops
        );
    }
}

fn cmd_zero_bench(args: &[String]) {
    use bitlm::zero::{
        MultiHopCircuit, SparsePredictiveLm, parse_qa_pairs, read_zero_ops, reset_zero_ops,
        run_gauntlet1_associative_recall, run_gauntlet2_multihop,
    };

    let mut data_path = String::from("data/vi_qa_v7/train.txt");
    let mut val_path = String::from("data/vi_qa_v7/val.txt");
    let mut v7_path = String::from("data/vi_qa_v7.bitnet");
    let mut epochs: usize = 3;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = next_arg(args, &mut i, "--val"),
            "--v7" => v7_path = next_arg(args, &mut i, "--v7"),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap(),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    println!("==========================================================================================");
    println!("  BitLM-Zero Feasibility Gauntlet (Non-Transformer | 0 Dense MatMuls | 0 Backprop)");
    println!("==========================================================================================\n");

    // --- GAUNTLET 1: 1-Shot Associative Recall ---
    println!("--- [GAUNTLET 1] One-Shot Associative Recall (SDR + Kanerva SDM Inverted Index) ---");
    println!(
        "{:<10} | {:<10} | {:>8} | {:>11} | {:>13} | {:>15}",
        "Pairs (N)", "Noise Bits", "Acc (%)", "Latency/Q", "Int Ops/Q", "Dense Attn MACs"
    );
    println!("{}", "-".repeat(82));
    for &(n_pairs, noise) in &[(16usize, 0usize), (64, 0), (64, 6), (256, 0), (256, 6)] {
        let r = run_gauntlet1_associative_recall(n_pairs, 10, noise, 2026 + n_pairs as u64);
        let ratio = r.dense_attn_muls_equiv as f64 / r.avg_ops_per_query.max(1.0);
        println!(
            "{:<10} | {:<10} | {:>7.2}% | {:>8.2} us | {:>13.0} | {:>9} ({:.1}x fewer)",
            r.num_pairs, noise, r.accuracy_pct, r.avg_query_us, r.avg_ops_per_query, r.dense_attn_muls_equiv, ratio
        );
    }

    // --- GAUNTLET 2: Multi-Hop Transitive Reasoning ---
    println!("\n--- [GAUNTLET 2] Multi-Hop Reasoning (R-Tick Spreading Activation + k-WTA, 0 MatMuls) ---");
    println!(
        "{:<8} | {:<12} | {:>10} | {:>12} | {:>12} | {:>12}",
        "Hops", "Distractors", "H-Hop Acc", "Transitive", "Extremum", "Int Ops/Q"
    );
    println!("{}", "-".repeat(82));
    for &(hops, dist) in &[(2usize, 10usize), (3, 20), (5, 30), (8, 50)] {
        let r = run_gauntlet2_multihop(hops, dist, 50, 900 + hops as u64);
        println!(
            "{:<8} | {:<12} | {:>9.1}% | {:>11.1}% | {:>11.1}% | {:>12.0}",
            r.hops, r.distractors, r.hop_acc_pct, r.transitive_acc_pct, r.extremum_acc_pct, r.avg_ops_per_query
        );
    }

    // Concrete Vietnamese natural-language relational demo
    let mut vn_circ = MultiHopCircuit::new(2048, 32);
    vn_circ.assert_fact("An", "LON_HON", "Bình");
    vn_circ.assert_fact("Bình", "LON_HON", "Cường");
    vn_circ.assert_fact("Cường", "LON_HON", "Dũng");
    vn_circ.assert_fact("Bình", "NHO_HON", "An");
    vn_circ.assert_fact("Cường", "NHO_HON", "Bình");
    vn_circ.assert_fact("Dũng", "NHO_HON", "Cường");
    let min_e = vn_circ.find_terminal("An", "LON_HON", 6);
    let max_e = vn_circ.find_terminal("Dũng", "NHO_HON", 6);
    let an_gt_dung = vn_circ.check_transitive("An", "LON_HON", "Dũng", 6);
    println!(
        "  Demo VN: An > Bình > Cường > Dũng => Nhỏ nhất: {:?} | Lớn nhất: {:?} | An > Dũng?: {:?} hops\n",
        min_e.map(|(n, _)| n),
        max_e.map(|(n, _)| n),
        an_gt_dung
    );

    // --- GAUNTLET 3: Head-to-Head vs BitLM v7 on real Vietnamese Q&A (`data/vi_qa_v7`) ---
    println!("--- [GAUNTLET 3] Head-to-Head vs BitLM v7 on Real Vietnamese Q&A ({data_path}) ---");
    let train_text = match fs::read_to_string(&data_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Skipping Gauntlet 3: could not read {data_path}: {e}");
            return;
        }
    };
    let val_text = fs::read_to_string(&val_path).unwrap_or_default();
    let train_pairs = parse_qa_pairs(&train_text);
    let val_pairs = parse_qa_pairs(&val_text);

    let bpe = BpeTokenizer::train(train_text.as_bytes(), 2048);
    let mut zero_lm = SparsePredictiveLm::new(bpe);

    reset_zero_ops();
    let t_tr = Instant::now();
    zero_lm.train_qa_pairs(&train_pairs, epochs);
    let train_dt = t_tr.elapsed().as_secs_f64();
    let train_ops = read_zero_ops();

    println!(
        "BitLM-Zero trained on {} Q&A pairs ({epochs} Predictive Coding epochs) in {:.3}s | total_int_ops={:.2}M (0 float MatMuls!)",
        train_pairs.len(),
        train_dt,
        train_ops as f64 / 1e6
    );
    println!(
        "  Memory slots: {} concept episodes ({} unique answers) | {} sparse decoder slots",
        zero_lm.concept_sdm.len(),
        zero_lm.episode_sdrs.len(),
        zero_lm.token_sdm.len()
    );

    // Evaluate Exact-Match on Train subset (first 100) and Full Val set (unseen paraphrases & unseen topics!)
    let mut train_em = 0usize;
    let eval_train_n = train_pairs.len().min(100);
    for (q, expected) in &train_pairs[..eval_train_n] {
        let (pred, _, _) = zero_lm.generate_answer(q, 64);
        if pred.trim() == expected.trim() {
            train_em += 1;
        }
    }

    let mut val_em = 0usize;
    let mut val_toks = 0usize;
    reset_zero_ops();
    let t_inf = Instant::now();
    for (q, expected) in &val_pairs {
        let (pred, ntok, _) = zero_lm.generate_answer(q, 64);
        val_toks += ntok;
        if pred.trim() == expected.trim() {
            val_em += 1;
        }
    }
    let inf_dt = t_inf.elapsed().as_secs_f64().max(1e-9);
    let inf_ops = read_zero_ops();

    println!(
        "BitLM-Zero Eval: Train EM (100 samples) = {}/{} ({:.1}%) | Val EM (all {} unseen) = {}/{} ({:.1}%)",
        train_em,
        eval_train_n,
        100.0 * train_em as f64 / eval_train_n.max(1) as f64,
        val_pairs.len(),
        val_em,
        val_pairs.len(),
        100.0 * val_em as f64 / val_pairs.len().max(1) as f64,
    );
    println!(
        "BitLM-Zero Infer Speed: {} tok in {:.4}s -> {:.0} tok/s | {:.0} int_ops/tok (0 MatMuls!)\n",
        val_toks,
        inf_dt,
        val_toks as f64 / inf_dt,
        inf_ops as f64 / val_toks.max(1) as f64
    );

    // Side-by-side comparison on unseen Vietnamese paraphrases AND novel compositional probes!
    let probes = [
        ("Paraphrase (val #1)", "Việt Nam có thủ đô là thành phố nào?"),
        ("Paraphrase (val #2)", "Đâu là thủ đô của nước Nhật Bản?"),
        ("No-diacritic query", "thu do viet nam la gi"),
        ("Paraphrase (val #3)", "Ở áp suất thường nước sôi tại bao nhiêu độ?"),
        ("Paraphrase (val #4)", "Cho biết công thức hóa học của nước."),
        ("Paraphrase (val #5)", "Hành tinh nào to nhất trong Hệ Mặt Trời?"),
        ("Paraphrase (val #6)", "Xin chào bạn nhé!"),
        ("Novel math (unseen)", "Tính 10% của 180"),
        ("Novel reasoning", "Nhóm các động vật sau thành hai loại - động vật có vú và chim: Chim Sẻ, Chó, Chim Cánh Cụt, Mèo"),
        ("Novel KV 1-shot", "Mã A là 749, mã B là 203, mã C là 881. Hỏi mã B là gì?"),
        ("Novel NL Multi-Hop", "Lan cao hơn Mai. Mai cao hơn Hoa. Hoa cao hơn Trúc. Ai thấp nhất?"),
        ("Novel Transitive VN", "An lớn hơn Bình. Bình lớn hơn Cường. An có lớn hơn Cường không?"),
        ("Novel Arithmetic 2", "Nhân các số 17 và 23"),
    ];

    // Teach compact 1-shot semantic attributes into Long-Term `knowledge_sdm` (0 MatMul, 0 training!)
    // so Compositional Grouping can classify brand-new unseen combinations like "Chim Sẻ, Chó, Chim Cánh Cụt, Mèo"!
    for &(ent, cat) in &[
        ("Chó", "Động vật có vú"),
        ("Mèo", "Động vật có vú"),
        ("Voi", "Động vật có vú"),
        ("Cá Heo", "Động vật có vú"),
        ("Chim Sẻ", "Chim"),
        ("Chim Cánh Cụt", "Chim"),
        ("Đại Bàng", "Chim"),
        ("Cú Mèo", "Chim"),
    ] {
        zero_lm.teach_category_fact(ent, cat);
    }

    println!(
        "  Knowledge SDM facts: {} one-shot (Entity IS_A Category) bindings across {} categories\n",
        zero_lm.knowledge_sdm.len(),
        zero_lm.knowledge_categories.len()
    );

    let v7_model = BitNetV7::load_packed(&v7_path).ok();
    let v7_scfg = SamplingConfig {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        rep_penalty: 1.05,
        seed: 2026,
    };
    let mut rng = XorShift64::new(2026);

    println!("--- Side-by-Side Output: BitLM-Zero (0 MatMul) vs BitLM v7 (1.58-bit Transformer) ---");
    for (label, q) in probes {
        let (z_ans, _, ov) = zero_lm.generate_answer(q, 48);
        println!("[{label}] Q: {q}");
        println!("  Zero (ov={ov:>2}): {z_ans}");
        if let Some(ref m7) = v7_model {
            let prompt = format!("Hỏi: {q}\nĐáp:");
            let mut out = Vec::new();
            let _ = m7.generate_stream(prompt.as_bytes(), 48, &v7_scfg, &mut rng, 4, |b| {
                out.extend_from_slice(b);
            });
            println!("  v7 (1.58b): {}", String::from_utf8_lossy(&out).trim());
        }
    }
}

fn cmd_zero_chat(args: &[String]) {
    use bitlm::zero::{SparsePredictiveLm, parse_qa_pairs};
    let mut data_path = String::from("data/vi_qa_v7/train.txt");
    let mut epochs: usize = 3;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap(),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    let text = fs::read_to_string(&data_path).unwrap_or_else(|e| {
        eprintln!("Error reading {data_path}: {e}");
        process::exit(1);
    });
    let pairs = parse_qa_pairs(&text);
    let bpe = BpeTokenizer::train(text.as_bytes(), 2048);
    let mut lm = SparsePredictiveLm::new(bpe);
    let t0 = Instant::now();
    lm.train_qa_pairs(&pairs, epochs);
    println!(
        "=== BitLM-Zero v2 Interactive Chat (0 MatMul | trained {} pairs in {:.3}s) ===",
        pairs.len(),
        t0.elapsed().as_secs_f64()
    );
    println!("Commands: /teach <entity> = <category> (1-shot Knowledge SDM), /quit\n");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("you> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let q = line.trim();
        if q.is_empty() {
            continue;
        }
        if q == "/quit" || q == "/exit" {
            break;
        }
        if let Some(rest) = q.strip_prefix("/teach ") {
            if let Some((ent, cat)) = rest.split_once('=') {
                lm.teach_category_fact(ent.trim(), cat.trim());
                println!(
                    "[1-shot learned into Knowledge SDM (0 MatMul): {} IS_A {}]",
                    ent.trim(),
                    cat.trim()
                );
            } else {
                println!("Usage: /teach <entity> = <category>");
            }
            continue;
        }
        let tg = Instant::now();
        let (ans, ntok, ov) = lm.generate_answer(q, 64);
        let dt = tg.elapsed().as_secs_f64().max(1e-9);
        println!(
            "bitlm-zero> {ans}\n  [{} tok in {:.4}s = {:.0} tok/s | concept_ov={}]\n",
            ntok,
            dt,
            ntok as f64 / dt,
            ov
        );
    }
    println!("Bye!");
}

fn cmd_zero_scale(args: &[String]) {
    use bitlm::zero::{parse_qa_pairs, run_suite1_niah, run_suite1_visft_scaling};

    let mut sft_path = String::from("data/vi_sft/train.txt");
    let mut wiki_path = String::from("data/vi_wiki/train.txt");
    let mut v7_path = String::from("data/vi_qa_v7.bitnet");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--sft" => sft_path = next_arg(args, &mut i, "--sft"),
            "--wiki" => wiki_path = next_arg(args, &mut i, "--wiki"),
            "--v7" => v7_path = next_arg(args, &mut i, "--v7"),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    println!("==========================================================================================");
    println!("  SUITE 1: Large-Scale Stress-Test (vi_sft 1K -> 45K) & NIAH (1K -> 32K) — Zero Heuristics");
    println!("==========================================================================================\n");

    if let Ok(sft_text) = fs::read_to_string(&sft_path) {
        let pairs = parse_qa_pairs(&sft_text);
        println!(
            "--- [SUITE 1A] Kanerva SDM Capacity & Cross-Talk Scaling on {sft_path} ({} real VN Q&A pairs) ---",
            pairs.len()
        );
        let sizes = [1_000usize, 5_000, 15_000, pairs.len()];
        for &(dim, k) in &[(4096usize, 48usize), (8192usize, 48usize)] {
            println!("\nConfig: SDR dim={dim}, k={k} ({:.2}% sparsity)", 100.0 * k as f64 / dim as f64);
            println!(
                "{:<10} | {:>9} | {:>8} | {:>10} | {:>10} | {:>10} | {:>11}",
                "Samples", "Index ms", "RAM MB", "Exact R@1", "Noisy R@1", "Latency", "Int Ops/Q"
            );
            println!("{}", "-".repeat(86));
            for r in run_suite1_visft_scaling(&pairs, &sizes, dim, k) {
                println!(
                    "{:<10} | {:>9.1} | {:>8.2} | {:>9.1}% | {:>9.1}% | {:>7.1} us | {:>11.0}",
                    r.n_samples,
                    r.index_ms,
                    r.ram_mb,
                    r.exact_recall_pct,
                    r.noisy_recall_pct,
                    r.avg_query_us,
                    r.avg_int_ops
                );
            }
        }
    }

    if let Ok(wiki_text) = fs::read_to_string(&wiki_path) {
        let v7_model = BitNetV7::load_packed(&v7_path).ok();
        println!(
            "\n--- [SUITE 1B] Needle-in-a-Haystack (1K -> 32K tokens on Vietnamese Wikipedia) ---"
        );
        println!(
            "Candidates: Zero (0-MatMul SDM) vs v7 (1.58b fixed window={}) vs Hybrid (Zero SDM -> v7)",
            v7_model.as_ref().map_or(128, |m| m.cfg.max_seq_len)
        );
        println!(
            "{:<10} | {:>6} | {:>11} | {:>10} | {:>10} | {:>12} | {:>12} | {:>10}",
            "Ctx Toks", "Sents", "Zero R@1", "Zero us", "Zero Ops", "v7 Win Cov", "Hybrid R@2", "Hybrid ms"
        );
        println!("{}", "-".repeat(98));
        for r in run_suite1_niah(&wiki_text, v7_model.as_ref(), &[1024, 4096, 16384, 32768], 20) {
            println!(
                "{:<10} | {:>6} | {:>10.1}% | {:>7.1} us | {:>10.0} | {:>11.1}% | {:>11.1}% | {:>7.2} ms",
                r.context_tokens,
                r.num_sentences,
                r.zero_recall1_pct,
                r.zero_latency_us,
                r.zero_ops,
                r.v7_window_recall_pct,
                r.hybrid_recall_pct,
                r.hybrid_latency_ms
            );
        }
    }
}

fn cmd_hybrid_chat(args: &[String]) {
    use bitlm::zero::{KanervaSdm, encode_text_sdr_with_df};
    use std::collections::HashMap;

    let mut load_path = String::new();
    let mut doc_paths: Vec<String> = Vec::new();
    let mut max_len: usize = 128;
    let mut threads: usize = 4;
    let mut top_mem: usize = 3;
    let mut scfg = SamplingConfig {
        temperature: 0.2,
        top_k: 20,
        top_p: 0.9,
        rep_penalty: 1.08,
        seed: 2026,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--doc" => doc_paths.push(next_arg(args, &mut i, "--doc")),
            "--len" => max_len = next_arg(args, &mut i, "--len").parse().unwrap(),
            "--temp" => scfg.temperature = next_arg(args, &mut i, "--temp").parse().unwrap(),
            "--top-k" => scfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--top-p" => scfg.top_p = next_arg(args, &mut i, "--top-p").parse().unwrap(),
            "--top-mem" => top_mem = next_arg(args, &mut i, "--top-mem").parse().unwrap(),
            "--threads" => threads = parse_threads(next_arg(args, &mut i, "--threads").parse().unwrap()),
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if load_path.is_empty() {
        eprintln!("Error: --load is required for hybrid-chat");
        process::exit(1);
    }

    let t0 = Instant::now();
    let model = BitNetV7::load_packed(&load_path).unwrap_or_else(|e| {
        eprintln!("Failed to load {load_path}: {e}");
        process::exit(1);
    });
    let is_chatml = model.u32_tokenizer.is_some();

    let sdm_dim = 4096usize;
    let sdm_k = 48usize;
    let mut mem_sents: Vec<String> = Vec::new();
    let mut df_map: HashMap<u64, u32> = HashMap::new();
    let mut sdm: KanervaSdm<usize> = KanervaSdm::new(sdm_dim);

    let rebuild_sdm = |sents: &[String], df: &mut HashMap<u64, u32>, sdm: &mut KanervaSdm<usize>| {
        df.clear();
        sdm.clear();
        for s in sents {
            let mut seen = Vec::new();
            for (fh, _) in bitlm::zero::SparsePredictiveLm::extract_features_pub(s) {
                if !seen.contains(&fh) {
                    seen.push(fh);
                    *df.entry(fh).or_insert(0) += 1;
                }
            }
        }
        let n = sents.len().max(1) as u32;
        for (idx, s) in sents.iter().enumerate() {
            let sdr = encode_text_sdr_with_df(s, df, n, sdm_dim, sdm_k);
            sdm.write(sdr, idx);
        }
    };

    for dp in &doc_paths {
        if let Ok(txt) = fs::read_to_string(dp) {
            for s in txt
                .split(|c| c == '\n' || c == '.')
                .map(|x| x.trim())
                .filter(|x| x.len() >= 12)
            {
                mem_sents.push(format!("{s}."));
            }
        }
    }
    if !mem_sents.is_empty() {
        let tm = Instant::now();
        rebuild_sdm(&mem_sents, &mut df_map, &mut sdm);
        println!(
            "Indexed {} memory facts/sentences into Kanerva SDM in {:.2} ms (0 MatMul!)",
            mem_sents.len(),
            tm.elapsed().as_secs_f64() * 1e3
        );
    }

    println!(
        "=== BitLM-Hybrid Chat (Kanerva SDM 0-MatMul + 1.58-bit BitNetV7 | loaded in {:.2}s) ===",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "Core: d={} L={} H={}/{} FFN={} SwiGLU={} | Params: {:.1}M | 2-bit+INT8 RAM: {:.1} MB | threads={} | mem_slots={}",
        model.cfg.d_model,
        model.cfg.n_layers,
        model.cfg.n_heads,
        model.cfg.kv_heads(),
        model.cfg.ffn_dim,
        model.cfg.use_swiglu,
        model.total_params() as f64 / 1e6,
        model.packed_inference_bytes() as f64 / (1024.0 * 1024.0),
        threads,
        sdm.len()
    );
    println!("Commands: /add <fact> (1-shot memory), /load-doc <file>, /mem, /clear-mem, /temp <f>, /quit\n");

    let mut rng = XorShift64::new(scfg.seed);
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("you> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let q = line.trim();
        if q.is_empty() {
            continue;
        }
        if q == "/quit" || q == "/exit" {
            break;
        }
        if let Some(fact) = q.strip_prefix("/add ") {
            let f = fact.trim();
            if !f.is_empty() {
                let tm = Instant::now();
                mem_sents.push(f.to_string());
                rebuild_sdm(&mem_sents, &mut df_map, &mut sdm);
                println!(
                    "[1-shot stored into Kanerva SDM in {:.2} ms | total={} facts]",
                    tm.elapsed().as_secs_f64() * 1e3,
                    mem_sents.len()
                );
            }
            continue;
        }
        if let Some(path) = q.strip_prefix("/load-doc ") {
            match fs::read_to_string(path.trim()) {
                Ok(txt) => {
                    let tm = Instant::now();
                    let before = mem_sents.len();
                    for s in txt
                        .split(|c| c == '\n' || c == '.')
                        .map(|x| x.trim())
                        .filter(|x| x.len() >= 12)
                    {
                        mem_sents.push(format!("{s}."));
                    }
                    rebuild_sdm(&mem_sents, &mut df_map, &mut sdm);
                    println!(
                        "[Loaded {} new sentences from {} in {:.2} ms | total={}]",
                        mem_sents.len() - before,
                        path.trim(),
                        tm.elapsed().as_secs_f64() * 1e3,
                        mem_sents.len()
                    );
                }
                Err(e) => eprintln!("[Error reading {}: {e}]", path.trim()),
            }
            continue;
        }
        if q == "/mem" {
            println!("[Kanerva SDM holds {} memory sentences (dim={sdm_dim}, k={sdm_k})]", mem_sents.len());
            continue;
        }
        if q == "/clear-mem" {
            mem_sents.clear();
            df_map.clear();
            sdm.clear();
            println!("[Kanerva SDM cleared.]");
            continue;
        }
        if let Some(ts) = q.strip_prefix("/temp ") {
            if let Ok(v) = ts.trim().parse::<f32>() {
                scfg.temperature = v.max(0.0);
                println!("[Temperature = {:.2}]", scfg.temperature);
            }
            continue;
        }

        // Step 1: O(1) 0-MatMul Kanerva SDM memory retrieval!
        let mut mem_block = String::new();
        let mut sdm_us = 0.0f64;
        if !mem_sents.is_empty() {
            let tm = Instant::now();
            let q_sdr = encode_text_sdr_with_df(q, &df_map, mem_sents.len() as u32, sdm_dim, sdm_k);
            let hits = sdm.query_overlaps(&q_sdr, 4, top_mem);
            sdm_us = tm.elapsed().as_secs_f64() * 1e6;
            if !hits.is_empty() {
                let mut ids: Vec<usize> = hits.iter().map(|&(sid, _)| sdm.slots[sid as usize].payload).collect();
                ids.sort_unstable();
                for id in ids {
                    mem_block.push_str(&mem_sents[id]);
                    mem_block.push(' ');
                }
            }
        }

        let prompt = if is_chatml {
            if mem_block.is_empty() {
                format!(
                    "<|im_start|>system\nBạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Trả lời ngắn gọn, chính xác.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                )
            } else {
                format!(
                    "<|im_start|>system\nBạn là BitLM-Hybrid 1.58-bit chạy trên CPU. Hãy dựa vào [MEM] dưới đây để trả lời ngắn gọn và chính xác.<|im_end|>\n<|im_start|>user\n[MEM] {}[/MEM]\nCâu hỏi: {q}<|im_end|>\n<|im_start|>assistant\n",
                    mem_block
                )
            }
        } else if mem_block.is_empty() {
            format!("Hỏi: {q}\nĐáp:")
        } else {
            format!("[MEM] {}[/MEM]\nHỏi: {q}\nĐáp:", mem_block)
        };

        print!("bitlm-hybrid> ");
        let _ = stdout.flush();
        let tg = Instant::now();
        let mut utf8_pending: Vec<u8> = Vec::new();
        let (ntok, nbytes) = model.generate_stream(
            prompt.as_bytes(),
            max_len,
            &scfg,
            &mut rng,
            threads,
            |chunk| {
                utf8_pending.extend_from_slice(chunk);
                match std::str::from_utf8(&utf8_pending) {
                    Ok(valid) => {
                        print!("{valid}");
                        let _ = stdout.flush();
                        utf8_pending.clear();
                    }
                    Err(e) => {
                        let valid_up_to = e.valid_up_to();
                        if valid_up_to > 0 {
                            if let Ok(valid) = std::str::from_utf8(&utf8_pending[..valid_up_to]) {
                                print!("{valid}");
                                let _ = stdout.flush();
                            }
                            utf8_pending.drain(..valid_up_to);
                        }
                        if e.error_len().is_some() {
                            print!("{}", String::from_utf8_lossy(&utf8_pending));
                            let _ = stdout.flush();
                            utf8_pending.clear();
                        }
                    }
                }
            },
        );
        if !utf8_pending.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_pending));
        }
        let dt = tg.elapsed().as_secs_f64().max(1e-9);
        println!(
            "\n  [SDM: {:.1} us | Gen: {} tok / {} B in {:.3}s = {:.1} tok/s]\n",
            sdm_us,
            ntok,
            nbytes,
            dt,
            ntok as f64 / dt
        );
    }
    println!("Bye!");
}

fn cmd_zero_v2_bench(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            other => {
                eprintln!("Unknown flag for zero-v2-bench: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_v2::run_zero_v2_benchmarks(&bench_dir);
}

fn cmd_zero_v2_scale(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut threads: usize = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap(),
            other => {
                eprintln!("Unknown flag for zero-v2-scale: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_brain::run_zero_v2_scaling_law(&bench_dir, &pretrain_dir, threads);
}

fn cmd_zero_v2_chat(args: &[String]) {
    let mut data_path = "data/vi_qa_v7/train.txt".to_string();
    let mut max_pairs: usize = 4000;
    let mut epochs: usize = 2;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--max-pairs" => max_pairs = next_arg(args, &mut i, "--max-pairs").parse().unwrap(),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap(),
            other => {
                eprintln!("Unknown flag for zero-v2-chat: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_v2::run_zero_v2_chat(&data_path, max_pairs, epochs);
}

fn cmd_zero_v3_bench(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut sft_train = "data/vi_sft/train.txt".to_string();
    let mut sft_val = "data/vi_sft/val.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--sft-train" => sft_train = next_arg(args, &mut i, "--sft-train"),
            "--sft-val" => sft_val = next_arg(args, &mut i, "--sft-val"),
            other => {
                eprintln!("Unknown flag for zero-v3-bench: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_gen::run_zero_v3_bench(&wiki_train, &wiki_val, &sft_train, &sft_val);
}

fn cmd_zero_v3_chat(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut sft_train = "data/vi_sft/train.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--sft-train" => sft_train = next_arg(args, &mut i, "--sft-train"),
            other => {
                eprintln!("Unknown flag for zero-v3-chat: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_gen::run_zero_v3_chat(&wiki_train, &sft_train);
}

fn cmd_zero_step1_bench(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            other => {
                eprintln!("Unknown flag for zero-step1-bench: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_step1::run_zero_step1_bench(&bench_dir, &pretrain_dir);
}

fn cmd_zero_v4_scale(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut threads: usize = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap(),
            other => {
                eprintln!("Unknown flag for zero-v4-scale: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_v4::run_zero_v4_scaling_law(&bench_dir, &pretrain_dir, threads);
}

fn cmd_zero_depth_test(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            other => {
                eprintln!("Unknown flag for zero-depth-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_depth::run_zero_depth_gauntlet(&bench_dir, &pretrain_dir);
}

fn cmd_zero_causal_test(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-causal-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_causal::run_zero_causal_test(&bench_dir, &pretrain_dir, parse_threads(threads));
}

fn cmd_zero_world_test(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            other => {
                eprintln!("Unknown flag for zero-world-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_world::run_zero_world_test(&bench_dir);
}

fn cmd_zero_neuro_export(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut out_path = "data/zero_pretrain/neuro_sym_packets.jsonl".to_string();
    let mut query_file: Option<String> = None;
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            "--out" => out_path = next_arg(args, &mut i, "--out"),
            "--query-file" => query_file = Some(next_arg(args, &mut i, "--query-file")),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-neuro-export: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_causal::run_zero_neuro_export(
        &bench_dir,
        &pretrain_dir,
        &out_path,
        query_file.as_deref(),
        parse_threads(threads),
    );
}

fn cmd_zero_wht_test(args: &[String]) {
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            other => {
                eprintln!("Unknown flag for zero-wht-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_lut::run_zero_wht_lut_test(&pretrain_dir);
}

fn cmd_zero_wht_v2_test(args: &[String]) {
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            other => {
                eprintln!("Unknown flag for zero-wht-v2-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_v2::run_zero_wht_v2_test(&pretrain_dir);
}

fn cmd_zero_wht_lm_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            other => {
                eprintln!("Unknown flag for zero-wht-lm-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_lm::run_zero_wht_lm_test(&wiki_train, &wiki_val);
}

fn cmd_zero_wht_bp_test(args: &[String]) {
    let mut pretrain_dir = "data/zero_pretrain".to_string();
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pretrain-dir" => pretrain_dir = next_arg(args, &mut i, "--pretrain-dir"),
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            other => {
                eprintln!("Unknown flag for zero-wht-bp-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_bp::run_zero_wht_bp_test(&pretrain_dir, &wiki_train, &wiki_val);
}

fn cmd_zero_wht_bp_lm_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut threads = 0usize;
    let mut max_tokens = 6_000_000usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            "--max-tokens" => max_tokens = next_arg(args, &mut i, "--max-tokens").parse().unwrap_or(6_000_000),
            other => {
                eprintln!("Unknown flag for zero-wht-bp-lm-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_bp_lm::run_zero_wht_bp_lm_test(
        &wiki_train,
        &wiki_val,
        parse_threads(threads),
        max_tokens,
    );
}

fn cmd_zero_wht_scale_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-wht-scale-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_scale::run_zero_wht_scale_test(
        &wiki_train,
        &wiki_val,
        parse_threads(threads),
    );
}

fn cmd_zero_wht_delta_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-wht-delta-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_deltanet::run_zero_wht_delta_test(
        &wiki_train,
        &wiki_val,
        parse_threads(threads),
    );
}

fn cmd_zero_wht_unified_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-wht-unified-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_unified::run_zero_wht_unified_test(
        &wiki_train,
        &wiki_val,
        parse_threads(threads),
    );
}

fn cmd_zero_wht_l1_test(args: &[String]) {
    let mut wiki_train = "data/vi_wiki/train.txt".to_string();
    let mut wiki_val = "data/vi_wiki/val.txt".to_string();
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wiki-train" => wiki_train = next_arg(args, &mut i, "--wiki-train"),
            "--wiki-val" => wiki_val = next_arg(args, &mut i, "--wiki-val"),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            other => {
                eprintln!("Unknown flag for zero-wht-l1-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_l1_attn::run_zero_wht_l1_test(
        &wiki_train,
        &wiki_val,
        parse_threads(threads),
    );
}

fn cmd_zero_wht_butterfly_test(args: &[String]) {
    let mut bench_dir = "data/benchmarks".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench-dir" => bench_dir = next_arg(args, &mut i, "--bench-dir"),
            other => {
                eprintln!("Unknown flag for zero-wht-butterfly-test: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    bitlm::zero_wht_butterfly::run_zero_wht_butterfly_test(&bench_dir);
}

fn cmd_unified_train(args: &[String]) {
    let mut data_paths: Vec<String> = Vec::new();
    let mut val_path: Option<String> = Some("data/vi_wiki/val.txt".to_string());
    let mut mem_sft_path: Option<String> = None;
    let mut mem_mix: f32 = 0.12;
    let mut dim: usize = 512;
    let mut n_layers: usize = 2;
    let mut vocab_size: usize = 4096;
    let mut seed: u64 = 2026;
    let mut target_tokens: u64 = 50_000_000;
    let mut stage_tokens: u64 = 5_000_000;
    let mut lr_start: f32 = 0.006;
    let mut lr_end: f32 = 0.0005;
    let mut wd: f32 = 1e-5;
    let mut skip_thr: f32 = 0.70;
    let mut threads: usize = 0;
    let mut save_path = "checkpoints/bitlm_unified.unified".to_string();
    let mut resume_path: Option<String> = None;
    let mut filter_bot_stubs: bool = true;
    let mut hf_repo: Option<String> = None;
    let mut hf_run = "d512_l4".to_string();
    let mut hf_push_milestones: Vec<u64> = Vec::new();
    let mut corpus_dir: Option<String> = None;
    let mut device = bitlm::zero_wht_gpu::ComputeDevice::Auto;
    let mut gpu_batch: usize = 128;
    let mut gpu_accum: usize = 1;
    let mut l1_window: usize = 64;
    let mut hybrid_l1: bool = false;
    let mut use_glu_wht: bool = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_paths.push(next_arg(args, &mut i, "--data")),
            "--val" => {
                let v = next_arg(args, &mut i, "--val");
                val_path = if v == "none" || v.is_empty() { None } else { Some(v) };
            }
            "--mem-sft" => mem_sft_path = Some(next_arg(args, &mut i, "--mem-sft")),
            "--mem-mix" => mem_mix = next_arg(args, &mut i, "--mem-mix").parse().unwrap_or(0.12),
            "--dim" => dim = next_arg(args, &mut i, "--dim").parse().unwrap_or(512),
            "--layers" => n_layers = next_arg(args, &mut i, "--layers").parse().unwrap_or(2),
            "--vocab" => vocab_size = next_arg(args, &mut i, "--vocab").parse().unwrap_or(4096),
            "--seed" => seed = next_arg(args, &mut i, "--seed").parse().unwrap_or(2026),
            "--tokens" => target_tokens = next_arg(args, &mut i, "--tokens").parse().unwrap_or(50_000_000),
            "--stage-tokens" | "--save-every" => {
                stage_tokens = next_arg(args, &mut i, "--stage-tokens").parse().unwrap_or(5_000_000);
            }
            "--lr-start" | "--lr" => lr_start = next_arg(args, &mut i, "--lr-start").parse().unwrap_or(0.006),
            "--lr-end" => lr_end = next_arg(args, &mut i, "--lr-end").parse().unwrap_or(0.0005),
            "--wd" => wd = next_arg(args, &mut i, "--wd").parse().unwrap_or(1e-5),
            "--skip-thr" => skip_thr = next_arg(args, &mut i, "--skip-thr").parse().unwrap_or(0.70),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            "--save" => save_path = next_arg(args, &mut i, "--save"),
            "--resume" => {
                let r = next_arg(args, &mut i, "--resume");
                if r != "none" && !r.is_empty() {
                    resume_path = Some(r);
                }
            }
            "--keep-stubs" => filter_bot_stubs = false,
            "--hf-repo" => {
                let r = next_arg(args, &mut i, "--hf-repo");
                if !r.is_empty() && r != "none" {
                    hf_repo = Some(r);
                }
            }
            "--hf-run" => hf_run = next_arg(args, &mut i, "--hf-run"),
            "--hf-push-milestones" => {
                let raw = next_arg(args, &mut i, "--hf-push-milestones");
                hf_push_milestones.clear();
                for part in raw.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    let cleaned = part.trim_end_matches(|c| c == 'M' || c == 'm');
                    if let Ok(v) = cleaned.parse::<f64>() {
                        if v > 0.0 {
                            let toks = if v <= 100_000.0 {
                                (v * 1_000_000.0).round() as u64
                            } else {
                                v.round() as u64
                            };
                            hf_push_milestones.push(toks);
                        }
                    }
                }
            }
            "--corpus-dir" => corpus_dir = Some(next_arg(args, &mut i, "--corpus-dir")),
            "--device" => {
                let dv = next_arg(args, &mut i, "--device");
                device = bitlm::zero_wht_gpu::ComputeDevice::parse(&dv).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
            }
            "--gpu-batch" => gpu_batch = next_arg(args, &mut i, "--gpu-batch").parse().unwrap_or(128),
            "--gpu-accum" => gpu_accum = next_arg(args, &mut i, "--gpu-accum").parse().unwrap_or(1),
            "--l1-window" => l1_window = next_arg(args, &mut i, "--l1-window").parse().unwrap_or(64),
            "--hybrid-l1" => hybrid_l1 = true,
            "--glu-wht" => use_glu_wht = true,
            other => {
                eprintln!("Unknown flag for unified-train: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if data_paths.is_empty() {
        data_paths.push("data/vi_wiki/train.txt,data/zero_pretrain/vi_large.txt".to_string());
    }
    let cfg = bitlm::zero_wht_unified::UnifiedTrainConfig {
        data_paths,
        val_path,
        mem_sft_path,
        mem_mix,
        dim,
        n_layers,
        vocab_size,
        seed,
        target_tokens,
        stage_tokens,
        lr_start,
        lr_end,
        wd,
        skip_thr,
        threads: parse_threads(threads),
        save_path,
        resume_path,
        filter_bot_stubs,
        hf_repo,
        hf_run,
        hf_push_milestones,
        corpus_dir,
        device,
        gpu_batch,
        gpu_accum,
        l1_window,
        hybrid_l1,
        use_glu_wht,
    };
    bitlm::zero_wht_unified::run_unified_train(&cfg);
}

fn cmd_unified_sft(args: &[String]) {
    let mut load_path = "checkpoints/bitlm_unified_d512_l4_l1w64.unified".to_string();
    let mut save_path = "checkpoints/bitlm_unified_d512_l4_l1w64_sft_v3.unified".to_string();
    let mut viquad_train = "data/benchmarks/viquad_train.jsonl".to_string();
    let mut viquad_val = "data/benchmarks/viquad_validation.jsonl".to_string();
    let mut replay_corpus: Option<String> = Some("data/clean_vi_corpus/train_clean.txt".to_string());
    let mut val_lm_path: Option<String> = Some("data/vi_wiki/val.txt".to_string());
    let mut ptr_win: usize = bitlm::zero_wht_reader::DEFAULT_PTR_WIN;
    let mut max_train: usize = 6_000;
    let mut epochs: usize = 6;
    let mut batch: usize = 16;
    let mut lr_start: f32 = 0.006;
    let mut lr_end: f32 = 0.0005;
    let mut threads: usize = 0;
    let mut query_first: bool = false;
    let mut split_ptr: bool = false;
    let mut use_ffn: bool = true;
    let mut use_qc_ptr: bool = false;
    let mut qc_v2: bool = false;
    let mut qc_v3: bool = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--save" => save_path = next_arg(args, &mut i, "--save"),
            "--viquad-train" => viquad_train = next_arg(args, &mut i, "--viquad-train"),
            "--viquad-val" => viquad_val = next_arg(args, &mut i, "--viquad-val"),
            "--replay" => {
                let r = next_arg(args, &mut i, "--replay");
                replay_corpus = if r == "none" || r.is_empty() { None } else { Some(r) };
            }
            "--val-lm" => {
                let v = next_arg(args, &mut i, "--val-lm");
                val_lm_path = if v == "none" || v.is_empty() { None } else { Some(v) };
            }
            "--ptr-win" => ptr_win = next_arg(args, &mut i, "--ptr-win").parse().unwrap_or(160),
            "--max-train" => max_train = next_arg(args, &mut i, "--max-train").parse().unwrap_or(6_000),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap_or(6),
            "--batch" => batch = next_arg(args, &mut i, "--batch").parse().unwrap_or(16),
            "--lr-start" | "--lr" => lr_start = next_arg(args, &mut i, "--lr-start").parse().unwrap_or(0.006),
            "--lr-end" => lr_end = next_arg(args, &mut i, "--lr-end").parse().unwrap_or(0.0005),
            "--threads" => threads = next_arg(args, &mut i, "--threads").parse().unwrap_or(0),
            "--query-first" => query_first = true,
            "--split-ptr" => split_ptr = true,
            "--qc-ptr" => use_qc_ptr = true,
            "--qc-v2" => { use_qc_ptr = true; qc_v2 = true; }
            "--qc-v3" => { use_qc_ptr = true; qc_v2 = true; qc_v3 = true; }
            "--no-ffn" => use_ffn = false,
            other => {
                eprintln!("Unknown flag for unified-sft: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }

    let cfg = bitlm::zero_wht_reader::UnifiedSftConfig {
        load_path,
        save_path,
        viquad_train,
        viquad_val,
        replay_corpus,
        val_lm_path,
        ptr_win,
        max_train,
        epochs,
        batch,
        lr_start,
        lr_end,
        threads: parse_threads(threads),
        query_first,
        split_ptr,
        use_ffn,
        use_qc_ptr,
        qc_v2,
        qc_v3,
    };
    bitlm::zero_wht_reader::run_unified_sft(&cfg);
}

fn cmd_unified_chat(args: &[String]) {
    let mut model_path = String::new();
    let mut zero3_path: Option<String> = None;
    let mut zero3_corpus_path: Option<String> = None;
    let mut doc_paths: Vec<String> = Vec::new();
    let mut top_mem: usize = 2;
    let mut max_len: usize = 80;
    let mut temp: f32 = 0.45;
    let mut use_fw: bool = false;
    let mut raw_mode: bool = false;
    let mut seed: u64 = 42;
    let mut one_shot_prompt: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => model_path = next_arg(args, &mut i, "--load"),
            "--zero3" => zero3_path = Some(next_arg(args, &mut i, "--zero3")),
            "--zero3-corpus" => zero3_corpus_path = Some(next_arg(args, &mut i, "--zero3-corpus")),
            "--doc" => doc_paths.push(next_arg(args, &mut i, "--doc")),
            "--top-mem" => top_mem = next_arg(args, &mut i, "--top-mem").parse().unwrap_or(2),
            "--len" => max_len = next_arg(args, &mut i, "--len").parse().unwrap_or(80),
            "--temp" => temp = next_arg(args, &mut i, "--temp").parse().unwrap_or(0.45),
            "--fw" => use_fw = true,
            "--raw" => raw_mode = true,
            "--seed" => seed = next_arg(args, &mut i, "--seed").parse().unwrap_or(42),
            "--prompt" => one_shot_prompt = Some(next_arg(args, &mut i, "--prompt")),
            other => {
                eprintln!("Unknown flag for unified-chat: {other}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if model_path.is_empty() {
        eprintln!("Error: unified-chat requires --load <FILE.unified>");
        process::exit(1);
    }
    let cfg = bitlm::zero_wht_unified::UnifiedChatConfig {
        model_path,
        zero3_path,
        zero3_corpus_path,
        doc_paths,
        top_mem,
        max_len,
        temp,
        use_fw,
        raw_mode,
        seed,
        one_shot_prompt,
    };
    bitlm::zero_wht_unified::run_unified_chat(&cfg);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "train" => cmd_train(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "generate" => cmd_generate(&args[2..]),
        "chat" => cmd_chat(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "v7-train" => cmd_v7_train(&args[2..]),
        "v7-chat" => cmd_v7_chat(&args[2..]),
        "v7-eval" => cmd_v7_eval(&args[2..]),
        "v7-bench" => cmd_v7_bench(&args[2..]),
        "serve" => cmd_serve(&args[2..]),
        "zero-bench" => cmd_zero_bench(&args[2..]),
        "zero-scale" => cmd_zero_scale(&args[2..]),
        "zero-chat" => cmd_zero_chat(&args[2..]),
        "zero-v2-bench" => cmd_zero_v2_bench(&args[2..]),
        "zero-v2-scale" => cmd_zero_v2_scale(&args[2..]),
        "zero-v2-chat" => cmd_zero_v2_chat(&args[2..]),
        "zero-v3-bench" => cmd_zero_v3_bench(&args[2..]),
        "zero-v3-chat" => cmd_zero_v3_chat(&args[2..]),
        "zero-step1-bench" => cmd_zero_step1_bench(&args[2..]),
        "zero-v4-scale" => cmd_zero_v4_scale(&args[2..]),
        "zero-depth-test" => cmd_zero_depth_test(&args[2..]),
        "zero-causal-test" => cmd_zero_causal_test(&args[2..]),
        "zero-world-test" => cmd_zero_world_test(&args[2..]),
        "zero-neuro-export" => cmd_zero_neuro_export(&args[2..]),
        "zero-wht-test" => cmd_zero_wht_test(&args[2..]),
        "zero-wht-v2-test" => cmd_zero_wht_v2_test(&args[2..]),
        "zero-wht-lm-test" => cmd_zero_wht_lm_test(&args[2..]),
        "zero-wht-bp-test" => cmd_zero_wht_bp_test(&args[2..]),
        "zero-wht-bp-lm-test" => cmd_zero_wht_bp_lm_test(&args[2..]),
        "zero-wht-scale-test" => cmd_zero_wht_scale_test(&args[2..]),
        "zero-wht-delta-test" => cmd_zero_wht_delta_test(&args[2..]),
        "zero-wht-unified-test" => cmd_zero_wht_unified_test(&args[2..]),
        "zero-wht-l1-test" => cmd_zero_wht_l1_test(&args[2..]),
        "zero-wht-butterfly-test" => cmd_zero_wht_butterfly_test(&args[2..]),
        "devices" => bitlm::zero_wht_gpu::print_compute_devices(),
        "unified-train" => cmd_unified_train(&args[2..]),
        "unified-sft" => cmd_unified_sft(&args[2..]),
        "unified-chat" => cmd_unified_chat(&args[2..]),
        "hybrid-chat" => cmd_hybrid_chat(&args[2..]),
        "-h" | "--help" | "help" => print_usage(),
        cmd => {
            eprintln!("Unknown subcommand: {cmd}");
            print_usage();
            process::exit(1);
        }
    }
}
