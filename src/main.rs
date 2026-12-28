//! BitLM CLI: train, evaluate, generate, and benchmark (including ablation tests).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use bitlm::checkpoint::{load_checkpoint, save_checkpoint};
use bitlm::{
    BitLm, BitLmConfig, SamplingConfig, evaluate_bytes_parallel, generate_bytes,
    train_epoch_parallel,
};

fn print_usage() {
    eprintln!(
        r#"BitLM — Bitwise Local-learning Language Model (CPU-Native, Zero-Backprop)

USAGE:
  bitlm train    --data <TRAIN_TXT> [--val <VAL_TXT>] [--epochs N] [--max-bytes N]
                 [--threads N] [--sync-kb 256] [--d-bits 512] [--layers 3] [--experts 128]
                 [--top-k 2] [--flip 40] [--flip-max 112] [--readout-shift 0]
                 [--save <FILE.bitlm>] [--resume <FILE.bitlm>] [--sample-prompt <STR>]
                 [--no-dfa] [--no-local-pc] [--no-sparse-readout] [--no-scratchpad] [--no-homeostasis]
  bitlm eval     --load <FILE.bitlm> --data <FILE_TXT> [--max-bytes N] [--threads N]
  bitlm generate --load <FILE.bitlm> --prompt <STR> [--len 200]
                 [--temp 0.8] [--top-k 40] [--top-p 0.9] [--seed 12345]
  bitlm bench    --data <TRAIN_TXT> [--val <VAL_TXT>] [--train-bytes 200000] [--val-bytes 50000]
                 [--threads N] [--d-bits 512] [--layers 3] [--experts 128] [--top-k 2]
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

fn print_memory_report(model: &BitLm) {
    let r = model.memory_report();
    println!(
        "Model: d_bits={} | layers={} | experts={} (top_k={}, {:.2}% active) | flip_thr={}..{}",
        model.cfg.d_bits,
        model.cfg.num_layers,
        model.cfg.num_experts,
        model.cfg.top_k,
        model.cfg.active_sparsity_pct(),
        model.cfg.flip_threshold,
        model.cfg.flip_threshold_max,
    );
    println!(
        "Flags: DFA={} | LocalPC={} | SparseReadout={} | Scratchpad={} ({} slots) | Homeostasis={}",
        model.cfg.use_dfa,
        model.cfg.use_local_pc,
        model.cfg.use_sparse_readout,
        model.cfg.use_scratchpad,
        model.cfg.scratchpad_slots,
        model.cfg.use_homeostasis,
    );
    println!(
        "Params: {:.2}M total ({:.2}K active/byte) | RAM: {:.2} MB inference / {:.2} MB training (weights {:.2} MB, readout {:.2} MB, acc {:.2} MB, scratchpad {:.1} KB)",
        r.total_params as f64 / 1e6,
        r.active_params_per_byte as f64 / 1e3,
        r.inference_bytes() as f64 / (1024.0 * 1024.0),
        r.training_bytes() as f64 / (1024.0 * 1024.0),
        r.weight_bytes as f64 / (1024.0 * 1024.0),
        r.readout_bank_bytes as f64 / (1024.0 * 1024.0),
        r.acc_bytes as f64 / (1024.0 * 1024.0),
        r.scratchpad_bytes as f64 / 1024.0,
    );
}

fn cmd_train(args: &[String]) {
    let mut data_path = String::new();
    let mut val_path: Option<String> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut resume_path: Option<PathBuf> = None;
    let mut epochs: usize = 3;
    let mut threads: usize = 1;
    let mut sync_kb: usize = 256;
    let mut max_bytes: Option<usize> = None;
    let mut sample_prompt: Option<String> = None;
    let mut cfg = BitLmConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = Some(next_arg(args, &mut i, "--val")),
            "--save" => save_path = Some(PathBuf::from(next_arg(args, &mut i, "--save"))),
            "--resume" => resume_path = Some(PathBuf::from(next_arg(args, &mut i, "--resume"))),
            "--epochs" => epochs = next_arg(args, &mut i, "--epochs").parse().unwrap(),
            "--threads" => {
                let raw: usize = next_arg(args, &mut i, "--threads").parse().unwrap();
                threads = if raw == 0 {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                } else {
                    raw
                };
            }
            "--sync-kb" => sync_kb = next_arg(args, &mut i, "--sync-kb").parse().unwrap(),
            "--max-bytes" => max_bytes = Some(next_arg(args, &mut i, "--max-bytes").parse().unwrap()),
            "--d-bits" => cfg.d_bits = next_arg(args, &mut i, "--d-bits").parse().unwrap(),
            "--layers" => cfg.num_layers = next_arg(args, &mut i, "--layers").parse().unwrap(),
            "--experts" => cfg.num_experts = next_arg(args, &mut i, "--experts").parse().unwrap(),
            "--top-k" => cfg.top_k = next_arg(args, &mut i, "--top-k").parse().unwrap(),
            "--flip" => cfg.flip_threshold = next_arg(args, &mut i, "--flip").parse().unwrap(),
            "--flip-max" => cfg.flip_threshold_max = next_arg(args, &mut i, "--flip-max").parse().unwrap(),
            "--readout-shift" => cfg.readout_size_shift = next_arg(args, &mut i, "--readout-shift").parse().unwrap(),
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

    if data_path.is_empty() {
        eprintln!("Error: --data is required");
        print_usage();
        process::exit(1);
    }

    let train_data = read_bytes_limited(&data_path, max_bytes);
    let val_data = val_path.as_ref().map(|p| read_bytes_limited(p, max_bytes.map(|m| m / 4)));

    let mut model = if let Some(ref rp) = resume_path {
        println!("Resuming checkpoint from {} ...", rp.display());
        load_checkpoint(rp, true).unwrap_or_else(|e| {
            eprintln!("Failed to load checkpoint: {e}");
            process::exit(1);
        })
    } else {
        BitLm::new(cfg)
    };

    print_memory_report(&model);
    println!(
        "Dataset: train={} bytes{} | threads={}{}",
        train_data.len(),
        val_data
            .as_ref()
            .map(|v| format!(", val={} bytes", v.len()))
            .unwrap_or_default(),
        threads,
        if threads > 1 {
            format!(" (sync={} KB/thread)", sync_kb)
        } else {
            String::new()
        }
    );
    println!("--------------------------------------------------------------------------------");

    if let Some(ref vd) = val_data {
        let t0 = Instant::now();
        let (vbpb, vmain, vacc) = evaluate_bytes_parallel(&model, vd, threads);
        let speed = (vd.len() - 1) as f64 / t0.elapsed().as_secs_f64().max(1e-9);
        println!(
            "Init  | val_bpb={vbpb:.4} (backbone={vmain:.4}) | acc={vacc:.1}% | eval_speed={speed:.0} B/s"
        );
    }

    let steps_per_epoch = train_data.len() - 1;
    model.set_anneal_horizon((steps_per_epoch * epochs) as u64);

    for ep in 1..=epochs {
        let t0 = Instant::now();
        let (train_bpb, train_main, train_acc, processed) =
            train_epoch_parallel(&mut model, &train_data, threads, sync_kb * 1024);

        let dt = t0.elapsed().as_secs_f64();
        let speed = processed as f64 / dt.max(1e-9);
        let routing_ent = model.avg_routing_entropy();
        let min_exp = model.min_active_experts();

        let mut line = format!(
            "Ep {ep:>2} | T={:>3} | train_bpb={train_bpb:.4} (main={train_main:.4}, acc={train_acc:.1}%) | speed={speed:.0} B/s | route_H={routing_ent:.3} ({min_exp}/{})",
            model.current_flip_threshold(),
            model.cfg.num_experts
        );

        if let Some(ref vd) = val_data {
            let tv = Instant::now();
            let (vbpb, vmain, vacc) = evaluate_bytes_parallel(&model, vd, threads);
            let vspeed = (vd.len() - 1) as f64 / tv.elapsed().as_secs_f64().max(1e-9);
            line.push_str(&format!(
                " | val_bpb={vbpb:.4} (main={vmain:.4}, acc={vacc:.1}%, {vspeed:.0} B/s)"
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
            "Saved checkpoint -> {} ({:.2} MB, with i8 accumulators)",
            sp.display(),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }

    if let Some(ref prompt) = sample_prompt {
        let sample_cfg = SamplingConfig {
            temperature: 0.65,
            top_k: 24,
            top_p: 0.9,
            seed: 2026,
        };
        let generated = generate_bytes(&mut model, prompt.as_bytes(), 320, &sample_cfg);
        println!(
            "\n--- Sample Generation ---\n{}\n-------------------------",
            String::from_utf8_lossy(&generated)
        );
    }
}

fn cmd_eval(args: &[String]) {
    let mut load_path = String::new();
    let mut data_path = String::new();
    let mut max_bytes: Option<usize> = None;
    let mut threads: usize = 1;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" => load_path = next_arg(args, &mut i, "--load"),
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--max-bytes" => max_bytes = Some(next_arg(args, &mut i, "--max-bytes").parse().unwrap()),
            "--threads" => {
                let raw: usize = next_arg(args, &mut i, "--threads").parse().unwrap();
                threads = if raw == 0 {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                } else {
                    raw
                };
            }
            other => {
                eprintln!("Unknown flag: {other}");
                process::exit(1);
            }
        }
        i += 1;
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

    print_memory_report(&model);
    let t0 = Instant::now();
    let (bpb, main_bpb, acc) = evaluate_bytes_parallel(&model, &data, threads);
    let dt = t0.elapsed().as_secs_f64();
    let speed = (data.len() - 1) as f64 / dt.max(1e-9);
    println!(
        "Eval ({} bytes, {} threads in {:.2}s): bpb={bpb:.4} | backbone_bpb={main_bpb:.4} | top1_acc={acc:.2}% | speed={speed:.0} B/s",
        data.len(),
        threads,
        dt
    );
}

fn cmd_generate(args: &[String]) {
    let mut load_path = String::new();
    let mut prompt = String::from("Once upon a time");
    let mut len: usize = 240;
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

    let mut model = load_checkpoint(&load_path, false).unwrap_or_else(|e| {
        eprintln!("Failed to load checkpoint: {e}");
        process::exit(1);
    });
    let t0 = Instant::now();
    let out = generate_bytes(&mut model, prompt.as_bytes(), len, &scfg);
    let dt = t0.elapsed().as_secs_f64();
    println!("{}", String::from_utf8_lossy(&out));
    eprintln!(
        "\n[Generated {} bytes in {:.3}s = {:.0} B/s]",
        len,
        dt,
        len as f64 / dt.max(1e-9)
    );
}

fn cmd_bench(args: &[String]) {
    let mut data_path = String::new();
    let mut val_path: Option<String> = None;
    let mut train_bytes: usize = 200_000;
    let mut val_bytes: usize = 50_000;
    let mut base_cfg = BitLmConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = next_arg(args, &mut i, "--data"),
            "--val" => val_path = Some(next_arg(args, &mut i, "--val")),
            "--train-bytes" => train_bytes = next_arg(args, &mut i, "--train-bytes").parse().unwrap(),
            "--val-bytes" => val_bytes = next_arg(args, &mut i, "--val-bytes").parse().unwrap(),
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

    println!("=== BitLM Scientific Ablation & Speed Benchmark ===");
    println!("train={} bytes | val={} bytes\n", train_data.len(), val_data.len());

    let variants: [(&str, bool, bool, bool, bool, bool); 4] = [
        ("Full BitLM v3 (+SparseReadout+SP)", true, true, true, true, true),
        ("BitLM v3 No Scratchpad (Learned Only)", true, true, true, false, true),
        ("BitLM v2 Baseline (No SparseReadout)", true, true, false, true, true),
        ("BitLM v3 No Homeostasis", true, true, true, true, false),
    ];

    println!(
        "{:<40} | {:>8} | {:>8} | {:>7} | {:>9} | {:>9} | {:>7}",
        "Variant", "Val BPB", "Main BPB", "Acc %", "Train B/s", "Infer B/s", "Route H"
    );
    println!("{}", "-".repeat(104));

    for (name, use_dfa, use_pc, use_sr, use_sp, use_homeo) in variants {
        let mut cfg = base_cfg.clone();
        cfg.use_dfa = use_dfa;
        cfg.use_local_pc = use_pc;
        cfg.use_sparse_readout = use_sr;
        cfg.use_scratchpad = use_sp;
        cfg.use_homeostasis = use_homeo;

        let mut model = BitLm::new(cfg);
        model.set_anneal_horizon((train_data.len() - 1) as u64);
        let t_tr = Instant::now();
        for idx in 0..train_data.len() - 1 {
            model.train_step(train_data[idx], train_data[idx + 1]);
        }
        let tr_speed = (train_data.len() - 1) as f64 / t_tr.elapsed().as_secs_f64().max(1e-9);
        let route_h = model.avg_routing_entropy();

        let t_ev = Instant::now();
        let (vbpb, vmain, vacc) = model.evaluate_bytes(&val_data);
        let ev_speed = (val_data.len() - 1) as f64 / t_ev.elapsed().as_secs_f64().max(1e-9);

        println!(
            "{:<40} | {:>8.4} | {:>8.4} | {:>6.2}% | {:>9.0} | {:>9.0} | {:>7.3}",
            name, vbpb, vmain, vacc, tr_speed, ev_speed, route_h
        );
    }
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
        "bench" => cmd_bench(&args[2..]),
        "-h" | "--help" | "help" => print_usage(),
        cmd => {
            eprintln!("Unknown subcommand: {cmd}");
            print_usage();
            process::exit(1);
        }
    }
}
