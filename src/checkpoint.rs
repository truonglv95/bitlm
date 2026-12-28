//! Zero-dependency binary checkpoint format (`.bitlm` v5).
//!
//! Self-contained binary checkpoint embedding the `BpeTokenizer` merge table (~20 KB)
//! alongside all ternary bit-planes (`pos`/`neg`), Delta-Rule Q/K/V projections,
//! sparse experts (including dynamic-vocab `ExpertLogitHead`), sharded output head,
//! 4-way Heavy-Hitter `SparseLogitBank`, router homeostatic biases, and optional `i8` accumulators.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::Ordering;

use crate::bpe::BpeTokenizer;
use crate::model::{BitLm, BitLmConfig, EXPERT_DIM};
use crate::readout::SparseLogitBank;
use crate::state::HeadTernaryProj;

const MAGIC: &[u8; 8] = b"BITLM006";
const VERSION: u32 = 6;

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_i32<W: Write>(w: &mut W, v: i32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32<W: Write>(w: &mut W, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64_slice<W: Write>(w: &mut W, s: &[u64]) -> io::Result<()> {
    for &x in s {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn write_i8_slice<W: Write>(w: &mut W, s: &[i8]) -> io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()) };
    w.write_all(bytes)
}

fn write_head_proj<W: Write>(w: &mut W, p: &HeadTernaryProj, has_acc: bool) -> io::Result<()> {
    write_u64_slice(w, &p.pos)?;
    write_u64_slice(w, &p.neg)?;
    if has_acc {
        for row in &p.acc {
            write_i8_slice(w, row)?;
        }
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_u64_slice<R: Read>(r: &mut R, dst: &mut [u64]) -> io::Result<()> {
    let mut buf = [0u8; 8];
    for x in dst.iter_mut() {
        r.read_exact(&mut buf)?;
        *x = u64::from_le_bytes(buf);
    }
    Ok(())
}

fn read_i8_slice<R: Read>(r: &mut R, dst: &mut [i8]) -> io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len()) };
    r.read_exact(bytes)
}

fn read_head_proj<R: Read>(
    r: &mut R,
    p: &mut HeadTernaryProj,
    file_has_acc: bool,
    for_training: bool,
) -> io::Result<()> {
    read_u64_slice(r, &mut p.pos)?;
    read_u64_slice(r, &mut p.neg)?;
    if file_has_acc {
        if for_training {
            for row in &mut p.acc {
                read_i8_slice(r, row)?;
            }
        } else {
            let mut skip = [0i8; 64];
            for _ in 0..p.pos.len() {
                read_i8_slice(r, &mut skip)?;
            }
        }
    }
    Ok(())
}

pub fn save_checkpoint<P: AsRef<Path>>(
    model: &BitLm,
    path: P,
    include_accumulators: bool,
) -> io::Result<u64> {
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    let first_shard_has_acc = !model.out_shards[0].read().unwrap().acc.is_empty();
    let has_acc = include_accumulators && model.cfg.trainable && first_shard_has_acc;

    w.write_all(MAGIC)?;
    write_u32(&mut w, VERSION)?;
    write_u32(&mut w, model.cfg.vocab_size as u32)?;
    write_u32(&mut w, model.cfg.d_bits as u32)?;
    write_u32(&mut w, model.cfg.num_layers as u32)?;
    write_u32(&mut w, model.cfg.num_experts as u32)?;
    write_u32(&mut w, model.cfg.top_k as u32)?;
    write_u32(&mut w, model.cfg.scratchpad_slots as u32)?;
    write_i32(&mut w, model.cfg.readout_scale_exp as i32)?;
    write_f32(&mut w, model.cfg.surprise_threshold_bits)?;
    write_u64(&mut w, model.cfg.seed)?;
    write_u64(&mut w, model.total_steps.load(Ordering::Relaxed))?;

    let flags: u32 = (model.cfg.use_dfa as u32)
        | ((model.cfg.use_scratchpad as u32) << 1)
        | ((model.cfg.use_homeostasis as u32) << 2)
        | ((has_acc as u32) << 3)
        | ((model.cfg.use_local_pc as u32) << 4)
        | ((model.cfg.use_sparse_readout as u32) << 5)
        | (((model.cfg.flip_threshold as u8) as u32) << 8)
        | (((model.cfg.flip_threshold_max as u8) as u32) << 16);
    write_u32(&mut w, flags)?;

    // Embedded BPE tokenizer (~20 KB for 4K vocab)
    model.tokenizer.write_to(&mut w)?;

    // Token embeddings
    for emb in &model.tok_emb {
        write_u64_slice(&mut w, emb.pos_words())?;
        write_u64_slice(&mut w, emb.neg_words())?;
    }

    // Sharded output head + atomic biases
    for shard_lock in &model.out_shards {
        let shard = shard_lock.read().unwrap();
        write_u64_slice(&mut w, &shard.pos)?;
        write_u64_slice(&mut w, &shard.neg)?;
        if has_acc {
            write_i8_slice(&mut w, &shard.acc)?;
        }
    }
    for b in &model.out_bias {
        write_i32(&mut w, b.load(Ordering::Relaxed))?;
    }

    // SparseLogitBank
    if model.cfg.use_sparse_readout {
        model.readout_bank.write_to(&mut w)?;
    }

    // Layers
    for layer in &model.layers {
        {
            let sw = layer.state_w.read().unwrap();
            write_head_proj(&mut w, &sw.w_q, has_acc)?;
            write_head_proj(&mut w, &sw.w_k, has_acc)?;
            write_head_proj(&mut w, &sw.w_v, has_acc)?;
        }
        for hb in &layer.router.homeo_bias {
            write_i32(&mut w, hb.load(Ordering::Relaxed))?;
        }
        for ue in &layer.router.usage_ema {
            write_i32(&mut w, ue.load(Ordering::Relaxed))?;
        }
        for exp_lock in &layer.experts {
            let exp = exp_lock.lock().unwrap();
            write_u64_slice(&mut w, &exp.w_up.pos)?;
            write_u64_slice(&mut w, &exp.w_up.neg)?;
            write_u64_slice(&mut w, &exp.w_down_pos)?;
            write_u64_slice(&mut w, &exp.w_down_neg)?;
            if has_acc {
                write_i8_slice(&mut w, &exp.w_up.acc)?;
                for row in &exp.w_down_acc {
                    write_i8_slice(&mut w, row)?;
                }
            }
            if let Some(ref wl) = exp.w_logit {
                write_u64_slice(&mut w, &wl.pos)?;
                write_u64_slice(&mut w, &wl.neg)?;
                if has_acc {
                    for row in &wl.acc {
                        write_i8_slice(&mut w, row)?;
                    }
                }
            }
        }
    }

    w.flush()?;
    Ok(w.into_inner()?.metadata()?.len())
}

pub fn load_checkpoint<P: AsRef<Path>>(path: P, for_training: bool) -> io::Result<BitLm> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid .bitlm v5 checkpoint magic header",
        ));
    }
    let version = read_u32(&mut r)?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported .bitlm version: {version}"),
        ));
    }

    let vocab_size = read_u32(&mut r)? as usize;
    let d_bits = read_u32(&mut r)? as usize;
    let num_layers = read_u32(&mut r)? as usize;
    let num_experts = read_u32(&mut r)? as usize;
    let top_k = read_u32(&mut r)? as usize;
    let scratchpad_slots = read_u32(&mut r)? as usize;
    let readout_scale_exp = read_i32(&mut r)? as i8;
    let surprise_threshold_bits = read_f32(&mut r)?;
    let seed = read_u64(&mut r)?;
    let total_steps = read_u64(&mut r)?;
    let flags = read_u32(&mut r)?;

    let use_dfa = (flags & 1) != 0;
    let use_scratchpad = (flags & 2) != 0;
    let use_homeostasis = (flags & 4) != 0;
    let file_has_acc = (flags & 8) != 0;
    let use_local_pc = (flags & 16) != 0;
    let use_sparse_readout = (flags & 32) != 0;
    let flip_threshold = ((flags >> 8) & 0xFF) as u8 as i8;
    let flip_threshold_max = ((flags >> 16) & 0xFF) as u8 as i8;

    let tokenizer = BpeTokenizer::read_from(&mut r)?;

    let cfg = BitLmConfig {
        vocab_size,
        d_bits,
        num_layers,
        num_experts,
        top_k,
        flip_threshold,
        flip_threshold_max,
        scratchpad_slots,
        surprise_threshold_bits,
        readout_scale_exp,
        seed,
        use_dfa,
        use_local_pc,
        use_sparse_readout,
        use_scratchpad,
        use_homeostasis,
        trainable: for_training,
    };

    let mut model = BitLm::with_tokenizer(cfg, tokenizer);
    model.total_steps.store(total_steps, Ordering::Relaxed);

    for emb in &mut model.tok_emb {
        read_u64_slice(&mut r, emb.pos_words_mut())?;
        read_u64_slice(&mut r, emb.neg_words_mut())?;
    }

    for shard_lock in &model.out_shards {
        let mut shard = shard_lock.write().unwrap();
        let shard_acc_len = shard.rows * d_bits;
        read_u64_slice(&mut r, &mut shard.pos)?;
        read_u64_slice(&mut r, &mut shard.neg)?;
        if file_has_acc {
            if for_training {
                read_i8_slice(&mut r, &mut shard.acc)?;
            } else {
                let mut skip = vec![0i8; shard_acc_len];
                read_i8_slice(&mut r, &mut skip)?;
            }
        }
    }
    for b in &model.out_bias {
        b.store(read_i32(&mut r)?, Ordering::Relaxed);
    }

    if use_sparse_readout {
        model.readout_bank = SparseLogitBank::read_from(&mut r)?;
    }

    let mut skip_up_acc = if file_has_acc && !for_training {
        vec![0i8; EXPERT_DIM * d_bits]
    } else {
        Vec::new()
    };
    let mut skip_64 = [0i8; EXPERT_DIM];

    for layer in &model.layers {
        {
            let mut sw = layer.state_w.write().unwrap();
            read_head_proj(&mut r, &mut sw.w_q, file_has_acc, for_training)?;
            read_head_proj(&mut r, &mut sw.w_k, file_has_acc, for_training)?;
            read_head_proj(&mut r, &mut sw.w_v, file_has_acc, for_training)?;
        }
        for hb in &layer.router.homeo_bias {
            hb.store(read_i32(&mut r)?, Ordering::Relaxed);
        }
        for ue in &layer.router.usage_ema {
            ue.store(read_i32(&mut r)?, Ordering::Relaxed);
        }
        for exp_lock in &layer.experts {
            let mut exp = exp_lock.lock().unwrap();
            read_u64_slice(&mut r, &mut exp.w_up.pos)?;
            read_u64_slice(&mut r, &mut exp.w_up.neg)?;
            read_u64_slice(&mut r, &mut exp.w_down_pos)?;
            read_u64_slice(&mut r, &mut exp.w_down_neg)?;
            if file_has_acc {
                if for_training {
                    read_i8_slice(&mut r, &mut exp.w_up.acc)?;
                    for row in &mut exp.w_down_acc {
                        read_i8_slice(&mut r, row)?;
                    }
                } else {
                    read_i8_slice(&mut r, &mut skip_up_acc)?;
                    for _ in 0..d_bits {
                        read_i8_slice(&mut r, &mut skip_64)?;
                    }
                }
            }
            if let Some(ref mut wl) = exp.w_logit {
                let vlen = wl.pos.len();
                read_u64_slice(&mut r, &mut wl.pos)?;
                read_u64_slice(&mut r, &mut wl.neg)?;
                if file_has_acc {
                    if for_training {
                        for row in &mut wl.acc {
                            read_i8_slice(&mut r, row)?;
                        }
                    } else {
                        for _ in 0..vlen {
                            read_i8_slice(&mut r, &mut skip_64)?;
                        }
                    }
                }
            }
        }
    }

    Ok(model)
}
