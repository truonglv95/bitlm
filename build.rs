// Zero-dependency `build.rs`: does nothing unless `--features cuda` is enabled!
// When `--features cuda` is enabled, compiles `cuda/bitlm_unified.cu` via `nvcc` into a static lib.

fn main() {
    println!("cargo:rerun-if-changed=cuda/bitlm_unified.cu");
    println!("cargo:rerun-if-env-changed=BITLM_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if std::env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    use std::path::PathBuf;
    use std::process::Command;

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("bitlm_unified_cuda.o");
    let lib_path = out_dir.join("libbitlm_cuda.a");

    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = {
        let cand = format!("{cuda_home}/bin/nvcc");
        if std::path::Path::new(&cand).exists() {
            cand
        } else {
            "nvcc".to_string()
        }
    };

    let arch_override = std::env::var("BITLM_CUDA_ARCH").ok();
    let run_nvcc = |arch_flags: &[&str]| -> Result<(), String> {
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-O3", "--use_fast_math", "-std=c++17", "-Xcompiler", "-fPIC"]);
        for f in arch_flags {
            cmd.arg(f);
        }
        cmd.args(["-c", "cuda/bitlm_unified.cu", "-o"])
            .arg(&obj_path);
        let status = cmd
            .status()
            .map_err(|e| format!("Failed to invoke `{nvcc}`: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("`{nvcc}` exited with status {status}"))
        }
    };

    let compiled = if let Some(ref arch) = arch_override {
        let flag = format!("-arch={arch}");
        run_nvcc(&[flag.as_str()])
    } else {
        // Prefer `-arch=native` (compiles directly for RTX 4090 sm_89 / RTX 5080-5090 sm_120 / H100 sm_90!)
        // Fallback to multi-arch fatbin if CUDA toolkit < 11.6 or container hides GPU at build time.
        run_nvcc(&["-arch=native"]).or_else(|_| {
            run_nvcc(&[
                "-gencode", "arch=compute_80,code=sm_80",
                "-gencode", "arch=compute_86,code=sm_86",
                "-gencode", "arch=compute_89,code=sm_89",
                "-gencode", "arch=compute_90,code=sm_90",
            ])
        })
    };

    if let Err(e) = compiled {
        panic!("Failed to compile `cuda/bitlm_unified.cu` with nvcc: {e}");
    }

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to run `ar` to archive libbitlm_cuda.a");
    assert!(ar_status.success(), "`ar` failed to create libbitlm_cuda.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bitlm_cuda");
    for lib_dir in [
        format!("{cuda_home}/lib64"),
        "/usr/local/cuda/lib64".to_string(),
        "/usr/lib/x86_64-linux-gnu".to_string(),
    ] {
        if std::path::Path::new(&lib_dir).exists() {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
