use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use wrelac::egraph::Profile;
use wrelac::{compile_file, CompileOptions};

fn usage() -> ! {
    eprintln!(
        "Usage: wrelac <input.Wrela> -o <output.wasm> [--profile cpu|nomul|tiny] [--dump-layout] [--audit]"
    );
    process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut dump_layout = false;
    let mut show_audit = false;
    let mut profile = Profile::Cpu;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--profile" => {
                i += 1;
                profile = match args.get(i).map(String::as_str) {
                    Some("cpu") => Profile::Cpu,
                    Some("nomul") => Profile::NoMul,
                    Some("tiny") => Profile::Tiny,
                    _ => usage(),
                };
            }
            "--dump-layout" => dump_layout = true,
            "--audit" => show_audit = true,
            s if s.starts_with('-') => usage(),
            p => input = Some(PathBuf::from(p)),
        }
        i += 1;
    }

    let in_path = input.unwrap_or_else(|| usage());
    let out_path = output.unwrap_or_else(|| PathBuf::from("out.wasm"));
    let t0 = Instant::now();

    let opts = CompileOptions {
        profile,
        run_audit: true,
    };

    let out = compile_file(&in_path, &opts).unwrap_or_else(|e| {
        eprintln!("[wrelac ERROR] {e}");
        process::exit(1);
    });

    if dump_layout && !out.buffers.is_empty() {
        println!(
            "=== STATIC MEMORY ARENA LAYOUT ({} bytes total) ===",
            out.total_mem_bytes
        );
        for b in &out.buffers {
            println!(
                "  {:18} base=0x{:06X} ({:7}) | dims={:?} | strides={:?} | size={} B",
                b.name, b.base, b.base, b.dims, b.strides, b.total_bytes
            );
        }
    }

    if !out.pure_kernels.is_empty() {
        println!(
            "{:<22} | {:<20} | {:<20} | {:<9} | {}",
            "Kernel", "Base (op/mul/cost)", "Opt (op/mul/cost)", "Cost Drop", "WASM ops"
        );
        println!(
            "---------------------------------------------------------------------------------------"
        );
        for k in &out.pure_kernels {
            let drop = if k.base_cost > 0 {
                100.0 * (k.base_cost as f64 - k.opt_cost as f64) / (k.base_cost as f64)
            } else {
                0.0
            };
            println!(
                "{:<22} | {:2} op / {:2} mul / {:3}c | {:2} op / {:2} mul / {:3}c | {:+6.1}%   | {:4} ops",
                k.name, k.base_ops, k.base_muls, k.base_cost, k.opt_ops, k.opt_muls, k.opt_cost, -drop, k.wasm_ops
            );
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(&out_path, &out.wasm_bytes).unwrap_or_else(|e| {
        eprintln!("[wrelac IO ERROR] {}: {e}", out_path.display());
        process::exit(1);
    });

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[wrelac] {} -> {} | {} bytes | {} funcs | {} ops | {} bufs | opt(inl={}, fold={}, simd={}, licm={}, m2r={}, fwd={}, dse={}, dce={}) | egraph={} (-{} muls) | {:.2} ms",
        in_path.display(),
        out_path.display(),
        out.wasm_bytes.len(),
        out.n_funcs,
        out.total_insns,
        out.buffers.len(),
        out.opt_stats.inlined_calls,
        out.opt_stats.const_folds,
        out.opt_stats.simd_peepholes,
        out.opt_stats.licm_hoists,
        out.opt_stats.mem2reg_loops,
        out.opt_stats.load_forwards,
        out.opt_stats.dead_stores,
        out.opt_stats.dead_lets + out.opt_stats.dead_branches,
        out.egraph_hits,
        out.egraph_muls_saved,
        elapsed_ms
    );

    if show_audit {
        if let Some(rep) = &out.audit {
            println!(
                "[AUDIT PASS] {} bytes | {} funcs | {} insns | {} distinct opcodes | 0 FP | 0 DIV/REM | 0 imports | exports={:?}",
                rep.binary_bytes,
                rep.n_funcs,
                rep.total_insns,
                rep.distinct_opcodes,
                rep.exports
            );
        }
    }
}
