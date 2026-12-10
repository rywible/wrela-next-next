use std::collections::HashMap;
use std::path::PathBuf;

use wrela_runtime::{verify_file_o0_vs_o2, verify_source_o0_vs_o2, VerifyConfig, WrelaEngine};
use wrelac::egraph::Profile;
use wrelac::{CompileOptions, OptLevel};

fn repo_path(rel: &str) -> PathBuf {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for start in candidates {
        for anc in start.ancestors() {
            if anc.join("Cargo.toml").is_file() && anc.join("examples").is_dir() {
                let p = anc.join(rel);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

#[test]
fn runs_cartridge_segments_snapshots_and_rollback_in_wasmtime() {
    let engine = WrelaEngine::new().expect("wasmtime engine init");
    let opts = CompileOptions::default();
    let (compiled, mut cart) = engine
        .compile_and_load_file(&repo_path("examples/cartridge_segments.Wrela"), &opts, 10_000_000)
        .expect("load cartridge");

    // Verify auto-exported state_ptr() and state_len() match MemoryLayout exactly
    assert_eq!(cart.call_i32("state_ptr", &[]).unwrap() as u32, compiled.layout.state.base);
    assert_eq!(cart.call_i32("state_len", &[]).unwrap() as u32, compiled.layout.state.len);

    cart.call_void("init_cartridge").unwrap();
    let h_init = cart.state_hash().unwrap();
    let snap0 = cart.snapshot_state().unwrap();

    // Host writes `input buffer action`: impulse = 65536 (1.0 in fix16), drag_idx = 1 (0.95)
    cart.write_i32_buffer("action", &[65536, 1]).unwrap();
    let pos1 = cart.call_i32("step_cartridge", &[]).unwrap();
    let pos2 = cart.call_i32("step_cartridge", &[]).unwrap();
    assert_eq!(pos1, 62259);
    assert!(pos2 > pos1);

    let h_after = cart.state_hash().unwrap();
    assert_ne!(h_init, h_after, "state_hash must change after stepping");
    let obs = cart.read_i32_buffer("obs").unwrap();
    assert_eq!(obs[0], pos2);
    assert_eq!(obs[2], 2);

    // Restore snapshot -> state_hash & replay must be bit-identical!
    cart.restore_state(&snap0).unwrap();
    assert_eq!(cart.state_hash().unwrap(), h_init);
    let pos1_replay = cart.call_i32("step_cartridge", &[]).unwrap();
    let pos2_replay = cart.call_i32("step_cartridge", &[]).unwrap();
    assert_eq!(pos1_replay, pos1);
    assert_eq!(pos2_replay, pos2);
    assert_eq!(cart.state_hash().unwrap(), h_after);
}

#[test]
fn enforces_checked_bounds_traps_and_fuel_sandbox_in_memory() {
    let engine = WrelaEngine::new().expect("wasmtime engine init");
    let mut vfs = HashMap::new();
    vfs.insert(
        "math_inc.Wrela".to_string(),
        "inline fn bump(v: i32) -> i32 { v + 1 }".to_string(),
    );
    let src = r#"
        use "math_inc.Wrela";
        state buffer arr[4]: i32;
        export fn write_at(idx: i32, val: i32) -> i32 {
            arr[idx] = bump(val);
            arr[idx]
        }
        export fn spin(iters: i32) -> i32 {
            let mut i: i32 = 0;
            let mut acc: i32 = 0;
            while i < iters {
                acc = acc + i;
                i += 1;
            }
            acc
        }
    "#;

    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: true,
        ..CompileOptions::default()
    };
    let (_compiled, mut cart) = engine
        .compile_and_load_in_memory("inner_sim.Wrela", src, &vfs, &opts, 1_000_000)
        .expect("in-memory compile+load");

    // In-bounds access succeeds
    assert_eq!(cart.call_i32("write_at", &[3, 41]).unwrap(), 42);
    // Out-of-bounds positive & negative indices trap deterministically under --checked
    assert!(cart.call_i32("write_at", &[4, 10]).is_err());
    assert!(cart.call_i32("write_at", &[-1, 10]).is_err());

    // Strict fuel sandbox traps runaway loops deterministically
    cart.set_fuel(500).unwrap();
    let fuel_err = cart.call_i32("spin", &[100_000]).expect_err("runaway loop must exhaust fuel");
    assert!(fuel_err.contains("trapped"), "got: {fuel_err}");
}

#[test]
fn differential_verifies_o0_vs_o2_across_all_examples() {
    let examples = [
        "examples/kernels.Wrela",
        "examples/linear_and_reversible.Wrela",
        "examples/slices_and_simd_opt.Wrela",
        "examples/lifting53_demo.Wrela",
        "examples/spectral8_demo.Wrela",
        "examples/wrapping_math_and_bijections.Wrela",
        "examples/cartridge_segments.Wrela",
    ];
    let cfg = VerifyConfig {
        profile: Profile::Cpu,
        seeds: 16,
        fuel_per_call: 50_000_000,
        bounds_checked: false,
    };
    for ex in examples {
        let rep = verify_file_o0_vs_o2(&repo_path(ex), &cfg)
            .unwrap_or_else(|e| panic!("differential verify failed for {ex}: {e}"));
        assert!(rep.funcs_tested > 0, "{ex} tested 0 functions");
        assert!(rep.calls_verified > 0, "{ex} verified 0 calls");
    }

    // Also verify `--checked` mode matches between -O0 and -O2 (including trap parity!)
    let checked_src = "
        state buffer data[4]: i32;
        export fn touch(i: i32, x: i32) -> i32 {
            data[i] = x * 255;
            data[i]
        }
    ";
    let checked_cfg = VerifyConfig {
        bounds_checked: true,
        seeds: 12,
        ..VerifyConfig::default()
    };
    let rep = verify_source_o0_vs_o2(checked_src, "checked_diff.Wrela", &checked_cfg)
        .expect("checked -O0 vs -O2 verify should pass");
    assert!(rep.traps_matched > 0, "expected matching OOB traps between -O0 and -O2");
    assert!(rep.state_hashes_matched > 0, "expected matching state hashes on in-bounds calls");
}
