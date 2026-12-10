//! Run 66 Item 3 — Head-to-Head `wrelac` vs. `rustc` (LLVM `-O3 +simd128`) WASM Speed Benchmark.
//!
//! Apples-to-apples, zero-cheating comparison inside the EXACT same unmetered Wasmtime engine
//! (`consume_fuel(false)`, `wasm_simd(true)`). Every single workload is verified **100% bit-exact**
//! (`0 LSB diff`) between `wrelac` and `rustc` before timing.
//!
//! Workloads:
//!   1. Frozen Ternary/W(F4) Recurrent Policy Inference (`H = 128`, 4 ticks, 4-row SIMD128 0-mul)
//!   2. Frozen Ternary/W(F4) Recurrent Policy Inference (`H = 256`, 4 ticks, 4-row SIMD128 0-mul)
//!   3. 3D Q16 Physics Rollout (`56` ticks, `isqrt64` + `sin/cos` + wall/barrier collisions)
//!   4. `trilerp_3d` Batch (`65,536` evals, testing `wrelac` `egg` 14->7 mul factoring vs. LLVM `-O3`)

use std::collections::HashMap;
use std::process::Command;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{generate_inner_sim_wrela, InnerSimParams, STD_MATH_WRELA};
use wrela_runtime::WrelaEngine;
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlvmCompareRow {
    pub workload: String,
    pub bit_exact: bool,
    pub wrelac_compile_ms: f64,
    pub llvm_compile_ms: f64,
    pub wrelac_bytes: usize,
    pub llvm_bytes: usize,
    pub wrelac_us_per_call: f64,
    pub llvm_us_per_call: f64,
    /// `< 1.0` means `wrelac` is faster; `> 1.0` means `rustc`/LLVM is faster.
    pub wrelac_over_llvm_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlvmBenchReport {
    pub rustc_version: String,
    pub rows: Vec<LlvmCompareRow>,
}

fn compile_rust_to_wasm(name: &str, rs_src: &str) -> Result<(Vec<u8>, f64), String> {
    let dir = std::env::temp_dir().join("wrela_llvm_bench");
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir temp failed: {e}"))?;
    let rs_path = dir.join(format!("{name}.rs"));
    let wasm_path = dir.join(format!("{name}.wasm"));
    std::fs::write(&rs_path, rs_src).map_err(|e| format!("write {name}.rs failed: {e}"))?;

    let t0 = Instant::now();
    let out = Command::new("rustc")
        .arg("--edition=2021")
        .arg("--target=wasm32-unknown-unknown")
        .arg("--crate-type=cdylib")
        .arg("-C")
        .arg("opt-level=3")
        .arg("-C")
        .arg("target-feature=+simd128")
        .arg("-C")
        .arg("lto=fat")
        .arg("-C")
        .arg("panic=abort")
        .arg("-o")
        .arg(&wasm_path)
        .arg(&rs_path)
        .output()
        .map_err(|e| format!("failed to invoke rustc: {e}"))?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !out.status.success() {
        return Err(format!(
            "rustc wasm32 compile failed for {name}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let bytes = std::fs::read(&wasm_path).map_err(|e| format!("read {name}.wasm failed: {e}"))?;
    Ok((bytes, compile_ms))
}

fn median_us(samples_ns: &mut [u128], iters: usize) -> f64 {
    samples_ns.sort_unstable();
    let med_ns = samples_ns[samples_ns.len() / 2] as f64;
    med_ns / (iters as f64) / 1000.0
}

fn generate_rust_simd128_policy_src(h: usize, d_in: usize, d_out: usize, max_t: usize) -> String {
    let h4 = h / 4;
    let in_c32 = (d_in + 31) / 32;
    let h_c32 = (h + 31) / 32;
    let out4 = (d_out + 3) / 4;
    let w_in_v = h4 * in_c32;
    let w_rec_v = h4 * h_c32;
    let w_out_v = out4 * h_c32;

    format!(
        r#"#![no_std]
#![allow(static_mut_refs)]
use core::arch::wasm32::*;
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {{ loop {{}} }}

const H4: usize = {h4};
const D_IN: usize = {d_in};
const IN_C32: usize = {in_c32};
const H_C32: usize = {h_c32};
const OUT4: usize = {out4};
const D_OUT: usize = {d_out};
const MAX_T: i32 = {max_t};

#[repr(C, align(16))]
struct Aligned<T>(T);

static mut OBS_IN: Aligned<[i32; D_IN]> = Aligned([0; D_IN]);
static mut ACT_OUT: Aligned<[i32; D_OUT]> = Aligned([0; D_OUT]);
static mut HIDDEN_V: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);
static mut HIDDEN_PREV_V: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);
static mut IN_PROJ_V: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);
static mut HIDDEN_NEXT_V: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);

static mut W_IN_POS: Aligned<[v128; {w_in_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_in_v}]);
static mut W_IN_NEG: Aligned<[v128; {w_in_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_in_v}]);
static mut W_IN_SCALE: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);
static mut B_IN_TBL: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);

static mut W_REC_POS: Aligned<[v128; {w_rec_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_rec_v}]);
static mut W_REC_NEG: Aligned<[v128; {w_rec_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_rec_v}]);
static mut W_REC_SCALE: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);
static mut G_SD_TBL: Aligned<[v128; H4]> = Aligned([i32x4(0, 0, 0, 0); H4]);

static mut W_OUT_POS: Aligned<[v128; {w_out_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_out_v}]);
static mut W_OUT_NEG: Aligned<[v128; {w_out_v}]> = Aligned([i32x4(0, 0, 0, 0); {w_out_v}]);
static mut W_OUT_SCALE: Aligned<[v128; OUT4]> = Aligned([i32x4(0, 0, 0, 0); OUT4]);
static mut B_OUT_TBL: Aligned<[v128; OUT4]> = Aligned([i32x4(0, 0, 0, 0); OUT4]);

#[no_mangle] pub extern "C" fn obs_in_ptr() -> i32 {{ unsafe {{ OBS_IN.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn act_out_ptr() -> i32 {{ unsafe {{ ACT_OUT.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_in_pos_ptr() -> i32 {{ unsafe {{ W_IN_POS.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_in_neg_ptr() -> i32 {{ unsafe {{ W_IN_NEG.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_in_scale_ptr() -> i32 {{ unsafe {{ W_IN_SCALE.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn b_in_ptr() -> i32 {{ unsafe {{ B_IN_TBL.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_rec_pos_ptr() -> i32 {{ unsafe {{ W_REC_POS.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_rec_neg_ptr() -> i32 {{ unsafe {{ W_REC_NEG.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_rec_scale_ptr() -> i32 {{ unsafe {{ W_REC_SCALE.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn g_sd_ptr() -> i32 {{ unsafe {{ G_SD_TBL.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_out_pos_ptr() -> i32 {{ unsafe {{ W_OUT_POS.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_out_neg_ptr() -> i32 {{ unsafe {{ W_OUT_NEG.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn w_out_scale_ptr() -> i32 {{ unsafe {{ W_OUT_SCALE.0.as_ptr() as i32 }} }}
#[no_mangle] pub extern "C" fn b_out_ptr() -> i32 {{ unsafe {{ B_OUT_TBL.0.as_ptr() as i32 }} }}

#[inline(always)]
fn q16_mul_x4(a: v128, b: v128) -> v128 {{
    let lo = i64x2_shr(i64x2_extmul_low_i32x4(a, b), 16);
    let hi = i64x2_shr(i64x2_extmul_high_i32x4(a, b), 16);
    i32x4_shuffle::<0, 2, 4, 6>(lo, hi)
}}

#[no_mangle]
pub extern "C" fn infer_policy(max_ticks: i32) -> i32 {{
    unsafe {{
        let lim = if max_ticks < 1 {{ 1 }} else if max_ticks > MAX_T {{ MAX_T }} else {{ max_ticks }};
        let z4 = i32x4_splat(0);
        let pos_one = i32x4_splat(65536);
        let neg_one = i32x4_splat(-65536);

        for rb in 0..H4 {{
            HIDDEN_V.0[rb] = z4;
            HIDDEN_PREV_V.0[rb] = z4;
            let mut acc = z4;
            let row_base = rb * IN_C32;
            for cb in 0..IN_C32 {{
                let mut pw = W_IN_POS.0[row_base + cb];
                let mut nw = W_IN_NEG.0[row_base + cb];
                let c0 = cb << 5;
                let c_end = if c0 + 32 < D_IN {{ c0 + 32 }} else {{ D_IN }};
                for c in c0..c_end {{
                    let xv = i32x4_splat(OBS_IN.0[c]);
                    acc = i32x4_add(acc, v128_and(xv, i32x4_shr(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(xv, i32x4_shr(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);
                }}
            }}
            IN_PROJ_V.0[rb] = i32x4_add(q16_mul_x4(acc, W_IN_SCALE.0[rb]), B_IN_TBL.0[rb]);
        }}

        let mut ticks_used = 0i32;
        for t in 0..lim {{
            ticks_used = t + 1;
            for rb in 0..H4 {{
                let mut acc = z4;
                let row_base = rb * H_C32;
                for cb in 0..H_C32 {{
                    let mut pw = W_REC_POS.0[row_base + cb];
                    let mut nw = W_REC_NEG.0[row_base + cb];
                    let c4_0 = cb << 3;
                    let c4_end = if c4_0 + 8 < H4 {{ c4_0 + 8 }} else {{ H4 }};
                    for c4 in c4_0..c4_end {{
                        let hv = HIDDEN_V.0[c4];
                        let x0 = i32x4_splat(i32x4_extract_lane::<0>(hv));
                        acc = i32x4_add(acc, v128_and(x0, i32x4_shr(pw, 31)));
                        acc = i32x4_sub(acc, v128_and(x0, i32x4_shr(nw, 31)));
                        pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                        let x1 = i32x4_splat(i32x4_extract_lane::<1>(hv));
                        acc = i32x4_add(acc, v128_and(x1, i32x4_shr(pw, 31)));
                        acc = i32x4_sub(acc, v128_and(x1, i32x4_shr(nw, 31)));
                        pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                        let x2 = i32x4_splat(i32x4_extract_lane::<2>(hv));
                        acc = i32x4_add(acc, v128_and(x2, i32x4_shr(pw, 31)));
                        acc = i32x4_sub(acc, v128_and(x2, i32x4_shr(nw, 31)));
                        pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                        let x3 = i32x4_splat(i32x4_extract_lane::<3>(hv));
                        acc = i32x4_add(acc, v128_and(x3, i32x4_shr(pw, 31)));
                        acc = i32x4_sub(acc, v128_and(x3, i32x4_shr(nw, 31)));
                        pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);
                    }}
                }}
                let mut u = i32x4_add(IN_PROJ_V.0[rb], q16_mul_x4(acc, W_REC_SCALE.0[rb]));
                if t > 0 {{
                    let sd = i32x4_max(neg_one, i32x4_min(pos_one, i32x4_sub(HIDDEN_V.0[rb], HIDDEN_PREV_V.0[rb])));
                    u = i32x4_add(u, q16_mul_x4(G_SD_TBL.0[rb], sd));
                }}
                HIDDEN_NEXT_V.0[rb] = i32x4_max(neg_one, i32x4_min(pos_one, u));
            }}
            for k in 0..H4 {{
                HIDDEN_PREV_V.0[k] = HIDDEN_V.0[k];
                HIDDEN_V.0[k] = HIDDEN_NEXT_V.0[k];
            }}
        }}

        for ob in 0..OUT4 {{
            let mut acc = z4;
            let row_base = ob * H_C32;
            for cb in 0..H_C32 {{
                let mut pw = W_OUT_POS.0[row_base + cb];
                let mut nw = W_OUT_NEG.0[row_base + cb];
                let c4_0 = cb << 3;
                let c4_end = if c4_0 + 8 < H4 {{ c4_0 + 8 }} else {{ H4 }};
                for c4 in c4_0..c4_end {{
                    let hv = HIDDEN_V.0[c4];
                    let x0 = i32x4_splat(i32x4_extract_lane::<0>(hv));
                    acc = i32x4_add(acc, v128_and(x0, i32x4_shr(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x0, i32x4_shr(nw, 31)));
                    pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                    let x1 = i32x4_splat(i32x4_extract_lane::<1>(hv));
                    acc = i32x4_add(acc, v128_and(x1, i32x4_shr(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x1, i32x4_shr(nw, 31)));
                    pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                    let x2 = i32x4_splat(i32x4_extract_lane::<2>(hv));
                    acc = i32x4_add(acc, v128_and(x2, i32x4_shr(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x2, i32x4_shr(nw, 31)));
                    pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);

                    let x3 = i32x4_splat(i32x4_extract_lane::<3>(hv));
                    acc = i32x4_add(acc, v128_and(x3, i32x4_shr(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x3, i32x4_shr(nw, 31)));
                    pw = i32x4_shl(pw, 1); nw = i32x4_shl(nw, 1);
                }}
            }}
            let yv = i32x4_add(q16_mul_x4(acc, W_OUT_SCALE.0[ob]), B_OUT_TBL.0[ob]);
            let r0 = ob << 2;
            if r0 < D_OUT {{ ACT_OUT.0[r0] = i32x4_extract_lane::<0>(yv); }}
            if r0 + 1 < D_OUT {{ ACT_OUT.0[r0 + 1] = i32x4_extract_lane::<1>(yv); }}
            if r0 + 2 < D_OUT {{ ACT_OUT.0[r0 + 2] = i32x4_extract_lane::<2>(yv); }}
            if r0 + 3 < D_OUT {{ ACT_OUT.0[r0 + 3] = i32x4_extract_lane::<3>(yv); }}
        }}
        ticks_used
    }}
}}
"#
    )
}

fn bench_policy_width(engine: &WrelaEngine, h: usize) -> Result<LlvmCompareRow, String> {
    let d_in = 32usize;
    let d_out = 5usize;
    let max_t = 4usize;

    let cfg = ModelConfig {
        in_dim: d_in,
        hidden_dim: h,
        out_dim: d_out,
        max_ticks: max_t,
        min_ticks: max_t,
        quant_mode: QuantMode::Ternary,
        use_vecsd: true,
        adaptive_ticks: false,
        stop_delta_thresh: 0.0,
    };
    let model = RecurrentModel::new(cfg, 4242 + h as u64);
    let frozen = model.freeze_quantized();
    let (wrela_src, tables) = export_frozen_policy_simd128_wrela(&frozen)?;

    // 1. Compile with `wrelac -O2`
    let tw0 = Instant::now();
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let w_compiled = compile_in_memory("bench_policy.Wrela", &wrela_src, &HashMap::new(), &opts)?;
    let wrelac_compile_ms = tw0.elapsed().as_secs_f64() * 1000.0;

    // 2. Compile identical SIMD128 algorithm with `rustc --target wasm32-unknown-unknown -C opt-level=3 +simd128`
    let rs_src = generate_rust_simd128_policy_src(h, d_in, d_out, max_t);
    let (llvm_bytes, llvm_compile_ms) = compile_rust_to_wasm(&format!("policy_h{h}"), &rs_src)?;

    // 3. Load both into identical unmetered Wasmtime cartridges
    let mut w_cart = engine.load_compiled_unmetered(&w_compiled)?;
    tables.load_into_cartridge(&mut w_cart)?;

    let mut l_cart = engine.load_raw_wasm_unmetered(&llvm_bytes)?;
    let write_tbl = |c: &mut wrela_runtime::Cartridge, ptr_fn: &str, data: &[i32]| -> Result<(), String> {
        let off = c.call_i32(ptr_fn, &[])? as u32;
        c.write_i32_at_offset(off, data)
    };
    write_tbl(&mut l_cart, "w_in_pos_ptr", &tables.w_in_pos)?;
    write_tbl(&mut l_cart, "w_in_neg_ptr", &tables.w_in_neg)?;
    write_tbl(&mut l_cart, "w_in_scale_ptr", &tables.w_in_scale)?;
    write_tbl(&mut l_cart, "b_in_ptr", &tables.b_in)?;
    write_tbl(&mut l_cart, "w_rec_pos_ptr", &tables.w_rec_pos)?;
    write_tbl(&mut l_cart, "w_rec_neg_ptr", &tables.w_rec_neg)?;
    write_tbl(&mut l_cart, "w_rec_scale_ptr", &tables.w_rec_scale)?;
    write_tbl(&mut l_cart, "g_sd_ptr", &tables.g_sd)?;
    write_tbl(&mut l_cart, "w_out_pos_ptr", &tables.w_out_pos)?;
    write_tbl(&mut l_cart, "w_out_neg_ptr", &tables.w_out_neg)?;
    write_tbl(&mut l_cart, "w_out_scale_ptr", &tables.w_out_scale)?;
    write_tbl(&mut l_cart, "b_out_ptr", &tables.b_out)?;

    // 4. Bit-exact parity verification against Rust Q16 reference before timing!
    let mut rng = Rng::new(777);
    let obs_q16: Vec<i32> = (0..d_in).map(|_| f32_to_q16(rng.uniform(-1.0, 1.0))).collect();
    let (ref_out, ref_ticks) = eval_frozen_q16_reference(&frozen, &obs_q16, Some(max_t));

    w_cart.write_i32_buffer("obs_in", &obs_q16)?;
    let w_ticks = w_cart.call_i32("infer_policy", &[max_t as i32])? as usize;
    let w_out = w_cart.read_i32_buffer("act_out")?;

    let l_obs_off = l_cart.call_i32("obs_in_ptr", &[])? as u32;
    let l_act_off = l_cart.call_i32("act_out_ptr", &[])? as u32;
    l_cart.write_i32_at_offset(l_obs_off, &obs_q16)?;
    let l_ticks = l_cart.call_i32("infer_policy", &[max_t as i32])? as usize;
    let l_out = l_cart.read_i32_at_offset(l_act_off, d_out)?;

    let bit_exact = w_ticks == ref_ticks && l_ticks == ref_ticks && w_out == ref_out && l_out == ref_out;
    if !bit_exact {
        return Err(format!(
            "bit-exact mismatch on Policy H={h}: ref={ref_out:?}, wrelac={w_out:?}, rustc={l_out:?}"
        ));
    }

    // 5. Warmup + 5-trial median timing
    let iters = if h <= 128 { 1500 } else { 400 };
    let _ = w_cart.bench_i32_1("infer_policy", max_t as i32, 100)?;
    let _ = l_cart.bench_i32_1("infer_policy", max_t as i32, 100)?;

    let mut w_ns = [0u128; 5];
    let mut l_ns = [0u128; 5];
    for k in 0..5 {
        w_ns[k] = w_cart.bench_i32_1("infer_policy", max_t as i32, iters)?.1;
        l_ns[k] = l_cart.bench_i32_1("infer_policy", max_t as i32, iters)?.1;
    }
    let w_us = median_us(&mut w_ns, iters);
    let l_us = median_us(&mut l_ns, iters);

    Ok(LlvmCompareRow {
        workload: format!("SIMD128 Policy H={h} (4t, 0-mul ternary)"),
        bit_exact,
        wrelac_compile_ms,
        llvm_compile_ms,
        wrelac_bytes: w_compiled.wasm_bytes.len(),
        llvm_bytes: llvm_bytes.len(),
        wrelac_us_per_call: w_us,
        llvm_us_per_call: l_us,
        wrelac_over_llvm_ratio: w_us / l_us.max(1e-9),
    })
}

fn bench_physics_rollout(engine: &WrelaEngine) -> Result<LlvmCompareRow, String> {
    let params = InnerSimParams {
        gravity_y: -642908,
        wind_x: 98304,
        restitution_q16: 49152,
        drag_q16: 65208,
        goal_x: 65536,
        goal_z: 360448,
        goal_radius: 45875,
        barrier_x0: -98304,
        barrier_x1: -32768,
        barrier_y1: 78643,
        barrier_z0: 196608,
        ..InnerSimParams::default()
    };
    let wrela_src = generate_inner_sim_wrela(&params);
    let mut vfs = HashMap::new();
    vfs.insert("std/math.Wrela".to_string(), STD_MATH_WRELA.to_string());

    let tw0 = Instant::now();
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let w_compiled = compile_in_memory("inner_phys.Wrela", &wrela_src, &vfs, &opts)?;
    let wrelac_compile_ms = tw0.elapsed().as_secs_f64() * 1000.0;

    let rs_phys = r#"#![no_std]
#![allow(static_mut_refs)]
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! { loop {} }

const ONE: i32 = 65536;
const ROOM_HALF_X: i32 = 262144;
const ROOM_MAX_Y: i32 = 262144;
const ROOM_MAX_Z: i32 = 524288;
const BALL_R: i32 = 16384;
const GRAV_Y: i32 = -642908;
const WIND_X: i32 = 98304;
const REST_Q16: i32 = 49152;
const DRAG_Q16: i32 = 65208;
const GOAL_X: i32 = 65536;
const GOAL_Z: i32 = 360448;
const BX0: i32 = -98304;
const BX1: i32 = -32768;
const BY1: i32 = 78643;
const BZ0: i32 = 196608;

static mut SIM_BALL: [i32; 8] = [0; 8];
static mut SIM_TRACE: [i32; 96] = [0; 96];

#[inline(always)]
fn q16_mul(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

#[inline(always)]
fn isqrt64_exact(n_in: i64) -> i64 {
    if (n_in as u64) <= 1 { return n_in; }
    let lz = (n_in as u64).leading_zeros() as i64;
    let shift = (63 - lz) & (-2);
    let mut n = n_in as u64;
    let mut x = 0u64;
    let mut bit = 1u64 << shift;
    while bit != 0 {
        let xb = x + bit;
        if n >= xb {
            n -= xb;
            x = (x >> 1) + bit;
        } else {
            x >>= 1;
        }
        bit >>= 2;
    }
    x as i64
}

#[inline(always)]
fn sin_c1_q14(ph: i32) -> i32 {
    let p = ph & 65535;
    let u = p & 32767;
    let val = (u * (32768 - u)) >> 14;
    if (p & 32768) != 0 { -val } else { val }
}

#[inline(always)]
fn cos_c1_q14(bam: i32) -> i32 { sin_c1_q14(bam + 16384) }

#[no_mangle]
pub extern "C" fn sim_rollout_shot(yaw_bam: i32, pitch_bam: i32, speed_q16: i32, steps: i32) -> i32 {
    unsafe {
        let sy = sin_c1_q14(yaw_bam) << 2;
        let cy = cos_c1_q14(yaw_bam) << 2;
        let sp = sin_c1_q14(pitch_bam) << 2;
        let cp = cos_c1_q14(pitch_bam) << 2;
        let horiz = q16_mul(speed_q16, cp);
        SIM_BALL[0] = 0;
        SIM_BALL[1] = 65536;
        SIM_BALL[2] = 65536;
        SIM_BALL[3] = q16_mul(horiz, sy);
        SIM_BALL[4] = q16_mul(speed_q16, sp);
        SIM_BALL[5] = q16_mul(horiz, cy);
        SIM_BALL[6] = 0;
        SIM_BALL[7] = 1048576;

        for t in 0..steps {
            let mut x = SIM_BALL[0];
            let mut y = SIM_BALL[1];
            let mut z = SIM_BALL[2];
            let mut vx = SIM_BALL[3];
            let mut vy = SIM_BALL[4];
            let mut vz = SIM_BALL[5];
            let mut bounces = SIM_BALL[6];

            vx = q16_mul(vx + (WIND_X >> 5), DRAG_Q16);
            vy = q16_mul(vy + (GRAV_Y >> 5), DRAG_Q16);
            vz = q16_mul(vz, DRAG_Q16);

            x += vx >> 5;
            y += vy >> 5;
            z += vz >> 5;

            if y < BALL_R {
                y = BALL_R;
                if vy < -4096 {
                    vy = -q16_mul(vy, REST_Q16);
                    bounces += 1;
                } else {
                    vy = 0;
                    vx = q16_mul(vx, 63570);
                    vz = q16_mul(vz, 63570);
                }
            }
            let max_y = ROOM_MAX_Y - BALL_R;
            if y > max_y { y = max_y; if vy > 0 { vy = -q16_mul(vy, REST_Q16); bounces += 1; } }
            let max_x = ROOM_HALF_X - BALL_R;
            if x < -max_x { x = -max_x; if vx < 0 { vx = -q16_mul(vx, REST_Q16); bounces += 1; } }
            if x > max_x { x = max_x; if vx > 0 { vx = -q16_mul(vx, REST_Q16); bounces += 1; } }
            let max_z = ROOM_MAX_Z - BALL_R;
            if z < BALL_R { z = BALL_R; if vz < 0 { vz = -q16_mul(vz, REST_Q16); bounces += 1; } }
            if z > max_z { z = max_z; if vz > 0 { vz = -q16_mul(vz, REST_Q16); bounces += 1; } }

            if BY1 > 0 && BX1 > BX0 {
                let ex0 = BX0 - BALL_R;
                let ex1 = BX1 + BALL_R;
                let ey1 = BY1 + BALL_R;
                let ez0 = BZ0 - BALL_R;
                let ez1 = BZ0 + 26214 + BALL_R;
                if x > ex0 && x < ex1 && y < ey1 && z > ez0 && z < ez1 {
                    let px0 = x - ex0;
                    let px1 = ex1 - x;
                    let pz0 = z - ez0;
                    let pz1 = ez1 - z;
                    let py1 = ey1 - y;
                    let min_x = if px0 < px1 { px0 } else { px1 };
                    let min_z = if pz0 < pz1 { pz0 } else { pz1 };
                    if min_z <= min_x && min_z <= py1 {
                        if pz0 < pz1 { z = ez0; if vz > 0 { vz = -q16_mul(vz, REST_Q16); bounces += 1; } }
                        else { z = ez1; if vz < 0 { vz = -q16_mul(vz, REST_Q16); bounces += 1; } }
                    } else if min_x <= py1 {
                        if px0 < px1 { x = ex0; if vx > 0 { vx = -q16_mul(vx, REST_Q16); bounces += 1; } }
                        else { x = ex1; if vx < 0 { vx = -q16_mul(vx, REST_Q16); bounces += 1; } }
                    } else {
                        y = ey1;
                        if vy < 0 { vy = -q16_mul(vy, REST_Q16); bounces += 1; }
                    }
                }
            }

            SIM_BALL[0] = x; SIM_BALL[1] = y; SIM_BALL[2] = z;
            SIM_BALL[3] = vx; SIM_BALL[4] = vy; SIM_BALL[5] = vz;
            SIM_BALL[6] = bounces;

            if y <= (BALL_R + 16384) {
                let dx = (x - GOAL_X) as i64;
                let dz = (z - GOAL_Z) as i64;
                let d = isqrt64_exact(dx * dx + dz * dz) as i32;
                if d < SIM_BALL[7] { SIM_BALL[7] = d; }
            }
            if t < 32 {
                let o = (t as usize) * 3;
                SIM_TRACE[o] = x;
                SIM_TRACE[o + 1] = y;
                SIM_TRACE[o + 2] = z;
            }
        }
        SIM_BALL[7]
    }
}
"#;
    let (llvm_bytes, llvm_compile_ms) = compile_rust_to_wasm("inner_phys", rs_phys)?;

    let mut w_cart = engine.load_compiled_unmetered(&w_compiled)?;
    let mut l_cart = engine.load_raw_wasm_unmetered(&llvm_bytes)?;

    let args = (1200i32, 3600i32, 393216i32, 56i32);
    let w_ret = w_cart.call_i32("sim_rollout_shot", &[args.0, args.1, args.2, args.3])?;
    let l_ret = l_cart.call_i32("sim_rollout_shot", &[args.0, args.1, args.2, args.3])?;
    let bit_exact = w_ret == l_ret;
    if !bit_exact {
        return Err(format!("inner physics rollout mismatch: wrelac={w_ret} vs rustc={l_ret}"));
    }

    let iters = 20_000;
    let _ = w_cart.bench_i32_4("sim_rollout_shot", args, 1000)?;
    let _ = l_cart.bench_i32_4("sim_rollout_shot", args, 1000)?;

    let mut w_ns = [0u128; 5];
    let mut l_ns = [0u128; 5];
    for k in 0..5 {
        w_ns[k] = w_cart.bench_i32_4("sim_rollout_shot", args, iters)?.1;
        l_ns[k] = l_cart.bench_i32_4("sim_rollout_shot", args, iters)?.1;
    }
    let w_us = median_us(&mut w_ns, iters);
    let l_us = median_us(&mut l_ns, iters);

    Ok(LlvmCompareRow {
        workload: "Inner 3D Physics Rollout (56 ticks, Q16)".into(),
        bit_exact,
        wrelac_compile_ms,
        llvm_compile_ms,
        wrelac_bytes: w_compiled.wasm_bytes.len(),
        llvm_bytes: llvm_bytes.len(),
        wrelac_us_per_call: w_us,
        llvm_us_per_call: l_us,
        wrelac_over_llvm_ratio: w_us / l_us.max(1e-9),
    })
}

fn bench_trilerp_batch(engine: &WrelaEngine) -> Result<LlvmCompareRow, String> {
    let wrela_src = r#"
inline fn trilerp_3d(
    c000: i32, c100: i32, c010: i32, c110: i32,
    c001: i32, c101: i32, c011: i32, c111: i32,
    fx: i32, fy: i32, fz: i32
) -> i32 {
    let x00: i32 = (c000 * (256 - fx) + c100 * fx) >> 8;
    let x10: i32 = (c010 * (256 - fx) + c110 * fx) >> 8;
    let x01: i32 = (c001 * (256 - fx) + c101 * fx) >> 8;
    let x11: i32 = (c011 * (256 - fx) + c111 * fx) >> 8;
    let y0: i32 = (x00 * (256 - fy) + x10 * fy) >> 8;
    let y1: i32 = (x01 * (256 - fy) + x11 * fy) >> 8;
    (y0 * (256 - fz) + y1 * fz) >> 8
}

export fn bench_trilerp(n: i32) -> i32 {
    let mut acc: i32 = 12345;
    let mut i: i32 = 0;
    while i < n {
        let fx: i32 = (i + acc) & 255;
        let fy: i32 = ((i >> 2) ^ acc) & 255;
        let fz: i32 = ((i >> 4) + acc) & 255;
        acc = acc ^ trilerp_3d(
            100 + fx, 400 + fy, 250 + fz, 900 - fx,
            150 + fy, 600 - fz, 350 + fx, 850 + fy,
            fx, fy, fz
        );
        i += 1;
    }
    acc
}
"#;
    let rs_src = r#"#![no_std]
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! { loop {} }

#[inline(always)]
fn trilerp_3d(
    c000: i32, c100: i32, c010: i32, c110: i32,
    c001: i32, c101: i32, c011: i32, c111: i32,
    fx: i32, fy: i32, fz: i32,
) -> i32 {
    let x00 = (c000.wrapping_mul(256 - fx).wrapping_add(c100.wrapping_mul(fx))) >> 8;
    let x10 = (c010.wrapping_mul(256 - fx).wrapping_add(c110.wrapping_mul(fx))) >> 8;
    let x01 = (c001.wrapping_mul(256 - fx).wrapping_add(c101.wrapping_mul(fx))) >> 8;
    let x11 = (c011.wrapping_mul(256 - fx).wrapping_add(c111.wrapping_mul(fx))) >> 8;
    let y0 = (x00.wrapping_mul(256 - fy).wrapping_add(x10.wrapping_mul(fy))) >> 8;
    let y1 = (x01.wrapping_mul(256 - fy).wrapping_add(x11.wrapping_mul(fy))) >> 8;
    (y0.wrapping_mul(256 - fz).wrapping_add(y1.wrapping_mul(fz))) >> 8
}

#[no_mangle]
pub extern "C" fn bench_trilerp(n: i32) -> i32 {
    let mut acc: i32 = 12345;
    let mut i: i32 = 0;
    while i < n {
        let fx = (i.wrapping_add(acc)) & 255;
        let fy = ((i >> 2) ^ acc) & 255;
        let fz = ((i >> 4).wrapping_add(acc)) & 255;
        acc ^= trilerp_3d(
            100 + fx, 400 + fy, 250 + fz, 900 - fx,
            150 + fy, 600 - fz, 350 + fx, 850 + fy,
            fx, fy, fz,
        );
        i += 1;
    }
    acc
}
"#;

    let tw0 = Instant::now();
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let w_compiled = compile_in_memory("trilerp.Wrela", wrela_src, &HashMap::new(), &opts)?;
    let wrelac_compile_ms = tw0.elapsed().as_secs_f64() * 1000.0;

    let (llvm_bytes, llvm_compile_ms) = compile_rust_to_wasm("trilerp", rs_src)?;

    let mut w_cart = engine.load_compiled_unmetered(&w_compiled)?;
    let mut l_cart = engine.load_raw_wasm_unmetered(&llvm_bytes)?;

    let n = 65_536i32;
    let w_ret = w_cart.call_i32("bench_trilerp", &[n])?;
    let l_ret = l_cart.call_i32("bench_trilerp", &[n])?;
    let bit_exact = w_ret == l_ret;
    if !bit_exact {
        return Err(format!("trilerp_3d checksum mismatch: wrelac={w_ret} vs rustc={l_ret}"));
    }

    let iters = 200;
    let _ = w_cart.bench_i32_1("bench_trilerp", n, 20)?;
    let _ = l_cart.bench_i32_1("bench_trilerp", n, 20)?;

    let mut w_ns = [0u128; 5];
    let mut l_ns = [0u128; 5];
    for k in 0..5 {
        w_ns[k] = w_cart.bench_i32_1("bench_trilerp", n, iters)?.1;
        l_ns[k] = l_cart.bench_i32_1("bench_trilerp", n, iters)?.1;
    }
    let w_us = median_us(&mut w_ns, iters);
    let l_us = median_us(&mut l_ns, iters);

    Ok(LlvmCompareRow {
        workload: "trilerp_3d x 65536 (egg 14->7 mul vs LLVM)".into(),
        bit_exact,
        wrelac_compile_ms,
        llvm_compile_ms,
        wrelac_bytes: w_compiled.wasm_bytes.len(),
        llvm_bytes: llvm_bytes.len(),
        wrelac_us_per_call: w_us,
        llvm_us_per_call: l_us,
        wrelac_over_llvm_ratio: w_us / l_us.max(1e-9),
    })
}

/// Run the full head-to-head `wrelac` vs. `rustc`/LLVM WASM speed & size benchmark.
pub fn run_llvm_head_to_head() -> Result<LlvmBenchReport, String> {
    let rustc_version = Command::new("rustc")
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".into());

    let engine = WrelaEngine::new_unmetered()?;
    let mut rows = Vec::new();
    rows.push(bench_policy_width(&engine, 128)?);
    rows.push(bench_policy_width(&engine, 256)?);
    rows.push(bench_physics_rollout(&engine)?);
    rows.push(bench_trilerp_batch(&engine)?);

    Ok(LlvmBenchReport {
        rustc_version,
        rows,
    })
}
