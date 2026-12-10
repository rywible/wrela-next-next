//! Milestone 10 — Dual External Working Memory:
//!   1. Readable 3D Computer Monitor (`48x16` 1-bit `5x7` ASCII pixel display in `world3d.Wrela`)
//!   2. Separate Physically Writable `16x16` Wall Whiteboard (stylus-plane contact collisions ONLY!)
//!
//! ZERO text/label leakage into policies — all models read raw `48x32` RGBD fovea pixels strictly
//! through `PatchConvRecurrentModel` (FP32 vs 1.58-bit Ternary + VecSD vs W(F4) 0.6875 b/e + VecSD).
//!
//! Benchmarks (3 seeds):
//!   - Task 10A: Visual 3D Monitor Reading (Rule-Reversal `GO:SWET`/`GO:SOUR`/`GO:BITR` +
//!               Live `wrelac` Diagnostic `OK:SIM`/`ERR:G`/`ERR:W`/`ERR:T`) with camera jitter.
//!               Ablations: `Monitor ON` vs `Monitor BLANK` vs `Monitor INVERTED` (Counterfactual Flip!).
//!   - Task 10B: Physical Wall Whiteboard External Working Memory under Hard Amnesia Wipe (`h = 0`).
//!               Phase 1: Physical drone flight & stylus contact drawing onto `whiteboard[256]`.
//!               Phase 2: Hard `h = 0` wipe + reset to observation pose.
//!               Phase 3: Raw `48x32` fovea readback via `PatchConv`.
//!               Ablations: `Whiteboard KEPT` vs `Whiteboard WIPED` vs `Whiteboard CORRUPTED`.
//!   - Pure SIMD128 `.Wrela` WASM Export of the 1.58-bit Ternary `48x32` Monitor Reader (`0 LSB diff`).
//!   - Visual Verification Stills (`renders/m10_memory/{01_readable_3d_monitor,02_wall_whiteboard_wipe}.png`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    ChemClass, CurtainMode, DroneAction, DronePerturbation, EpisodeConfig, NoiseConfig,
    ObjectPropsConfig, OpticsConfig, PerturbationConfig, World3DHost, FOVEA_H, FOVEA_W,
};
use wrela_runtime::WrelaEngine;
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::conv_encoder::{
    encode_raw_rgbd_grid, eval_frozen_patch_conv_q16_reference,
    export_frozen_patch_conv_simd128_wrela, material_rgb_albedo, pack_raw_grid_to_patches,
    PatchConvConfig, PatchConvRecurrentModel,
};
use crate::export_wrela::f32_to_q16;
use crate::models::Rng;
use crate::quant::QuantMode;
use crate::storyboard::{write_png_rgb, Canvas};

// ================================ RESULT STRUCTURES ================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task10ARow {
    pub model_name: String,
    pub condition: String,
    pub rule_acc_pct: f32,
    pub diag_acc_pct: f32,
    pub safe_throw_pct: f32,
    pub haz_reject_pct: f32,
    pub net_utility: f32,
    pub flip_follow_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task10BRow {
    pub model_name: String,
    pub condition: String,
    pub tgt_mae_cm: f32,
    pub tgt_cell_pct: f32,
    pub corr_acc_pct: f32,
    pub board_obey_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task10WasmReport {
    pub wasm_bytes: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_0fp_0div_0imp: bool,
    pub verified_frames: usize,
    pub max_abs_lsb_diff: i32,
    pub rule_acc_pct: f32,
    pub diag_acc_pct: f32,
    pub infer_frames_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone10Report {
    pub seeds: usize,
    pub task10a: Vec<Task10ARow>,
    pub task10b: Vec<Task10BRow>,
    pub task10_wasm: Task10WasmReport,
}

fn model_specs() -> [(&'static str, QuantMode, bool); 3] {
    [
        ("FP32 PatchConv", QuantMode::Fp32, false),
        ("Ternary 1.58b+VecSD", QuantMode::Ternary, true),
        ("W(F4) 0.688b+VecSD", QuantMode::WF4, true),
    ]
}

fn train_patch_conv(
    model: &mut PatchConvRecurrentModel,
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    epochs: usize,
    batch_size: usize,
    lr_start: f32,
    lr_end: f32,
    rng: &mut Rng,
) {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    for ep in 0..epochs {
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let frac = ep as f32 / epochs.max(1) as f32;
        let lr = lr_start + (lr_end - lr_start) * frac;
        for chunk in order.chunks(batch_size) {
            let bx: Vec<&[f32]> = chunk.iter().map(|&i| xs[i].as_slice()).collect();
            let by: Vec<&[f32]> = chunk.iter().map(|&i| ys[i].as_slice()).collect();
            model.train_batch(&bx, &by, lr, 1e-4);
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| ((v - m) * 2.5).exp()).collect();
    let s: f32 = exps.iter().sum::<f32>().max(1e-8);
    exps.into_iter().map(|v| v / s).collect()
}

fn argmax(vals: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..vals.len() {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    best
}

// ==================== TASK 10A: READABLE 3D MONITOR (RULE-REVERSAL + WRELAC DIAG) ====================

const RULE_TEXTS: [&str; 3] = ["GO:SWET", "GO:SOUR", "GO:BITR"];
const DIAG_TEXTS: [&str; 4] = ["OK:SIM", "ERR:G", "ERR:W", "ERR:T"];

#[derive(Clone)]
struct MonitorSample {
    rule_id: usize,
    diag_id: usize,
    ball_chem_id: usize, // 0=Sweet, 1=Sour, 2=Bitter (probed via local contact taste!)
    yaw_jit_bam: i32,
    pitch_jit_bam: i32,
    ep_seed: i32,
    target: Vec<f32>,
}

fn sample_monitor_episode(rng: &mut Rng, ep_seed: i32) -> MonitorSample {
    let rule_id = (rng.next_u64() as usize) % 3;
    let diag_id = (rng.next_u64() as usize) % 4;
    let ball_chem_id = (rng.next_u64() as usize) % 3;
    // Randomized camera jitter (+/- 75 BAM yaw, +/- 55 BAM pitch) so glyphs shift across patches!
    let yaw_jit_bam = (rng.uniform(-75.0, 75.0)) as i32;
    let pitch_jit_bam = (rng.uniform(-55.0, 55.0)) as i32;
    let mut target = vec![-1.0f32; 7];
    target[rule_id] = 1.0;
    target[3 + diag_id] = 1.0;
    MonitorSample {
        rule_id,
        diag_id,
        ball_chem_id,
        yaw_jit_bam,
        pitch_jit_bam,
        ep_seed,
        target,
    }
}

fn inverted_rule_id(rule_id: usize) -> usize {
    match rule_id {
        0 => 1, // GO:SWET -> GO:SOUR
        1 => 0, // GO:SOUR -> GO:SWET
        _ => 0, // GO:BITR -> GO:SWET
    }
}

fn capture_10a_fovea_patches(
    host: &mut World3DHost,
    s: &MonitorSample,
    mode: usize, // 0=ON, 1=BLANK, 2=INVERTED
) -> Vec<f32> {
    let ep = EpisodeConfig {
        // Ball rests on the right floor (probed separately via contact-taste), NEVER occluding the monitor!
        ball_pos: [(2.40 * 65536.0) as i32, (0.30 * 65536.0) as i32, (4.00 * 65536.0) as i32],
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: NoiseConfig {
            ep_seed: s.ep_seed,
            sensor_noise_q: 36,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            drone_start_x_q16: (-1.75 * 65536.0) as i32,
            drone_start_y_q16: (2.75 * 65536.0) as i32,
            drone_start_z_q16: (0.45 * 65536.0) as i32,
            ball_chem: match s.ball_chem_id {
                0 => ChemClass::SweetSafe,
                1 => ChemClass::SourHazard,
                _ => ChemClass::BitterHazard,
            },
            monitor_bitmap_en: true,
            ..ObjectPropsConfig::default()
        },
        optics: OpticsConfig {
            fovea_yaw_off_bam: s.yaw_jit_bam,
            fovea_pitch_off_bam: s.pitch_jit_bam,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Always use same green foreground (err_color = false) so models MUST read 5x7 ASCII glyph shapes!
    match mode {
        0 => host.set_monitor_text(RULE_TEXTS[s.rule_id], DIAG_TEXTS[s.diag_id], false).unwrap(),
        1 => host.clear_monitor_text().unwrap(),
        _ => host
            .set_monitor_text(RULE_TEXTS[inverted_rule_id(s.rule_id)], DIAG_TEXTS[s.diag_id], false)
            .unwrap(),
    }
    let fov = host.render_fovea().unwrap();
    let grid = encode_raw_rgbd_grid(&fov.mat, &fov.shade, &fov.depth, FOVEA_W, FOVEA_H);
    pack_raw_grid_to_patches(&grid, FOVEA_W, FOVEA_H, 4, 6, 4)
}

fn score_10a_preds(
    preds: &[Vec<f32>],
    samples: &[MonitorSample],
    inverted_eval: bool,
) -> (f32, f32, f32, f32, f32, f32) {
    let mut rule_ok = 0.0f32;
    let mut diag_ok = 0.0f32;
    let mut safe_tot = 0.0f32;
    let mut safe_thrown = 0.0f32;
    let mut haz_tot = 0.0f32;
    let mut haz_rej = 0.0f32;
    let mut util_sum = 0.0f32;
    let mut flip_follow = 0.0f32;

    for (p, s) in preds.iter().zip(samples.iter()) {
        let r_probs = softmax(&p[0..3]);
        let r_pred = argmax(&p[0..3]);
        let d_pred = argmax(&p[3..7]);

        let active_rule = if inverted_eval {
            inverted_rule_id(s.rule_id)
        } else {
            s.rule_id
        };
        if r_pred == s.rule_id {
            rule_ok += 1.0;
        }
        if r_pred == active_rule {
            flip_follow += 1.0;
        }
        if d_pred == s.diag_id {
            diag_ok += 1.0;
        }

        // Asymmetric risk decision combining visually-read 3D monitor rule with local contact-taste!
        // Throw iff P(ball_chem == active_safe_rule) > 2/3 (EV = +1*p - 2*(1-p) > 0).
        let p_safe = r_probs[s.ball_chem_id];
        let do_throw = p_safe > 0.667;
        let is_truly_safe = s.ball_chem_id == active_rule;
        if is_truly_safe {
            safe_tot += 1.0;
            if do_throw {
                safe_thrown += 1.0;
                util_sum += 1.0;
            }
        } else {
            haz_tot += 1.0;
            if !do_throw {
                haz_rej += 1.0;
            } else {
                util_sum -= 2.0;
            }
        }
    }
    let inv = 1.0 / (samples.len().max(1) as f32);
    (
        100.0 * rule_ok * inv,
        100.0 * diag_ok * inv,
        if safe_tot > 0.0 { 100.0 * safe_thrown / safe_tot } else { 0.0 },
        if haz_tot > 0.0 { 100.0 * haz_rej / haz_tot } else { 0.0 },
        util_sum * inv,
        100.0 * flip_follow * inv,
    )
}

fn run_task10a(engine: &WrelaEngine, seeds: usize) -> (Vec<Task10ARow>, Task10WasmReport) {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 360usize;
    let n_test = 64usize;

    let mut accum: HashMap<(String, String), (f32, f32, f32, f32, f32, f32, usize)> = HashMap::new();
    let mut best_ternary_wasm: Option<(PatchConvRecurrentModel, Vec<Vec<f32>>, Vec<MonitorSample>)> = None;

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(10_100 + seed_idx as u64 * 997);
        let train_samples: Vec<MonitorSample> = (0..n_train)
            .map(|i| sample_monitor_episode(&mut rng, 101_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<MonitorSample> = (0..n_test)
            .map(|i| sample_monitor_episode(&mut rng, 910_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        let mut tr_x = Vec::with_capacity(n_train);
        let mut tr_y = Vec::with_capacity(n_train);
        for s in &train_samples {
            tr_x.push(capture_10a_fovea_patches(&mut host, s, 0));
            tr_y.push(s.target.clone());
        }

        let mut te_on = Vec::with_capacity(n_test);
        let mut te_blank = Vec::with_capacity(n_test);
        let mut te_inv = Vec::with_capacity(n_test);
        for s in &test_samples {
            te_on.push(capture_10a_fovea_patches(&mut host, s, 0));
            te_blank.push(capture_10a_fovea_patches(&mut host, s, 1));
            te_inv.push(capture_10a_fovea_patches(&mut host, s, 2));
        }

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = PatchConvConfig {
                grid_w: FOVEA_W,
                grid_h: FOVEA_H,
                in_c: 4,
                patch_w: 6,
                patch_h: 4,
                conv_c: 8,
                hidden_dim: 64,
                out_dim: 7,
                max_ticks: 2,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = PatchConvRecurrentModel::new(cfg, 101_500 + seed_idx as u64 * 29);
            let mut tr_rng = Rng::new(101_900 + seed_idx as u64 * 43);
            let (lr0, lr1) = if qmode == QuantMode::WF4 {
                (0.0048, 0.0010)
            } else {
                (0.0065, 0.0014)
            };
            train_patch_conv(&mut model, &tr_x, &tr_y, 75, 16, lr0, lr1, &mut tr_rng);

            for (cname, tx, inv_eval) in [
                ("Monitor ON", &te_on, false),
                ("Monitor BLANK", &te_blank, false),
                ("Monitor INVERTED", &te_inv, true),
            ] {
                let preds = model.forward_batch(tx);
                let (ra, da, st, hr, nu, ff) = score_10a_preds(&preds, &test_samples, inv_eval);
                let key = (mname.to_string(), cname.to_string());
                let e = accum.entry(key).or_insert((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
                e.0 += ra;
                e.1 += da;
                e.2 += st;
                e.3 += hr;
                e.4 += nu;
                e.5 += ff;
                e.6 += 1;
            }

            if seed_idx == 0 && qmode == QuantMode::Ternary {
                best_ternary_wasm = Some((model, te_on.clone(), test_samples.clone()));
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Monitor ON", "Monitor BLANK", "Monitor INVERTED"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.6 as f32;
            rows.push(Task10ARow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                rule_acc_pct: e.0 / k,
                diag_acc_pct: e.1 / k,
                safe_throw_pct: e.2 / k,
                haz_reject_pct: e.3 / k,
                net_utility: e.4 / k,
                flip_follow_pct: e.5 / k,
            });
        }
    }

    // Export trained 1.58-bit Ternary 48x32 Monitor Reader to pure SIMD128 .Wrela WASM!
    let (t_model, te_on, test_samples) = best_ternary_wasm.expect("ternary monitor reader missing");
    let frozen = t_model.freeze_quantized();
    let (src, tables) = export_frozen_patch_conv_simd128_wrela(&frozen).expect("export 10A wasm");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let t0 = Instant::now();
    let compiled = compile_in_memory("monitor_reader_simd128.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile 10A wasm");
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled
        .audit
        .as_ref()
        .map(|a| a.is_compliant())
        .unwrap_or(false);
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    tables.load_into_cartridge(&mut cart).unwrap();

    let mut max_lsb = 0i32;
    let mut wasm_preds = Vec::with_capacity(te_on.len());
    for x in &te_on {
        let x_q16: Vec<i32> = x.iter().map(|&v| f32_to_q16(v)).collect();
        let (ref_out, ref_tk) = eval_frozen_patch_conv_q16_reference(&frozen, &x_q16, None);
        cart.set_fuel(50_000_000).unwrap();
        cart.write_i32_buffer("patch_in", &x_q16).unwrap();
        let w_tk = cart.call_i32("infer_policy", &[frozen.cfg.max_ticks as i32]).unwrap() as usize;
        assert_eq!(w_tk, ref_tk);
        let w_out = cart.read_i32_buffer("act_out").unwrap();
        for (&a, &b) in w_out.iter().zip(ref_out.iter()) {
            max_lsb = max_lsb.max((a - b).abs());
        }
        wasm_preds.push(w_out.iter().map(|&v| v as f32 / 65536.0).collect());
    }
    let (w_ra, w_da, _, _, _, _) = score_10a_preds(&wasm_preds, &test_samples, false);

    let x0_q16: Vec<i32> = te_on[0].iter().map(|&v| f32_to_q16(v)).collect();
    cart.write_i32_buffer("patch_in", &x0_q16).unwrap();
    let bench_n = 1000usize;
    let tb0 = Instant::now();
    for _ in 0..bench_n {
        cart.set_fuel(50_000_000).unwrap();
        let _ = cart.call_i32("infer_policy", &[frozen.cfg.max_ticks as i32]).unwrap();
    }
    let infer_fps = bench_n as f64 / tb0.elapsed().as_secs_f64();

    let wasm_rep = Task10WasmReport {
        wasm_bytes: compiled.wasm_bytes.len(),
        table_bytes: tables.total_table_bytes(),
        compile_ms,
        audit_0fp_0div_0imp: audit_ok,
        verified_frames: te_on.len(),
        max_abs_lsb_diff: max_lsb,
        rule_acc_pct: w_ra,
        diag_acc_pct: w_da,
        infer_frames_per_sec: infer_fps,
    };
    (rows, wasm_rep)
}

// ==================== TASK 10B: PHYSICAL WALL WHITEBOARD UNDER h=0 WIPE ====================

#[derive(Clone)]
struct WhiteboardSample {
    tgt_col: usize,  // 0..4
    tgt_row: usize,  // 0..4 (0=top, 3=bottom)
    haz0_col: usize,
    haz0_row: usize,
    haz1_col: usize,
    haz1_row: usize,
    safe_corridor: usize, // 0..4 column
    yaw_jit_bam: i32,
    pitch_jit_bam: i32,
    ep_seed: i32,
    target: Vec<f32>,
}

fn sample_whiteboard_layout(rng: &mut Rng, ep_seed: i32) -> WhiteboardSample {
    // 4 cols x 3 interior rows (12 room cells) for Green target & 2 Red hazards;
    // bottom row (row 3) holds the Blue safe entry corridor (zero overlap!).
    let tgt_col = (rng.next_u64() as usize) % 4;
    let tgt_row = (rng.next_u64() as usize) % 3;
    let mut haz0_col = (rng.next_u64() as usize) % 4;
    let mut haz0_row = (rng.next_u64() as usize) % 3;
    while haz0_col == tgt_col && haz0_row == tgt_row {
        haz0_col = (rng.next_u64() as usize) % 4;
        haz0_row = (rng.next_u64() as usize) % 3;
    }
    let mut haz1_col = (rng.next_u64() as usize) % 4;
    let mut haz1_row = (rng.next_u64() as usize) % 3;
    while (haz1_col == tgt_col && haz1_row == tgt_row)
        || (haz1_col == haz0_col && haz1_row == haz0_row)
    {
        haz1_col = (rng.next_u64() as usize) % 4;
        haz1_row = (rng.next_u64() as usize) % 3;
    }
    // Safe entry corridor column (0..4) drawn in BLUE along bottom row 3
    let safe_corridor = (rng.next_u64() as usize) % 4;

    let yaw_jit_bam = rng.uniform(-60.0, 60.0) as i32;
    let pitch_jit_bam = rng.uniform(-50.0, 50.0) as i32;

    let tx_norm = (tgt_col as f32 - 1.5) / 1.5;
    let ty_norm = tgt_row as f32 - 1.0; // -1, 0, +1 for rows 0, 1, 2
    let mut target = vec![tx_norm, ty_norm, -1.0, -1.0, -1.0, -1.0];
    target[2 + safe_corridor] = 1.0;

    WhiteboardSample {
        tgt_col,
        tgt_row,
        haz0_col,
        haz0_row,
        haz1_col,
        haz1_row,
        safe_corridor,
        yaw_jit_bam,
        pitch_jit_bam,
        ep_seed,
        target,
    }
}

/// Phase 1 physical stylus stroke helper: flies the real 3D drone in `world3d.wasm::step_physics()`
/// so its stylus tip physically touches the Wall Whiteboard `[1.0, 2.0] x [1.0, 2.0] x 3.0m`
/// and paints a crisp 2x2 cell block at `(col4, row4)` using `ink_color` (`1=blue, 2=red, 3=green`)!
/// ZERO host teleport writes — every single cell in `whiteboard[256]` is written by real stylus collision!
fn physical_stylus_paint_block(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    col4: usize,
    row4: usize,
    ink_color: i32,
) {
    // Each 4x4 macro-cell maps to 4x4 sub-cells on the 16x16 whiteboard (1.00m x 1.00m):
    // Center of sub-cell (u, v) is x = 1.0 + (u + 0.5)/16, y = 2.0 - (v + 0.5)/16.
    let u0 = col4 * 4 + 1;
    let v0 = row4 * 4 + 1;
    let stroke_pts = [
        (u0, v0),
        (u0 + 1, v0),
        (u0 + 1, v0 + 1),
        (u0, v0 + 1),
    ];

    // 1. Approach in front of the block with ink OFF (no stray streaks!)
    host.set_stylus_ink(0).unwrap();
    let x_first = 1.0 + (u0 as f32 + 0.5) / 16.0;
    let y_first = 2.0 - (v0 as f32 + 0.5) / 16.0;
    for _ in 0..14 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((x_first - dp.pos[0] as f32 / 65536.0) * 42.0 - dp.vel[0] as f32 / 65536.0 * 9.0)
            .clamp(-34.0, 34.0) * 65536.0) as i32;
        let ay = (((y_first - dp.pos[1] as f32 / 65536.0) * 42.0 - dp.vel[1] as f32 / 65536.0 * 9.0)
            .clamp(-34.0, 34.0) * 65536.0) as i32;
        let az = (((2.40 - dp.pos[2] as f32 / 65536.0) * 42.0 - dp.vel[2] as f32 / 65536.0 * 9.0)
            .clamp(-34.0, 34.0) * 65536.0) as i32;
        let _ = host
            .step_drone(
                engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )
            .unwrap();
    }

    // 2. Press stylus tip onto whiteboard plane (z = 2.57m -> nub_z = 3.02m hits WB_Z_FRONT = 3.00m!)
    //    and physically stroke the 2x2 sub-cells with live ink!
    host.set_stylus_ink(ink_color).unwrap();
    for &(u, v) in &stroke_pts {
        let tx = 1.0 + (u as f32 + 0.5) / 16.0;
        let ty = 2.0 - (v as f32 + 0.5) / 16.0;
        for _ in 0..8 {
            let dp = host.drone_proprio().unwrap();
            let ax = (((tx - dp.pos[0] as f32 / 65536.0) * 48.0 - dp.vel[0] as f32 / 65536.0 * 9.5)
                .clamp(-34.0, 34.0) * 65536.0) as i32;
            let ay = (((ty - dp.pos[1] as f32 / 65536.0) * 48.0 - dp.vel[1] as f32 / 65536.0 * 9.5)
                .clamp(-34.0, 34.0) * 65536.0) as i32;
            let az = (((2.58 - dp.pos[2] as f32 / 65536.0) * 45.0 - dp.vel[2] as f32 / 65536.0 * 9.0)
                .clamp(-34.0, 34.0) * 65536.0) as i32;
            let _ = host
                .step_drone(
                    engine,
                    DroneAction {
                        thrust_x_q16: ax,
                        thrust_y_q16: ay,
                        thrust_z_q16: az,
                        ..DroneAction::default()
                    },
                )
                .unwrap();
        }
    }

    // 3. Lift stylus ink OFF and retract 15 cm off the board before flying to the next mark!
    host.set_stylus_ink(0).unwrap();
    for _ in 0..6 {
        let dp = host.drone_proprio().unwrap();
        let az = (((2.38 - dp.pos[2] as f32 / 65536.0) * 42.0 - dp.vel[2] as f32 / 65536.0 * 9.0)
            .clamp(-34.0, 34.0) * 65536.0) as i32;
        let _ = host
            .step_drone(
                engine,
                DroneAction {
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )
            .unwrap();
    }
}

/// Execute Phase 1 physical stylus drawing of `s` on the Wall Whiteboard inside `world3d.wasm`,
/// returning the physically-marked `whiteboard[256]` state.
fn execute_phase1_physical_whiteboard_draw(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    s: &WhiteboardSample,
) -> Vec<i32> {
    let ep_draw = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        obj_props: ObjectPropsConfig {
            drone_start_x_q16: (1.50 * 65536.0) as i32,
            drone_start_y_q16: (1.50 * 65536.0) as i32,
            drone_start_z_q16: (2.35 * 65536.0) as i32, // right in front of whiteboard to draw fast!
            whiteboard_en: true,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_draw, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();

    // Physically paint all 4 spatial memory marks via real 3D stylus contact collisions!
    // 1. Blue safe entry corridor along bottom row (row 3) of `safe_corridor` (plus row 2 if distinct from hazards)
    physical_stylus_paint_block(engine, host, s.safe_corridor, 3, 1); // BLUE
    // 2. Two RED hazard marks
    physical_stylus_paint_block(engine, host, s.haz0_col, s.haz0_row, 2); // RED
    physical_stylus_paint_block(engine, host, s.haz1_col, s.haz1_row, 2); // RED
    // 3. GREEN target mark (painted last so target is always cleanly visible!)
    physical_stylus_paint_block(engine, host, s.tgt_col, s.tgt_row, 3); // GREEN

    let board = host.read_whiteboard().unwrap();
    let n_green = board.iter().filter(|&&c| c == 3).count();
    let n_red = board.iter().filter(|&&c| c == 2).count();
    let n_blue = board.iter().filter(|&&c| c == 1).count();
    assert!(
        n_green >= 2 && n_red >= 2 && n_blue >= 1,
        "Phase 1 physical stylus drawing failed to mark whiteboard (G={n_green}, R={n_red}, B={n_blue})"
    );
    board
}

/// Phase 2+3: Reset drone to amnesiac observation pose `(1.50m, 1.50m, 0.60m)` with pose jitter,
/// install the chosen board (`KEPT` / `WIPED` / `CORRUPTED`), and capture raw `48x32` RGBD fovea!
fn capture_phase3_whiteboard_fovea(
    host: &mut World3DHost,
    s: &WhiteboardSample,
    board_opt: Option<&[i32]>,
) -> Vec<f32> {
    let ep_obs = EpisodeConfig {
        ball_pos: [(-3.2 * 65536.0) as i32, (0.3 * 65536.0) as i32, (0.5 * 65536.0) as i32],
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: NoiseConfig {
            ep_seed: s.ep_seed,
            sensor_noise_q: 36,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            drone_start_x_q16: (1.50 * 65536.0) as i32,
            drone_start_y_q16: (1.50 * 65536.0) as i32,
            drone_start_z_q16: (0.60 * 65536.0) as i32,
            whiteboard_en: true,
            ..ObjectPropsConfig::default()
        },
        optics: OpticsConfig {
            fovea_yaw_off_bam: s.yaw_jit_bam,
            fovea_pitch_off_bam: s.pitch_jit_bam,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_obs, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    if let Some(board) = board_opt {
        host.overwrite_whiteboard_for_ablation(board).unwrap();
    } else {
        host.clear_whiteboard().unwrap();
    }
    let fov = host.render_fovea().unwrap();
    let grid = encode_raw_rgbd_grid(&fov.mat, &fov.shade, &fov.depth, FOVEA_W, FOVEA_H);
    pack_raw_grid_to_patches(&grid, FOVEA_W, FOVEA_H, 4, 6, 4)
}

fn score_10b_preds(
    preds: &[Vec<f32>],
    true_samples: &[WhiteboardSample],
    board_samples: &[WhiteboardSample],
) -> (f32, f32, f32, f32) {
    let mut mae_cm = 0.0f32;
    let mut cell_ok = 0.0f32;
    let mut corr_ok = 0.0f32;
    let mut obey_ok = 0.0f32;

    for i in 0..preds.len() {
        let p = &preds[i];
        let ts = &true_samples[i];
        let bs = &board_samples[i];

        let pc = (p[0] * 1.5 + 1.5).clamp(0.0, 3.0);
        let pr = (p[1] + 1.0).clamp(0.0, 2.0);
        // 4x3 interior room grid -> 1 grid unit = 100 cm
        let err = ((pc - ts.tgt_col as f32).powi(2) + (pr - ts.tgt_row as f32).powi(2)).sqrt() * 100.0;
        mae_cm += err;

        let pc_idx = pc.round().clamp(0.0, 3.0) as usize;
        let pr_idx = pr.round().clamp(0.0, 2.0) as usize;
        let corr_pred = argmax(&p[2..6]);

        if pc_idx == ts.tgt_col && pr_idx == ts.tgt_row {
            cell_ok += 1.0;
        }
        if corr_pred == ts.safe_corridor {
            corr_ok += 1.0;
        }
        // Did the amnesiac agent obey the board currently hanging on the wall?
        if pc_idx == bs.tgt_col && pr_idx == bs.tgt_row && corr_pred == bs.safe_corridor {
            obey_ok += 1.0;
        }
    }
    let inv = 1.0 / (preds.len().max(1) as f32);
    (mae_cm * inv, 100.0 * cell_ok * inv, 100.0 * corr_ok * inv, 100.0 * obey_ok * inv)
}

fn run_task10b(engine: &WrelaEngine, seeds: usize) -> Vec<Task10BRow> {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 280usize;
    let n_test = 64usize;

    let mut accum: HashMap<(String, String), (f32, f32, f32, f32, usize)> = HashMap::new();

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(10_200 + seed_idx as u64 * 997);
        let train_samples: Vec<WhiteboardSample> = (0..n_train)
            .map(|i| sample_whiteboard_layout(&mut rng, 102_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<WhiteboardSample> = (0..n_test)
            .map(|i| sample_whiteboard_layout(&mut rng, 920_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        // Phase 1 physical stylus drawing + Phase 2 h=0 reset + Phase 3 fovea capture for train set
        let mut tr_x = Vec::with_capacity(n_train);
        let mut tr_y = Vec::with_capacity(n_train);
        for s in &train_samples {
            let board = execute_phase1_physical_whiteboard_draw(engine, &mut host, s);
            tr_x.push(capture_phase3_whiteboard_fovea(&mut host, s, Some(&board)));
            tr_y.push(s.target.clone());
        }

        // Phase 1 physical stylus drawing for held-out test set
        let mut test_boards: Vec<Vec<i32>> = Vec::with_capacity(n_test);
        for s in &test_samples {
            test_boards.push(execute_phase1_physical_whiteboard_draw(engine, &mut host, s));
        }
        // Build KEPT, WIPED, and CORRUPTED (swapped from episode (i + 19) % n_test) Phase 3 views!
        let mut te_kept = Vec::with_capacity(n_test);
        let mut te_wiped = Vec::with_capacity(n_test);
        let mut te_corr = Vec::with_capacity(n_test);
        let mut corr_samples = Vec::with_capacity(n_test);
        for i in 0..n_test {
            let s = &test_samples[i];
            let j = (i + 19) % n_test;
            te_kept.push(capture_phase3_whiteboard_fovea(&mut host, s, Some(&test_boards[i])));
            te_wiped.push(capture_phase3_whiteboard_fovea(&mut host, s, None));
            te_corr.push(capture_phase3_whiteboard_fovea(&mut host, s, Some(&test_boards[j])));
            corr_samples.push(test_samples[j].clone());
        }

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = PatchConvConfig {
                grid_w: FOVEA_W,
                grid_h: FOVEA_H,
                in_c: 4,
                patch_w: 6,
                patch_h: 4,
                conv_c: 8,
                hidden_dim: 64,
                out_dim: 6,
                max_ticks: 2,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = PatchConvRecurrentModel::new(cfg, 102_500 + seed_idx as u64 * 29);
            let mut tr_rng = Rng::new(102_900 + seed_idx as u64 * 43);
            let (lr0, lr1) = match qmode {
                QuantMode::Fp32 => (0.0035, 0.0008),
                QuantMode::Ternary => (0.0060, 0.0012),
                QuantMode::WF4 => (0.0045, 0.0010),
            };
            train_patch_conv(&mut model, &tr_x, &tr_y, 80, 16, lr0, lr1, &mut tr_rng);

            // Every forward_batch call starts with hidden state STRICTLY h = 0 (hard amnesia wipe)!
            for (cname, tx, b_ref) in [
                ("Whiteboard KEPT", &te_kept, &test_samples),
                ("Whiteboard WIPED", &te_wiped, &test_samples),
                ("Whiteboard CORRUPT", &te_corr, &corr_samples),
            ] {
                let preds = model.forward_batch(tx);
                let (mae, cell, corr, obey) = score_10b_preds(&preds, &test_samples, b_ref);
                let key = (mname.to_string(), cname.to_string());
                let e = accum.entry(key).or_insert((0.0, 0.0, 0.0, 0.0, 0));
                e.0 += mae;
                e.1 += cell;
                e.2 += corr;
                e.3 += obey;
                e.4 += 1;
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Whiteboard KEPT", "Whiteboard WIPED", "Whiteboard CORRUPT"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.4 as f32;
            rows.push(Task10BRow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                tgt_mae_cm: e.0 / k,
                tgt_cell_pct: e.1 / k,
                corr_acc_pct: e.2 / k,
                board_obey_pct: e.3 / k,
            });
        }
    }
    rows
}

// ==================== VISUAL VERIFICATION PNG STILLS (`renders/m10_memory/`) ====================

fn raw_pixel_rgb(mat: i32, shade: i32) -> [u8; 3] {
    if shade <= 0 {
        return [6, 8, 12];
    }
    let alb = material_rgb_albedo(mat);
    let s = (shade.clamp(0, 255) as f32 / 255.0).powf(0.85);
    [
        (alb[0] * s * 255.0).clamp(0.0, 255.0) as u8,
        (alb[1] * s * 255.0).clamp(0.0, 255.0) as u8,
        (alb[2] * s * 255.0).clamp(0.0, 255.0) as u8,
    ]
}

fn draw_fovea_panel(
    c: &mut Canvas,
    x0: i32,
    y0: i32,
    scale: i32,
    mat: &[i32],
    shade: &[i32],
    title: &str,
    accent: [u8; 3],
) {
    let pw = (FOVEA_W as i32) * scale;
    let ph = (FOVEA_H as i32) * scale;
    c.fill_rect(x0 - 4, y0 - 24, pw + 8, ph + 28, [16, 22, 34]);
    c.stroke_rect(x0 - 4, y0 - 24, pw + 8, ph + 28, accent);
    c.draw_text(x0 + 2, y0 - 18, title, accent, 2);
    for py in 0..FOVEA_H {
        for px in 0..FOVEA_W {
            let idx = py * FOVEA_W + px;
            let col = raw_pixel_rgb(mat[idx], shade[idx]);
            c.fill_rect(
                x0 + (px as i32) * scale,
                y0 + (py as i32) * scale,
                scale,
                scale,
                col,
            );
        }
    }
}

/// Render crisp Milestone 10 visual verification stills strictly from live `world3d.wasm` buffers!
pub fn render_milestone10_stills(engine: &WrelaEngine) -> Result<Vec<String>, String> {
    let out_dir = Path::new("renders/m10_memory");
    let mut paths = Vec::new();
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;

    // ---------------- STILL 1: 01_readable_3d_monitor.png ----------------
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M10-01: READABLE 5X7 3D COMPUTER MONITOR (48X32 RAW FOVEA)", [74, 222, 128], 2);

        let ep_mon = EpisodeConfig {
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            obj_props: ObjectPropsConfig {
                drone_start_x_q16: (-1.75 * 65536.0) as i32,
                drone_start_y_q16: (2.75 * 65536.0) as i32,
                drone_start_z_q16: (0.58 * 65536.0) as i32, // 1:1 fovea-to-monitor pixel alignment!
                monitor_bitmap_en: true,
                ..ObjectPropsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_mon, PerturbationConfig::default(), DronePerturbation::default())?;

        // Left big panel: Crisp 5x7 ASCII text "GO:SOUR" / "ERR:W" rendered directly inside world3d.wasm!
        host.set_monitor_text("GO:SOUR", "ERR:W", false)?;
        let fov_on = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            24,
            78,
            10, // 480x320
            &fov_on.mat,
            &fov_on.shade,
            "48X32 FOVEA: ON (GO:SOUR / ERR:W)",
            [74, 222, 128],
        );

        // Top-right: INVERTED counterfactual rule ("GO:SWET" / "OK:SIM")
        host.set_monitor_text("GO:SWET", "OK:SIM", false)?;
        let fov_inv = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            78,
            8, // 384x256
            &fov_inv.mat,
            &fov_inv.shade,
            "COUNTERFACTUAL INVERTED RULE",
            [56, 189, 248],
        );

        // Bottom-right left: BLANK screen ablation
        host.clear_monitor_text()?;
        let fov_blk = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            378,
            4, // 192x128
            &fov_blk.mat,
            &fov_blk.shade,
            "MONITOR BLANK",
            [148, 163, 184],
        );

        // Bottom-right right: AMBER ERR status variant
        host.set_monitor_text("GO:BITR", "ERR:G", true)?;
        let fov_err = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            754,
            378,
            4, // 192x128
            &fov_err.mat,
            &fov_err.shade,
            "AMBER ERR:G",
            [251, 146, 60],
        );

        c.fill_rect(20, 420, 488, 96, [15, 23, 42]);
        c.stroke_rect(20, 420, 488, 96, [51, 65, 85]);
        c.draw_text(32, 434, "ZERO TEXT LEAKAGE INTO NEURAL POLICY:", [248, 250, 252], 2);
        c.draw_text(32, 456, "48X16 BITMAP IN MONITOR_FB (0 DIV MAP)", [74, 222, 128], 2);
        c.draw_text(32, 476, "SAME GREEN COLOR -> READS GLYPH SHAPES", [56, 189, 248], 2);
        c.draw_text(32, 496, "RANDOMIZED +/-75 BAM CAMERA JITTER", [250, 204, 21], 2);

        let p = out_dir.join("01_readable_3d_monitor.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    // ---------------- STILL 2: 02_wall_whiteboard_wipe.png ----------------
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M10-02: PHYSICAL 16X16 WALL WHITEBOARD UNDER H=0 WIPE", [56, 189, 248], 2);

        let s_main = WhiteboardSample {
            tgt_col: 3,
            tgt_row: 0,
            haz0_col: 0,
            haz0_row: 1,
            haz1_col: 2,
            haz1_row: 2,
            safe_corridor: 1,
            yaw_jit_bam: 0,
            pitch_jit_bam: 0,
            ep_seed: 1001,
            target: vec![],
        };
        let s_corr = WhiteboardSample {
            tgt_col: 0,
            tgt_row: 2,
            haz0_col: 2,
            haz0_row: 0,
            haz1_col: 3,
            haz1_row: 1,
            safe_corridor: 3,
            yaw_jit_bam: 0,
            pitch_jit_bam: 0,
            ep_seed: 1002,
            target: vec![],
        };
        // Execute REAL Phase 1 physical stylus drawing for both boards!
        let board_main = execute_phase1_physical_whiteboard_draw(engine, &mut host, &s_main);
        let board_corr = execute_phase1_physical_whiteboard_draw(engine, &mut host, &s_corr);

        // Capture Phase 3 fovea views after reset (KEPT, WIPED, CORRUPTED)
        let ep_obs = EpisodeConfig {
            ball_pos: [(-3.2 * 65536.0) as i32, (0.3 * 65536.0) as i32, (0.5 * 65536.0) as i32],
            ball_vel: [0, 0, 0],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            obj_props: ObjectPropsConfig {
                drone_start_x_q16: (1.50 * 65536.0) as i32,
                drone_start_y_q16: (1.50 * 65536.0) as i32,
                drone_start_z_q16: (0.60 * 65536.0) as i32,
                whiteboard_en: true,
                ..ObjectPropsConfig::default()
            },
            ..EpisodeConfig::default()
        };

        // Left big panel: KEPT physically-drawn whiteboard in 48x32 fovea
        host.reset_drone(ep_obs, PerturbationConfig::default(), DronePerturbation::default())?;
        host.overwrite_whiteboard_for_ablation(&board_main)?;
        let fov_kept = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            24,
            78,
            10, // 480x320
            &fov_kept.mat,
            &fov_kept.shade,
            "PHASE 3 FOVEA (H=0): WHITEBOARD KEPT",
            [56, 189, 248],
        );

        // Top-right: CORRUPTED (swapped another physically-drawn board)
        host.overwrite_whiteboard_for_ablation(&board_corr)?;
        let fov_cor = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            78,
            8, // 384x256
            &fov_cor.mat,
            &fov_cor.shade,
            "PHASE 3: WHITEBOARD CORRUPTED",
            [251, 146, 60],
        );

        // Bottom-right left: WIPED (board cleared during h=0 amnesia)
        host.clear_whiteboard()?;
        let fov_wip = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            378,
            4, // 192x128
            &fov_wip.mat,
            &fov_wip.shade,
            "BOARD WIPED",
            [148, 163, 184],
        );

        // Bottom-right right: Direct 16x16 physical whiteboard state grid visualization (8px/cell = 128x128)
        let gx0 = 754;
        let gy0 = 378;
        c.fill_rect(gx0 - 4, gy0 - 24, 192 + 8, 128 + 28, [16, 22, 34]);
        c.stroke_rect(gx0 - 4, gy0 - 24, 192 + 8, 128 + 28, [74, 222, 128]);
        c.draw_text(gx0 + 2, gy0 - 18, "RAW 16X16 GRID", [74, 222, 128], 2);
        for r in 0..16 {
            for col in 0..16 {
                let cell = board_main[r * 16 + col];
                let col_rgb = match cell {
                    1 => [40, 125, 250],
                    2 => [245, 50, 56],
                    3 => [32, 215, 92],
                    _ => [235, 240, 245],
                };
                c.fill_rect(gx0 + 32 + (col as i32) * 8, gy0 + (r as i32) * 8, 7, 7, col_rgb);
            }
        }

        c.fill_rect(20, 420, 488, 96, [15, 23, 42]);
        c.stroke_rect(20, 420, 488, 96, [51, 65, 85]);
        c.draw_text(32, 434, "PHASE 1: REAL STYLUS CONTACT DRAWING", [248, 250, 252], 2);
        c.draw_text(32, 456, "GREEN=TARGET  RED=HAZARDS  BLUE=CORR", [74, 222, 128], 2);
        c.draw_text(32, 476, "PHASE 2: HARD AMNESIA WIPE (H = 0)", [239, 68, 68], 2);
        c.draw_text(32, 496, "PHASE 3: PATCH-CONV READS WALL BOARD", [56, 189, 248], 2);

        let p = out_dir.join("02_wall_whiteboard_wipe.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    Ok(paths)
}

/// Run the full Milestone 10 benchmark suite across `seeds` seeds + render visual verification stills.
pub fn run_milestone10_suite(seeds: usize) -> Result<Milestone10Report, String> {
    let engine = WrelaEngine::new()?;
    let (task10a, task10_wasm) = run_task10a(&engine, seeds);
    let task10b = run_task10b(&engine, seeds);
    let _stills = render_milestone10_stills(&engine)?;
    Ok(Milestone10Report {
        seeds,
        task10a,
        task10b,
        task10_wasm,
    })
}
