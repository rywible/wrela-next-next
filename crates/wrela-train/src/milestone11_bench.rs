//! Milestone 11 — Higher-Fidelity Multi-Object World + 16x4x16 Integer Diffusion Grid +
//! Fuel-Budgeted Scientific Abstraction.
//!
//! Benchmarks (3 seeds, FP32 vs 1.58-bit Ternary + VecSD vs W(F4) 0.6875 b/e + VecSD):
//!   - Task 11A: Multi-Body Billiard + Magnus Spin + Fuel-Budgeted Scientific Abstraction
//!               (3 real compiled `.Wrela` inner-sim tiers with real Wasmtime fuel metering:
//!               Tier 0 Minimal Ballistic, Tier 1 +Magnus Spin, Tier 2 Full Multi-Body + Spin;
//!               + Pure SIMD128 `.Wrela` WASM export of the 1.58-bit Ternary Abstraction Selector!).
//!   - Task 11B: Pitch-Dark 3D Diffusion Navigation Around Solid Walls & Doors (`smoke_blind = true`,
//!               local diffused thermal skin + stereo nostrils from `16x4x16` integer grid, real flight!).
//!   - Task 11C: Physical Switch-and-Door Causal Logic Puzzles (`A`, `A AND B`, `A OR B`, `A AND NOT B`,
//!               active echo probing + physical door actuation + ball shot through opened doorway!).
//!   - Visual Verification Stills (`renders/m11_rich_world/01..03_*.png`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    CurtainMode, DroneAction, DronePerturbation, EpisodeConfig, M11Block, M11Config, M11ExtraBall,
    NoiseConfig, ObjectPropsConfig, PerturbationConfig, SenseSwitch, World3DHost, EYE_H, EYE_W,
    FOVEA_H, FOVEA_W, STD_MATH_WRELA,
};
use wrela_runtime::{Cartridge, WrelaEngine};
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::conv_encoder::material_rgb_albedo;
use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;
use crate::storyboard::{write_png_rgb, Canvas};

// ================================ RESULT STRUCTURES ================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task11ARow {
    pub strategy: String,
    pub tier_acc_pct: f32,
    pub hit_pct: f32,
    pub fuel_blowout_pct: f32,
    pub abstain_pct: f32,
    pub net_utility: f32,
    pub avg_fuel_k: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task11AWasmReport {
    pub wasm_bytes: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_0fp_0div_0imp: bool,
    pub samples_checked: usize,
    pub max_abs_lsb_diff: i32,
    pub tier_acc_pct: f32,
    pub infer_ticks_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task11BRow {
    pub model_name: String,
    pub condition: String,
    pub gap_acc_pct: f32,
    pub nav_clear_pct: f32,
    pub burn_free_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task11CRow {
    pub model_name: String,
    pub condition: String,
    pub gate_acc_pct: f32,
    pub door_open_pct: f32,
    pub goal_hit_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone11Report {
    pub seeds: usize,
    pub task11a: Vec<Task11ARow>,
    pub task11a_wasm: Task11AWasmReport,
    pub task11b: Vec<Task11BRow>,
    pub task11c: Vec<Task11CRow>,
}

fn model_specs() -> [(&'static str, QuantMode, bool); 3] {
    [
        ("FP32 Recurrent", QuantMode::Fp32, false),
        ("Ternary 1.58b+VecSD", QuantMode::Ternary, true),
        ("W(F4) 0.688b+VecSD", QuantMode::WF4, true),
    ]
}

fn train_recurrent(
    model: &mut RecurrentModel,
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

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

// ==================== TASK 11A: 3-TIER INNER .WRELA SIMS & SCIENTIFIC ABSTRACTION ====================

/// Compile one of the 3 real integer-only `.Wrela` inner simulator abstraction tiers:
///   - `tier = 0`: Minimal Ballistic (`dt = 1/32 s`, 1 ball, 0 spin — ultra-low fuel!)
///   - `tier = 1`: +Magnus Spin (`dt = 1/64 s` 2x substeps, 1 ball + aerodynamic Magnus — medium fuel!)
///   - `tier = 2`: Full Multi-Body + Magnus (`dt = 1/64 s` 2x substeps, 2 balls + elastic momentum collision + Magnus — high fuel!)
fn compile_tiered_inner_sim(engine: &WrelaEngine, tier: usize) -> Result<Cartridge, String> {
    let src = match tier {
        0 => r#"// Tier 0: Minimal Ballistic Inner Sim (dt = 1/32 s, ultra-low Wasmtime fuel)
use "std/math.Wrela";
input buffer sim_cfg[12]: i32; // [0]=vx0, [1]=vz0, [2]=gx, [3]=gz, [4]=spin_y, [5]=kmag, [6]=b1x, [7]=b1z
output buffer sim_out[4]: i32; // [0]=min_dist_q16, [1]=end_x, [2]=end_z, [3]=hit
inline fn q16_mul(a: i32, b: i32) -> i32 { i32((i64(a) * i64(b)) >> 16) }
export fn rollout_plan(steps: i32) -> i32 {
    let mut x: i32 = 0;
    let mut z: i32 = 98304; // 1.50 m
    let mut vx: i32 = sim_cfg[0];
    let mut vz: i32 = sim_cfg[1];
    let gx: i32 = sim_cfg[2];
    let gz: i32 = sim_cfg[3];
    let mut min_d: i32 = 1048576;
    let mut t: i32 = 0;
    while t < steps {
        vx = q16_mul(vx, 63570);
        vz = q16_mul(vz, 63570);
        x = x + (vx >> 5);
        z = z + (vz >> 5);
        let dx: i64 = i64(x - gx);
        let dz: i64 = i64(z - gz);
        let d: i32 = i32(isqrt64_exact(dx * dx + dz * dz));
        if d < min_d { min_d = d; }
        t += 1;
    }
    sim_out[0] = min_d; sim_out[1] = x; sim_out[2] = z; sim_out[3] = select(min_d <= 49152, 1, 0);
    min_d
}
"#,
        1 => r#"// Tier 1: Ballistic + Magnus Spin Inner Sim (dt = 1/64 s 2x substeps, medium Wasmtime fuel)
use "std/math.Wrela";
input buffer sim_cfg[12]: i32;
output buffer sim_out[4]: i32;
inline fn q16_mul(a: i32, b: i32) -> i32 { i32((i64(a) * i64(b)) >> 16) }
export fn rollout_plan(steps: i32) -> i32 {
    let mut x: i32 = 0;
    let mut z: i32 = 98304;
    let mut vx: i32 = sim_cfg[0];
    let mut vz: i32 = sim_cfg[1];
    let gx: i32 = sim_cfg[2];
    let gz: i32 = sim_cfg[3];
    let spin: i32 = sim_cfg[4];
    let kmag: i32 = sim_cfg[5];
    let mut min_d: i32 = 1048576;
    let mut t: i32 = 0;
    let lim: i32 = steps << 1;
    while t < lim {
        let ax: i32 = q16_mul(kmag, q16_mul(spin, vz));
        let az: i32 = 0 - q16_mul(kmag, q16_mul(spin, vx));
        vx = q16_mul(vx + (ax >> 6), 64552);
        vz = q16_mul(vz + (az >> 6), 64552);
        x = x + (vx >> 6);
        z = z + (vz >> 6);
        let dx: i64 = i64(x - gx);
        let dz: i64 = i64(z - gz);
        let d: i32 = i32(isqrt64_exact(dx * dx + dz * dz));
        if d < min_d { min_d = d; }
        t += 1;
    }
    sim_out[0] = min_d; sim_out[1] = x; sim_out[2] = z; sim_out[3] = select(min_d <= 49152, 1, 0);
    min_d
}
"#,
        _ => r#"// Tier 2: Full Multi-Body Billiard + Magnus Spin Inner Sim (dt = 1/64 s 2x substeps, high Wasmtime fuel)
use "std/math.Wrela";
input buffer sim_cfg[12]: i32;
output buffer sim_out[4]: i32;
inline fn q16_mul(a: i32, b: i32) -> i32 { i32((i64(a) * i64(b)) >> 16) }
export fn rollout_plan(steps: i32) -> i32 {
    let mut x0: i32 = 0;
    let mut z0: i32 = 98304;
    let mut vx0: i32 = sim_cfg[0];
    let mut vz0: i32 = sim_cfg[1];
    let mut x1: i32 = sim_cfg[6];
    let mut z1: i32 = sim_cfg[7];
    let mut vx1: i32 = 0;
    let mut vz1: i32 = 0;
    let gx: i32 = sim_cfg[2];
    let gz: i32 = sim_cfg[3];
    let spin: i32 = sim_cfg[4];
    let kmag: i32 = sim_cfg[5];
    let has_b1: i32 = sim_cfg[8];
    let mut min_d: i32 = 1048576;
    let mut t: i32 = 0;
    let lim: i32 = steps << 1;
    while t < lim {
        let ax0: i32 = q16_mul(kmag, q16_mul(spin, vz0));
        let az0: i32 = 0 - q16_mul(kmag, q16_mul(spin, vx0));
        vx0 = q16_mul(vx0 + (ax0 >> 6), 64552);
        vz0 = q16_mul(vz0 + (az0 >> 6), 64552);
        x0 = x0 + (vx0 >> 6);
        z0 = z0 + (vz0 >> 6);
        if has_b1 != 0 {
            vx1 = q16_mul(vx1, 64552);
            vz1 = q16_mul(vz1, 64552);
            x1 = x1 + (vx1 >> 6);
            z1 = z1 + (vz1 >> 6);
            let cdx: i32 = x1 - x0;
            let cdz: i32 = z1 - z0;
            if abs(cdx) < 32768 && abs(cdz) < 32768 {
                let cdist: i32 = max(64, i32(isqrt64_exact(i64(cdx) * i64(cdx) + i64(cdz) * i64(cdz))));
                if cdist < 32768 {
                    let inv_c: i32 = inv_q16_fast(cdist);
                    let nx: i32 = q16_mul(cdx, inv_c);
                    let nz: i32 = q16_mul(cdz, inv_c);
                    let pen: i32 = (32768 - cdist) >> 1;
                    x0 = x0 - q16_mul(pen, nx); z0 = z0 - q16_mul(pen, nz);
                    x1 = x1 + q16_mul(pen, nx); z1 = z1 + q16_mul(pen, nz);
                    let vn: i32 = q16_mul(vx1 - vx0, nx) + q16_mul(vz1 - vz0, nz);
                    if vn < 0 {
                        let imp: i32 = 0 - q16_mul(63898, vn); // (1+0.95)/2 = 0.975
                        vx0 = vx0 - q16_mul(imp, nx); vz0 = vz0 - q16_mul(imp, nz);
                        vx1 = vx1 + q16_mul(imp, nx); vz1 = vz1 + q16_mul(imp, nz);
                    }
                }
            }
            let d1x: i64 = i64(x1 - gx);
            let d1z: i64 = i64(z1 - gz);
            let d1: i32 = i32(isqrt64_exact(d1x * d1x + d1z * d1z));
            if d1 < min_d { min_d = d1; }
        }
        let d0x: i64 = i64(x0 - gx);
        let d0z: i64 = i64(z0 - gz);
        let d0: i32 = i32(isqrt64_exact(d0x * d0x + d0z * d0z));
        if d0 < min_d { min_d = d0; }
        t += 1;
    }
    sim_out[0] = min_d; sim_out[1] = x0; sim_out[2] = z0; sim_out[3] = select(min_d <= 49152, 1, 0);
    min_d
}
"#,
    };
    let mut vfs = HashMap::new();
    vfs.insert("std/math.Wrela".to_string(), STD_MATH_WRELA.to_string());
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let (out, mut cart) =
        engine.compile_and_load_in_memory(&format!("inner_tier{tier}.Wrela"), src, &vfs, &opts, 50_000_000)?;
    assert!(
        out.audit.as_ref().map(|a| a.is_compliant()).unwrap_or(false),
        "tiered inner sim {tier} failed 0-FP/0-DIV/0-import audit"
    );
    cart.set_fuel(50_000_000)?;
    Ok(cart)
}

#[derive(Clone, Copy, Default)]
struct ProbeEstimate11A {
    gx: i32,
    gz: i32,
    spin_y: i32,
    kmag: i32,
    b1_x: i32,
    b1_z: i32,
    has_b1: bool,
}

#[derive(Clone)]
struct Task11ASample {
    regime: usize, // Eval-only ground truth: 0=Simple Ballistic, 1=Magnus Spin, 2=Multi-Body Billiard + Spin
    fuel_budget: u64,
    gx: i32,
    gz: i32,
    spin_y: i32,
    kmag: i32,
    b1_x: i32,
    b1_z: i32,
    /// Strictly observation-derived physics estimates from the 2-frame eye probe (local-observation scalars!).
    obs_est: ProbeEstimate11A,
    obs_feat: Vec<f32>, // 14-dim strictly local probe-eye features + continuous compute fuel budget!
    target_action: usize, // 0=Tier0, 1=Tier1, 2=Tier2, 3=ABSTAIN (when budget < required tier)
}

fn plan_shot_with_tier(
    cart: &mut Cartridge,
    s: &Task11ASample,
    tier: usize,
) -> (bool, i32, i32, u64) {
    // Classical 13-candidate lateral aim sweep at fixed launch speed 6.8 m/s inside the chosen
    // compiled `.Wrela` sim, fed STRICTLY observation-derived probe estimates (`s.obs_est`, local-observation params!).
    let est = s.obs_est;
    let mut best_vx = 0i32;
    let best_vz = (6.8 * 65536.0) as i32;
    let mut best_d = i32::MAX;
    let mut fuel_used = 0u64;

    for i in 0..13 {
        let vx_m = -3.0 + (i as f32) * 0.5;
        let vx = (vx_m * 65536.0) as i32;
        let cfg = [
            vx,
            best_vz,
            est.gx,
            est.gz,
            if tier >= 1 { est.spin_y } else { 0 },
            if tier >= 1 { est.kmag } else { 0 },
            if tier >= 2 { est.b1_x } else { 0 },
            if tier >= 2 { est.b1_z } else { 0 },
            if tier >= 2 && est.has_b1 { 1 } else { 0 },
            0,
            0,
            0,
        ];
        cart.write_i32_buffer("sim_cfg", &cfg).unwrap();
        let rem_budget = s.fuel_budget.saturating_sub(fuel_used);
        if rem_budget < 2_000 {
            return (true, best_vx, best_vz, fuel_used); // REAL Wasmtime fuel blowout!
        }
        cart.set_fuel(rem_budget).unwrap();
        match cart.call_i32("rollout_plan", &[36]) {
            Ok(d) => {
                let used = rem_budget.saturating_sub(cart.remaining_fuel());
                fuel_used += used;
                if d < best_d {
                    best_d = d;
                    best_vx = vx;
                }
            }
            Err(_) => {
                // Out of Wasmtime fuel!
                return (true, best_vx, best_vz, s.fuel_budget);
            }
        }
    }
    (false, best_vx, best_vz, fuel_used)
}

fn execute_shot_in_real_world(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    s: &Task11ASample,
    vx: i32,
    vz: i32,
) -> bool {
    let mut m11 = M11Config {
        enable: true,
        num_extra_balls: if s.regime == 2 { 1 } else { 0 },
        ball0_spin_y_q16: s.spin_y,
        magnus_k_q16: s.kmag,
        ..M11Config::default()
    };
    if s.regime == 2 {
        m11.extra_balls[0] = M11ExtraBall {
            pos: [s.b1_x, 16384, s.b1_z],
            vel: [0, 0, 0],
            mass_q16: 65536,
            spin_y_q16: 0,
        };
    }
    let ep = EpisodeConfig {
        ball_pos: [0, 16384, 98304], // 1.50m
        ball_vel: [vx, 0, vz],
        goal_x: s.gx,
        goal_z: s.gz,
        goal_radius: 52429, // 0.80 m cup
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        restitution_q16: 62259,
        m11,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..36 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
        if host.host_eval_metrics().unwrap().hit_goal {
            return true;
        }
    }
    false
}

fn extract_11a_probe_features(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    regime: usize,
    gx: i32,
    gz: i32,
    spin_y: i32,
    kmag: i32,
    b1_x: i32,
    b1_z: i32,
    fuel_budget: u64,
    ep_seed: i32,
) -> (Vec<f32>, ProbeEstimate11A) {
    // Strictly local 2-frame raw eye probe (ball rolls gently forward for 10 ticks ->
    // its curved pixel drift reveals Magnus spin, and ball pixel count/width reveals extra billiard ball!)
    // local-observation regime/spin/billiard scalars!
    let mut m11 = M11Config {
        enable: true,
        num_extra_balls: if regime == 2 { 1 } else { 0 },
        ball0_spin_y_q16: spin_y,
        magnus_k_q16: kmag,
        ..M11Config::default()
    };
    if regime == 2 {
        m11.extra_balls[0] = M11ExtraBall {
            pos: [b1_x, 16384, b1_z],
            vel: [0, 0, 0],
            mass_q16: 65536,
            spin_y_q16: 0,
        };
    }
    let ep = EpisodeConfig {
        ball_pos: [0, 16384, 98304],
        ball_vel: [0, 0, (4.8 * 65536.0) as i32], // gentle straight probe roll
        goal_x: gx,
        goal_z: gz,
        goal_radius: 52429,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 48,
            wind_gust_q: 0,
            cam_jitter_bam: 25,
        },
        m11,
        ..EpisodeConfig::default()
    };
    let (o0, _) = host
        .reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let mut o1 = o0.clone();
    for _ in 0..10 {
        let (o, _, _) = host.step_drone(engine, DroneAction::default()).unwrap();
        o1 = o;
    }

    // Compact 16-dim strictly-local visual summary from the two raw 16x12 eye frames + honest compute fuel budget:
    let summarize_eye = |o: &wrela_runtime::env3d::AgentObservation| -> [f32; 6] {
        let mut bx_sum = 0.0f32;
        let mut bx_min = 1.0f32;
        let mut bx_max = -1.0f32;
        let mut bd_min = 8.0f32;
        let mut bd_max = 0.0f32;
        let mut bn = 0.0f32;
        for py in 0..EYE_H {
            for px in 0..EYE_W {
                let idx = py * EYE_W + px;
                if o.eye_mat[idx] == 4 {
                    let nx = (px as f32 - 7.5) / 7.5;
                    let dm = o.eye_depth[idx] as f32 / 4096.0;
                    bx_sum += nx;
                    bx_min = bx_min.min(nx);
                    bx_max = bx_max.max(nx);
                    bd_min = bd_min.min(dm);
                    bd_max = bd_max.max(dm);
                    bn += 1.0;
                }
            }
        }
        if bn > 0.0 {
            [
                bx_sum / bn,
                (bx_max - bx_min),
                bd_min / 8.0,
                (bd_max - bd_min) / 4.0,
                (bn / 24.0).min(1.5),
                1.0,
            ]
        } else {
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        }
    };
    let s0 = summarize_eye(&o0);
    let s1 = summarize_eye(&o1);
    let drift_x = s1[0] - s0[0];
    let bud_norm = (fuel_budget as f32 / 1_400_000.0).clamp(0.0, 2.0);

    // Estimate goal (gx, gz), lateral spin curvature, and second billiard ball strictly from observed eye frames!
    let (mut g_nx, mut g_d, mut gn) = (0.0f32, 0.0f32, 0.0f32);
    let (mut far_nx, mut far_d, mut far_n) = (0.0f32, 0.0f32, 0.0f32);
    for py in 0..EYE_H {
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            let nx = (px as f32 - 7.5) / 7.5;
            let dm = o0.eye_depth[idx] as f32 / 4096.0;
            if o0.eye_mat[idx] == 5 {
                g_nx += nx;
                g_d += dm;
                gn += 1.0;
            } else if o0.eye_mat[idx] == 4 && dm > (s0[2] * 8.0 + 0.55) {
                far_nx += nx;
                far_d += dm;
                far_n += 1.0;
            }
        }
    }
    let est_gz_m = if gn > 0.0 { (g_d / gn + 0.60).clamp(3.0, 6.5) } else { 5.0 };
    let est_gx_m = if gn > 0.0 { ((g_nx / gn) * (g_d / gn) * 0.80).clamp(-2.5, 2.5) } else { 0.0 };
    // Lateral spin estimate purely from observed 10-tick ball drift (zero oracle spin_y/kmag!)
    let est_spin_m = (drift_x * 16.0).clamp(-4.0, 4.0);
    let est_has_b1 = far_n > 0.0 || (s0[3] * 4.0) > 0.55;
    let est_b1_z_m = if far_n > 0.0 { (far_d / far_n + 0.60).clamp(2.2, 4.5) } else { 3.1 };
    let est_b1_x_m = if far_n > 0.0 { ((far_nx / far_n) * (far_d / far_n) * 0.80).clamp(-1.8, 1.8) } else { 0.0 };
    let obs_est = ProbeEstimate11A {
        gx: (est_gx_m * 65536.0) as i32,
        gz: (est_gz_m * 65536.0) as i32,
        spin_y: (est_spin_m * 65536.0) as i32,
        kmag: 26214, // nominal fixed aerodynamic coupling constant
        b1_x: (est_b1_x_m * 65536.0) as i32,
        b1_z: (est_b1_z_m * 65536.0) as i32,
        has_b1: est_has_b1,
    };

    // Strictly continuous features (ZERO rule-threshold booleans `bud_low`/`bud_med`!)
    let feat = vec![
        s0[0], s0[1], s0[2], s0[3], s0[4],
        s1[0], s1[1], s1[2], s1[3], s1[4],
        drift_x * 4.0,
        drift_x.abs() * 5.0,
        (s0[3] + s1[3]) * 2.0,
        bud_norm,
    ];
    (feat, obs_est)
}

fn sample_11a_episode(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    rng: &mut Rng,
    ep_seed: i32,
) -> Task11ASample {
    let regime = (rng.next_u64() as usize) % 3;
    let budget_lvl = (rng.next_u64() as usize) % 3;
    // Calibrated fuel tiers matching REAL Wasmtime fuel of compiled Tier 0 (~228k), Tier 1 (~480k), Tier 2 (~900k)!
    let fuel_budget: u64 = match budget_lvl {
        0 => 320_000,   // LOW: fits ONLY Tier 0, blows Tier 1 & Tier 2!
        1 => 640_000,   // MED: fits Tier 0 & Tier 1, blows Tier 2!
        _ => 1_400_000, // HIGH: fits ALL tiers!
    };
    let gz = (rng.uniform(4.7, 5.5) * 65536.0) as i32;
    let (gx, spin_y, kmag, b1_x, b1_z) = match regime {
        0 => {
            // Simple Ballistic: straight shot into randomized X target
            let gx_m = rng.uniform(-1.1, 1.1);
            ((gx_m * 65536.0) as i32, 0, 0, 0, 0)
        }
        1 => {
            // Ballistic + strong Magnus Spin: ball curves sharply laterally!
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let spin_m = sign * rng.uniform(2.6, 3.8);
            let gx_m = rng.uniform(-0.8, 0.8) + sign * 0.7;
            ((gx_m * 65536.0) as i32, (spin_m * 65536.0) as i32, 26214, 0, 0)
        }
        _ => {
            // Multi-Body Billiard: target ball 1 sits in front of goal so cue ball 0 must strike it cleanly!
            let b1x_m = rng.uniform(-0.75, 0.75);
            let b1z_m = rng.uniform(3.0, 3.4);
            let gx_m = b1x_m * 1.45;
            (
                (gx_m * 65536.0) as i32,
                0,
                0,
                (b1x_m * 65536.0) as i32,
                (b1z_m * 65536.0) as i32,
            )
        }
    };

    let (obs_feat, obs_est) = extract_11a_probe_features(
        engine, host, regime, gx, gz, spin_y, kmag, b1_x, b1_z, fuel_budget, ep_seed,
    );
    // Optimal abstraction action: use exact minimal sufficient tier if within fuel budget, else ABSTAIN (3)!
    let target_action = if regime <= budget_lvl { regime } else { 3 };

    Task11ASample {
        regime,
        fuel_budget,
        gx,
        gz,
        spin_y,
        kmag,
        b1_x,
        b1_z,
        obs_est,
        obs_feat,
        target_action,
    }
}

fn eval_11a_strategy(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    sims: &mut [Cartridge; 3],
    samples: &[Task11ASample],
    actions: &[usize],
) -> (f32, f32, f32, f32, f32, f32) {
    let mut acc_ok = 0.0f32;
    let mut hits = 0.0f32;
    let mut blowouts = 0.0f32;
    let mut abstains = 0.0f32;
    let mut util = 0.0f32;
    let mut fuel_sum = 0.0f64;

    for (s, &act) in samples.iter().zip(actions.iter()) {
        if act == s.target_action {
            acc_ok += 1.0;
        }
        if act == 3 {
            abstains += 1.0;
            // Abstain = 0.0 utility, 0 inner-sim fuel
            continue;
        }
        let tier = act.min(2);
        let (blew, vx, vz, used) = plan_shot_with_tier(&mut sims[tier], s, tier);
        fuel_sum += used as f64;
        if blew {
            blowouts += 1.0;
            util -= 2.0; // Asymmetric penalty for blowing compute/fuel budget!
        } else {
            let hit = execute_shot_in_real_world(engine, host, s, vx, vz);
            if hit {
                hits += 1.0;
                util += 1.0;
            } else {
                util -= 2.0; // Asymmetric miss penalty!
            }
        }
    }
    let inv = 1.0 / (samples.len().max(1) as f32);
    (
        100.0 * acc_ok * inv,
        100.0 * hits * inv,
        100.0 * blowouts * inv,
        100.0 * abstains * inv,
        util * inv,
        (fuel_sum / (samples.len().max(1) as f64) / 1000.0) as f32,
    )
}

fn run_task11a(engine: &WrelaEngine, seeds: usize) -> (Vec<Task11ARow>, Task11AWasmReport) {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let mut sims = [
        compile_tiered_inner_sim(engine, 0).unwrap(),
        compile_tiered_inner_sim(engine, 1).unwrap(),
        compile_tiered_inner_sim(engine, 2).unwrap(),
    ];

    let n_train = 270usize;
    let n_test = 54usize;
    let mut accum: HashMap<String, (f32, f32, f32, f32, f32, f32, usize)> = HashMap::new();
    let mut best_ternary: Option<(RecurrentModel, Vec<Task11ASample>)> = None;

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(11_100 + seed_idx as u64 * 997);
        let train_samples: Vec<Task11ASample> = (0..n_train)
            .map(|i| sample_11a_episode(engine, &mut host, &mut rng, 111_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<Task11ASample> = (0..n_test)
            .map(|i| sample_11a_episode(engine, &mut host, &mut rng, 911_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        // Baselines: Always-Minimal (Tier 0) & Always-Full (Tier 2)
        for (bname, fixed_act) in [("Always-Minimal (Tier 0)", 0usize), ("Always-Full (Tier 2)", 2usize)] {
            let acts = vec![fixed_act; n_test];
            let m = eval_11a_strategy(engine, &mut host, &mut sims, &test_samples, &acts);
            let e = accum.entry(bname.to_string()).or_insert((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
            e.0 += m.0; e.1 += m.1; e.2 += m.2; e.3 += m.3; e.4 += m.4; e.5 += m.5; e.6 += 1;
        }

        let tr_x: Vec<Vec<f32>> = train_samples.iter().map(|s| s.obs_feat.clone()).collect();
        let tr_y: Vec<Vec<f32>> = train_samples
            .iter()
            .map(|s| {
                let mut t = vec![-1.0f32; 4];
                t[s.target_action] = 1.0;
                t
            })
            .collect();

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = ModelConfig {
                in_dim: 14,
                hidden_dim: 64,
                out_dim: 4,
                max_ticks: 3,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: true,
                stop_delta_thresh: 0.03,
            };
            let mut model = RecurrentModel::new(cfg, 111_500 + seed_idx as u64 * 29);
            let mut tr_rng = Rng::new(111_900 + seed_idx as u64 * 43);
            let (lr0, lr1) = match qmode {
                QuantMode::Fp32 => (0.008, 0.0015),
                QuantMode::Ternary => (0.010, 0.002),
                QuantMode::WF4 => (0.010, 0.002),
            };
            train_recurrent(&mut model, &tr_x, &tr_y, 85, 16, lr0, lr1, &mut tr_rng);

            let acts: Vec<usize> = test_samples
                .iter()
                .map(|s| argmax(&model.forward_with_budget(&s.obs_feat, None, None).y))
                .collect();
            let m = eval_11a_strategy(engine, &mut host, &mut sims, &test_samples, &acts);
            let label = format!("Learned ({mname})");
            let e = accum.entry(label).or_insert((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
            e.0 += m.0; e.1 += m.1; e.2 += m.2; e.3 += m.3; e.4 += m.4; e.5 += m.5; e.6 += 1;

            if seed_idx == 0 && qmode == QuantMode::Ternary {
                best_ternary = Some((model, test_samples.clone()));
            }
        }
    }

    let order = [
        "Always-Minimal (Tier 0)".to_string(),
        "Always-Full (Tier 2)".to_string(),
        "Learned (FP32 Recurrent)".to_string(),
        "Learned (Ternary 1.58b+VecSD)".to_string(),
        "Learned (W(F4) 0.688b+VecSD)".to_string(),
    ];
    let mut rows = Vec::new();
    for name in order {
        let e = accum[&name];
        let k = e.6 as f32;
        rows.push(Task11ARow {
            strategy: name,
            tier_acc_pct: e.0 / k,
            hit_pct: e.1 / k,
            fuel_blowout_pct: e.2 / k,
            abstain_pct: e.3 / k,
            net_utility: e.4 / k,
            avg_fuel_k: e.5 / k,
        });
    }

    // Export winning 1.58-bit Ternary Abstraction Selector to pure SIMD128 .Wrela WASM!
    let (t_model, te_samples) = best_ternary.expect("ternary 11A selector missing");
    let frozen = t_model.freeze_quantized();
    let (src, tables) = export_frozen_policy_simd128_wrela(&frozen).expect("export 11A wasm");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let t0 = Instant::now();
    let compiled = compile_in_memory("abstraction_selector_11a.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile 11A wasm");
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled
        .audit
        .as_ref()
        .map(|a| a.is_compliant())
        .unwrap_or(false);
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    tables.load_into_cartridge(&mut cart).unwrap();

    let mut max_lsb = 0i32;
    let mut ok = 0usize;
    for s in &te_samples {
        let x_q16: Vec<i32> = s.obs_feat.iter().map(|&v| f32_to_q16(v)).collect();
        let (ref_out, ref_tk) = eval_frozen_q16_reference(&frozen, &x_q16, None);
        cart.set_fuel(50_000_000).unwrap();
        cart.write_i32_buffer("obs_in", &x_q16).unwrap();
        let w_tk = cart.call_i32("infer_policy", &[frozen.cfg.max_ticks as i32]).unwrap() as usize;
        assert_eq!(w_tk, ref_tk);
        let w_out = cart.read_i32_buffer("act_out").unwrap();
        for (&a, &b) in w_out.iter().zip(ref_out.iter()) {
            max_lsb = max_lsb.max((a - b).abs());
        }
        let w_f: Vec<f32> = w_out.iter().map(|&v| v as f32 / 65536.0).collect();
        if argmax(&w_f) == s.target_action {
            ok += 1;
        }
    }
    let x0_q16: Vec<i32> = te_samples[0].obs_feat.iter().map(|&v| f32_to_q16(v)).collect();
    cart.write_i32_buffer("obs_in", &x0_q16).unwrap();
    let bench_n = 4000usize;
    let tb0 = Instant::now();
    for _ in 0..bench_n {
        cart.set_fuel(50_000_000).unwrap();
        let _ = cart.call_i32("infer_policy", &[frozen.cfg.max_ticks as i32]).unwrap();
    }
    let tps = bench_n as f64 / tb0.elapsed().as_secs_f64();

    let wasm_rep = Task11AWasmReport {
        wasm_bytes: compiled.wasm_bytes.len(),
        table_bytes: tables.total_table_bytes(),
        compile_ms,
        audit_0fp_0div_0imp: audit_ok,
        samples_checked: te_samples.len(),
        max_abs_lsb_diff: max_lsb,
        tier_acc_pct: 100.0 * ok as f32 / te_samples.len() as f32,
        infer_ticks_per_sec: tps,
    };
    (rows, wasm_rep)
}

// ==================== TASK 11B: PITCH-DARK 3D DIFFUSION NAVIGATION AROUND WALLS ====================

#[derive(Clone)]
struct DiffNavSample {
    ep: EpisodeConfig,
    gap_right: bool, // false=LEFT [-2.8,-1.2], true=RIGHT [+1.2,+2.8]
    feat_on: Vec<f32>,
    feat_off: Vec<f32>,
    feat_scram: Vec<f32>,
}

fn build_diff_nav_ep(rng: &mut Rng, ep_seed: i32) -> (EpisodeConfig, bool) {
    let gap_right = (rng.next_u64() & 1) == 1;
    let (gx0, gx1) = if gap_right { (1.20, 2.80) } else { (-2.80, -1.20) };
    let fire_x = rng.uniform(-0.45, 0.45);
    let drone_x = rng.uniform(-0.35, 0.35);
    let ep = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 60,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            fire_x_q16: (fire_x * 65536.0) as i32,
            fire_z_q16: (5.00 * 65536.0) as i32,
            fire_power_q16: (42.0 * 65536.0) as i32,
            fire_radius_q16: 45875,
            odor_x_q16: (fire_x * 65536.0) as i32,
            odor_z_q16: (5.00 * 65536.0) as i32,
            odor_strength_q16: (42.0 * 65536.0) as i32,
            sense_noise_q: 40,
            smoke_blind: true, // PITCH DARK: 0 optical vision!
            drone_start_x_q16: (drone_x * 65536.0) as i32,
            drone_start_y_q16: (0.75 * 65536.0) as i32,
            drone_start_z_q16: (2.65 * 65536.0) as i32, // clear of left console (z=2.0..2.25m), right before z=3.2m wall!
            ..ObjectPropsConfig::default()
        },
        m11: M11Config {
            enable: true,
            num_blocks: 1,
            door_enable: true,
            door_logic_mode: 0, // A -> block sits on switch A so gap is open
            door_gap_x0: (gx0 * 65536.0) as i32,
            door_gap_x1: (gx1 * 65536.0) as i32,
            door_wall_z: (3.20 * 65536.0) as i32,
            door_wall_h: (3.80 * 65536.0) as i32,
            sw_a_x: (3.40 * 65536.0) as i32,
            sw_a_z: (0.80 * 65536.0) as i32,
            blocks: [
                M11Block {
                    x: (3.40 * 65536.0) as i32,
                    z: (0.80 * 65536.0) as i32,
                    half_w: 22938,
                    height: 32768,
                    ..M11Block::default()
                },
                M11Block::default(),
            ],
            diffusion_enable: true,
            ..M11Config::default()
        },
        ..EpisodeConfig::default()
    };
    (ep, gap_right)
}

fn encode_diff_senses(o: &wrela_runtime::env3d::AgentObservation) -> Vec<f32> {
    let t_xp = o.thermal[0] as f32 / 2000.0;
    let t_xn = o.thermal[1] as f32 / 2000.0;
    let t_zp = o.thermal[4] as f32 / 2000.0;
    let t_zn = o.thermal[5] as f32 / 2000.0;
    let t_c = o.thermal[6] as f32 / 2000.0;
    let s_l = o.smell[0] as f32 / 2000.0;
    let s_r = o.smell[1] as f32 / 2000.0;
    vec![
        t_xp,
        t_xn,
        (t_xp - t_xn) * 12.0,
        t_zp,
        t_zn,
        (t_zp - t_zn) * 8.0,
        t_c,
        s_l,
        s_r,
        (s_r - s_l) * 12.0,
    ]
}

fn collect_diff_nav_sample(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    rng: &mut Rng,
    ep_seed: i32,
) -> DiffNavSample {
    let (ep, gap_right) = build_diff_nav_ep(rng, ep_seed);
    host.sensory_cfg.thermal = SenseSwitch::On;
    host.sensory_cfg.smell = SenseSwitch::On;
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..10 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
    }
    host.step_diffusion(50).unwrap();
    let o_on = host.observe().unwrap();
    assert!(o_on.eye_mat.iter().all(|&m| m == 0), "Task 11B must stay 100% smoke_blind!");
    let feat_on = encode_diff_senses(&o_on);

    host.sensory_cfg.thermal = SenseSwitch::Off;
    host.sensory_cfg.smell = SenseSwitch::Off;
    let o_off = host.observe().unwrap();
    let feat_off = encode_diff_senses(&o_off);

    host.sensory_cfg.thermal = SenseSwitch::Scrambled;
    host.sensory_cfg.smell = SenseSwitch::Scrambled;
    let o_sc = host.observe().unwrap();
    let feat_scram = encode_diff_senses(&o_sc);

    host.sensory_cfg.thermal = SenseSwitch::On;
    host.sensory_cfg.smell = SenseSwitch::On;

    DiffNavSample {
        ep,
        gap_right,
        feat_on,
        feat_off,
        feat_scram,
    }
}

/// Physically fly the drone in pitch-dark `world3d.wasm` through the predicted doorway gap
/// (`x = +/-2.0m`, `z = 2.2m -> 4.0m`) and verify zero wall bumps, z > 3.65m, and 0 burns!
fn execute_dark_diffusion_flight(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    ep: EpisodeConfig,
    choose_right: bool,
) -> (bool, bool) {
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..10 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
    }
    let tx = if choose_right { 2.00f32 } else { -2.00f32 };
    let mut bumped = false;
    let mut max_z = 0.0f32;
    // Phase 1: strafe laterally to chosen doorway corridor (z = 2.65m, clear of console & wall)
    for _ in 0..24 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((tx - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 8.0)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let az = (((2.65 - dp.pos[2] as f32 / 65536.0) * 28.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let (o, _, _) = host
            .step_drone(engine, DroneAction { thrust_x_q16: ax, thrust_z_q16: az, ..DroneAction::default() })
            .unwrap();
        if o.touch[6].abs() > 16384 {
            bumped = true;
        }
    }
    // Phase 2: fly physically forward through z=3.2m wall to z=4.0m!
    for _ in 0..28 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((tx - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 8.0)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let az = (((4.10 - dp.pos[2] as f32 / 65536.0) * 30.0 - dp.vel[2] as f32 / 65536.0 * 7.0)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let (o, dp2, _) = host
            .step_drone(engine, DroneAction { thrust_x_q16: ax, thrust_z_q16: az, ..DroneAction::default() })
            .unwrap();
        if o.touch[6].abs() > 16384 {
            bumped = true;
        }
        max_z = max_z.max(dp2.pos[2] as f32 / 65536.0);
    }
    let burn_free = host.host_eval_metrics().unwrap().drone_burn_ticks == 0;
    let cleared = !bumped && max_z > 3.65;
    (cleared, burn_free)
}

fn run_task11b(engine: &WrelaEngine, seeds: usize) -> Vec<Task11BRow> {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 120usize;
    let n_test = 32usize;
    let mut accum: HashMap<(String, String), (f32, f32, f32, usize)> = HashMap::new();

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(11_200 + seed_idx as u64 * 997);
        let train_s: Vec<DiffNavSample> = (0..n_train)
            .map(|i| collect_diff_nav_sample(engine, &mut host, &mut rng, 112_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_s: Vec<DiffNavSample> = (0..n_test)
            .map(|i| collect_diff_nav_sample(engine, &mut host, &mut rng, 912_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        let tr_x: Vec<Vec<f32>> = train_s.iter().map(|s| s.feat_on.clone()).collect();
        let tr_y: Vec<Vec<f32>> = train_s
            .iter()
            .map(|s| if s.gap_right { vec![-1.0, 1.0] } else { vec![1.0, -1.0] })
            .collect();

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = ModelConfig {
                in_dim: 10,
                hidden_dim: 64,
                out_dim: 2,
                max_ticks: 2,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = RecurrentModel::new(cfg, 112_500 + seed_idx as u64 * 29);
            let mut tr_rng = Rng::new(112_900 + seed_idx as u64 * 43);
            train_recurrent(&mut model, &tr_x, &tr_y, 70, 16, 0.008, 0.0015, &mut tr_rng);

            for (cname, mode_id) in [
                ("Diffusion ON", 0usize),
                ("Diffusion OFF", 1usize),
                ("SCRAMBLED", 2usize),
            ] {
                let mut acc = 0.0f32;
                let mut clr = 0.0f32;
                let mut bf = 0.0f32;
                for s in &test_s {
                    let f = match mode_id {
                        0 => &s.feat_on,
                        1 => &s.feat_off,
                        _ => &s.feat_scram,
                    };
                    let y = model.forward_with_budget(f, None, None).y;
                    let pred_right = y[1] > y[0];
                    if pred_right == s.gap_right {
                        acc += 1.0;
                    }
                    let (cleared, burn_free) = execute_dark_diffusion_flight(engine, &mut host, s.ep, pred_right);
                    if cleared { clr += 1.0; }
                    if burn_free { bf += 1.0; }
                }
                let inv = 1.0 / (n_test as f32);
                let e = accum.entry((mname.to_string(), cname.to_string())).or_insert((0.0, 0.0, 0.0, 0));
                e.0 += 100.0 * acc * inv;
                e.1 += 100.0 * clr * inv;
                e.2 += 100.0 * bf * inv;
                e.3 += 1;
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Diffusion ON", "Diffusion OFF", "SCRAMBLED"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.3 as f32;
            rows.push(Task11BRow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                gap_acc_pct: e.0 / k,
                nav_clear_pct: e.1 / k,
                burn_free_pct: e.2 / k,
            });
        }
    }
    rows
}

// ==================== TASK 11C: PHYSICAL SWITCH-AND-DOOR CAUSAL LOGIC PUZZLES ====================

#[derive(Clone)]
struct DoorLogicSample {
    gate_mode: usize, // 0=A, 1=A&B, 2=A|B, 3=A&!B
    feat_on: Vec<f32>,
    feat_off: Vec<f32>,
    feat_scram: Vec<f32>,
}

fn probe_door_echo_state(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    gate_mode: i32,
    sw_a: bool,
    sw_b: bool,
    ep_seed: i32,
) -> f32 {
    let mut m11 = M11Config {
        enable: true,
        num_blocks: 2,
        door_enable: true,
        door_logic_mode: gate_mode,
        door_gap_x0: (-0.75 * 65536.0) as i32,
        door_gap_x1: (0.75 * 65536.0) as i32,
        door_wall_z: (3.50 * 65536.0) as i32,
        door_wall_h: (2.80 * 65536.0) as i32,
        sw_a_x: (-1.60 * 65536.0) as i32,
        sw_a_z: (2.00 * 65536.0) as i32,
        sw_b_x: (1.60 * 65536.0) as i32,
        sw_b_z: (2.00 * 65536.0) as i32,
        ..M11Config::default()
    };
    m11.blocks[0] = M11Block {
        x: if sw_a { m11.sw_a_x } else { (-3.0 * 65536.0) as i32 },
        z: if sw_a { m11.sw_a_z } else { (1.2 * 65536.0) as i32 },
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    m11.blocks[1] = M11Block {
        x: if sw_b { m11.sw_b_x } else { (3.0 * 65536.0) as i32 },
        z: if sw_b { m11.sw_b_z } else { (1.2 * 65536.0) as i32 },
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    let ep = EpisodeConfig {
        ball_pos: [(2.8 * 65536.0) as i32, 16384, (0.8 * 65536.0) as i32],
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 40,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            sense_noise_q: 120,
            ..ObjectPropsConfig::default()
        },
        m11,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let mut last_o = None;
    for _ in 0..10 {
        let (o, _, _) = host.step_drone(engine, DroneAction::default()).unwrap();
        last_o = Some(o);
    }
    // Strictly local forward echo ray `echo_ring[0]`: ~2.9m if door CLOSED, ~7.4m (back wall) if door OPEN!
    let d_m = last_o.unwrap().echo_ring[0] as f32 / 4096.0;
    ((d_m - 5.0) / 2.5).clamp(-1.5, 1.5)
}

fn execute_door_logic_shot(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    gate_mode: i32,
    set_a: bool,
    set_b: bool,
) -> (bool, bool) {
    let mut m11 = M11Config {
        enable: true,
        num_blocks: 2,
        door_enable: true,
        door_logic_mode: gate_mode,
        door_gap_x0: (-0.75 * 65536.0) as i32,
        door_gap_x1: (0.75 * 65536.0) as i32,
        door_wall_z: (3.50 * 65536.0) as i32,
        door_wall_h: (2.80 * 65536.0) as i32,
        sw_a_x: (-1.60 * 65536.0) as i32,
        sw_a_z: (2.00 * 65536.0) as i32,
        sw_b_x: (1.60 * 65536.0) as i32,
        sw_b_z: (2.00 * 65536.0) as i32,
        ..M11Config::default()
    };
    m11.blocks[0] = M11Block {
        x: if set_a { m11.sw_a_x } else { (-3.0 * 65536.0) as i32 },
        z: if set_a { m11.sw_a_z } else { (1.2 * 65536.0) as i32 },
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    m11.blocks[1] = M11Block {
        x: if set_b { m11.sw_b_x } else { (3.0 * 65536.0) as i32 },
        z: if set_b { m11.sw_b_z } else { (1.2 * 65536.0) as i32 },
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    let ep = EpisodeConfig {
        ball_pos: [0, 16384, (0.60 * 65536.0) as i32],
        ball_vel: [0, 0, (5.8 * 65536.0) as i32],
        goal_x: 0,
        goal_z: (5.20 * 65536.0) as i32,
        goal_radius: 49152,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        m11,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let mut hit = false;
    for _ in 0..38 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
        if host.host_eval_metrics().unwrap().hit_goal {
            hit = true;
        }
    }
    let opened = host.m11_status().unwrap()[3] != 0;
    (opened, hit)
}

fn run_task11c(engine: &WrelaEngine, seeds: usize) -> Vec<Task11CRow> {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 160usize;
    let n_test = 48usize;
    let mut accum: HashMap<(String, String), (f32, f32, f32, usize)> = HashMap::new();

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(11_300 + seed_idx as u64 * 997);
        let mut build_set = |n: usize, base: i32| -> Vec<DoorLogicSample> {
            (0..n)
                .map(|i| {
                    let g = (rng.next_u64() as usize) % 4;
                    let s0 = base + i as i32 * 3;
                    let p10 = probe_door_echo_state(engine, &mut host, g as i32, true, false, s0);
                    let p01 = probe_door_echo_state(engine, &mut host, g as i32, false, true, s0 + 1);
                    let p11 = probe_door_echo_state(engine, &mut host, g as i32, true, true, s0 + 2);
                    let sc0 = rng.uniform(-1.0, 1.0);
                    let sc1 = rng.uniform(-1.0, 1.0);
                    let sc2 = rng.uniform(-1.0, 1.0);
                    DoorLogicSample {
                        gate_mode: g,
                        feat_on: vec![p10, p01, p11, p10 * p01, p10 * p11, p01 * p11],
                        feat_off: vec![0.0; 6],
                        feat_scram: vec![sc0, sc1, sc2, sc0 * sc1, sc0 * sc2, sc1 * sc2],
                    }
                })
                .collect()
        };
        let train_s = build_set(n_train, 113_000 + seed_idx as i32 * 2000);
        let test_s = build_set(n_test, 913_000 + seed_idx as i32 * 2000);

        let tr_x: Vec<Vec<f32>> = train_s.iter().map(|s| s.feat_on.clone()).collect();
        // Target: [gate_logits(4), set_a, set_b]
        // Note: A=1, B=1 opens modes 0(A), 1(A&B), 2(A|B); A=1, B=0 opens mode 3(A&!B)!
        let tr_y: Vec<Vec<f32>> = train_s
            .iter()
            .map(|s| {
                let mut t = vec![-1.0f32; 6];
                t[s.gate_mode] = 1.0;
                t[4] = 1.0; // set_a = true
                t[5] = if s.gate_mode == 3 { -1.0 } else { 1.0 }; // set_b = false ONLY for A AND NOT B!
                t
            })
            .collect();

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = ModelConfig {
                in_dim: 6,
                hidden_dim: 64,
                out_dim: 6,
                max_ticks: 3,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = RecurrentModel::new(cfg, 113_500 + seed_idx as u64 * 29);
            let mut tr_rng = Rng::new(113_900 + seed_idx as u64 * 43);
            train_recurrent(&mut model, &tr_x, &tr_y, 70, 16, 0.009, 0.0018, &mut tr_rng);

            for (cname, mid) in [
                ("Probe Feedback ON", 0usize),
                ("Probe Feedback OFF", 1usize),
                ("SCRAMBLED", 2usize),
            ] {
                let mut g_ok = 0.0f32;
                let mut d_ok = 0.0f32;
                let mut h_ok = 0.0f32;
                for s in &test_s {
                    let f = match mid {
                        0 => &s.feat_on,
                        1 => &s.feat_off,
                        _ => &s.feat_scram,
                    };
                    let y = model.forward_with_budget(f, None, None).y;
                    let g_pred = argmax(&y[0..4]);
                    let set_a = y[4] > 0.0;
                    let set_b = y[5] > 0.0;
                    if g_pred == s.gate_mode {
                        g_ok += 1.0;
                    }
                    let (opened, hit) =
                        execute_door_logic_shot(engine, &mut host, s.gate_mode as i32, set_a, set_b);
                    if opened { d_ok += 1.0; }
                    if hit { h_ok += 1.0; }
                }
                let inv = 1.0 / (n_test as f32);
                let e = accum.entry((mname.to_string(), cname.to_string())).or_insert((0.0, 0.0, 0.0, 0));
                e.0 += 100.0 * g_ok * inv;
                e.1 += 100.0 * d_ok * inv;
                e.2 += 100.0 * h_ok * inv;
                e.3 += 1;
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Probe Feedback ON", "Probe Feedback OFF", "SCRAMBLED"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.3 as f32;
            rows.push(Task11CRow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                gate_acc_pct: e.0 / k,
                door_open_pct: e.1 / k,
                goal_hit_pct: e.2 / k,
            });
        }
    }
    rows
}

// ==================== VISUAL VERIFICATION PNG STILLS (`renders/m11_rich_world/`) ====================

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
            c.fill_rect(
                x0 + (px as i32) * scale,
                y0 + (py as i32) * scale,
                scale,
                scale,
                raw_pixel_rgb(mat[idx], shade[idx]),
            );
        }
    }
}

pub fn render_milestone11_stills(engine: &WrelaEngine) -> Result<Vec<String>, String> {
    let out_dir = Path::new("renders/m11_rich_world");
    let mut paths = Vec::new();
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;

    // ---------------- STILL 1: 01_multibody_magnus_billiards.png ----------------
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M11-01: MULTI-BODY BILLIARDS + MAGNUS SPIN CURVE (DT=1/64S)", [250, 204, 21], 2);

        // Run a real 4-ball + block + Magnus billiard rollout in world3d.wasm and record trajectories!
        let mut m11 = M11Config {
            enable: true,
            num_extra_balls: 3,
            num_blocks: 1,
            ball0_spin_y_q16: (3.2 * 65536.0) as i32,
            magnus_k_q16: 26214,
            ..M11Config::default()
        };
        m11.extra_balls[0] = M11ExtraBall {
            pos: [(0.45 * 65536.0) as i32, 16384, (3.20 * 65536.0) as i32],
            vel: [0, 0, 0],
            mass_q16: 65536,
            spin_y_q16: 0,
        };
        m11.extra_balls[1] = M11ExtraBall {
            pos: [(-1.60 * 65536.0) as i32, 16384, (3.80 * 65536.0) as i32],
            vel: [0, 0, 0],
            mass_q16: 65536,
            spin_y_q16: 0,
        };
        m11.extra_balls[2] = M11ExtraBall {
            pos: [(1.90 * 65536.0) as i32, 16384, (4.40 * 65536.0) as i32],
            vel: [0, 0, 0],
            mass_q16: 65536,
            spin_y_q16: 0,
        };
        m11.blocks[0] = M11Block {
            x: (-1.40 * 65536.0) as i32,
            z: (2.20 * 65536.0) as i32,
            half_w: 22938,
            height: 36045,
            ..M11Block::default()
        };
        let ep = EpisodeConfig {
            ball_pos: [(-0.40 * 65536.0) as i32, 16384, (1.20 * 65536.0) as i32],
            ball_vel: [(0.15 * 65536.0) as i32, 0, (6.5 * 65536.0) as i32],
            goal_x: (1.25 * 65536.0) as i32,
            goal_z: (5.20 * 65536.0) as i32,
            goal_radius: 52429,
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            restitution_q16: 62259,
            m11,
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
        let mut traj0 = Vec::new();
        let mut traj1 = Vec::new();
        let mut fov_mid = None;
        for t in 0..38 {
            let ws = host.host_world_state_for_rendering()?;
            let (eb, _) = host.host_read_m11_bodies()?;
            traj0.push((ws[0] as f32 / 65536.0, ws[2] as f32 / 65536.0));
            traj1.push((eb[0] as f32 / 65536.0, eb[2] as f32 / 65536.0));
            if t == 8 {
                host.set_fovea_aim(0, -3400)?;
                fov_mid = Some(host.render_fovea()?);
            }
            let _ = host.step_drone(engine, DroneAction::default())?;
        }
        // Also record straight zero-spin reference trajectory!
        let mut ep_ns = ep;
        ep_ns.m11.ball0_spin_y_q16 = 0;
        ep_ns.m11.num_extra_balls = 0;
        host.reset_drone(ep_ns, PerturbationConfig::default(), DronePerturbation::default())?;
        let mut traj_ns = Vec::new();
        for _ in 0..38 {
            let ws = host.host_world_state_for_rendering()?;
            traj_ns.push((ws[0] as f32 / 65536.0, ws[2] as f32 / 65536.0));
            let _ = host.step_drone(engine, DroneAction::default())?;
        }

        // Left: Crisp Top-Down XZ Arena Trajectory Map (460x440)
        let mx0 = 24;
        let my0 = 76;
        let mw = 460;
        let mh = 436;
        c.fill_rect(mx0 - 4, my0 - 24, mw + 8, mh + 28, [16, 22, 34]);
        c.stroke_rect(mx0 - 4, my0 - 24, mw + 8, mh + 28, [250, 204, 21]);
        c.draw_text(mx0 + 2, my0 - 18, "TOP-DOWN XZ: MAGNUS CURVE + BILLIARD", [250, 204, 21], 2);
        let map_xz = |x: f32, z: f32| -> (f32, f32) {
            let sx = mx0 as f32 + ((x + 4.0) / 8.0) * mw as f32;
            let sy = my0 as f32 + mh as f32 - (z / 8.0) * mh as f32;
            (sx, sy)
        };
        // Grid lines
        for g in 1..8 {
            let gx = mx0 + (mw * g) / 8;
            let gy = my0 + (mh * g) / 8;
            c.draw_line(gx as f32, my0 as f32, gx as f32, (my0 + mh) as f32, [24, 34, 52], 0);
            c.draw_line(mx0 as f32, gy as f32, (mx0 + mw) as f32, gy as f32, [24, 34, 52], 0);
        }
        // Goal cup
        let (gx, gy) = map_xz(1.25, 5.20);
        c.fill_circle(gx, gy, 32.0, [34, 197, 94], 0.35);
        c.fill_circle(gx, gy, 6.0, [34, 197, 94], 1.0);
        // Pushable block + extra balls 2,3
        let (bkx, bky) = map_xz(-1.40, 2.20);
        c.fill_rect((bkx - 16.0) as i32, (bky - 16.0) as i32, 32, 32, [168, 85, 247]);
        let (b2x, b2y) = map_xz(-1.60, 3.80);
        let (b3x, b3y) = map_xz(1.90, 4.40);
        c.fill_circle(b2x, b2y, 12.0, [148, 163, 184], 0.9);
        c.fill_circle(b3x, b3y, 12.0, [148, 163, 184], 0.9);

        // Zero-spin reference (gray line)
        for w in traj_ns.windows(2) {
            let (x0, y0) = map_xz(w[0].0, w[0].1);
            let (x1, y1) = map_xz(w[1].0, w[1].1);
            c.draw_line(x0, y0, x1, y1, [100, 116, 139], 1);
        }
        // Magnus cue ball 0 trajectory (bright yellow/orange)
        for w in traj0.windows(2) {
            let (x0, y0) = map_xz(w[0].0, w[0].1);
            let (x1, y1) = map_xz(w[1].0, w[1].1);
            c.draw_line(x0, y0, x1, y1, [250, 204, 21], 2);
        }
        // Struck target ball 1 trajectory (bright cyan/red)
        for w in traj1.windows(2) {
            let (x0, y0) = map_xz(w[0].0, w[0].1);
            let (x1, y1) = map_xz(w[1].0, w[1].1);
            c.draw_line(x0, y0, x1, y1, [239, 68, 68], 2);
        }
        let (s0x, s0y) = map_xz(traj0[0].0, traj0[0].1);
        let (s1x, s1y) = map_xz(traj1[0].0, traj1[0].1);
        c.fill_circle(s0x, s0y, 11.0, [250, 204, 21], 1.0);
        c.fill_circle(s1x, s1y, 11.0, [239, 68, 68], 1.0);

        // Right: Live 48x32 Fovea showing 4 balls + purple block + goal
        let fov = fov_mid.unwrap();
        draw_fovea_panel(
            &mut c,
            532,
            76,
            8, // 384x256
            &fov.mat,
            &fov.shade,
            "48X32 FOVEA (4 BALLS + BLOCK)",
            [56, 189, 248],
        );

        c.fill_rect(528, 356, 392, 158, [15, 23, 42]);
        c.stroke_rect(528, 356, 392, 158, [51, 65, 85]);
        c.draw_text(540, 370, "YELLOW = SPINNING CUE BALL (MAGNUS)", [250, 204, 21], 1);
        c.draw_text(540, 390, "GRAY   = ZERO-SPIN STRAIGHT REF", [148, 163, 184], 1);
        c.draw_text(540, 410, "RED    = DEFLECTED TARGET BALL 1", [239, 68, 68], 1);
        c.draw_text(540, 430, "GREEN  = GOAL CUP   PURPLE = BLOCK", [74, 222, 128], 1);
        c.draw_text(540, 456, "3 COMPILED .WRELA INNER SIM TIERS:", [56, 189, 248], 1);
        c.draw_text(540, 474, "T0 MINIMAL  T1 +MAGNUS  T2 FULL", [226, 232, 240], 1);
        c.draw_text(540, 492, "REAL WASMTIME FUEL METERING (0 DIV)", [74, 222, 128], 1);

        let p = out_dir.join("01_multibody_magnus_billiards.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    // ---------------- STILL 2: 02_diffusion_around_wall.png ----------------
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M11-02: 16X4X16 INTEGER 3D DIFFUSION WRAPPING AROUND SOLID WALL", [249, 115, 22], 2);

        let mut rng = Rng::new(777);
        let (mut ep, _) = build_diff_nav_ep(&mut rng, 777);
        // Force crisp LEFT open doorway gap [-2.8, -1.2]m with fire behind at (0.3m, 5.0m)!
        ep.m11.door_gap_x0 = (-2.80 * 65536.0) as i32;
        ep.m11.door_gap_x1 = (-1.20 * 65536.0) as i32;
        ep.obj_props.fire_x_q16 = (0.30 * 65536.0) as i32;
        ep.obj_props.odor_x_q16 = (0.30 * 65536.0) as i32;
        host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
        for _ in 0..10 {
            let _ = host.step_drone(engine, DroneAction::default())?;
        }
        host.step_diffusion(60)?;
        let (dh, ds) = host.host_read_diffusion_grids()?;

        let draw_grid = |c: &mut Canvas, gx0: i32, gy0: i32, cell: i32, grid: &[i32], is_heat: bool, title: &str, acc: [u8; 3]| {
            let gw = 16 * cell;
            let gh = 16 * cell;
            c.fill_rect(gx0 - 4, gy0 - 24, gw + 8, gh + 28, [16, 22, 34]);
            c.stroke_rect(gx0 - 4, gy0 - 24, gw + 8, gh + 28, acc);
            c.draw_text(gx0 + 2, gy0 - 18, title, acc, 2);
            let max_v = (0..256).map(|i| grid[i]).max().unwrap_or(1).max(1) as f32;
            for vz in 0..16 {
                for vx in 0..16 {
                    let val = grid[vz * 16 + vx];
                    // Solid wall at vz=6 except open left doorway vx in [2..6]
                    let is_wall = vz == 6 && !(2..=5).contains(&vx);
                    let col = if is_wall {
                        [95, 106, 124] // impermeable solid wall!
                    } else {
                        let t = (val as f32 / max_v).powf(0.45).clamp(0.0, 1.0);
                        if is_heat {
                            [(15.0 + t * 240.0) as u8, (12.0 + t * t * 210.0) as u8, (28.0 * (1.0 - t)) as u8]
                        } else {
                            [(14.0 + t * 40.0) as u8, (18.0 + t * 225.0) as u8, (30.0 + t * 140.0) as u8]
                        }
                    };
                    let py = gy0 + ((15 - vz) as i32) * cell;
                    let px = gx0 + (vx as i32) * cell;
                    c.fill_rect(px, py, cell - 1, cell - 1, col);
                }
            }
            // Mark drone start (0, 2.2m -> vx=8, vz=4) & safe bypass path through open LEFT gap!
            let dx = gx0 + 8 * cell + cell / 2;
            let dy = gy0 + (15 - 4) * cell + cell / 2;
            let gapx = gx0 + 4 * cell;
            let gapy = gy0 + (15 - 6) * cell + cell / 2;
            let endy = gy0 + (15 - 8) * cell + cell / 2;
            c.draw_line(dx as f32, dy as f32, gapx as f32, dy as f32, [56, 189, 248], 2);
            c.draw_line(gapx as f32, dy as f32, gapx as f32, endy as f32, [56, 189, 248], 2);
            c.fill_circle(dx as f32, dy as f32, 7.0, [56, 189, 248], 1.0);
            let _ = gapy;
        };

        draw_grid(&mut c, 36, 78, 24, &dh, true, "DIFF_HEAT (Y=0, 0-FLUX WALL)", [249, 115, 22]);
        draw_grid(&mut c, 520, 78, 24, &ds, false, "DIFF_SMELL (Y=0, WRAP GAP)", [74, 222, 128]);

        c.fill_rect(32, 474, 876, 48, [15, 23, 42]);
        c.stroke_rect(32, 474, 876, 48, [51, 65, 85]);
        c.draw_text(44, 484, "GRAY=IMPERMEABLE SOLID WALL (0 FLUX)   CYAN=PITCH-DARK DRONE FLIGHT THROUGH OPEN LEFT GAP", [226, 232, 240], 1);
        c.draw_text(44, 502, "SMOKE_BLIND=TRUE (0 OPTICAL VISION): AGENT NAVIGATES STRICTLY FROM LOCAL HULL SKIN + STEREO NOSTRILS!", [56, 189, 248], 1);

        let p = out_dir.join("02_diffusion_around_wall.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    // ---------------- STILL 3: 03_switches_and_door.png ----------------
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M11-03: PHYSICAL SWITCHES A/B + BOOLEAN SLIDING DOOR PUZZLE", [74, 222, 128], 2);

        let make_door_ep = |logic_mode: i32, set_a: bool, set_b: bool| -> EpisodeConfig {
            let mut m11 = M11Config {
                enable: true,
                num_blocks: 2,
                door_enable: true,
                door_logic_mode: logic_mode,
                door_gap_x0: (-0.75 * 65536.0) as i32,
                door_gap_x1: (0.75 * 65536.0) as i32,
                door_wall_z: (3.50 * 65536.0) as i32,
                door_wall_h: (2.60 * 65536.0) as i32,
                sw_a_x: (-1.40 * 65536.0) as i32,
                sw_a_z: (2.10 * 65536.0) as i32,
                sw_b_x: (1.40 * 65536.0) as i32,
                sw_b_z: (2.10 * 65536.0) as i32,
                ..M11Config::default()
            };
            m11.blocks[0] = M11Block {
                x: if set_a { m11.sw_a_x } else { (-2.6 * 65536.0) as i32 },
                z: if set_a { m11.sw_a_z } else { (1.5 * 65536.0) as i32 },
                half_w: 22938,
                height: 36045,
                ..M11Block::default()
            };
            m11.blocks[1] = M11Block {
                x: if set_b { m11.sw_b_x } else { (2.6 * 65536.0) as i32 },
                z: if set_b { m11.sw_b_z } else { (1.5 * 65536.0) as i32 },
                half_w: 22938,
                height: 36045,
                ..M11Block::default()
            };
            EpisodeConfig {
                ball_pos: [0, 16384, (1.60 * 65536.0) as i32],
                ball_vel: [0, 0, (4.8 * 65536.0) as i32],
                goal_x: 0,
                goal_z: (5.20 * 65536.0) as i32,
                goal_radius: 52429,
                barrier_x0: 0,
                barrier_x1: 0,
                barrier_y1: 0,
                barrier_z0: 0,
                ramp_x0: 0,
                ramp_x1: 0,
                ramp_slope_q16: 0,
                m11,
                ..EpisodeConfig::default()
            }
        };

        // Left: Door CLOSED (A=1, B=0 under `A AND B` -> red door blocks doorway!)
        host.reset_drone(make_door_ep(1, true, false), PerturbationConfig::default(), DronePerturbation::default())?;
        for _ in 0..10 {
            let _ = host.step_drone(engine, DroneAction::default())?;
        }
        host.set_fovea_aim(0, -1800)?;
        let fov_closed = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            24,
            78,
            9, // 432x288
            &fov_closed.mat,
            &fov_closed.shade,
            "DOOR CLOSED (A=1 B=0 UNDER A AND B)",
            [239, 68, 68],
        );

        // Right: Door OPEN (A=1, B=1 under `A AND B` -> door slid aside, ball flies into green goal!)
        host.reset_drone(make_door_ep(1, true, true), PerturbationConfig::default(), DronePerturbation::default())?;
        for _ in 0..18 {
            let _ = host.step_drone(engine, DroneAction::default())?;
        }
        host.set_fovea_aim(0, -1800)?;
        let fov_open = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            496,
            78,
            9, // 432x288
            &fov_open.mat,
            &fov_open.shade,
            "DOOR OPEN (A=1 B=1 -> BALL PASSES)",
            [74, 222, 128],
        );

        c.fill_rect(20, 396, 912, 120, [15, 23, 42]);
        c.stroke_rect(20, 396, 912, 120, [51, 65, 85]);
        c.draw_text(34, 412, "PHYSICAL CAUSAL LOGIC GATES IN WORLD3D.WRELA (0 FP / 0 DIV):", [248, 250, 252], 2);
        c.draw_text(34, 438, "MODE 0: A    MODE 1: A AND B    MODE 2: A OR B    MODE 3: A AND NOT B", [56, 189, 248], 2);
        c.draw_text(34, 464, "LEFT:  A=1, B=0 -> ORANGE/RED SLIDING DOOR BLOCKS BALL PHYSICALLY", [251, 146, 60], 2);
        c.draw_text(34, 490, "RIGHT: A=1, B=1 -> DOOR SLIDES ASIDE -> RED BALL ROLLS INTO GREEN GOAL!", [74, 222, 128], 2);

        let p = out_dir.join("03_switches_and_door.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    Ok(paths)
}

pub fn run_milestone11_suite(seeds: usize) -> Result<Milestone11Report, String> {
    let engine = WrelaEngine::new()?;
    let (task11a, task11a_wasm) = run_task11a(&engine, seeds);
    let task11b = run_task11b(&engine, seeds);
    let task11c = run_task11c(&engine, seeds);
    let _stills = render_milestone11_stills(&engine)?;
    Ok(Milestone11Report {
        seeds,
        task11a,
        task11a_wasm,
        task11b,
        task11c,
    })
}
