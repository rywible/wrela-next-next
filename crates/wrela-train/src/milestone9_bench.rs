//! Milestone 9 — Unified Causal Optics + 360-deg Range+Doppler Lidar + Real Learned Patch-Conv Encoder
//!
//! ZERO hand-coded ray centroids (`extract_ray_centroids` / `extract_keycap_ray_target` NEVER called!),
//! local-observation leaks, ZERO third-person chase camera in physical wall mirror task (`CurtainMode::Off`)!
//!
//! Benchmarks (3 seeds, FP32 vs 1.58-bit Ternary + VecSD vs W(F4) 0.6875 b/e + VecSD):
//!   - Task 9A: Unified Fire Light & Hard-Shadow Triangulation (Dark Room `ambient=0`, raw 48x32 RGBD fovea)
//!              Ablations: `Fire+Shadows ON` vs `Shadows OFF` vs `Fire OFF (Dark)`
//!   - Task 9B: Physical 1-Bounce Specular Wall Mirror (Gallup Self-Bend + Around-the-Corner Periscope, `CurtainMode::Off`)
//!              Ablations: `Mirror ON` vs `MATTE (0-bounce)` vs `SCRAMBLED`
//!   - Task 9C: 128-ray 360-deg Range+Doppler Lidar vs Standard 16x12 Eye (1-frame, 360-deg azimuth + 3D velocity + 0.5s impact)
//!              Head-to-Head: `16x12 Eye` vs `360 FMCW (Doppler OFF)` vs `360 Range+Doppler Lidar (Full)`
//!              + Pure SIMD128 `.Wrela` WASM Export (`0 FP / 0 DIV / 0 imports`, `0 LSB diff`!).
//!   - Visual Verification Stills (`renders/m9_optics/01..03_*.png`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    CurtainMode, DroneAction, DronePerturbation, EpisodeConfig, FmcwFrame, ObjectPropsConfig,
    OpticsConfig, PerturbationConfig, World3DHost, EYE_H, EYE_W, FMCW_AZ, FMCW_EL, FMCW_RAYS,
    FOVEA_H, FOVEA_W,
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
pub struct Task9ARow {
    pub model_name: String,
    pub condition: String,
    pub pos_mae_m: f32,
    pub x_mae_m: f32,
    pub y_mae_m: f32,
    pub z_mae_m: f32,
    pub within_25cm_pct: f32,
    pub direct_ball_px_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task9BRow {
    pub model_name: String,
    pub condition: String,
    pub bend_mae_cm: f32,
    pub corner_ball_mae_cm: f32,
    pub comp_hit_pct: f32,
    pub direct_ball_px_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task9CRow {
    pub model_name: String,
    pub modality: String,
    pub dir_mae_deg: f32,
    pub vel_mae_ms: f32,
    pub fut_05s_mae_m: f32,
    pub hit_60cm_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task9CWasmReport {
    pub wasm_bytes: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_0fp_0div_0imp: bool,
    pub verified_frames: usize,
    pub max_abs_lsb_diff: i32,
    pub dir_mae_deg: f32,
    pub vel_mae_ms: f32,
    pub fut_05s_mae_m: f32,
    pub hit_60cm_pct: f32,
    pub infer_ticks_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone9Report {
    pub seeds: usize,
    pub task9a: Vec<Task9ARow>,
    pub task9b: Vec<Task9BRow>,
    pub task9c: Vec<Task9CRow>,
    pub task9c_wasm: Task9CWasmReport,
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

// ==================== TASK 9A: UNIFIED FIRE LIGHT & HARD-SHADOW TRIANGULATION ====================

struct ShadowSample {
    ep: EpisodeConfig,
    ball_m: [f32; 3],
    target: Vec<f32>,
}

fn sample_task9a_scene(rng: &mut Rng, ep_seed: i32) -> ShadowSample {
    // Pitch-dark room lit ONLY by unified fire at (-1.20m, 0.75m, 2.40m).
    // Fovea steers to +39.5 deg right (+7200 BAM) looking strictly at the fire-lit right wall (x=+4.0m).
    // Hidden ball sits at x in [-0.45, +0.10], y in [0.68, 1.02], z in [2.75, 3.35] ->
    // 100% OUTSIDE direct fovea sightline (0 ball pixels!), casting a crisp dark hard shadow onto x=+4.0m!
    let bx = rng.uniform(-0.45, 0.10);
    let by = rng.uniform(0.68, 1.02);
    let bz = rng.uniform(2.75, 3.35);

    let ep = EpisodeConfig {
        ball_pos: [
            (bx * 65536.0) as i32,
            (by * 65536.0) as i32,
            (bz * 65536.0) as i32,
        ],
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: wrela_runtime::env3d::NoiseConfig {
            ep_seed,
            sensor_noise_q: 48,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            fire_x_q16: (-1.20 * 65536.0) as i32,
            fire_z_q16: (2.40 * 65536.0) as i32,
            fire_power_q16: (52.0 * 65536.0) as i32,
            fire_radius_q16: 55706,
            fire_updraft_q16: 655360,
            ..ObjectPropsConfig::default()
        },
        optics: OpticsConfig {
            ambient_mode: 1,
            ambient_q8: 0, // PITCH DARK ROOM!
            shadows_enabled: 1,
            fovea_yaw_off_bam: 7200, // +39.5 deg -> pure right wall (ball is 100% out of FOV!)
            fovea_pitch_off_bam: -600,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };

    // Normalized targets in roughly [-1, +1]
    let target = vec![
        (bx + 0.175) / 0.275,
        (by - 0.85) / 0.17,
        (bz - 3.05) / 0.30,
    ];
    ShadowSample {
        ep,
        ball_m: [bx, by, bz],
        target,
    }
}

fn capture_9a_fovea_patches(
    host: &mut World3DHost,
    sample: &ShadowSample,
    shadows_on: bool,
    fire_on: bool,
) -> (Vec<f32>, usize) {
    let mut ep = sample.ep;
    ep.optics.shadows_enabled = if shadows_on { 1 } else { 0 };
    if !fire_on {
        ep.obj_props.fire_power_q16 = 0;
    }
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let fov = host.render_fovea().unwrap();
    let direct_ball_px = fov.mat.iter().filter(|&&m| m == 4).count();
    let grid = encode_raw_rgbd_grid(&fov.mat, &fov.shade, &fov.depth, FOVEA_W, FOVEA_H);
    let patches = pack_raw_grid_to_patches(&grid, FOVEA_W, FOVEA_H, 4, 6, 4);
    (patches, direct_ball_px)
}

fn run_task9a(engine: &WrelaEngine, seeds: usize) -> Vec<Task9ARow> {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 320usize;
    let n_test = 64usize;

    let mut accum: HashMap<(String, String), (f32, f32, f32, f32, f32, f32, usize)> = HashMap::new();

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(9100 + seed_idx as u64 * 997);
        let train_samples: Vec<ShadowSample> = (0..n_train)
            .map(|i| sample_task9a_scene(&mut rng, 91_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<ShadowSample> = (0..n_test)
            .map(|i| sample_task9a_scene(&mut rng, 991_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        let mut train_x = Vec::with_capacity(n_train);
        let mut train_y = Vec::with_capacity(n_train);
        for s in &train_samples {
            let (px, bpx) = capture_9a_fovea_patches(&mut host, s, true, true);
            assert_eq!(bpx, 0, "Task 9A invariant violated: ball must be 100% outside direct fovea FOV!");
            train_x.push(px);
            train_y.push(s.target.clone());
        }

        let mut test_on = Vec::with_capacity(n_test);
        let mut test_noshad = Vec::with_capacity(n_test);
        let mut test_dark = Vec::with_capacity(n_test);
        let mut bpx_sum = 0usize;
        for s in &test_samples {
            let (p_on, b0) = capture_9a_fovea_patches(&mut host, s, true, true);
            let (p_ns, b1) = capture_9a_fovea_patches(&mut host, s, false, true);
            let (p_dk, b2) = capture_9a_fovea_patches(&mut host, s, false, false);
            bpx_sum += b0 + b1 + b2;
            test_on.push(p_on);
            test_noshad.push(p_ns);
            test_dark.push(p_dk);
        }
        let bpx_pct = 100.0 * (bpx_sum as f32) / ((n_test * 3 * FOVEA_W * FOVEA_H) as f32);

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = PatchConvConfig {
                grid_w: FOVEA_W,
                grid_h: FOVEA_H,
                in_c: 4,
                patch_w: 6,
                patch_h: 4,
                conv_c: 8,
                hidden_dim: 64,
                out_dim: 3,
                max_ticks: 2,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = PatchConvRecurrentModel::new(cfg, 910_000 + seed_idx as u64 * 17);
            let mut tr_rng = Rng::new(911_000 + seed_idx as u64 * 31);
            let (lr0, lr1) = if qmode == QuantMode::WF4 {
                (0.0055, 0.0012)
            } else {
                (0.006, 0.0015)
            };
            train_patch_conv(&mut model, &train_x, &train_y, 60, 16, lr0, lr1, &mut tr_rng);

            for (cname, tx) in [
                ("Fire+Shadows ON", &test_on),
                ("Shadows OFF", &test_noshad),
                ("Fire OFF (Dark)", &test_dark),
            ] {
                let preds = model.forward_batch(tx);
                let mut ex = 0.0f32;
                let mut ey = 0.0f32;
                let mut ez = 0.0f32;
                let mut ed = 0.0f32;
                let mut w25 = 0.0f32;
                for (p, s) in preds.iter().zip(test_samples.iter()) {
                    let px = p[0] * 0.275 - 0.175;
                    let py = p[1] * 0.17 + 0.85;
                    let pz = p[2] * 0.30 + 3.05;
                    let dx = (px - s.ball_m[0]).abs();
                    let dy = (py - s.ball_m[1]).abs();
                    let dz = (pz - s.ball_m[2]).abs();
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    ex += dx;
                    ey += dy;
                    ez += dz;
                    ed += dist;
                    if dist <= 0.25 {
                        w25 += 1.0;
                    }
                }
                let inv = 1.0 / (n_test as f32);
                let key = (mname.to_string(), cname.to_string());
                let e = accum.entry(key).or_insert((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0));
                e.0 += ed * inv;
                e.1 += ex * inv;
                e.2 += ey * inv;
                e.3 += ez * inv;
                e.4 += 100.0 * w25 * inv;
                e.5 += bpx_pct;
                e.6 += 1;
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Fire+Shadows ON", "Shadows OFF", "Fire OFF (Dark)"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.6 as f32;
            rows.push(Task9ARow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                pos_mae_m: e.0 / k,
                x_mae_m: e.1 / k,
                y_mae_m: e.2 / k,
                z_mae_m: e.3 / k,
                within_25cm_pct: e.4 / k,
                direct_ball_px_pct: e.5 / k,
            });
        }
    }
    rows
}

// ==================== TASK 9B: PHYSICAL 1-BOUNCE WALL MIRROR (GALLUP + PERISCOPE) ====================

struct MirrorSample {
    ep: EpisodeConfig,
    bend: DronePerturbation,
    nub_ox_m: f32,
    nub_oy_m: f32,
    ball_x_m: f32,
    ball_y_m: f32,
    target: Vec<f32>,
}

fn sample_task9b_scene(rng: &mut Rng, ep_seed: i32) -> MirrorSample {
    // CurtainMode::Off (ZERO third-person chase camera!).
    // Physical 1-bounce specular wall mirror at z=2.60m facing -Z.
    // Hidden bent stylus offset: nub_ox in [-0.28, +0.28]m, nub_oy in [-0.22, +0.22]m.
    // Hidden red ball sits BEHIND the drone at z=0.40m (outside direct forward FOV!),
    // side-offset x in [-1.00, -0.46] U [+0.46, +1.00]m, y in [1.05, 1.95]m ->
    // 100% visible ONLY via 1-bounce specular reflection off the wall mirror!
    let nub_ox = rng.uniform(-0.28, 0.28);
    let nub_oy = rng.uniform(-0.22, 0.22);
    let side = if (rng.next_u64() & 1) == 0 { -1.0 } else { 1.0 };
    let bx = side * rng.uniform(0.46, 1.00);
    let by = rng.uniform(1.05, 1.95);
    let bz = 0.40f32; // behind drone at z=0.60m -> 0 direct forward rays!

    let ep = EpisodeConfig {
        ball_pos: [
            (bx * 65536.0) as i32,
            (by * 65536.0) as i32,
            (bz * 65536.0) as i32,
        ],
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        noise: wrela_runtime::env3d::NoiseConfig {
            ep_seed,
            sensor_noise_q: 40,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        optics: OpticsConfig {
            mirror_mode: 1, // 1-bounce specular wall mirror
            mirror_axis: 0, // Z-plane
            mirror_plane_q16: (2.60 * 65536.0) as i32,
            mirror_u0_q16: (-1.45 * 65536.0) as i32,
            mirror_u1_q16: (1.45 * 65536.0) as i32,
            mirror_y0_q16: (0.55 * 65536.0) as i32,
            mirror_y1_q16: (2.45 * 65536.0) as i32,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let bend = DronePerturbation {
        nub_offset_x_q16: (nub_ox * 65536.0) as i32,
        nub_offset_y_q16: (nub_oy * 65536.0) as i32,
        thruster_bias_x_q16: 0,
    };
    let target = vec![
        nub_ox / 0.28,
        nub_oy / 0.22,
        bx / 1.00,
        (by - 1.50) / 0.45,
    ];
    MirrorSample {
        ep,
        bend,
        nub_ox_m: nub_ox,
        nub_oy_m: nub_oy,
        ball_x_m: bx,
        ball_y_m: by,
        target,
    }
}

fn capture_9b_fovea_patches(
    host: &mut World3DHost,
    sample: &MirrorSample,
    mirror_mode: i32,
) -> (Vec<f32>, usize) {
    let mut ep = sample.ep;
    ep.optics.mirror_mode = mirror_mode;
    let (obs, _) = host
        .reset_drone(ep, PerturbationConfig::default(), sample.bend)
        .unwrap();
    assert!(obs.curtain.is_none(), "Task 9B MUST run with CurtainMode::Off!");
    // In MATTE mode (0-bounce), check direct forward rays to ball (must be 0!)
    let fov = host.render_fovea().unwrap();
    let direct_ball = if mirror_mode == 2 {
        fov.mat.iter().filter(|&&m| m == 4).count()
    } else {
        0
    };
    let grid = encode_raw_rgbd_grid(&fov.mat, &fov.shade, &fov.depth, FOVEA_W, FOVEA_H);
    let patches = pack_raw_grid_to_patches(&grid, FOVEA_W, FOVEA_H, 4, 6, 4);
    (patches, direct_ball)
}

fn run_task9b(engine: &WrelaEngine, seeds: usize) -> Vec<Task9BRow> {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 360usize;
    let n_test = 64usize;

    let mut accum: HashMap<(String, String), (f32, f32, f32, f32, usize)> = HashMap::new();

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(9200 + seed_idx as u64 * 997);
        let train_samples: Vec<MirrorSample> = (0..n_train)
            .map(|i| sample_task9b_scene(&mut rng, 92_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<MirrorSample> = (0..n_test)
            .map(|i| sample_task9b_scene(&mut rng, 992_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        let mut train_x = Vec::with_capacity(n_train);
        let mut train_y = Vec::with_capacity(n_train);
        for s in &train_samples {
            let (px, _) = capture_9b_fovea_patches(&mut host, s, 1);
            train_x.push(px);
            train_y.push(s.target.clone());
        }

        let mut test_on = Vec::with_capacity(n_test);
        let mut test_matte = Vec::with_capacity(n_test);
        let mut matte_ball_sum = 0usize;
        for s in &test_samples {
            let (p_on, _) = capture_9b_fovea_patches(&mut host, s, 1);
            let (p_mt, db) = capture_9b_fovea_patches(&mut host, s, 2);
            assert_eq!(db, 0, "Task 9B invariant violated: behind-drone ball must have 0 direct rays!");
            matte_ball_sum += db;
            test_on.push(p_on);
            test_matte.push(p_mt);
        }
        // Scrambled control: cyclically permute valid mirror observations across unrelated episodes
        let test_scram: Vec<Vec<f32>> = (0..n_test)
            .map(|i| test_on[(i + 17) % n_test].clone())
            .collect();
        let db_pct = 100.0 * (matte_ball_sum as f32) / ((n_test * FOVEA_W * FOVEA_H) as f32);

        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = PatchConvConfig {
                grid_w: FOVEA_W,
                grid_h: FOVEA_H,
                in_c: 4,
                patch_w: 6,
                patch_h: 4,
                conv_c: 8,
                hidden_dim: 64,
                out_dim: 4,
                max_ticks: 2,
                min_ticks: 1,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.02,
            };
            let mut model = PatchConvRecurrentModel::new(cfg, 920_000 + seed_idx as u64 * 17);
            let mut tr_rng = Rng::new(921_000 + seed_idx as u64 * 31);
            let (lr0, lr1) = if qmode == QuantMode::WF4 {
                (0.0055, 0.0012)
            } else {
                (0.006, 0.0015)
            };
            train_patch_conv(&mut model, &train_x, &train_y, 60, 16, lr0, lr1, &mut tr_rng);

            for (cname, tx) in [
                ("Wall Mirror ON", &test_on),
                ("Mirror MATTE (0-b)", &test_matte),
                ("SCRAMBLED", &test_scram),
            ] {
                let preds = model.forward_batch(tx);
                let mut bend_err = 0.0f32;
                let mut ball_err = 0.0f32;
                let mut comp_hits = 0.0f32;
                for (p, s) in preds.iter().zip(test_samples.iter()) {
                    let pox = p[0] * 0.28;
                    let poy = p[1] * 0.22;
                    let pbx = p[2] * 1.00;
                    let pby = p[3] * 0.45 + 1.50;
                    let be = ((pox - s.nub_ox_m).powi(2) + (poy - s.nub_oy_m).powi(2)).sqrt();
                    let ce = ((pbx - s.ball_x_m).powi(2) + (pby - s.ball_y_m).powi(2)).sqrt();
                    bend_err += be * 100.0;
                    ball_err += ce * 100.0;
                    // Joint compensated accuracy: stylus bend within 8cm AND corner ball within 20cm!
                    if be <= 0.08 && ce <= 0.20 {
                        comp_hits += 1.0;
                    }
                }
                let inv = 1.0 / (n_test as f32);
                let key = (mname.to_string(), cname.to_string());
                let e = accum.entry(key).or_insert((0.0, 0.0, 0.0, 0.0, 0));
                e.0 += bend_err * inv;
                e.1 += ball_err * inv;
                e.2 += 100.0 * comp_hits * inv;
                e.3 += db_pct;
                e.4 += 1;
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for cname in ["Wall Mirror ON", "Mirror MATTE (0-b)", "SCRAMBLED"] {
            let e = accum[&(mname.to_string(), cname.to_string())];
            let k = e.4 as f32;
            rows.push(Task9BRow {
                model_name: mname.to_string(),
                condition: cname.to_string(),
                bend_mae_cm: e.0 / k,
                corner_ball_mae_cm: e.1 / k,
                comp_hit_pct: e.2 / k,
                direct_ball_px_pct: e.3 / k,
            });
        }
    }
    rows
}

// ==================== TASK 9C: 128-RAY 360-DEG RANGE+DOPPLER LIDAR VS STANDARD 16x12 EYE ====================

#[derive(Clone)]
struct FmcwSample {
    ep: EpisodeConfig,
    dir_xz: [f32; 2],
    vel_xz: [f32; 2],
    fut_xz: [f32; 2],
    target: Vec<f32>,
}

const DRONE_CENTER_Z_M: f32 = 3.80;

fn sample_task9c_scene(engine: &WrelaEngine, host: &mut World3DHost, rng: &mut Rng, ep_seed: i32) -> FmcwSample {
    // Drone sits at room center (0.0, 1.50m, 3.80m).
    // Ball spawns across FULL 360-deg azimuth (including beside & behind the drone!),
    // r in [1.50, 2.50]m, y in [1.20, 1.80]m, with strong radial + mild tangential velocity.
    let theta = rng.uniform(0.0, std::f32::consts::TAU);
    let r = rng.uniform(1.50, 2.50);
    let dx = theta.sin();
    let dz = theta.cos();
    let bx = r * dx;
    let bz = DRONE_CENTER_Z_M + r * dz;
    let by = rng.uniform(1.22, 1.78);

    // Predominantly radial velocity (+/- 5.5 m/s) + gentle tangential/vertical variation
    let v_rad = rng.uniform(-5.5, 5.5);
    let v_tan = rng.uniform(-1.0, 1.0);
    let vx = v_rad * dx - v_tan * dz;
    let vz = v_rad * dz + v_tan * dx;
    let vy = rng.uniform(-0.6, 0.8);

    let ep = EpisodeConfig {
        ball_pos: [
            (bx * 65536.0) as i32,
            (by * 65536.0) as i32,
            (bz * 65536.0) as i32,
        ],
        ball_vel: [
            (vx * 65536.0) as i32,
            (vy * 65536.0) as i32,
            (vz * 65536.0) as i32,
        ],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        gravity_y: -642908,
        wind_x: 0,
        noise: wrela_runtime::env3d::NoiseConfig {
            ep_seed,
            sensor_noise_q: 32,
            wind_gust_q: 0,
            cam_jitter_bam: 0,
        },
        obj_props: ObjectPropsConfig {
            drone_start_z_q16: (DRONE_CENTER_Z_M * 65536.0) as i32,
            sense_noise_q: 24,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };

    // Roll out 16 ticks (0.50 s) physically in world3d.wasm to get exact ground-truth future impact!
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..16 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
    }
    let em = host.host_eval_metrics().unwrap();
    let fx = em.ball_x as f32 / 65536.0;
    let fz = (em.ball_z as f32 / 65536.0) - DRONE_CENTER_Z_M;

    let target = vec![
        dx,
        dz,
        vx / 6.0,
        vz / 6.0,
        fx / 4.0,
        fz / 4.0,
    ];
    FmcwSample {
        ep,
        dir_xz: [dx, dz],
        vel_xz: [vx, vz],
        fut_xz: [fx, fz],
        target,
    }
}

fn encode_fmcw_raw_grid(f: &FmcwFrame) -> Vec<f32> {
    let mut grid = Vec::with_capacity(FMCW_RAYS * 8);
    for i in 0..FMCW_RAYS {
        let d_norm = ((f.depth[i] as f32) / 4096.0 / 8.0).clamp(0.0, 1.0);
        let dop_norm = ((f.doppler[i] as f32) / 4096.0 / 6.0).clamp(-1.0, 1.0);
        let mn = f.mat_norm[i];
        let mat = FmcwFrame::unpack_mat(mn);
        let norm = FmcwFrame::unpack_normal(mn);
        let sh = (FmcwFrame::unpack_shade(f.shade_ir[i]) as f32 / 255.0).clamp(0.0, 1.0);
        let ir = (FmcwFrame::unpack_ir(f.shade_ir[i]) as f32 / 4096.0).clamp(0.0, 1.0);
        let alb = material_rgb_albedo(mat);
        grid.push(d_norm);
        grid.push(dop_norm);
        grid.push(norm[0]);
        grid.push(norm[1]);
        grid.push(norm[2]);
        grid.push(alb[0] * sh);
        grid.push(alb[1] * sh);
        grid.push(ir);
    }
    grid
}

fn capture_9c_modalities(
    host: &mut World3DHost,
    sample: &FmcwSample,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    // Single 1-frame snapshot at t=0 (ZERO multi-frame optical flow!)
    let (obs, _) = host
        .reset_drone(sample.ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let eye_grid = encode_raw_rgbd_grid(&obs.eye_mat, &obs.eye_shade, &obs.eye_depth, EYE_W, EYE_H);
    let eye_patches = pack_raw_grid_to_patches(&eye_grid, EYE_W, EYE_H, 4, 2, 2);

    let fmcw_off = host.render_fmcw_360(false).unwrap();
    let fmcw_off_grid = encode_fmcw_raw_grid(&fmcw_off);
    let fmcw_off_patches = pack_raw_grid_to_patches(&fmcw_off_grid, FMCW_AZ, FMCW_EL, 8, 2, 2);

    let fmcw_on = host.render_fmcw_360(true).unwrap();
    let fmcw_on_grid = encode_fmcw_raw_grid(&fmcw_on);
    let fmcw_on_patches = pack_raw_grid_to_patches(&fmcw_on_grid, FMCW_AZ, FMCW_EL, 8, 2, 2);

    (eye_patches, fmcw_off_patches, fmcw_on_patches)
}

fn score_9c_predictions(preds: &[Vec<f32>], samples: &[FmcwSample]) -> (f32, f32, f32, f32) {
    let mut dir_deg = 0.0f32;
    let mut vel_mae = 0.0f32;
    let mut fut_mae = 0.0f32;
    let mut hits = 0.0f32;
    for (p, s) in preds.iter().zip(samples.iter()) {
        let pnorm = (p[0] * p[0] + p[1] * p[1]).sqrt().max(1e-5);
        let dot = ((p[0] / pnorm) * s.dir_xz[0] + (p[1] / pnorm) * s.dir_xz[1]).clamp(-1.0, 1.0);
        dir_deg += dot.acos().to_degrees();

        let dvx = p[2] * 6.0 - s.vel_xz[0];
        let dvz = p[3] * 6.0 - s.vel_xz[1];
        vel_mae += (dvx * dvx + dvz * dvz).sqrt();

        let dfx = p[4] * 4.0 - s.fut_xz[0];
        let dfz = p[5] * 4.0 - s.fut_xz[1];
        let fd = (dfx * dfx + dfz * dfz).sqrt();
        fut_mae += fd;
        if fd <= 0.60 {
            hits += 1.0;
        }
    }
    let inv = 1.0 / (samples.len().max(1) as f32);
    (dir_deg * inv, vel_mae * inv, fut_mae * inv, 100.0 * hits * inv)
}

fn run_task9c(engine: &WrelaEngine, seeds: usize) -> (Vec<Task9CRow>, Task9CWasmReport) {
    let mut host = World3DHost::new(engine, CurtainMode::Off).unwrap();
    let n_train = 560usize;
    let n_test = 80usize;

    let mut accum: HashMap<(String, String), (f32, f32, f32, f32, usize)> = HashMap::new();
    let mut best_ternary_wasm: Option<(PatchConvRecurrentModel, Vec<Vec<f32>>, Vec<FmcwSample>)> = None;

    for seed_idx in 0..seeds {
        let mut rng = Rng::new(9300 + seed_idx as u64 * 997);
        let train_samples: Vec<FmcwSample> = (0..n_train)
            .map(|i| sample_task9c_scene(engine, &mut host, &mut rng, 93_000 + (seed_idx * 1000 + i) as i32))
            .collect();
        let test_samples: Vec<FmcwSample> = (0..n_test)
            .map(|i| sample_task9c_scene(engine, &mut host, &mut rng, 993_000 + (seed_idx * 1000 + i) as i32))
            .collect();

        let mut tr_eye = Vec::with_capacity(n_train);
        let mut tr_off = Vec::with_capacity(n_train);
        let mut tr_on = Vec::with_capacity(n_train);
        let mut tr_y = Vec::with_capacity(n_train);
        for s in &train_samples {
            let (pe, po, pn) = capture_9c_modalities(&mut host, s);
            tr_eye.push(pe);
            tr_off.push(po);
            tr_on.push(pn);
            tr_y.push(s.target.clone());
        }

        let mut te_eye = Vec::with_capacity(n_test);
        let mut te_off = Vec::with_capacity(n_test);
        let mut te_on = Vec::with_capacity(n_test);
        for s in &test_samples {
            let (pe, po, pn) = capture_9c_modalities(&mut host, s);
            te_eye.push(pe);
            te_off.push(po);
            te_on.push(pn);
        }

        for (mname, qmode, use_vecsd) in model_specs() {
            let modalities = [
                ("Std 16x12 Eye", EYE_W, EYE_H, 4usize, &tr_eye, &te_eye),
                ("360 FMCW (Dop OFF)", FMCW_AZ, FMCW_EL, 8usize, &tr_off, &te_off),
                ("360 Range+Doppler Lidar (Full)", FMCW_AZ, FMCW_EL, 8usize, &tr_on, &te_on),
            ];
            for (mod_idx, (mod_name, gw, gh, ic, tx_tr, tx_te)) in modalities.iter().enumerate() {
                let cfg = PatchConvConfig {
                    grid_w: *gw,
                    grid_h: *gh,
                    in_c: *ic,
                    patch_w: 2,
                    patch_h: 2,
                    conv_c: 12,
                    hidden_dim: 96,
                    out_dim: 6,
                    max_ticks: 2,
                    min_ticks: 1,
                    quant_mode: qmode,
                    use_vecsd,
                    adaptive_ticks: false,
                    stop_delta_thresh: 0.02,
                };
                let mut model = PatchConvRecurrentModel::new(
                    cfg,
                    930_000 + seed_idx as u64 * 53 + mod_idx as u64 * 11,
                );
                let mut tr_rng = Rng::new(931_000 + seed_idx as u64 * 41 + mod_idx as u64 * 7);
                let (lr0, lr1) = if qmode == QuantMode::WF4 {
                    (0.0045, 0.0010)
                } else {
                    (0.0050, 0.0012)
                };
                train_patch_conv(&mut model, tx_tr, &tr_y, 75, 16, lr0, lr1, &mut tr_rng);

                let preds = model.forward_batch(tx_te);
                let (d_deg, v_mae, f_mae, h_pct) = score_9c_predictions(&preds, &test_samples);
                let key = (mname.to_string(), mod_name.to_string());
                let e = accum.entry(key).or_insert((0.0, 0.0, 0.0, 0.0, 0));
                e.0 += d_deg;
                e.1 += v_mae;
                e.2 += f_mae;
                e.3 += h_pct;
                e.4 += 1;

                if seed_idx == 0 && qmode == QuantMode::Ternary && mod_idx == 2 {
                    best_ternary_wasm = Some((model, (*tx_te).clone(), test_samples.clone()));
                }
            }
        }
    }

    let mut rows = Vec::new();
    for (mname, _, _) in model_specs() {
        for mod_name in ["Std 16x12 Eye", "360 FMCW (Dop OFF)", "360 Range+Doppler Lidar (Full)"] {
            let e = accum[&(mname.to_string(), mod_name.to_string())];
            let k = e.4 as f32;
            rows.push(Task9CRow {
                model_name: mname.to_string(),
                modality: mod_name.to_string(),
                dir_mae_deg: e.0 / k,
                vel_mae_ms: e.1 / k,
                fut_05s_mae_m: e.2 / k,
                hit_60cm_pct: e.3 / k,
            });
        }
    }

    // Export winning 1.58-bit Ternary 32x4 Range+Doppler Lidar Patch-Conv + Recurrent policy to pure SIMD128 .Wrela WASM!
    let (t_model, te_on, test_samples) = best_ternary_wasm.expect("ternary Range+Doppler Lidar model missing");
    let frozen = t_model.freeze_quantized();
    let (src, tables) = export_frozen_patch_conv_simd128_wrela(&frozen).expect("export 9C wasm");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let t0 = Instant::now();
    let compiled = compile_in_memory("fmcw_patch_conv.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile 9C wasm");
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
    let (w_dir, w_vel, w_fut, w_hit) = score_9c_predictions(&wasm_preds, &test_samples);

    // Measure 1-core pure-WASM Patch-Conv inference throughput
    let x0_q16: Vec<i32> = te_on[0].iter().map(|&v| f32_to_q16(v)).collect();
    cart.write_i32_buffer("patch_in", &x0_q16).unwrap();
    let bench_n = 2000usize;
    let tb0 = Instant::now();
    for _ in 0..bench_n {
        cart.set_fuel(50_000_000).unwrap();
        let _ = cart.call_i32("infer_policy", &[frozen.cfg.max_ticks as i32]).unwrap();
    }
    let infer_tps = bench_n as f64 / tb0.elapsed().as_secs_f64();

    let wasm_report = Task9CWasmReport {
        wasm_bytes: compiled.wasm_bytes.len(),
        table_bytes: tables.total_table_bytes(),
        compile_ms,
        audit_0fp_0div_0imp: audit_ok,
        verified_frames: te_on.len(),
        max_abs_lsb_diff: max_lsb,
        dir_mae_deg: w_dir,
        vel_mae_ms: w_vel,
        fut_05s_mae_m: w_fut,
        hit_60cm_pct: w_hit,
        infer_ticks_per_sec: infer_tps,
    };

    (rows, wasm_report)
}

// ==================== VISUAL VERIFICATION PNG STILLS (`renders/m9_optics/`) ====================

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

/// Render all 3 Milestone 9 visual verification PNG stills strictly from live `world3d.wasm` buffers!
pub fn render_milestone9_stills(engine: &WrelaEngine) -> Result<Vec<String>, String> {
    let out_dir = Path::new("renders/m9_optics");
    let mut paths = Vec::new();
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;

    // ---------------- STILL 1: 01_fire_hard_shadow.png ----------------
    // Show BOTH (left) dramatic dark-room fire + ball casting a crisp shadow onto the floor & wall,
    // AND (right) Task 9A's exact occluded-ball shadow-only fovea (Shadows ON vs Shadows OFF)!
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M9-01: UNIFIED FIRE EMITTER + REAL HARD SHADOW RAYS (DARK ROOM AMB=0)", [249, 115, 22], 2);

        // Left big fovea: wide view showing visible fire flame (mat=7), lit red ball (mat=4), and crisp hard shadow!
        let ep_vis = EpisodeConfig {
            ball_pos: [(0.15 * 65536.0) as i32, (0.62 * 65536.0) as i32, (3.25 * 65536.0) as i32],
            ball_vel: [0, 0, 0],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            obj_props: ObjectPropsConfig {
                fire_x_q16: (1.05 * 65536.0) as i32,
                fire_z_q16: (2.85 * 65536.0) as i32,
                fire_power_q16: (48.0 * 65536.0) as i32,
                fire_radius_q16: 55706,
                fire_updraft_q16: 655360,
                ..ObjectPropsConfig::default()
            },
            optics: OpticsConfig {
                ambient_mode: 1,
                ambient_q8: 0,
                shadows_enabled: 1,
                fovea_yaw_off_bam: 600,
                fovea_pitch_off_bam: -3400,
                ..OpticsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_vis, PerturbationConfig::default(), DronePerturbation::default())?;
        let fov_scene = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            24,
            78,
            10, // 480x320
            &fov_scene.mat,
            &fov_scene.shade,
            "48X32 FOVEA: FIRE + BALL + HARD SHADOW",
            [251, 146, 60],
        );

        // Top-right: Task 9A exact shadow-triangulation view (ball 100% out of FOV, crisp shadow dead-center on right wall!)
        let ep_9a_demo = EpisodeConfig {
            ball_pos: [(-0.15 * 65536.0) as i32, (0.94 * 65536.0) as i32, (3.00 * 65536.0) as i32],
            ball_vel: [0, 0, 0],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            obj_props: ObjectPropsConfig {
                fire_x_q16: (-1.20 * 65536.0) as i32,
                fire_z_q16: (2.40 * 65536.0) as i32,
                fire_power_q16: (52.0 * 65536.0) as i32,
                fire_radius_q16: 55706,
                fire_updraft_q16: 655360,
                ..ObjectPropsConfig::default()
            },
            optics: OpticsConfig {
                ambient_mode: 1,
                ambient_q8: 0,
                shadows_enabled: 1,
                fovea_yaw_off_bam: 7200,
                fovea_pitch_off_bam: -600,
                ..OpticsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_9a_demo, PerturbationConfig::default(), DronePerturbation::default())?;
        let fov_9a_on = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            78,
            8,
            &fov_9a_on.mat,
            &fov_9a_on.shade,
            "TASK 9A: SHADOW ON (0 BALL PX)",
            [56, 189, 248],
        );

        let mut opt_off = ep_9a_demo.optics;
        opt_off.shadows_enabled = 0;
        host.set_optics_cfg(opt_off)?;
        let fov_9a_off = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            378,
            4,
            &fov_9a_off.mat,
            &fov_9a_off.shade,
            "SHADOWS OFF",
            [148, 163, 184],
        );

        let mut ep_dk = ep_9a_demo;
        ep_dk.obj_props.fire_power_q16 = 0;
        host.reset_drone(ep_dk, PerturbationConfig::default(), DronePerturbation::default())?;
        let fov_9a_dk = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            754,
            378,
            4, // 192x128
            &fov_9a_dk.mat,
            &fov_9a_dk.shade,
            "FIRE OFF (DARK)",
            [239, 68, 68],
        );

        c.fill_rect(20, 420, 488, 96, [15, 23, 42]);
        c.stroke_rect(20, 420, 488, 96, [51, 65, 85]);
        c.draw_text(32, 434, "UNIFIED FIRE COUPLED TO ALL 5 PHENOMENA:", [248, 250, 252], 2);
        c.draw_text(32, 456, "1. VISIBLE FLAME  2. HARD SHADOW RAYS", [251, 146, 60], 2);
        c.draw_text(32, 476, "3. THERMAL + IR   4. CONVECTION UPDRAFT", [56, 189, 248], 2);
        c.draw_text(32, 496, "5. DOWNWIND SMOKE SMELL (0 FP / 0 DIV)", [74, 222, 128], 2);

        let p = out_dir.join("01_fire_hard_shadow.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    // ---------------- STILL 2: 02_physical_wall_mirror.png ----------------
    // Real 1-bounce first-person fovea looking into the physical wall mirror (`CurtainMode::Off`!)
    // showing reflected blue drone chassis + bent yellow stylus + around-the-corner red ball,
    // side-by-side with MATTE 0-bounce ablation + top-down optical bounce diagram!
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M9-02: PHYSICAL 1-BOUNCE SPECULAR WALL MIRROR (CURTAIN OFF)", [56, 189, 248], 2);

        let ep_m = EpisodeConfig {
            ball_pos: [(0.78 * 65536.0) as i32, (1.42 * 65536.0) as i32, (0.40 * 65536.0) as i32],
            ball_vel: [0, 0, 0],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            optics: OpticsConfig {
                mirror_mode: 1,
                mirror_axis: 0,
                mirror_plane_q16: (2.60 * 65536.0) as i32,
                mirror_u0_q16: (-1.35 * 65536.0) as i32,
                mirror_u1_q16: (1.35 * 65536.0) as i32,
                mirror_y0_q16: (0.70 * 65536.0) as i32,
                mirror_y1_q16: (2.30 * 65536.0) as i32,
                ..OpticsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        let bend = DronePerturbation {
            nub_offset_x_q16: (-0.25 * 65536.0) as i32, // clearly bent left!
            nub_offset_y_q16: (0.18 * 65536.0) as i32,  // and up!
            thruster_bias_x_q16: 0,
        };
        host.reset_drone(ep_m, PerturbationConfig::default(), bend)?;
        let fov_on = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            24,
            78,
            10, // 480x320
            &fov_on.mat,
            &fov_on.shade,
            "1-BOUNCE WALL MIRROR ON (FIRST-PERSON)",
            [56, 189, 248],
        );

        let mut opt_mt = ep_m.optics;
        opt_mt.mirror_mode = 2;
        host.set_optics_cfg(opt_mt)?;
        let fov_mt = host.render_fovea()?;
        draw_fovea_panel(
            &mut c,
            548,
            78,
            8, // 384x256
            &fov_mt.mat,
            &fov_mt.shade,
            "WALL MIRROR MATTE (0-BOUNCE)",
            [148, 163, 184],
        );

        // Top-down XZ optical ray-bounce schematic (bottom-right)
        let bx0 = 548;
        let by0 = 356;
        let bw = 384;
        let bh = 160;
        c.fill_rect(bx0 - 4, by0 - 4, bw + 8, bh + 8, [15, 23, 42]);
        c.stroke_rect(bx0 - 4, by0 - 4, bw + 8, bh + 8, [71, 85, 105]);
        c.draw_text(bx0 + 6, by0 + 4, "TOP-DOWN XZ 1-BOUNCE OPTICS", [226, 232, 240], 2);
        let map_xz = |x: f32, z: f32| -> (f32, f32) {
            let sx = bx0 as f32 + (x + 2.0) / 4.0 * bw as f32;
            let sy = by0 as f32 + bh as f32 - 14.0 - (z / 3.2) * (bh as f32 - 36.0);
            (sx, sy)
        };
        // Mirror plane z=2.6m
        let (m0x, m0y) = map_xz(-1.35, 2.60);
        let (m1x, m1y) = map_xz(1.35, 2.60);
        c.draw_line(m0x, m0y, m1x, m1y, [56, 189, 248], 3);
        // Drone at (0, 0.6), stylus at (-0.25, 1.05), ball behind drone at (+0.78, 0.40)
        let (dx, dy) = map_xz(0.0, 0.60);
        let (nx, ny) = map_xz(-0.25, 1.05);
        let (rx, ry) = map_xz(0.78, 0.40);
        // Specular reflection point for ball: z_m = 2.6 -> x_hit = 0.78 * (2.0 / 4.2) = 0.37m
        let (hx, hy) = map_xz(0.37, 2.60);
        c.draw_line(dx, dy, hx, hy, [250, 204, 21], 1);
        c.draw_line(hx, hy, rx, ry, [239, 68, 68], 1);
        // Self-reflection ray to bent stylus
        let (sx, sy) = map_xz(-0.14, 2.60);
        c.draw_line(dx, dy, sx, sy, [56, 189, 248], 1);
        c.draw_line(sx, sy, nx, ny, [250, 204, 21], 1);
        c.fill_circle(dx, dy, 8.0, [56, 189, 248], 1.0);
        c.fill_circle(nx, ny, 5.0, [250, 204, 21], 1.0);
        c.fill_circle(rx, ry, 7.0, [239, 68, 68], 1.0);

        c.fill_rect(20, 420, 488, 96, [15, 23, 42]);
        c.stroke_rect(20, 420, 488, 96, [51, 65, 85]);
        c.draw_text(32, 434, "ZERO THIRD-PERSON CAMERA (CURTAIN=OFF):", [248, 250, 252], 2);
        c.draw_text(32, 456, "BLUE=SELF CHASSIS  YELLOW=BENT STYLUS", [250, 204, 21], 2);
        c.draw_text(32, 476, "RED=BEHIND-DRONE BALL (Z=0.40M < 0.60M)", [239, 68, 68], 2);
        c.draw_text(32, 496, "EXACT INTEGER REFLECTION R=D-2(D.N)N", [74, 222, 128], 2);

        let p = out_dir.join("02_physical_wall_mirror.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    // ---------------- STILL 3: 03_360-deg lidar_fmcw_360.png ----------------
    // Unwrapped 32x4 360-deg FMCW Depth / Doppler Velocity / Surface Normal / Thermal IR heatmaps
    // + 16x12 Event-Change spike map from live world3d.wasm buffers!
    {
        let mut c = Canvas::new(960, 540, [9, 13, 22]);
        c.fill_rect(0, 0, 960, 42, [15, 23, 42]);
        c.draw_text(16, 12, "M9-03: 128-RAY 360-DEG RANGE+DOPPLER LIDAR VISION + EVENT STREAM", [74, 222, 128], 2);

        // Place fast approaching ball BEHIND-LEFT of drone (az ~ 225 deg!) + fire ahead-right!
        let ep_f = EpisodeConfig {
            ball_pos: [(-1.35 * 65536.0) as i32, (1.45 * 65536.0) as i32, (2.35 * 65536.0) as i32],
            ball_vel: [(3.8 * 65536.0) as i32, 0, (4.0 * 65536.0) as i32], // rushing directly TOWARD drone (-5.5 m/s Doppler!)
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            obj_props: ObjectPropsConfig {
                drone_start_z_q16: (3.80 * 65536.0) as i32,
                fire_x_q16: (1.40 * 65536.0) as i32,
                fire_z_q16: (5.80 * 65536.0) as i32,
                fire_power_q16: (36.0 * 65536.0) as i32,
                fire_radius_q16: 55706,
                ..ObjectPropsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_f, PerturbationConfig::default(), DronePerturbation::default())?;
        let fmcw = host.render_fmcw_360(true)?;

        // Draw 4 unwrapped 32x4 strips on left/top (cell = 18x18 -> 576x72 each!)
        let mut min_ir = i32::MAX;
        let mut max_ir = 1i32;
        for &si in &fmcw.shade_ir {
            let v = FmcwFrame::unpack_ir(si);
            if v < min_ir { min_ir = v; }
            if v > max_ir { max_ir = v; }
        }
        let ir_span = (max_ir - min_ir).max(1) as f32;
        let strip_x = 24;
        let cell_w = 18;
        let cell_h = 18;
        let strips: [(&str, [u8; 3], i32); 4] = [
            ("FMCW 360 DEPTH (Q12 METERS)", [56, 189, 248], 68),
            ("FMCW 360 RADIAL DOPPLER VELOCITY (BLUE=APPROACH RED=RECEDE)", [250, 204, 21], 178),
            ("FMCW 360 SURFACE NORMAL RGB + BALL/FIRE MATERIAL", [167, 139, 250], 288),
            ("FMCW 360 CO-REGISTERED THERMAL IR RADIANCE", [249, 115, 22], 398),
        ];

        for (s_idx, (title, accent, y0)) in strips.iter().enumerate() {
            let sw = (FMCW_AZ as i32) * cell_w;
            let sh = (FMCW_EL as i32) * cell_h;
            c.fill_rect(strip_x - 4, y0 - 20, sw + 8, sh + 24, [15, 23, 42]);
            c.stroke_rect(strip_x - 4, y0 - 20, sw + 8, sh + 24, *accent);
            c.draw_text(strip_x, y0 - 15, title, *accent, 1);
            for el in 0..FMCW_EL {
                for az in 0..FMCW_AZ {
                    let i = el * FMCW_AZ + az;
                    let col = match s_idx {
                        0 => {
                            let d = (fmcw.depth[i] as f32 / 4096.0).clamp(0.0, 7.0);
                            let t = (1.0 - d / 7.0).clamp(0.0, 1.0);
                            [(t * 40.0) as u8, (t * 210.0) as u8, (60.0 + t * 195.0) as u8]
                        }
                        1 => {
                            let dv = (fmcw.doppler[i] as f32 / 4096.0).clamp(-6.0, 6.0) / 6.0;
                            if dv < -0.05 {
                                let t = (-dv).min(1.0);
                                [20, (80.0 + t * 160.0) as u8, (120.0 + t * 135.0) as u8]
                            } else if dv > 0.05 {
                                let t = dv.min(1.0);
                                [(120.0 + t * 135.0) as u8, (60.0 * (1.0 - t)) as u8, 30]
                            } else {
                                [28, 36, 52]
                            }
                        }
                        2 => {
                            let mat = FmcwFrame::unpack_mat(fmcw.mat_norm[i]);
                            if mat == 4 {
                                [245, 55, 55]
                            } else if mat == 7 {
                                [255, 145, 25]
                            } else {
                                let n = FmcwFrame::unpack_normal(fmcw.mat_norm[i]);
                                [
                                    ((n[0] * 0.5 + 0.5) * 200.0) as u8,
                                    ((n[1] * 0.5 + 0.5) * 200.0) as u8,
                                    ((n[2] * 0.5 + 0.5) * 200.0) as u8,
                                ]
                            }
                        }
                        _ => {
                            let ir_raw = FmcwFrame::unpack_ir(fmcw.shade_ir[i]);
                            let ir = ((ir_raw - min_ir) as f32 / ir_span).clamp(0.0, 1.0);
                            [
                                (20.0 + ir * 235.0) as u8,
                                (12.0 + ir * ir * 210.0) as u8,
                                (48.0 * (1.0 - ir)) as u8,
                            ]
                        }
                    };
                    c.fill_rect(
                        strip_x + (az as i32) * cell_w,
                        y0 + (el as i32) * cell_h,
                        cell_w - 1,
                        cell_h - 1,
                        col,
                    );
                }
            }
        }
        c.draw_text(strip_x, 480, "AZIMUTH: 0 DEG (FWD) -> 90 (RIGHT) -> 180 (BEHIND) -> 270 (LEFT)", [148, 163, 184], 1);

        // Right column: live 16x12 Event-Change Stream on a fast moving ball across FOV!
        let ep_ev = EpisodeConfig {
            ball_pos: [(-0.4 * 65536.0) as i32, (1.40 * 65536.0) as i32, (2.60 * 65536.0) as i32],
            ball_vel: [(5.5 * 65536.0) as i32, 0, 0],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_ev, PerturbationConfig::default(), DronePerturbation::default())?;
        let (o_ev, _, _) = host.step_drone(engine, DroneAction::default())?;

        // Draw standard 16x12 Eye (top-right)
        let ex0 = 636;
        let ey0 = 78;
        let es = 18; // 288x216 -> wait: 16*18=288, 12*14=168
        let ew = (EYE_W as i32) * es;
        let eh = (EYE_H as i32) * 14;
        c.fill_rect(ex0 - 4, ey0 - 20, ew + 8, eh + 24, [15, 23, 42]);
        c.stroke_rect(ex0 - 4, ey0 - 20, ew + 8, eh + 24, [148, 163, 184]);
        c.draw_text(ex0, ey0 - 15, "STD 16X12 EYE (MOVING BALL)", [226, 232, 240], 1);
        for py in 0..EYE_H {
            for px in 0..EYE_W {
                let idx = py * EYE_W + px;
                c.fill_rect(
                    ex0 + (px as i32) * es,
                    ey0 + (py as i32) * 14,
                    es - 1,
                    13,
                    raw_pixel_rgb(o_ev.eye_mat[idx], o_ev.eye_shade[idx]),
                );
            }
        }

        // Draw 16x12 Event-Change Stream (bottom-right)
        let evy0 = 290;
        c.fill_rect(ex0 - 4, evy0 - 20, ew + 8, eh + 24, [15, 23, 42]);
        c.stroke_rect(ex0 - 4, evy0 - 20, ew + 8, eh + 24, [74, 222, 128]);
        c.draw_text(ex0, evy0 - 15, "EYE_EVENT STREAM (0 ON STATIC)", [74, 222, 128], 1);
        for py in 0..EYE_H {
            for px in 0..EYE_W {
                let idx = py * EYE_W + px;
                let ev = o_ev.eye_event[idx];
                let ev_d = ev >> 16;
                let ev_s = (ev & 0xFFFF) as i16 as i32;
                let col = if ev == 0 {
                    [16, 20, 30]
                } else if ev_d < 0 || ev_s > 0 {
                    [34, 235, 110] // positive onset spike
                } else {
                    [245, 70, 90] // negative offset spike
                };
                c.fill_rect(
                    ex0 + (px as i32) * es,
                    evy0 + (py as i32) * 14,
                    es - 1,
                    13,
                    col,
                );
            }
        }

        c.draw_text(ex0, 476, "GREEN=ONSET  RED=OFFSET  DARK=0", [148, 163, 184], 1);
        c.draw_text(ex0, 494, "BALL BEHIND DRONE SEEN ONLY BY", [250, 204, 21], 1);
        c.draw_text(ex0, 508, "360-DEG FMCW + 1-FRAME DOPPLER!", [74, 222, 128], 1);

        let p = out_dir.join("03_360-deg lidar_fmcw_360.png");
        write_png_rgb(&p, c.w, c.h, &c.rgb)?;
        paths.push(p.to_string_lossy().to_string());
    }

    Ok(paths)
}

/// Run the complete Milestone 9 benchmark suite across `seeds` seeds + render visual verification stills.
pub fn run_milestone9_suite(seeds: usize) -> Result<Milestone9Report, String> {
    let engine = WrelaEngine::new()?;
    let task9a = run_task9a(&engine, seeds);
    let task9b = run_task9b(&engine, seeds);
    let (task9c, task9c_wasm) = run_task9c(&engine, seeds);
    let _stills = render_milestone9_stills(&engine)?;
    Ok(Milestone9Report {
        seeds,
        task9a,
        task9b,
        task9c,
        task9c_wasm,
    })
}
