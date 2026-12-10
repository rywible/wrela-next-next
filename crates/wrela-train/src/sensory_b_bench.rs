//! Milestone 7 (Phase B) — Multi-Modal Physical, Non-Human, & Digital Sensory Benchmarks
//!
//! Strictly local, zero oracle leaks, independent counter-based `fmix32` jitter,
//! independent `SenseSwitch::{On, Off, Scrambled}` causal ablations across FP32,
//! 1.58-bit Ternary + `VecSD`, and `W(F4)` (`0.6875 b/e`, `H = 64`):
//!   - **Task 7A:** Occluded Bounce Acoustics + World Bit-Flux (`Audio+BitFlux ON/OFF/SCRAMBLED`)
//!   - **Task 7B:** Pitch-Dark / Optical Smoke Room Echolocation + Stereo Smell (`Echo+Smell ON/OFF/SCRAMBLED`)
//!   - **Task 7C:** Active Local Vector-Field Mapping -> Structural `.Wrela` Equation Synthesis (`Field ON/OFF/SCRAMBLED`)
//!   - **Task 7D:** Digital Compute / Fuel-Budget Metacognition under `-2` Risk (`Compute ON/OFF/SCRAMBLED`)
//!   - **Export:** Frozen Multi-Modal 1.58-bit Ternary SIMD128 `.Wrela` Policy (`0 FP / 0 DIV / 0 imports`, `0 LSB diff`).

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    extract_ray_centroids, AgentAction, CurtainMode, DroneAction, DronePerturbation, EpisodeConfig,
    InnerSimParams, InnerWrelaComputer, NoiseConfig, ObjectPropsConfig, PerturbationConfig,
    PhysicsLaw, SenseSwitch, SensoryBusConfig, World3DHost,
};
use wrela_runtime::WrelaEngine;
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::benchmarks::{plan_shot_in_inner_sim, run_outer_irreversible_shot, train_supervised};
use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task7ARow {
    pub model_name: String,
    pub sense_mode: String,
    pub loc_mae_m: f32,
    pub rest_mae: f32,
    pub motion_acc_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task7BRow {
    pub model_name: String,
    pub sense_mode: String,
    pub nav_clear_pct: f32,
    pub wind_dir_acc_pct: f32,
    pub odor_mae_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task7CRow {
    pub model_name: String,
    pub sense_mode: String,
    pub law_acc_pct: f32,
    pub goal_hit_pct: f32,
    pub mean_err_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task7DRow {
    pub model_name: String,
    pub sense_mode: String,
    pub deadline_ok_pct: f32,
    pub hit_pct: f32,
    pub abstain_pct: f32,
    pub net_utility: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiModalExportReport {
    pub wasm_bytes: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_ok: bool,
    pub max_abs_lsb_diff: i32,
    pub samples_checked: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone7Report {
    pub seeds: Vec<u64>,
    pub task7a: Vec<Task7ARow>,
    pub task7b: Vec<Task7BRow>,
    pub task7c: Vec<Task7CRow>,
    pub task7d: Vec<Task7DRow>,
    pub frozen_export: MultiModalExportReport,
}

// ==================================== TASK 7A ====================================

fn sample_task7a_episode(rng: &mut Rng, ep_seed: i32) -> (EpisodeConfig, bool) {
    let active = (rng.next_u64() & 3) != 0; // 75% occluded bounce, 25% static silence
    let bx_m = rng.uniform(-2.0, 2.0);
    let bz_m = rng.uniform(2.8, 5.2);
    let rest = rng.uniform(0.35, 0.92);
    let ep = EpisodeConfig {
        ball_pos: [
            (bx_m * 65536.0) as i32,
            if active { 78643 } else { 16384 },
            (bz_m * 65536.0) as i32,
        ],
        ball_vel: [0, if active { -196608 } else { 0 }, 0],
        barrier_x0: -229376,
        barrier_x1: 229376,
        barrier_y1: 210000, // 3.2m opaque wall — 100% occludes ball!
        barrier_z0: 131072, // z = 2.0m
        gravity_y: if active { -642908 } else { 0 },
        wind_x: 0,
        restitution_q16: (rest * 65536.0) as i32,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 80,
            ..NoiseConfig::default()
        },
        obj_props: ObjectPropsConfig {
            sense_noise_q: 140,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    (ep, active)
}

fn observe_task7a(host: &mut World3DHost, ep: EpisodeConfig) -> Result<Vec<f32>, String> {
    host.reset(ep, PerturbationConfig::default())?;
    let mut peak_a = [0i32; 8];
    let mut peak_e = 0i32;
    let mut max_imu = 0i32;
    for _ in 0..20 {
        let o = host.step(AgentAction::default())?;
        let e = o.audio[0] + o.audio[1];
        if o.audio[7] != 0 && e > peak_e {
            peak_e = e;
            peak_a = o.audio;
        }
        max_imu = max_imu.max(o.field[6].abs() + o.field[8].abs());
    }
    Ok(vec![
        peak_a[0] as f32 / 4096.0,
        peak_a[1] as f32 / 4096.0,
        peak_a[2] as f32 / 128.0,  // ITD
        peak_a[3] as f32 / 512.0,  // arrival delay
        peak_a[4] as f32 / 4096.0, // pitch / hardness -> restitution!
        peak_a[5] as f32 / 3.0,
        peak_a[6] as f32 / 1024.0, // R - L stereo amp diff
        peak_a[7] as f32,
        max_imu as f32 / 65536.0,
        0.0,
    ])
}

// ==================================== TASK 7B ====================================

fn sample_task7b_episode(rng: &mut Rng, ep_seed: i32) -> (EpisodeConfig, bool) {
    // Pitch-dark / heavy optical smoke room!
    let block_left = (rng.next_u64() & 1) == 0;
    let (bx0, bx1) = if block_left {
        (-229376, -13107) // Left blocked (-3.5 .. -0.2m), Right clear!
    } else {
        (13107, 229376) // Right blocked (+0.2 .. +3.5m), Left clear!
    };
    let w_dir = if (rng.next_u64() & 2) == 0 { 1.0 } else { -1.0 };
    let wind_m = w_dir * rng.uniform(1.6, 2.8);
    let odor_x_m = rng.uniform(-1.4, 1.4);

    let ep = EpisodeConfig {
        barrier_x0: bx0,
        barrier_x1: bx1,
        barrier_y1: 163840,
        barrier_z0: 131072, // z = 2.0m
        wind_x: (wind_m * 65536.0) as i32,
        noise: NoiseConfig {
            ep_seed,
            ..NoiseConfig::default()
        },
        obj_props: ObjectPropsConfig {
            odor_x_q16: (odor_x_m * 65536.0) as i32,
            odor_z_q16: 78643, // z = 1.2m
            odor_strength_q16: 1310720,
            odor_kind: 0,
            smoke_blind: true, // 100% optical vision blinded!
            sense_noise_q: 120,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    (ep, block_left)
}

fn observe_task7b(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    ep: EpisodeConfig,
) -> Result<Vec<f32>, String> {
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
    let mut feat = Vec::with_capacity(40);
    // Sample 360-deg echo ring & stereo smell at 2 short lateral hover probes (x=-1.1m, x=+1.1m, y=0.28m, z=1.1m)
    // Low altitude y=0.28m keeps echo & flight clear of the wall-mounted console (y>=0.55m) while facing the floor-to-2.5m barrier!
    for &wx in &[-1.10f32, 1.10f32] {
        let mut last_o = None;
        for _ in 0..24 {
            let dp = host.drone_proprio()?;
            let ax = (((wx - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let ay = (((0.28 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let az = (((1.10 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let (o, _, _) = host.step_drone(
                engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )?;
            last_o = Some(o);
        }
        let o = last_o.unwrap();
        for k in 0..16 {
            feat.push(o.echo_ring[k] as f32 / 16384.0);
        }
        feat.push(o.smell[0] as f32 / 4096.0);
        feat.push(o.smell[1] as f32 / 4096.0);
        feat.push((o.smell[1] - o.smell[0]) as f32 / 1024.0); // stereo nostril gradient!
        feat.push((o.smell[0] + o.smell[1]) as f32 / 8192.0);
    }
    debug_assert_eq!(feat.len(), 40);
    Ok(feat)
}

// ==================================== TASK 7C ====================================

fn sample_task7c_episode(rng: &mut Rng, ep_seed: i32, kind: usize) -> EpisodeConfig {
    // 3 invisible structural force-field laws (NO passive ball drop — vision alone sees only stationary goal!)
    //   kind 0 = CentralAttractor (law 2)
    //   kind 1 = WindShearWall (law 3)
    //   kind 2 = ThermalUpdraft (law 0 + fire updraft column)
    let gx_m = rng.uniform(-1.3, 1.3);
    let gz_m = rng.uniform(4.4, 6.0);
    let mut ep = EpisodeConfig {
        ball_pos: [0, 65536, 65536],
        ball_vel: [0, 0, 0],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 49152,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        gravity_y: -642908,
        wind_x: 0,
        restitution_q16: 49152,
        drag_q16: 65208,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 100,
            ..NoiseConfig::default()
        },
        obj_props: ObjectPropsConfig {
            sense_noise_q: 100,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    match kind {
        0 => {
            ep.law = PhysicsLaw::CentralAttractor;
            ep.law_param0 = (rng.uniform(5.2, 7.8) * 65536.0) as i32;
            ep.law_param1 = (rng.uniform(-1.1, 1.1) * 65536.0) as i32;
        }
        1 => {
            ep.law = PhysicsLaw::WindShearWall;
            let sgn = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            ep.law_param0 = (sgn * rng.uniform(5.0, 7.4) * 65536.0) as i32;
        }
        _ => {
            ep.law = PhysicsLaw::LinearDrag;
            ep.obj_props.fire_x_q16 = (rng.uniform(-0.7, 0.7) * 65536.0) as i32;
            ep.obj_props.fire_z_q16 = (rng.uniform(2.6, 3.4) * 65536.0) as i32;
            ep.obj_props.fire_power_q16 = 1_310_720;
            ep.obj_props.fire_radius_q16 = 65536;
            ep.obj_props.fire_updraft_q16 = (rng.uniform(14.0, 22.0) * 65536.0) as i32;
        }
    }
    ep
}

/// Physically fly the drone along 3 room waypoints reading ONLY `field_out[0..6]` at its own
/// 3D body position + stationary goal rays (ZERO passive ball drop, local-observation).
fn active_field_sweep(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    ep: EpisodeConfig,
) -> Result<Vec<f32>, String> {
    let (obs0, _) = host.reset_drone(
        ep,
        PerturbationConfig::default(),
        DronePerturbation::default(),
    )?;
    let (_, gf) = extract_ray_centroids(&obs0);
    let waypoints = [
        (0.0f32, 1.20f32, 1.20f32),
        (0.95f32, 1.20f32, 2.20f32),
        (0.0f32, 1.20f32, 3.10f32),
    ];
    let mut feat = Vec::with_capacity(22);
    for &(wx, wy, wz) in &waypoints {
        let mut last_o = obs0.clone();
        for _ in 0..24 {
            let dp = host.drone_proprio()?;
            let ax = (((wx - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let ay = (((wy - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let az = (((wz - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let (o, _, _) = host.step_drone(
                engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )?;
            last_o = o;
        }
        // Record local wind_x, local updraft_y, local force_x, local force_z (strictly at drone pos!)
        feat.push(last_o.field[0] as f32 / 524288.0);
        feat.push(last_o.field[1] as f32 / 1310720.0);
        feat.push(last_o.field[3] as f32 / 524288.0);
        feat.push(last_o.field[5] as f32 / 524288.0);
    }
    // Add shear-difference cue (far wind - near wind) & goal rays -> total 20 dims (pad 0 -> 20)
    let shear_diff = feat[8] - feat[0];
    let force_mag = feat[2].abs() + feat[6].abs() + feat[10].abs();
    let updraft_max = feat[1].max(feat[5]).max(feat[9]);
    feat.push(shear_diff);
    feat.push(force_mag);
    feat.push(updraft_max);
    feat.push(feat[3] - feat[11]); // dFz/dz gradient!
    feat.extend_from_slice(&gf);
    debug_assert_eq!(feat.len(), 20);
    Ok(feat)
}

// ==================================== TASK 7D ====================================

/// Plan a shot inside the inner `.Wrela` simulator under a specific rollout count budget tier:
/// tier 0 = 6 rollouts, tier 1 = 12 rollouts, tier 2 = 24 rollouts, tier 3 = 57 rollouts.
/// Returns `(yaw, pitch, speed, best_dist_q16, used_rollouts)`.
fn plan_shot_with_tier(
    inner: &mut InnerWrelaComputer,
    tier: usize,
) -> Result<(i32, i32, i32, i32, usize), String> {
    let mut best = (0i32, 3600i32, 376832i32);
    let mut best_d = i32::MAX;
    let mut used = 0usize;
    let (yaws, pitches, speeds): (&[i32], &[i32], &[i32]) = match tier {
        0 => (&[-2800, 0, 2800], &[3600], &[330000, 430000]), // 6 rollouts (coarse)
        1 => (&[-3600, -1200, 1200, 3600], &[3600], &[310000, 380000, 450000]), // 12 rollouts
        2 => (&[-4200, -2100, 0, 2100, 4200], &[2800, 4200], &[310000, 390000, 460000]), // 24 rollouts
        _ => (&[-4500, -2250, 0, 2250, 4500], &[2400, 3800, 5200], &[294912, 376832, 458752]), // 45 + 12 refine = 57
    };
    let max_coarse = if tier == 2 { 24 } else { 100 };
    'outer: for &y in yaws {
        for &p in pitches {
            for &s in speeds {
                let r = inner.simulate_shot(y, p, s, 56)?;
                used += 1;
                if r.min_goal_dist_q16 < best_d {
                    best_d = r.min_goal_dist_q16;
                    best = (y, p, s);
                }
                if used >= max_coarse {
                    break 'outer;
                }
            }
        }
    }
    if tier >= 3 {
        let (cy, cp, cs) = best;
        for dy in [-900i32, 0, 900] {
            for dp in [-500i32, 500] {
                for ds in [-32768i32, 32768] {
                    let r = inner.simulate_shot(
                        cy + dy,
                        (cp + dp).clamp(1200, 7000),
                        (cs + ds).clamp(220000, 560000),
                        56,
                    )?;
                    used += 1;
                    if r.min_goal_dist_q16 < best_d {
                        best_d = r.min_goal_dist_q16;
                        best = (
                            cy + dy,
                            (cp + dp).clamp(1200, 7000),
                            (cs + ds).clamp(220000, 560000),
                        );
                    }
                }
            }
        }
    }
    Ok((best.0, best.1, best.2, best_d, used))
}

/// Run all Milestone 7 (Phase B) Vision-Blind Benchmarks + Multi-Modal Frozen Ternary Export!
pub fn run_milestone7_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<Milestone7Report, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let model_specs: [(&str, QuantMode, bool); 3] = [
        ("FP32 Baseline (H=64)", QuantMode::Fp32, false),
        ("WrelaCustom Ternary (1.58 b/e + VecSD, H=64)", QuantMode::Ternary, true),
        ("WrelaCustom W(F4) (0.6875 b/e + VecSD, H=64)", QuantMode::WF4, true),
    ];

    // ===================== TASK 7A: Occluded Audio + Bit-Flux =====================
    let mut r7a_tr = Rng::new(70_101);
    let mut r7a_te = Rng::new(79_101);
    host.sensory_cfg = SensoryBusConfig::default();
    let mut x7a_tr = Vec::with_capacity(160);
    let mut y7a_tr = Vec::with_capacity(160);
    for i in 0..160 {
        let (ep, act) = sample_task7a_episode(&mut r7a_tr, 70_100 + i as i32);
        x7a_tr.push(observe_task7a(&mut host, ep)?);
        y7a_tr.push(vec![
            (ep.ball_pos[0] as f32 / 65536.0) / 2.5,
            (ep.ball_pos[2] as f32 / 65536.0 - 4.0) / 1.5,
            (ep.restitution_q16 as f32 / 65536.0 - 0.6) / 0.35,
            if act { 1.0 } else { 0.0 },
        ]);
    }
    let test7a: Vec<_> = (0..24)
        .map(|i| sample_task7a_episode(&mut r7a_te, 79_100 + i as i32))
        .collect();
    let mut x7a_te: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            audio: *sw,
            ..SensoryBusConfig::default()
        };
        for &(ep, _) in &test7a {
            x7a_te[si].push(observe_task7a(&mut host, ep)?);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task7a = Vec::new();
    for (mname, qmode, use_vecsd) in model_specs {
        let mut loc_err = [0.0f32; 3];
        let mut rest_err = [0.0f32; 3];
        let mut act_cnt = [0usize; 3];
        let mut mot_ok = [0usize; 3];
        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 10,
                hidden_dim: 64,
                out_dim: 4,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut m = RecurrentModel::new(cfg, seed + 1701);
            train_supervised(&mut m, &x7a_tr, &y7a_tr, 70, 16, 0.006, seed + 1701);
            for si in 0..3 {
                for (ei, &(ep, act)) in test7a.iter().enumerate() {
                    let o = m.forward_with_budget(&x7a_te[si][ei], None, None);
                    if (o.y[3] >= 0.5) == act {
                        mot_ok[si] += 1;
                    }
                    if act {
                        let px = o.y[0] * 2.5;
                        let pz = o.y[1] * 1.5 + 4.0;
                        let tx = ep.ball_pos[0] as f32 / 65536.0;
                        let tz = ep.ball_pos[2] as f32 / 65536.0;
                        loc_err[si] += ((px - tx).powi(2) + (pz - tz).powi(2)).sqrt();
                        let pr = (o.y[2] * 0.35 + 0.6).clamp(0.2, 0.99);
                        let tr = ep.restitution_q16 as f32 / 65536.0;
                        rest_err[si] += (pr - tr).abs();
                        act_cnt[si] += 1;
                    }
                }
            }
        }
        let tot = (seeds.len() * test7a.len()) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            let ac = act_cnt[si].max(1) as f32;
            task7a.push(Task7ARow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                loc_mae_m: loc_err[si] / ac,
                rest_mae: rest_err[si] / ac,
                motion_acc_pct: 100.0 * (mot_ok[si] as f32) / tot,
            });
        }
    }

    // ===================== TASK 7B: Dark/Smoky Echo + Smell =====================
    let mut r7b_tr = Rng::new(71_201);
    let mut r7b_te = Rng::new(79_201);
    host.sensory_cfg = SensoryBusConfig::default();
    let mut x7b_tr = Vec::with_capacity(140);
    let mut y7b_tr = Vec::with_capacity(140);
    for i in 0..140 {
        let (ep, block_left) = sample_task7b_episode(&mut r7b_tr, 71_200 + i as i32);
        x7b_tr.push(observe_task7b(engine, &mut host, ep)?);
        y7b_tr.push(vec![
            if block_left { 1.0 } else { -1.0 }, // +1 = fly Right, -1 = fly Left
            if ep.wind_x >= 0 { 1.0 } else { -1.0 },
            (ep.obj_props.odor_x_q16 as f32 / 65536.0) / 1.5,
        ]);
    }
    let test7b: Vec<_> = (0..24)
        .map(|i| sample_task7b_episode(&mut r7b_te, 79_200 + i as i32))
        .collect();
    let mut x7b_te: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            echo: *sw,
            smell: *sw,
            ..SensoryBusConfig::default()
        };
        for &(ep, _) in &test7b {
            x7b_te[si].push(observe_task7b(engine, &mut host, ep)?);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task7b = Vec::new();
    for (mname, qmode, use_vecsd) in model_specs {
        let mut nav_ok = [0usize; 3];
        let mut wind_ok = [0usize; 3];
        let mut odor_err = [0.0f32; 3];
        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 40,
                hidden_dim: 64,
                out_dim: 3,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut m = RecurrentModel::new(cfg, seed + 1801);
            train_supervised(&mut m, &x7b_tr, &y7b_tr, 70, 16, 0.006, seed + 1801);
            for si in 0..3 {
                for (ei, &(ep, _block_left)) in test7b.iter().enumerate() {
                    let o = m.forward_with_budget(&x7b_te[si][ei], None, None);
                    // [M7-2] Physically fly the drone forward through the chosen side (x = +/-1.15m -> z = 2.65m)
                    // inside world3d.wasm with smoke_blind=true and verify physical clearance (z > 2.35m, 0 bumps)!
                    let chose_right = o.y[0] >= 0.0;
                    let lane_x = if chose_right { 1.15f32 } else { -1.15f32 };
                    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
                    // Stage 1: align laterally & low (y=0.28m, z=1.15m) before advancing through barrier plane
                    for _ in 0..22 {
                        let dp = host.drone_proprio()?;
                        let ax = (((lane_x - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let ay = (((0.28 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let az = (((1.15 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let _ = host.step_drone(
                            engine,
                            DroneAction {
                                thrust_x_q16: ax,
                                thrust_y_q16: ay,
                                thrust_z_q16: az,
                                ..DroneAction::default()
                            },
                        )?;
                    }
                    // Stage 2: fly physically forward past barrier at z=2.0m toward z=2.65m!
                    let mut bumped = false;
                    let mut max_z = 0.0f32;
                    for _ in 0..28 {
                        let dp = host.drone_proprio()?;
                        let ax = (((lane_x - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let ay = (((0.28 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let az = (((2.65 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let (ob, dp2, _) = host.step_drone(
                            engine,
                            DroneAction {
                                thrust_x_q16: ax,
                                thrust_y_q16: ay,
                                thrust_z_q16: az,
                                ..DroneAction::default()
                            },
                        )?;
                        if ob.touch[4] != 0 || ob.touch[5] != 0 || ob.touch[6] != 0 {
                            bumped = true;
                        }
                        max_z = max_z.max(dp2.pos[2] as f32 / 65536.0);
                    }
                    if !bumped && max_z > 2.35 {
                        nav_ok[si] += 1;
                    }
                    if (o.y[1] >= 0.0) == (ep.wind_x >= 0) {
                        wind_ok[si] += 1;
                    }
                    let pred_ox = (o.y[2] * 1.5).clamp(-2.0, 2.0);
                    let true_ox = ep.obj_props.odor_x_q16 as f32 / 65536.0;
                    odor_err[si] += (pred_ox - true_ox).abs();
                }
            }
        }
        let tot = (seeds.len() * test7b.len()) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            task7b.push(Task7BRow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                nav_clear_pct: 100.0 * (nav_ok[si] as f32) / tot,
                wind_dir_acc_pct: 100.0 * (wind_ok[si] as f32) / tot,
                odor_mae_m: odor_err[si] / tot,
            });
        }
    }

    // ===================== TASK 7C: Active Field-Mapping -> Inner .Wrela =====================
    let mut r7c_tr = Rng::new(72_301);
    let mut r7c_te = Rng::new(79_301);
    host.sensory_cfg = SensoryBusConfig::default();
    let mut x7c_tr = Vec::with_capacity(180);
    let mut y7c_tr = Vec::with_capacity(180);
    for i in 0..180 {
        let kind = i % 3;
        let ep = sample_task7c_episode(&mut r7c_tr, 72_300 + i as i32, kind);
        x7c_tr.push(active_field_sweep(engine, &mut host, ep)?);
        let mut ty = vec![0.0f32; 8];
        ty[kind] = 1.0;
        ty[3] = match kind {
            0 => (ep.law_param0 as f32 / 65536.0) / 8.0,
            1 => (ep.law_param0 as f32 / 65536.0) / 8.0,
            _ => (ep.obj_props.fire_updraft_q16 as f32 / 65536.0) / 24.0,
        };
        ty[4] = match kind {
            0 => (ep.law_param1 as f32 / 65536.0) / 1.5,
            2 => (ep.obj_props.fire_x_q16 as f32 / 65536.0) / 1.5,
            _ => 0.0,
        };
        ty[5] = if kind == 2 {
            (ep.obj_props.fire_z_q16 as f32 / 65536.0 - 3.0) / 1.0
        } else {
            0.0
        };
        ty[6] = (ep.goal_x as f32 / 65536.0) / 2.0;
        ty[7] = (ep.goal_z as f32 / 65536.0 - 5.2) / 1.5;
        y7c_tr.push(ty);
    }
    let test7c: Vec<_> = (0..24)
        .map(|i| {
            let kind = i % 3;
            (sample_task7c_episode(&mut r7c_te, 79_300 + i as i32, kind), kind)
        })
        .collect();
    let mut x7c_te: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            field: *sw,
            ..SensoryBusConfig::default()
        };
        for &(ep, _) in &test7c {
            x7c_te[si].push(active_field_sweep(engine, &mut host, ep)?);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task7c = Vec::new();
    let mut saved_ternary_7c: Option<RecurrentModel> = None;

    for (mname, qmode, use_vecsd) in model_specs {
        let mut law_ok = [0usize; 3];
        let mut hits = [0usize; 3];
        let mut err_sum = [0.0f32; 3];

        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 20,
                hidden_dim: 64,
                out_dim: 8,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut m = RecurrentModel::new(cfg, seed + 1901);
            train_supervised(&mut m, &x7c_tr, &y7c_tr, 75, 16, 0.006, seed + 1901);

            for si in 0..3 {
                for (ei, &(ep, true_kind)) in test7c.iter().enumerate() {
                    let o = m.forward_with_budget(&x7c_te[si][ei], None, None);
                    let pred_kind = if o.y[0] >= o.y[1] && o.y[0] >= o.y[2] {
                        0
                    } else if o.y[1] >= o.y[2] {
                        1
                    } else {
                        2
                    };
                    if pred_kind == true_kind {
                        law_ok[si] += 1;
                    }
                    let mut sp = InnerSimParams {
                        gravity_y: ep.gravity_y,
                        wind_x: 0,
                        restitution_q16: 44_564, // neutral 0.68 prior (zero oracle ep.restitution_q16)
                        drag_q16: ep.drag_q16,
                        goal_x: ((o.y[6] * 2.0).clamp(-2.0, 2.0) * 65536.0) as i32,
                        goal_z: ((o.y[7] * 1.5 + 5.2).clamp(3.6, 7.0) * 65536.0) as i32,
                        goal_radius: ep.goal_radius,
                        ..InnerSimParams::default()
                    };
                    match pred_kind {
                        0 => {
                            sp.law = PhysicsLaw::CentralAttractor;
                            sp.law_param0 = ((o.y[3] * 8.0).clamp(1.0, 10.0) * 65536.0) as i32;
                            sp.law_param1 = ((o.y[4] * 1.5).clamp(-1.8, 1.8) * 65536.0) as i32;
                        }
                        1 => {
                            sp.law = PhysicsLaw::WindShearWall;
                            sp.law_param0 = ((o.y[3] * 8.0).clamp(-9.5, 9.5) * 65536.0) as i32;
                        }
                        _ => {
                            sp.law = PhysicsLaw::LinearDrag;
                            sp.fire_x_q16 = ((o.y[4] * 1.5).clamp(-1.5, 1.5) * 65536.0) as i32;
                            sp.fire_z_q16 = ((o.y[5] * 1.0 + 3.0).clamp(2.0, 4.2) * 65536.0) as i32;
                            sp.fire_radius_q16 = 65536;
                            sp.fire_updraft_q16 = ((o.y[3] * 24.0).clamp(0.0, 28.0) * 65536.0) as i32;
                        }
                    }
                    let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                    let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                    let (d, h) = run_outer_irreversible_shot(
                        &mut host,
                        ep,
                        PerturbationConfig::default(),
                        sy,
                        spitch,
                        sspd,
                    )?;
                    err_sum[si] += d;
                    if h {
                        hits[si] += 1;
                    }
                }
            }
            if qmode == QuantMode::Ternary && saved_ternary_7c.is_none() {
                saved_ternary_7c = Some(m);
            }
        }
        let tot = (seeds.len() * test7c.len()) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            task7c.push(Task7CRow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                law_acc_pct: 100.0 * (law_ok[si] as f32) / tot,
                goal_hit_pct: 100.0 * (hits[si] as f32) / tot,
                mean_err_m: err_sum[si] / tot,
            });
        }
    }

    // ===================== TASK 7D: Compute / Fuel-Budget Metacognition =====================
    let mut r7d_tr = Rng::new(73_401);
    let mut r7d_te = Rng::new(79_401);
    let budgets = [6i32, 12, 24, 60];

    let sample_7d = |rng: &mut Rng, ep_seed: i32| {
        let b_idx = (rng.next_u64() as usize) % budgets.len();
        let b = budgets[b_idx];
        let ep = EpisodeConfig {
            goal_x: (rng.uniform(-1.8, 1.8) * 65536.0) as i32,
            goal_z: (rng.uniform(3.8, 6.4) * 65536.0) as i32,
            goal_radius: 22938, // 0.35 m tight precision target — coarse 6-rollout grid cannot trivially solve!
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            gravity_y: (rng.uniform(-12.5, -7.0) * 65536.0) as i32,
            wind_x: (rng.uniform(-3.0, 3.0) * 65536.0) as i32,
            noise: NoiseConfig {
                ep_seed,
                ..NoiseConfig::default()
            },
            obj_props: ObjectPropsConfig {
                compute_rollout_budget: b,
                ..ObjectPropsConfig::default()
            },
            ..EpisodeConfig::default()
        };
        (ep, b_idx, b)
    };

    host.sensory_cfg = SensoryBusConfig::default();
    let mut x7d_tr = Vec::with_capacity(140);
    let mut y7d_tr = Vec::with_capacity(140);
    for i in 0..140 {
        let (ep, b_idx, _) = sample_7d(&mut r7d_tr, 73_400 + i as i32);
        let o = host.reset(ep, PerturbationConfig::default())?;
        let (_, gf) = extract_ray_centroids(&o);
        // Honest compute features ONLY (ZERO hidden tick_budget_override or compute_rollout_budget!)
        x7d_tr.push(vec![
            gf[0],
            gf[2],
            o.compute[0] as f32 / 50_000.0,
            o.compute[1] as f32 / 32.0,
            o.compute[2] as f32 / 5000.0,
            0.0,
        ]);
        let mut ty = vec![0.0f32; 4];
        ty[b_idx] = 1.0;
        y7d_tr.push(ty);
    }
    let test7d: Vec<_> = (0..24)
        .map(|i| sample_7d(&mut r7d_te, 79_400 + i as i32))
        .collect();
    let mut x7d_te: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            compute: *sw,
            ..SensoryBusConfig::default()
        };
        for &(ep, _, _) in &test7d {
            let o = host.reset(ep, PerturbationConfig::default())?;
            let (_, gf) = extract_ray_centroids(&o);
            x7d_te[si].push(vec![
                gf[0],
                gf[2],
                o.compute[0] as f32 / 50_000.0,
                o.compute[1] as f32 / 32.0,
                o.compute[2] as f32 / 5000.0,
                0.0,
            ]);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task7d = Vec::new();
    for (mname, qmode, use_vecsd) in model_specs {
        let mut dl_ok = [0usize; 3];
        let mut hits = [0usize; 3];
        let mut abstains = [0usize; 3];
        let mut util_sum = [0.0f32; 3];
        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 6,
                hidden_dim: 64,
                out_dim: 4,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut m = RecurrentModel::new(cfg, seed + 2001);
            train_supervised(&mut m, &x7d_tr, &y7d_tr, 65, 16, 0.008, seed + 2001);
            for si in 0..3 {
                for (ei, &(ep, _, true_budget)) in test7d.iter().enumerate() {
                    let o = m.forward_with_budget(&x7d_te[si][ei], None, None);
                    let mut tier = 0usize;
                    let mut best_v = o.y[0];
                    for k in 1..4 {
                        if o.y[k] > best_v {
                            best_v = o.y[k];
                            tier = k;
                        }
                    }
                    // Estimate goal position strictly from observed ray centroids + nominal physics prior
                    // (A5 audit fix: local-observation ep.gravity_y / ep.wind_x / ep.goal_x / ep.goal_z!)
                    let obs_gx_m = (x7d_te[si][ei][0] * x7d_te[si][ei][1] * 6.4).clamp(-2.0, 2.0);
                    let obs_gz_m = (x7d_te[si][ei][1] * 8.0 + 0.6).clamp(3.2, 6.4);
                    let sp = InnerSimParams {
                        gravity_y: -642253, // nominal -9.8 m/s^2 prior (zero oracle ep.gravity_y)
                        wind_x: 0,          // neutral prior (zero oracle ep.wind_x)
                        restitution_q16: 44564,
                        drag_q16: 65012,
                        goal_x: (obs_gx_m * 65536.0) as i32,
                        goal_z: (obs_gz_m * 65536.0) as i32,
                        goal_radius: 45875,
                        ..InnerSimParams::default()
                    };
                    let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                    let (sy, spitch, sspd, best_d, used_rollouts) = plan_shot_with_tier(&mut sim, tier)?;
                    if (used_rollouts as i32) <= true_budget {
                        dl_ok[si] += 1;
                        if best_d <= ep.goal_radius {
                            let (_, h) = run_outer_irreversible_shot(
                                &mut host,
                                ep,
                                PerturbationConfig::default(),
                                sy,
                                spitch,
                                sspd,
                            )?;
                            if h {
                                hits[si] += 1;
                                util_sum[si] += 1.0;
                            } else {
                                util_sum[si] -= 2.0;
                            }
                        } else {
                            // Risk-averse abstention (0.0) when budgeted search did not verify a hit!
                            abstains[si] += 1;
                        }
                    } else {
                        // Hard fuel deadline exceeded -> -2.0 timeout penalty!
                        util_sum[si] -= 2.0;
                    }
                }
            }
        }
        let tot = (seeds.len() * test7d.len()) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            task7d.push(Task7DRow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                deadline_ok_pct: 100.0 * (dl_ok[si] as f32) / tot,
                hit_pct: 100.0 * (hits[si] as f32) / tot,
                abstain_pct: 100.0 * (abstains[si] as f32) / tot,
                net_utility: util_sum[si] / tot,
            });
        }
    }

    // ===================== FROZEN MULTI-MODAL 1.58-BIT TERNARY `.WRELA` EXPORT =====================
    let tern_m = saved_ternary_7c.expect("Ternary 7C model trained");
    let frozen = tern_m.freeze_quantized();
    let (src, tables) = export_frozen_policy_simd128_wrela(&frozen)?;
    let tc = Instant::now();
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("multimodal_ternary.Wrela", &src, &HashMap::new(), &opts)?;
    let compile_ms = tc.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled.audit.as_ref().map(|a| a.is_compliant()).unwrap_or(false);
    let mut cart = engine.load_compiled(&compiled, 50_000_000)?;
    tables.load_into_cartridge(&mut cart)?;

    let mut max_diff = 0i32;
    for feat in &x7c_te[0] {
        let obs_q16: Vec<i32> = feat.iter().map(|&v| f32_to_q16(v)).collect();
        let (ref_out, _) = eval_frozen_q16_reference(&frozen, &obs_q16, Some(4));
        cart.set_fuel(50_000_000)?;
        cart.write_i32_buffer("obs_in", &obs_q16)?;
        let _ = cart.call_i32("infer_policy", &[4])?;
        let wasm_out = cart.read_i32_buffer("act_out")?;
        for (a, b) in wasm_out.iter().zip(ref_out.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
    }

    Ok(Milestone7Report {
        seeds: seeds.to_vec(),
        task7a,
        task7b,
        task7c,
        task7d,
        frozen_export: MultiModalExportReport {
            wasm_bytes: compiled.wasm_bytes.len(),
            table_bytes: tables.total_table_bytes(),
            compile_ms,
            audit_ok,
            max_abs_lsb_diff: max_diff,
            samples_checked: x7c_te[0].len(),
        },
    })
}
