//! Run 66 Item 1 — Structural Inner-Sim Editing (Equation Discovery Benchmark)
//!
//! Tests whether an embodied agent observing ONLY noisy 16x12 raycast eye frames
//! (local-observation leaks!) can discover WHICH structural physics law governs the room:
//!   - Law 0: `LinearDrag`       (uniform wind + linear air drag)
//!   - Law 1: `QuadraticDrag`    (nonlinear aerodynamic drag `-k_quad * v * |v|`)
//!   - Law 2: `CentralAttractor` (localized mid-room spring/magnetic attractor at `(ax, 3.5m)`)
//!   - Law 3: `WindShearWall`    (piecewise spatial wind-shear flipping sign at `z = 2.6m`)
//!
//! The agent must **compose actual `.Wrela` force-law source code** (`generate_inner_sim_wrela`),
//! compile & audit it in-process (`0 FP, 0 DIV, 0 imports`), and plan a 1-shot irreversible shot.
//!
//! Causal ablations on identical held-out episodes:
//!   1. No Inner Sim (Direct Policy — FP32 & Ternary)
//!   2. Parameter-Only Calibration (Fixed `LinearDrag` equation, tuned scalar constants)
//!   3. Structural Equation Discovery ON (FP32, Ternary 1.58 b/e, W(F4) 0.6875 b/e).

use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    extract_ray_centroids, AgentAction, AgentObservation, CurtainMode, EpisodeConfig,
    InnerSimParams, InnerWrelaComputer, NoiseConfig, PerturbationConfig, PhysicsLaw, World3DHost,
};
use wrela_runtime::WrelaEngine;

use crate::benchmarks::{
    estimate_ball_xz_from_eyes, plan_shot_in_inner_sim, run_outer_irreversible_shot,
    train_supervised,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

const ALL_LAWS: [PhysicsLaw; 4] = [
    PhysicsLaw::LinearDrag,
    PhysicsLaw::QuadraticDrag,
    PhysicsLaw::CentralAttractor,
    PhysicsLaw::WindShearWall,
];

fn sample_structural_episode(rng: &mut Rng, ep_seed: i32, law: PhysicsLaw) -> EpisodeConfig {
    let gx_m = rng.uniform(-1.5, 1.5);
    let gz_m = rng.uniform(4.2, 6.2);
    let grav_m = rng.uniform(-11.2, -7.8);
    let rest = rng.uniform(0.60, 0.84);

    // Passive probe trajectory sweeps across z = 1.3m .. ~4.5m so all 4 structural laws
    // produce distinct kinematic signatures in the 6 rendered 16x12 eye frames!
    let bx0_m = rng.uniform(-0.55, 0.55);
    let by0_m = rng.uniform(1.75, 2.25);
    let bz0_m = rng.uniform(1.25, 1.55);
    let bvx_m = rng.uniform(-0.65, 0.65);
    let bvy_m = rng.uniform(1.1, 1.7);
    let bvz_m = rng.uniform(2.7, 3.5);

    let (wind_m, p0, p1) = match law {
        PhysicsLaw::LinearDrag => (rng.uniform(-2.0, 2.0), 0, 0),
        PhysicsLaw::QuadraticDrag => {
            let k_quad = rng.uniform(0.22, 0.36);
            (rng.uniform(-0.6, 0.6), (k_quad * 65536.0) as i32, 0)
        }
        PhysicsLaw::CentralAttractor => {
            let k_attr = rng.uniform(5.2, 8.0);
            let ax = rng.uniform(-1.15, 1.15);
            (0.0, (k_attr * 65536.0) as i32, (ax * 65536.0) as i32)
        }
        PhysicsLaw::WindShearWall => {
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let shear = sign * rng.uniform(5.2, 7.6);
            (0.0, (shear * 65536.0) as i32, 0)
        }
    };

    EpisodeConfig {
        ball_pos: [
            (bx0_m * 65536.0) as i32,
            (by0_m * 65536.0) as i32,
            (bz0_m * 65536.0) as i32,
        ],
        ball_vel: [
            (bvx_m * 65536.0) as i32,
            (bvy_m * 65536.0) as i32,
            (bvz_m * 65536.0) as i32,
        ],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 45875, // 0.70 m target cup
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        gravity_y: (grav_m * 65536.0) as i32,
        wind_x: (wind_m * 65536.0) as i32,
        restitution_q16: (rest * 65536.0) as i32,
        drag_q16: 65208,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 160,
            wind_gust_q: 20000,
            cam_jitter_bam: 80,
        },
        law,
        law_param0: p0,
        law_param1: p1,
        ..EpisodeConfig::default()
    }
}

fn collect_passive_6frames(
    host: &mut World3DHost,
    ep: EpisodeConfig,
) -> Result<Vec<AgentObservation>, String> {
    let obs0 = host.reset(ep, PerturbationConfig::default())?;
    let mut frames = vec![obs0];
    for t in 1..=28 {
        let obs = host.step(AgentAction::default())?;
        if matches!(t, 5 | 10 | 16 | 22 | 28) {
            frames.push(obs);
        }
    }
    Ok(frames)
}

/// Strictly honest 40-dim raycast-only sequence encoder across 6 passive probe frames
/// (local-observation coordinates! All kinematic & spatial cues derived strictly from 16x12 rays).
pub fn encode_structural_6frames(frames: &[AgentObservation]) -> Vec<f32> {
    assert!(frames.len() >= 6);
    let mut feat = Vec::with_capacity(40);
    let mut bc = [[0.0f32; 4]; 6];
    let mut bxz = [[0.0f32; 2]; 6];
    let mut goal_acc = [0.0f32; 4];
    let mut goal_cnt = 0.0f32;

    for (fi, obs) in frames[..6].iter().enumerate() {
        let (bf, gf) = extract_ray_centroids(obs);
        bc[fi] = bf;
        bxz[fi] = estimate_ball_xz_from_eyes(obs).unwrap_or([0.0, 2.5]);
        feat.push(bf[0]); // screen x
        feat.push(bf[1]); // screen y
        feat.push(bf[2]); // depth / 8m
        feat.push(bf[3]); // apparent ray area
        if gf[3] > 0.0 {
            for k in 0..4 {
                goal_acc[k] += gf[k];
            }
            goal_cnt += 1.0;
        }
    }

    // Ray-backprojected early/mid/late X & Z velocities and accelerations (12 dims):
    // captures quadratic Z deceleration, central attractor radial pull, and z=2.6m wind-shear flip!
    let vx01 = (bxz[1][0] - bxz[0][0]) * 1.5;
    let vx12 = (bxz[2][0] - bxz[1][0]) * 1.5;
    let vx23 = (bxz[3][0] - bxz[2][0]) * 1.5;
    let vx34 = (bxz[4][0] - bxz[3][0]) * 1.5;
    let vx45 = (bxz[5][0] - bxz[4][0]) * 1.5;

    let vz01 = (bxz[1][1] - bxz[0][1]) * 1.0;
    let vz23 = (bxz[3][1] - bxz[2][1]) * 1.0;
    let vz45 = (bxz[5][1] - bxz[4][1]) * 1.0;

    let ax_early = (vx12 - vx01) * 2.0;
    let ax_mid = (vx23 - vx12) * 2.0;
    let ax_late = (vx45 - vx34) * 2.0;
    let ax_flip = (ax_late - ax_early) * 1.5; // WindShearWall inflection signature!
    let az_early = (vz23 - vz01) * 2.0;       // QuadraticDrag vs CentralAttractor Z-curvature!
    let az_late = (vz45 - vz23) * 2.0;
    let ay_span = ((bc[3][1] - bc[2][1]) - (bc[1][1] - bc[0][1])) * 4.0;

    feat.push(vx01);
    feat.push(vx23);
    feat.push(vx45);
    feat.push(ax_early);
    feat.push(ax_mid);
    feat.push(ax_late);
    feat.push(ax_flip);
    feat.push(vz01);
    feat.push(vz45);
    feat.push(az_early);
    feat.push(az_late);
    feat.push(ay_span);

    // Averaged raycast goal features (4 dims)
    if goal_cnt > 0.0 {
        feat.push(goal_acc[0] / goal_cnt);
        feat.push(goal_acc[1] / goal_cnt);
        feat.push(goal_acc[2] / goal_cnt);
        feat.push(goal_acc[3] / goal_cnt);
    } else {
        feat.extend_from_slice(&[0.0, 0.0, 1.0, 0.0]);
    }
    debug_assert_eq!(feat.len(), 40);
    feat
}

fn decode_law_params(y: &[f32], force_linear: bool, goal_radius: i32) -> InnerSimParams {
    let pred_law = if force_linear {
        PhysicsLaw::LinearDrag
    } else {
        let mut best_idx = 0usize;
        let mut best_v = y[0];
        for k in 1..4 {
            if y[k] > best_v {
                best_v = y[k];
                best_idx = k;
            }
        }
        PhysicsLaw::from_id(best_idx)
    };

    let grav_m = (y[4] * 3.0 - 9.5).clamp(-13.5, -5.0);
    let wind_m = (y[5] * 2.5).clamp(-3.5, 3.5);
    let (p0, p1) = match pred_law {
        PhysicsLaw::LinearDrag => (0, 0),
        PhysicsLaw::QuadraticDrag => {
            let kq = (y[6] * 0.40).clamp(0.05, 0.50);
            ((kq * 65536.0) as i32, 0)
        }
        PhysicsLaw::CentralAttractor => {
            let ka = (y[6] * 8.0).clamp(1.0, 10.0);
            let ax = (y[7] * 1.5).clamp(-1.8, 1.8);
            ((ka * 65536.0) as i32, (ax * 65536.0) as i32)
        }
        PhysicsLaw::WindShearWall => {
            let sw = (y[6] * 8.0).clamp(-9.5, 9.5);
            ((sw * 65536.0) as i32, 0)
        }
    };
    let gx = (y[8] * 2.0).clamp(-2.5, 2.5);
    let gz = (y[9] * 2.0 + 5.2).clamp(3.0, 7.2);

    InnerSimParams {
        gravity_y: (grav_m * 65536.0) as i32,
        wind_x: (wind_m * 65536.0) as i32,
        restitution_q16: 49152,
        drag_q16: 65208,
        goal_x: (gx * 65536.0) as i32,
        goal_z: (gz * 65536.0) as i32,
        goal_radius,
        law: pred_law,
        law_param0: p0,
        law_param1: p1,
        ..InnerSimParams::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralBenchRow {
    pub regime: String,
    pub law_acc_pct: f32,
    pub overall_hit_pct: f32,
    pub mean_err_m: f32,
    pub per_law_hit_pct: [f32; 4], // [LinearDrag, QuadraticDrag, CentralAttractor, WindShearWall]
    pub avg_compile_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralBenchReport {
    pub seeds: Vec<u64>,
    pub rows: Vec<StructuralBenchRow>,
}

/// Run the full Structural Inner-Sim Equation Discovery benchmark with causal ablations.
pub fn run_structural_equation_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<StructuralBenchReport, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut train_rng = Rng::new(51_001);
    let mut test_rng = Rng::new(97_001);

    let n_train_per_law = 64; // 256 balanced training episodes across all 4 physics laws
    let n_test_per_law = 12;  // 48 held-out test episodes per seed (144 across 3 seeds)

    let mut train_x = Vec::with_capacity(n_train_per_law * 4);
    let mut train_struct_y = Vec::with_capacity(n_train_per_law * 4);
    let mut train_shot_y = Vec::with_capacity(n_train_per_law * 4);

    for (li, &law) in ALL_LAWS.iter().enumerate() {
        for i in 0..n_train_per_law {
            let ep = sample_structural_episode(
                &mut train_rng,
                51_000 + (li * 1000 + i) as i32,
                law,
            );
            let frames = collect_passive_6frames(&mut host, ep)?;
            let feat = encode_structural_6frames(&frames);

            let p0_norm = match law {
                PhysicsLaw::LinearDrag => 0.0,
                PhysicsLaw::QuadraticDrag => (ep.law_param0 as f32 / 65536.0) / 0.40,
                PhysicsLaw::CentralAttractor => (ep.law_param0 as f32 / 65536.0) / 8.0,
                PhysicsLaw::WindShearWall => (ep.law_param0 as f32 / 65536.0) / 8.0,
            };
            let p1_norm = (ep.law_param1 as f32 / 65536.0) / 1.5;

            let mut sy = vec![0.0f32; 10];
            sy[li] = 1.0;
            sy[4] = (ep.gravity_y as f32 / 65536.0 + 9.5) / 3.0;
            sy[5] = (ep.wind_x as f32 / 65536.0) / 2.5;
            sy[6] = p0_norm;
            sy[7] = p1_norm;
            sy[8] = (ep.goal_x as f32 / 65536.0) / 2.0;
            sy[9] = (ep.goal_z as f32 / 65536.0 - 5.2) / 2.0;

            // Offline teacher shot planned inside true-law simulator (for Direct Policy baseline)
            let p_true = InnerSimParams {
                gravity_y: ep.gravity_y,
                wind_x: ep.wind_x,
                restitution_q16: 44_564, // neutral 0.68 prior (zero oracle ep.restitution_q16)
                drag_q16: ep.drag_q16,
                goal_x: ep.goal_x,
                goal_z: ep.goal_z,
                goal_radius: ep.goal_radius,
                law: ep.law,
                law_param0: ep.law_param0,
                law_param1: ep.law_param1,
                ..InnerSimParams::default()
            };
            let mut oracle_sim = InnerWrelaComputer::from_params(engine, p_true, 5_000_000)?;
            let (ty, tp, ts, _) = plan_shot_in_inner_sim(&mut oracle_sim)?;
            let shot_t = vec![
                ty as f32 / 6000.0,
                (tp as f32 - 3600.0) / 2500.0,
                (ts as f32 - 380000.0) / 140000.0,
            ];

            train_x.push(feat);
            train_struct_y.push(sy);
            train_shot_y.push(shot_t);
        }
    }

    let mut test_cases = Vec::with_capacity(n_test_per_law * 4);
    for (li, &law) in ALL_LAWS.iter().enumerate() {
        for i in 0..n_test_per_law {
            let ep = sample_structural_episode(
                &mut test_rng,
                97_000 + (li * 1000 + i) as i32,
                law,
            );
            let frames = collect_passive_6frames(&mut host, ep)?;
            test_cases.push((ep, encode_structural_6frames(&frames)));
        }
    }

    let mut rows = Vec::new();
    let n_per_law_tot = (seeds.len() * n_test_per_law) as f32;
    let tot_all = (seeds.len() * test_cases.len()) as f32;

    // 1. Causal Baseline: Direct Policies (No Inner Sim) — FP32 & Ternary
    for (name, qmode, use_vecsd) in [
        ("No Inner Sim — FP32 Direct Policy (H=64)", QuantMode::Fp32, false),
        ("No Inner Sim — Ternary Direct Policy (H=64)", QuantMode::Ternary, true),
    ] {
        let mut hits = [0usize; 4];
        let mut err_sum = 0.0f32;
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
            let mut pol = RecurrentModel::new(cfg, seed + 801);
            train_supervised(&mut pol, &train_x, &train_shot_y, 75, 16, 0.006, seed + 801);
            for (ep, feat) in &test_cases {
                let o = pol.forward_with_budget(feat, None, None);
                let (d, h) = run_outer_irreversible_shot(
                    &mut host,
                    *ep,
                    PerturbationConfig::default(),
                    (o.y[0] * 6000.0) as i32,
                    (o.y[1] * 2500.0 + 3600.0).clamp(1200.0, 7000.0) as i32,
                    (o.y[2] * 140000.0 + 380000.0).clamp(220000.0, 560000.0) as i32,
                )?;
                err_sum += d;
                if h {
                    hits[ep.law.id() as usize] += 1;
                }
            }
        }
        let h_all: usize = hits.iter().sum();
        rows.push(StructuralBenchRow {
            regime: name.into(),
            law_acc_pct: 0.0,
            overall_hit_pct: 100.0 * (h_all as f32) / tot_all,
            mean_err_m: err_sum / tot_all,
            per_law_hit_pct: hits.map(|c| 100.0 * (c as f32) / n_per_law_tot),
            avg_compile_ms: 0.0,
        });
    }

    // 2. Causal Ablation: Parameter-Only Calibration (Locked to LinearDrag) vs.
    //    Structural Equation Discovery ON (FP32, Ternary 1.58 b/e, W(F4) 0.6875 b/e)
    let specs: [(&str, QuantMode, bool, bool); 4] = [
        (
            "Param-Only Calib (Fixed LinearDrag .Wrela, FP32 H=64)",
            QuantMode::Fp32,
            false,
            true,
        ),
        (
            "Structural Eq. Discovery ON (FP32 H=64)",
            QuantMode::Fp32,
            false,
            false,
        ),
        (
            "Structural Eq. Discovery ON (Ternary 1.58 b/e H=64)",
            QuantMode::Ternary,
            true,
            false,
        ),
        (
            "Structural Eq. Discovery ON (W(F4) 0.6875 b/e H=64)",
            QuantMode::WF4,
            true,
            false,
        ),
    ];

    for (name, qmode, use_vecsd, force_linear) in specs {
        let mut hits = [0usize; 4];
        let mut err_sum = 0.0f32;
        let mut law_correct = 0usize;
        let mut compile_ms_sum = 0.0f64;
        let mut compile_cnt = 0usize;

        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 40,
                hidden_dim: 64,
                out_dim: 10,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut cal = RecurrentModel::new(cfg, seed + 901);
            train_supervised(&mut cal, &train_x, &train_struct_y, 85, 16, 0.006, seed + 901);

            for (ep, feat) in &test_cases {
                let o = cal.forward_with_budget(feat, None, None);
                let sp = decode_law_params(&o.y, force_linear, ep.goal_radius);
                if sp.law == ep.law {
                    law_correct += 1;
                }
                let tc = Instant::now();
                let mut inner = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                compile_ms_sum += tc.elapsed().as_secs_f64() * 1000.0;
                compile_cnt += 1;
                let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut inner)?;
                let (d, h) = run_outer_irreversible_shot(
                    &mut host,
                    *ep,
                    PerturbationConfig::default(),
                    sy,
                    spitch,
                    sspd,
                )?;
                err_sum += d;
                if h {
                    hits[ep.law.id() as usize] += 1;
                }
            }
        }

        let h_all: usize = hits.iter().sum();
        rows.push(StructuralBenchRow {
            regime: name.into(),
            law_acc_pct: 100.0 * (law_correct as f32) / tot_all,
            overall_hit_pct: 100.0 * (h_all as f32) / tot_all,
            mean_err_m: err_sum / tot_all,
            per_law_hit_pct: hits.map(|c| 100.0 * (c as f32) / n_per_law_tot),
            avg_compile_ms: compile_ms_sum / (compile_cnt.max(1) as f64),
        });
    }

    Ok(StructuralBenchReport {
        seeds: seeds.to_vec(),
        rows,
    })
}
