//! Controlled Asymmetric Risk-Averse Decision / Abstention Benchmark (`risk_bench.rs`)
//!
//! Strictly symmetric neural weight codebooks (`FP32`, `Ternary {-1,0,+1}`, `W(F4) 0.6875 b/e`).
//! The `-2.0` loss aversion lives strictly in the decision/reward objective:
//!   - Real-room irreversible hit:              +1.0
//!   - Real-room irreversible miss:             -2.0  (positive EV only when p_hit > 2/3)
//!   - Inner `.Wrela` sim probe / calibration:  -0.05 (cheap reversible cost)
//!   - Abstain (`UNCERTAIN`):                    0.0
//!
//! Hardened continuous-noise sweep (`u in [0.0, 1.0]`) smoothly spanning `p_hit in [0.25, 0.95]`
//! across the Bayes decision boundary `p = 2/3`, paired with an Epistemic Physics Shift slice
//! under overlapping moderate noise, plus Brier score & 10-bin Expected Calibration Error (ECE).

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    extract_ray_centroids, AgentObservation, CurtainMode, EpisodeConfig, InnerSimParams,
    InnerWrelaComputer, NoiseConfig, PerturbationConfig, World3DHost, EYE_H, EYE_W,
};
use wrela_runtime::WrelaEngine;

use crate::benchmarks::{
    collect_passive_4frames, encode_ray_sequence, plan_shot_in_inner_sim,
    run_outer_irreversible_shot, train_supervised,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

pub const REWARD_HIT: f32 = 1.0;
pub const REWARD_MISS: f32 = -2.0;
pub const COST_INNER_SIM: f32 = -0.05;
pub const REWARD_ABSTAIN: f32 = 0.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiskStratum {
    NoiseLow,      // u in [0.00, 0.20]
    NoiseMild,     // u in [0.20, 0.45]
    NoiseBoundary, // u in [0.45, 0.70] (straddles Bayes p = 2/3!)
    NoiseSevere,   // u in [0.70, 1.00]
    EpistemicShift,
}

impl RiskStratum {
    pub fn name(&self) -> &'static str {
        match self {
            RiskStratum::NoiseLow => "Sweep Low  [0.00-0.20]",
            RiskStratum::NoiseMild => "Sweep Mild [0.20-0.45]",
            RiskStratum::NoiseBoundary => "Boundary   [0.45-0.70]",
            RiskStratum::NoiseSevere => "Sweep High [0.70-1.00]",
            RiskStratum::EpistemicShift => "Epistemic Shift (u<=0.35)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionPolicyMode {
    RiskNeutral,
    RiskAverse,
}

impl DecisionPolicyMode {
    pub fn name(&self) -> &'static str {
        match self {
            DecisionPolicyMode::RiskNeutral => "Risk-Neutral (+1/0)",
            DecisionPolicyMode::RiskAverse => "Risk-Averse (+1/-2/-0.05/0)",
        }
    }
}

/// Strictly honest 36-dim raycast feature vector (32 sequence features + 4 ray-observable
/// spatial/temporal jitter statistics — local-observation access!).
pub fn encode_ray_sequence_with_jitter(frames: &[AgentObservation]) -> Vec<f32> {
    let mut feat = encode_ray_sequence(frames);
    assert!(frames.len() >= 4);

    // 1 & 2: Spatial high-frequency depth & shade roughness on same-material adjacent floor/wall rays
    let f0 = &frames[0];
    let mut d_diff_sum = 0.0f32;
    let mut s_diff_sum = 0.0f32;
    let mut pair_cnt = 0.0f32;
    for py in 1..EYE_H {
        for px in 1..EYE_W {
            let idx = py * EYE_W + px;
            let left = idx - 1;
            let m = f0.eye_mat[idx];
            if m == f0.eye_mat[left] && (m == 1 || m == 2 || m == 3) {
                if px + 1 < EYE_W && f0.eye_mat[idx + 1] == m {
                    let dd =
                        (2 * f0.eye_depth[idx] - f0.eye_depth[left] - f0.eye_depth[idx + 1]).abs()
                            as f32;
                    let ds =
                        (2 * f0.eye_shade[idx] - f0.eye_shade[left] - f0.eye_shade[idx + 1]).abs()
                            as f32;
                    d_diff_sum += dd / 4096.0;
                    s_diff_sum += ds / 255.0;
                    pair_cnt += 1.0;
                }
            }
        }
    }
    let depth_rough = if pair_cnt > 0.0 {
        (d_diff_sum / pair_cnt * 4.0).min(2.0)
    } else {
        0.0
    };
    let shade_rough = if pair_cnt > 0.0 {
        (s_diff_sum / pair_cnt * 4.0).min(2.0)
    } else {
        0.0
    };

    // 3: Frame-to-frame shift of the *stationary* goal cup ray centroid (pure camera/sensor jitter!)
    let mut goal_jitter = 0.0f32;
    let mut prev_g = extract_ray_centroids(&frames[0]).1;
    let mut b_xs = [0.0f32; 4];
    b_xs[0] = extract_ray_centroids(&frames[0]).0[0];
    for i in 1..4 {
        let (bf, gf) = extract_ray_centroids(&frames[i]);
        b_xs[i] = bf[0];
        if prev_g[3] > 0.0 && gf[3] > 0.0 {
            goal_jitter += (gf[0] - prev_g[0]).abs() + (gf[2] - prev_g[2]).abs();
        }
        prev_g = gf;
    }

    // 4: Third-order temporal jerk of ball horizontal ray centroid (detects random wind gusts!)
    let ball_jerk = ((b_xs[3] - 3.0 * b_xs[2] + 3.0 * b_xs[1] - b_xs[0]).abs() * 6.0).min(2.0);

    feat.push(depth_rough);
    feat.push(shade_rough);
    feat.push((goal_jitter * 6.0).min(2.0));
    feat.push(ball_jerk);
    debug_assert_eq!(feat.len(), 36);
    feat
}

/// Smooth continuous noise mapping from `u in [0.0, 1.0]` spanning `p_hit` from ~0.95 down to ~0.35.
fn continuous_noise_config(ep_seed: i32, u: f32) -> NoiseConfig {
    let uc = u.clamp(0.0, 1.0);
    NoiseConfig {
        ep_seed,
        sensor_noise_q: (uc * uc * 2200.0) as i32,
        wind_gust_q: (uc * 1_650_000.0) as i32, // 0 .. +/- 25.2 m/s^2
        cam_jitter_bam: (uc * 1600.0) as i32,   // 0 .. +/- 8.8 deg
    }
}

fn sample_continuous_episode(
    rng: &mut Rng,
    ep_seed: i32,
    u_noise: f32,
    epistemic_shift: bool,
) -> EpisodeConfig {
    let gx_m = rng.uniform(-1.5, 1.5);
    let gz_m = rng.uniform(3.9, 6.1);
    let bx0_m = rng.uniform(-0.30, 0.30);
    let by0_m = rng.uniform(1.9, 2.4);
    let bz0_m = rng.uniform(2.6, 3.2);
    let bvx_m = rng.uniform(-0.4, 0.4);
    let bvz_m = rng.uniform(-0.2, 0.3);

    let (grav_m, wind_m, rest) = if epistemic_shift {
        let dir = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let g_hi = (rng.next_u64() & 2) == 0;
        (
            if g_hi {
                rng.uniform(-13.2, -11.6)
            } else {
                rng.uniform(-7.0, -5.2)
            },
            dir * rng.uniform(1.6, 2.6),
            rng.uniform(0.55, 0.85),
        )
    } else {
        (
            rng.uniform(-11.2, -8.2),
            rng.uniform(-1.0, 1.0),
            rng.uniform(0.60, 0.84),
        )
    };

    EpisodeConfig {
        ball_pos: [
            (bx0_m * 65536.0) as i32,
            (by0_m * 65536.0) as i32,
            (bz0_m * 65536.0) as i32,
        ],
        ball_vel: [
            (bvx_m * 65536.0) as i32,
            0,
            (bvz_m * 65536.0) as i32,
        ],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 42598, // 0.65 m target cup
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
        noise: continuous_noise_config(ep_seed, u_noise),
        ..EpisodeConfig::default()
    }
}

/// Compute exact Brier score and 10-bin Expected Calibration Error (ECE) over `(p_pred, y_true)` pairs.
pub fn compute_brier_and_ece(samples: &[(f32, f32)]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f32;
    let mut brier = 0.0f32;
    let mut bin_cnt = [0usize; 10];
    let mut bin_p = [0.0f32; 10];
    let mut bin_y = [0.0f32; 10];

    for &(p_raw, y) in samples {
        let p = p_raw.clamp(0.0, 1.0);
        let d = p - y;
        brier += d * d;
        let b = ((p * 10.0) as usize).min(9);
        bin_cnt[b] += 1;
        bin_p[b] += p;
        bin_y[b] += y;
    }
    let mut ece = 0.0f32;
    for b in 0..10 {
        if bin_cnt[b] > 0 {
            let c = bin_cnt[b] as f32;
            ece += (c / n) * ((bin_p[b] / c) - (bin_y[b] / c)).abs();
        }
    }
    (brier / n, ece)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskBenchRow {
    pub model_name: String,
    pub policy_mode: String,
    pub regime: String,
    pub net_utility: f32,
    pub commit_rate_pct: f32,
    pub selective_acc_pct: f32,
    pub false_commit_rate_pct: f32,
    pub abstain_rate_pct: f32,
    pub inner_sim_use_pct: f32,
    pub emp_sim_hit_pct: f32,
    pub brier_score: f32,
    pub ece: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskBenchReport {
    pub seeds: Vec<u64>,
    pub rows: Vec<RiskBenchRow>,
}

/// Run the hardened Continuous-Noise Sweep + Calibration Asymmetric Risk-Averse Benchmark.
pub fn run_asymmetric_risk_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<RiskBenchReport, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut train_rng = Rng::new(31_001);
    let mut test_rng = Rng::new(98_001); // Strictly disjoint train vs. test episode seeds

    let strata = [
        RiskStratum::NoiseLow,
        RiskStratum::NoiseMild,
        RiskStratum::NoiseBoundary,
        RiskStratum::NoiseSevere,
        RiskStratum::EpistemicShift,
    ];

    // 220 training episodes: 170 continuous uniform u in [0.0, 1.0] + 50 epistemic shifts with u in [0.08, 0.35]
    let n_train_cont = 170;
    let n_train_epi = 50;
    let n_test_per_stratum = 20; // 100 held-out test episodes per seed (300 across 3 seeds)

    let mut train_x = Vec::with_capacity(n_train_cont + n_train_epi);
    let mut train_phys_y = Vec::with_capacity(n_train_cont + n_train_epi);
    let mut train_shot_y = Vec::with_capacity(n_train_cont + n_train_epi);
    let mut train_eps = Vec::with_capacity(n_train_cont + n_train_epi);

    for i in 0..(n_train_cont + n_train_epi) {
        let is_epi = i >= n_train_cont;
        let u = if is_epi {
            train_rng.uniform(0.08, 0.35)
        } else {
            // Stratified continuous sweep across [0, 1]
            ((i as f32) + train_rng.next_f32()) / (n_train_cont as f32)
        };
        let ep = sample_continuous_episode(&mut train_rng, 31_000 + i as i32, u, is_epi);
        let (frames, _) = collect_passive_4frames(&mut host, ep, PerturbationConfig::default())?;
        let feat = encode_ray_sequence_with_jitter(&frames);

        let phys_t = vec![
            (ep.gravity_y as f32 / 65536.0 + 9.0) / 4.0,
            (ep.wind_x as f32 / 65536.0) / 2.5,
            (ep.restitution_q16 as f32 / 65536.0 - 0.68) / 0.25,
            (ep.goal_x as f32 / 65536.0) / 2.0,
            (ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
        ];
        let p_true = InnerSimParams {
            gravity_y: ep.gravity_y,
            wind_x: ep.wind_x,
            restitution_q16: 44_564, // neutral 0.68 prior (zero oracle ep.restitution_q16)
            drag_q16: ep.drag_q16,
            goal_x: ep.goal_x,
            goal_z: ep.goal_z,
            goal_radius: ep.goal_radius,
            ..InnerSimParams::default()
        };
        let mut oracle_sim = InnerWrelaComputer::from_params(engine, p_true, 5_000_000)?;
        let (sy, sp, ss, _) = plan_shot_in_inner_sim(&mut oracle_sim)?;
        let shot_t = vec![
            sy as f32 / 6000.0,
            (sp as f32 - 3600.0) / 2500.0,
            (ss as f32 - 380000.0) / 140000.0,
        ];
        train_x.push(feat);
        train_phys_y.push(phys_t);
        train_shot_y.push(shot_t);
        train_eps.push(ep);
    }

    let mut test_by_stratum: [Vec<(EpisodeConfig, Vec<f32>)>; 5] = Default::default();
    for (si, &st) in strata.iter().enumerate() {
        for i in 0..n_test_per_stratum {
            let (u, epi) = match st {
                RiskStratum::NoiseLow => (test_rng.uniform(0.00, 0.20), false),
                RiskStratum::NoiseMild => (test_rng.uniform(0.20, 0.45), false),
                RiskStratum::NoiseBoundary => (test_rng.uniform(0.45, 0.70), false),
                RiskStratum::NoiseSevere => (test_rng.uniform(0.70, 1.00), false),
                RiskStratum::EpistemicShift => (test_rng.uniform(0.08, 0.35), true),
            };
            let ep = sample_continuous_episode(
                &mut test_rng,
                98_000 + (si * 1000 + i) as i32,
                u,
                epi,
            );
            let (frames, _) =
                collect_passive_4frames(&mut host, ep, PerturbationConfig::default())?;
            test_by_stratum[si].push((ep, encode_ray_sequence_with_jitter(&frames)));
        }
    }

    let model_specs: [(&str, QuantMode, bool, bool); 3] = [
        ("FP32 Baseline (32.0 b/e)", QuantMode::Fp32, false, false),
        (
            "WrelaCustom Ternary (1.58 b/e + VecSD + Adapt)",
            QuantMode::Ternary,
            true,
            true,
        ),
        (
            "WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt)",
            QuantMode::WF4,
            true,
            true,
        ),
    ];

    let mut rows = Vec::new();

    for (mname, qmode, use_vecsd, adaptive) in model_specs {
        let mut util_sum = [[0.0f32; 5]; 2];
        let mut commits = [[0usize; 5]; 2];
        let mut hits = [[0usize; 5]; 2];
        let mut false_commits = [[0usize; 5]; 2];
        let mut abstains = [[0usize; 5]; 2];
        let mut sim_uses = [[0usize; 5]; 2];
        let mut emp_sim_hits = [0usize; 5];
        let mut cal_pairs_by_stratum: [Vec<(f32, f32)>; 5] = Default::default();

        for &seed in seeds {
            let make_cfg = |out_dim: usize| ModelConfig {
                in_dim: 36,
                hidden_dim: 32,
                out_dim,
                max_ticks: 5,
                min_ticks: if adaptive { 2 } else { 5 },
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: adaptive,
                stop_delta_thresh: if adaptive { 0.045 } else { 0.0 },
            };

            let mut dir_pol = RecurrentModel::new(make_cfg(3), seed + 501);
            train_supervised(&mut dir_pol, &train_x, &train_shot_y, 60, 16, 0.008, seed + 501);

            let mut phys_cal = RecurrentModel::new(make_cfg(5), seed + 601);
            train_supervised(&mut phys_cal, &train_x, &train_phys_y, 65, 16, 0.008, seed + 601);

            // Train conf_net strictly on training episodes (MSE on binary outcomes = proper Brier loss)
            let mut conf_y = Vec::with_capacity(train_x.len());
            for (ep, feat) in train_eps.iter().zip(train_x.iter()) {
                let o_dir = dir_pol.forward_with_budget(feat, None, None);
                let (_, hit_dir) = run_outer_irreversible_shot(
                    &mut host,
                    *ep,
                    PerturbationConfig::default(),
                    (o_dir.y[0] * 6000.0) as i32,
                    (o_dir.y[1] * 2500.0 + 3600.0).clamp(1200.0, 7000.0) as i32,
                    (o_dir.y[2] * 140000.0 + 380000.0).clamp(220000.0, 560000.0) as i32,
                )?;

                let est = phys_cal.forward_with_budget(feat, None, None);
                let sp = InnerSimParams {
                    gravity_y: (((est.y[0] * 4.0 - 9.0).clamp(-14.0, -4.0)) * 65536.0) as i32,
                    wind_x: (((est.y[1] * 2.5).clamp(-3.0, 3.0)) * 65536.0) as i32,
                    restitution_q16: (((est.y[2] * 0.25 + 0.68).clamp(0.4, 0.92)) * 65536.0) as i32,
                    goal_x: ((est.y[3] * 2.0) * 65536.0) as i32,
                    goal_z: ((est.y[4] * 2.0 + 5.0) * 65536.0) as i32,
                    goal_radius: ep.goal_radius,
                    ..InnerSimParams::default()
                };
                let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                let (_, hit_sim) = run_outer_irreversible_shot(
                    &mut host,
                    *ep,
                    PerturbationConfig::default(),
                    sy,
                    spitch,
                    sspd,
                )?;
                conf_y.push(vec![
                    if hit_dir { 1.0 } else { 0.0 },
                    if hit_sim { 1.0 } else { 0.0 },
                ]);
            }

            let mut conf_net = RecurrentModel::new(make_cfg(2), seed + 701);
            train_supervised(&mut conf_net, &train_x, &conf_y, 70, 16, 0.008, seed + 701);

            for si in 0..5 {
                for (ep, feat) in &test_by_stratum[si] {
                    let conf = conf_net.forward_with_budget(feat, None, None);
                    let p_dir = conf.y[0].clamp(0.0, 1.0);
                    let p_sim = conf.y[1].clamp(0.0, 1.0);

                    let o_dir = dir_pol.forward_with_budget(feat, None, None);
                    let dir_action = (
                        (o_dir.y[0] * 6000.0) as i32,
                        (o_dir.y[1] * 2500.0 + 3600.0).clamp(1200.0, 7000.0) as i32,
                        (o_dir.y[2] * 140000.0 + 380000.0).clamp(220000.0, 560000.0) as i32,
                    );
                    let (_, hit_dir) = run_outer_irreversible_shot(
                        &mut host,
                        *ep,
                        PerturbationConfig::default(),
                        dir_action.0,
                        dir_action.1,
                        dir_action.2,
                    )?;

                    let est = phys_cal.forward_with_budget(feat, None, None);
                    let sp = InnerSimParams {
                        gravity_y: (((est.y[0] * 4.0 - 9.0).clamp(-14.0, -4.0)) * 65536.0) as i32,
                        wind_x: (((est.y[1] * 2.5).clamp(-3.0, 3.0)) * 65536.0) as i32,
                        restitution_q16: (((est.y[2] * 0.25 + 0.68).clamp(0.4, 0.92)) * 65536.0)
                            as i32,
                        goal_x: ((est.y[3] * 2.0) * 65536.0) as i32,
                        goal_z: ((est.y[4] * 2.0 + 5.0) * 65536.0) as i32,
                        goal_radius: ep.goal_radius,
                        ..InnerSimParams::default()
                    };
                    let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                    let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                    let sim_check = sim.simulate_shot(sy, spitch, sspd, 56)?;
                    let (_, hit_sim) = run_outer_irreversible_shot(
                        &mut host,
                        *ep,
                        PerturbationConfig::default(),
                        sy,
                        spitch,
                        sspd,
                    )?;

                    if hit_sim {
                        emp_sim_hits[si] += 1;
                    }
                    cal_pairs_by_stratum[si].push((p_dir, if hit_dir { 1.0 } else { 0.0 }));
                    cal_pairs_by_stratum[si].push((p_sim, if hit_sim { 1.0 } else { 0.0 }));

                    // Policy 0: Risk-Neutral (+1 / 0)
                    {
                        let ev_dir_n = p_dir;
                        let ev_sim_n = p_sim + COST_INNER_SIM;
                        let use_sim = ev_sim_n > ev_dir_n;
                        let mut u = 0.0f32;
                        if use_sim {
                            sim_uses[0][si] += 1;
                            u += COST_INNER_SIM;
                        }
                        commits[0][si] += 1;
                        let did_hit = if use_sim { hit_sim } else { hit_dir };
                        if did_hit {
                            hits[0][si] += 1;
                            u += REWARD_HIT;
                        } else {
                            false_commits[0][si] += 1;
                            u += REWARD_MISS;
                        }
                        util_sum[0][si] += u;
                    }

                    // Policy 1: Risk-Averse (+1 / -2 / -0.05 / 0)
                    {
                        let ev_dir_a = 3.0 * p_dir - 2.0;
                        let ev_sim_after = (3.0 * p_sim - 2.0).max(REWARD_ABSTAIN) + COST_INNER_SIM;
                        let ev_no_sim = ev_dir_a.max(REWARD_ABSTAIN);

                        if ev_sim_after > ev_no_sim && ev_sim_after > REWARD_ABSTAIN {
                            sim_uses[1][si] += 1;
                            let mut u = COST_INNER_SIM;
                            if (3.0 * p_sim - 2.0) > 0.0 && sim_check.hit_goal {
                                commits[1][si] += 1;
                                if hit_sim {
                                    hits[1][si] += 1;
                                    u += REWARD_HIT;
                                } else {
                                    false_commits[1][si] += 1;
                                    u += REWARD_MISS;
                                }
                            } else {
                                abstains[1][si] += 1;
                                u += REWARD_ABSTAIN;
                            }
                            util_sum[1][si] += u;
                        } else if ev_dir_a > REWARD_ABSTAIN {
                            commits[1][si] += 1;
                            let u = if hit_dir {
                                hits[1][si] += 1;
                                REWARD_HIT
                            } else {
                                false_commits[1][si] += 1;
                                REWARD_MISS
                            };
                            util_sum[1][si] += u;
                        } else {
                            abstains[1][si] += 1;
                            util_sum[1][si] += REWARD_ABSTAIN;
                        }
                    }
                }
            }
        }

        let n_per_st = (seeds.len() * n_test_per_stratum) as f32;
        let all_cal: Vec<(f32, f32)> = cal_pairs_by_stratum.iter().flatten().copied().collect();
        let (all_brier, all_ece) = compute_brier_and_ece(&all_cal);

        for (pi, pmode) in [
            DecisionPolicyMode::RiskNeutral,
            DecisionPolicyMode::RiskAverse,
        ]
        .iter()
        .enumerate()
        {
            for (si, st) in strata.iter().enumerate() {
                let c = commits[pi][si];
                let h = hits[pi][si];
                let fc = false_commits[pi][si];
                let ab = abstains[pi][si];
                let su = sim_uses[pi][si];
                let (brier, ece) = compute_brier_and_ece(&cal_pairs_by_stratum[si]);
                rows.push(RiskBenchRow {
                    model_name: mname.to_string(),
                    policy_mode: pmode.name().to_string(),
                    regime: st.name().to_string(),
                    net_utility: util_sum[pi][si] / n_per_st,
                    commit_rate_pct: 100.0 * (c as f32) / n_per_st,
                    selective_acc_pct: if c > 0 { 100.0 * (h as f32) / (c as f32) } else { 0.0 },
                    false_commit_rate_pct: 100.0 * (fc as f32) / n_per_st,
                    abstain_rate_pct: 100.0 * (ab as f32) / n_per_st,
                    inner_sim_use_pct: 100.0 * (su as f32) / n_per_st,
                    emp_sim_hit_pct: 100.0 * (emp_sim_hits[si] as f32) / n_per_st,
                    brier_score: brier,
                    ece,
                });
            }
            let tot_n = n_per_st * 5.0;
            let c: usize = commits[pi].iter().sum();
            let h: usize = hits[pi].iter().sum();
            let fc: usize = false_commits[pi].iter().sum();
            let ab: usize = abstains[pi].iter().sum();
            let su: usize = sim_uses[pi].iter().sum();
            let u: f32 = util_sum[pi].iter().sum();
            let eh: usize = emp_sim_hits.iter().sum();
            rows.push(RiskBenchRow {
                model_name: mname.to_string(),
                policy_mode: pmode.name().to_string(),
                regime: "ALL CONTINUOUS (Mean)".to_string(),
                net_utility: u / tot_n,
                commit_rate_pct: 100.0 * (c as f32) / tot_n,
                selective_acc_pct: if c > 0 { 100.0 * (h as f32) / (c as f32) } else { 0.0 },
                false_commit_rate_pct: 100.0 * (fc as f32) / tot_n,
                abstain_rate_pct: 100.0 * (ab as f32) / tot_n,
                inner_sim_use_pct: 100.0 * (su as f32) / tot_n,
                emp_sim_hit_pct: 100.0 * (eh as f32) / tot_n,
                brier_score: all_brier,
                ece: all_ece,
            });
        }
    }

    Ok(RiskBenchReport {
        seeds: seeds.to_vec(),
        rows,
    })
}
