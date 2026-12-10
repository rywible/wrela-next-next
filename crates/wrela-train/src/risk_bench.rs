//! Controlled Asymmetric Risk-Averse Decision / Abstention Benchmark (`risk_bench.rs`)
//!
//! Strictly symmetric neural weight codebooks (`FP32`, `Ternary {-1,0,+1}`, `W(F4) 0.6875 b/e`).
//! The `-2.0` loss aversion lives strictly in the decision/reward objective:
//!   - Real-room irreversible hit:              +1.0
//!   - Real-room irreversible miss:             -2.0  (positive EV only when p_hit > 2/3)
//!   - Inner `.Wrela` sim probe / calibration:  -0.05 (cheap reversible cost)
//!   - Abstain (`UNCERTAIN`):                    0.0
//!
//! Paired A/B comparison on identical held-out episodes & identical trained weights:
//!   Risk-Neutral (+1 / 0) vs. Risk-Averse (+1 / -2 / -0.05 / 0)
//! across Clean, High Aleatoric Noise, and Epistemic Mismatch regimes.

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
pub enum RiskRegime {
    Clean,
    HighAleatoric,
    EpistemicShift,
}

impl RiskRegime {
    pub fn name(&self) -> &'static str {
        match self {
            RiskRegime::Clean => "Clean Nominal",
            RiskRegime::HighAleatoric => "High Aleatoric Noise",
            RiskRegime::EpistemicShift => "Epistemic Physics Shift",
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
/// spatial/temporal jitter statistics — ZERO oracle access!).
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
                // Second difference across horizontal scanline removes smooth perspective slope,
                // isolating zero-mean ray depth & shade jitter!
                if px + 1 < EYE_W && f0.eye_mat[idx + 1] == m {
                    let dd = (2 * f0.eye_depth[idx] - f0.eye_depth[left] - f0.eye_depth[idx + 1]).abs() as f32;
                    let ds = (2 * f0.eye_shade[idx] - f0.eye_shade[left] - f0.eye_shade[idx + 1]).abs() as f32;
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
    let mut prev_b = extract_ray_centroids(&frames[0]).0;
    let mut b_xs = [0.0f32; 4];
    b_xs[0] = prev_b[0];
    for i in 1..4 {
        let (bf, gf) = extract_ray_centroids(&frames[i]);
        b_xs[i] = bf[0];
        if prev_g[3] > 0.0 && gf[3] > 0.0 {
            goal_jitter += (gf[0] - prev_g[0]).abs() + (gf[2] - prev_g[2]).abs();
        }
        prev_g = gf;
        prev_b = bf;
    }
    let _ = prev_b;

    // 4: Third-order temporal jerk of ball horizontal ray centroid (detects random wind gusts!)
    let ball_jerk = ((b_xs[3] - 3.0 * b_xs[2] + 3.0 * b_xs[1] - b_xs[0]).abs() * 6.0).min(2.0);

    feat.push(depth_rough);
    feat.push(shade_rough);
    feat.push((goal_jitter * 6.0).min(2.0));
    feat.push(ball_jerk);
    debug_assert_eq!(feat.len(), 36);
    feat
}

fn sample_risk_episode(rng: &mut Rng, ep_seed: i32, regime: RiskRegime) -> EpisodeConfig {
    let gx_m = rng.uniform(-1.5, 1.5);
    let gz_m = rng.uniform(3.9, 6.1);
    let bx0_m = rng.uniform(-0.30, 0.30);
    let by0_m = rng.uniform(1.9, 2.4);
    let bz0_m = rng.uniform(2.6, 3.2);
    let bvx_m = rng.uniform(-0.4, 0.4);
    let bvz_m = rng.uniform(-0.2, 0.3);

    let (grav_m, wind_m, rest, noise) = match regime {
        RiskRegime::Clean => (
            rng.uniform(-10.8, -8.8),
            rng.uniform(-0.5, 0.5),
            rng.uniform(0.68, 0.80),
            NoiseConfig {
                ep_seed,
                sensor_noise_q: 0,
                wind_gust_q: 0,
                cam_jitter_bam: 0,
            },
        ),
        RiskRegime::HighAleatoric => (
            rng.uniform(-11.5, -7.5),
            rng.uniform(-1.5, 1.5),
            rng.uniform(0.55, 0.85),
            NoiseConfig {
                ep_seed,
                sensor_noise_q: 2400,     // severe ray depth & shade corruption
                wind_gust_q: 1_572_864,   // +/- 24.0 m/s^2 irreducible per-tick gusts (true p_hit < 2/3!)
                cam_jitter_bam: 1800,     // +/- 10.0 deg per-tick eye jitter
            },
        ),
        RiskRegime::EpistemicShift => {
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
                NoiseConfig {
                    ep_seed,
                    sensor_noise_q: 80,
                    wind_gust_q: 12000,
                    cam_jitter_bam: 50,
                },
            )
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
        noise,
    }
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskBenchReport {
    pub seeds: Vec<u64>,
    pub rows: Vec<RiskBenchRow>,
}

/// Run the full controlled Paired A/B Asymmetric Risk-Averse Decision / Abstention Benchmark.
pub fn run_asymmetric_risk_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<RiskBenchReport, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut train_rng = Rng::new(31_001);
    let mut test_rng = Rng::new(98_001); // Strictly disjoint train vs. test episode seeds

    let regimes = [
        RiskRegime::Clean,
        RiskRegime::HighAleatoric,
        RiskRegime::EpistemicShift,
    ];
    let n_train_per_regime = 72; // 216 balanced training episodes across all 3 regimes
    let n_test_per_regime = 24;  // 72 held-out test episodes per seed

    let mut train_x = Vec::with_capacity(n_train_per_regime * 3);
    let mut train_phys_y = Vec::with_capacity(n_train_per_regime * 3);
    let mut train_shot_y = Vec::with_capacity(n_train_per_regime * 3);
    let mut train_eps = Vec::with_capacity(n_train_per_regime * 3);

    for (ri, &reg) in regimes.iter().enumerate() {
        for i in 0..n_train_per_regime {
            let ep = sample_risk_episode(&mut train_rng, 31_000 + (ri * 1000 + i) as i32, reg);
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
                restitution_q16: ep.restitution_q16,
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
    }

    let mut test_by_regime: [Vec<(EpisodeConfig, Vec<f32>)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (ri, &reg) in regimes.iter().enumerate() {
        for i in 0..n_test_per_regime {
            let ep = sample_risk_episode(&mut test_rng, 98_000 + (ri * 1000 + i) as i32, reg);
            let (frames, _) = collect_passive_4frames(&mut host, ep, PerturbationConfig::default())?;
            test_by_regime[ri].push((ep, encode_ray_sequence_with_jitter(&frames)));
        }
    }

    let model_specs: [(&str, QuantMode, bool, bool); 3] = [
        ("FP32 Baseline (32.0 b/e)", QuantMode::Fp32, false, false),
        ("WrelaCustom Ternary (1.58 b/e + VecSD + Adapt)", QuantMode::Ternary, true, true),
        ("WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt)", QuantMode::WF4, true, true),
    ];

    let mut rows = Vec::new();

    for (mname, qmode, use_vecsd, adaptive) in model_specs {
        // Stats indexed by [policy_mode (0=Neutral, 1=Averse)][regime (0..3)]
        let mut util_sum = [[0.0f32; 3]; 2];
        let mut commits = [[0usize; 3]; 2];
        let mut hits = [[0usize; 3]; 2];
        let mut false_commits = [[0usize; 3]; 2];
        let mut abstains = [[0usize; 3]; 2];
        let mut sim_uses = [[0usize; 3]; 2];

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

            // 1. Train direct policy (for cheap no-sim commits) & physics calibrator (for inner `.Wrela` sim)
            let mut dir_pol = RecurrentModel::new(make_cfg(3), seed + 501);
            train_supervised(&mut dir_pol, &train_x, &train_shot_y, 60, 16, 0.008, seed + 501);

            let mut phys_cal = RecurrentModel::new(make_cfg(5), seed + 601);
            train_supervised(&mut phys_cal, &train_x, &train_phys_y, 65, 16, 0.008, seed + 601);

            // 2. Train honest self-confidence estimator `conf_net` on real binary hit outcomes of
            //    `dir_pol` (p_direct) and `phys_cal + inner .Wrela sim` (p_sim) on training episodes ONLY!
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

            // 3. Paired A/B evaluation on strictly held-out test episodes across all 3 regimes!
            for ri in 0..3 {
                for (ep, feat) in &test_by_regime[ri] {
                    let conf = conf_net.forward_with_budget(feat, None, None);
                    let p_dir = conf.y[0].clamp(0.0, 1.0);
                    let p_sim = conf.y[1].clamp(0.0, 1.0);

                    // Precompute the episode's direct shot & calibrated inner-sim shot once (paired!)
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
                        restitution_q16: (((est.y[2] * 0.25 + 0.68).clamp(0.4, 0.92)) * 65536.0) as i32,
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

                    // Policy 0: Risk-Neutral (+1 / 0) — chooses max expected value under (+1 hit, 0 miss, -0.05 sim)
                    {
                        let ev_dir_n = p_dir;
                        let ev_sim_n = p_sim + COST_INNER_SIM;
                        let use_sim = ev_sim_n > ev_dir_n;
                        let mut u = 0.0f32;
                        if use_sim {
                            sim_uses[0][ri] += 1;
                            u += COST_INNER_SIM;
                        }
                        // Risk-neutral always commits (0 miss penalty => any p > 0 beats abstain)
                        commits[0][ri] += 1;
                        let did_hit = if use_sim { hit_sim } else { hit_dir };
                        if did_hit {
                            hits[0][ri] += 1;
                            u += REWARD_HIT;
                        } else {
                            false_commits[0][ri] += 1;
                            u += REWARD_MISS; // Scored under the REAL asymmetric payoff (+1 / -2)!
                        }
                        util_sum[0][ri] += u;
                    }

                    // Policy 1: Risk-Averse (+1 / -2 / -0.05 / 0) — Bayes-optimal under 2x loss aversion (p > 2/3)
                    {
                        let ev_dir_a = 3.0 * p_dir - 2.0;
                        let ev_sim_after = (3.0 * p_sim - 2.0).max(REWARD_ABSTAIN) + COST_INNER_SIM;
                        let ev_no_sim = ev_dir_a.max(REWARD_ABSTAIN);

                        if ev_sim_after > ev_no_sim && ev_sim_after > REWARD_ABSTAIN {
                            // Pay -0.05 for inner `.Wrela` sim verification & calibration
                            sim_uses[1][ri] += 1;
                            let mut u = COST_INNER_SIM;
                            // Commit iff calibrated confidence exceeds 2/3 AND inner sim confirms a valid hit!
                            if (3.0 * p_sim - 2.0) > 0.0 && sim_check.hit_goal {
                                commits[1][ri] += 1;
                                if hit_sim {
                                    hits[1][ri] += 1;
                                    u += REWARD_HIT;
                                } else {
                                    false_commits[1][ri] += 1;
                                    u += REWARD_MISS;
                                }
                            } else {
                                abstains[1][ri] += 1;
                                u += REWARD_ABSTAIN;
                            }
                            util_sum[1][ri] += u;
                        } else if ev_dir_a > REWARD_ABSTAIN {
                            commits[1][ri] += 1;
                            let u = if hit_dir {
                                hits[1][ri] += 1;
                                REWARD_HIT
                            } else {
                                false_commits[1][ri] += 1;
                                REWARD_MISS
                            };
                            util_sum[1][ri] += u;
                        } else {
                            abstains[1][ri] += 1;
                            util_sum[1][ri] += REWARD_ABSTAIN;
                        }
                    }
                }
            }
        }

        let n_per_reg = (seeds.len() * n_test_per_regime) as f32;
        for (pi, pmode) in [
            DecisionPolicyMode::RiskNeutral,
            DecisionPolicyMode::RiskAverse,
        ]
        .iter()
        .enumerate()
        {
            for (ri, reg) in regimes.iter().enumerate() {
                let c = commits[pi][ri];
                let h = hits[pi][ri];
                let fc = false_commits[pi][ri];
                let ab = abstains[pi][ri];
                let su = sim_uses[pi][ri];
                rows.push(RiskBenchRow {
                    model_name: mname.to_string(),
                    policy_mode: pmode.name().to_string(),
                    regime: reg.name().to_string(),
                    net_utility: util_sum[pi][ri] / n_per_reg,
                    commit_rate_pct: 100.0 * (c as f32) / n_per_reg,
                    selective_acc_pct: if c > 0 { 100.0 * (h as f32) / (c as f32) } else { 0.0 },
                    false_commit_rate_pct: 100.0 * (fc as f32) / n_per_reg,
                    abstain_rate_pct: 100.0 * (ab as f32) / n_per_reg,
                    inner_sim_use_pct: 100.0 * (su as f32) / n_per_reg,
                });
            }
            // Overall aggregate row across all 3 regimes
            let tot_n = n_per_reg * 3.0;
            let c: usize = commits[pi].iter().sum();
            let h: usize = hits[pi].iter().sum();
            let fc: usize = false_commits[pi].iter().sum();
            let ab: usize = abstains[pi].iter().sum();
            let su: usize = sim_uses[pi].iter().sum();
            let u: f32 = util_sum[pi].iter().sum();
            rows.push(RiskBenchRow {
                model_name: mname.to_string(),
                policy_mode: pmode.name().to_string(),
                regime: "ALL REGIMES (Mean)".to_string(),
                net_utility: u / tot_n,
                commit_rate_pct: 100.0 * (c as f32) / tot_n,
                selective_acc_pct: if c > 0 { 100.0 * (h as f32) / (c as f32) } else { 0.0 },
                false_commit_rate_pct: 100.0 * (fc as f32) / tot_n,
                abstain_rate_pct: 100.0 * (ab as f32) / tot_n,
                inner_sim_use_pct: 100.0 * (su as f32) / tot_n,
            });
        }
    }

    Ok(RiskBenchReport {
        seeds: seeds.to_vec(),
        rows,
    })
}
