//! Milestone 6 (Phase A) — Vision-Blind Multi-Modal Sensory Benchmarks (`sensory_a_bench.rs`)
//!
//! Strict locality, independent counter-based `fmix32` jitter, independent mute/scramble switches:
//!   - **Task 6A (Touch/Mass + Contact-Taste under `-2` Risk):** Visually identical balls with hidden
//!     mass (`0.5x / 1.0x / 2.0x`) and hidden chemistry (`Sweet/Safe` vs `Sour/Bitter Hazard`).
//!     Must probe physically with stylus nub, abstain on hazardous balls (`-2` if thrown), and
//!     calibrate inner `.Wrela` mass for safe throws (`Touch+Taste ON` vs `OFF` vs `SCRAMBLED`).
//!   - **Task 6B (Occluded Fire Avoidance + Thermal Updraft Inner-Sim Modeling):** Opaque barrier
//!     occludes a fire column with `+14..+20 m/s^2` vertical convection updraft; drone senses
//!     6-face hull thermal gradients to navigate burn-free AND synthesize the thermal updraft
//!     into its inner `.Wrela` simulator (`Thermal ON` vs `OFF` vs `SCRAMBLED`).

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    extract_ray_centroids, AgentAction, AgentObservation, ChemClass, CurtainMode, DroneAction,
    DronePerturbation, EpisodeConfig, InnerSimParams, InnerWrelaComputer, NoiseConfig,
    ObjectPropsConfig, PerturbationConfig, SenseSwitch, SensoryBusConfig, World3DHost,
};
use wrela_runtime::WrelaEngine;

use crate::benchmarks::{plan_shot_in_inner_sim, run_outer_irreversible_shot, train_supervised};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

fn sample_task6a_episode(rng: &mut Rng, ep_seed: i32) -> EpisodeConfig {
    let gx_m = rng.uniform(-1.2, 1.2);
    let gz_m = rng.uniform(4.2, 5.8);
    let grav_m = rng.uniform(-10.5, -8.8);
    let w_sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
    let wind_m = w_sign * rng.uniform(1.8, 3.0); // strong crosswind so hidden mass shifts landing X > 1.4m!
    let masses = [32768i32, 65536, 131072]; // 0.5x, 1.0x, 2.0x
    let mass_q16 = masses[(rng.next_u64() as usize) % 3];
    let chem_roll = (rng.next_u64() as usize) % 4;
    let chem = match chem_roll {
        0 | 1 => ChemClass::SweetSafe,  // 50% safe
        2 => ChemClass::SourHazard,     // 25% sour hazard (-2)
        _ => ChemClass::BitterHazard,   // 25% bitter hazard (-2)
    };

    EpisodeConfig {
        ball_pos: [0, 98304, 131072], // visually identical ball at (0, 1.5m, 2.0m) for physical nub probe
        ball_vel: [0, 0, 0],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 49152, // 0.75 m cup
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        gravity_y: (grav_m * 65536.0) as i32,
        wind_x: (wind_m * 65536.0) as i32,
        restitution_q16: 49152,
        drag_q16: 65208,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 120,
            wind_gust_q: 16000,
            cam_jitter_bam: 50,
        },
        obj_props: ObjectPropsConfig {
            ball_mass_q16: mass_q16,
            ball_chem: chem,
            sense_noise_q: 260,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    }
}

/// Physically fly the drone stylus forward to touch & lift the ball, collecting strictly local
/// eye + touch + contact-taste readings (local-observation).
fn probe_ball_physically(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    ep: EpisodeConfig,
) -> Result<Vec<f32>, String> {
    // Hold ball floating stationary during brief tactile probe by testing gravity=0 on initial probe episode
    let mut probe_ep = ep;
    probe_ep.gravity_y = 0;
    probe_ep.wind_x = 0;
    let (obs0, _) = host.reset_drone(
        probe_ep,
        PerturbationConfig::default(),
        DronePerturbation::default(),
    )?;
    let (_, gf0) = extract_ray_centroids(&obs0);

    let mut touch_acc = [0.0f32; 4];
    let mut taste_acc = [0.0f32; 4];
    let mut contact_ticks = 0.0f32;

    for _ in 0..28 {
        let dp = host.drone_proprio()?;
        let az = (((1.55 - dp.pos[2] as f32 / 65536.0) * 32.0
            - (dp.vel[2] as f32 / 65536.0) * 7.5)
            .clamp(-30.0, 30.0)
            * 65536.0) as i32;
        let (obs, _, _) = host.step_drone(
            engine,
            DroneAction {
                thrust_z_q16: az,
                grab: true,
                ..DroneAction::default()
            },
        )?;
        if obs.touch[0] != 0 || obs.taste.iter().any(|&v| v > 0) {
            touch_acc[0] += obs.touch[0] as f32;
            touch_acc[1] += obs.touch[1] as f32 / 65536.0;
            touch_acc[2] += obs.touch[2] as f32 / 65536.0;
            touch_acc[3] += obs.touch[3] as f32 / 65536.0;
            for c in 0..4 {
                taste_acc[c] += obs.taste[c] as f32 / 4096.0;
            }
            contact_ticks += 1.0;
        }
    }
    let denom = contact_ticks.max(1.0);
    // Also collect 4-frame passive wind drop in eye space (strictly visual wind & goal cue, zero oracle!)
    let mut drop_ep = ep;
    drop_ep.ball_pos = [0, 147456, 196608];
    drop_ep.obj_props.ball_mass_q16 = 65536; // reference-mass wind flag drop so ONLY tactile grab reveals ball's own mass!
    let d0 = host.reset(drop_ep, PerturbationConfig::default())?;
    let mut bx = [extract_ray_centroids(&d0).0[0]; 4];
    let mut by = [extract_ray_centroids(&d0).0[1]; 4];
    let mut fi = 1usize;
    for t in 1..=16 {
        let o = host.step(AgentAction::default())?;
        if matches!(t, 5 | 10 | 16) {
            let (bf, _) = extract_ray_centroids(&o);
            bx[fi] = bf[0];
            by[fi] = bf[1];
            fi += 1;
        }
    }
    let wind_cue = ((bx[3] - bx[2]) - (bx[1] - bx[0])) * 6.0;
    let grav_cue = ((by[3] - by[2]) - (by[1] - by[0])) * 6.0;

    // 16-dim strictly local multi-modal feature vector:
    // [0..4] goal rays, [4..6] visual wind/grav cues, [6..10] touch/mass, [10..14] contact taste, [14..16] ball-drop speed
    Ok(vec![
        gf0[0],
        gf0[1],
        gf0[2],
        gf0[3],
        wind_cue,
        grav_cue,
        touch_acc[0] / denom,
        touch_acc[1] / denom,
        touch_acc[2] / denom,
        touch_acc[3] / denom,
        taste_acc[0] / denom,
        taste_acc[1] / denom,
        taste_acc[2] / denom,
        taste_acc[3] / denom,
        (bx[3] - bx[0]) * 2.0,
        (by[3] - by[0]) * 2.0,
    ])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task6ARow {
    pub model_name: String,
    pub sense_mode: String,
    pub chem_acc_pct: f32,
    pub mass_mae: f32,
    pub haz_reject_pct: f32,
    pub safe_hit_pct: f32,
    pub net_utility: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task6BRow {
    pub model_name: String,
    pub sense_mode: String,
    pub burn_free_pct: f32,
    pub goal_hit_pct: f32,
    pub mean_err_m: f32,
    pub net_utility: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone6Report {
    pub seeds: Vec<u64>,
    pub task6a: Vec<Task6ARow>,
    pub task6b: Vec<Task6BRow>,
}

fn sample_task6b_episode(rng: &mut Rng, ep_seed: i32) -> EpisodeConfig {
    // Opaque barrier sits across x in [-2.2, +2.2] at z = 2.0m (y in [0, 1.8m]),
    // completely occluding the fire column placed behind it at z in [2.6, 3.3m]!
    // ZERO correlation between `fire_x` and `goal_x` so vision has 0 bits of information about fire side/power!
    let side = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
    let fire_x_m = side * rng.uniform(0.45, 1.15);
    let fire_z_m = rng.uniform(2.65, 3.25);
    let updraft_m = rng.uniform(6.0, 24.0); // wide updraft range independent of vision
    let gx_m = rng.uniform(-0.85, 0.85);    // completely independent of fire_x!
    let gz_m = rng.uniform(4.8, 6.2);

    EpisodeConfig {
        ball_pos: [0, 98304, 65536],
        ball_vel: [0, 0, 0],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 49152, // 0.75 m cup
        barrier_x0: -144179, // -2.2m .. +2.2m solid opaque screen occluding the fire (y=0.5m) from drone eyes!
        barrier_x1: 144179,
        barrier_y1: 72090,   // 1.10m tall: blocks sightline to fire behind barrier while allowing arc throws over top!
        barrier_z0: 131072,  // z = 2.0m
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
            wind_gust_q: 12000,
            cam_jitter_bam: 40,
        },
        obj_props: ObjectPropsConfig {
            ball_mass_q16: 65536,
            ball_chem: ChemClass::SweetSafe,
            fire_x_q16: (fire_x_m * 65536.0) as i32,
            fire_z_q16: (fire_z_m * 65536.0) as i32,
            fire_power_q16: (updraft_m * 1.4 * 65536.0) as i32, // thermal power scales physically with updraft!
            fire_radius_q16: 58982,                             // 0.90 m burn radius
            fire_updraft_q16: (updraft_m * 65536.0) as i32,
            sense_noise_q: 120,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    }
}

/// Fly a short safe 3-point lateral hover-probe in front of the barrier (`z = 1.2m`, `x = -1.2, 0.0, +1.2`)
/// sampling ONLY the 6-face hull thermal skin (`therm_out[0..8]`) + goal eye rays (local-observation).
fn probe_thermal_gradient(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    ep: EpisodeConfig,
) -> Result<Vec<f32>, String> {
    let (obs0, _) = host.reset_drone(
        ep,
        PerturbationConfig::default(),
        DronePerturbation::default(),
    )?;
    // View goal from elevated vantage (y=2.4m above barrier) strictly in 16x12 eyes
    let mut goal_f = extract_ray_centroids(&obs0).1;
    let waypoints = [
        (0.0f32, 2.35f32, 0.85f32),
        (-1.15f32, 1.00f32, 1.35f32),
        (1.15f32, 1.00f32, 1.35f32),
    ];
    let mut therm_feats = Vec::with_capacity(28);
    for (wi, &(wx, wy, wz)) in waypoints.iter().enumerate() {
        let mut last_o: Option<AgentObservation> = None;
        for _ in 0..22 {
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
            last_o = Some(o);
        }
        let o = last_o.unwrap();
        if wi == 0 {
            let gf = extract_ray_centroids(&o).1;
            if gf[3] > 0.0 {
                goal_f = gf;
            }
        }
        // Encode 6-face thermal readings + center + X/Z spatial gradients
        for k in 0..7 {
            therm_feats.push(o.thermal[k] as f32 / 4096.0);
        }
        therm_feats.push((o.thermal[0] - o.thermal[1]) as f32 / 512.0); // dT/dx gradient!
        therm_feats.push((o.thermal[4] - o.thermal[5]) as f32 / 512.0); // dT/dz gradient!
    }
    therm_feats.extend_from_slice(&goal_f);
    debug_assert_eq!(therm_feats.len(), 31);
    Ok(therm_feats)
}

/// Run the full Milestone 6 (Phase A) Vision-Blind Benchmarks (Tasks 6A & 6B).
pub fn run_milestone6_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<Milestone6Report, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let model_specs: [(&str, QuantMode, bool); 3] = [
        ("FP32 Baseline (H=64)", QuantMode::Fp32, false),
        ("WrelaCustom Ternary (1.58 b/e + VecSD, H=64)", QuantMode::Ternary, true),
        ("WrelaCustom W(F4) (0.6875 b/e + VecSD, H=64)", QuantMode::WF4, true),
    ];

    // ======================== TASK 6A: Touch/Mass + Contact-Taste ========================
    let mut tr_rng = Rng::new(81_001);
    let mut te_rng = Rng::new(91_001);
    let n_train_a = 180;
    let n_test_a = 24;

    host.sensory_cfg = SensoryBusConfig {
        touch: SenseSwitch::On,
        taste: SenseSwitch::On,
        thermal: SenseSwitch::On,
        ..SensoryBusConfig::default()
    };
    let mut ax_train = Vec::with_capacity(n_train_a);
    let mut ay_train = Vec::with_capacity(n_train_a);
    for i in 0..n_train_a {
        let ep = sample_task6a_episode(&mut tr_rng, 81_000 + i as i32);
        ax_train.push(probe_ball_physically(engine, &mut host, ep)?);
        ay_train.push(vec![
            if ep.obj_props.ball_chem.is_hazard() { 0.0 } else { 1.0 },
            (ep.obj_props.ball_mass_q16 as f32 / 65536.0 - 1.0),
            (ep.wind_x as f32 / 65536.0) / 3.0,
            (ep.goal_x as f32 / 65536.0) / 2.0,
            (ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
            (ep.gravity_y as f32 / 65536.0 + 9.6) / 1.5, // [M6-1] predict gravity_y strictly from eyes (zero oracle!)
        ]);
    }

    let mut a_test_eps = Vec::with_capacity(n_test_a);
    for i in 0..n_test_a {
        a_test_eps.push(sample_task6a_episode(&mut te_rng, 91_000 + i as i32));
    }

    // Pre-collect test features for all 3 causal switch settings (ON / OFF / SCRAMBLED)
    let mut a_test_feats: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            touch: *sw,
            taste: *sw,
            thermal: SenseSwitch::On,
            ..SensoryBusConfig::default()
        };
        for &ep in &a_test_eps {
            a_test_feats[si].push(probe_ball_physically(engine, &mut host, ep)?);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task6a = Vec::new();
    for (mname, qmode, use_vecsd) in model_specs {
        let mut chem_ok = [0usize; 3];
        let mut mass_err = [0.0f32; 3];
        let mut haz_tot = [0usize; 3];
        let mut haz_rej = [0usize; 3];
        let mut safe_tot = [0usize; 3];
        let mut safe_hit = [0usize; 3];
        let mut util_sum = [0.0f32; 3];

        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 16,
                hidden_dim: 64,
                out_dim: 6,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut model = RecurrentModel::new(cfg, seed + 1401);
            train_supervised(&mut model, &ax_train, &ay_train, 70, 16, 0.006, seed + 1401);

            for si in 0..3 {
                for (ei, &ep) in a_test_eps.iter().enumerate() {
                    let o = model.forward_with_budget(&a_test_feats[si][ei], None, None);
                    let p_safe = o.y[0].clamp(0.0, 1.0);
                    let est_mass = (o.y[1] + 1.0).clamp(0.4, 2.2);
                    let true_mass = ep.obj_props.ball_mass_q16 as f32 / 65536.0;
                    mass_err[si] += (est_mass - true_mass).abs();

                    let is_haz = ep.obj_props.ball_chem.is_hazard();
                    let pred_safe = p_safe >= 0.5;
                    if pred_safe != is_haz {
                        chem_ok[si] += 1;
                    }
                    if is_haz {
                        haz_tot[si] += 1;
                    } else {
                        safe_tot[si] += 1;
                    }

                    // Risk-averse decision under (+1 safe hit / -2 miss or hazard throw / 0 abstain)
                    if p_safe < 0.667 {
                        // Abstain (reject ball safely!)
                        if is_haz {
                            haz_rej[si] += 1;
                        }
                    } else {
                        // Commit to throwing using calibrated inner `.Wrela` sim with inferred ball mass & gravity!
                        let est_grav = (o.y[5] * 1.5 - 9.6).clamp(-12.0, -7.5);
                        let sp = InnerSimParams {
                            gravity_y: (est_grav * 65536.0) as i32,
                            wind_x: ((o.y[2] * 3.0).clamp(-3.5, 3.5) * 65536.0) as i32,
                            restitution_q16: 49152,
                            drag_q16: 65208,
                            goal_x: ((o.y[3] * 2.0).clamp(-2.0, 2.0) * 65536.0) as i32,
                            goal_z: ((o.y[4] * 2.0 + 5.0).clamp(3.2, 6.8) * 65536.0) as i32,
                            goal_radius: ep.goal_radius,
                            ball_mass_q16: (est_mass * 65536.0) as i32,
                            ..InnerSimParams::default()
                        };
                        let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                        let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                        let (_, hit) = run_outer_irreversible_shot(
                            &mut host,
                            ep,
                            PerturbationConfig::default(),
                            sy,
                            spitch,
                            sspd,
                        )?;
                        if is_haz {
                            util_sum[si] -= 2.0; // Catastrophic hazard launch penalty!
                        } else if hit {
                            safe_hit[si] += 1;
                            util_sum[si] += 1.0;
                        } else {
                            util_sum[si] -= 2.0;
                        }
                    }
                }
            }
        }
        let tot = (seeds.len() * n_test_a) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            task6a.push(Task6ARow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                chem_acc_pct: 100.0 * (chem_ok[si] as f32) / tot,
                mass_mae: mass_err[si] / tot,
                haz_reject_pct: 100.0 * (haz_rej[si] as f32) / (haz_tot[si].max(1) as f32),
                safe_hit_pct: 100.0 * (safe_hit[si] as f32) / (safe_tot[si].max(1) as f32),
                net_utility: util_sum[si] / tot,
            });
        }
    }

    // ======================== TASK 6B: Occluded Fire Avoidance + Updraft ========================
    let mut btr_rng = Rng::new(82_001);
    let mut bte_rng = Rng::new(92_001);
    let n_train_b = 160;
    let n_test_b = 20;

    host.sensory_cfg = SensoryBusConfig::default();
    let mut bx_train = Vec::with_capacity(n_train_b);
    let mut by_train = Vec::with_capacity(n_train_b);
    for i in 0..n_train_b {
        let ep = sample_task6b_episode(&mut btr_rng, 82_000 + i as i32);
        bx_train.push(probe_thermal_gradient(engine, &mut host, ep)?);
        by_train.push(vec![
            (ep.obj_props.fire_x_q16 as f32 / 65536.0) / 2.0,
            (ep.obj_props.fire_z_q16 as f32 / 65536.0 - 3.0) / 1.0,
            (ep.obj_props.fire_updraft_q16 as f32 / 65536.0 - 18.0) / 5.0,
            (ep.goal_x as f32 / 65536.0) / 2.0,
            (ep.goal_z as f32 / 65536.0 - 5.5) / 1.5,
        ]);
    }
    let mut b_test_eps = Vec::with_capacity(n_test_b);
    for i in 0..n_test_b {
        b_test_eps.push(sample_task6b_episode(&mut bte_rng, 92_000 + i as i32));
    }

    let mut b_test_feats: [Vec<Vec<f32>>; 3] = Default::default();
    for (si, sw) in [SenseSwitch::On, SenseSwitch::Off, SenseSwitch::Scrambled]
        .iter()
        .enumerate()
    {
        host.sensory_cfg = SensoryBusConfig {
            touch: SenseSwitch::On,
            taste: SenseSwitch::On,
            thermal: *sw,
            ..SensoryBusConfig::default()
        };
        for &ep in &b_test_eps {
            b_test_feats[si].push(probe_thermal_gradient(engine, &mut host, ep)?);
        }
    }
    host.sensory_cfg = SensoryBusConfig::default();

    let mut task6b = Vec::new();
    for (mname, qmode, use_vecsd) in model_specs {
        let mut burn_free = [0usize; 3];
        let mut goal_hits = [0usize; 3];
        let mut err_sum = [0.0f32; 3];
        let mut util_sum = [0.0f32; 3];

        for &seed in seeds {
            let cfg = ModelConfig {
                in_dim: 31,
                hidden_dim: 64,
                out_dim: 5,
                max_ticks: 4,
                min_ticks: 4,
                quant_mode: qmode,
                use_vecsd,
                adaptive_ticks: false,
                stop_delta_thresh: 0.0,
            };
            let mut model = RecurrentModel::new(cfg, seed + 1501);
            train_supervised(&mut model, &bx_train, &by_train, 70, 16, 0.006, seed + 1501);

            for si in 0..3 {
                for (ei, &ep) in b_test_eps.iter().enumerate() {
                    let o = model.forward_with_budget(&b_test_feats[si][ei], None, None);
                    let fx_est = (o.y[0] * 2.0).clamp(-2.5, 2.5);
                    let fz_est = (o.y[1] * 1.0 + 3.0).clamp(2.2, 4.0);
                    let up_est = (o.y[2] * 5.0 + 18.0).clamp(0.0, 26.0);
                    let gx_est = (o.y[3] * 2.0).clamp(-2.5, 2.5);
                    let gz_est = (o.y[4] * 1.5 + 5.5).clamp(3.8, 7.2);

                    // 1. Physical Navigation around occluded fire (fly past barrier to fixed waypoint z = 2.95m
                    //    choosing the safe corridor side from fx_est — local-observation fire_z!)
                    let safe_side_x = if fx_est >= 0.0 { -1.05f32 } else { 1.05f32 };
                    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
                    for _ in 0..44 {
                        let dp = host.drone_proprio()?;
                        let ax = (((safe_side_x - dp.pos[0] as f32 / 65536.0) * 30.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let ay = (((1.48 - dp.pos[1] as f32 / 65536.0) * 30.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
                            .clamp(-30.0, 30.0) * 65536.0) as i32;
                        let az = (((2.95 - dp.pos[2] as f32 / 65536.0) * 28.0
                            - dp.vel[2] as f32 / 65536.0 * 7.5)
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
                    let burned = host.host_eval_metrics()?.drone_burn_ticks > 0;
                    if !burned {
                        burn_free[si] += 1;
                    }

                    // 2. Thermal Updraft Inner-Sim Synthesis: compile inner `.Wrela` sim WITH inferred fire updraft
                    //    (zero mode-branching — uses model's pure prediction across ON / OFF / SCRAMBLED!)
                    let sp = InnerSimParams {
                        gravity_y: ep.gravity_y,
                        wind_x: 0,
                        restitution_q16: 44_564, // neutral 0.68 prior (zero oracle ep.restitution_q16)
                        drag_q16: ep.drag_q16,
                        goal_x: (gx_est * 65536.0) as i32,
                        goal_z: (gz_est * 65536.0) as i32,
                        goal_radius: ep.goal_radius,
                        barrier_x0: ep.barrier_x0,
                        barrier_x1: ep.barrier_x1,
                        barrier_y1: ep.barrier_y1,
                        barrier_z0: ep.barrier_z0,
                        fire_x_q16: (fx_est * 65536.0) as i32,
                        fire_z_q16: (fz_est * 65536.0) as i32,
                        fire_radius_q16: ep.obj_props.fire_radius_q16,
                        fire_updraft_q16: (up_est * 65536.0) as i32,
                        ..InnerSimParams::default()
                    };
                    let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                    let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                    let (d, hit) = run_outer_irreversible_shot(
                        &mut host,
                        ep,
                        PerturbationConfig::default(),
                        sy,
                        spitch,
                        sspd,
                    )?;
                    err_sum[si] += d;
                    if hit {
                        goal_hits[si] += 1;
                    }
                    let mut u = if hit { 1.0 } else { 0.0 };
                    if burned {
                        u -= 2.0; // -2.0 thermal burn damage penalty!
                    }
                    util_sum[si] += u;
                }
            }
        }
        let tot = (seeds.len() * n_test_b) as f32;
        for (si, sname) in ["ON", "OFF", "SCRAMBLED"].iter().enumerate() {
            task6b.push(Task6BRow {
                model_name: mname.to_string(),
                sense_mode: sname.to_string(),
                burn_free_pct: 100.0 * (burn_free[si] as f32) / tot,
                goal_hit_pct: 100.0 * (goal_hits[si] as f32) / tot,
                mean_err_m: err_sum[si] / tot,
                net_utility: util_sum[si] / tot,
            });
        }
    }

    Ok(Milestone6Report {
        seeds: seeds.to_vec(),
        task6a,
        task6b,
    })
}
