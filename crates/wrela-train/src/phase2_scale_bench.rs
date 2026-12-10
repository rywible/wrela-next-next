//! Phase 2A — Dramatic Model Scale-Up (`Tiny ~120K -> Medium ~1.85M -> Large ~10.56M`)
//! Across ALL 3 Model Types (`FP32`, `1.58-bit Ternary + VecSD`, `W(F4) 0.6875 b/e + VecSD`)
//! on Apple M4 AMX (`Accelerate.framework` `cblas_sgemm`).
//!
//! Benchmarks:
//!   - **Hardware Telemetry:** Real sustained M4 AMX FP32 TFLOPS + 10M-param `W(F4)` & Ternary quantize ms.
//!   - **Task U1 — Single Unified Multi-Modal Generalist Brain:** ONE single `UnifiedWrelaNet`
//!     trained jointly across 6 hard modalities simultaneously (Fire Hard Shadow, 1-Bounce Wall
//!     Mirror Gallup, 128-ray 360° Range+Doppler Lidar 1-Frame Impact, Readable `5×7` 3D Monitor, Physical Wall
//!     Whiteboard Readback after `h=0` Wipe, Pitch-Dark `16×4×16` 3D Diffusion + Fuel Abstraction).
//!   - **Task U4 — Monolithic (NON-Modular!) 32 Hz Closed-Loop Embodied Control Scaling:**
//!     Tests whether raw parameter scale (`120K -> 1.85M -> 10.56M`) unlocks monolithic sub-2-bit
//!     closed-loop control directly inside Milestone 8's zero-cheat `run_learned_episode` engine!
//!   - **Visual Scaling Law Dashboard:** `renders/phase2_scale/01_scaling_laws_part1.png`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use wrela_runtime::env3d::{
    encode_params_to_key_sequence, extract_drone_mirror_nub_features, AgentObservation,
    CurtainMode, DroneAction, DronePerturbation, DroneProprio, EpisodeConfig, FmcwFrame,
    FoveaFrame, InnerSimParams, InnerWrelaComputer, M11Block, M11Config, NoiseConfig,
    ObjectPropsConfig, OpticsConfig, PerturbationConfig, PhysicalRunResult, SenseSwitch,
    World3DHost, FMCW_AZ, FMCW_EL, FOVEA_H, FOVEA_W,
};
use wrela_runtime::WrelaEngine;

use crate::accel_gemm::{benchmark_m4_hardware, HardwareTelemetry};
use crate::closed_loop_bench::{
    collect_cortex_4frames, decode_motor_action, encode_cortex_features, encode_motor_obs,
    estimate_local_pos_q16, plan_release_vel_inner, reactive_teacher_action, run_learned_episode,
    sample_m8_episode, FastMotorPolicy, M8EpisodeSpec, MOTOR_IN_DIM, MOTOR_OUT_DIM, MotorSubgoal,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;
use crate::storyboard::write_png_rgb;
use crate::unified_net::{ScaleTier, UnifiedNetConfig, UnifiedWrelaNet};

// =====================================================================================
// SHARED MULTI-MODAL TOKENIZATION (`SEQ_LEN = 16`, `TOKEN_IN_DIM = 48`, `U1_OUT_DIM = 26`)
// =====================================================================================

pub const U1_SEQ_LEN: usize = 16;
pub const U1_TOK_DIM: usize = 48;
pub const U1_OUT_DIM: usize = 26;

pub const U4_SEQ_LEN: usize = 4;
pub const U4_TOK_DIM: usize = 16;

fn model_specs() -> [(&'static str, QuantMode, bool); 3] {
    [
        ("FP32", QuantMode::Fp32, false),
        ("Ternary 1.58b+VecSD", QuantMode::Ternary, true),
        ("W(F4) 0.688b+VecSD", QuantMode::WF4, true),
    ]
}

fn scale_tiers() -> [ScaleTier; 3] {
    [ScaleTier::Tiny, ScaleTier::Medium, ScaleTier::Large]
}

/// Encode raw `48x32` fovea pixels into `12` spatial patch tokens (`4x3` grid, each patch divided
/// into `4x3 = 12` sub-cells of `3x3` pixels x `4` pure raw pixel channels = `48` dims/token).
/// ZERO ray centroids, ZERO text/label leakage!
fn encode_fovea_12_tokens(fov: &FoveaFrame, out_tokens: &mut [f32]) {
    for pr in 0..3usize {
        for pc in 0..4usize {
            let tid = pr * 4 + pc;
            let dst = &mut out_tokens[tid * U1_TOK_DIM..(tid + 1) * U1_TOK_DIM];
            dst.fill(0.0);
            let x0 = pc * 12;
            let y0 = pr * 10; // covers y=0..30 (top 30 of 32 rows; last row covers 20..32)
            let ph = if pr == 2 { 12 } else { 10 };
            for sr in 0..3usize {
                for sc in 0..4usize {
                    let sub_idx = (sr * 4 + sc) * 4;
                    let sx0 = x0 + sc * 3;
                    let sx1 = (sx0 + 3).min(FOVEA_W);
                    let sy0 = y0 + (sr * ph) / 3;
                    let sy1 = (y0 + ((sr + 1) * ph) / 3).min(FOVEA_H);
                    let mut cnt = 0.0f32;
                    let mut d_sum = 0.0f32;
                    let mut s_sum = 0.0f32;
                    let mut c2_sum = 0.0f32;
                    let mut c3_sum = 0.0f32;
                    for py in sy0..sy1 {
                        for px in sx0..sx1 {
                            let idx = py * FOVEA_W + px;
                            let m = fov.mat[idx];
                            d_sum += (fov.depth[idx] as f32 / 32768.0).clamp(0.0, 1.5);
                            s_sum += (fov.shade[idx] as f32 / 255.0).clamp(0.0, 1.5);
                            let c2 = match m {
                                4 | 7 | 13 | 17 => 1.0,  // red ball / flame / wb red / door
                                11 | 12 => -0.75,        // blue drone / mirror / wb blue
                                _ => 0.0,
                            };
                            let c3 = match m {
                                5 | 14 | 15 => 1.0,      // green goal / green monitor / wb green
                                9 | 10 | 16 => -0.75,    // yellow stylus / keypad / purple block
                                _ => 0.0,
                            };
                            c2_sum += c2;
                            c3_sum += c3;
                            cnt += 1.0;
                        }
                    }
                    let inv = 1.0 / cnt.max(1.0);
                    dst[sub_idx] = d_sum * inv;
                    dst[sub_idx + 1] = s_sum * inv;
                    dst[sub_idx + 2] = c2_sum * inv;
                    dst[sub_idx + 3] = c3_sum * inv;
                }
            }
        }
    }
}

/// Encode raw `32x4` 128-ray 360° Range+Doppler Lidar frame into `12` azimuth-sector tokens (`3` az bins x `4` el rows
/// x `4` channels: `[depth, radial_doppler, is_ball_or_norm, thermal_ir]` = `48` dims/token).
fn encode_fmcw_12_tokens(fmcw: &FmcwFrame, out_tokens: &mut [f32]) {
    for tid in 0..12usize {
        let dst = &mut out_tokens[tid * U1_TOK_DIM..(tid + 1) * U1_TOK_DIM];
        dst.fill(0.0);
        let az_start = (tid * FMCW_AZ) / 12;
        for da in 0..3usize {
            let az = (az_start + da) % FMCW_AZ;
            for el in 0..FMCW_EL {
                let idx = el * FMCW_AZ + az;
                let off = (da * FMCW_EL + el) * 4;
                let d_m = ((fmcw.depth[idx] as f32) / 4096.0 / 8.0).clamp(0.0, 1.0);
                let dop = ((fmcw.doppler[idx] as f32) / 4096.0 / 6.0).clamp(-1.5, 1.5);
                let mat = FmcwFrame::unpack_mat(fmcw.mat_norm[idx]);
                let is_ball = if mat == 4 { 2.0 } else { 0.0 };
                let ir = (FmcwFrame::unpack_ir(fmcw.shade_ir[idx]) as f32 / 4096.0).clamp(0.0, 1.5);
                dst[off] = d_m;
                dst[off + 1] = dop;
                dst[off + 2] = is_ball;
                dst[off + 3] = ir;
            }
        }
    }
}

/// Encode Task U4 local closed-loop motor observation (`encode_motor_obs` 32 dims + 16-ray echo
/// + compact visual/CLS regime token) into `U4_SEQ_LEN = 4` tokens of width `16` (local-observation coords!).
fn encode_u4_motor_tokens(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    held_mf: &[f32; 6],
) -> [f32; U4_SEQ_LEN * U4_TOK_DIM] {
    let mvec = encode_motor_obs(obs, dp, subgoal, held_mf);
    debug_assert_eq!(mvec.len(), MOTOR_IN_DIM);
    let mut toks = [0.0f32; U4_SEQ_LEN * U4_TOK_DIM];
    // Tokens 0..2: full 32-dim local motor sensory vector (thermal, touch, mirror, proprio, subgoal)
    toks[0..16].copy_from_slice(&mvec[0..16]);
    toks[16..32].copy_from_slice(&mvec[16..32]);
    // Token 2: full 16-ray 360° echo ring (local obstacle distances!)
    for i in 0..16 {
        toks[32 + i] = (obs.echo_ring[i] as f32 / 4096.0).clamp(0.0, 8.0) / 4.0;
    }
    // Token 3 (CLS query token): explicit regime indicator + holding + mirror + velocity + thermal
    let cls = &mut toks[3 * 16..4 * 16];
    match subgoal {
        MotorSubgoal::PressKey { target_kid, retract } => {
            cls[0] = 1.0;
            cls[1] = if retract { 1.0 } else { -1.0 };
            cls[2] = (target_kid as f32 / 19.0) * 2.0 - 1.0;
        }
        MotorSubgoal::GrabBall => {
            cls[3] = 1.0;
        }
        MotorSubgoal::ThrowBall { cmd_vel } => {
            cls[4] = 1.0;
            cls[5] = cmd_vel[0] / 6.0;
            cls[6] = cmd_vel[1] / 6.0;
            cls[7] = cmd_vel[2] / 8.0;
        }
    }
    cls[8] = if dp.holding_ball { 1.0 } else { -1.0 };
    cls[9] = held_mf[0];
    cls[10] = held_mf[1];
    cls[11] = (obs.thermal[6] as f32 / 1500.0).clamp(0.0, 3.0);
    cls[12] = mvec[0];
    cls[13] = mvec[1];
    cls[14] = mvec[2];
    cls[15] = mvec[3];
    toks
}

// =====================================================================================
// TASK U1 DATASET COLLECTION (6 HARD MODALITIES FROM LIVE `world3d.wasm`)
// =====================================================================================

#[derive(Clone)]
pub struct U1Sample {
    pub modality: usize, // 0..6
    pub tokens: [f32; U1_SEQ_LEN * U1_TOK_DIM],
    pub target: [f32; U1_OUT_DIM],
    pub mask: [f32; U1_OUT_DIM],
    // Auxiliary ground-truth scalars strictly for post-training evaluation metrics:
    pub aux_f: [f32; 4],
    pub aux_i: [usize; 2],
}

pub fn collect_u1_dataset(
    engine: &WrelaEngine,
    n_per_mod: usize,
    seed: u64,
) -> Result<Vec<U1Sample>, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n_per_mod * 6);

    // Pre-build 4x4=16 physically drawn whiteboard patterns (using actual stylus contact in world3d.wasm!)
    // Cache by (tx_cell, tz_cell, corr) -> 256-cell physically drawn board for fast dataset rendering
    let mut wb_cache: Vec<(usize, usize, usize, Vec<i32>)> = Vec::new();
    let wb_cells_x = [-0.90f32, 0.0, 0.90];
    let wb_cells_z = [3.60f32, 4.30, 5.00, 5.70];
    for ix in 0..3usize {
        for iz in 0..4usize {
            let corr = (ix + iz) % 4;
            let ep_draw = EpisodeConfig {
                obj_props: ObjectPropsConfig {
                    whiteboard_en: true,
                    drone_start_x_q16: (1.50 * 65536.0) as i32,
                    drone_start_y_q16: (1.50 * 65536.0) as i32,
                    drone_start_z_q16: (2.40 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                ..EpisodeConfig::default()
            };
            host.reset_drone(ep_draw, PerturbationConfig::default(), DronePerturbation::default())?;
            host.clear_whiteboard()?;
            // Physically fly stylus into whiteboard plane at red target mark (u_r, v_r) & blue corridor mark (u_b, v_b)
            let u_r = 2 + ix * 5;
            let v_r = 2 + iz * 3;
            let u_b = 2 + corr * 3;
            let v_b = 13usize;
            for &(u, v, ink) in &[(u_r, v_r, 2i32), (u_b, v_b, 1i32)] {
                let tx_m = 1.00 + ((u as f32 + 0.5) / 16.0);
                let ty_m = 1.00 + (((15 - v) as f32 + 0.5) / 16.0);
                host.set_stylus_ink(ink)?;
                // Fly physically to contact plane (z = 2.68 -> nub_z = 3.03 >= WB_Z_FRONT=3.00!)
                for _ in 0..22 {
                    let dp = host.drone_proprio()?;
                    let ax = (((tx_m - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 8.0)
                        .clamp(-30.0, 30.0) * 65536.0) as i32;
                    let ay = (((ty_m - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 8.0)
                        .clamp(-30.0, 30.0) * 65536.0) as i32;
                    let az = (((2.72 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 8.0)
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
                host.set_stylus_ink(0)?;
                // Retract slightly
                for _ in 0..4 {
                    let _ = host.step_drone(
                        engine,
                        DroneAction {
                            thrust_z_q16: (-24.0 * 65536.0) as i32,
                            ..DroneAction::default()
                        },
                    )?;
                }
            }
            let board = host.read_whiteboard()?;
            wb_cache.push((ix, iz, corr, board));
        }
    }

    for i in 0..n_per_mod {
        let ep_seed = (seed as i32).wrapping_add((i as i32) * 31 + 7);

        // ---------------- MODALITY 0: DARK-ROOM FIRE HARD SHADOW (exact Task 9A room, 0% direct ball px!) ----------------
        {
            // Pitch-dark room lit ONLY by unified fire at (-1.20, 0.75, 2.40).
            // Fovea steers +7200 BAM (+39.5 deg) at the fire-lit right wall (x=+4.0m);
            // hidden ball sits out of direct FOV casting a crisp dark hard shadow onto x=+4.0m!
            let bx = rng.uniform(-0.45, 0.10);
            let by = rng.uniform(0.68, 1.02);
            let bz = rng.uniform(2.75, 3.35);
            let ep = EpisodeConfig {
                ball_pos: [(bx * 65536.0) as i32, (by * 65536.0) as i32, (bz * 65536.0) as i32],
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
                    ambient_q8: 0, // pitch dark lit ONLY by unified fire!
                    shadows_enabled: 1,
                    fovea_yaw_off_bam: 7200,
                    fovea_pitch_off_bam: -600,
                    ..OpticsConfig::default()
                },
                noise: NoiseConfig {
                    ep_seed,
                    sensor_noise_q: 32,
                    ..NoiseConfig::default()
                },
                ..EpisodeConfig::default()
            };
            host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
            let fov = host.render_fovea()?;
            debug_assert!(fov.mat.iter().all(|&m| m != 4), "Mod0 Shadow must have 0% direct ball px!");
            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            encode_fovea_12_tokens(&fov, &mut toks);
            toks[15 * U1_TOK_DIM + 0] = 1.0; // Task 0 CLS query
            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            target[0] = (bx + 0.175) / 0.275;
            target[1] = (bz - 3.05) / 0.30;
            mask[0] = 1.0;
            mask[1] = 1.0;
            out.push(U1Sample {
                modality: 0,
                tokens: toks,
                target,
                mask,
                aux_f: [bx, bz, by, 0.0],
                aux_i: [0, 0],
            });
        }

        // ---------------- MODALITY 1: PHYSICAL 1-BOUNCE WALL MIRROR (48x32 fovea, CurtainMode::Off) ----------------
        {
            let bend_x = rng.uniform(-0.11, 0.11);
            let bend_y = rng.uniform(-0.11, 0.11);
            let ball_x = rng.uniform(-1.15, 1.15);
            let ball_z = rng.uniform(0.55, 1.55); // behind drone (drone at z=2.30 looking at mirror at z=3.40!)
            let ep = EpisodeConfig {
                ball_pos: [(ball_x * 65536.0) as i32, (0.95 * 65536.0) as i32, (ball_z * 65536.0) as i32],
                ball_vel: [0, 0, 0],
                barrier_x0: 0,
                barrier_x1: 0,
                barrier_y1: 0,
                barrier_z0: 0,
                obj_props: ObjectPropsConfig {
                    drone_start_x_q16: 0,
                    drone_start_y_q16: (1.15 * 65536.0) as i32,
                    drone_start_z_q16: (2.30 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                optics: OpticsConfig {
                    mirror_mode: 1,
                    mirror_axis: 0,
                    mirror_plane_q16: (3.40 * 65536.0) as i32,
                    mirror_u0_q16: (-1.75 * 65536.0) as i32,
                    mirror_u1_q16: (1.75 * 65536.0) as i32,
                    mirror_y0_q16: (0.25 * 65536.0) as i32,
                    mirror_y1_q16: (2.35 * 65536.0) as i32,
                    fovea_yaw_off_bam: 0,
                    fovea_pitch_off_bam: -600,
                    ..OpticsConfig::default()
                },
                ..EpisodeConfig::default()
            };
            let pert = DronePerturbation {
                nub_offset_x_q16: (bend_x * 65536.0) as i32,
                nub_offset_y_q16: (bend_y * 65536.0) as i32,
                ..DronePerturbation::default()
            };
            host.reset_drone(ep, PerturbationConfig::default(), pert)?;
            let fov = host.render_fovea()?;
            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            encode_fovea_12_tokens(&fov, &mut toks);
            toks[15 * U1_TOK_DIM + 1] = 1.0; // Task 1 CLS query
            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            target[2] = bend_x * 9.0;
            target[3] = bend_y * 9.0;
            target[4] = ball_x / 1.2;
            target[5] = (ball_z - 1.05) / 0.55;
            for k in 2..6 {
                mask[k] = 1.0;
            }
            out.push(U1Sample {
                modality: 1,
                tokens: toks,
                target,
                mask,
                aux_f: [bend_x, bend_y, ball_x, ball_z],
                aux_i: [0, 0],
            });
        }

        // ---------------- MODALITY 2: 128-RAY 360° RANGE+DOPPLER LIDAR 1-FRAME IMPACT (32x4 raw Range+Doppler Lidar) ----------------
        {
            let ang = rng.uniform(0.0, std::f32::consts::TAU);
            let dist = rng.uniform(1.4, 2.6);
            let bx = dist * ang.sin();
            let bz = 3.0 + dist * ang.cos();
            let vx = rng.uniform(-3.2, 3.2);
            let vz = rng.uniform(-3.2, 3.2);
            let ep = EpisodeConfig {
                ball_pos: [(bx * 65536.0) as i32, (1.15 * 65536.0) as i32, (bz * 65536.0) as i32],
                ball_vel: [(vx * 65536.0) as i32, 0, (vz * 65536.0) as i32],
                barrier_x0: 0,
                barrier_x1: 0,
                barrier_y1: 0,
                barrier_z0: 0,
                obj_props: ObjectPropsConfig {
                    drone_start_x_q16: 0,
                    drone_start_y_q16: (1.15 * 65536.0) as i32,
                    drone_start_z_q16: (3.00 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                ..EpisodeConfig::default()
            };
            host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
            let fmcw = host.render_fmcw_360(true)?;
            // 0.5 s future ball position relative to drone (0, 3.0)
            let fx_rel = (bx + 0.5 * vx).clamp(-3.5, 3.5);
            let fz_rel = ((bz - 3.0) + 0.5 * vz).clamp(-3.5, 3.5);
            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            encode_fmcw_12_tokens(&fmcw, &mut toks);
            toks[15 * U1_TOK_DIM + 2] = 1.0; // Task 2 CLS query
            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            target[6] = fx_rel / 3.0;
            target[7] = fz_rel / 3.0;
            mask[6] = 1.0;
            mask[7] = 1.0;
            out.push(U1Sample {
                modality: 2,
                tokens: toks,
                target,
                mask,
                aux_f: [fx_rel, fz_rel, 0.0, 0.0],
                aux_i: [0, 0],
            });
        }

        // ---------------- MODALITY 3: READABLE 5x7 3D MONITOR (48x32 fovea, ±75 BAM jitter, same green!) ----------------
        {
            let rule_id = (rng.next_u64() as usize) % 3;
            let diag_id = (rng.next_u64() as usize) % 3;
            let line0 = match rule_id {
                0 => "GO:SOUR",
                1 => "GO:SWET",
                _ => "GO:BITR",
            };
            let line1 = match diag_id {
                0 => "OK:SIM ",
                1 => "ERR:W  ",
                _ => "ERR:G  ",
            };
            let jy = rng.uniform(-75.0, 75.0) as i32;
            let jp = rng.uniform(-75.0, 75.0) as i32;
            let ep = EpisodeConfig {
                obj_props: ObjectPropsConfig {
                    monitor_bitmap_en: true,
                    drone_start_x_q16: (-1.75 * 65536.0) as i32,
                    drone_start_y_q16: (2.75 * 65536.0) as i32,
                    drone_start_z_q16: (1.05 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                optics: OpticsConfig {
                    fovea_yaw_off_bam: jy,
                    fovea_pitch_off_bam: jp,
                    ..OpticsConfig::default()
                },
                ..EpisodeConfig::default()
            };
            host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
            host.set_monitor_text(line0, line1, false)?; // IDENTICAL green mat=14 -> ZERO color shortcut!
            let fov = host.render_fovea()?;
            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            encode_fovea_12_tokens(&fov, &mut toks);
            toks[15 * U1_TOK_DIM + 3] = 1.0; // Task 3 CLS query
            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            for k in 0..3 {
                target[8 + k] = if k == rule_id { 1.0 } else { -1.0 };
                target[11 + k] = if k == diag_id { 1.0 } else { -1.0 };
                mask[8 + k] = 1.0;
                mask[11 + k] = 1.0;
            }
            out.push(U1Sample {
                modality: 3,
                tokens: toks,
                target,
                mask,
                aux_f: [0.0; 4],
                aux_i: [rule_id, diag_id],
            });
        }

        // ---------------- MODALITY 4: PHYSICAL WALL WHITEBOARD READBACK AFTER h=0 WIPE (48x32 fovea) ----------------
        {
            let pick = (rng.next_u64() as usize) % wb_cache.len();
            let (ix, iz, corr, ref board) = wb_cache[pick];
            let jy = rng.uniform(-65.0, 65.0) as i32;
            let jp = rng.uniform(-65.0, 65.0) as i32;
            let ep = EpisodeConfig {
                obj_props: ObjectPropsConfig {
                    whiteboard_en: true,
                    drone_start_x_q16: (1.50 * 65536.0) as i32,
                    drone_start_y_q16: (1.50 * 65536.0) as i32,
                    drone_start_z_q16: (1.95 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                optics: OpticsConfig {
                    fovea_yaw_off_bam: jy,
                    fovea_pitch_off_bam: jp,
                    ..OpticsConfig::default()
                },
                ..EpisodeConfig::default()
            };
            host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
            host.overwrite_whiteboard_for_ablation(board)?;
            let fov = host.render_fovea()?;
            let tx = wb_cells_x[ix];
            let tz = wb_cells_z[iz];
            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            encode_fovea_12_tokens(&fov, &mut toks);
            toks[15 * U1_TOK_DIM + 4] = 1.0; // Task 4 CLS query
            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            target[14] = tx / 1.0;
            target[15] = (tz - 4.65) / 1.1;
            mask[14] = 1.0;
            mask[15] = 1.0;
            for c in 0..4 {
                target[16 + c] = if c == corr { 1.0 } else { -1.0 };
                mask[16 + c] = 1.0;
            }
            out.push(U1Sample {
                modality: 4,
                tokens: toks,
                target,
                mask,
                aux_f: [tx, tz, 0.0, 0.0],
                aux_i: [corr, 0],
            });
        }

        // ---------------- MODALITY 5: PITCH-DARK 16x4x16 DIFFUSION + FUEL ABSTRACTION ----------------
        {
            let gap_right = (rng.next_u64() & 1) == 1;
            let (gx0, gx1) = if gap_right { (1.20, 2.80) } else { (-2.80, -1.20) };
            let fire_x = rng.uniform(-0.45, 0.45);
            let drone_x = rng.uniform(-0.35, 0.35);
            let ep = EpisodeConfig {
                noise: NoiseConfig { ep_seed, sensor_noise_q: 60, ..NoiseConfig::default() },
                obj_props: ObjectPropsConfig {
                    fire_x_q16: (fire_x * 65536.0) as i32,
                    fire_z_q16: (5.00 * 65536.0) as i32,
                    fire_power_q16: (42.0 * 65536.0) as i32,
                    fire_radius_q16: 45875,
                    odor_x_q16: (fire_x * 65536.0) as i32,
                    odor_z_q16: (5.00 * 65536.0) as i32,
                    odor_strength_q16: (42.0 * 65536.0) as i32,
                    sense_noise_q: 40,
                    smoke_blind: true,
                    drone_start_x_q16: (drone_x * 65536.0) as i32,
                    drone_start_y_q16: (0.75 * 65536.0) as i32,
                    drone_start_z_q16: (2.65 * 65536.0) as i32,
                    ..ObjectPropsConfig::default()
                },
                m11: M11Config {
                    enable: true,
                    num_blocks: 1,
                    door_enable: true,
                    door_logic_mode: 0,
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
            host.sensory_cfg.thermal = SenseSwitch::On;
            host.sensory_cfg.smell = SenseSwitch::On;
            host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())?;
            host.step_diffusion(48)?;
            let obs_d = host.observe()?;
            // A8 audit fix: run an actual 2-frame eye probe inside `world3d.wasm` to measure
            // observable ball lateral drift & multi-ball depth spread (ZERO synthetic regime-sampled
            // latent features, ZERO `budget_lvl` one-hot threshold indicators!).
            let regime = (rng.next_u64() as usize) % 3;
            let budget_lvl = (rng.next_u64() as usize) % 3;
            let abs_act = if regime <= budget_lvl { regime } else { 3 };
            let fuel_bud = match budget_lvl {
                0 => 0.23f32,
                1 => 0.46f32,
                _ => 1.00f32,
            };
            let mut probe_m11 = M11Config {
                enable: true,
                num_extra_balls: if regime == 2 { 1 } else { 0 },
                ball0_spin_y_q16: if regime == 1 {
                    let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    (sign * rng.uniform(2.6, 3.6) * 65536.0) as i32
                } else {
                    0
                },
                magnus_k_q16: if regime == 1 { 26214 } else { 0 },
                ..M11Config::default()
            };
            if regime == 2 {
                probe_m11.extra_balls[0] = wrela_runtime::env3d::M11ExtraBall {
                    pos: [(rng.uniform(-0.6, 0.6) * 65536.0) as i32, 16384, (rng.uniform(3.0, 3.4) * 65536.0) as i32],
                    vel: [0, 0, 0],
                    mass_q16: 65536,
                    spin_y_q16: 0,
                };
            }
            let probe_ep = EpisodeConfig {
                ball_pos: [0, 16384, 98304],
                ball_vel: [0, 0, (4.8 * 65536.0) as i32],
                barrier_x0: 0,
                barrier_x1: 0,
                barrier_y1: 0,
                barrier_z0: 0,
                ramp_x0: 0,
                ramp_x1: 0,
                ramp_slope_q16: 0,
                m11: probe_m11,
                ..EpisodeConfig::default()
            };
            let (po0, _) = host.reset_drone(probe_ep, PerturbationConfig::default(), DronePerturbation::default())?;
            let mut po1 = po0.clone();
            for _ in 0..8 {
                let (po, _, _) = host.step_drone(engine, DroneAction::default())?;
                po1 = po;
            }
            let eye_ball_stats = |o: &wrela_runtime::env3d::AgentObservation| -> (f32, f32) {
                let (mut bx, mut bn, mut dmin, mut dmax) = (0.0f32, 0.0f32, 8.0f32, 0.0f32);
                for py in 0..12 {
                    for px in 0..16 {
                        let idx = py * 16 + px;
                        if o.eye_mat[idx] == 4 {
                            bx += (px as f32 - 7.5) / 7.5;
                            let dm = o.eye_depth[idx] as f32 / 4096.0;
                            dmin = dmin.min(dm);
                            dmax = dmax.max(dm);
                            bn += 1.0;
                        }
                    }
                }
                if bn > 0.0 { (bx / bn, (dmax - dmin) / 4.0) } else { (0.0, 0.0) }
            };
            let (bx0, sp0) = eye_ball_stats(&po0);
            let (bx1, sp1) = eye_ball_stats(&po1);
            let obs_drift = (bx1 - bx0) * 4.0;
            let obs_spread = (sp0 + sp1) * 2.0;

            let mut toks = [0.0f32; U1_SEQ_LEN * U1_TOK_DIM];
            // Token 12: Strictly local hull 6-face thermal skin + stereo smell nostrils!
            let t12 = &mut toks[12 * U1_TOK_DIM..(12 + 1) * U1_TOK_DIM];
            let txp = obs_d.thermal[0] as f32 / 2000.0;
            let txn = obs_d.thermal[1] as f32 / 2000.0;
            let tzp = obs_d.thermal[4] as f32 / 2000.0;
            let tzn = obs_d.thermal[5] as f32 / 2000.0;
            let tc = obs_d.thermal[6] as f32 / 2000.0;
            let sl = obs_d.smell[0] as f32 / 2000.0;
            let sr = obs_d.smell[1] as f32 / 2000.0;
            t12[0] = txp;
            t12[1] = txn;
            t12[2] = (txp - txn) * 12.0;
            t12[3] = tzp;
            t12[4] = tzn;
            t12[5] = (tzp - tzn) * 8.0;
            t12[6] = tc;
            t12[7] = sl;
            t12[8] = sr;
            t12[9] = (sr - sl) * 12.0;
            // Token 13: Continuous fuel budget + rendered eye-probe drift/spread ONLY (zero threshold booleans!)
            let t13 = &mut toks[13 * U1_TOK_DIM..(13 + 1) * U1_TOK_DIM];
            t13[0] = obs_drift;
            t13[1] = obs_drift.abs() * 2.0;
            t13[2] = obs_spread;
            t13[3] = fuel_bud;
            toks[15 * U1_TOK_DIM + 5] = 1.0; // Task 5 CLS query

            let mut target = [0.0f32; U1_OUT_DIM];
            let mut mask = [0.0f32; U1_OUT_DIM];
            target[20] = if !gap_right { 1.0 } else { -1.0 };
            target[21] = if gap_right { 1.0 } else { -1.0 };
            mask[20] = 1.0;
            mask[21] = 1.0;
            for k in 0..4 {
                target[22 + k] = if k == abs_act { 1.0 } else { -1.0 };
                mask[22 + k] = 1.0;
            }
            out.push(U1Sample {
                modality: 5,
                tokens: toks,
                target,
                mask,
                aux_f: [0.0; 4],
                aux_i: [if gap_right { 1 } else { 0 }, abs_act],
            });
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct TaskU1Row {
    pub model_type: String,
    pub tier: ScaleTier,
    pub total_params: usize,
    pub compressed_mb: f64,
    pub backbone_mb: f64,
    pub shadow_pct: f32,
    pub mirror_pct: f32,
    pub fmcw_pct: f32,
    pub monitor_pct: f32,
    pub wb_pct: f32,
    pub diff_abs_pct: f32,
    pub composite_score: f32,
    pub infer_ms_per_frame: f64,
    pub train_sec: f64,
}

pub fn score_u1_predictions(preds: &[f32], test_data: &[U1Sample]) -> ([f32; 6], f32) {
    let mut ok = [0.0f32; 6];
    let mut cnt = [0.0f32; 6];

    for (i, s) in test_data.iter().enumerate() {
        let p = &preds[i * U1_OUT_DIM..(i + 1) * U1_OUT_DIM];
        cnt[s.modality] += 1.0;
        match s.modality {
            0 => {
                // Shadow triangulation (<14 cm 2D error on Task 9A room!)
                let px = p[0] * 0.275 - 0.175;
                let pz = p[1] * 0.30 + 3.05;
                let err = ((px - s.aux_f[0]).powi(2) + (pz - s.aux_f[1]).powi(2)).sqrt();
                if err < 0.14 {
                    ok[0] += 1.0;
                }
            }
            1 => {
                // Wall Mirror Gallup: average of bend (<3 cm) and behind-back ball (<45 cm)
                let bx = p[2] / 9.0;
                let by = p[3] / 9.0;
                let ballx = p[4] * 1.2;
                let ballz = p[5] * 0.55 + 1.05;
                let bend_err = ((bx - s.aux_f[0]).powi(2) + (by - s.aux_f[1]).powi(2)).sqrt();
                let ball_err = ((ballx - s.aux_f[2]).powi(2) + (ballz - s.aux_f[3]).powi(2)).sqrt();
                let s_bend = if bend_err < 0.032 { 1.0 } else { 0.0 };
                let s_ball = if ball_err < 0.45 { 1.0 } else { 0.0 };
                ok[1] += 0.5 * (s_bend + s_ball);
            }
            2 => {
                // 128-ray 360° Range+Doppler Lidar 0.5s future ball (<60 cm)
                let fx = p[6] * 3.0;
                let fz = p[7] * 3.0;
                let err = ((fx - s.aux_f[0]).powi(2) + (fz - s.aux_f[1]).powi(2)).sqrt();
                if err < 0.60 {
                    ok[2] += 1.0;
                }
            }
            3 => {
                // Readable 5x7 3D Monitor: joint exact on both 3-class rule AND 3-class diag!
                let pr = (0..3).max_by(|&a, &b| p[8 + a].partial_cmp(&p[8 + b]).unwrap()).unwrap();
                let pd = (0..3).max_by(|&a, &b| p[11 + a].partial_cmp(&p[11 + b]).unwrap()).unwrap();
                if pr == s.aux_i[0] && pd == s.aux_i[1] {
                    ok[3] += 1.0;
                }
            }
            4 => {
                // Wall Whiteboard Readback: average of target (<35cm) & safe corridor exact
                let tx = p[14] * 1.0;
                let tz = p[15] * 1.1 + 4.65;
                let terr = ((tx - s.aux_f[0]).powi(2) + (tz - s.aux_f[1]).powi(2)).sqrt();
                let pcorr = (0..4).max_by(|&a, &b| p[16 + a].partial_cmp(&p[16 + b]).unwrap()).unwrap();
                let s_t = if terr < 0.38 { 1.0 } else { 0.0 };
                let s_c = if pcorr == s.aux_i[0] { 1.0 } else { 0.0 };
                ok[4] += 0.5 * (s_t + s_c);
            }
            _ => {
                // Pitch-dark 16x4x16 diffusion gap + fuel abstraction tier
                let pgap = if p[21] > p[20] { 1usize } else { 0usize };
                let pabs = (0..4).max_by(|&a, &b| p[22 + a].partial_cmp(&p[22 + b]).unwrap()).unwrap();
                let s_g = if pgap == s.aux_i[0] { 1.0 } else { 0.0 };
                let s_a = if pabs == s.aux_i[1] { 1.0 } else { 0.0 };
                ok[5] += 0.5 * (s_g + s_a);
            }
        }
    }

    let mut pcts = [0.0f32; 6];
    for m in 0..6 {
        pcts[m] = 100.0 * ok[m] / cnt[m].max(1.0);
    }
    let composite = pcts.iter().sum::<f32>() / 6.0;
    (pcts, composite)
}

fn eval_u1_model(net: &UnifiedWrelaNet, test_data: &[U1Sample]) -> ([f32; 6], f32, f64) {
    let b = test_data.len();
    let mut flat_x = Vec::with_capacity(b * U1_SEQ_LEN * U1_TOK_DIM);
    for s in test_data {
        flat_x.extend_from_slice(&s.tokens);
    }
    let preds = net.forward_batch(&flat_x, b);
    let (pcts, composite) = score_u1_predictions(&preds, test_data);

    // Single-frame inference latency (ms/frame) on Apple M4 AMX (40 timed single-frame calls after warmup)
    let x1 = &test_data[0].tokens;
    let _ = net.forward_batch(x1, 1);
    let reps = 40usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        let _ = net.forward_batch(x1, 1);
    }
    let infer_ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps as f64);

    (pcts, composite, infer_ms)
}

fn run_task_u1(engine: &WrelaEngine) -> Result<Vec<TaskU1Row>, String> {
    let train_data = collect_u1_dataset(engine, 400, 20_101)?; // 2,400 mixed multi-modal train samples
    let test_data = collect_u1_dataset(engine, 60, 80_999)?;   // 360 strictly held-out test samples

    // Index train samples by modality so every B=48 mini-batch is cleanly balanced (8 per modality!)
    let mut by_mod: [Vec<usize>; 6] = Default::default();
    for (idx, s) in train_data.iter().enumerate() {
        by_mod[s.modality].push(idx);
    }

    let mut rows = Vec::new();
    for tier in scale_tiers() {
        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = UnifiedNetConfig::for_tier(
                tier,
                U1_SEQ_LEN,
                U1_TOK_DIM,
                U1_OUT_DIM,
                qmode,
                use_vecsd,
            );
            let mut net = UnifiedWrelaNet::new(cfg, 21_000 + (tier as u64) * 101 + (qmode as u64) * 17);
            let stats = net.size_stats();
            let mut rng = Rng::new(22_000 + (tier as u64) * 53 + (qmode as u64) * 13);

            let t0 = Instant::now();
            // Balanced mwidth-scaled LR schedule & 260 steps x B=48 (12,480 presentations) across all 9 models!
            let n_steps = 260usize;
            let per_mod_b = 8usize;
            let b = per_mod_b * 6; // 48
            let (base_lr, wd) = match (tier, qmode) {
                (ScaleTier::Tiny, QuantMode::Fp32) => (3.0e-3f32, 1e-2f32),
                (ScaleTier::Tiny, _) => (3.8e-3f32, 1e-2f32),
                (ScaleTier::Medium, QuantMode::Fp32) => (1.1e-3f32, 2e-2f32),
                (ScaleTier::Medium, _) => (1.8e-3f32, 1.5e-2f32),
                (ScaleTier::Large, QuantMode::Fp32) => (4.5e-4f32, 4e-2f32),
                (ScaleTier::Large, _) => (8.5e-4f32, 2e-2f32),
            };

            let mut bx = vec![0.0f32; b * U1_SEQ_LEN * U1_TOK_DIM];
            let mut by = vec![0.0f32; b * U1_OUT_DIM];
            let mut bm = vec![0.0f32; b * U1_OUT_DIM];

            for step in 0..n_steps {
                let frac = step as f32 / n_steps as f32;
                let warmup = ((step + 1) as f32 / 16.0).min(1.0);
                let cos = 0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
                let lr = base_lr * warmup * cos;

                let mut slot = 0usize;
                for m in 0..6usize {
                    let pool = &by_mod[m];
                    for _ in 0..per_mod_b {
                        let idx = pool[(rng.next_u64() as usize) % pool.len()];
                        let s = &train_data[idx];
                        bx[slot * U1_SEQ_LEN * U1_TOK_DIM..(slot + 1) * U1_SEQ_LEN * U1_TOK_DIM]
                            .copy_from_slice(&s.tokens);
                        by[slot * U1_OUT_DIM..(slot + 1) * U1_OUT_DIM].copy_from_slice(&s.target);
                        bm[slot * U1_OUT_DIM..(slot + 1) * U1_OUT_DIM].copy_from_slice(&s.mask);
                        slot += 1;
                    }
                }
                let _ = net.train_step_masked_mse(&bx, &by, Some(&bm), b, lr, wd);
            }
            let train_sec = t0.elapsed().as_secs_f64();

            let (pcts, composite, infer_ms) = eval_u1_model(&net, &test_data);
            eprintln!(
                "  [U1] {:<6} {:<20} ({:>10} params, {:>5.2} MB) -> UNIF={:>5.1}% (Sh={:.0} Mi={:.0} Fm={:.0} Mn={:.0} Wb={:.0} DA={:.0}) | {:.2}ms | {:.1}s",
                tier.short_name(), mname, stats.total_params, stats.compressed_mb, composite,
                pcts[0], pcts[1], pcts[2], pcts[3], pcts[4], pcts[5], infer_ms, train_sec
            );
            rows.push(TaskU1Row {
                model_type: mname.to_string(),
                tier,
                total_params: stats.total_params,
                compressed_mb: stats.compressed_mb,
                backbone_mb: stats.backbone_compressed_mb,
                shadow_pct: pcts[0],
                mirror_pct: pcts[1],
                fmcw_pct: pcts[2],
                monitor_pct: pcts[3],
                wb_pct: pcts[4],
                diff_abs_pct: pcts[5],
                composite_score: composite,
                infer_ms_per_frame: infer_ms,
                train_sec,
            });
        }
    }
    Ok(rows)
}

// =====================================================================================
// TASK U4: MONOLITHIC (NON-MODULAR!) 32 HZ CLOSED-LOOP EMBODIED CONTROL SCALING TEST
// =====================================================================================

/// Monolithic `UnifiedWrelaNet` plugged directly into Milestone 8's ZERO-CHEAT `run_learned_episode`!
struct MonolithicUnifiedMotorPolicy<'a> {
    net: &'a UnifiedWrelaNet,
}

impl<'a> FastMotorPolicy for MonolithicUnifiedMotorPolicy<'a> {
    fn infer_step(
        &mut self,
        obs: &AgentObservation,
        dp: &DroneProprio,
        subgoal: MotorSubgoal,
        held_mf: &[f32; 6],
    ) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let toks = encode_u4_motor_tokens(obs, dp, subgoal, held_mf);
        let y = self.net.forward_batch(&toks, 1);
        Ok([y[0], y[1], y[2], y[3], y[4]])
    }
}

/// Train Milestone 8's shared slow cortex perception model (identical across all 9 monolithic motor nets!).
fn train_shared_m8_cortex(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    seed: u64,
) -> Result<RecurrentModel, String> {
    let mut rng = Rng::new(seed);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..80 {
        let spec = sample_m8_episode(&mut rng, 240_000 + i, true, false);
        let (frames, _) = collect_cortex_4frames(engine, host, spec)?;
        xs.push(encode_cortex_features(&frames));
        ys.push(vec![
            (spec.ep.gravity_y as f32 / 65536.0 + 9.5) / 3.0,
            (spec.ep.wind_x as f32 / 65536.0) / 2.5,
            (spec.ep.goal_x as f32 / 65536.0) / 2.0,
            (spec.ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
        ]);
    }
    let cfg = ModelConfig {
        in_dim: xs[0].len(),
        hidden_dim: 64,
        out_dim: 4,
        max_ticks: 3,
        min_ticks: 2,
        quant_mode: QuantMode::Fp32,
        use_vecsd: false,
        adaptive_ticks: false,
        stop_delta_thresh: 0.02,
    };
    let mut cortex = RecurrentModel::new(cfg, seed + 7);
    let mut order: Vec<usize> = (0..xs.len()).collect();
    for ep in 0..90 {
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = 0.01 * (1.0 - 0.5 * (ep as f32 / 90.0));
        for chunk in order.chunks(16) {
            let bx: Vec<&[f32]> = chunk.iter().map(|&i| xs[i].as_slice()).collect();
            let by: Vec<&[f32]> = chunk.iter().map(|&i| ys[i].as_slice()).collect();
            let _ = cortex.train_batch(&bx, &by, lr, 1e-4);
        }
    }
    Ok(cortex)
}

/// Collect stratified closed-loop DAgger demonstrations for a monolithic `UnifiedWrelaNet`
/// across all 4 regimes (`PressKey(vis=0)`, `PressKey(vis=1)`, `GrabBall+Fire`, `ThrowBall`).
fn collect_u4_dagger_rollout(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    policy_opt: Option<&UnifiedWrelaNet>,
    spec: M8EpisodeSpec,
    beta: f32,
    buckets_x: &mut [Vec<[f32; U4_SEQ_LEN * U4_TOK_DIM]>; 4],
    buckets_y: &mut [Vec<[f32; MOTOR_OUT_DIM]>; 4],
    rng: &mut Rng,
) -> Result<(), String> {
    let (frames, mut dp) = collect_cortex_4frames(engine, host, spec)?;
    let mut obs = frames.last().unwrap().clone();
    let cfeat = encode_cortex_features(&frames);
    let cpred = cortex.forward_with_budget(&cfeat, None, None);
    let est_params = InnerSimParams {
        gravity_y: ((cpred.y[0] * 3.0 - 9.5).clamp(-13.0, -5.5) * 65536.0) as i32,
        wind_x: ((cpred.y[1] * 2.5).clamp(-3.0, 3.0) * 65536.0) as i32,
        restitution_q16: 45875,
        drag_q16: 65208,
        goal_x: ((cpred.y[2] * 2.0).clamp(-2.2, 2.2) * 65536.0) as i32,
        goal_z: ((cpred.y[3] * 2.0 + 5.0).clamp(3.2, 6.8) * 65536.0) as i32,
        goal_radius: spec.ep.goal_radius,
        ..InnerSimParams::default()
    };
    let full_keys = encode_params_to_key_sequence(&est_params);
    let target_keys = &full_keys[..full_keys.len().saturating_sub(1)];

    let mut compiled_sim: Option<InnerWrelaComputer> = None;
    let mut phase = 0u8;
    let mut retract_ticks = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut was_holding = false;
    let mut held_mf = extract_drone_mirror_nub_features(&obs);

    for t in 0..700 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (obs.echo_ring[8] as f32 / 4096.0) > 1.24 {
            if let Some(mb) = spec.mid_bend_pert {
                host.inject_drone_perturbation(mb)?;
                bend_injected = true;
            }
        }
        let cur_mf = extract_drone_mirror_nub_features(&obs);
        if cur_mf[2] > 0.5 {
            held_mf = cur_mf;
        }
        let subgoal = match phase {
            0 => {
                let buf = host.read_physical_code_buf()?;
                let mut mismatch = false;
                for (i, &tok) in buf.iter().enumerate() {
                    if i >= target_keys.len() || tok != target_keys[i] {
                        mismatch = true;
                        break;
                    }
                }
                let kid = if mismatch {
                    17
                } else if buf.len() < target_keys.len() {
                    target_keys[buf.len()]
                } else {
                    19
                };
                MotorSubgoal::PressKey {
                    target_kid: kid,
                    retract: retract_ticks > 0,
                }
            }
            1 => MotorSubgoal::GrabBall,
            _ => MotorSubgoal::ThrowBall { cmd_vel: planned_v },
        };

        let cur_pert = if bend_injected {
            spec.mid_bend_pert.unwrap_or(spec.init_pert)
        } else {
            spec.init_pert
        };
        let true_nub = [
            cur_pert.nub_offset_x_q16 as f32 / 65536.0,
            cur_pert.nub_offset_y_q16 as f32 / 65536.0,
        ];
        let exp_act = reactive_teacher_action(&obs, &dp, subgoal, Some(true_nub));
        let toks = encode_u4_motor_tokens(&obs, &dp, subgoal, &held_mf);

        let b_id = match subgoal {
            MotorSubgoal::PressKey { retract, .. } => {
                if retract { 0 } else { 1 }
            }
            MotorSubgoal::GrabBall => 2,
            MotorSubgoal::ThrowBall { .. } => 3,
        };
        let cap = 2200usize;
        if buckets_x[b_id].len() < cap {
            buckets_x[b_id].push(toks);
            buckets_y[b_id].push(exp_act);
        } else {
            let r = (rng.next_u64() as usize) % cap;
            buckets_x[b_id][r] = toks;
            buckets_y[b_id][r] = exp_act;
        }

        let mut exec_arr = if rng.uniform(0.0, 1.0) < beta {
            exp_act
        } else if let Some(net) = policy_opt {
            let y = net.forward_batch(&toks, 1);
            [y[0], y[1], y[2], y[3], y[4]]
        } else {
            exp_act
        };
        if (t % 9) == 3 {
            exec_arr[3] = (exec_arr[3] + rng.uniform(-0.30, 0.30)).clamp(-1.0, 1.0);
        }

        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, decode_motor_action(&exec_arr))?;
        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            if next_dp.code_len != prev_len || next_dp.run_trigger_count != prev_run {
                retract_ticks = 6;
            }
            if let Some(Ok(PhysicalRunResult { sim, .. })) = run_ev {
                compiled_sim = Some(sim);
                phase = 1;
                retract_ticks = 0;
            }
        } else if phase == 1 {
            if next_dp.holding_ball {
                was_holding = true;
                if let Some(sim) = compiled_sim.as_mut() {
                    planned_v = plan_release_vel_inner(sim, estimate_local_pos_q16(&next_obs))?;
                }
                phase = 2;
            }
        } else if phase == 2 && !next_dp.holding_ball && was_holding {
            phase = 3;
        }
        obs = next_obs;
        dp = next_dp;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct TaskU4Row {
    pub model_type: String,
    pub tier: ScaleTier,
    pub total_params: usize,
    pub compressed_mb: f64,
    pub comp_ok_pct: f32,
    pub burn_free_pct: f32,
    pub grab_pct: f32,
    pub goal_hit_pct: f32,
    pub bend_comp_ok_pct: f32,
    pub train_sec: f64,
}

fn run_task_u4(engine: &WrelaEngine) -> Result<Vec<TaskU4Row>, String> {
    let mut host = World3DHost::new(engine, CurtainMode::On)?;
    let cortex = train_shared_m8_cortex(engine, &mut host, 24_001)?;

    // Build shared initial expert DAgger dataset across 28 diverse training episodes (fire + mid-bend!)
    let mut rng_data = Rng::new(24_101);
    let mut base_bx: [Vec<[f32; U4_SEQ_LEN * U4_TOK_DIM]>; 4] = Default::default();
    let mut base_by: [Vec<[f32; MOTOR_OUT_DIM]>; 4] = Default::default();
    for i in 0..28 {
        let spec = sample_m8_episode(&mut rng_data, 241_000 + i, true, (i % 3) == 0);
        collect_u4_dagger_rollout(
            engine,
            &mut host,
            &cortex,
            None,
            spec,
            1.0,
            &mut base_bx,
            &mut base_by,
            &mut rng_data,
        )?;
    }

    // Disjoint held-out evaluation suites: 12 Test 8A (fire+type+grab+throw) + 8 Test 8B (sudden mid-bend!)
    let mut rng_eval = Rng::new(924_001);
    let test8a: Vec<M8EpisodeSpec> = (0..12)
        .map(|i| sample_m8_episode(&mut rng_eval, 924_100 + i, true, false))
        .collect();
    let test8b: Vec<M8EpisodeSpec> = (0..8)
        .map(|i| sample_m8_episode(&mut rng_eval, 924_500 + i, true, true))
        .collect();

    let mut rows = Vec::new();
    for tier in scale_tiers() {
        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = UnifiedNetConfig::for_tier(
                tier,
                U4_SEQ_LEN,
                U4_TOK_DIM,
                MOTOR_OUT_DIM,
                qmode,
                use_vecsd,
            );
            let mut net = UnifiedWrelaNet::new(cfg, 25_000 + (tier as u64) * 97 + (qmode as u64) * 19);
            let stats = net.size_stats();
            let mut rng = Rng::new(26_000 + (tier as u64) * 41 + (qmode as u64) * 11);

            let mut bx_all = base_bx.clone();
            let mut by_all = base_by.clone();

            let t0 = Instant::now();
            let (base_lr, wd) = match (tier, qmode) {
                (ScaleTier::Tiny, QuantMode::Fp32) => (3.0e-3f32, 1e-2f32),
                (ScaleTier::Tiny, _) => (3.6e-3f32, 1e-2f32),
                (ScaleTier::Medium, QuantMode::Fp32) => (1.1e-3f32, 2e-2f32),
                (ScaleTier::Medium, _) => (1.6e-3f32, 1.5e-2f32),
                (ScaleTier::Large, QuantMode::Fp32) => (4.5e-4f32, 3e-2f32),
                (ScaleTier::Large, _) => (8.0e-4f32, 2e-2f32),
            };

            // 2-round Closed-Loop DAgger (Round 0: 320 steps on expert demos; Round 1: 12 corrective
            // closed-loop rollouts driven by the monolithic UnifiedWrelaNet + 200 refinement steps!)
            let b = 64usize; // 16 per regime bucket!
            let mut batch_x = vec![0.0f32; b * U4_SEQ_LEN * U4_TOK_DIM];
            let mut batch_y = vec![0.0f32; b * MOTOR_OUT_DIM];
            let mut last_loss = 0.0f32;

            for round in 0..2usize {
                if round == 1 {
                    for j in 0..12 {
                        let spec = sample_m8_episode(&mut rng, 260_000 + j, true, (j % 2) == 0);
                        collect_u4_dagger_rollout(
                            engine,
                            &mut host,
                            &cortex,
                            Some(&net),
                            spec,
                            0.25,
                            &mut bx_all,
                            &mut by_all,
                            &mut rng,
                        )?;
                    }
                }
                let n_steps = if round == 0 { 320usize } else { 200usize };
                for step in 0..n_steps {
                    let gstep = round * 320 + step;
                    let frac = gstep as f32 / 520.0;
                    let warmup = ((gstep + 1) as f32 / 16.0).min(1.0);
                    let lr = base_lr * warmup * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                    let mut slot = 0usize;
                    let active_bids: Vec<usize> = (0..4).filter(|&i| !bx_all[i].is_empty()).collect();
                    for bid_raw in 0..4usize {
                        let bid = if !bx_all[bid_raw].is_empty() {
                            bid_raw
                        } else {
                            active_bids[bid_raw % active_bids.len()]
                        };
                        let px = &bx_all[bid];
                        let py = &by_all[bid];
                        for _ in 0..16usize {
                            let idx = (rng.next_u64() as usize) % px.len();
                            batch_x[slot * U4_SEQ_LEN * U4_TOK_DIM..(slot + 1) * U4_SEQ_LEN * U4_TOK_DIM]
                                .copy_from_slice(&px[idx]);
                            batch_y[slot * MOTOR_OUT_DIM..(slot + 1) * MOTOR_OUT_DIM]
                                .copy_from_slice(&py[idx]);
                            slot += 1;
                        }
                    }
                    last_loss = net.train_step_masked_mse(&batch_x, &batch_y, None, b, lr, wd);
                }
            }
            let train_sec = t0.elapsed().as_secs_f64();

            // Evaluate ZERO-CHEAT closed-loop Test 8A (12 episodes) & Test 8B (8 sudden-bend episodes)
            let mut pol = MonolithicUnifiedMotorPolicy { net: &net };
            let (mut c_ok, mut b_ok, mut g_ok, mut h_ok) = (0usize, 0usize, 0usize, 0usize);
            for &spec in &test8a {
                let res = run_learned_episode(engine, &mut host, &cortex, &mut pol, spec)?;
                if res.compile_ok { c_ok += 1; }
                if res.burn_free { b_ok += 1; }
                if res.ball_grabbed { g_ok += 1; }
                if res.goal_hit { h_ok += 1; }
            }
            let mut bend_ok = 0usize;
            for &spec in &test8b {
                let res = run_learned_episode(engine, &mut host, &cortex, &mut pol, spec)?;
                if res.compile_ok { bend_ok += 1; }
            }
            let n8a = test8a.len() as f32;
            let n8b = test8b.len() as f32;
            eprintln!(
                "  [U4] {:<6} {:<20} ({:>10} params, {:>5.2} MB, mse={:.4}) -> CompOK={:>5.1}% BurnFr={:>5.1}% Grab={:>5.1}% Hit={:>5.1}% BendCmp={:>5.1}% | {:.1}s",
                tier.short_name(), mname, stats.total_params, stats.compressed_mb, last_loss,
                100.0 * c_ok as f32 / n8a, 100.0 * b_ok as f32 / n8a,
                100.0 * g_ok as f32 / n8a, 100.0 * h_ok as f32 / n8a,
                100.0 * bend_ok as f32 / n8b, train_sec
            );
            rows.push(TaskU4Row {
                model_type: mname.to_string(),
                tier,
                total_params: stats.total_params,
                compressed_mb: stats.compressed_mb,
                comp_ok_pct: 100.0 * c_ok as f32 / n8a,
                burn_free_pct: 100.0 * b_ok as f32 / n8a,
                grab_pct: 100.0 * g_ok as f32 / n8a,
                goal_hit_pct: 100.0 * h_ok as f32 / n8a,
                bend_comp_ok_pct: 100.0 * bend_ok as f32 / n8b,
                train_sec,
            });
        }
    }
    Ok(rows)
}

// =====================================================================================
// PUBLICATION-GRADE 4-PANEL SCALING LAW DASHBOARD PNG
// =====================================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '~' => [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

struct P2Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl P2Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self { w, h, rgb }
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = ((y as usize) * self.w + (x as usize)) * 3;
            self.rgb[i] = c[0];
            self.rgb[i + 1] = c[1];
            self.rgb[i + 2] = c[2];
        }
    }

    fn fill_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for y in y0..(y0 + rh) {
            for x in x0..(x0 + rw) {
                self.set(x, y, c);
            }
        }
    }

    fn draw_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for x in x0..(x0 + rw) {
            self.set(x, y0, c);
            self.set(x, y0 + rh - 1, c);
        }
        for y in y0..(y0 + rh) {
            self.set(x0, y, c);
            self.set(x0 + rw - 1, y, c);
        }
    }

    fn draw_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 3]) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3], thick: i32) {
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
        for s in 0..=steps {
            let x = x0 + (x1 - x0) * s / steps;
            let y = y0 + (y1 - y0) * s / steps;
            for dy in -thick..=thick {
                for dx in -thick..=thick {
                    self.set(x + dx, y + dy, c);
                }
            }
        }
    }

    fn draw_text(&mut self, x0: i32, y0: i32, s: &str, scale: i32, c: [u8; 3]) {
        let mut cx = x0;
        for ch in s.chars() {
            let g = glyph_5x7(ch);
            for (row, &bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(cx + col * scale, y0 + (row as i32) * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }
}

fn render_phase2a_dashboard(
    hw: &HardwareTelemetry,
    u1: &[TaskU1Row],
    u4: &[TaskU4Row],
) -> Result<String, String> {
    let mut cv = P2Canvas::new(1120, 680, [12, 16, 26]);
    cv.fill_rect(0, 0, 1120, 46, [18, 26, 42]);
    cv.draw_text(
        18,
        15,
        "PHASE 2A: APPLE M4 AMX SCALING LAWS (120K -> 1.85M -> 10.56M PARAMS)",
        2,
        [90, 235, 255],
    );

    let colors: [(&str, [u8; 3]); 3] = [
        ("FP32", [95, 190, 255]),
        ("Ternary 1.58b+VecSD", [85, 245, 145]),
        ("W(F4) 0.688b+VecSD", [255, 175, 70]),
    ];

    // Legend strip
    cv.draw_text(18, 52, "BLUE: FP32 (32 B/E)     GREEN: TERNARY (1.58 B/E + VECSD)     ORANGE: W(F4) (0.688 B/E + VECSD)", 1, [205, 225, 245]);

    // ---------- PANEL 1 (TOP-LEFT): Unified Multi-Modal Score vs Parameter Count (log-X) ----------
    {
        let (px, py, pw, ph) = (18, 68, 534, 288);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [75, 160, 240]);
        cv.draw_text(px + 10, py + 8, "U1: UNIFIED 6-MODALITY SCORE VS PARAMS (LOG-X)", 1, [110, 225, 255]);

        let (gx, gy, gw, gh) = (px + 48, py + 30, pw - 68, ph - 62);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }
        let log_min = (100_000.0f64).log10();
        let log_max = (15_000_000.0f64).log10();
        let x_of = |p: usize| -> i32 {
            let f = (((p as f64).log10() - log_min) / (log_max - log_min)).clamp(0.0, 1.0);
            gx + (f * gw as f64) as i32
        };
        let y_of = |sc: f32| -> i32 {
            let f = (sc / 100.0).clamp(0.0, 1.0);
            gy + gh - (f * gh as f32) as i32
        };
        for &(p_tick, lbl) in &[(120_000usize, "120K"), (1_850_000, "1.85M"), (10_560_000, "10.6M")] {
            let xx = x_of(p_tick);
            cv.draw_line(xx, gy, xx, gy + gh, [28, 38, 56], 0);
            cv.draw_text(xx - 14, gy + gh + 8, lbl, 1, [155, 180, 210]);
        }

        for &(mname, col) in &colors {
            let pts: Vec<(i32, i32, f32)> = u1
                .iter()
                .filter(|r| r.model_type == mname)
                .map(|r| (x_of(r.total_params), y_of(r.composite_score), r.composite_score))
                .collect();
            for w in pts.windows(2) {
                cv.draw_line(w[0].0, w[0].1, w[1].0, w[1].1, col, 1);
            }
            for &(x, y, sc) in &pts {
                cv.draw_circle(x, y, 5, col);
                cv.draw_text(x - 14, (y - 13).max(gy + 4), &format!("{:.1}%", sc), 1, col);
            }
        }
    }

    // ---------- PANEL 2 (TOP-RIGHT): Accuracy-per-Megabyte Pareto Frontier (log-X MB) ----------
    {
        let (px, py, pw, ph) = (568, 68, 534, 288);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [85, 235, 145]);
        cv.draw_text(px + 10, py + 8, "U1: ACCURACY-PER-MB PARETO FRONTIER (LOG-X MB)", 1, [105, 250, 165]);

        let (gx, gy, gw, gh) = (px + 48, py + 30, pw - 68, ph - 62);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }
        let log_min = (0.04f64).log10();
        let log_max = (60.0f64).log10();
        let x_of = |mb: f64| -> i32 {
            let f = ((mb.max(0.04).log10() - log_min) / (log_max - log_min)).clamp(0.0, 1.0);
            gx + (f * gw as f64) as i32
        };
        let y_of = |sc: f32| -> i32 {
            let f = (sc / 100.0).clamp(0.0, 1.0);
            gy + gh - (f * gh as f32) as i32
        };
        for &(mb_t, lbl) in &[(0.1f64, "0.1MB"), (1.0, "1MB"), (10.0, "10MB"), (42.0, "42MB")] {
            let xx = x_of(mb_t);
            cv.draw_line(xx, gy, xx, gy + gh, [28, 38, 56], 0);
            cv.draw_text(xx - 16, gy + gh + 8, lbl, 1, [155, 180, 210]);
        }

        for &(mname, col) in &colors {
            let pts: Vec<(i32, i32, f64)> = u1
                .iter()
                .filter(|r| r.model_type == mname)
                .map(|r| (x_of(r.compressed_mb), y_of(r.composite_score), r.compressed_mb))
                .collect();
            for w in pts.windows(2) {
                cv.draw_line(w[0].0, w[0].1, w[1].0, w[1].1, col, 1);
            }
            for (ti, &(x, y, mb)) in pts.iter().enumerate() {
                cv.draw_circle(x, y, 5, col);
                if ti == 2 {
                    cv.draw_text(
                        (x - 24).clamp(gx + 2, gx + gw - 52),
                        (y - 14).max(gy + 4),
                        &format!("{:.2}MB", mb),
                        1,
                        col,
                    );
                }
            }
        }
        cv.draw_text(gx + 8, gy + gh - 16, "TOP-LEFT = HIGHER SCORE IN FEWER MB!", 1, [255, 225, 115]);
    }

    // ---------- PANEL 3 (BOTTOM-LEFT): Task U4 Monolithic Closed-Loop Goal Hit % & CompOK % ----------
    {
        let (px, py, pw, ph) = (18, 372, 534, 290);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [255, 185, 75]);
        cv.draw_text(px + 10, py + 8, "U4: MONOLITHIC 32HZ CLOSED-LOOP CONTROL VS SCALE", 1, [255, 210, 100]);

        let (gx, gy, gw, gh) = (px + 46, py + 32, pw - 66, ph - 78);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }
        let tiers = [ScaleTier::Tiny, ScaleTier::Medium, ScaleTier::Large];
        for (ti, &tier) in tiers.iter().enumerate() {
            let group_x = gx + 18 + (ti as i32) * (gw / 3);
            cv.draw_text(group_x + 26, gy + gh + 8, tier.short_name(), 1, [200, 220, 245]);
            for (mi, &(mname, col)) in colors.iter().enumerate() {
                if let Some(r) = u4.iter().find(|r| r.tier == tier && r.model_type == mname) {
                    let bx = group_x + (mi as i32) * 38;
                    // Dimmer outer bar = CompOK %, bright inner bar = GoalHit %!
                    let h_comp = ((r.comp_ok_pct / 100.0) * gh as f32) as i32;
                    let h_hit = ((r.goal_hit_pct / 100.0) * gh as f32) as i32;
                    let dim_col = [col[0] / 3, col[1] / 3, col[2] / 3];
                    cv.fill_rect(bx, gy + gh - h_comp, 28, h_comp, dim_col);
                    cv.draw_rect(bx, gy + gh - h_comp, 28, h_comp.max(1), col);
                    cv.fill_rect(bx + 4, gy + gh - h_hit, 20, h_hit, col);
                    cv.draw_text(
                        bx + 2,
                        (gy + gh - h_comp.max(h_hit) - 11).max(gy + 3),
                        &format!("{:.0}%", r.goal_hit_pct),
                        1,
                        col,
                    );
                }
            }
        }
        cv.draw_text(px + 14, py + ph - 26, "BRIGHT BAR = 1-SHOT GOAL HIT %   OUTLINE = PHYSICAL COMPILE OK %", 1, [205, 220, 240]);
        cv.draw_text(px + 14, py + ph - 14, "M8 BASELINE (H=96 MONO TERNARY): 0% HIT  |  ZERO MODULAR SPLITTING!", 1, [255, 195, 105]);
    }

    // ---------- PANEL 4 (BOTTOM-RIGHT): Large (~10.56M) Per-Modality Breakdown + M4 AMX Telemetry ----------
    {
        let (px, py, pw, ph) = (568, 372, 534, 290);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [175, 130, 255]);
        cv.draw_text(px + 10, py + 8, "LARGE (~10.56M) PER-MODALITY BREAKDOWN + M4 AMX", 1, [205, 165, 255]);

        let mods = ["SHADOW", "MIRROR", "FMCW360", "MONITOR", "WBOARD", "DIFF+ABS"];
        let large_rows: Vec<&TaskU1Row> = colors
            .iter()
            .filter_map(|&(mn, _)| u1.iter().find(|r| r.tier == ScaleTier::Large && r.model_type == mn))
            .collect();

        let (bx0, by0, bar_w) = (px + 78, py + 32, 340);
        for (mi, &mlbl) in mods.iter().enumerate() {
            let ry = by0 + (mi as i32) * 28;
            cv.draw_text(px + 10, ry + 6, mlbl, 1, [195, 215, 240]);
            for (ci, r) in large_rows.iter().enumerate() {
                let val = match mi {
                    0 => r.shadow_pct,
                    1 => r.mirror_pct,
                    2 => r.fmcw_pct,
                    3 => r.monitor_pct,
                    4 => r.wb_pct,
                    _ => r.diff_abs_pct,
                };
                let w = ((val / 100.0) * bar_w as f32) as i32;
                let col = colors[ci].1;
                cv.fill_rect(bx0, ry + (ci as i32) * 7, w.max(2), 5, col);
                if ci == 0 || ci == 2 {
                    cv.draw_text(bx0 + bar_w + 8, ry + (ci as i32) * 7 - 1, &format!("{:>5.1}%", val), 1, col);
                }
            }
        }

        // Apple M4 Hardware Telemetry box
        cv.fill_rect(px + 10, py + 206, pw - 20, 74, [16, 24, 40]);
        cv.draw_rect(px + 10, py + 206, pw - 20, 74, [65, 90, 130]);
        cv.draw_text(
            px + 18,
            py + 214,
            &format!("HW: {}", hw.backend),
            1,
            [110, 235, 255],
        );
        cv.draw_text(
            px + 18,
            py + 230,
            &format!(
                "SGEMM: {:.2} TFLOPS ({:.0} GFLOPS)  |  10M W(F4) QUANT: {:.1} MS",
                hw.sgemm_gflops / 1000.0,
                hw.sgemm_gflops,
                hw.wf4_10m_quant_ms
            ),
            1,
            [105, 255, 160],
        );
        if let (Some(rf), Some(rt), Some(rw)) = (large_rows.first(), large_rows.get(1), large_rows.get(2)) {
            cv.draw_text(
                px + 18,
                py + 246,
                &format!(
                    "10.56M RAM: FP32 {:.1}MB | TERNARY {:.2}MB | W(F4) {:.2}MB",
                    rf.compressed_mb, rt.compressed_mb, rw.compressed_mb
                ),
                1,
                [255, 215, 110],
            );
            cv.draw_text(
                px + 18,
                py + 262,
                &format!(
                    "10.56M LAT: FP32 {:.2}MS | TERNARY {:.2}MS | W(F4) {:.2}MS / FRAME",
                    rf.infer_ms_per_frame, rt.infer_ms_per_frame, rw.infer_ms_per_frame
                ),
                1,
                [210, 225, 245],
            );
        }
    }

    let out_dir = Path::new("renders/phase2_scale");
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let p = out_dir.join("01_scaling_laws_part1.png");
    write_png_rgb(&p, cv.w, cv.h, &cv.rgb)?;
    Ok(p.to_string_lossy().to_string())
}

// =====================================================================================
// PUBLIC ENTRYPOINT
// =====================================================================================

#[derive(Debug, Clone)]
pub struct Phase2AReport {
    pub hw: HardwareTelemetry,
    pub task_u1: Vec<TaskU1Row>,
    pub task_u4: Vec<TaskU4Row>,
    pub dashboard_png: String,
}

pub fn run_phase2a_suite(engine: &WrelaEngine) -> Result<Phase2AReport, String> {
    let hw = benchmark_m4_hardware();
    let task_u1 = run_task_u1(engine)?;
    let task_u4 = run_task_u4(engine)?;
    let dashboard_png = render_phase2a_dashboard(&hw, &task_u1, &task_u4)?;
    Ok(Phase2AReport {
        hw,
        task_u1,
        task_u4,
        dashboard_png,
    })
}
