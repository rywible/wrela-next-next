//! Milestone 8 — True Two-Timescale Closed-Loop Embodied Neural Control (`closed_loop_bench.rs`)
//!
//! Replaces Milestone 5's 1-shot open-loop perception + hand-coded Rust PD state machine with a
//! genuinely learned two-timescale closed-loop neural architecture:
//!   - **Fast Inner Loop (`motor_net` — 32 Hz, runs EVERY physics tick):**
//!     Reads strictly local live senses (32 dims: unified visual target eye ray for keycap/ball,
//!     live third-person mirror stylus-bend rays, tactile `touch_out`, 6-face hull thermal skin +
//!     spatial gradients, 360-deg `echo_ring`, rendered-eye floor altitude proxy, honest chassis
//!     vel/yaw/holding, active subgoal intent) and outputs raw continuous
//!     `(thrust_x, thrust_y, thrust_z, d_yaw, grab)` directly every single tick!
//!   - **Slow Outer Loop (`cortex_net` — event-driven with `VecSD` + adaptive thinking ticks):**
//!     Estimates episode physics from passive eyes + mirror, issues discrete subgoals (`PressKey`,
//!     physical `BKSP` typo recovery on live `code_buf` mismatch, `RUN` -> in-process `wrelac`,
//!     `GrabBall`, `ThrowBall(vx*, vy*, vz*)`).
//!
//! **Hard Zero-Cheat Test-Time Contract:**
//!   - At test time, `reactive_teacher_action` / PD controllers / hardcoded waypoints / hand-coded
//!     obstacle avoidance are 100% REMOVED from the learned execution path (`run_learned_episode`).
//!   - Every `(thrust_x, thrust_y, thrust_z, d_yaw, grab)` on every tick comes strictly from
//!     `motor_net` (or exported `motor_policy.wasm` in Test 8C).
//!
//! Stress tests (3 seeds, compared vs. Classical PD Upper Bound & 1-Shot Open-Loop Control):
//!   - **Test 8A:** Live Mid-Flight Fire / Obstacle Avoidance (fire directly on keypad->ball line)
//!   - **Test 8B:** Mid-Episode Sudden Stylus Bend Recovery (bend injected after 2 keys typed)
//!   - **Test 8C:** Full Pure-WASM Closed-Loop Stack (`world3d.wasm` + SIMD128 Ternary
//!     `motor_policy.wasm` + live in-process `wrelac` inner sim, `0 LSB diff`, 1-core ticks/sec).

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    encode_params_to_key_sequence, extract_drone_mirror_nub_features, extract_keycap_ray_target,
    AgentObservation, CurtainMode, DroneAction, DronePerturbation, DroneProprio, EpisodeConfig,
    InnerSimParams, InnerWrelaComputer, NoiseConfig, ObjectPropsConfig, PerturbationConfig,
    PhysicalRunResult, World3DHost, EYE_H, EYE_W,
};
use wrela_runtime::{Cartridge, WrelaEngine};
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::benchmarks::{encode_ray_sequence, train_supervised};
use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{FrozenQuantizedWeights, ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

pub const MOTOR_IN_DIM: usize = 32;
pub const MOTOR_OUT_DIM: usize = 5;
pub const MOTOR_HIDDEN_DIM: usize = 96;

/// High-level discrete subgoal issued by the slow outer loop (`cortex_net`).
#[derive(Debug, Clone, Copy)]
pub enum MotorSubgoal {
    PressKey { target_kid: i32, retract: bool },
    GrabBall,
    ThrowBall { cmd_vel: [f32; 3] },
}

/// Strictly raycast-only visual offset `(kdx_world, kdy_world, kdz_world)` to `target_kid` from
/// live 16x12 eye pixels rotated by honest chassis `yaw_bam` — 100% eye rays, ZERO oracle!
fn extract_keypad_visual_offset(
    obs: &AgentObservation,
    target_kid: i32,
    yaw_bam: i32,
) -> Option<[f32; 3]> {
    let yaw_rad = (yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    let sy = yaw_rad.sin();
    let cy = yaw_rad.cos();
    let project = |nx: f32, ny: f32, depth_m: f32| -> [f32; 3] {
        let vxl = nx * 0.80;
        let vyl = ny * 0.5035;
        let vzl = 1.0f32;
        let rdx = vxl * cy + vzl * sy;
        let rdy = vyl;
        let rdz = vzl * cy - vxl * sy;
        let inv_l = 1.0 / (rdx * rdx + rdy * rdy + rdz * rdz).sqrt();
        [rdx * inv_l * depth_m, rdy * inv_l * depth_m, rdz * inv_l * depth_m]
    };

    if let Some([nx, ny, depth_m, _]) = extract_keycap_ray_target(obs, target_kid) {
        return Some(project(nx, ny, depth_m));
    }
    let t_col = (target_kid % 5) as f32;
    let t_row = (target_kid / 5) as f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut sum_z = 0.0f32;
    let mut cnt = 0.0f32;
    for py in 0..EYE_H {
        let ny = (5.5 - py as f32) / 5.5;
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            let mat = obs.eye_mat[idx];
            if (20..40).contains(&mat) {
                let seen_kid = mat - 20;
                let s_col = (seen_kid % 5) as f32;
                let s_row = (seen_kid / 5) as f32;
                let nx = (px as f32 - 7.5) / 7.5;
                let d = (obs.eye_depth[idx] as f32) / 4096.0;
                let p = project(nx, ny, d);
                sum_x += p[0] + (t_col - s_col) * 0.40;
                sum_y += p[1] + (t_row - s_row) * 0.38;
                sum_z += p[2];
                cnt += 1.0;
            }
        }
    }
    if cnt > 0.0 {
        Some([sum_x / cnt, sum_y / cnt, sum_z / cnt])
    } else {
        None
    }
}

/// Strictly raycast-only ball relative offset `(bdx_world, bdy_world, bdz_world)` from live 16x12
/// eye pixels rotated by honest chassis heading `dp.yaw_bam` — ZERO oracle coordinates!
fn extract_ball_visual_offset(obs: &AgentObservation, yaw_bam: i32) -> Option<[f32; 3]> {
    let mut bsx = 0.0f32;
    let mut bsy = 0.0f32;
    let mut bsd = 0.0f32;
    let mut bcnt = 0.0f32;
    for py in 0..EYE_H {
        let ny = (5.5 - py as f32) / 5.5;
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            if obs.eye_mat[idx] == 4 {
                bsx += (px as f32 - 7.5) / 7.5;
                bsy += ny;
                bsd += (obs.eye_depth[idx] as f32) / 4096.0;
                bcnt += 1.0;
            }
        }
    }
    if bcnt <= 0.0 {
        return None;
    }
    let vxl = (bsx / bcnt) * 0.80;
    let vyl = (bsy / bcnt) * 0.5035;
    let vzl = 1.0f32;
    let yaw_rad = (yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    let sy = yaw_rad.sin();
    let cy = yaw_rad.cos();
    let rdx = vxl * cy + vzl * sy;
    let rdy = vyl;
    let rdz = vzl * cy - vxl * sy;
    let inv_l = 1.0 / (rdx * rdx + rdy * rdy + rdz * rdz).sqrt();
    let bd = bsd / bcnt + 0.25; // front surface -> sphere center
    Some([rdx * inv_l * bd, rdy * inv_l * bd, rdz * inv_l * bd])
}

/// Rendered-eye floor altitude proxy strictly from `eye_mat == 1` pixels (ZERO global `pos.y`!).
fn extract_floor_altitude_eye(obs: &AgentObservation) -> f32 {
    let mut fy_sum = 0.0f32;
    let mut fy_cnt = 0.0f32;
    for py in 0..EYE_H {
        let ny = (5.5 - py as f32) / 5.5;
        if ny < -0.15 {
            for px in 0..EYE_W {
                let idx = py * EYE_W + px;
                if obs.eye_mat[idx] == 1 {
                    let vxl = ((px as f32 - 7.5) / 7.5) * 0.80;
                    let vyl = ny * 0.5035;
                    let inv_l = 1.0 / (vxl * vxl + vyl * vyl + 1.0).sqrt();
                    fy_sum += (obs.eye_depth[idx] as f32 / 4096.0) * (-vyl * inv_l);
                    fy_cnt += 1.0;
                }
            }
        }
    }
    if fy_cnt > 0.0 {
        (fy_sum / fy_cnt).clamp(0.15, 3.2)
    } else {
        1.10
    }
}

/// Strictly local 32-dim live sensory encoder for the 32 Hz `motor_net` (`in_c32 = 1` in SIMD128!).
/// ZERO oracle coordinates, ZERO global chassis `(x, y, z)`, ZERO ground-truth perturbation scalars!
pub fn encode_motor_obs(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    held_mf: &[f32; 6],
) -> Vec<f32> {
    let mut f = vec![0.0f32; MOTOR_IN_DIM];

    // [0..4] Unified visual target eye-ray displacement (keycap or ball — strictly from 16x12 eyes!)
    match subgoal {
        MotorSubgoal::PressKey { target_kid, .. } => {
            if let Some([kdx, kdy, kdz]) = extract_keypad_visual_offset(obs, target_kid, dp.yaw_bam) {
                f[0] = 1.0;
                f[1] = (kdx * 1.5).clamp(-2.5, 2.5);
                f[2] = (kdy * 1.5).clamp(-2.5, 2.5);
                f[3] = ((kdz - 0.50) * 1.5).clamp(-2.0, 2.5);
            }
        }
        MotorSubgoal::GrabBall => {
            if let Some([bdx, bdy, bdz]) = extract_ball_visual_offset(obs, dp.yaw_bam) {
                f[0] = 1.0;
                f[1] = (bdx / 1.5).clamp(-2.5, 2.5);
                f[2] = (bdy / 1.5).clamp(-2.5, 2.5);
                f[3] = ((bdz - 0.44) / 2.0).clamp(-2.5, 2.5);
            }
        }
        MotorSubgoal::ThrowBall { .. } => {}
    }

    // [4..7] Live third-person mirror stylus-bend rays (zero-centered around nominal unbent chase view!)
    let raw_mf = extract_drone_mirror_nub_features(obs);
    let mf = if raw_mf[3] > 0.5 { raw_mf } else { *held_mf };
    f[4] = mf[3];
    f[5] = (mf[0] * 1.5).clamp(-2.5, 2.5);
    f[6] = ((mf[1] - 1.95) * 2.0).clamp(-2.5, 2.5);

    // [7..10] Live tactile touch_out (contact, normal force, key click pulse)
    f[7] = if obs.touch[0] != 0 { 1.0 } else { 0.0 };
    f[8] = (obs.touch[1] as f32 / 65536.0).clamp(0.0, 3.0);
    f[9] = if obs.touch[7] != 0 { 1.0 } else { 0.0 };

    // [10..14] Live 6-face hull thermal skin (center temp, dT/dx, dT/dz) + ThrowBall vel-match cue
    f[10] = (obs.thermal[6] as f32 / 8192.0).clamp(0.0, 4.0);
    f[11] = ((obs.thermal[0] - obs.thermal[1]) as f32 / 1024.0).clamp(-4.0, 4.0);
    f[12] = ((obs.thermal[4] - obs.thermal[5]) as f32 / 1024.0).clamp(-4.0, 4.0);
    f[13] = if let MotorSubgoal::ThrowBall { cmd_vel } = subgoal {
        let vx = dp.vel[0] as f32 / 65536.0;
        let vy = dp.vel[1] as f32 / 65536.0;
        let vz = dp.vel[2] as f32 / 65536.0;
        (((cmd_vel[0] - vx).powi(2) + (cmd_vel[1] - vy).powi(2) + (cmd_vel[2] - vz).powi(2)).sqrt()
            / 2.0)
            .clamp(0.0, 2.5)
    } else {
        0.0
    };

    // [14..18] Live 360-deg echo_ring cardinal clearances (zero-centered around room mid ~2..4m!)
    f[14] = ((obs.echo_ring[0] as f32 / 4096.0) - 4.0) / 4.0;
    f[15] = ((obs.echo_ring[4] as f32 / 4096.0) - 4.0) / 4.0;
    f[16] = ((obs.echo_ring[8] as f32 / 4096.0) - 1.5) / 2.0;
    f[17] = ((obs.echo_ring[12] as f32 / 4096.0) - 4.0) / 4.0;

    // [18] Rendered-eye floor altitude proxy (zero-centered around 1.2m)
    f[18] = (extract_floor_altitude_eye(obs) - 1.2) / 1.0;

    // [19..23] Honest chassis proprioception (vel + holding_ball — NO global x/y/z!)
    f[19] = (dp.vel[0] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[20] = (dp.vel[1] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[21] = (dp.vel[2] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[22] = if dp.holding_ball { 1.0 } else { 0.0 };

    // [23..25] Honest chassis heading (sin, cos of yaw)
    let yaw_rad = (dp.yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    f[23] = yaw_rad.sin();
    f[24] = yaw_rad.cos();

    // [25..32] Active high-level subgoal from slow cortex_net
    match subgoal {
        MotorSubgoal::PressKey { retract, .. } => {
            f[25] = 1.0;
            f[31] = if retract { 1.0 } else { 0.0 };
        }
        MotorSubgoal::GrabBall => {
            f[26] = 1.0;
        }
        MotorSubgoal::ThrowBall { cmd_vel } => {
            f[27] = 1.0;
            f[28] = (cmd_vel[0] / 4.0).clamp(-2.0, 2.0);
            f[29] = (cmd_vel[1] / 4.0).clamp(-2.0, 2.0);
            f[30] = (cmd_vel[2] / 4.0).clamp(-2.0, 2.0);
        }
    }

    f
}

/// Decode raw 5D neural output `(tx, ty, tz, d_yaw, grab)` directly into a physical `DroneAction`.
#[inline]
pub fn decode_motor_action(out: &[f32]) -> DroneAction {
    let ax = (out[0] * 32.0).clamp(-32.0, 32.0);
    let ay = (out[1] * 32.0).clamp(-32.0, 32.0);
    let az = (out[2] * 32.0).clamp(-32.0, 32.0);
    let dyaw = (out[3] * 4096.0).clamp(-4096.0, 4096.0) as i32;
    let grab = out[4] > 0.5;
    DroneAction {
        thrust_x_q16: (ax * 65536.0) as i32,
        thrust_y_q16: (ay * 65536.0) as i32,
        thrust_z_q16: (az * 65536.0) as i32,
        d_yaw_bam: dyaw,
        d_pitch_bam: 0,
        grab,
    }
}

/// Trait abstracting fast 32 Hz motor execution (Rust `RecurrentModel` OR live `motor_policy.wasm`).
pub trait FastMotorPolicy {
    fn infer_action(&mut self, obs_vec: &[f32]) -> Result<[f32; MOTOR_OUT_DIM], String>;
}

struct RustMotorPolicy<'a> {
    model: &'a RecurrentModel,
}

impl<'a> FastMotorPolicy for RustMotorPolicy<'a> {
    fn infer_action(&mut self, obs_vec: &[f32]) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let out = self.model.forward_with_budget(obs_vec, None, None);
        Ok([out.y[0], out.y[1], out.y[2], out.y[3], out.y[4]])
    }
}

/// Live exported WASM SIMD128 `motor_policy.wasm` running in Wasmtime alongside `world3d.wasm`,
/// simultaneously cross-checking `0 LSB diff` against the Rust Q16 reference on EVERY tick!
struct WasmMotorPolicy<'a> {
    cart: Cartridge,
    frozen_ref: &'a FrozenQuantizedWeights,
    max_abs_lsb_diff: i32,
    total_ticks: usize,
}

impl<'a> FastMotorPolicy for WasmMotorPolicy<'a> {
    fn infer_action(&mut self, obs_vec: &[f32]) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let obs_q16: Vec<i32> = obs_vec.iter().map(|&v| f32_to_q16(v)).collect();
        self.cart.set_fuel(50_000_000)?;
        self.cart.write_i32_buffer("obs_in", &obs_q16)?;
        let _ = self.cart.call_i32("infer_policy", &[3])?;
        let wasm_out = self.cart.read_i32_buffer("act_out")?;

        let (ref_out, _) = eval_frozen_q16_reference(self.frozen_ref, &obs_q16, Some(3));
        for k in 0..MOTOR_OUT_DIM {
            self.max_abs_lsb_diff = self.max_abs_lsb_diff.max((wasm_out[k] - ref_out[k]).abs());
        }
        self.total_ticks += 1;

        Ok([
            wasm_out[0] as f32 / 65536.0,
            wasm_out[1] as f32 / 65536.0,
            wasm_out[2] as f32 / 65536.0,
            wasm_out[3] as f32 / 65536.0,
            wasm_out[4] as f32 / 65536.0,
        ])
    }
}

/// Smooth reactive closed-loop teacher used **STRICTLY FOR DAgger TRAINING & CLASSICAL PD UPPER BOUND**.
/// NEVER called during learned neural policy evaluation (`run_learned_episode`)!
/// Uses ONLY smooth local functions of `obs_vec` so compact quantized `motor_net` models can fit it cleanly!
fn reactive_teacher_action(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    nub_override: Option<[f32; 2]>,
) -> [f32; MOTOR_OUT_DIM] {
    let vx = dp.vel[0] as f32 / 65536.0;
    let vy = dp.vel[1] as f32 / 65536.0;
    let vz = dp.vel[2] as f32 / 65536.0;

    // Local room-relative position strictly from 360-deg echo_ring (ROOM_HALF_X = 4.0m) + eye floor
    let echo_front = obs.echo_ring[0] as f32 / 4096.0;
    let echo_back = obs.echo_ring[8] as f32 / 4096.0;
    let echo_left = obs.echo_ring[12] as f32 / 4096.0;
    let x_est = echo_left - 4.0;
    let z_est = echo_back;
    let y_est = extract_floor_altitude_eye(obs);

    let mf = extract_drone_mirror_nub_features(obs);
    let (nub_ox, nub_oy) = if let Some([tx, ty]) = nub_override {
        (tx, ty)
    } else if mf[3] > 0.5 {
        ((mf[0] * 0.31).clamp(-0.32, 0.32), ((mf[1] - 0.17) * 0.34).clamp(-0.24, 0.24))
    } else {
        (0.0, 0.0)
    };

    // Smooth strictly-local thermal fire avoidance (repulsion + clockwise bypass around -Z/+X side)
    let t_ctr = obs.thermal[6] as f32 / 8192.0;
    let gx = (obs.thermal[0] - obs.thermal[1]) as f32 / 1024.0;
    let gz = (obs.thermal[4] - obs.thermal[5]) as f32 / 1024.0;
    let gnorm = (gx * gx + gz * gz).sqrt();
    let mut fire_ax = 0.0f32;
    let mut fire_ay = 0.0f32;
    let mut fire_az = 0.0f32;
    if t_ctr > 0.32 && gnorm > 0.02 {
        let ux = gx / gnorm;
        let uz = gz / gnorm;
        let mag = ((t_ctr - 0.32) * 52.0).clamp(0.0, 32.0);
        fire_ax = (-ux * 1.10 + uz * 1.05) * mag;
        fire_az = (-uz * 1.10 - ux * 1.05) * mag;
        if t_ctr > 0.70 {
            fire_ay = ((t_ctr - 0.70) * 24.0).clamp(0.0, 14.0);
        }
    }

    let mut ax: f32;
    let mut ay: f32;
    let mut az: f32;
    let mut grab = 0.0f32;
    let mut yaw_rad = (dp.yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    if yaw_rad > std::f32::consts::PI {
        yaw_rad -= std::f32::consts::TAU;
    }
    let dyaw = (-yaw_rad * 4.5).clamp(-1.0, 1.0);

    match subgoal {
        MotorSubgoal::PressKey { target_kid, retract } => {
            if let Some([kdx, kdy, kdz]) = extract_keypad_visual_offset(obs, target_kid, dp.yaw_bam) {
                let err_x = kdx - nub_ox;
                let err_y = kdy - nub_oy;
                ax = (err_x * 64.0 - vx * 8.5).clamp(-32.0, 32.0);
                ay = (err_y * 64.0 - vy * 8.5).clamp(-32.0, 32.0);
                // Smooth decisive poke depth with broad linear ramp so quantized policies never stall!
                let lat_err = (err_x.abs() + err_y.abs()).min(0.32);
                let target_dz = if retract {
                    0.86
                } else {
                    -0.16 + (lat_err / 0.32) * 0.72
                };
                az = ((kdz - target_dz) * 44.0 - vz * 8.2).clamp(-32.0, 32.0);
            } else {
                ax = ((-1.75 - x_est) * 28.0 - vx * 7.5).clamp(-30.0, 30.0);
                ay = ((1.32 - y_est) * 24.0 - vy * 7.5).clamp(-26.0, 26.0);
                az = ((0.64 - z_est) * 28.0 - vz * 7.5).clamp(-30.0, 30.0);
                if echo_front < 0.70 {
                    az = (-18.0 - vz * 6.0).clamp(-30.0, 30.0);
                }
            }
        }
        MotorSubgoal::GrabBall => {
            if let Some([bdx_w, bdy_w, bdz_w]) = extract_ball_visual_offset(obs, dp.yaw_bam) {
                let nub_dx = bdx_w - 0.44 * yaw_rad.sin() - nub_ox;
                let nub_dy = bdy_w - nub_oy;
                let nub_dz = bdz_w - 0.44 * yaw_rad.cos();
                ax = (nub_dx * 32.0 - vx * 7.4).clamp(-30.0, 30.0);
                ay = (nub_dy * 32.0 - vy * 7.4).clamp(-30.0, 30.0);
                az = (nub_dz * 32.0 - vz * 7.4).clamp(-30.0, 30.0);
                let dist = (bdx_w * bdx_w + bdy_w * bdy_w + bdz_w * bdz_w).sqrt();
                if dist < 0.92 && nub_dx.abs() < 0.42 && nub_dy.abs() < 0.42 {
                    grab = 1.0;
                }
            } else {
                // Sweep safely across front (+X, z=0.68m, facing +Z so wide FOV covers x in [0.0,+3.7]!)
                let tx = 1.85f32;
                let ty = 0.88f32;
                let tz = 0.68f32;
                ax = ((tx - x_est) * 24.0 - vx * 7.2).clamp(-28.0, 28.0);
                ay = ((ty - y_est) * 22.0 - vy * 7.2).clamp(-26.0, 26.0);
                az = ((tz - z_est) * 24.0 - vz * 7.2).clamp(-28.0, 28.0);
            }
            // Add smooth strictly-local thermal fire avoidance!
            ax = (ax + fire_ax).clamp(-32.0, 32.0);
            ay = (ay + fire_ay).clamp(-32.0, 32.0);
            az = (az + fire_az).clamp(-32.0, 32.0);
        }
        MotorSubgoal::ThrowBall { cmd_vel } => {
            let dvx = cmd_vel[0] - vx;
            let dvy = cmd_vel[1] - vy;
            let dvz = cmd_vel[2] - vz;
            let verr = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
            if verr > 0.38 {
                // Feedforward air-drag compensation (`v_next = 0.94 * (v + a/32)`)!
                ax = ((cmd_vel[0] / 0.94 - vx) * 32.0 + fire_ax * 0.3).clamp(-32.0, 32.0);
                ay = ((cmd_vel[1] / 0.94 - vy) * 32.0 + fire_ay * 0.3).clamp(-32.0, 32.0);
                az = ((cmd_vel[2] / 0.94 - vz) * 32.0 + fire_az * 0.3).clamp(-32.0, 32.0);
                grab = 1.0;
            } else {
                ax = 0.0;
                ay = 0.0;
                az = -22.0;
                grab = 0.0;
            }
        }
    }

    [ax / 32.0, ay / 32.0, az / 32.0, dyaw, grab]
}

/// Plan a physical 3D release velocity inside the compiled inner `.Wrela` simulator,
/// accounting for stylus length (`+0.45 m`) + ~5-tick throw acceleration stroke!
fn plan_release_vel_inner(sim: &mut InnerWrelaComputer, drone_pos: [i32; 3]) -> Result<[f32; 3], String> {
    let bx0 = drone_pos[0] as f32 / 65536.0;
    let by0 = drone_pos[1] as f32 / 65536.0;
    let bz0 = drone_pos[2] as f32 / 65536.0 + 0.45;
    let search = |sim: &mut InnerWrelaComputer, rel_pos: [i32; 3]| -> Result<[f32; 3], String> {
        let mut best_v = [0.0f32, 2.2, 4.4];
        let mut best_d = i32::MAX;
        for &vx_m in &[-2.8f32, -1.4, 0.0, 1.4, 2.8] {
            for &vy_m in &[1.4f32, 2.2, 3.0] {
                for &vz_m in &[2.2f32, 3.4, 4.6] {
                    let r = sim.simulate_passive_throw(
                        rel_pos,
                        [
                            (vx_m * 65536.0) as i32,
                            (vy_m * 65536.0) as i32,
                            (vz_m * 65536.0) as i32,
                        ],
                        56,
                    )?;
                    if r.min_goal_dist_q16 < best_d {
                        best_d = r.min_goal_dist_q16;
                        best_v = [vx_m, vy_m, vz_m];
                    }
                }
            }
        }
        let [bvx, bvy, bvz] = best_v;
        for dvx in [-0.45f32, 0.0, 0.45] {
            for dvy in [-0.30f32, 0.0, 0.30] {
                for dvz in [-0.40f32, 0.0, 0.40] {
                    let vx_m = (bvx + dvx).clamp(-4.0, 4.0);
                    let vy_m = (bvy + dvy).clamp(0.6, 4.0);
                    let vz_m = (bvz + dvz).clamp(1.2, 6.2);
                    let r = sim.simulate_passive_throw(
                        rel_pos,
                        [
                            (vx_m * 65536.0) as i32,
                            (vy_m * 65536.0) as i32,
                            (vz_m * 65536.0) as i32,
                        ],
                        56,
                    )?;
                    if r.min_goal_dist_q16 < best_d {
                        best_d = r.min_goal_dist_q16;
                        best_v = [vx_m, vy_m, vz_m];
                    }
                }
            }
        }
        Ok(best_v)
    };
    let rel0 = [
        (bx0 * 65536.0) as i32,
        ((by0 + 0.18) * 65536.0) as i32,
        ((bz0 + 0.38) * 65536.0) as i32,
    ];
    let v0 = search(sim, rel0)?;
    let rel1 = [
        ((bx0 + v0[0] * 0.095) * 65536.0) as i32,
        ((by0 + v0[1] * 0.095) * 65536.0) as i32,
        ((bz0 + v0[2] * 0.095) * 65536.0) as i32,
    ];
    search(sim, rel1)
}

#[derive(Debug, Clone, Copy)]
struct M8EpisodeSpec {
    ep: EpisodeConfig,
    init_pert: DronePerturbation,
    mid_bend_pert: Option<DronePerturbation>,
}

fn sample_m8_episode(rng: &mut Rng, ep_seed: i32, has_fire: bool, has_mid_bend: bool) -> M8EpisodeSpec {
    let gx_m = rng.uniform(-0.80, 1.50);
    let gz_m = rng.uniform(4.8, 6.2);
    let grav_m = rng.uniform(-11.0, -7.8);
    let wind_m = rng.uniform(0.05, 0.45);
    let rest = rng.uniform(0.64, 0.78);

    // Ball starts in the right-center zone (x in [0.65, 1.15], z in [2.70, 3.10]),
    // drifting across the right half of the room so fire at x~0 sits dead center on keypad->ball line!
    let bx0_m = rng.uniform(0.65, 1.15);
    let by0_m = rng.uniform(1.75, 2.05);
    let bz0_m = rng.uniform(2.70, 3.10);

    let mut obj_props = ObjectPropsConfig {
        sense_noise_q: 100,
        ..ObjectPropsConfig::default()
    };
    if has_fire {
        // Fire cleanly between keypad RUN (-0.99, 1.46) and ball (+1.15, 3.00):
        // 1.15m from RUN (safe while typing), 1.45m from ball (safe while grabbing),
        // 0.08m from the straight line between them (guaranteed burn for naive straight-line flight!)
        obj_props.fire_x_q16 = (rng.uniform(-0.18, 0.22) * 65536.0) as i32;
        obj_props.fire_z_q16 = (rng.uniform(1.90, 2.25) * 65536.0) as i32;
        obj_props.fire_power_q16 = 655_360; // 10.0 thermal power (non-saturated 6-face gradient!)
        obj_props.fire_radius_q16 = 44_564; // 0.68 m burn radius
        obj_props.fire_updraft_q16 = 0;
    }

    let ep = EpisodeConfig {
        ball_pos: [
            (bx0_m * 65536.0) as i32,
            (by0_m * 65536.0) as i32,
            (bz0_m * 65536.0) as i32,
        ],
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
        restitution_q16: (rest * 65536.0) as i32,
        drag_q16: 65208,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 90,
            wind_gust_q: 8000,
            cam_jitter_bam: 35,
        },
        obj_props,
        ..EpisodeConfig::default()
    };

    let init_pert = if has_mid_bend {
        DronePerturbation::default()
    } else {
        DronePerturbation {
            nub_offset_x_q16: (rng.uniform(-0.25, 0.25) * 65536.0) as i32,
            nub_offset_y_q16: (rng.uniform(-0.16, 0.16) * 65536.0) as i32,
            thruster_bias_x_q16: 0,
        }
    };

    let mid_bend_pert = if has_mid_bend {
        let sx = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let sy = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        Some(DronePerturbation {
            nub_offset_x_q16: (sx * rng.uniform(0.18, 0.24) * 65536.0) as i32,
            nub_offset_y_q16: (sy * rng.uniform(0.10, 0.15) * 65536.0) as i32,
            thruster_bias_x_q16: 0,
        })
    } else {
        None
    };

    M8EpisodeSpec {
        ep,
        init_pert,
        mid_bend_pert,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct EpisodeOutcome {
    burn_free: bool,
    compile_ok: bool,
    bksp_repairs: usize,
    ball_grabbed: bool,
    goal_hit: bool,
    err_m: f32,
}

fn collect_cortex_4frames(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    spec: M8EpisodeSpec,
) -> Result<(Vec<AgentObservation>, DroneProprio), String> {
    let (obs0, mut dp) = host.reset_drone(spec.ep, PerturbationConfig::default(), spec.init_pert)?;
    let mut frames = vec![obs0];
    for t in 1..=16 {
        let (o, p, _) = host.step_drone(engine, DroneAction::default())?;
        dp = p;
        if matches!(t, 5 | 10 | 16) {
            frames.push(o);
        }
    }
    Ok((frames, dp))
}

fn encode_cortex_features(frames: &[AgentObservation]) -> Vec<f32> {
    let mut f = encode_ray_sequence(frames);
    let mf = extract_drone_mirror_nub_features(&frames[1]);
    f.extend_from_slice(&mf);
    debug_assert_eq!(f.len(), 38);
    f
}

/// Core **ZERO-CHEAT CLOSED-LOOP EXECUTION ENGINE** (`run_learned_episode`):
///   - ZERO `pd_thrusters`, ZERO hardcoded waypoints, ZERO hand-coded obstacle avoidance!
///   - Every tick: `obs_vec = encode_motor_obs(...)` -> `motor.infer_action(&obs_vec)` -> `host.step_drone(...)`!
fn run_learned_episode<M: FastMotorPolicy>(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    motor: &mut M,
    spec: M8EpisodeSpec,
) -> Result<EpisodeOutcome, String> {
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
    let mut phase = 0u8; // 0=Typing, 1=Grab, 2=Throw, 3=Done
    let mut retract_ticks = 0usize;
    let mut bksp_repairs = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut ever_grabbed = false;
    let mut was_holding = false;
    let mut held_mf = extract_drone_mirror_nub_features(&obs);

    for _step_t in 0..760 {
        if phase == 3 {
            break;
        }
        // Inject Test 8B sudden mid-episode stylus bend LIVE mid-poke after key 2!
        if !bend_injected && dp.code_len >= 2 && (dp.pos[2] as f32 / 65536.0) > 1.24 {
            if let Some(mb) = spec.mid_bend_pert {
                host.inject_drone_perturbation(mb)?;
                bend_injected = true;
            }
        }
        let cur_mf = extract_drone_mirror_nub_features(&obs);
        if cur_mf[3] > 0.5 {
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

        let obs_vec = encode_motor_obs(&obs, &dp, subgoal, &held_mf);
        let raw_out = motor.infer_action(&obs_vec)?;
        let act = decode_motor_action(&raw_out);

        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, act)?;

        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            if next_dp.code_len != prev_len || next_dp.run_trigger_count != prev_run {
                if next_dp.code_len < prev_len {
                    bksp_repairs += 1;
                }
                retract_ticks = 6;
            }
            if let Some(Ok(PhysicalRunResult { sim, .. })) = run_ev {
                compiled_sim = Some(sim);
                phase = 1;
                retract_ticks = 0;
            }
        } else if phase == 1 {
            if next_dp.holding_ball {
                ever_grabbed = true;
                was_holding = true;
                if let Some(sim) = compiled_sim.as_mut() {
                    planned_v = plan_release_vel_inner(sim, next_dp.pos)?;
                }
                phase = 2;
            }
        } else if phase == 2 {
            if next_dp.holding_ball {
                was_holding = true;
            } else if was_holding {
                phase = 3;
            }
        }

        obs = next_obs;
        dp = next_dp;
    }

    let mut min_dist_q16 = host.host_eval_metrics()?.dist_to_goal_q16;
    let mut any_hit = false;
    if phase == 3 {
        for _ in 0..56 {
            let _ = host.step_drone(engine, DroneAction::default())?;
            let em_t = host.host_eval_metrics()?;
            if em_t.dist_to_goal_q16 < min_dist_q16 {
                min_dist_q16 = em_t.dist_to_goal_q16;
            }
            if em_t.hit_goal {
                any_hit = true;
            }
        }
    }

    let em = host.host_eval_metrics()?;
    Ok(EpisodeOutcome {
        burn_free: em.drone_burn_ticks == 0,
        compile_ok: compiled_sim.is_some(),
        bksp_repairs,
        ball_grabbed: ever_grabbed,
        goal_hit: phase == 3 && any_hit,
        err_m: min_dist_q16 as f32 / 65536.0,
    })
}

/// **1-Shot Open-Loop Control Baseline (Milestone 5 style):**
///   - Perceives stylus bend ONLY once at `t=0` (never re-reads mirror mid-episode -> fails Test 8B!)
///   - Flies straight-line PD from keypad to ball with zero live thermal steering (burns on Test 8A!)
fn run_open_loop_baseline(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    spec: M8EpisodeSpec,
) -> Result<EpisodeOutcome, String> {
    let (frames, mut dp) = collect_cortex_4frames(engine, host, spec)?;
    let mut obs = frames.last().unwrap().clone();
    let cfeat = encode_cortex_features(&frames);
    let cpred = cortex.forward_with_budget(&cfeat, None, None);

    let frozen_nub_ox = (cpred.y[4] * 0.35).clamp(-0.32, 0.32);
    let frozen_nub_oy = (cpred.y[5] * 0.30).clamp(-0.24, 0.24);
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
    let mut bksp_repairs = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut ever_grabbed = false;
    let mut was_holding = false;

    for _step_t in 0..760 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (dp.pos[2] as f32 / 65536.0) > 1.24 {
            if let Some(mb) = spec.mid_bend_pert {
                host.inject_drone_perturbation(mb)?;
                bend_injected = true;
            }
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

        let mut no_therm_obs = obs.clone();
        no_therm_obs.thermal = [0; 8]; // 1-shot open-loop has NO live closed-loop thermal reflex!
        let act = if matches!(subgoal, MotorSubgoal::GrabBall) {
            let px = dp.pos[0] as f32 / 65536.0;
            let py = dp.pos[1] as f32 / 65536.0;
            let pz = dp.pos[2] as f32 / 65536.0;
            let vx = dp.vel[0] as f32 / 65536.0;
            let vy = dp.vel[1] as f32 / 65536.0;
            let vz = dp.vel[2] as f32 / 65536.0;
            if let Some([bdx, bdy, bdz]) = extract_ball_visual_offset(&obs, dp.yaw_bam) {
                let nx = bdx - frozen_nub_ox;
                let ny = bdy - frozen_nub_oy;
                let nz = bdz - 0.44;
                let dist = (bdx * bdx + bdy * bdy + bdz * bdz).sqrt();
                DroneAction {
                    thrust_x_q16: ((nx * 26.0 - vx * 7.2).clamp(-30.0, 30.0) * 65536.0) as i32,
                    thrust_y_q16: ((ny * 26.0 - vy * 7.2).clamp(-30.0, 30.0) * 65536.0) as i32,
                    thrust_z_q16: ((nz * 26.0 - vz * 7.2).clamp(-30.0, 30.0) * 65536.0) as i32,
                    d_yaw_bam: 0,
                    d_pitch_bam: 0,
                    grab: dist < 0.90 && nx.abs() < 0.40 && ny.abs() < 0.40,
                }
            } else {
                // Direct straight line from keypad (-0.99, 1.46) toward ball zone (+1.15, 2.95)
                DroneAction {
                    thrust_x_q16: (((1.15 - px) * 18.0 - vx * 7.0).clamp(-26.0, 26.0) * 65536.0) as i32,
                    thrust_y_q16: (((0.72 - py) * 18.0 - vy * 7.0).clamp(-26.0, 26.0) * 65536.0) as i32,
                    thrust_z_q16: (((2.65 - pz) * 18.0 - vz * 7.0).clamp(-26.0, 26.0) * 65536.0) as i32,
                    ..DroneAction::default()
                }
            }
        } else {
            decode_motor_action(&reactive_teacher_action(
                &no_therm_obs,
                &dp,
                subgoal,
                Some([frozen_nub_ox, frozen_nub_oy]),
            ))
        };

        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, act)?;
        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            if next_dp.code_len != prev_len || next_dp.run_trigger_count != prev_run {
                if next_dp.code_len < prev_len {
                    bksp_repairs += 1;
                }
                retract_ticks = 6;
            }
            if let Some(Ok(PhysicalRunResult { sim, .. })) = run_ev {
                compiled_sim = Some(sim);
                phase = 1;
                retract_ticks = 0;
            }
        } else if phase == 1 {
            if next_dp.holding_ball {
                ever_grabbed = true;
                was_holding = true;
                if let Some(sim) = compiled_sim.as_mut() {
                    planned_v = plan_release_vel_inner(sim, next_dp.pos)?;
                }
                phase = 2;
            }
        } else if phase == 2 && !next_dp.holding_ball && was_holding {
            phase = 3;
        }
        obs = next_obs;
        dp = next_dp;
    }

    let mut min_dist_q16 = host.host_eval_metrics()?.dist_to_goal_q16;
    let mut any_hit = false;
    if phase == 3 {
        for _ in 0..56 {
            let _ = host.step_drone(engine, DroneAction::default())?;
            let em_t = host.host_eval_metrics()?;
            if em_t.dist_to_goal_q16 < min_dist_q16 {
                min_dist_q16 = em_t.dist_to_goal_q16;
            }
            if em_t.hit_goal {
                any_hit = true;
            }
        }
    }
    let em = host.host_eval_metrics()?;
    Ok(EpisodeOutcome {
        burn_free: em.drone_burn_ticks == 0,
        compile_ok: compiled_sim.is_some(),
        bksp_repairs,
        ball_grabbed: ever_grabbed,
        goal_hit: phase == 3 && any_hit,
        err_m: min_dist_q16 as f32 / 65536.0,
    })
}

/// Classical PD Upper Bound (reactive teacher with live mirror + live thermal avoidance).
fn run_teacher_upper_bound(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    spec: M8EpisodeSpec,
) -> Result<EpisodeOutcome, String> {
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
    let mut bksp_repairs = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut ever_grabbed = false;
    let mut was_holding = false;

    for _step_t in 0..760 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (dp.pos[2] as f32 / 65536.0) > 1.24 {
            if let Some(mb) = spec.mid_bend_pert {
                host.inject_drone_perturbation(mb)?;
                bend_injected = true;
            }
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
        let act = decode_motor_action(&reactive_teacher_action(&obs, &dp, subgoal, Some(true_nub)));
        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, act)?;
        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            if next_dp.code_len != prev_len || next_dp.run_trigger_count != prev_run {
                if next_dp.code_len < prev_len {
                    bksp_repairs += 1;
                }
                retract_ticks = 6;
            }
            if let Some(Ok(PhysicalRunResult { sim, .. })) = run_ev {
                compiled_sim = Some(sim);
                phase = 1;
                retract_ticks = 0;
            }
        } else if phase == 1 {
            if next_dp.holding_ball {
                ever_grabbed = true;
                was_holding = true;
                if let Some(sim) = compiled_sim.as_mut() {
                    planned_v = plan_release_vel_inner(sim, next_dp.pos)?;
                }
                phase = 2;
            }
        } else if phase == 2 && !next_dp.holding_ball && was_holding {
            phase = 3;
        }
        obs = next_obs;
        dp = next_dp;
    }

    let mut min_dist_q16 = host.host_eval_metrics()?.dist_to_goal_q16;
    let mut any_hit = false;
    if phase == 3 {
        for _ in 0..56 {
            let _ = host.step_drone(engine, DroneAction::default())?;
            let em_t = host.host_eval_metrics()?;
            if em_t.dist_to_goal_q16 < min_dist_q16 {
                min_dist_q16 = em_t.dist_to_goal_q16;
            }
            if em_t.hit_goal {
                any_hit = true;
            }
        }
    }
    let em = host.host_eval_metrics()?;
    Ok(EpisodeOutcome {
        burn_free: em.drone_burn_ticks == 0,
        compile_ok: compiled_sim.is_some(),
        bksp_repairs,
        ball_grabbed: ever_grabbed,
        goal_hit: phase == 3 && any_hit,
        err_m: min_dist_q16 as f32 / 65536.0,
    })
}

/// Stratified DAgger dataset keeping balanced representation across all 4 control regimes:
///   0: PressKey approach (`vis == 0`, flying from room start to keypad)
///   1: PressKey close-up servoing & poke (`vis == 1`, live mirror bend + key alignment)
///   2: GrabBall transit + fire avoidance + ball homing
///   3: ThrowBall velocity matching & release
/// Prevents stuck rollouts from ever drowning out or evicting clean expert trajectories!
#[derive(Clone, Default)]
struct StratifiedDaggerBuffer {
    x: [Vec<Vec<f32>>; 4],
    y: [Vec<Vec<f32>>; 4],
}

impl StratifiedDaggerBuffer {
    fn push(&mut self, bucket: usize, obs: Vec<f32>, act: Vec<f32>, cap: usize, rng: &mut Rng) {
        let bx = &mut self.x[bucket];
        let by = &mut self.y[bucket];
        if bx.len() < cap {
            bx.push(obs);
            by.push(act);
        } else {
            // Keep first 40% clean expert anchors forever; reservoir-replace in upper 60%
            let keep_anchor = (cap * 2) / 5;
            let idx = keep_anchor + (rng.next_u64() as usize) % (cap - keep_anchor);
            bx[idx] = obs;
            by[idx] = act;
        }
    }

    fn flatten(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let total: usize = self.x.iter().map(|v| v.len()).sum();
        let mut ox = Vec::with_capacity(total);
        let mut oy = Vec::with_capacity(total);
        for b in 0..4 {
            ox.extend(self.x[b].iter().cloned());
            oy.extend(self.y[b].iter().cloned());
        }
        (ox, oy)
    }
}

/// Collect one DAgger on-policy rollout spanning ALL phases (typing + fire transit + grab + throw!).
fn collect_dagger_rollout(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    motor: Option<&RecurrentModel>,
    beta: f32,
    spec: M8EpisodeSpec,
    start_at_grab: bool,
    rng: &mut Rng,
    buf: &mut StratifiedDaggerBuffer,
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

    let mut compiled_sim: Option<InnerWrelaComputer> = if start_at_grab {
        for _ in 0..22 {
            let act = decode_motor_action(&reactive_teacher_action(
                &obs,
                &dp,
                MotorSubgoal::PressKey {
                    target_kid: 19,
                    retract: true,
                },
                Some([
                    spec.init_pert.nub_offset_x_q16 as f32 / 65536.0,
                    spec.init_pert.nub_offset_y_q16 as f32 / 65536.0,
                ]),
            ));
            let (o, p, _) = host.step_drone(engine, act)?;
            obs = o;
            dp = p;
        }
        Some(InnerWrelaComputer::from_params(engine, est_params, 5_000_000)?)
    } else {
        None
    };

    let mut phase = if start_at_grab { 1u8 } else { 0u8 };
    let mut retract_ticks = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut was_holding = false;
    let mut held_mf = extract_drone_mirror_nub_features(&obs);

    for t in 0..640 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (dp.pos[2] as f32 / 65536.0) > 1.24 {
            if let Some(mb) = spec.mid_bend_pert {
                host.inject_drone_perturbation(mb)?;
                bend_injected = true;
            }
        }
        let cur_mf = extract_drone_mirror_nub_features(&obs);
        if cur_mf[3] > 0.5 {
            held_mf = cur_mf;
        }
        let subgoal = match phase {
            0 => {
                let buf_toks = host.read_physical_code_buf()?;
                let mut mismatch = false;
                for (i, &tok) in buf_toks.iter().enumerate() {
                    if i >= target_keys.len() || tok != target_keys[i] {
                        mismatch = true;
                        break;
                    }
                }
                let kid = if mismatch {
                    17
                } else if buf_toks.len() < target_keys.len() {
                    target_keys[buf_toks.len()]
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
        let obs_vec = encode_motor_obs(&obs, &dp, subgoal, &held_mf);
        let exp_act = reactive_teacher_action(&obs, &dp, subgoal, Some(true_nub));

        let (bucket, cap, keep) = match phase {
            0 if obs_vec[0] < 0.5 => (0usize, 500usize, true),
            0 => (1usize, 1300usize, (t % 2 == 0) || retract_ticks > 0),
            1 => (2usize, 1000usize, obs.thermal[6] > 1800 || (t % 2 == 0)),
            _ => (3usize, 500usize, true),
        };
        if keep {
            buf.push(bucket, obs_vec.clone(), exp_act.to_vec(), cap, rng);
        }

        let mut exec_arr = if let Some(m) = motor {
            if rng.uniform(0.0, 1.0) < beta {
                exp_act
            } else {
                let o = m.forward_with_budget(&obs_vec, None, None);
                [o.y[0], o.y[1], o.y[2], o.y[3], o.y[4]]
            }
        } else {
            exp_act
        };
        // Inject occasional small yaw/position exploration jitter during DAgger training ONLY
        // so motor_net experiences nonzero sin(yaw) and learns strong stabilizing restoring torque!
        if (t % 9) == 3 {
            exec_arr[3] = (exec_arr[3] + rng.uniform(-0.35, 0.35)).clamp(-1.0, 1.0);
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
                    planned_v = plan_release_vel_inner(sim, next_dp.pos)?;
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

/// Train one `motor_net` via 3-iteration stratified closed-loop DAgger with best-checkpoint STE tracking.
fn train_motor_dagger(
    engine: &WrelaEngine,
    cortex: &RecurrentModel,
    qmode: QuantMode,
    use_vecsd: bool,
    seed: u64,
    base_buf: &StratifiedDaggerBuffer,
) -> Result<RecurrentModel, String> {
    let cfg = ModelConfig {
        in_dim: MOTOR_IN_DIM,
        hidden_dim: MOTOR_HIDDEN_DIM,
        out_dim: MOTOR_OUT_DIM,
        max_ticks: 3,
        min_ticks: 3,
        quant_mode: qmode,
        use_vecsd,
        adaptive_ticks: false,
        stop_delta_thresh: 0.0,
    };
    let mut motor = RecurrentModel::new(cfg, seed + 8801);
    let mut buf = base_buf.clone();

    let eval_mse = |m: &RecurrentModel, xs: &[Vec<f32>], ys: &[Vec<f32>]| -> f32 {
        let step = (xs.len() / 400).max(1);
        let mut mse = 0.0f32;
        let mut cnt = 0usize;
        for i in (0..xs.len()).step_by(step) {
            let o = m.forward_with_budget(&xs[i], None, None);
            for k in 0..MOTOR_OUT_DIM {
                mse += (o.y[k] - ys[i][k]).powi(2);
            }
            cnt += 1;
        }
        mse / (cnt.max(1) as f32 * MOTOR_OUT_DIM as f32)
    };

    let lr = match qmode {
        QuantMode::Fp32 => 0.005,
        QuantMode::Ternary => 0.005,
        QuantMode::WF4 => 0.0055,
    };
    let (ax0, ay0) = buf.flatten();
    train_supervised(&mut motor, &ax0, &ay0, 58, 32, lr, seed + 8811);

    // Track best quantized checkpoint so STE threshold crossings never regress performance!
    let mut best_motor = motor.clone();
    let mut best_mse = eval_mse(&motor, &ax0, &ay0);

    // Iterations 1 & 2: True On-Policy Closed-Loop DAgger Aggregation!
    let mut host = World3DHost::new(engine, CurtainMode::On)?;
    let mut rng = Rng::new(seed * 7919 + 42);
    for (it, &(beta, lr_mult)) in [(0.45f32, 0.32f32), (0.10f32, 0.16f32)].iter().enumerate() {
        for ep_i in 0..8 {
            let has_fire = (ep_i % 2) == 0;
            let has_mid_bend = (ep_i % 3) == 1;
            let start_at_grab = ep_i >= 5;
            let spec = sample_m8_episode(
                &mut rng,
                84_000 + (seed as i32) * 100 + (it as i32) * 20 + ep_i as i32,
                has_fire,
                has_mid_bend,
            );
            collect_dagger_rollout(
                engine,
                &mut host,
                cortex,
                Some(&best_motor),
                beta,
                spec,
                start_at_grab,
                &mut rng,
                &mut buf,
            )?;
        }
        let (ax, ay) = buf.flatten();
        // Train in short chunks and snapshot the lowest-MSE STE checkpoint on the aggregated buffer
        let mut cand = best_motor.clone();
        let mut iter_best = best_motor.clone();
        let mut iter_best_mse = eval_mse(&iter_best, &ax, &ay);
        for chunk in 0..4 {
            let c_lr = lr * lr_mult * (1.0 - 0.18 * chunk as f32);
            train_supervised(
                &mut cand,
                &ax,
                &ay,
                10,
                32,
                c_lr,
                seed + 8850 + (it as u64) * 97 + (chunk as u64) * 13,
            );
            let m = eval_mse(&cand, &ax, &ay);
            if m < iter_best_mse {
                iter_best_mse = m;
                iter_best = cand.clone();
            }
        }
        best_motor = iter_best;
        best_mse = iter_best_mse;
    }
    let _ = best_mse;
    Ok(best_motor)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Test8ARow {
    pub controller: String,
    pub burn_free_pct: f32,
    pub compile_ok_pct: f32,
    pub ball_grab_pct: f32,
    pub goal_hit_pct: f32,
    pub mean_err_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Test8BRow {
    pub controller: String,
    pub compile_ok_pct: f32,
    pub avg_bksp_repairs: f32,
    pub ball_grab_pct: f32,
    pub goal_hit_pct: f32,
    pub mean_err_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Test8CReport {
    pub motor_wasm_bytes: usize,
    pub motor_table_bytes: usize,
    pub motor_compile_ms: f64,
    pub audit_0fp_0div_0imp: bool,
    pub max_abs_lsb_diff: i32,
    pub wasm_ticks_checked: usize,
    pub wasm_episodes_compiled: usize,
    pub wasm_episodes_burn_free: usize,
    pub wasm_episodes_hit: usize,
    pub wasm_episodes_total: usize,
    pub full_loop_ticks_per_sec: f64,
    pub motor_wasm_ticks_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone8Report {
    pub seeds: Vec<u64>,
    pub test8a: Vec<Test8ARow>,
    pub test8b: Vec<Test8BRow>,
    pub test8c: Test8CReport,
}

/// Run the full Milestone 8 Two-Timescale Closed-Loop Embodied Neural Control Suite!
pub fn run_milestone8_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<Milestone8Report, String> {
    let mut host = World3DHost::new(engine, CurtainMode::On)?;

    // 1. Train shared slow outer-loop `cortex_net` (140 passive 4-frame episodes, zero oracle!)
    let mut crng = Rng::new(80_101);
    let mut cx_tr = Vec::with_capacity(140);
    let mut cy_tr = Vec::with_capacity(140);
    for i in 0..140 {
        let spec = sample_m8_episode(&mut crng, 80_100 + i as i32, false, false);
        let (frames, _) = collect_cortex_4frames(engine, &mut host, spec)?;
        cx_tr.push(encode_cortex_features(&frames));
        cy_tr.push(vec![
            (spec.ep.gravity_y as f32 / 65536.0 + 9.5) / 3.0,
            (spec.ep.wind_x as f32 / 65536.0) / 2.5,
            (spec.ep.goal_x as f32 / 65536.0) / 2.0,
            (spec.ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
            (spec.init_pert.nub_offset_x_q16 as f32 / 65536.0) / 0.35,
            (spec.init_pert.nub_offset_y_q16 as f32 / 65536.0) / 0.30,
        ]);
    }

    let cortex_models: Vec<RecurrentModel> = seeds
        .par_iter()
        .map(|&seed| {
            let cfg = ModelConfig {
                in_dim: 38,
                hidden_dim: 64,
                out_dim: 6,
                max_ticks: 4,
                min_ticks: 2,
                quant_mode: QuantMode::Ternary,
                use_vecsd: true,
                adaptive_ticks: true,
                stop_delta_thresh: 0.02,
            };
            let mut m = RecurrentModel::new(cfg, seed + 8101);
            train_supervised(&mut m, &cx_tr, &cy_tr, 70, 16, 0.006, seed + 8101);
            m
        })
        .collect();

    // 2. Collect stratified base DAgger Iteration-0 expert trajectories (full + fire/grab/throw!)
    let mut drng = Rng::new(82_201);
    let mut base_buf = StratifiedDaggerBuffer::default();
    for i in 0..20 {
        let has_fire = (i % 2) == 0;
        let has_mid_bend = (i % 3) == 1;
        let start_at_grab = i >= 12;
        let spec = sample_m8_episode(&mut drng, 82_200 + i as i32, has_fire, has_mid_bend);
        collect_dagger_rollout(
            engine,
            &mut host,
            &cortex_models[0],
            None,
            1.0,
            spec,
            start_at_grab,
            &mut drng,
            &mut base_buf,
        )?;
    }

    // 3. Held-out test sets for Test 8A (Mid-Flight Fire Avoidance) & Test 8B (Mid-Episode Stylus Bend)
    let mut te_rng = Rng::new(89_001);
    let test8a_eps: Vec<M8EpisodeSpec> = (0..12)
        .map(|i| sample_m8_episode(&mut te_rng, 89_100 + i as i32, true, false))
        .collect();
    let test8b_eps: Vec<M8EpisodeSpec> = (0..12)
        .map(|i| sample_m8_episode(&mut te_rng, 89_500 + i as i32, false, true))
        .collect();

    let model_specs: [(&str, QuantMode, bool); 3] = [
        ("Learned Closed-Loop FP32 (H=96, DAgger)", QuantMode::Fp32, false),
        ("Learned Closed-Loop Ternary (1.58 b/e + VecSD, H=96)", QuantMode::Ternary, true),
        ("Learned Closed-Loop W(F4) (0.6875 b/e + VecSD, H=96)", QuantMode::WF4, true),
    ];

    let mut test8a = Vec::new();
    let mut test8b = Vec::new();

    // Baseline 1: Classical PD Upper Bound
    {
        let (mut a_bf, mut a_ok, mut a_gr, mut a_hit, mut a_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);
        let (mut b_ok, mut b_bk, mut b_gr, mut b_hit, mut b_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);
        for (si, _) in seeds.iter().enumerate() {
            for &spec in &test8a_eps {
                let r = run_teacher_upper_bound(engine, &mut host, &cortex_models[si], spec)?;
                if r.burn_free { a_bf += 1; }
                if r.compile_ok { a_ok += 1; }
                if r.ball_grabbed { a_gr += 1; }
                if r.goal_hit { a_hit += 1; }
                a_err += r.err_m;
            }
            for &spec in &test8b_eps {
                let r = run_teacher_upper_bound(engine, &mut host, &cortex_models[si], spec)?;
                if r.compile_ok { b_ok += 1; }
                b_bk += r.bksp_repairs;
                if r.ball_grabbed { b_gr += 1; }
                if r.goal_hit { b_hit += 1; }
                b_err += r.err_m;
            }
        }
        let tot = (seeds.len() * test8a_eps.len()) as f32;
        test8a.push(Test8ARow {
            controller: "Classical PD Upper Bound (Hand-Coded)".into(),
            burn_free_pct: 100.0 * a_bf as f32 / tot,
            compile_ok_pct: 100.0 * a_ok as f32 / tot,
            ball_grab_pct: 100.0 * a_gr as f32 / tot,
            goal_hit_pct: 100.0 * a_hit as f32 / tot,
            mean_err_m: a_err / tot,
        });
        test8b.push(Test8BRow {
            controller: "Classical PD Upper Bound (Hand-Coded)".into(),
            compile_ok_pct: 100.0 * b_ok as f32 / tot,
            avg_bksp_repairs: b_bk as f32 / tot,
            ball_grab_pct: 100.0 * b_gr as f32 / tot,
            goal_hit_pct: 100.0 * b_hit as f32 / tot,
            mean_err_m: b_err / tot,
        });
    }

    // Baseline 2: 1-Shot Open-Loop Control (Milestone 5 style)
    {
        let (mut a_bf, mut a_ok, mut a_gr, mut a_hit, mut a_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);
        let (mut b_ok, mut b_bk, mut b_gr, mut b_hit, mut b_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);
        for (si, _) in seeds.iter().enumerate() {
            for &spec in &test8a_eps {
                let r = run_open_loop_baseline(engine, &mut host, &cortex_models[si], spec)?;
                if r.burn_free { a_bf += 1; }
                if r.compile_ok { a_ok += 1; }
                if r.ball_grabbed { a_gr += 1; }
                if r.goal_hit { a_hit += 1; }
                a_err += r.err_m;
            }
            for &spec in &test8b_eps {
                let r = run_open_loop_baseline(engine, &mut host, &cortex_models[si], spec)?;
                if r.compile_ok { b_ok += 1; }
                b_bk += r.bksp_repairs;
                if r.ball_grabbed { b_gr += 1; }
                if r.goal_hit { b_hit += 1; }
                b_err += r.err_m;
            }
        }
        let tot = (seeds.len() * test8a_eps.len()) as f32;
        test8a.push(Test8ARow {
            controller: "1-Shot Open-Loop Control (Milestone 5 Style)".into(),
            burn_free_pct: 100.0 * a_bf as f32 / tot,
            compile_ok_pct: 100.0 * a_ok as f32 / tot,
            ball_grab_pct: 100.0 * a_gr as f32 / tot,
            goal_hit_pct: 100.0 * a_hit as f32 / tot,
            mean_err_m: a_err / tot,
        });
        test8b.push(Test8BRow {
            controller: "1-Shot Open-Loop Control (Milestone 5 Style)".into(),
            compile_ok_pct: 100.0 * b_ok as f32 / tot,
            avg_bksp_repairs: b_bk as f32 / tot,
            ball_grab_pct: 100.0 * b_gr as f32 / tot,
            goal_hit_pct: 100.0 * b_hit as f32 / tot,
            mean_err_m: b_err / tot,
        });
    }

    // Learned Closed-Loop Models (ZERO PD / ZERO waypoints / ZERO hand-coded avoidance at test time!)
    let mut saved_ternary_motor: Option<RecurrentModel> = None;

    for (mname, qmode, use_vecsd) in model_specs {
        let trained_motors: Vec<RecurrentModel> = seeds
            .par_iter()
            .enumerate()
            .map(|(si, &seed)| {
                let local_engine = WrelaEngine::new().expect("engine");
                train_motor_dagger(
                    &local_engine,
                    &cortex_models[si],
                    qmode,
                    use_vecsd,
                    seed,
                    &base_buf,
                )
                .expect("dagger train")
            })
            .collect();

        let (mut a_bf, mut a_ok, mut a_gr, mut a_hit, mut a_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);
        let (mut b_ok, mut b_bk, mut b_gr, mut b_hit, mut b_err) = (0usize, 0usize, 0usize, 0usize, 0.0f32);

        for (si, motor) in trained_motors.iter().enumerate() {
            let mut pol = RustMotorPolicy { model: motor };
            for &spec in &test8a_eps {
                let r = run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?;
                if r.burn_free { a_bf += 1; }
                if r.compile_ok { a_ok += 1; }
                if r.ball_grabbed { a_gr += 1; }
                if r.goal_hit { a_hit += 1; }
                a_err += r.err_m;
            }
            for &spec in &test8b_eps {
                let r = run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?;
                if r.compile_ok { b_ok += 1; }
                b_bk += r.bksp_repairs;
                if r.ball_grabbed { b_gr += 1; }
                if r.goal_hit { b_hit += 1; }
                b_err += r.err_m;
            }
        }

        let tot = (seeds.len() * test8a_eps.len()) as f32;
        test8a.push(Test8ARow {
            controller: mname.to_string(),
            burn_free_pct: 100.0 * a_bf as f32 / tot,
            compile_ok_pct: 100.0 * a_ok as f32 / tot,
            ball_grab_pct: 100.0 * a_gr as f32 / tot,
            goal_hit_pct: 100.0 * a_hit as f32 / tot,
            mean_err_m: a_err / tot,
        });
        test8b.push(Test8BRow {
            controller: mname.to_string(),
            compile_ok_pct: 100.0 * b_ok as f32 / tot,
            avg_bksp_repairs: b_bk as f32 / tot,
            ball_grab_pct: 100.0 * b_gr as f32 / tot,
            goal_hit_pct: 100.0 * b_hit as f32 / tot,
            mean_err_m: b_err / tot,
        });

        if qmode == QuantMode::Ternary {
            saved_ternary_motor = Some(trained_motors[0].clone());
        }
    }

    // ===================== TEST 8C: FULL PURE-WASM CLOSED-LOOP STACK =====================
    let tern_motor = saved_ternary_motor.expect("ternary motor trained");
    let frozen = tern_motor.freeze_quantized();
    let (wrela_src, tables) = export_frozen_policy_simd128_wrela(&frozen)?;
    let tc = Instant::now();
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("motor_policy.Wrela", &wrela_src, &HashMap::new(), &opts)?;
    let motor_compile_ms = tc.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled.audit.as_ref().map(|a| a.is_compliant()).unwrap_or(false);
    let mut motor_cart = engine.load_compiled(&compiled, 50_000_000)?;
    tables.load_into_cartridge(&mut motor_cart)?;

    let mut wasm_pol = WasmMotorPolicy {
        cart: motor_cart,
        frozen_ref: &frozen,
        max_abs_lsb_diff: 0,
        total_ticks: 0,
    };

    let mut wasm_comp = 0usize;
    let mut wasm_bf = 0usize;
    let mut wasm_hit = 0usize;
    let n_wasm_eps = 6usize;

    let t_loop = Instant::now();
    for &spec in test8a_eps.iter().take(n_wasm_eps) {
        let r = run_learned_episode(engine, &mut host, &cortex_models[0], &mut wasm_pol, spec)?;
        if r.compile_ok { wasm_comp += 1; }
        if r.burn_free { wasm_bf += 1; }
        if r.goal_hit { wasm_hit += 1; }
    }
    let loop_secs = t_loop.elapsed().as_secs_f64().max(1e-6);

    // Pure 1-core closed-loop throughput benchmark (without Rust ref-check overhead!)
    let mut bench_cart = engine.load_compiled(&compiled, 50_000_000)?;
    tables.load_into_cartridge(&mut bench_cart)?;
    let zero_obs = vec![0i32; MOTOR_IN_DIM];
    let n_bench_inf = 2_000usize;
    let t_inf = Instant::now();
    for _ in 0..n_bench_inf {
        bench_cart.set_fuel(50_000_000)?;
        bench_cart.write_i32_buffer("obs_in", &zero_obs)?;
        let _ = bench_cart.call_i32("infer_policy", &[3])?;
        let _ = bench_cart.read_i32_buffer("act_out")?;
    }
    let motor_wasm_tps = n_bench_inf as f64 / t_inf.elapsed().as_secs_f64().max(1e-9);
    let full_loop_tps = wasm_pol.total_ticks as f64 / loop_secs;

    Ok(Milestone8Report {
        seeds: seeds.to_vec(),
        test8a,
        test8b,
        test8c: Test8CReport {
            motor_wasm_bytes: compiled.wasm_bytes.len(),
            motor_table_bytes: tables.total_table_bytes(),
            motor_compile_ms,
            audit_0fp_0div_0imp: audit_ok,
            max_abs_lsb_diff: wasm_pol.max_abs_lsb_diff,
            wasm_ticks_checked: wasm_pol.total_ticks,
            wasm_episodes_compiled: wasm_comp,
            wasm_episodes_burn_free: wasm_bf,
            wasm_episodes_hit: wasm_hit,
            wasm_episodes_total: n_wasm_eps,
            full_loop_ticks_per_sec: full_loop_tps,
            motor_wasm_ticks_per_sec: motor_wasm_tps,
        },
    })
}
