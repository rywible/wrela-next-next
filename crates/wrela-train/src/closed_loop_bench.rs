//! Milestone 8 — True Two-Timescale Closed-Loop Embodied Neural Control (`closed_loop_bench.rs`)
//!
//! Replaces Milestone 5's 1-shot open-loop perception + hand-coded Rust PD state machine with a
//! genuinely learned two-timescale closed-loop neural architecture:
//!   - **Monolithic 32 Hz `motor_net` (`H=96`, 32-dim local obs)** — retained for honest comparison.
//!   - **Modular 3-Skill Bank (`H=128`, 16-dim specialized strictly-local obs per skill):**
//!     1. `skill_type` (`PressKey`): visual keycap servoing + live mirror bend compensation + retract
//!     2. `skill_grab` (`GrabBall`): room transit + live 6-face thermal fire bypass + ball homing + grab
//!     3. `skill_throw` (`ThrowBall`): 3D velocity matching + physical momentum release
//!   - **Slow Outer Loop (`cortex_net` — event-driven with `VecSD` + adaptive thinking ticks):**
//!     Estimates episode physics from passive eyes + mirror, switches the active neural motor skill,
//!     monitors `code_buf` for live physical typos (`BKSP`), compiles `.Wrela` via `wrelac` on physical
//!     `RUN` collision, and plans release velocity using strictly-local echolocation + eye floor altitude
//!     (**ZERO global `dp.pos` anywhere in the learned agent!**).
//!
//! **Hard Zero-Cheat Test-Time Contract:**
//!   - At test time, `reactive_teacher_action`, PD controllers, hardcoded waypoints, global `(x,y,z)`,
//!     and hand-coded obstacle avoidance are **100% REMOVED** from `run_learned_episode`.
//!   - Every `(thrust_x, thrust_y, thrust_z, d_yaw, grab)` on every tick comes strictly from the neural
//!     motor policy (or exported SIMD128 `skill_{type,grab,throw}.wasm` in Test 8C).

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
use wrelac::{compile_in_memory, CompileOptions, CompileOutput, OptLevel};

use crate::benchmarks::{encode_ray_sequence, train_supervised};
use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16, Simd128PolicyTables,
};
use crate::models::{FrozenQuantizedWeights, ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

pub const MOTOR_IN_DIM: usize = 32;
pub const SKILL_IN_DIM: usize = 20;
pub const MOTOR_OUT_DIM: usize = 5;
pub const MOTOR_HIDDEN_DIM: usize = 96;
pub const SKILL_HIDDEN_DIM: usize = 128;

/// High-level discrete subgoal issued by the slow outer loop (`cortex_net`).
#[derive(Debug, Clone, Copy)]
pub enum MotorSubgoal {
    PressKey { target_kid: i32, retract: bool },
    GrabBall,
    ThrowBall { cmd_vel: [f32; 3] },
}

/// Strictly local `(x_est, y_est, z_est)` in meters derived SOLELY from `echo_ring` + rendered
/// floor eye pixels (`eye_mat == 1`). ZERO access to global `dp.pos`!
pub fn estimate_local_pos_m(obs: &AgentObservation) -> [f32; 3] {
    let echo_right = obs.echo_ring[4] as f32 / 4096.0;
    let echo_back = obs.echo_ring[8] as f32 / 4096.0;
    let echo_left = obs.echo_ring[12] as f32 / 4096.0;
    // Console housing sits on the left (`x in [-2.85,-0.65], z in [2.00,2.25]`), so if the left
    // ray is shortened (`echo_left + echo_right < 7.4`), use the unobstructed right wall (`4.0 - echo_right`)!
    let x_est = if echo_left + echo_right > 7.4 {
        0.5 * ((echo_left - 4.0) + (4.0 - echo_right))
    } else if echo_right > echo_left {
        4.0 - echo_right
    } else {
        echo_left - 4.0
    };
    let y_est = extract_floor_altitude_eye(obs);
    let z_est = echo_back.clamp(0.22, 7.75);
    [x_est.clamp(-3.75, 3.75), y_est, z_est]
}

/// Strictly local Q16 position estimate for inner-sim throw planning (ZERO global `dp.pos`!).
pub fn estimate_local_pos_q16(obs: &AgentObservation) -> [i32; 3] {
    let p = estimate_local_pos_m(obs);
    [
        (p[0] * 65536.0) as i32,
        (p[1] * 65536.0) as i32,
        (p[2] * 65536.0) as i32,
    ]
}

/// Strictly raycast-only visual offset `(kdx_world, kdy_world, kdz_world)` to `target_kid` from
/// live 16x12 eye pixels rotated by honest chassis `yaw_bam` — 100% eye rays, local-observation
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
/// eye pixels rotated by honest chassis heading `dp.yaw_bam` — local-observation coordinates!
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
    let bd = bsd / bcnt + 0.25;
    Some([rdx * inv_l * bd, rdy * inv_l * bd, rdz * inv_l * bd])
}

/// Rendered-eye floor altitude proxy strictly from `eye_mat == 1` pixels (ZERO global `pos.y`!).
pub fn extract_floor_altitude_eye(obs: &AgentObservation) -> f32 {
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

/// Strictly local 32-dim live sensory encoder for the monolithic 32 Hz `motor_net`.
/// local-observation coordinates, ZERO global chassis `(x, y, z)`, ZERO ground-truth perturbation scalars!
pub fn encode_motor_obs(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    held_mf: &[f32; 6],
) -> Vec<f32> {
    let mut f = vec![0.0f32; MOTOR_IN_DIM];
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

    let raw_mf = extract_drone_mirror_nub_features(obs);
    let mf = if raw_mf[3] > 0.5 { raw_mf } else { *held_mf };
    f[4] = mf[3];
    f[5] = (mf[0] * 1.5).clamp(-2.5, 2.5);
    f[6] = ((mf[1] - 1.95) * 2.0).clamp(-2.5, 2.5);

    f[7] = if obs.touch[0] != 0 { 1.0 } else { 0.0 };
    f[8] = (obs.touch[1] as f32 / 65536.0).clamp(0.0, 3.0);
    f[9] = if obs.touch[7] != 0 { 1.0 } else { 0.0 };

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

    f[14] = ((obs.echo_ring[0] as f32 / 4096.0) - 4.0) / 4.0;
    f[15] = ((obs.echo_ring[4] as f32 / 4096.0) - 4.0) / 4.0;
    f[16] = ((obs.echo_ring[8] as f32 / 4096.0) - 1.5) / 2.0;
    f[17] = ((obs.echo_ring[12] as f32 / 4096.0) - 4.0) / 4.0;
    f[18] = (extract_floor_altitude_eye(obs) - 1.2) / 1.0;

    f[19] = (dp.vel[0] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[20] = (dp.vel[1] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[21] = (dp.vel[2] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    f[22] = if dp.holding_ball { 1.0 } else { 0.0 };

    let yaw_rad = (dp.yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    f[23] = yaw_rad.sin();
    f[24] = yaw_rad.cos();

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

/// Strictly local 16-dim specialized sensory encoder for each Modular 3-Skill primitive!
/// Zero cross-mode interference, zero oracle coordinates, zero global `(x,y,z)`.
pub fn encode_skill_obs(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    held_mf: &[f32; 6],
) -> (usize, Vec<f32>) {
    let mut f = vec![0.0f32; SKILL_IN_DIM];
    let raw_mf = extract_drone_mirror_nub_features(obs);
    let mf = if raw_mf[3] > 0.5 { raw_mf } else { *held_mf };
    let mf_x = (mf[0] * 1.5).clamp(-2.5, 2.5);
    let mf_y = ((mf[1] - 1.95) * 2.0).clamp(-2.5, 2.5);
    let vx = (dp.vel[0] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    let vy = (dp.vel[1] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    let vz = (dp.vel[2] as f32 / (65536.0 * 4.0)).clamp(-2.5, 2.5);
    let yaw_rad = (dp.yaw_bam as f32) * std::f32::consts::TAU / 65536.0;
    let sy = yaw_rad.sin();
    let cy = yaw_rad.cos();
    let loc = estimate_local_pos_m(obs);

    match subgoal {
        MotorSubgoal::PressKey { target_kid, retract } => {
            if let Some([kdx, kdy, kdz]) = extract_keypad_visual_offset(obs, target_kid, dp.yaw_bam) {
                f[0] = 1.0;
                f[1] = (kdx * 1.5).clamp(-2.5, 2.5);
                f[2] = (kdy * 1.5).clamp(-2.5, 2.5);
                f[3] = ((kdz - 0.50) * 1.5).clamp(-2.0, 2.5);
            }
            f[4] = mf[3];
            f[5] = mf_x;
            f[6] = mf_y;
            f[7] = vx;
            f[8] = vy;
            f[9] = vz;
            f[10] = sy;
            f[11] = cy;
            f[12] = (loc[0] + 1.75) / 2.0;
            f[13] = (loc[2] - 0.64) / 2.0;
            f[14] = loc[1] - 1.32;
            f[15] = if retract { 1.0 } else { 0.0 };
            f[16] = if obs.touch[0] != 0 { 1.0 } else { 0.0 };
            f[17] = if obs.touch[7] != 0 { 1.0 } else { 0.0 };
            (0, f)
        }
        MotorSubgoal::GrabBall => {
            if let Some([bdx, bdy, bdz]) = extract_ball_visual_offset(obs, dp.yaw_bam) {
                let dist = (bdx * bdx + bdy * bdy + (bdz - 0.44).powi(2)).sqrt();
                f[0] = 1.0;
                f[1] = (bdx / 1.5).clamp(-2.5, 2.5);
                f[2] = (bdy / 1.5).clamp(-2.5, 2.5);
                f[3] = ((bdz - 0.44) / 2.0).clamp(-2.5, 2.5);
                f[16] = (dist / 2.0).clamp(0.0, 3.0);
                // Continuous tactile contact force (A10 audit fix: removed teacher threshold `dist < 1.80`!)
                f[17] = (obs.touch[1] as f32 / 65536.0).clamp(0.0, 2.0);
            }
            f[4] = mf_x;
            f[5] = mf_y;
            f[6] = (obs.thermal[6] as f32 / 8192.0).clamp(0.0, 4.0);
            f[7] = ((obs.thermal[0] - obs.thermal[1]) as f32 / 1024.0).clamp(-4.0, 4.0);
            f[8] = ((obs.thermal[4] - obs.thermal[5]) as f32 / 1024.0).clamp(-4.0, 4.0);
            f[9] = (loc[0] - 1.85) / 2.5;
            f[10] = (loc[2] - 0.68) / 2.0;
            f[11] = loc[1] - 0.88;
            f[12] = vx;
            f[13] = vy;
            f[14] = vz;
            f[15] = sy;
            f[18] = cy;
            f[19] = if obs.touch[0] != 0 { 1.0 } else { 0.0 };
            (1, f)
        }
        MotorSubgoal::ThrowBall { cmd_vel } => {
            let vxm = dp.vel[0] as f32 / 65536.0;
            let vym = dp.vel[1] as f32 / 65536.0;
            let vzm = dp.vel[2] as f32 / 65536.0;
            let dvx = cmd_vel[0] - vxm;
            let dvy = cmd_vel[1] - vym;
            let dvz = cmd_vel[2] - vzm;
            let verr = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
            f[0] = (cmd_vel[0] / 4.0).clamp(-2.0, 2.0);
            f[1] = (cmd_vel[1] / 4.0).clamp(-2.0, 2.0);
            f[2] = (cmd_vel[2] / 4.0).clamp(-2.0, 2.0);
            f[3] = vx;
            f[4] = vy;
            f[5] = vz;
            f[6] = (dvx / 2.0).clamp(-2.5, 2.5);
            f[7] = (dvy / 2.0).clamp(-2.5, 2.5);
            f[8] = (dvz / 2.0).clamp(-2.5, 2.5);
            f[9] = (verr / 2.0).clamp(0.0, 2.5);
            f[10] = (obs.thermal[6] as f32 / 8192.0).clamp(0.0, 4.0);
            f[11] = ((obs.thermal[0] - obs.thermal[1]) as f32 / 1024.0).clamp(-4.0, 4.0);
            f[12] = ((obs.thermal[4] - obs.thermal[5]) as f32 / 1024.0).clamp(-4.0, 4.0);
            f[13] = sy;
            f[14] = if dp.holding_ball { 1.0 } else { 0.0 };
            f[15] = ((obs.echo_ring[0] as f32 / 4096.0) - 4.0) / 4.0;
            (2, f)
        }
    }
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

/// Trait abstracting fast 32 Hz closed-loop motor execution (Monolithic, Modular Rust, or Pure-WASM).
pub trait FastMotorPolicy {
    fn infer_step(
        &mut self,
        obs: &AgentObservation,
        dp: &DroneProprio,
        subgoal: MotorSubgoal,
        held_mf: &[f32; 6],
    ) -> Result<[f32; MOTOR_OUT_DIM], String>;
}

struct MonolithicRustPolicy<'a> {
    model: &'a RecurrentModel,
}

impl<'a> FastMotorPolicy for MonolithicRustPolicy<'a> {
    fn infer_step(
        &mut self,
        obs: &AgentObservation,
        dp: &DroneProprio,
        subgoal: MotorSubgoal,
        held_mf: &[f32; 6],
    ) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let obs_vec = encode_motor_obs(obs, dp, subgoal, held_mf);
        let out = self.model.forward_with_budget(&obs_vec, None, None);
        Ok([out.y[0], out.y[1], out.y[2], out.y[3], out.y[4]])
    }
}

/// Modular 3-Skill Neural Bank (`skill_type`, `skill_grab`, `skill_throw`) switched strictly by
/// slow `cortex_net`'s discrete subgoal!
#[derive(Clone)]
pub struct ModularSkillBank {
    pub skills: [RecurrentModel; 3],
}

struct ModularRustPolicy<'a> {
    bank: &'a ModularSkillBank,
}

impl<'a> FastMotorPolicy for ModularRustPolicy<'a> {
    fn infer_step(
        &mut self,
        obs: &AgentObservation,
        dp: &DroneProprio,
        subgoal: MotorSubgoal,
        held_mf: &[f32; 6],
    ) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let (sid, s_obs) = encode_skill_obs(obs, dp, subgoal, held_mf);
        let out = self.bank.skills[sid].forward_with_budget(&s_obs, None, None);
        Ok([out.y[0], out.y[1], out.y[2], out.y[3], out.y[4]])
    }
}

/// Exported Pure-WASM SIMD128 3-Skill Bank (`skill_type.wasm`, `skill_grab.wasm`, `skill_throw.wasm`)
/// for Test 8C, the PNG storyboard renderer, and the live Pure-WASM browser viewer!
pub struct ExportedSkillWasm {
    pub name: &'static str,
    pub compiled: CompileOutput,
    pub tables: Simd128PolicyTables,
    pub frozen: FrozenQuantizedWeights,
    pub compile_ms: f64,
    pub audit_ok: bool,
}

pub struct ExportedSkillBankWasm {
    pub skills: [ExportedSkillWasm; 3],
    pub cortex: RecurrentModel,
}

impl ExportedSkillBankWasm {
    pub fn from_bank(bank: &ModularSkillBank, cortex: RecurrentModel) -> Result<Self, String> {
        let names = ["skill_type", "skill_grab", "skill_throw"];
        let mut out = Vec::with_capacity(3);
        let opts = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        for i in 0..3 {
            let frozen = bank.skills[i].freeze_quantized();
            let (src, tables) = export_frozen_policy_simd128_wrela(&frozen)?;
            let tc = Instant::now();
            let fname = format!("{}.Wrela", names[i]);
            let compiled = compile_in_memory(&fname, &src, &HashMap::new(), &opts)?;
            let compile_ms = tc.elapsed().as_secs_f64() * 1000.0;
            let audit_ok = compiled.audit.as_ref().map(|a| a.is_compliant()).unwrap_or(false);
            out.push(ExportedSkillWasm {
                name: names[i],
                compiled,
                tables,
                frozen,
                compile_ms,
                audit_ok,
            });
        }
        let [s0, s1, s2]: [ExportedSkillWasm; 3] = out
            .try_into()
            .map_err(|_| "expected 3 exported skills".to_string())?;
        Ok(Self {
            skills: [s0, s1, s2],
            cortex,
        })
    }
}

/// Live Pure-WASM 3-Skill Controller executing `skill_type.wasm`, `skill_grab.wasm`, and
/// `skill_throw.wasm` in Wasmtime alongside `world3d.wasm`, cross-checking `0 LSB diff` on EVERY tick!
pub struct WasmSkillBankPolicy<'a> {
    carts: [Cartridge; 3],
    frozens: [&'a FrozenQuantizedWeights; 3],
    pub max_abs_lsb_diff: i32,
    pub total_ticks: usize,
}

impl<'a> WasmSkillBankPolicy<'a> {
    pub fn new(engine: &WrelaEngine, exported: &'a ExportedSkillBankWasm) -> Result<Self, String> {
        let mut carts = Vec::with_capacity(3);
        for s in &exported.skills {
            let mut cart = engine.load_compiled(&s.compiled, 50_000_000)?;
            s.tables.load_into_cartridge(&mut cart)?;
            carts.push(cart);
        }
        let [c0, c1, c2]: [Cartridge; 3] = carts
            .try_into()
            .map_err(|_| "expected 3 skill cartridges".to_string())?;
        Ok(Self {
            carts: [c0, c1, c2],
            frozens: [
                &exported.skills[0].frozen,
                &exported.skills[1].frozen,
                &exported.skills[2].frozen,
            ],
            max_abs_lsb_diff: 0,
            total_ticks: 0,
        })
    }
}

impl<'a> FastMotorPolicy for WasmSkillBankPolicy<'a> {
    fn infer_step(
        &mut self,
        obs: &AgentObservation,
        dp: &DroneProprio,
        subgoal: MotorSubgoal,
        held_mf: &[f32; 6],
    ) -> Result<[f32; MOTOR_OUT_DIM], String> {
        let (sid, s_obs) = encode_skill_obs(obs, dp, subgoal, held_mf);
        let obs_q16: Vec<i32> = s_obs.iter().map(|&v| f32_to_q16(v)).collect();
        let ticks = self.frozens[sid].cfg.max_ticks as i32;
        self.carts[sid].set_fuel(50_000_000)?;
        self.carts[sid].write_i32_buffer("obs_in", &obs_q16)?;
        let _ = self.carts[sid].call_i32("infer_policy", &[ticks])?;
        let wasm_out = self.carts[sid].read_i32_buffer("act_out")?;

        let (ref_out, _) = eval_frozen_q16_reference(self.frozens[sid], &obs_q16, Some(ticks as usize));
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
pub fn reactive_teacher_action(
    obs: &AgentObservation,
    dp: &DroneProprio,
    subgoal: MotorSubgoal,
    nub_override: Option<[f32; 2]>,
) -> [f32; MOTOR_OUT_DIM] {
    let vx = dp.vel[0] as f32 / 65536.0;
    let vy = dp.vel[1] as f32 / 65536.0;
    let vz = dp.vel[2] as f32 / 65536.0;

    let echo_front = obs.echo_ring[0] as f32 / 4096.0;
    let [x_est, y_est, z_est] = estimate_local_pos_m(obs);

    let mf = extract_drone_mirror_nub_features(obs);
    let (nub_ox, nub_oy) = if let Some([tx, ty]) = nub_override {
        (tx, ty)
    } else if mf[3] > 0.5 {
        ((mf[0] * 0.31).clamp(-0.32, 0.32), ((mf[1] - 1.95) * 0.34).clamp(-0.24, 0.24))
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
                let dist = (bdx_w * bdx_w + bdy_w * bdy_w + (bdz_w - 0.44).powi(2)).sqrt();
                if dist < 1.80 {
                    grab = 1.0;
                }
            } else {
                let tx = 1.85f32;
                let ty = 0.88f32;
                let tz = 0.68f32;
                ax = ((tx - x_est) * 24.0 - vx * 7.2).clamp(-28.0, 28.0);
                ay = ((ty - y_est) * 22.0 - vy * 7.2).clamp(-26.0, 26.0);
                az = ((tz - z_est) * 24.0 - vz * 7.2).clamp(-28.0, 28.0);
            }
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
/// using ONLY the strictly-local position estimate (`estimate_local_pos_q16`, ZERO global `dp.pos`!).
pub fn plan_release_vel_inner(sim: &mut InnerWrelaComputer, local_pos_q16: [i32; 3]) -> Result<[f32; 3], String> {
    let bx0 = local_pos_q16[0] as f32 / 65536.0;
    let by0 = local_pos_q16[1] as f32 / 65536.0;
    let bz0 = local_pos_q16[2] as f32 / 65536.0 + 0.45;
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
pub struct M8EpisodeSpec {
    pub ep: EpisodeConfig,
    pub init_pert: DronePerturbation,
    pub mid_bend_pert: Option<DronePerturbation>,
}

pub fn sample_m8_episode(rng: &mut Rng, ep_seed: i32, has_fire: bool, has_mid_bend: bool) -> M8EpisodeSpec {
    let gx_m = rng.uniform(-0.80, 1.50);
    let gz_m = rng.uniform(4.8, 6.2);
    let grav_m = rng.uniform(-11.0, -7.8);
    let wind_m = rng.uniform(0.05, 0.45);
    let rest = rng.uniform(0.64, 0.78);

    let bx0_m = rng.uniform(0.65, 1.15);
    let by0_m = rng.uniform(1.75, 2.05);
    let bz0_m = rng.uniform(2.70, 3.10);

    let mut obj_props = ObjectPropsConfig {
        sense_noise_q: 100,
        ..ObjectPropsConfig::default()
    };
    if has_fire {
        obj_props.fire_x_q16 = (rng.uniform(-0.18, 0.22) * 65536.0) as i32;
        obj_props.fire_z_q16 = (rng.uniform(1.90, 2.25) * 65536.0) as i32;
        obj_props.fire_power_q16 = 655_360;
        obj_props.fire_radius_q16 = 44_564;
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
        goal_radius: 49152,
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
pub struct EpisodeOutcome {
    pub burn_free: bool,
    pub compile_ok: bool,
    pub bksp_repairs: usize,
    pub ball_grabbed: bool,
    pub goal_hit: bool,
    pub err_m: f32,
}

pub fn collect_cortex_4frames(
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

pub fn encode_cortex_features(frames: &[AgentObservation]) -> Vec<f32> {
    let mut f = encode_ray_sequence(frames);
    let mf = extract_drone_mirror_nub_features(&frames[1]);
    f.extend_from_slice(&mf);
    debug_assert_eq!(f.len(), 38);
    f
}

/// Core **ZERO-CHEAT CLOSED-LOOP EXECUTION ENGINE** (`run_learned_episode`):
///   - ZERO `pd_thrusters`, ZERO hardcoded waypoints, ZERO global `dp.pos` (uses `estimate_local_pos_q16`),
///     ZERO hand-coded fire avoidance!
///   - Every tick: `motor.infer_step(&obs, &dp, subgoal, &held_mf)` -> `host.step_drone(...)`!
pub fn run_learned_episode<M: FastMotorPolicy>(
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
    // Agent-side local key-history tracker (A10 audit fix: ZERO host.read_physical_code_buf() at test time!)
    let mut tracked_keys: Vec<i32> = Vec::new();
    let mut last_press_kid: i32 = -1;

    for _step_t in 0..760 {
        if phase == 3 {
            break;
        }
        // [ENV HARNESS FAULT INJECTOR ONLY — NOT AGENT CODE]: trigger sudden bend mid-poke after key 2!
        if !bend_injected && dp.code_len >= 2 && (obs.echo_ring[8] as f32 / 4096.0) > 1.24 {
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
                let mut mismatch = false;
                for (i, &tok) in tracked_keys.iter().enumerate() {
                    if i >= target_keys.len() || tok != target_keys[i] {
                        mismatch = true;
                        break;
                    }
                }
                let kid = if mismatch {
                    17
                } else if tracked_keys.len() < target_keys.len() {
                    target_keys[tracked_keys.len()]
                } else {
                    19
                };
                last_press_kid = kid;
                MotorSubgoal::PressKey {
                    target_kid: kid,
                    retract: retract_ticks > 0,
                }
            }
            1 => MotorSubgoal::GrabBall,
            _ => MotorSubgoal::ThrowBall { cmd_vel: planned_v },
        };

        let raw_out = motor.infer_step(&obs, &dp, subgoal, &held_mf)?;
        let act = decode_motor_action(&raw_out);

        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, act)?;

        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            if next_dp.code_len < prev_len {
                tracked_keys.pop();
            } else if next_dp.code_len > prev_len {
                // Infer registered key strictly from honest key-click proprioception (`last_typed_kid`)
                let k = if next_dp.last_typed_kid >= 0 {
                    next_dp.last_typed_kid
                } else {
                    last_press_kid
                };
                tracked_keys.push(k);
            }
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
                    // [M8-1 FIX] Strictly local echolocation + eye-floor position (ZERO global next_dp.pos!)
                    let local_pos = estimate_local_pos_q16(&next_obs);
                    planned_v = plan_release_vel_inner(sim, local_pos)?;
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
///   - Perceives stylus bend ONLY once at `t=0` (fails Test 8B mid-episode bend!)
///   - Straight-line PD transit without live thermal steering (burns on Test 8A fire!)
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

    for _ in 0..760 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (obs.echo_ring[8] as f32 / 4096.0) > 1.24 {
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
        no_therm_obs.thermal = [0; 8];
        let act = if matches!(subgoal, MotorSubgoal::GrabBall) {
            let [px, py, pz] = estimate_local_pos_m(&obs);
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

    for _ in 0..760 {
        if phase == 3 {
            break;
        }
        if !bend_injected && dp.code_len >= 2 && (obs.echo_ring[8] as f32 / 4096.0) > 1.24 {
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

/// Stratified DAgger dataset keeping balanced representation across all 4 regimes
/// for monolithic `motor_net` AND separate per-skill datasets for the Modular 3-Skill Bank!
#[derive(Clone, Default)]
struct DualDaggerBuffer {
    // Monolithic 32-dim buckets: 0=PressKey(vis=0), 1=PressKey(vis=1), 2=GrabBall, 3=ThrowBall
    mono_x: [Vec<Vec<f32>>; 4],
    mono_y: [Vec<Vec<f32>>; 4],
    // Modular 16-dim per-skill buffers: 0=skill_type, 1=skill_grab, 2=skill_throw
    skill_x: [Vec<Vec<f32>>; 3],
    skill_y: [Vec<Vec<f32>>; 3],
}

impl DualDaggerBuffer {
    fn push_vec(
        bx: &mut Vec<Vec<f32>>,
        by: &mut Vec<Vec<f32>>,
        obs: Vec<f32>,
        act: Vec<f32>,
        cap: usize,
        rng: &mut Rng,
    ) {
        if bx.len() < cap {
            bx.push(obs);
            by.push(act);
        } else {
            let keep_anchor = (cap * 2) / 5;
            let idx = keep_anchor + (rng.next_u64() as usize) % (cap - keep_anchor);
            bx[idx] = obs;
            by[idx] = act;
        }
    }

    fn push_mono(&mut self, bucket: usize, obs: Vec<f32>, act: Vec<f32>, cap: usize, rng: &mut Rng) {
        Self::push_vec(&mut self.mono_x[bucket], &mut self.mono_y[bucket], obs, act, cap, rng);
    }

    fn push_skill(&mut self, sid: usize, obs: Vec<f32>, act: Vec<f32>, cap: usize, rng: &mut Rng) {
        Self::push_vec(&mut self.skill_x[sid], &mut self.skill_y[sid], obs, act, cap, rng);
    }

    fn flatten_mono(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let total: usize = self.mono_x.iter().map(|v| v.len()).sum();
        let mut ox = Vec::with_capacity(total);
        let mut oy = Vec::with_capacity(total);
        for b in 0..4 {
            ox.extend(self.mono_x[b].iter().cloned());
            oy.extend(self.mono_y[b].iter().cloned());
        }
        (ox, oy)
    }
}

/// Collect one DAgger on-policy rollout (supports expert, monolithic, OR modular 3-skill execution!).
fn collect_dagger_rollout(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    cortex: &RecurrentModel,
    mono_opt: Option<&RecurrentModel>,
    bank_opt: Option<&ModularSkillBank>,
    beta: f32,
    spec: M8EpisodeSpec,
    start_at_grab: bool,
    rng: &mut Rng,
    buf: &mut DualDaggerBuffer,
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
        if !bend_injected && dp.code_len >= 2 && (obs.echo_ring[8] as f32 / 4096.0) > 1.24 {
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
        let mono_obs = encode_motor_obs(&obs, &dp, subgoal, &held_mf);
        let (sid, skill_obs) = encode_skill_obs(&obs, &dp, subgoal, &held_mf);
        let exp_act = reactive_teacher_action(&obs, &dp, subgoal, Some(true_nub));

        let (bucket, mcap, keep) = match phase {
            0 if mono_obs[0] < 0.5 => (0usize, 500usize, true),
            0 => (1usize, 1300usize, (t % 2 == 0) || retract_ticks > 0),
            1 => (2usize, 1000usize, obs.thermal[6] > 1800 || (t % 2 == 0)),
            _ => (3usize, 500usize, true),
        };
        if keep {
            buf.push_mono(bucket, mono_obs.clone(), exp_act.to_vec(), mcap, rng);
            let scap = match sid {
                0 => 1800,
                1 => 1400,
                _ => 900,
            };
            buf.push_skill(sid, skill_obs.clone(), exp_act.to_vec(), scap, rng);
        }

        let mut exec_arr = if rng.uniform(0.0, 1.0) < beta {
            exp_act
        } else if let Some(b) = bank_opt {
            let o = b.skills[sid].forward_with_budget(&skill_obs, None, None);
            [o.y[0], o.y[1], o.y[2], o.y[3], o.y[4]]
        } else if let Some(m) = mono_opt {
            let o = m.forward_with_budget(&mono_obs, None, None);
            [o.y[0], o.y[1], o.y[2], o.y[3], o.y[4]]
        } else {
            exp_act
        };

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

fn eval_motor_mse(m: &RecurrentModel, xs: &[Vec<f32>], ys: &[Vec<f32>]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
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
}

fn fit_with_best_checkpoint(
    model: &mut RecurrentModel,
    xs: &[Vec<f32>],
    ys: &[Vec<f32>],
    chunks: usize,
    epochs_per_chunk: usize,
    base_lr: f32,
    seed: u64,
) {
    if xs.is_empty() {
        return;
    }
    let mut cand = model.clone();
    let mut best = model.clone();
    let mut best_mse = eval_motor_mse(&best, xs, ys);
    for c in 0..chunks {
        let c_lr = base_lr * (1.0 - 0.16 * c as f32).max(0.15);
        train_supervised(&mut cand, xs, ys, epochs_per_chunk, 32, c_lr, seed + c as u64 * 17);
        let m = eval_motor_mse(&cand, xs, ys);
        if m < best_mse {
            best_mse = m;
            best = cand.clone();
        }
    }
    *model = best;
}

/// Train monolithic `H=96` `motor_net` via 3-iteration stratified DAgger (retained for honest comparison).
fn train_monolithic_dagger(
    engine: &WrelaEngine,
    cortex: &RecurrentModel,
    qmode: QuantMode,
    use_vecsd: bool,
    seed: u64,
    base_buf: &DualDaggerBuffer,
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
    let lr = match qmode {
        QuantMode::Fp32 => 0.005,
        QuantMode::Ternary => 0.005,
        QuantMode::WF4 => 0.0055,
    };
    let (ax0, ay0) = buf.flatten_mono();
    train_supervised(&mut motor, &ax0, &ay0, 50, 32, lr, seed + 8811);
    fit_with_best_checkpoint(&mut motor, &ax0, &ay0, 2, 10, lr * 0.4, seed + 8821);

    let mut host = World3DHost::new(engine, CurtainMode::On)?;
    let mut rng = Rng::new(seed * 7919 + 42);
    for (it, &(beta, lr_mult)) in [(0.45f32, 0.32f32), (0.10f32, 0.16f32)].iter().enumerate() {
        for ep_i in 0..6 {
            let spec = sample_m8_episode(
                &mut rng,
                84_000 + (seed as i32) * 100 + (it as i32) * 20 + ep_i as i32,
                (ep_i % 2) == 0,
                (ep_i % 3) == 1,
            );
            collect_dagger_rollout(
                engine,
                &mut host,
                cortex,
                Some(&motor),
                None,
                beta,
                spec,
                ep_i >= 4,
                &mut rng,
                &mut buf,
            )?;
        }
        let (ax, ay) = buf.flatten_mono();
        fit_with_best_checkpoint(&mut motor, &ax, &ay, 3, 10, lr * lr_mult, seed + 8850 + it as u64 * 97);
    }
    Ok(motor)
}

/// Train the **Modular 3-Skill Closed-Loop Bank (`H=128`, 3 specialized SIMD128 skills)**
/// via 3-iteration on-policy DAgger + cosine LR decay + STE best-checkpoint tracking!
fn train_modular_skill_bank_dagger(
    engine: &WrelaEngine,
    cortex: &RecurrentModel,
    qmode: QuantMode,
    use_vecsd: bool,
    seed: u64,
    base_buf: &DualDaggerBuffer,
) -> Result<ModularSkillBank, String> {
    let make_cfg = || ModelConfig {
        in_dim: SKILL_IN_DIM,
        hidden_dim: SKILL_HIDDEN_DIM,
        out_dim: MOTOR_OUT_DIM,
        max_ticks: 3,
        min_ticks: 3,
        quant_mode: qmode,
        use_vecsd,
        adaptive_ticks: false,
        stop_delta_thresh: 0.0,
    };
    let mut bank = ModularSkillBank {
        skills: [
            RecurrentModel::new(make_cfg(), seed + 9101),
            RecurrentModel::new(make_cfg(), seed + 9201),
            RecurrentModel::new(make_cfg(), seed + 9301),
        ],
    };
    let mut buf = base_buf.clone();
    let lr = match qmode {
        QuantMode::Fp32 => 0.0055,
        QuantMode::Ternary => 0.006,
        QuantMode::WF4 => 0.0065,
    };

    // Iteration 0: Seed each specialized 16-dim skill on its dedicated clean regime
    for sid in 0..3 {
        train_supervised(
            &mut bank.skills[sid],
            &buf.skill_x[sid],
            &buf.skill_y[sid],
            52,
            32,
            lr,
            seed + 9400 + sid as u64 * 37,
        );
        fit_with_best_checkpoint(
            &mut bank.skills[sid],
            &buf.skill_x[sid],
            &buf.skill_y[sid],
            2,
            10,
            lr * 0.35,
            seed + 9500 + sid as u64 * 37,
        );
    }

    // Iterations 1 & 2: True On-Policy Closed-Loop DAgger Aggregation with the live 3-Skill Bank!
    let mut host = World3DHost::new(engine, CurtainMode::On)?;
    let mut rng = Rng::new(seed * 6133 + 109);
    for (it, &(beta, lr_mult)) in [(0.40f32, 0.30f32), (0.05f32, 0.16f32)].iter().enumerate() {
        for ep_i in 0..8 {
            let spec = sample_m8_episode(
                &mut rng,
                86_000 + (seed as i32) * 100 + (it as i32) * 20 + ep_i as i32,
                (ep_i % 2) == 0,
                (ep_i % 3) == 1,
            );
            collect_dagger_rollout(
                engine,
                &mut host,
                cortex,
                None,
                Some(&bank),
                beta,
                spec,
                ep_i >= 5,
                &mut rng,
                &mut buf,
            )?;
        }
        for sid in 0..3 {
            fit_with_best_checkpoint(
                &mut bank.skills[sid],
                &buf.skill_x[sid],
                &buf.skill_y[sid],
                3,
                10,
                lr * lr_mult,
                seed + 9600 + it as u64 * 131 + sid as u64 * 19,
            );
        }
    }

    Ok(bank)
}

/// Shared helper to train `cortex_net` + base DAgger buffer + Modular Ternary 3-Skill Pure-WASM Bank
/// (reused by both `run_milestone8_benchmark` and the Part 3 PNG Storyboard / Browser Viewer generator!).
pub fn train_and_export_ternary_skill_bank(
    engine: &WrelaEngine,
    seed: u64,
) -> Result<ExportedSkillBankWasm, String> {
    let mut host = World3DHost::new(engine, CurtainMode::On)?;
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
    let ccfg = ModelConfig {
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
    let mut cortex = RecurrentModel::new(ccfg, seed + 8101);
    train_supervised(&mut cortex, &cx_tr, &cy_tr, 70, 16, 0.006, seed + 8101);

    let mut drng = Rng::new(82_201);
    let mut base_buf = DualDaggerBuffer::default();
    for i in 0..22 {
        let spec = sample_m8_episode(&mut drng, 82_200 + i as i32, (i % 2) == 0, (i % 3) == 1);
        collect_dagger_rollout(
            engine,
            &mut host,
            &cortex,
            None,
            None,
            1.0,
            spec,
            i >= 13,
            &mut drng,
            &mut base_buf,
        )?;
    }

    let bank = train_modular_skill_bank_dagger(engine, &cortex, QuantMode::Ternary, true, seed, &base_buf)?;
    ExportedSkillBankWasm::from_bank(&bank, cortex)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Test8ARow {
    pub controller: String,
    pub burn_free_pct: f32,
    /// [M8-2 FIX] Burn-free GIVEN `compile_ok` (episodes that actually left keypad to cross fire!)
    pub transit_burn_free_pct: Option<f32>,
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
    pub skill_wasm_bytes: [usize; 3],
    pub skill_table_bytes: [usize; 3],
    pub total_compile_ms: f64,
    pub all_audit_0fp_0div_0imp: bool,
    pub max_abs_lsb_diff: i32,
    pub wasm_ticks_checked: usize,
    pub wasm_episodes_compiled: usize,
    pub wasm_episodes_burn_free: usize,
    pub wasm_episodes_grabbed: usize,
    pub wasm_episodes_hit: usize,
    pub wasm_episodes_total: usize,
    pub full_loop_ticks_per_sec: f64,
    pub skill_wasm_ticks_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone8Report {
    pub seeds: Vec<u64>,
    pub test8a: Vec<Test8ARow>,
    pub test8b: Vec<Test8BRow>,
    pub test8c: Test8CReport,
}

/// Run the full Milestone 8 Benchmark (Baselines + Monolithic H=96 + Modular 3-Skill Bank H=128 + Pure-WASM Test 8C)!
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

    // 2. Collect stratified base DAgger Iteration-0 trajectories (feeding BOTH monolithic & modular!)
    let mut drng = Rng::new(82_201);
    let mut base_buf = DualDaggerBuffer::default();
    for i in 0..22 {
        let spec = sample_m8_episode(&mut drng, 82_200 + i as i32, (i % 2) == 0, (i % 3) == 1);
        collect_dagger_rollout(
            engine,
            &mut host,
            &cortex_models[0],
            None,
            None,
            1.0,
            spec,
            i >= 13,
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

    let mut test8a = Vec::new();
    let mut test8b = Vec::new();

    let push_pair = |name: &str,
                     a_res: &[EpisodeOutcome],
                     b_res: &[EpisodeOutcome],
                     t8a: &mut Vec<Test8ARow>,
                     t8b: &mut Vec<Test8BRow>| {
        let tot = a_res.len().max(1) as f32;
        let a_bf = a_res.iter().filter(|r| r.burn_free).count();
        let a_ok = a_res.iter().filter(|r| r.compile_ok).count();
        let a_tbf = a_res.iter().filter(|r| r.compile_ok && r.burn_free).count();
        let a_gr = a_res.iter().filter(|r| r.ball_grabbed).count();
        let a_hit = a_res.iter().filter(|r| r.goal_hit).count();
        let a_err: f32 = a_res.iter().map(|r| r.err_m).sum();
        t8a.push(Test8ARow {
            controller: name.to_string(),
            burn_free_pct: 100.0 * a_bf as f32 / tot,
            transit_burn_free_pct: if a_ok > 0 {
                Some(100.0 * a_tbf as f32 / a_ok as f32)
            } else {
                None
            },
            compile_ok_pct: 100.0 * a_ok as f32 / tot,
            ball_grab_pct: 100.0 * a_gr as f32 / tot,
            goal_hit_pct: 100.0 * a_hit as f32 / tot,
            mean_err_m: a_err / tot,
        });

        let tot_b = b_res.len().max(1) as f32;
        let b_ok = b_res.iter().filter(|r| r.compile_ok).count();
        let b_bk: usize = b_res.iter().map(|r| r.bksp_repairs).sum();
        let b_gr = b_res.iter().filter(|r| r.ball_grabbed).count();
        let b_hit = b_res.iter().filter(|r| r.goal_hit).count();
        let b_err: f32 = b_res.iter().map(|r| r.err_m).sum();
        t8b.push(Test8BRow {
            controller: name.to_string(),
            compile_ok_pct: 100.0 * b_ok as f32 / tot_b,
            avg_bksp_repairs: b_bk as f32 / tot_b,
            ball_grab_pct: 100.0 * b_gr as f32 / tot_b,
            goal_hit_pct: 100.0 * b_hit as f32 / tot_b,
            mean_err_m: b_err / tot_b,
        });
    };

    // Baseline 1: Classical PD Upper Bound
    {
        let mut a_res = Vec::new();
        let mut b_res = Vec::new();
        for si in 0..seeds.len() {
            for &spec in &test8a_eps {
                a_res.push(run_teacher_upper_bound(engine, &mut host, &cortex_models[si], spec)?);
            }
            for &spec in &test8b_eps {
                b_res.push(run_teacher_upper_bound(engine, &mut host, &cortex_models[si], spec)?);
            }
        }
        push_pair("Classical PD Upper Bound (Hand-Coded)", &a_res, &b_res, &mut test8a, &mut test8b);
    }

    // Baseline 2: 1-Shot Open-Loop Control (Milestone 5 style)
    {
        let mut a_res = Vec::new();
        let mut b_res = Vec::new();
        for si in 0..seeds.len() {
            for &spec in &test8a_eps {
                a_res.push(run_open_loop_baseline(engine, &mut host, &cortex_models[si], spec)?);
            }
            for &spec in &test8b_eps {
                b_res.push(run_open_loop_baseline(engine, &mut host, &cortex_models[si], spec)?);
            }
        }
        push_pair("1-Shot Open-Loop Control (Milestone 5 Style)", &a_res, &b_res, &mut test8a, &mut test8b);
    }

    // Monolithic H=96 Reference (FP32 & Ternary — honest baseline showing multi-regime interference)
    for (mname, qmode, use_vecsd) in [
        ("Monolithic Closed-Loop FP32 (H=96, DAgger)", QuantMode::Fp32, false),
        ("Monolithic Closed-Loop Ternary (1.58 b/e, H=96)", QuantMode::Ternary, true),
    ] {
        let motors: Vec<RecurrentModel> = seeds
            .par_iter()
            .enumerate()
            .map(|(si, &seed)| {
                let le = WrelaEngine::new().expect("engine");
                train_monolithic_dagger(&le, &cortex_models[si], qmode, use_vecsd, seed, &base_buf)
                    .expect("mono dagger")
            })
            .collect();
        let mut a_res = Vec::new();
        let mut b_res = Vec::new();
        for (si, motor) in motors.iter().enumerate() {
            let mut pol = MonolithicRustPolicy { model: motor };
            for &spec in &test8a_eps {
                a_res.push(run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?);
            }
            for &spec in &test8b_eps {
                b_res.push(run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?);
            }
        }
        push_pair(mname, &a_res, &b_res, &mut test8a, &mut test8b);
    }

    // Modular 3-Skill Closed-Loop Bank (H=128) across FP32, Ternary (1.58 b/e + VecSD), and W(F4) (0.6875 b/e + VecSD)!
    let mut saved_ternary_bank: Option<ModularSkillBank> = None;
    for (mname, qmode, use_vecsd) in [
        ("Modular 3-Skill FP32 (H=128, DAgger)", QuantMode::Fp32, false),
        ("Modular 3-Skill Ternary (1.58 b/e + VecSD, H=128)", QuantMode::Ternary, true),
        ("Modular 3-Skill W(F4) (0.6875 b/e + VecSD, H=128)", QuantMode::WF4, true),
    ] {
        let banks: Vec<ModularSkillBank> = seeds
            .par_iter()
            .enumerate()
            .map(|(si, &seed)| {
                let le = WrelaEngine::new().expect("engine");
                train_modular_skill_bank_dagger(&le, &cortex_models[si], qmode, use_vecsd, seed, &base_buf)
                    .expect("modular dagger")
            })
            .collect();
        let mut a_res = Vec::new();
        let mut b_res = Vec::new();
        for (si, bank) in banks.iter().enumerate() {
            let mut pol = ModularRustPolicy { bank };
            for &spec in &test8a_eps {
                a_res.push(run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?);
            }
            for &spec in &test8b_eps {
                b_res.push(run_learned_episode(engine, &mut host, &cortex_models[si], &mut pol, spec)?);
            }
        }
        push_pair(mname, &a_res, &b_res, &mut test8a, &mut test8b);
        if qmode == QuantMode::Ternary {
            saved_ternary_bank = Some(banks[0].clone());
        }
    }

    // ===================== TEST 8C: FULL PURE-WASM 3-SKILL CLOSED-LOOP STACK =====================
    let tern_bank = saved_ternary_bank.expect("modular ternary bank trained");
    let exported = ExportedSkillBankWasm::from_bank(&tern_bank, cortex_models[0].clone())?;
    let mut wasm_pol = WasmSkillBankPolicy::new(engine, &exported)?;

    let mut wasm_comp = 0usize;
    let mut wasm_bf = 0usize;
    let mut wasm_grab = 0usize;
    let mut wasm_hit = 0usize;
    let n_wasm_eps = test8a_eps.len(); // Run all 12 held-out Test 8A episodes in Pure WASM!

    let t_loop = Instant::now();
    for &spec in test8a_eps.iter().take(n_wasm_eps) {
        let r = run_learned_episode(engine, &mut host, &cortex_models[0], &mut wasm_pol, spec)?;
        if r.compile_ok { wasm_comp += 1; }
        if r.burn_free { wasm_bf += 1; }
        if r.ball_grabbed { wasm_grab += 1; }
        if r.goal_hit { wasm_hit += 1; }
    }
    let loop_secs = t_loop.elapsed().as_secs_f64().max(1e-6);

    // Pure 1-core throughput benchmark on exported `skill_type.wasm` (without Rust ref-check overhead!)
    let mut bench_cart = engine.load_compiled(&exported.skills[0].compiled, 50_000_000)?;
    exported.skills[0].tables.load_into_cartridge(&mut bench_cart)?;
    let zero_obs = vec![0i32; SKILL_IN_DIM];
    let n_bench_inf = 2_000usize;
    let t_inf = Instant::now();
    for _ in 0..n_bench_inf {
        bench_cart.set_fuel(50_000_000)?;
        bench_cart.write_i32_buffer("obs_in", &zero_obs)?;
        let _ = bench_cart.call_i32("infer_policy", &[3])?;
        let _ = bench_cart.read_i32_buffer("act_out")?;
    }
    let skill_wasm_tps = n_bench_inf as f64 / t_inf.elapsed().as_secs_f64().max(1e-9);
    let full_loop_tps = wasm_pol.total_ticks as f64 / loop_secs;

    Ok(Milestone8Report {
        seeds: seeds.to_vec(),
        test8a,
        test8b,
        test8c: Test8CReport {
            skill_wasm_bytes: [
                exported.skills[0].compiled.wasm_bytes.len(),
                exported.skills[1].compiled.wasm_bytes.len(),
                exported.skills[2].compiled.wasm_bytes.len(),
            ],
            skill_table_bytes: [
                exported.skills[0].tables.total_table_bytes(),
                exported.skills[1].tables.total_table_bytes(),
                exported.skills[2].tables.total_table_bytes(),
            ],
            total_compile_ms: exported.skills.iter().map(|s| s.compile_ms).sum(),
            all_audit_0fp_0div_0imp: exported.skills.iter().all(|s| s.audit_ok),
            max_abs_lsb_diff: wasm_pol.max_abs_lsb_diff,
            wasm_ticks_checked: wasm_pol.total_ticks,
            wasm_episodes_compiled: wasm_comp,
            wasm_episodes_burn_free: wasm_bf,
            wasm_episodes_grabbed: wasm_grab,
            wasm_episodes_hit: wasm_hit,
            wasm_episodes_total: n_wasm_eps,
            full_loop_ticks_per_sec: full_loop_tps,
            skill_wasm_ticks_per_sec: skill_wasm_tps,
        },
    })
}
