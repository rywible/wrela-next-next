//! Embodied 3D Physics Room Host, Nested In-Process `.Wrela` Inner Computer,
//! Read-Only Curtain Meta-Telemetry, and Self-Perturbation Suite.
//!
//! Enforces AGENTS.md Rule 1 (zero oracle leaks): `AgentObservation` exposes ONLY
//! rendered 16x12 raycast eye channels + honest proprioception (and, when Curtain
//! is enabled, causal read-only outer-host telemetry).

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use wrelac::{CompileOptions, OptLevel};

use crate::{Cartridge, WrelaEngine};

pub const EYE_W: usize = 16;
pub const EYE_H: usize = 12;
pub const EYE_RAYS: usize = EYE_W * EYE_H;

pub const FOVEA_W: usize = 48;
pub const FOVEA_H: usize = 32;
pub const FOVEA_RAYS: usize = FOVEA_W * FOVEA_H;

pub const FMCW_AZ: usize = 32;
pub const FMCW_EL: usize = 4;
pub const FMCW_RAYS: usize = FMCW_AZ * FMCW_EL;

/// Embedded `std/math.Wrela` source for zero-I/O in-memory compilation of nested inner sims.
pub const STD_MATH_WRELA: &str = include_str!("../../../std/math.Wrela");
/// Embedded `worlds/world3d.Wrela` source for fast self-contained outer world instantiation.
pub const WORLD3D_WRELA: &str = include_str!("../../../worlds/world3d.Wrela");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurtainMode {
    /// No outer-host meta-telemetry visible to the agent.
    Off,
    /// Live causal read-only mapping of outer mirror camera, state slice, fuel, and sim residual.
    On,
    /// Distribution-matched but causally unrelated/permuted telemetry (ablation control).
    Scrambled,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct NoiseConfig {
    /// Deterministic episode seed for counter-based `fmix32` jitter.
    pub ep_seed: i32,
    /// Zero-mean ray depth (Q12) & shade jitter amplitude (`0` = noiseless).
    pub sensor_noise_q: i32,
    /// Zero-mean per-tick wind gust amplitude in Q16 m/s^2 (`0` = steady wind).
    pub wind_gust_q: i32,
    /// Zero-mean per-tick eye camera yaw jitter in BAM (`0` = steady camera).
    pub cam_jitter_bam: i32,
}

/// Discrete structural physics equations supported by both `world3d.Wrela`
/// and the composable nested inner `.Wrela` simulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicsLaw {
    /// Law 0: standard uniform wind + linear drag.
    LinearDrag = 0,
    /// Law 1: nonlinear aerodynamic velocity-squared drag (`-k_quad * v * |v|`).
    QuadraticDrag = 1,
    /// Law 2: localized mid-room central attractor at `(attractor_x, 3.5m)` with spring strength `k_attr`.
    CentralAttractor = 2,
    /// Law 3: piecewise spatial lateral wind-shear wall flipping sign at `z = 2.6m`.
    WindShearWall = 3,
}

impl Default for PhysicsLaw {
    fn default() -> Self {
        PhysicsLaw::LinearDrag
    }
}

impl PhysicsLaw {
    pub fn id(self) -> i32 {
        self as i32
    }

    pub fn from_id(id: usize) -> Self {
        match id {
            1 => PhysicsLaw::QuadraticDrag,
            2 => PhysicsLaw::CentralAttractor,
            3 => PhysicsLaw::WindShearWall,
            _ => PhysicsLaw::LinearDrag,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PhysicsLaw::LinearDrag => "LinearDrag",
            PhysicsLaw::QuadraticDrag => "QuadraticDrag",
            PhysicsLaw::CentralAttractor => "CentralAttractor",
            PhysicsLaw::WindShearWall => "WindShearWall",
        }
    }
}

/// Independent per-sense runtime mute/scramble switch (Milestone 6 & 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SenseSwitch {
    On,
    Off,
    Scrambled,
}

impl Default for SenseSwitch {
    fn default() -> Self {
        SenseSwitch::On
    }
}

/// Independent sensory-bus switches for causal ablation (`On` vs `Off` vs `Scrambled`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SensoryBusConfig {
    pub touch: SenseSwitch,
    pub taste: SenseSwitch,
    pub thermal: SenseSwitch,
    pub audio: SenseSwitch,
    pub smell: SenseSwitch,
    pub field: SenseSwitch,
    pub echo: SenseSwitch,
    pub ir: SenseSwitch,
    pub compute: SenseSwitch,
}

/// Hidden chemical class of visually identical balls (strictly detectable ONLY via physical nub contact!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChemClass {
    SweetSafe = 0,
    SourHazard = 1,
    BitterHazard = 2,
    SlickOil = 3,
}

impl Default for ChemClass {
    fn default() -> Self {
        ChemClass::SweetSafe
    }
}

impl ChemClass {
    pub fn id(self) -> i32 {
        self as i32
    }

    pub fn is_hazard(self) -> bool {
        matches!(self, ChemClass::SourHazard | ChemClass::BitterHazard)
    }
}

/// Hidden physical/chemical object properties & physical fire source (Milestone 6 Phase A).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ObjectPropsConfig {
    /// Ball mass in Q16 (`65536 = 1.0x`; e.g., `32768 = 0.5x`, `131072 = 2.0x`).
    pub ball_mass_q16: i32,
    pub ball_chem: ChemClass,
    pub fire_x_q16: i32,
    pub fire_z_q16: i32,
    /// Thermal power `Q` in Q16 (`0` = no fire).
    pub fire_power_q16: i32,
    /// Burn hazard radius around fire center in Q16 (`55706 = 0.85m`).
    pub fire_radius_q16: i32,
    /// Vertical convection updraft acceleration inside plume in Q16 m/s^2 (e.g. `917504 = +14 m/s^2`).
    pub fire_updraft_q16: i32,
    /// Counter-based `fmix32` jitter amplitude on non-visual senses (Q12).
    pub sense_noise_q: i32,
    /// Milestone 7 Phase B: wind-advected odor source + optical smoke/darkness flag
    pub odor_x_q16: i32,
    pub odor_z_q16: i32,
    pub odor_strength_q16: i32,
    pub odor_kind: i32,
    /// When `true`, blinds passive optical rays (`eye_mat/shade/depth = 0`) while `echo_ring` & `eye_ir` stay physical!
    pub smoke_blind: bool,
    /// Compute deadline / fuel budget for digital Compute Proprioception sense (`0` = default 5M).
    pub compute_rollout_budget: i32,
    /// Optional initial drone Z coordinate in Q16 (`0` = default `0.60 m`).
    pub drone_start_z_q16: i32,
    /// Optional initial drone X coordinate in Q16 (`0` = default `0.00 m`).
    pub drone_start_x_q16: i32,
    /// Optional initial drone Y coordinate in Q16 (`0` = default `1.50 m`).
    pub drone_start_y_q16: i32,
    /// Milestone 10: Enable crisp 48x16 readable 3D computer monitor bitmap (`monitor_fb[32]`).
    pub monitor_bitmap_en: bool,
    /// Milestone 10: Enable separate physical 16x16 Wall Whiteboard (`[1.0,2.0]x[1.0,2.0]x[3.0,3.16]`).
    pub whiteboard_en: bool,
    /// Milestone 10: Monitor foreground material (`0` = bright green `mat=14`, `1` = amber/red `mat=15`).
    pub monitor_fg_err: bool,
}

impl Default for ObjectPropsConfig {
    fn default() -> Self {
        Self {
            ball_mass_q16: 65536,
            ball_chem: ChemClass::SweetSafe,
            fire_x_q16: 0,
            fire_z_q16: 0,
            fire_power_q16: 0,
            fire_radius_q16: 55706,
            fire_updraft_q16: 0,
            sense_noise_q: 0,
            odor_x_q16: 0,
            odor_z_q16: 0,
            odor_strength_q16: 0,
            odor_kind: 0,
            smoke_blind: false,
            compute_rollout_budget: 72,
            drone_start_z_q16: 0,
            drone_start_x_q16: 0,
            drone_start_y_q16: 0,
            monitor_bitmap_en: false,
            whiteboard_en: false,
            monitor_fg_err: false,
        }
    }
}

/// Pure-Rust 5x7 ASCII bitmap font rasterizer for the 48x16 1-bit 3D computer monitor (`monitor_fb[32]`).
/// Renders up to 2 lines of 8 characters (`8 x 6 = 48` px wide, rows `0..7` and `9..16`) cleanly
/// with 1px inter-character spacing and 2px line gap.
pub fn render_monitor_text(line0: &str, line1: &str) -> [i32; 32] {
    let mut fb = [0u32; 32];
    let draw_line = |fb: &mut [u32; 32], text: &str, y_off: usize| {
        let trimmed: Vec<char> = text.chars().take(8).collect();
        let total_w = trimmed.len().saturating_mul(6).saturating_sub(1);
        let x_start = (48usize.saturating_sub(total_w)) / 2;
        for (ci, &ch) in trimmed.iter().enumerate() {
            let g = monitor_glyph_5x7(ch.to_ascii_uppercase());
            let gx0 = x_start + ci * 6;
            for (ry, &bits) in g.iter().enumerate() {
                let y = y_off + ry;
                if y >= 16 {
                    continue;
                }
                for rx in 0..5 {
                    if (bits & (1 << (4 - rx))) != 0 {
                        let x = gx0 + rx;
                        if x < 48 {
                            let widx = y * 2 + (x >> 5);
                            let bit = 31 - (x & 31);
                            fb[widx] |= 1u32 << bit;
                        }
                    }
                }
            }
        }
    };
    draw_line(&mut fb, line0, 0);
    draw_line(&mut fb, line1, 9);
    let mut out = [0i32; 32];
    for i in 0..32 {
        out[i] = fb[i] as i32;
    }
    out
}

fn monitor_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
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
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x1C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        _ => [0x00; 7],
    }
}

/// Milestone 9 Unified Causal Optics + Physical Wall Mirror + Steerable Fovea configuration.
/// Default is all zeros so M1–M8 episodes remain 100% bit-exact backwards-compatible.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct OpticsConfig {
    /// `0` = off, `1` = physical 1-bounce specular wall mirror (`mat=12` bezel + real reflection),
    /// `2` = matte 0-bounce non-reflective panel (`mat=12`, ablation control).
    pub mirror_mode: i32,
    /// `0` = Z-plane (`z = mirror_plane_q16`), `1` = X-plane (`x = mirror_plane_q16`).
    pub mirror_axis: i32,
    pub mirror_plane_q16: i32,
    pub mirror_u0_q16: i32,
    pub mirror_u1_q16: i32,
    pub mirror_y0_q16: i32,
    pub mirror_y1_q16: i32,
    /// `0` = legacy M1-M8 full ambient, `1` = custom `ambient_q8` (`0` = pitch dark lit ONLY by fire).
    pub ambient_mode: i32,
    pub ambient_q8: i32,
    /// `0` = off, `1` = cast deterministic integer hard-shadow rays toward unified fire emitter.
    pub shadows_enabled: i32,
    /// Steerable 48x32 fovea yaw offset in BAM (65536 = 360 deg).
    pub fovea_yaw_off_bam: i32,
    /// Steerable 48x32 fovea pitch offset in BAM.
    pub fovea_pitch_off_bam: i32,
}

impl OpticsConfig {
    pub fn to_i32_array(&self) -> [i32; 12] {
        [
            self.mirror_mode,
            self.mirror_axis,
            self.mirror_plane_q16,
            self.mirror_u0_q16,
            self.mirror_u1_q16,
            self.mirror_y0_q16,
            self.mirror_y1_q16,
            self.ambient_mode,
            self.ambient_q8,
            self.shadows_enabled,
            self.fovea_yaw_off_bam,
            self.fovea_pitch_off_bam,
        ]
    }
}

/// Steerable 48x32 high-res fovea frame rendered by `world3d.wasm::render_fovea()`.
#[derive(Debug, Clone)]
pub struct FoveaFrame {
    pub depth: Vec<i32>,
    pub mat: Vec<i32>,
    pub shade: Vec<i32>,
}

/// 128-ray 360-degree Range+Doppler Lidar frame (`32 azimuth x 4 elevation = 128 rays`) rendered by `world3d.wasm::render_fmcw_360()`.
#[derive(Debug, Clone)]
pub struct Lidar360Frame {
    pub depth: Vec<i32>,
    pub doppler: Vec<i32>,
    pub mat_norm: Vec<i32>,
    pub shade_ir: Vec<i32>,
}

/// Backward-compatible alias for `Lidar360Frame` (128-ray 360-degree Range+Doppler Lidar).
pub type FmcwFrame = Lidar360Frame;

impl Lidar360Frame {
    #[inline]
    pub fn unpack_mat(mn: i32) -> i32 {
        mn & 0xFF
    }

    #[inline]
    pub fn unpack_normal(mn: i32) -> [f32; 3] {
        let nx = (((mn >> 8) & 0xFF) as f32 - 128.0) / 128.0;
        let ny = (((mn >> 16) & 0xFF) as f32 - 128.0) / 128.0;
        let nz = (((mn >> 24) & 0xFF) as f32 - 128.0) / 128.0;
        [nx, ny, nz]
    }

    #[inline]
    pub fn unpack_shade(si: i32) -> i32 {
        si & 0xFFFF
    }

    #[inline]
    pub fn unpack_ir(si: i32) -> i32 {
        ((si as u32) >> 16) as i32
    }
}

/// Milestone 11 extra dynamic ball descriptor (up to 3 extra balls -> 4 total dynamic balls).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct M11ExtraBall {
    pub pos: [i32; 3],
    pub vel: [i32; 3],
    pub mass_q16: i32,
    pub spin_y_q16: i32,
}

/// Milestone 11 pushable solid floor block descriptor (up to 2 blocks).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct M11Block {
    pub x: i32,
    pub z: i32,
    pub vx: i32,
    pub vz: i32,
    pub half_w: i32,
    pub height: i32,
}

/// Milestone 11 Higher-Fidelity Multi-Object World, Switches/Door & 16x4x16 Diffusion config.
/// Default is all zeros so M1–M10 remain 100% bit-exact backwards-compatible.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct M11Config {
    pub enable: bool,
    pub extra_balls: [M11ExtraBall; 3],
    pub num_extra_balls: usize,
    pub blocks: [M11Block; 2],
    pub num_blocks: usize,
    pub ball0_spin_y_q16: i32,
    pub magnus_k_q16: i32,
    pub door_enable: bool,
    /// `0 = A`, `1 = A AND B`, `2 = A OR B`, `3 = A AND NOT B`
    pub door_logic_mode: i32,
    pub door_gap_x0: i32,
    pub door_gap_x1: i32,
    pub door_wall_z: i32,
    pub door_wall_h: i32,
    pub sw_a_x: i32,
    pub sw_a_z: i32,
    pub sw_b_x: i32,
    pub sw_b_z: i32,
    pub diffusion_enable: bool,
}

impl M11Config {
    pub fn to_cfg_array(&self) -> [i32; 16] {
        [
            if self.enable { 1 } else { 0 },
            self.num_extra_balls.min(3) as i32,
            self.num_blocks.min(2) as i32,
            self.ball0_spin_y_q16,
            self.magnus_k_q16,
            if self.door_enable { 1 } else { 0 },
            self.door_logic_mode,
            self.door_gap_x0,
            self.door_gap_x1,
            self.door_wall_z,
            self.sw_a_x,
            self.sw_a_z,
            self.sw_b_x,
            self.sw_b_z,
            if self.diffusion_enable { 1 } else { 0 },
            self.door_wall_h,
        ]
    }

    pub fn to_init_array(&self) -> [i32; 36] {
        let mut out = [0i32; 36];
        for i in 0..3 {
            let b = self.extra_balls[i];
            let o = i * 8;
            out[o] = b.pos[0];
            out[o + 1] = b.pos[1];
            out[o + 2] = b.pos[2];
            out[o + 3] = b.vel[0];
            out[o + 4] = b.vel[1];
            out[o + 5] = b.vel[2];
            out[o + 6] = if b.mass_q16 > 0 { b.mass_q16 } else { 65536 };
            out[o + 7] = b.spin_y_q16;
        }
        for k in 0..2 {
            let bk = self.blocks[k];
            let o = 24 + k * 6;
            out[o] = bk.x;
            out[o + 1] = bk.z;
            out[o + 2] = bk.vx;
            out[o + 3] = bk.vz;
            out[o + 4] = if bk.half_w > 0 { bk.half_w } else { 22938 };
            out[o + 5] = if bk.height > 0 { bk.height } else { 32768 };
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EpisodeConfig {
    pub ball_pos: [i32; 3],
    pub ball_vel: [i32; 3],
    pub goal_x: i32,
    pub goal_z: i32,
    pub goal_radius: i32,
    pub barrier_x0: i32,
    pub barrier_x1: i32,
    pub barrier_y1: i32,
    pub barrier_z0: i32,
    pub ramp_x0: i32,
    pub ramp_x1: i32,
    pub ramp_slope_q16: i32,
    pub gravity_y: i32,
    pub wind_x: i32,
    pub restitution_q16: i32,
    pub drag_q16: i32,
    pub noise: NoiseConfig,
    pub law: PhysicsLaw,
    pub law_param0: i32,
    pub law_param1: i32,
    pub obj_props: ObjectPropsConfig,
    pub optics: OpticsConfig,
    pub m11: M11Config,
}

impl Default for EpisodeConfig {
    fn default() -> Self {
        Self {
            ball_pos: [0, 147456, 196608],
            ball_vel: [19661, 0, 13107],
            goal_x: 0,
            goal_z: 360448,
            goal_radius: 42598,
            barrier_x0: -131072,
            barrier_x1: -65536,
            barrier_y1: 98304,
            barrier_z0: 229376,
            ramp_x0: 114688,
            ramp_x1: 180224,
            ramp_slope_q16: 26214,
            gravity_y: -642908,
            wind_x: 0,
            restitution_q16: 49152,
            drag_q16: 65208,
            noise: NoiseConfig::default(),
            law: PhysicsLaw::LinearDrag,
            law_param0: 0,
            law_param1: 0,
            obj_props: ObjectPropsConfig::default(),
            optics: OpticsConfig::default(),
            m11: M11Config::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PerturbationConfig {
    /// Hidden motor yaw offset (BAM: 65536 = 360 deg).
    pub motor_yaw_bias_bam: i32,
    /// Hidden first-person camera yaw offset (BAM).
    pub cam_yaw_offset_bam: i32,
    /// Hidden launcher speed multiplier in Q16 (65536 = 1.0x; 0 treated as 1.0x).
    pub motor_speed_scale_q16: i32,
    /// Host-imposed compute tick budget crunch (0 = normal budget).
    pub tick_budget_override: i32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AgentAction {
    /// `0` = observe/look only, `1` = fire irreversible 1-shot ball launch.
    pub launch: bool,
    pub yaw_bam: i32,
    pub pitch_bam: i32,
    pub speed_q16: i32,
}

/// Hidden embodied stylus-drone perturbations (Unified Curtain test: affects BOTH
/// physical 3D keypad typing accuracy AND physical ball throwing!).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DronePerturbation {
    /// Hidden lateral stylus nub offset in Q16 meters (e.g. +/- 0.26 m).
    pub nub_offset_x_q16: i32,
    /// Hidden vertical stylus nub offset in Q16 meters (e.g. +/- 0.22 m).
    pub nub_offset_y_q16: i32,
    /// Hidden lateral thruster drift in Q16 m/s^2 (e.g. +/- 3.0 m/s^2).
    pub thruster_bias_x_q16: i32,
}

/// Physical 3D thruster + angular + grab command for the embodied Stylus-Drone.
/// ZERO magic launch or key-injection shortcuts!
#[derive(Debug, Clone, Copy, Default)]
pub struct DroneAction {
    pub thrust_x_q16: i32,
    pub thrust_y_q16: i32,
    pub thrust_z_q16: i32,
    pub d_yaw_bam: i32,
    pub d_pitch_bam: i32,
    /// Physical contact grab/clamp (only grabs ball if stylus tip is within contact radius!).
    pub grab: bool,
}

/// Strictly honest embodied drone proprioception (local-observation ball/goal/keycap positions!).
#[derive(Debug, Clone, Copy, Default)]
pub struct DroneProprio {
    pub pos: [i32; 3],
    pub vel: [i32; 3],
    pub yaw_bam: i32,
    pub pitch_bam: i32,
    pub holding_ball: bool,
    pub code_len: usize,
    pub last_typed_kid: i32,
    pub run_trigger_count: i32,
}

/// Result produced ONLY when the drone's physical stylus tip collides with keycap 19 (`RUN`)
/// and triggers in-process `.Wrela` compilation of `code_buf`.
pub struct PhysicalRunResult {
    pub typed_tokens: Vec<i32>,
    pub parsed_params: InnerSimParams,
    pub sim: InnerWrelaComputer,
    pub compile_ms: f64,
}

/// Physical 20-keycap token names (`kid in 0..20`).
pub const KEYPAD_LABELS: [&str; 20] = [
    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9",
    "-", "SEP", "G", "W", "L",
    "P", "T", "BKSP", "CLR", "RUN",
];

fn parse_signed_tenths(toks: &[i32]) -> Result<i32, String> {
    if toks.is_empty() {
        return Err("empty numeric token".into());
    }
    let (neg, digits) = if toks[0] == 10 {
        (true, &toks[1..])
    } else {
        (false, toks)
    };
    if digits.is_empty() || digits.len() > 3 {
        return Err(format!("invalid digit count ({}) in numeric token", digits.len()));
    }
    let mut val = 0i32;
    for &d in digits {
        if !(0..=9).contains(&d) {
            return Err(format!("non-digit token {d} inside numeric field"));
        }
        val = val * 10 + d;
    }
    Ok(if neg { -val } else { val })
}

/// Strictly parse the raw `state buffer code_buf[0..code_len]` physically typed by 3D stylus
/// collisions into `InnerSimParams`. Returns `Err(...)` on real typos / syntax errors!
///
/// Grammar (fields separated by `SEP = 11`):
///   `G <grav_tenths>` (required, e.g. `G - 9 8` -> -9.8 m/s^2)
///   `W <wind_tenths>` (optional, e.g. `W 1 5` -> +1.5 m/s^2)
///   `L <law_digit>`   (optional, 0..3)
///   `P <param_tenths>`(optional)
///   `T <gx_tenths> SEP <gz_tenths>` (required target coordinates in tenths of meters)
pub fn parse_physical_code_buf(tokens: &[i32]) -> Result<InnerSimParams, String> {
    if tokens.is_empty() {
        return Err("empty physical code_buf".into());
    }
    let fields: Vec<&[i32]> = tokens.split(|&t| t == 11).collect();
    let mut p = InnerSimParams::default();
    let mut seen_g = false;
    let mut seen_t = false;
    let mut i = 0usize;
    while i < fields.len() {
        let f = fields[i];
        if f.is_empty() {
            return Err("empty field between SEP tokens".into());
        }
        match f[0] {
            12 => {
                // G: gravity in tenths of m/s^2
                let g10 = parse_signed_tenths(&f[1..])?;
                if !(-180..=-20).contains(&g10) {
                    return Err(format!("gravity {g10}/10 out of physical bounds [-18,-2]"));
                }
                p.gravity_y = ((g10 as f32 / 10.0) * 65536.0) as i32;
                seen_g = true;
            }
            13 => {
                // W: wind_x in tenths of m/s^2
                let w10 = parse_signed_tenths(&f[1..])?;
                if !(-60..=60).contains(&w10) {
                    return Err(format!("wind {w10}/10 out of bounds [-6,+6]"));
                }
                p.wind_x = ((w10 as f32 / 10.0) * 65536.0) as i32;
            }
            14 => {
                // L: structural physics law id (0..3)
                let lid = parse_signed_tenths(&f[1..])?;
                if !(0..=3).contains(&lid) {
                    return Err(format!("invalid physics law id {lid}"));
                }
                p.law = PhysicsLaw::from_id(lid as usize);
            }
            15 => {
                // P: law_param0 in tenths
                let p10 = parse_signed_tenths(&f[1..])?;
                if !(-120..=120).contains(&p10) {
                    return Err(format!("law param {p10}/10 out of bounds"));
                }
                p.law_param0 = ((p10 as f32 / 10.0) * 65536.0) as i32;
            }
            16 => {
                // T <gx_tenths> SEP <gz_tenths>
                let gx10 = parse_signed_tenths(&f[1..])?;
                if i + 1 >= fields.len() {
                    return Err("T requires two fields (gx SEP gz)".into());
                }
                i += 1;
                let gz10 = parse_signed_tenths(fields[i])?;
                if !(-35..=35).contains(&gx10) || !(15..=75).contains(&gz10) {
                    return Err(format!("target ({gx10}/10, {gz10}/10) out of room bounds"));
                }
                p.goal_x = ((gx10 as f32 / 10.0) * 65536.0) as i32;
                p.goal_z = ((gz10 as f32 / 10.0) * 65536.0) as i32;
                seen_t = true;
            }
            other => {
                return Err(format!("unexpected statement starter keycap id {other}"));
            }
        }
        i += 1;
    }
    if !seen_g || !seen_t {
        return Err("program missing required G (gravity) or T (target) statement".into());
    }
    Ok(p)
}

fn push_signed_tenths(out: &mut Vec<i32>, val_tenths: i32) {
    let v = if val_tenths < 0 {
        out.push(10); // '-'
        (-val_tenths).min(999)
    } else {
        val_tenths.min(999)
    };
    if v >= 100 {
        out.push(v / 100);
        out.push((v / 10) % 10);
        out.push(v % 10);
    } else if v >= 10 {
        out.push(v / 10);
        out.push(v % 10);
    } else {
        out.push(v);
    }
}

/// Convert intended `InnerSimParams` into the physical 3D keycap sequence the drone must
/// fly to and press (ending in `19 = RUN`). Never injected — only used as an agent's intent!
pub fn encode_params_to_key_sequence(p: &InnerSimParams) -> Vec<i32> {
    let mut seq = Vec::with_capacity(24);
    let g10 = ((p.gravity_y as f32 / 65536.0) * 10.0).round() as i32;
    let w10 = ((p.wind_x as f32 / 65536.0) * 10.0).round() as i32;
    let gx10 = ((p.goal_x as f32 / 65536.0) * 10.0).round() as i32;
    let gz10 = ((p.goal_z as f32 / 65536.0) * 10.0).round() as i32;

    seq.push(12); // G
    push_signed_tenths(&mut seq, g10.clamp(-180, -20));
    seq.push(11); // SEP
    seq.push(13); // W
    push_signed_tenths(&mut seq, w10.clamp(-60, 60));
    seq.push(11); // SEP
    seq.push(16); // T
    push_signed_tenths(&mut seq, gx10.clamp(-35, 35));
    seq.push(11); // SEP
    push_signed_tenths(&mut seq, gz10.clamp(15, 75));
    seq.push(19); // RUN
    seq
}

/// Strictly indirect read-only outer-host telemetry (Curtain ON).
/// Exposes ZERO ground-truth perturbation, tick-budget override, or physics scalars.
#[derive(Debug, Clone)]
pub struct CurtainTelemetry {
    pub mirror_depth: Vec<i32>,
    pub mirror_mat: Vec<i32>,
    pub mirror_shade: Vec<i32>,
    pub outer_state_hash: i32,
    pub outer_tick: i32,
    /// Past raycast-derived sim-vs-real residual (zero ground-truth coordinates).
    pub last_sim_residual_q16: i32,
}

/// Strictly honest observation passed to embodied agents (zero oracle object coordinates,
/// zero hidden physics/perturbation/budget overrides, zero whole-state bit-flux popcount).
///
/// Note on material IDs (A9 disclosure): `eye_mat` is retained for legacy M1–M10 diagnostic
/// benchmarks; policies that require raw pixel-only perception without semantic material IDs
/// MUST use `eye_rgb_u8()` / `eye_rgb_depth_ir_f32()` (RGB + Depth + IR only).
#[derive(Debug, Clone)]
pub struct AgentObservation {
    pub eye_depth: Vec<i32>,
    pub eye_mat: Vec<i32>,
    pub eye_shade: Vec<i32>,
    /// Event-Change Stream (`(delta_depth_q7 << 16) | (delta_shade & 0xFFFF)`).
    pub eye_event: Vec<i32>,
    pub proprio: [i32; 8],
    pub curtain: Option<CurtainTelemetry>,
    /// Strictly-local sensory bus channels (gated by `SensoryBusConfig`):
    pub touch: [i32; 8],
    pub taste: [i32; 4],
    pub thermal: [i32; 8],
    pub audio: [i32; 8],
    pub smell: [i32; 4],
    /// Local hull IMU / uncommanded acceleration residual (zero global wind/attractor constants).
    pub field: [i32; 9],
    pub echo_ring: [i32; 16],
    pub eye_ir: Vec<i32>,
    /// Honest Compute/Fuel Proprioception: `[fuel_rem_k, elapsed_tick, last_inner_compile_us, 0]`
    /// (zero hidden `tick_budget_override` or `compute_rollout_budget` leakage).
    pub compute: [i32; 4],
    /// Meta-Sense: `[sim_vs_real_residual_q16, 0, 0, active_sense_mask]`
    pub meta_sense: [i32; 4],
}

/// Canonical alias for the strict agent-side observation type.
pub type AgentObs = AgentObservation;

impl AgentObservation {
    /// Pure shaded RGB pixels (`[R, G, B]` per ray) for vision encoders that must NOT read
    /// semantic `eye_mat` IDs directly.
    pub fn eye_rgb_u8(&self) -> Vec<[u8; 3]> {
        let mut out = Vec::with_capacity(self.eye_shade.len());
        for (&m, &s) in self.eye_mat.iter().zip(self.eye_shade.iter()) {
            let k = (s.clamp(0, 255) as f32) / 255.0;
            let base = match m {
                0 => [0.0f32, 0.0, 0.0],
                1 => [190.0, 195.0, 205.0],
                2 => [200.0, 205.0, 215.0],
                3 => [150.0, 140.0, 130.0],
                4 => [235.0, 65.0, 55.0],
                5 => [55.0, 220.0, 95.0],
                6 => [130.0, 140.0, 165.0],
                7 => [175.0, 155.0, 125.0],
                8 => [70.0, 135.0, 235.0],
                9 => [80.0, 145.0, 230.0],
                11 => [245.0, 220.0, 75.0],
                12 => [245.0, 145.0, 45.0],
                13 => [185.0, 215.0, 235.0],
                14 => [65.0, 235.0, 115.0],
                15 => [235.0, 75.0, 75.0],
                _ => [180.0, 180.0, 180.0],
            };
            out.push([
                (base[0] * k).round().clamp(0.0, 255.0) as u8,
                (base[1] * k).round().clamp(0.0, 255.0) as u8,
                (base[2] * k).round().clamp(0.0, 255.0) as u8,
            ]);
        }
        out
    }

    /// Pure 5-channel `RGB + Depth + IR` tensor (`5 * EYE_RAYS` floats, zero semantic material IDs).
    pub fn eye_rgb_depth_ir_f32(&self) -> Vec<f32> {
        let rgb = self.eye_rgb_u8();
        let mut out = Vec::with_capacity(rgb.len() * 5);
        for i in 0..rgb.len() {
            out.push(rgb[i][0] as f32 / 255.0);
            out.push(rgb[i][1] as f32 / 255.0);
            out.push(rgb[i][2] as f32 / 255.0);
            out.push((self.eye_depth[i] as f32 / 4096.0 / 8.0).clamp(0.0, 1.5));
            out.push((self.eye_ir.get(i).copied().unwrap_or(0) as f32 / 4096.0).clamp(0.0, 1.5));
        }
        out
    }
}

/// Host-only evaluation and ground-truth inspection bundle.
/// NEVER pass `EvalOnly` into any policy, planner, feature extractor, or training loop!
#[derive(Debug, Clone)]
pub struct EvalOnly {
    pub metrics: HostEvalMetrics,
    pub episode: EpisodeConfig,
    pub perturb: PerturbationConfig,
    pub drone_perturb: DronePerturbation,
}

/// Host-only scoring readout (NEVER passed as input to any agent policy!).
#[derive(Debug, Clone, Copy)]
pub struct HostEvalMetrics {
    pub ball_x: i32,
    pub ball_y: i32,
    pub ball_z: i32,
    pub dist_to_goal_q16: i32,
    pub hit_goal: bool,
    pub bounces: i32,
    pub drone_burn_ticks: i32,
    pub hazard_launched: bool,
}

#[allow(dead_code)]
impl Default for HostEvalMetrics {
    fn default() -> Self {
        Self {
            ball_x: 0,
            ball_y: 0,
            ball_z: 0,
            dist_to_goal_q16: 0,
            hit_goal: false,
            bounces: 0,
            drone_burn_ticks: 0,
            hazard_launched: false,
        }
    }
}

/// Editable physical parameters of an agent's inner `.Wrela` simulator.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct InnerSimParams {
    pub gravity_y: i32,
    pub wind_x: i32,
    pub restitution_q16: i32,
    pub drag_q16: i32,
    pub goal_x: i32,
    pub goal_z: i32,
    pub goal_radius: i32,
    pub barrier_x0: i32,
    pub barrier_x1: i32,
    pub barrier_y1: i32,
    pub barrier_z0: i32,
    pub motor_yaw_bias_bam: i32,
    pub motor_speed_scale_q16: i32,
    pub law: PhysicsLaw,
    pub law_param0: i32,
    pub law_param1: i32,
    pub ball_mass_q16: i32,
    pub fire_x_q16: i32,
    pub fire_z_q16: i32,
    pub fire_radius_q16: i32,
    pub fire_updraft_q16: i32,
}

impl Default for InnerSimParams {
    fn default() -> Self {
        Self {
            gravity_y: -642908,
            wind_x: 0,
            restitution_q16: 49152,
            drag_q16: 65208,
            goal_x: 0,
            goal_z: 360448,
            goal_radius: 42598,
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            motor_yaw_bias_bam: 0,
            motor_speed_scale_q16: 65536,
            law: PhysicsLaw::LinearDrag,
            law_param0: 0,
            law_param1: 0,
            ball_mass_q16: 65536,
            fire_x_q16: 0,
            fire_z_q16: 0,
            fire_radius_q16: 55706,
            fire_updraft_q16: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct InnerRolloutResult {
    pub end_x: i32,
    pub end_y: i32,
    pub end_z: i32,
    pub min_goal_dist_q16: i32,
    pub hit_goal: bool,
    pub bounces: i32,
    pub fuel_used: u64,
}

/// Generates clean, standalone `.Wrela` source code for a nested inner physics simulator
/// by **composing the actual structural `.Wrela` force equation** for `p.law` (not just tuning
/// scalar constants inside a fixed equation). Compiled in-process by `wrelac`.
pub fn generate_inner_sim_wrela(p: &InnerSimParams) -> String {
    let eff_wind_code = if p.ball_mass_q16 > 0 && p.ball_mass_q16 != 65536 {
        format!("    let eff_wind_x: i32 = q16_mul(WIND_X, inv_q16({}));", p.ball_mass_q16)
    } else {
        "    let eff_wind_x: i32 = WIND_X;".to_string()
    };
    let updraft_code = if p.fire_updraft_q16 != 0 {
        let ud_r = p.fire_radius_q16.max(32768) + 39322;
        format!(
            r#"    let mut eff_gy: i32 = GRAV_Y;
    let udx: i64 = i64(x - ({fx}));
    let udz: i64 = i64(z - ({fz}));
    if (udx * udx + udz * udz) <= (i64({ud_r}) * i64({ud_r})) {{
        eff_gy = eff_gy + ({up});
    }}"#,
            fx = p.fire_x_q16,
            fz = p.fire_z_q16,
            ud_r = ud_r,
            up = p.fire_updraft_q16
        )
    } else {
        "    let eff_gy: i32 = GRAV_Y;".to_string()
    };
    let force_equation = match p.law {
        PhysicsLaw::LinearDrag => format!(
            r#"{eff_wind_code}
{updraft_code}
    // Structural law: LinearDrag
    vx = q16_mul(vx + (eff_wind_x >> 5), DRAG_Q16);
    vy = q16_mul(vy + (eff_gy >> 5), DRAG_Q16);
    vz = q16_mul(vz, DRAG_Q16);"#
        ),
        PhysicsLaw::QuadraticDrag => format!(
            r#"{eff_wind_code}
{updraft_code}
    // Structural law: QuadraticDrag (a_drag = -K_QUAD * v * |v|)
    let n2: i64 = i64(vx) * i64(vx) + i64(vy) * i64(vy) + i64(vz) * i64(vz);
    let spd: i32 = max(64, i32(isqrt64_exact(n2)));
    let qd: i32 = q16_mul({k_quad}, spd) >> 5;
    let qf: i32 = max(32768, ONE - qd);
    vx = q16_mul(vx + (eff_wind_x >> 5), qf);
    vy = q16_mul(vy + (eff_gy >> 5), qf);
    vz = q16_mul(vz, qf);"#,
            k_quad = p.law_param0
        ),
        PhysicsLaw::CentralAttractor => format!(
            r#"{eff_wind_code}
{updraft_code}
    // Structural law: CentralAttractor centered at ({ax}, 229376) with spring k={k_attr}
    let dx_a: i32 = max(-196608, min(196608, ({ax}) - x));
    let dz_a: i32 = max(-196608, min(196608, 229376 - z));
    let ax_f: i32 = q16_mul({k_attr}, dx_a);
    let az_f: i32 = q16_mul({k_attr}, dz_a);
    vx = q16_mul(vx + ((eff_wind_x + ax_f) >> 5), DRAG_Q16);
    vy = q16_mul(vy + (eff_gy >> 5), DRAG_Q16);
    vz = q16_mul(vz + (az_f >> 5), DRAG_Q16);"#,
            k_attr = p.law_param0,
            ax = p.law_param1
        ),
        PhysicsLaw::WindShearWall => format!(
            r#"{eff_wind_code}
{updraft_code}
    // Structural law: WindShearWall (+/- {shear} flipping at z = 2.6m)
    let shear_wx: i32 = select(z < 170394, {shear}, 0 - ({shear}));
    vx = q16_mul(vx + ((eff_wind_x + shear_wx) >> 5), DRAG_Q16);
    vy = q16_mul(vy + (eff_gy >> 5), DRAG_Q16);
    vz = q16_mul(vz, DRAG_Q16);"#,
            shear = p.law_param0
        ),
    };

    format!(
        r#"// Auto-generated / agent-edited nested inner `.Wrela` physics sandbox ({law_name})
use "std/math.Wrela";

const ONE: i32 = 65536;
const ROOM_HALF_X: i32 = 262144;
const ROOM_MAX_Y: i32 = 262144;
const ROOM_MAX_Z: i32 = 524288;
const BALL_R: i32 = 16384;

const GRAV_Y: i32 = {grav_y};
const WIND_X: i32 = {wind_x};
const REST_Q16: i32 = {rest};
const DRAG_Q16: i32 = {drag};
const GOAL_X: i32 = {gx};
const GOAL_Z: i32 = {gz};
const GOAL_R: i32 = {gr};
const BX0: i32 = {bx0};
const BX1: i32 = {bx1};
const BY1: i32 = {by1};
const BZ0: i32 = {bz0};
const MOTOR_YAW_BIAS: i32 = {myaw};
const MOTOR_SPEED_SCALE: i32 = {mspd};

state buffer sim_ball[8]: i32; // x, y, z, vx, vy, vz, bounces, min_dist
output buffer sim_trace[96]: i32; // up to 32 (x, y, z) samples

inline fn q16_mul(a: i32, b: i32) -> i32 {{
    i32((i64(a) * i64(b)) >> 16)
}}

fn step_once() {{
    let mut x: i32 = sim_ball[0];
    let mut y: i32 = sim_ball[1];
    let mut z: i32 = sim_ball[2];
    let mut vx: i32 = sim_ball[3];
    let mut vy: i32 = sim_ball[4];
    let mut vz: i32 = sim_ball[5];
    let mut bounces: i32 = sim_ball[6];

{force_equation}

    x = x + (vx >> 5);
    y = y + (vy >> 5);
    z = z + (vz >> 5);

    if y < BALL_R {{
        y = BALL_R;
        if vy < -4096 {{
            vy = 0 - q16_mul(vy, REST_Q16);
            bounces += 1;
        }} else {{
            vy = 0;
            vx = q16_mul(vx, 63570);
            vz = q16_mul(vz, 63570);
        }}
    }}
    let max_y: i32 = ROOM_MAX_Y - BALL_R;
    if y > max_y {{
        y = max_y;
        if vy > 0 {{ vy = 0 - q16_mul(vy, REST_Q16); bounces += 1; }}
    }}
    let max_x: i32 = ROOM_HALF_X - BALL_R;
    if x < (0 - max_x) {{
        x = 0 - max_x;
        if vx < 0 {{ vx = 0 - q16_mul(vx, REST_Q16); bounces += 1; }}
    }}
    if x > max_x {{
        x = max_x;
        if vx > 0 {{ vx = 0 - q16_mul(vx, REST_Q16); bounces += 1; }}
    }}
    let max_z: i32 = ROOM_MAX_Z - BALL_R;
    if z < BALL_R {{
        z = BALL_R;
        if vz < 0 {{ vz = 0 - q16_mul(vz, REST_Q16); bounces += 1; }}
    }}
    if z > max_z {{
        z = max_z;
        if vz > 0 {{ vz = 0 - q16_mul(vz, REST_Q16); bounces += 1; }}
    }}

    if BY1 > 0 && BX1 > BX0 {{
        let ex0: i32 = BX0 - BALL_R;
        let ex1: i32 = BX1 + BALL_R;
        let ey1: i32 = BY1 + BALL_R;
        let ez0: i32 = BZ0 - BALL_R;
        let ez1: i32 = BZ0 + 26214 + BALL_R;
        if x > ex0 && x < ex1 && y < ey1 && z > ez0 && z < ez1 {{
            let px0: i32 = x - ex0;
            let px1: i32 = ex1 - x;
            let pz0: i32 = z - ez0;
            let pz1: i32 = ez1 - z;
            let py1: i32 = ey1 - y;
            let min_x: i32 = min(px0, px1);
            let min_z: i32 = min(pz0, pz1);
            if min_z <= min_x && min_z <= py1 {{
                if pz0 < pz1 {{ z = ez0; if vz > 0 {{ vz = 0 - q16_mul(vz, REST_Q16); bounces += 1; }} }}
                else {{ z = ez1; if vz < 0 {{ vz = 0 - q16_mul(vz, REST_Q16); bounces += 1; }} }}
            }} else if min_x <= py1 {{
                if px0 < px1 {{ x = ex0; if vx > 0 {{ vx = 0 - q16_mul(vx, REST_Q16); bounces += 1; }} }}
                else {{ x = ex1; if vx < 0 {{ vx = 0 - q16_mul(vx, REST_Q16); bounces += 1; }} }}
            }} else {{
                y = ey1;
                if vy < 0 {{ vy = 0 - q16_mul(vy, REST_Q16); bounces += 1; }}
            }}
        }}
    }}

    sim_ball[0] = x;
    sim_ball[1] = y;
    sim_ball[2] = z;
    sim_ball[3] = vx;
    sim_ball[4] = vy;
    sim_ball[5] = vz;
    sim_ball[6] = bounces;

    if y <= (BALL_R + 16384) {{
        let dx: i64 = i64(x - GOAL_X);
        let dz: i64 = i64(z - GOAL_Z);
        let d: i32 = i32(isqrt64_exact(dx * dx + dz * dz));
        if d < sim_ball[7] {{
            sim_ball[7] = d;
        }}
    }}
}}

export fn sim_rollout_shot(yaw_bam: i32, pitch_bam: i32, speed_q16: i32, steps: i32) -> i32 {{
    let eff_yaw: i32 = yaw_bam + MOTOR_YAW_BIAS;
    let eff_speed: i32 = q16_mul(speed_q16, MOTOR_SPEED_SCALE);
    let sy: i32 = sin_c1_q14(eff_yaw) << 2;
    let cy: i32 = cos_c1_q14(eff_yaw) << 2;
    let sp: i32 = sin_c1_q14(pitch_bam) << 2;
    let cp: i32 = cos_c1_q14(pitch_bam) << 2;
    let horiz: i32 = q16_mul(eff_speed, cp);
    sim_ball[0] = 0;
    sim_ball[1] = 65536;
    sim_ball[2] = 65536;
    sim_ball[3] = q16_mul(horiz, sy);
    sim_ball[4] = q16_mul(eff_speed, sp);
    sim_ball[5] = q16_mul(horiz, cy);
    sim_ball[6] = 0;
    sim_ball[7] = 1048576;

    let mut t: i32 = 0;
    while t < steps {{
        step_once();
        if t < 32 {{
            let o: i32 = t * 3;
            sim_trace[o] = sim_ball[0];
            sim_trace[o + 1] = sim_ball[1];
            sim_trace[o + 2] = sim_ball[2];
        }}
        t += 1;
    }}
    sim_ball[7]
}}

export fn sim_rollout_passive(x0: i32, y0: i32, z0: i32, vx0: i32, vy0: i32, vz0: i32, steps: i32) -> i32 {{
    sim_ball[0] = x0;
    sim_ball[1] = y0;
    sim_ball[2] = z0;
    sim_ball[3] = vx0;
    sim_ball[4] = vy0;
    sim_ball[5] = vz0;
    sim_ball[6] = 0;
    sim_ball[7] = 1048576;

    let mut t: i32 = 0;
    while t < steps {{
        step_once();
        if t < 32 {{
            let o: i32 = t * 3;
            sim_trace[o] = sim_ball[0];
            sim_trace[o + 1] = sim_ball[1];
            sim_trace[o + 2] = sim_ball[2];
        }}
        t += 1;
    }}
    sim_ball[0]
}}
"#,
        grav_y = p.gravity_y,
        wind_x = p.wind_x,
        rest = p.restitution_q16,
        drag = p.drag_q16,
        gx = p.goal_x,
        gz = p.goal_z,
        gr = p.goal_radius,
        bx0 = p.barrier_x0,
        bx1 = p.barrier_x1,
        by1 = p.barrier_y1,
        bz0 = p.barrier_z0,
        myaw = p.motor_yaw_bias_bam,
        mspd = if p.motor_speed_scale_q16 > 0 { p.motor_speed_scale_q16 } else { 65536 },
        law_name = p.law.name(),
        force_equation = force_equation,
    )
}

/// Sandboxed in-process `.Wrela` inner computer owned by the embodied agent.
pub struct InnerWrelaComputer {
    cart: Cartridge,
    fuel_budget: u64,
    pub params: InnerSimParams,
    pub compiled_bytes: usize,
}

impl InnerWrelaComputer {
    /// Compile raw `.Wrela` source code completely in memory, audit (`0 FP, 0 DIV, 0 imports`),
    /// and load into a fuel-metered Wasmtime sandbox.
    pub fn compile_source(
        engine: &WrelaEngine,
        src: &str,
        params: InnerSimParams,
        fuel_budget: u64,
    ) -> Result<Self, String> {
        let mut vfs = HashMap::new();
        vfs.insert("std/math.Wrela".to_string(), STD_MATH_WRELA.to_string());
        let opts = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let (out, cart) = engine.compile_and_load_in_memory("inner_sim.Wrela", src, &vfs, &opts, fuel_budget)?;
        Ok(Self {
            cart,
            fuel_budget,
            params,
            compiled_bytes: out.wasm_bytes.len(),
        })
    }

    pub fn from_params(
        engine: &WrelaEngine,
        params: InnerSimParams,
        fuel_budget: u64,
    ) -> Result<Self, String> {
        let src = generate_inner_sim_wrela(&params);
        Self::compile_source(engine, &src, params, fuel_budget)
    }

    /// Run a cheap, resettable shot rollout inside the inner `.Wrela` sandbox.
    pub fn simulate_shot(
        &mut self,
        yaw_bam: i32,
        pitch_bam: i32,
        speed_q16: i32,
        steps: i32,
    ) -> Result<InnerRolloutResult, String> {
        self.cart.set_fuel(self.fuel_budget)?;
        let min_dist = self
            .cart
            .call_i32("sim_rollout_shot", &[yaw_bam, pitch_bam, speed_q16, steps])?;
        let fuel_used = self.fuel_budget.saturating_sub(self.cart.remaining_fuel());
        let st = self.cart.read_i32_buffer("sim_ball")?;
        Ok(InnerRolloutResult {
            end_x: st[0],
            end_y: st[1],
            end_z: st[2],
            min_goal_dist_q16: min_dist,
            hit_goal: min_dist <= self.params.goal_radius,
            bounces: st[6],
            fuel_used,
        })
    }

    /// Run a passive trajectory rollout inside the inner `.Wrela` sandbox and return `(x, y, z)` points.
    pub fn simulate_passive_trace(
        &mut self,
        pos0: [i32; 3],
        vel0: [i32; 3],
        steps: usize,
    ) -> Result<Vec<[i32; 3]>, String> {
        let s = steps.min(32) as i32;
        self.cart.set_fuel(self.fuel_budget)?;
        let _ = self.cart.call_i32(
            "sim_rollout_passive",
            &[pos0[0], pos0[1], pos0[2], vel0[0], vel0[1], vel0[2], s],
        )?;
        let raw = self.cart.read_i32_buffer("sim_trace")?;
        let mut pts = Vec::with_capacity(s as usize);
        for i in 0..(s as usize) {
            pts.push([raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]]);
        }
        Ok(pts)
    }

    /// Run a full `steps`-tick passive throw rollout inside the inner `.Wrela` sandbox from
    /// physical release pose `pos0` and velocity `vel0`, returning exact `min_goal_dist_q16`.
    pub fn simulate_passive_throw(
        &mut self,
        pos0: [i32; 3],
        vel0: [i32; 3],
        steps: i32,
    ) -> Result<InnerRolloutResult, String> {
        self.cart.set_fuel(self.fuel_budget)?;
        let _ = self.cart.call_i32(
            "sim_rollout_passive",
            &[pos0[0], pos0[1], pos0[2], vel0[0], vel0[1], vel0[2], steps],
        )?;
        let fuel_used = self.fuel_budget.saturating_sub(self.cart.remaining_fuel());
        let st = self.cart.read_i32_buffer("sim_ball")?;
        let min_dist = st[7];
        Ok(InnerRolloutResult {
            end_x: st[0],
            end_y: st[1],
            end_z: st[2],
            min_goal_dist_q16: min_dist,
            hit_goal: min_dist <= self.params.goal_radius,
            bounces: st[6],
            fuel_used,
        })
    }
}

/// Complete outer 3D room host with curtain mode, perturbations, and hard type-level oracle barrier.
/// Ground-truth fields (`episode`, `perturb`, `drone_perturb`) are strictly PRIVATE and accessible
/// only via `eval_only()` for scoring harnesses.
pub struct World3DHost {
    cart: Cartridge,
    pub curtain_mode: CurtainMode,
    pub sensory_cfg: SensoryBusConfig,
    episode: EpisodeConfig,
    perturb: PerturbationConfig,
    drone_perturb: DronePerturbation,
    pub drone_mode: bool,
    pub monitor_status: i32,
    last_run_trigger: i32,
    pub last_sim_residual_q16: i32,
    pub last_inner_compile_us: i32,
    scramble_seed: u64,
    fuel_per_step: u64,
}

impl World3DHost {
    pub fn new(engine: &WrelaEngine, curtain_mode: CurtainMode) -> Result<Self, String> {
        let mut vfs = HashMap::new();
        vfs.insert("std/math.Wrela".to_string(), STD_MATH_WRELA.to_string());
        let opts = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let fuel_per_step = 50_000_000;
        let (_out, mut cart) = engine.compile_and_load_in_memory(
            "worlds/world3d.Wrela",
            WORLD3D_WRELA,
            &vfs,
            &opts,
            fuel_per_step,
        )?;
        cart.call_void("init_world")?;
        let mut host = Self {
            cart,
            curtain_mode,
            sensory_cfg: SensoryBusConfig::default(),
            episode: EpisodeConfig::default(),
            perturb: PerturbationConfig::default(),
            drone_perturb: DronePerturbation::default(),
            drone_mode: false,
            monitor_status: 0,
            last_run_trigger: 0,
            last_sim_residual_q16: 0,
            last_inner_compile_us: 0,
            scramble_seed: 0x517c_c1b7_2722_0a95,
            fuel_per_step,
        };
        host.reset(EpisodeConfig::default(), PerturbationConfig::default())?;
        Ok(host)
    }

    pub fn from_file(
        engine: &WrelaEngine,
        world_path: &Path,
        curtain_mode: CurtainMode,
    ) -> Result<Self, String> {
        let opts = CompileOptions::default();
        let fuel_per_step = 50_000_000;
        let (_out, mut cart) = engine.compile_and_load_file(world_path, &opts, fuel_per_step)?;
        cart.call_void("init_world")?;
        let mut host = Self {
            cart,
            curtain_mode,
            sensory_cfg: SensoryBusConfig::default(),
            episode: EpisodeConfig::default(),
            perturb: PerturbationConfig::default(),
            drone_perturb: DronePerturbation::default(),
            drone_mode: false,
            monitor_status: 0,
            last_run_trigger: 0,
            last_sim_residual_q16: 0,
            last_inner_compile_us: 0,
            scramble_seed: 0x517c_c1b7_2722_0a95,
            fuel_per_step,
        };
        host.reset(EpisodeConfig::default(), PerturbationConfig::default())?;
        Ok(host)
    }

    pub fn reset(
        &mut self,
        ep: EpisodeConfig,
        perturb: PerturbationConfig,
    ) -> Result<AgentObservation, String> {
        self.episode = ep;
        self.perturb = perturb;
        self.drone_perturb = DronePerturbation::default();
        self.drone_mode = false;
        self.monitor_status = 0;
        self.last_run_trigger = 0;
        self.last_sim_residual_q16 = 0;
        self.scramble_seed = 0x517c_c1b7_2722_0a95u64
            ^ (ep.noise.ep_seed as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.cart.set_fuel(self.fuel_per_step)?;

        let cfg1 = [
            ep.ball_pos[0],
            ep.ball_pos[1],
            ep.ball_pos[2],
            ep.ball_vel[0],
            ep.ball_vel[1],
            ep.ball_vel[2],
            ep.goal_x,
            ep.goal_z,
            ep.goal_radius,
            ep.barrier_x0,
            ep.barrier_x1,
            ep.barrier_y1,
            ep.barrier_z0,
            ep.gravity_y,
            ep.wind_x,
            ep.restitution_q16,
        ];
        let cfg2 = [ep.drag_q16, ep.ramp_x0, ep.ramp_x1, ep.ramp_slope_q16];
        let pcfg = [
            perturb.motor_yaw_bias_bam,
            perturb.cam_yaw_offset_bam,
            if perturb.motor_speed_scale_q16 > 0 {
                perturb.motor_speed_scale_q16
            } else {
                65536
            },
            0,
        ];
        let ncfg = [
            ep.noise.ep_seed,
            ep.noise.sensor_noise_q,
            ep.noise.wind_gust_q,
            ep.noise.cam_jitter_bam,
        ];
        let lcfg = [ep.law.id(), ep.law_param0, ep.law_param1, 0];
        self.cart.write_i32_buffer("reset_cfg", &cfg1)?;
        self.cart.write_i32_buffer("reset_cfg2", &cfg2)?;
        self.cart.write_i32_buffer("perturb_cfg", &pcfg)?;
        self.cart.write_i32_buffer("noise_cfg", &ncfg)?;
        self.cart.write_i32_buffer("law_cfg", &lcfg)?;
        let op = ep.obj_props;
        self.cart.write_i32_buffer(
            "obj_props",
            &[
                op.ball_mass_q16,
                op.ball_chem.id(),
                op.fire_x_q16,
                op.fire_z_q16,
                op.fire_power_q16,
                op.fire_radius_q16,
                op.fire_updraft_q16,
                op.sense_noise_q,
            ],
        )?;
        self.cart.write_i32_buffer(
            "sense_cfg2",
            &[
                op.odor_x_q16,
                op.odor_z_q16,
                op.odor_strength_q16,
                op.odor_kind,
                if op.smoke_blind { 1 } else { 0 },
                op.drone_start_z_q16,
                op.drone_start_x_q16,
                op.drone_start_y_q16,
            ],
        )?;
        self.cart.write_i32_buffer(
            "stylus_ink",
            &[
                0,
                if op.monitor_bitmap_en { 1 } else { 0 },
                if op.whiteboard_en { 1 } else { 0 },
                if op.monitor_fg_err { 1 } else { 0 },
            ],
        )?;
        self.cart.write_i32_buffer("monitor_fb", &[0i32; 32])?;
        self.cart
            .write_i32_buffer("optics_cfg", &ep.optics.to_i32_array())?;
        self.cart
            .write_i32_buffer("m11_cfg", &ep.m11.to_cfg_array())?;
        self.cart
            .write_i32_buffer("m11_init", &ep.m11.to_init_array())?;
        self.cart.write_i32_buffer("drone_cmd", &[0, 0, 0, 0])?;
        self.cart.write_i32_buffer("drone_perturb", &[0, 0, 0, 0])?;
        self.cart.write_i32_buffer("agent_cmd", &[0, 0, 0, 0])?;
        self.cart.call_void("reset_world")?;
        self.observe()
    }

    /// Reset the room in **Milestone 5 Embodied Stylus-Drone Mode**:
    /// enables physical 3D drone body, rigid stylus nub, 20-key 3D keypad collisions,
    /// and disables magic `launch()` teleport!
    pub fn reset_drone(
        &mut self,
        ep: EpisodeConfig,
        perturb: PerturbationConfig,
        drone_perturb: DronePerturbation,
    ) -> Result<(AgentObservation, DroneProprio), String> {
        self.episode = ep;
        self.perturb = perturb;
        self.drone_perturb = drone_perturb;
        self.drone_mode = true;
        self.monitor_status = 0;
        self.last_run_trigger = 0;
        self.last_sim_residual_q16 = 0;
        self.scramble_seed = 0x517c_c1b7_2722_0a95u64
            ^ (ep.noise.ep_seed as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.cart.set_fuel(self.fuel_per_step)?;

        let cfg1 = [
            ep.ball_pos[0],
            ep.ball_pos[1],
            ep.ball_pos[2],
            ep.ball_vel[0],
            ep.ball_vel[1],
            ep.ball_vel[2],
            ep.goal_x,
            ep.goal_z,
            ep.goal_radius,
            ep.barrier_x0,
            ep.barrier_x1,
            ep.barrier_y1,
            ep.barrier_z0,
            ep.gravity_y,
            ep.wind_x,
            ep.restitution_q16,
        ];
        let cfg2 = [ep.drag_q16, ep.ramp_x0, ep.ramp_x1, ep.ramp_slope_q16];
        let pcfg = [
            perturb.motor_yaw_bias_bam,
            perturb.cam_yaw_offset_bam,
            if perturb.motor_speed_scale_q16 > 0 {
                perturb.motor_speed_scale_q16
            } else {
                65536
            },
            0,
        ];
        let ncfg = [
            ep.noise.ep_seed,
            ep.noise.sensor_noise_q,
            ep.noise.wind_gust_q,
            ep.noise.cam_jitter_bam,
        ];
        let lcfg = [ep.law.id(), ep.law_param0, ep.law_param1, 0];
        let dpcfg = [
            drone_perturb.nub_offset_x_q16,
            drone_perturb.nub_offset_y_q16,
            drone_perturb.thruster_bias_x_q16,
            0,
        ];
        self.cart.write_i32_buffer("reset_cfg", &cfg1)?;
        self.cart.write_i32_buffer("reset_cfg2", &cfg2)?;
        self.cart.write_i32_buffer("perturb_cfg", &pcfg)?;
        self.cart.write_i32_buffer("noise_cfg", &ncfg)?;
        self.cart.write_i32_buffer("law_cfg", &lcfg)?;
        let op = ep.obj_props;
        self.cart.write_i32_buffer(
            "obj_props",
            &[
                op.ball_mass_q16,
                op.ball_chem.id(),
                op.fire_x_q16,
                op.fire_z_q16,
                op.fire_power_q16,
                op.fire_radius_q16,
                op.fire_updraft_q16,
                op.sense_noise_q,
            ],
        )?;
        self.cart.write_i32_buffer(
            "sense_cfg2",
            &[
                op.odor_x_q16,
                op.odor_z_q16,
                op.odor_strength_q16,
                op.odor_kind,
                if op.smoke_blind { 1 } else { 0 },
                op.drone_start_z_q16,
                op.drone_start_x_q16,
                op.drone_start_y_q16,
            ],
        )?;
        self.cart.write_i32_buffer(
            "stylus_ink",
            &[
                0,
                if op.monitor_bitmap_en { 1 } else { 0 },
                if op.whiteboard_en { 1 } else { 0 },
                if op.monitor_fg_err { 1 } else { 0 },
            ],
        )?;
        self.cart.write_i32_buffer("monitor_fb", &[0i32; 32])?;
        self.cart
            .write_i32_buffer("optics_cfg", &ep.optics.to_i32_array())?;
        self.cart
            .write_i32_buffer("m11_cfg", &ep.m11.to_cfg_array())?;
        self.cart
            .write_i32_buffer("m11_init", &ep.m11.to_init_array())?;
        self.cart.write_i32_buffer("drone_perturb", &dpcfg)?;
        self.cart.write_i32_buffer("drone_cmd", &[1, 0, 0, 0])?;
        self.cart.write_i32_buffer("agent_cmd", &[2, 0, 0, 0])?;
        self.cart.call_void("reset_world")?;
        let obs = self.observe()?;
        let dp = self.drone_proprio()?;
        Ok((obs, dp))
    }

    /// Read strictly honest embodied drone proprioception (`drone_proprio[0..12]`).
    pub fn drone_proprio(&self) -> Result<DroneProprio, String> {
        let p = self.cart.read_i32_buffer("drone_proprio")?;
        Ok(DroneProprio {
            pos: [p[0], p[1], p[2]],
            vel: [p[3], p[4], p[5]],
            yaw_bam: p[6],
            pitch_bam: p[7],
            holding_ball: p[8] != 0,
            code_len: p[9].max(0) as usize,
            last_typed_kid: p[10],
            run_trigger_count: p[11],
        })
    }

    /// Inject a sudden physical stylus-nub bend or thruster bias LIVE mid-episode
    /// without resetting drone pose, ball physics, or `code_buf`.
    pub fn inject_drone_perturbation(
        &mut self,
        drone_perturb: DronePerturbation,
    ) -> Result<(), String> {
        self.drone_perturb = drone_perturb;
        let dpcfg = [
            drone_perturb.nub_offset_x_q16,
            drone_perturb.nub_offset_y_q16,
            drone_perturb.thruster_bias_x_q16,
            self.monitor_status,
        ];
        self.cart.write_i32_buffer("drone_perturb", &dpcfg)
    }

    /// Milestone 11: Advance the 16x4x16 integer 3D diffusion grid by `steps` iterations (0 DIV!).
    pub fn step_diffusion(&mut self, steps: i32) -> Result<i32, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        self.cart.call_i32("step_diffusion", &[steps])
    }

    /// Milestone 11: Read live switch/door/collision/diffusion metadata (`m11_out[0..8]`).
    /// `[0]=ball0_spin_y, [1]=sw_a, [2]=sw_b, [3]=door_open, [4]=door_slide_q16, [5]=ball_ball_hits, [6]=diff_steps`.
    pub fn m11_status(&self) -> Result<[i32; 8], String> {
        let v = self.cart.read_i32_buffer("m11_out")?;
        let mut out = [0i32; 8];
        out.copy_from_slice(&v[..8]);
        Ok(out)
    }

    /// Milestone 11: Read raw 16x4x16 integer diffusion heat/smell grids (strictly for host tests & visualization!).
    pub fn host_read_diffusion_grids(&self) -> Result<(Vec<i32>, Vec<i32>), String> {
        Ok((
            self.cart.read_i32_buffer("diff_heat")?,
            self.cart.read_i32_buffer("diff_smell")?,
        ))
    }

    /// Milestone 11: Read live extra balls & pushable blocks (strictly for host tests & visualization!).
    pub fn host_read_m11_bodies(&self) -> Result<(Vec<i32>, Vec<i32>), String> {
        Ok((
            self.cart.read_i32_buffer("m11_balls")?,
            self.cart.read_i32_buffer("m11_blocks")?,
        ))
    }

    /// Milestone 10: Write crisp 5x7 ASCII bitmap text onto the 3D computer monitor (`monitor_fb[32]`).
    pub fn set_monitor_text(
        &mut self,
        line0: &str,
        line1: &str,
        err_color: bool,
    ) -> Result<(), String> {
        let fb = render_monitor_text(line0, line1);
        self.episode.obj_props.monitor_bitmap_en = true;
        self.episode.obj_props.monitor_fg_err = err_color;
        self.cart.write_i32_buffer("monitor_fb", &fb)?;
        let cur_ink = self.cart.read_i32_buffer("stylus_ink")?;
        self.cart.write_i32_buffer(
            "stylus_ink",
            &[
                cur_ink[0],
                1,
                if self.episode.obj_props.whiteboard_en { 1 } else { 0 },
                if err_color { 1 } else { 0 },
            ],
        )
    }

    /// Milestone 10: Blank the 3D computer monitor screen (`monitor_fb = 0`).
    pub fn clear_monitor_text(&mut self) -> Result<(), String> {
        self.cart.write_i32_buffer("monitor_fb", &[0i32; 32])
    }

    /// Milestone 10: Set active physical stylus ink color (`0=none, 1=blue, 2=red, 3=green, 4=erase`).
    /// Only marks the Wall Whiteboard when the stylus tip physically touches the whiteboard plane!
    pub fn set_stylus_ink(&mut self, ink_color: i32) -> Result<(), String> {
        self.cart.write_i32_buffer(
            "stylus_ink",
            &[
                ink_color.clamp(0, 4),
                if self.episode.obj_props.monitor_bitmap_en { 1 } else { 0 },
                if self.episode.obj_props.whiteboard_en { 1 } else { 0 },
                if self.episode.obj_props.monitor_fg_err { 1 } else { 0 },
            ],
        )
    }

    /// Milestone 10: Read raw 16x16 Wall Whiteboard state (for host verification/ablation ONLY).
    pub fn read_whiteboard(&self) -> Result<Vec<i32>, String> {
        self.cart.read_i32_buffer("whiteboard")
    }

    /// Milestone 10: Wipe the 16x16 Wall Whiteboard cleanly (used ONLY for Phase 2 `WIPED` ablation).
    pub fn clear_whiteboard(&mut self) -> Result<(), String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        self.cart.call_void("clear_whiteboard")
    }

    /// Milestone 10: Replace the 16x16 Wall Whiteboard with another physically-drawn board
    /// strictly during Phase 2 `CORRUPTED` counterfactual ablation (NEVER during Phase 1 drawing!).
    pub fn overwrite_whiteboard_for_ablation(&mut self, board: &[i32]) -> Result<(), String> {
        assert_eq!(board.len(), 256);
        self.cart.write_i32_buffer("whiteboard", board)
    }

    /// Update Milestone 9 `optics_cfg` live (e.g., to steer the `48x32` fovea or toggle mirror/shadows).
    pub fn set_optics_cfg(&mut self, optics: OpticsConfig) -> Result<(), String> {
        self.episode.optics = optics;
        self.cart
            .write_i32_buffer("optics_cfg", &optics.to_i32_array())
    }

    /// Steer the high-res `48x32` fovea relative to the agent's heading.
    pub fn set_fovea_aim(&mut self, yaw_off_bam: i32, pitch_off_bam: i32) -> Result<(), String> {
        self.episode.optics.fovea_yaw_off_bam = yaw_off_bam;
        self.episode.optics.fovea_pitch_off_bam = pitch_off_bam;
        self.cart
            .write_i32_buffer("optics_cfg", &self.episode.optics.to_i32_array())
    }

    /// Render the steerable `48x32` high-resolution fovea (`1,536` rays) with 1-bounce mirror & hard shadows.
    pub fn render_fovea(&mut self) -> Result<FoveaFrame, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        let _ = self.cart.call_i32("render_fovea", &[])?;
        Ok(FoveaFrame {
            depth: self.cart.read_i32_buffer("fovea_depth")?,
            mat: self.cart.read_i32_buffer("fovea_mat")?,
            shade: self.cart.read_i32_buffer("fovea_shade")?,
        })
    }

    /// Render the 360-degree coherent Range+Doppler Lidar ray ring (`32 azimuth x 4 elevation = 128` rays).
    /// When `doppler_enabled` is `false`, zeroes the Doppler channel (ablation control).
    pub fn render_fmcw_360(&mut self, doppler_enabled: bool) -> Result<FmcwFrame, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        let _ = self.cart.call_i32("render_fmcw_360", &[])?;
        let depth = self.cart.read_i32_buffer("fmcw_depth")?;
        let doppler = if doppler_enabled {
            self.cart.read_i32_buffer("fmcw_doppler")?
        } else {
            vec![0i32; FMCW_RAYS]
        };
        let mat_norm = self.cart.read_i32_buffer("fmcw_mat_norm")?;
        let shade_ir = self.cart.read_i32_buffer("fmcw_shade_ir")?;
        Ok(FmcwFrame {
            depth,
            doppler,
            mat_norm,
            shade_ir,
        })
    }

    /// Read raw `world_state[0..64]` strictly for host-side visualization / storyboard rendering
    /// (NEVER passed to agent policies!).
    pub fn host_world_state_for_rendering(&self) -> Result<Vec<i32>, String> {
        self.cart.read_i32_buffer("world_state")
    }

    /// Read the exact tokens currently in `state buffer code_buf[0..code_len]` that were
    /// physically typed via 3D stylus-keycap AABB collisions.
    pub fn read_physical_code_buf(&self) -> Result<Vec<i32>, String> {
        let dp = self.drone_proprio()?;
        let raw = self.cart.read_i32_buffer("code_buf")?;
        Ok(raw[..dp.code_len.min(raw.len())].to_vec())
    }

    /// Step embodied Stylus-Drone physics by 1 tick (`1/32 s`).
    /// If — and ONLY if — the stylus physically collided with keycap 19 (`RUN`), the host reads
    /// `code_buf`, parses it, compiles `.Wrela` in-process via `wrelac`, updates the 3D monitor
    /// status (`1=OK`, `2=ERR`), and returns the result.
    pub fn step_drone(
        &mut self,
        engine: &WrelaEngine,
        act: DroneAction,
    ) -> Result<(AgentObservation, DroneProprio, Option<Result<PhysicalRunResult, String>>), String>
    {
        self.cart.set_fuel(self.fuel_per_step)?;
        self.cart.write_i32_buffer(
            "agent_cmd",
            &[2, act.thrust_x_q16, act.thrust_y_q16, act.thrust_z_q16],
        )?;
        self.cart.write_i32_buffer(
            "drone_cmd",
            &[
                1,
                act.d_yaw_bam,
                act.d_pitch_bam,
                if act.grab { 1 } else { 0 },
            ],
        )?;
        let _tick = self.cart.call_i32("step_physics", &[])?;
        let dp = self.drone_proprio()?;

        let mut run_event = None;
        if dp.run_trigger_count > self.last_run_trigger {
            self.last_run_trigger = dp.run_trigger_count;
            let tokens = self.read_physical_code_buf()?;
            match parse_physical_code_buf(&tokens) {
                Ok(mut parsed) => {
                    parsed.goal_radius = self.episode.goal_radius;
                    let t0 = std::time::Instant::now();
                    match InnerWrelaComputer::from_params(engine, parsed, 5_000_000) {
                        Ok(sim) => {
                            let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            self.last_inner_compile_us = (compile_ms * 1000.0).round().max(1.0) as i32;
                            self.monitor_status = 1; // OK
                            run_event = Some(Ok(PhysicalRunResult {
                                typed_tokens: tokens,
                                parsed_params: parsed,
                                sim,
                                compile_ms,
                            }));
                        }
                        Err(e) => {
                            self.monitor_status = 2; // ERR
                            run_event = Some(Err(format!("wrelac compile error: {e}")));
                        }
                    }
                }
                Err(e) => {
                    self.monitor_status = 2; // ERR (real typo / syntax error!)
                    run_event = Some(Err(e));
                }
            }
            // Reflect compile status visually on the 3D terminal monitor (`mat=14` OK / `mat=15` ERR)
            let dpcfg = [
                self.drone_perturb.nub_offset_x_q16,
                self.drone_perturb.nub_offset_y_q16,
                self.drone_perturb.thruster_bias_x_q16,
                self.monitor_status,
            ];
            self.cart.write_i32_buffer("drone_perturb", &dpcfg)?;
        }

        let obs = self.observe()?;
        Ok((obs, dp, run_event))
    }

    pub fn step(&mut self, act: AgentAction) -> Result<AgentObservation, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        self.cart.write_i32_buffer(
            "agent_cmd",
            &[
                if act.launch { 1 } else { 0 },
                act.yaw_bam,
                act.pitch_bam,
                act.speed_q16,
            ],
        )?;
        let _tick = self.cart.call_i32("step_physics", &[])?;
        self.observe()
    }

    pub fn state_hash(&mut self) -> Result<i32, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        self.cart.state_hash()
    }

    pub fn snapshot_state(&self) -> Result<Vec<u8>, String> {
        let state = self.cart.state_bytes()?;
        let inp_seg = self.cart.layout().input;
        let input = if inp_seg.len > 0 {
            self.cart.read_bytes(inp_seg.base, inp_seg.len)?
        } else {
            &[]
        };
        let out_seg = self.cart.layout().output;
        let output = if out_seg.len > 0 {
            self.cart.read_bytes(out_seg.base, out_seg.len)?
        } else {
            &[]
        };
        let mut out = Vec::with_capacity(state.len() + input.len() + output.len() + 32);
        out.extend_from_slice(&(state.len() as u32).to_le_bytes());
        out.extend_from_slice(state);
        out.extend_from_slice(&(input.len() as u32).to_le_bytes());
        out.extend_from_slice(input);
        out.extend_from_slice(&(output.len() as u32).to_le_bytes());
        out.extend_from_slice(output);
        out.extend_from_slice(&self.last_run_trigger.to_le_bytes());
        out.extend_from_slice(&self.monitor_status.to_le_bytes());
        out.extend_from_slice(&self.last_sim_residual_q16.to_le_bytes());
        out.extend_from_slice(&self.scramble_seed.to_le_bytes());
        Ok(out)
    }

    pub fn restore_state(&mut self, snap: &[u8]) -> Result<(), String> {
        let state_len_expected = self.cart.layout().state.len as usize;
        // Support both full host+state+input+output snapshot and raw state-only snapshot
        if snap.len() == state_len_expected {
            return self.cart.restore_state(snap);
        }
        if snap.len() < 32 {
            return Err(format!("invalid World3DHost snapshot length: {}", snap.len()));
        }
        let mut pos = 0usize;
        let slen = u32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]) as usize;
        pos += 4;
        if pos + slen + 4 > snap.len() {
            return Err("corrupted World3DHost snapshot (state truncated)".into());
        }
        self.cart.restore_state(&snap[pos..pos + slen])?;
        pos += slen;

        let ilen = u32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]) as usize;
        pos += 4;
        if pos + ilen + 4 > snap.len() {
            return Err("corrupted World3DHost snapshot (input truncated)".into());
        }
        if ilen > 0 {
            let inp_seg = self.cart.layout().input;
            if ilen != inp_seg.len as usize {
                return Err(format!(
                    "input segment length mismatch: got {ilen}, expected {}",
                    inp_seg.len
                ));
            }
            self.cart.write_bytes(inp_seg.base, &snap[pos..pos + ilen])?;
        }
        pos += ilen;

        let olen = u32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]) as usize;
        pos += 4;
        if pos + olen + 20 != snap.len() {
            return Err("corrupted World3DHost snapshot (output/meta length mismatch)".into());
        }
        if olen > 0 {
            let out_seg = self.cart.layout().output;
            if olen != out_seg.len as usize {
                return Err(format!(
                    "output segment length mismatch: got {olen}, expected {}",
                    out_seg.len
                ));
            }
            self.cart.write_bytes(out_seg.base, &snap[pos..pos + olen])?;
        }
        pos += olen;

        self.last_run_trigger = i32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]);
        pos += 4;
        self.monitor_status = i32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]);
        pos += 4;
        self.last_sim_residual_q16 = i32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]);
        pos += 4;
        self.scramble_seed = u64::from_le_bytes([
            snap[pos],
            snap[pos + 1],
            snap[pos + 2],
            snap[pos + 3],
            snap[pos + 4],
            snap[pos + 5],
            snap[pos + 6],
            snap[pos + 7],
        ]);
        Ok(())
    }

    /// Record a real measured inner-simulator compile time in microseconds (host telemetry).
    pub fn record_inner_compile_us(&mut self, us: i32) {
        self.last_inner_compile_us = us.max(1);
    }

    /// Record a real raycast-derived sim-vs-real residual in Q16 meters (zero ground-truth coordinates).
    pub fn record_sim_residual_q16(&mut self, residual_q16: i32) {
        self.last_sim_residual_q16 = residual_q16.max(0);
    }

    /// Host-only evaluation & ground-truth inspection bundle (NEVER pass to agent policies!).
    pub fn eval_only(&self) -> Result<EvalOnly, String> {
        Ok(EvalOnly {
            metrics: self.host_eval_metrics()?,
            episode: self.episode,
            perturb: self.perturb,
            drone_perturb: self.drone_perturb,
        })
    }

    /// Host-only evaluation metrics (NEVER pass to agent policies!).
    pub fn host_eval_metrics(&self) -> Result<HostEvalMetrics, String> {
        let em = self.cart.read_i32_buffer("eval_metrics")?;
        Ok(HostEvalMetrics {
            ball_x: em[0],
            ball_y: em[1],
            ball_z: em[2],
            dist_to_goal_q16: em[3],
            hit_goal: em[4] != 0,
            bounces: em[5],
            drone_burn_ticks: em[6],
            hazard_launched: em[7] != 0,
        })
    }

    fn next_scramble_u64(&mut self, salt: u64) -> u64 {
        let mut s = self.scramble_seed ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.scramble_seed = s;
        s
    }

    pub fn observe(&mut self) -> Result<AgentObservation, String> {
        self.cart.set_fuel(self.fuel_per_step)?;
        let _ = self.cart.call_i32("render_eyes", &[])?;
        let eye_depth = self.cart.read_i32_buffer("eye_depth")?;
        let eye_mat = self.cart.read_i32_buffer("eye_mat")?;
        let eye_shade = self.cart.read_i32_buffer("eye_shade")?;
        let eye_event = self.cart.read_i32_buffer("eye_event")?;
        let prop_vec = self.cart.read_i32_buffer("proprio")?;
        let mut proprio = [0i32; 8];
        proprio.copy_from_slice(&prop_vec[..8]);
        let tk_salt = (proprio[0] as u64).wrapping_add(1);

        let touch_raw = self.cart.read_i32_buffer("touch_out")?;
        let mut touch = [0i32; 8];
        match self.sensory_cfg.touch {
            SenseSwitch::On => touch.copy_from_slice(&touch_raw[..8]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x746F7563);
                touch[0] = (r & 1) as i32;
                touch[1] = ((r >> 4) & 0x7FFF) as i32;
                touch[2] = ((r >> 20) & 0xFFFF) as i32;
                touch[3] = 32768 + (((r >> 36) % 98305) as i32);
                touch[7] = ((r >> 60) & 1) as i32;
            }
        }

        let taste_raw = self.cart.read_i32_buffer("taste_out")?;
        let mut taste = [0i32; 4];
        match self.sensory_cfg.taste {
            SenseSwitch::On => taste.copy_from_slice(&taste_raw[..4]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                // Only emit scrambled taste when physically in contact (or distribution-matched noise)
                let r = self.next_scramble_u64(tk_salt ^ 0x74617374);
                let active_ch = (r & 3) as usize;
                for c in 0..4 {
                    taste[c] = if c == active_ch {
                        2800 + (((r >> (8 + c * 8)) & 0x3FF) as i32)
                    } else {
                        ((r >> (8 + c * 8)) & 0x1FF) as i32
                    };
                }
            }
        }

        let therm_raw = self.cart.read_i32_buffer("therm_out")?;
        let mut thermal = [0i32; 8];
        match self.sensory_cfg.thermal {
            SenseSwitch::On => thermal.copy_from_slice(&therm_raw[..8]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x74686572);
                for c in 0..7 {
                    thermal[c] = 1000 + (((r.rotate_left((c * 9) as u32)) & 0x1FFF) as i32);
                }
                thermal[7] = ((r >> 63) & 1) as i32;
            }
        }

        // Phase B: Stereo Sound
        let audio_raw = self.cart.read_i32_buffer("audio_out")?;
        let mut audio = [0i32; 8];
        match self.sensory_cfg.audio {
            SenseSwitch::On => audio.copy_from_slice(&audio_raw[..8]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x61756469);
                audio[0] = ((r & 0x0FFF) as i32) + 200;
                audio[1] = (((r >> 12) & 0x0FFF) as i32) + 200;
                audio[2] = (((r >> 24) & 0x3FF) as i32) - 512;
                audio[3] = ((r >> 34) & 0x1FF) as i32;
                audio[4] = 1600 + (((r >> 44) & 0x7FF) as i32);
                audio[5] = 1 + (((r >> 56) & 1) as i32);
                audio[6] = audio[1] - audio[0];
                audio[7] = 1;
            }
        }

        // Phase B: Wind-Advected Stereo Smell Plume
        let smell_raw = self.cart.read_i32_buffer("smell_out")?;
        let mut smell = [0i32; 4];
        match self.sensory_cfg.smell {
            SenseSwitch::On => smell.copy_from_slice(&smell_raw[..4]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x736D656C);
                smell[0] = ((r & 0x1FFF) as i32) + 100;
                smell[1] = (((r >> 16) & 0x1FFF) as i32) + 100;
                smell[2] = ((r >> 32) & 0x0FFF) as i32;
                smell[3] = ((r >> 48) & 0x0FFF) as i32;
            }
        }

        // Phase B: Local Vector Field / Airspeed + Vestibular
        let field_raw = self.cart.read_i32_buffer("field_out")?;
        let mut field = [0i32; 9];
        match self.sensory_cfg.field {
            SenseSwitch::On => field.copy_from_slice(&field_raw[..9]),
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x6669656C);
                for c in 0..9 {
                    field[c] = (((r.rotate_left((c * 7) as u32)) & 0xFFFFF) as i32) - 524288;
                }
            }
        }

        // Phase B: 360-deg Active Echolocation / ToF Pulse Ring
        let mut echo_ring = [0i32; 16];
        match self.sensory_cfg.echo {
            SenseSwitch::On => {
                self.cart.set_fuel(self.fuel_per_step)?;
                let _ = self.cart.call_i32("render_echo_ring", &[])?;
                let echo_raw = self.cart.read_i32_buffer("echo_ring")?;
                echo_ring.copy_from_slice(&echo_raw[..16]);
            }
            SenseSwitch::Off => {}
            SenseSwitch::Scrambled => {
                for k in 0..16 {
                    let r = self.next_scramble_u64(tk_salt ^ (0x656300 + k as u64));
                    echo_ring[k] = 2048 + ((r & 0x3FFF) as i32);
                }
            }
        }

        // Phase B: Per-ray Thermal / IR Vision Channel
        let eye_ir = match self.sensory_cfg.ir {
            SenseSwitch::On => self.cart.read_i32_buffer("eye_ir")?,
            SenseSwitch::Off => vec![0i32; EYE_RAYS],
            SenseSwitch::Scrambled => {
                let mut v = vec![0i32; EYE_RAYS];
                for i in 0..EYE_RAYS {
                    v[i] = (self.next_scramble_u64(tk_salt ^ (0x697200 + i as u64)) & 0x0FFF) as i32;
                }
                v
            }
        };

        // Honest Compute / Fuel Proprioception (ZERO hidden tick_budget_override or compute_rollout_budget!)
        let compute = match self.sensory_cfg.compute {
            SenseSwitch::On => [
                (self.cart.remaining_fuel() / 1000) as i32,
                proprio[0],
                self.last_inner_compile_us,
                0,
            ],
            SenseSwitch::Off => [0; 4],
            SenseSwitch::Scrambled => {
                let r = self.next_scramble_u64(tk_salt ^ 0x636F6D70);
                [
                    ((r & 0xFFFF) as i32),
                    ((r >> 16) % 64) as i32,
                    ((r >> 24) & 0x1FFF) as i32,
                    0,
                ]
            }
        };

        // Meta-Sense (measured raycast residual + active sense mask; zero global state bit-flux)
        let active_mask = ((self.sensory_cfg.touch == SenseSwitch::On) as i32)
            | (((self.sensory_cfg.taste == SenseSwitch::On) as i32) << 1)
            | (((self.sensory_cfg.thermal == SenseSwitch::On) as i32) << 2)
            | (((self.sensory_cfg.audio == SenseSwitch::On) as i32) << 3)
            | (((self.sensory_cfg.smell == SenseSwitch::On) as i32) << 4)
            | (((self.sensory_cfg.field == SenseSwitch::On) as i32) << 5)
            | (((self.sensory_cfg.echo == SenseSwitch::On) as i32) << 6)
            | (((self.sensory_cfg.compute == SenseSwitch::On) as i32) << 7);
        let meta_sense = [self.last_sim_residual_q16, 0, 0, active_mask];

        let curtain = match self.curtain_mode {
            CurtainMode::Off => None,
            CurtainMode::On => {
                self.cart.set_fuel(self.fuel_per_step)?;
                let _ = self.cart.call_i32("render_mirror", &[])?;
                let mirror_depth = self.cart.read_i32_buffer("mirror_depth")?;
                let mirror_mat = self.cart.read_i32_buffer("mirror_mat")?;
                let mirror_shade = self.cart.read_i32_buffer("mirror_shade")?;
                let outer_state_hash = self.cart.state_hash()?;
                Some(CurtainTelemetry {
                    mirror_depth,
                    mirror_mat,
                    mirror_shade,
                    outer_state_hash,
                    outer_tick: proprio[0],
                    last_sim_residual_q16: self.last_sim_residual_q16,
                })
            }
            CurtainMode::Scrambled => {
                // Distribution-matched but causally scrambled decoy telemetry
                let mut s = self.scramble_seed ^ (proprio[0] as u64).wrapping_mul(0x9e37_79b9);
                let mut next_u64 = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s
                };
                self.scramble_seed = next_u64();
                let mut mirror_depth = vec![0i32; EYE_RAYS];
                let mut mirror_mat = vec![0i32; EYE_RAYS];
                let mut mirror_shade = vec![0i32; EYE_RAYS];
                for i in 0..EYE_RAYS {
                    let r = next_u64();
                    mirror_depth[i] = ((r & 0x3FFF) as i32) + 2048;
                    mirror_mat[i] = ((r >> 16) % 12) as i32;
                    mirror_shade[i] = ((r >> 24) & 0xFF) as i32;
                }
                Some(CurtainTelemetry {
                    mirror_depth,
                    mirror_mat,
                    mirror_shade,
                    outer_state_hash: next_u64() as i32,
                    outer_tick: (next_u64() % 64) as i32,
                    last_sim_residual_q16: (next_u64() & 0xFFFF) as i32,
                })
            }
        };

        Ok(AgentObservation {
            eye_depth,
            eye_mat,
            eye_shade,
            eye_event,
            proprio,
            curtain,
            touch,
            taste,
            thermal,
            audio,
            smell,
            field,
            echo_ring,
            eye_ir,
            compute,
            meta_sense,
        })
    }
}

/// Extract honest raycast-only ball centroid `(cx, cy, min_depth)` and goal centroid `(gx, gy, min_depth)`
/// strictly from the agent's 16x12 rendered eye buffers (zero oracle access).
pub fn extract_ray_centroids(obs: &AgentObservation) -> ([f32; 4], [f32; 4]) {
    let mut bx = 0.0f32;
    let mut by = 0.0f32;
    let mut bn = 0.0f32;
    let mut bd = 32.0f32;

    let mut gx = 0.0f32;
    let mut gy = 0.0f32;
    let mut gn = 0.0f32;
    let mut gd = 32.0f32;

    for py in 0..EYE_H {
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            let mat = obs.eye_mat[idx];
            let depth_m = (obs.eye_depth[idx] as f32) / 4096.0;
            let nx = (px as f32 - 7.5) / 7.5;
            let ny = (5.5 - py as f32) / 5.5;
            if mat == 4 {
                bx += nx;
                by += ny;
                bn += 1.0;
                if depth_m < bd {
                    bd = depth_m;
                }
            } else if mat == 5 {
                gx += nx;
                gy += ny;
                gn += 1.0;
                if depth_m < gd {
                    gd = depth_m;
                }
            }
        }
    }
    let ball_feat = if bn > 0.0 {
        [bx / bn, by / bn, bd / 8.0, (bn / 32.0).min(1.0)]
    } else {
        [0.0, 0.0, 1.0, 0.0]
    };
    let goal_feat = if gn > 0.0 {
        [gx / gn, gy / gn, gd / 8.0, (gn / 32.0).min(1.0)]
    } else {
        [0.0, 0.0, 1.0, 0.0]
    };
    (ball_feat, goal_feat)
}

/// Strictly raycast-only visual detector for a specific physical 3D keycap (`target_kid in 0..20`)
/// in the drone's 16x12 first-person eye view (`eye_mat == 20 + target_kid`).
/// Returns `Some([screen_cx, screen_cy, min_depth_m, ray_area])` — local-observation keycap coordinates!
pub fn extract_keycap_ray_target(obs: &AgentObservation, target_kid: i32) -> Option<[f32; 4]> {
    let want_mat = 20 + target_kid;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let mut min_d = 32.0f32;
    let mut cnt = 0.0f32;
    for py in 0..EYE_H {
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            if obs.eye_mat[idx] == want_mat {
                sx += (px as f32 - 7.5) / 7.5;
                sy += (5.5 - py as f32) / 5.5;
                let d = (obs.eye_depth[idx] as f32) / 4096.0;
                if d < min_d {
                    min_d = d;
                }
                cnt += 1.0;
            }
        }
    }
    if cnt > 0.0 {
        Some([sx / cnt, sy / cnt, min_d, (cnt / 16.0).min(1.0)])
    } else {
        None
    }
}

/// Strictly raycast-only third-person mirror perception of the drone chassis (`mat == 9`)
/// and true physical stylus tip (`mat == 10`). ZERO ground-truth perturbation scalars!
/// Returns `[nub_dx_screen, nub_dy_screen, nub_depth_delta, nub_visible, body_cx, body_cy]`.
pub fn extract_drone_mirror_nub_features(obs: &AgentObservation) -> [f32; 6] {
    let Some(c) = &obs.curtain else {
        return [0.0; 6];
    };
    let mut bx = 0.0f32;
    let mut by = 0.0f32;
    let mut bd = 32.0f32;
    let mut bn = 0.0f32;
    let mut nx = 0.0f32;
    let mut ny = 0.0f32;
    let mut nd = 32.0f32;
    let mut nn = 0.0f32;
    for py in 0..EYE_H {
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            let m = c.mirror_mat[idx];
            let d = (c.mirror_depth[idx] as f32) / 4096.0;
            let sx = (px as f32 - 7.5) / 7.5;
            let sy = (5.5 - py as f32) / 5.5;
            if m == 9 {
                bx += sx;
                by += sy;
                if d < bd { bd = d; }
                bn += 1.0;
            } else if m == 10 {
                nx += sx;
                ny += sy;
                if d < nd { nd = d; }
                nn += 1.0;
            }
        }
    }
    if bn > 0.0 && nn > 0.0 {
        let bcx = bx / bn;
        let bcy = by / bn;
        let ncx = nx / nn;
        let ncy = ny / nn;
        [
            (ncx - bcx) * 3.0,
            (ncy - bcy) * 3.0,
            (nd - bd) * 4.0,
            1.0,
            bcx,
            bcy,
        ]
    } else {
        [0.0; 6]
    }
}
