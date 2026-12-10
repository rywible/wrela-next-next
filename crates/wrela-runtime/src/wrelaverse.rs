//! Phase 3A — `WrelaVerse`: Procedural Parametric `.Wrela` World Generator.
//!
//! Compiles any procedural `WrelaVerseSpec` (or 24-token Architect Genome) into a
//! freestanding, pure-integer `.Wrela` WebAssembly cartridge verified by `wrelac --audit`
//! (`0 FP, 0 DIV/REM, 0 external imports`).
//!
//! Features 8 emergent local integer physics & causal rules:
//!   1. Universal force fields (gravity, wind, height shear, velocity-coupled lateral force, quad drag, updraft/buoyancy)
//!   2. Local thermal conduction & radiative coupling driving IR eye + 6-face hull thermal skin
//!   3. Emergent phase transitions (Ice+Heat -> Water; Water+Fire -> Steam + Extinguish Fire; Water+Cryo -> Ice)
//!   4. Impulse fracture (`fragility_q16` -> shatter Glass + loud acoustic impulse spike)
//!   5. Electrostatic / magnetic charge (`inv_r2_q16` Newton-Raphson LUT, 0 DIV)
//!   6. Decoupled optical/solid materials (transparent solid Glass, opaque passable Curtain, 1-bounce Mirror)
//!   7. Arbitrary wired causal circuit DAG (Sensors -> Gates incl. stateful Latch -> Actuators)
//!   8. Procedural body morphologies (`StandardQuad`, `HeavyCargoDrone`, `MicroAgileDrone`, `GroundRover`)
//!      and mid-episode sensor/actuator faults (`DeadThruster`, `SwappedXYAxes`, `BlindedRGB`, `DeadThermalFace`).

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrelac::{compile_in_memory, CompileOptions, CompileOutput, OptLevel};

use crate::{Cartridge, WrelaEngine};

pub const Q16: i32 = 65_536;
pub const MAX_ENTITIES: usize = 8;
pub const MAX_SENSORS: usize = 4;
pub const MAX_GATES: usize = 4;
pub const MAX_ACTUATORS: usize = 3;
pub const EYE_W: usize = 32;
pub const EYE_H: usize = 24;
pub const EYE_PIXELS: usize = EYE_W * EYE_H;
pub const ECHO_RAYS: usize = 16;

/// Architect Genome interface for Phase 3B Architect-vs-Scientist co-evolution.
pub const ARCHITECT_GENOME_LEN: usize = 24;
pub const ARCHITECT_GENOME_VOCAB: usize = 16;

#[inline]
pub fn m_to_q16(m: f32) -> i32 {
    (m * 65_536.0).round() as i32
}

#[inline]
pub fn q16_to_m(q: i32) -> f32 {
    (q as f32) / 65_536.0
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Solid = 0,
    Liquid = 1,
    Gas = 2,
    Shattered = 3,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChemTag {
    Neutral = 0,
    WaterH2O = 1,
    FirePlasma = 2,
    CryoLN2 = 3,
    GlassSiO2 = 4,
    MagIron = 5,
    CurtainCloth = 6,
    GoalBeacon = 7,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Morphology {
    StandardQuad = 0,
    HeavyCargoDrone = 1,
    MicroAgileDrone = 2,
    GroundRover = 3,
}

impl Morphology {
    pub fn name(self) -> &'static str {
        match self {
            Morphology::StandardQuad => "StandardQuad",
            Morphology::HeavyCargoDrone => "HeavyCargoDrone",
            Morphology::MicroAgileDrone => "MicroAgileDrone",
            Morphology::GroundRover => "GroundRover",
        }
    }

    pub fn from_id(id: usize) -> Self {
        match id % 4 {
            0 => Morphology::StandardQuad,
            1 => Morphology::HeavyCargoDrone,
            2 => Morphology::MicroAgileDrone,
            _ => Morphology::GroundRover,
        }
    }
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FaultKind {
    None = 0,
    DeadThruster = 1,
    SwappedXYAxes = 2,
    BlindedRGB = 3,
    DeadThermalFace = 4,
}

impl FaultKind {
    pub fn name(self) -> &'static str {
        match self {
            FaultKind::None => "None",
            FaultKind::DeadThruster => "DeadThruster",
            FaultKind::SwappedXYAxes => "SwappedXYAxes",
            FaultKind::BlindedRGB => "BlindedRGB",
            FaultKind::DeadThermalFace => "DeadThermalFace",
        }
    }

    pub fn from_id(id: usize) -> Self {
        match id % 5 {
            0 => FaultKind::None,
            1 => FaultKind::DeadThruster,
            2 => FaultKind::SwappedXYAxes,
            3 => FaultKind::BlindedRGB,
            _ => FaultKind::DeadThermalFace,
        }
    }
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorKind {
    Unused = 0,
    PressurePad = 1,
    Photocell = 2,
    Thermostat = 3,
    AcousticMic = 4,
    ChargeCoil = 5,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateKind {
    Direct = 0,
    Not = 1,
    And = 2,
    Or = 3,
    Xor = 4,
    Nand = 5,
    Latch = 6,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActuatorKind {
    Unused = 0,
    SlidingDoor = 1,
    WindFan = 2,
    Heater = 3,
    LightLamp = 4,
    Conveyor = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortalKind {
    OpenArch,
    WiredDoor,
    IceBarrier,
    GlassBarrier,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForceFieldSpec {
    pub gravity_y_q16: i32,
    pub wind_x_q16: i32,
    pub shear_z_q16: i32,
    pub vel_lat_k_q16: i32,
    pub quad_drag_q16: i32,
    pub buoyancy_q16: i32,
}

impl Default for ForceFieldSpec {
    fn default() -> Self {
        Self {
            gravity_y_q16: -642_253, // -9.8 m/s^2
            wind_x_q16: 0,
            shear_z_q16: 0,
            vel_lat_k_q16: 0,
            quad_drag_q16: 4_096,
            buoyancy_q16: 196_608, // +3.0 m/s^2 fire/gas updraft
        }
    }
}

/// Universal physical entity tuple (all fields Q16 fixed-point or integer enums).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntitySpec {
    pub active: bool,
    pub pos: [i32; 3],
    pub vel: [i32; 3],
    /// Q16 mass; `0` means static/anchored (e.g., fire emitter, ice wall, glass pane, fixed magnet).
    pub mass_q16: i32,
    /// Temperature in Q16 degrees C (`20°C = 1_310_720`, `0°C = 0`, `450°C = 29_491_200`).
    pub temp_q16: i32,
    pub phase: Phase,
    pub elasticity_q16: i32,
    pub friction_q16: i32,
    pub charge_q16: i32,
    pub opacity_q16: i32,
    pub fragility_q16: i32,
    pub chem_tag: ChemTag,
    pub radius_q16: i32,
}

impl Default for EntitySpec {
    fn default() -> Self {
        Self {
            active: false,
            pos: [0, m_to_q16(0.5), m_to_q16(2.0)],
            vel: [0, 0, 0],
            mass_q16: Q16,
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.50),
            friction_q16: m_to_q16(0.08),
            charge_q16: 0,
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::Neutral,
            radius_q16: m_to_q16(0.30),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PortalSpec {
    pub z_q16: i32,
    pub x0_q16: i32,
    pub x1_q16: i32,
    pub kind: PortalKind,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MirrorSpec {
    pub enabled: bool,
    pub x_q16: i32,
    pub z_q16: i32,
    pub half_w_q16: i32,
    /// `0` = wall normal along -Z (back wall mirror), `1` = side wall mirror along -X.
    pub normal_axis: i32,
}

impl Default for MirrorSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            x_q16: m_to_q16(2.4),
            z_q16: m_to_q16(3.6),
            half_w_q16: m_to_q16(1.1),
            normal_axis: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SensorSpec {
    pub kind: SensorKind,
    pub pos: [i32; 3],
    pub thresh_q16: i32,
}

impl Default for SensorSpec {
    fn default() -> Self {
        Self {
            kind: SensorKind::Unused,
            pos: [0, m_to_q16(0.2), m_to_q16(2.0)],
            thresh_q16: m_to_q16(0.5),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GateSpec {
    pub kind: GateKind,
    /// Input indices `0..4` = sensors `0..4`; `4..8` = prior gates `0..4`.
    pub in0: usize,
    pub in1: usize,
}

impl Default for GateSpec {
    fn default() -> Self {
        Self {
            kind: GateKind::Direct,
            in0: 0,
            in1: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ActuatorSpec {
    pub kind: ActuatorKind,
    pub gate_idx: usize,
    /// For `SlidingDoor`, portal index `0` or `1`; for spatial actuators, `(x, z)` location & param.
    pub target_idx: usize,
    pub pos: [i32; 3],
    pub param_q16: i32,
}

impl Default for ActuatorSpec {
    fn default() -> Self {
        Self {
            kind: ActuatorKind::Unused,
            gate_idx: 0,
            target_idx: 0,
            pos: [0, m_to_q16(0.5), m_to_q16(2.5)],
            param_q16: m_to_q16(2.5),
        }
    }
}

/// Complete specification of a freestanding procedural `WrelaVerse` universe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WrelaVerseSpec {
    pub seed: u64,
    pub label: String,
    /// `2` chambers (`z in [0, 8]`) or `3` chambers (`z in [0, 12]`).
    pub num_rooms: usize,
    pub portals: [PortalSpec; 2],
    pub forces: ForceFieldSpec,
    pub entities: [EntitySpec; MAX_ENTITIES],
    pub sensors: [SensorSpec; MAX_SENSORS],
    pub gates: [GateSpec; MAX_GATES],
    pub actuators: [ActuatorSpec; MAX_ACTUATORS],
    pub mirror: MirrorSpec,
    pub morphology: Morphology,
    pub fault: FaultKind,
    pub fault_tick: i32,
    pub start_pos: [i32; 3],
    pub start_yaw_bam: i32,
    pub goal_pos: [i32; 3],
    pub goal_radius_q16: i32,
    pub genome: [usize; ARCHITECT_GENOME_LEN],
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl WrelaVerseSpec {
    /// Construct a deterministic, solvable procedural `WrelaVerse` from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut st = seed ^ 0x517c_c1b7_2722_0a95;
        let mut g = [0usize; ARCHITECT_GENOME_LEN];
        for slot in &mut g {
            *slot = (splitmix64(&mut st) as usize) % ARCHITECT_GENOME_VOCAB;
        }
        let mut spec = Self::from_genome(&g);
        spec.seed = seed;
        spec.label = format!("WrelaVerse-seed-{seed}");
        spec
    }

    /// Bijective Architect Genome decoder (`24` tokens in `0..16` -> guaranteed well-formed,
    /// causally rich, physically solvable `WrelaVerseSpec`).
    pub fn from_genome(tokens: &[usize]) -> Self {
        let mut g = [0usize; ARCHITECT_GENOME_LEN];
        for i in 0..ARCHITECT_GENOME_LEN {
            g[i] = tokens.get(i).copied().unwrap_or(0) % ARCHITECT_GENOME_VOCAB;
        }

        let num_rooms = if (g[0] & 1) == 0 { 2 } else { 3 };
        let morph = Morphology::from_id(g[1] % 4);
        let fault = if g[2] < 6 {
            FaultKind::None
        } else {
            FaultKind::from_id(1 + (g[2] % 4))
        };
        let fault_tick = 12 + ((g[3] % 5) as i32) * 8;

        // Force field genome (g[4..8])
        let grav_table = [-425_984, -642_253, -819_200, -524_288]; // -6.5, -9.8, -12.5, -8.0 m/s^2
        let wind_table = [0, 163_840, -163_840, 229_376, -229_376, 98_304, -98_304, 0];
        let shear_table = [0, 0, 196_608, -196_608];
        let vel_lat_table = [0, 0, 32_768, -32_768];
        let drag_table = [2_048, 4_096, 8_192, 12_288];
        let forces = ForceFieldSpec {
            gravity_y_q16: grav_table[g[4] % 4],
            wind_x_q16: wind_table[g[5] % 8],
            shear_z_q16: shear_table[g[6] % 4],
            vel_lat_k_q16: vel_lat_table[(g[6] >> 2) % 4],
            quad_drag_q16: drag_table[g[7] % 4],
            buoyancy_q16: m_to_q16(2.8 + 0.4 * ((g[7] >> 2) % 4) as f32),
        };

        // Portal 0 (between Room 0 & Room 1 at z=4.0m) & Portal 1 (between Room 1 & Room 2 at z=8.0m)
        let p0_x_center = m_to_q16(((g[8] % 5) as f32 - 2.0) * 0.75);
        let p1_x_center = m_to_q16(((g[9] % 5) as f32 - 2.0) * 0.75);
        let p0_kind = match g[10] % 4 {
            0 => PortalKind::WiredDoor,
            1 => PortalKind::IceBarrier,
            2 => PortalKind::GlassBarrier,
            _ => PortalKind::WiredDoor,
        };
        let p1_kind = if num_rooms == 3 {
            match g[11] % 4 {
                0 => PortalKind::OpenArch,
                1 => PortalKind::WiredDoor,
                2 => PortalKind::GlassBarrier,
                _ => PortalKind::IceBarrier,
            }
        } else {
            PortalKind::OpenArch
        };
        let portals = [
            PortalSpec {
                z_q16: m_to_q16(4.0),
                x0_q16: p0_x_center - m_to_q16(0.85),
                x1_q16: p0_x_center + m_to_q16(0.85),
                kind: p0_kind,
            },
            PortalSpec {
                z_q16: m_to_q16(8.0),
                x0_q16: p1_x_center - m_to_q16(0.85),
                x1_q16: p1_x_center + m_to_q16(0.85),
                kind: p1_kind,
            },
        ];

        let mut entities: [EntitySpec; MAX_ENTITIES] = std::array::from_fn(|_| EntitySpec::default());
        let mut sensors = [SensorSpec::default(); MAX_SENSORS];
        let mut gates = [GateSpec::default(); MAX_GATES];
        let mut actuators = [ActuatorSpec::default(); MAX_ACTUATORS];

        let mut ei = 0usize;
        let mut push_ent = |e: EntitySpec| -> Option<usize> {
            if ei < MAX_ENTITIES {
                entities[ei] = e;
                let id = ei;
                ei += 1;
                Some(id)
            } else {
                None
            }
        };

        // 1. Place portal physical barriers (Ice / Glass) directly as universal entities!
        if p0_kind == PortalKind::IceBarrier {
            push_ent(EntitySpec {
                active: true,
                pos: [p0_x_center, m_to_q16(0.9), m_to_q16(4.0)],
                vel: [0, 0, 0],
                mass_q16: 0, // anchored solid ice wall until melted!
                temp_q16: m_to_q16(-10.0),
                phase: Phase::Solid,
                elasticity_q16: m_to_q16(0.2),
                friction_q16: m_to_q16(0.05),
                charge_q16: 0,
                opacity_q16: m_to_q16(0.85),
                fragility_q16: 0,
                chem_tag: ChemTag::WaterH2O,
                radius_q16: m_to_q16(0.82),
            });
        } else if p0_kind == PortalKind::GlassBarrier {
            push_ent(EntitySpec {
                active: true,
                pos: [p0_x_center, m_to_q16(0.9), m_to_q16(4.0)],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(20.0),
                phase: Phase::Solid,
                elasticity_q16: m_to_q16(0.3),
                friction_q16: m_to_q16(0.1),
                charge_q16: 0,
                opacity_q16: 0, // Transparent solid glass!
                fragility_q16: m_to_q16(3.2),
                chem_tag: ChemTag::GlassSiO2,
                radius_q16: m_to_q16(0.82),
            });
        }

        if num_rooms == 3 && p1_kind == PortalKind::IceBarrier {
            push_ent(EntitySpec {
                active: true,
                pos: [p1_x_center, m_to_q16(0.9), m_to_q16(8.0)],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(-8.0),
                phase: Phase::Solid,
                elasticity_q16: m_to_q16(0.2),
                friction_q16: m_to_q16(0.05),
                charge_q16: 0,
                opacity_q16: m_to_q16(0.85),
                fragility_q16: 0,
                chem_tag: ChemTag::WaterH2O,
                radius_q16: m_to_q16(0.82),
            });
        } else if num_rooms == 3 && p1_kind == PortalKind::GlassBarrier {
            push_ent(EntitySpec {
                active: true,
                pos: [p1_x_center, m_to_q16(0.9), m_to_q16(8.0)],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(20.0),
                phase: Phase::Solid,
                elasticity_q16: m_to_q16(0.3),
                friction_q16: m_to_q16(0.1),
                charge_q16: 0,
                opacity_q16: 0,
                fragility_q16: m_to_q16(3.2),
                chem_tag: ChemTag::GlassSiO2,
                radius_q16: m_to_q16(0.82),
            });
        }

        // 2. Place rich dynamic & environmental entities in Room 0 & Room 1 (driven by g[12..18])
        let has_fire = (g[12] % 3) != 0;
        let has_water_or_ice_orb = (g[13] % 3) != 0 || has_fire;
        let has_charge_pair = (g[14] % 2) == 0;
        let has_curtain = (g[15] % 3) == 0;
        let has_cryo = (g[15] % 4) == 1;

        if has_fire {
            let fx = m_to_q16(((g[12] % 5) as f32 - 2.0) * 0.9);
            let fz = if (g[12] & 8) != 0 { m_to_q16(5.6) } else { m_to_q16(2.5) };
            push_ent(EntitySpec {
                active: true,
                pos: [fx, m_to_q16(0.45), fz],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(460.0),
                phase: Phase::Gas,
                elasticity_q16: 0,
                friction_q16: 0,
                charge_q16: 0,
                opacity_q16: m_to_q16(0.6),
                fragility_q16: 0,
                chem_tag: ChemTag::FirePlasma,
                radius_q16: m_to_q16(0.48),
            });
        }

        if has_water_or_ice_orb {
            let wx = m_to_q16(((g[13] % 5) as f32 - 2.0) * 0.8);
            let start_as_ice = (g[13] & 4) != 0;
            push_ent(EntitySpec {
                active: true,
                pos: [wx, m_to_q16(0.42), m_to_q16(1.7)],
                vel: [0, 0, 0],
                mass_q16: m_to_q16(1.0),
                temp_q16: if start_as_ice { m_to_q16(-12.0) } else { m_to_q16(18.0) },
                phase: if start_as_ice { Phase::Solid } else { Phase::Liquid },
                elasticity_q16: m_to_q16(0.35),
                friction_q16: m_to_q16(0.06),
                charge_q16: 0,
                opacity_q16: m_to_q16(0.55),
                fragility_q16: 0,
                chem_tag: ChemTag::WaterH2O,
                radius_q16: m_to_q16(0.34),
            });
        }

        // Dynamic striker/magnetic iron sphere (always present in Room 0 for physical manipulation!)
        let q_sign = if (g[14] & 2) != 0 { 1 } else { -1 };
        let striker_x = m_to_q16((((g[14] >> 2) % 4) as f32 - 1.5) * 0.85);
        push_ent(EntitySpec {
            active: true,
            pos: [striker_x, m_to_q16(0.40), m_to_q16(1.35)],
            vel: [0, 0, 0],
            mass_q16: m_to_q16(1.8),
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.60),
            friction_q16: m_to_q16(0.05),
            charge_q16: if has_charge_pair { q_sign * m_to_q16(1.8) } else { 0 },
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::MagIron,
            radius_q16: m_to_q16(0.30),
        });

        if has_charge_pair {
            let anchor_sign = if (g[14] & 4) != 0 { q_sign } else { -q_sign };
            let ax = m_to_q16(((g[16] % 5) as f32 - 2.0) * 0.85);
            push_ent(EntitySpec {
                active: true,
                pos: [ax, m_to_q16(0.85), m_to_q16(2.9)],
                vel: [0, 0, 0],
                mass_q16: 0, // fixed electrostatic/magnetic monopole pillar
                temp_q16: m_to_q16(20.0),
                phase: Phase::Solid,
                elasticity_q16: m_to_q16(0.4),
                friction_q16: m_to_q16(0.1),
                charge_q16: anchor_sign * m_to_q16(2.4),
                opacity_q16: Q16,
                fragility_q16: 0,
                chem_tag: ChemTag::MagIron,
                radius_q16: m_to_q16(0.32),
            });
        }

        if has_curtain {
            push_ent(EntitySpec {
                active: true,
                pos: [m_to_q16(((g[15] % 3) as f32 - 1.0) * 1.1), m_to_q16(1.0), m_to_q16(2.3)],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(20.0),
                phase: Phase::Solid,
                elasticity_q16: 0,
                friction_q16: 0,
                charge_q16: 0,
                opacity_q16: Q16, // Opaque passable curtain!
                fragility_q16: 0,
                chem_tag: ChemTag::CurtainCloth,
                radius_q16: m_to_q16(0.70),
            });
        }

        if has_cryo {
            push_ent(EntitySpec {
                active: true,
                pos: [m_to_q16(-2.2), m_to_q16(0.40), m_to_q16(2.2)],
                vel: [0, 0, 0],
                mass_q16: 0,
                temp_q16: m_to_q16(-55.0),
                phase: Phase::Solid,
                elasticity_q16: 0,
                friction_q16: 0,
                charge_q16: 0,
                opacity_q16: Q16,
                fragility_q16: 0,
                chem_tag: ChemTag::CryoLN2,
                radius_q16: m_to_q16(0.36),
            });
        }

        // 3. Procedural Wired Causal Circuit DAG (Sensors g[17..19] -> Gates g[19..21] -> Actuators g[21..23])
        let s0_kind = match g[17] % 5 {
            0 => SensorKind::PressurePad,
            1 => SensorKind::Photocell,
            2 => SensorKind::Thermostat,
            3 => SensorKind::AcousticMic,
            _ => SensorKind::ChargeCoil,
        };
        let s1_kind = match g[18] % 5 {
            0 => SensorKind::PressurePad,
            1 => SensorKind::AcousticMic,
            2 => SensorKind::ChargeCoil,
            3 => SensorKind::Thermostat,
            _ => SensorKind::Photocell,
        };
        sensors[0] = SensorSpec {
            kind: s0_kind,
            pos: [m_to_q16(-1.5), m_to_q16(0.25), m_to_q16(2.2)],
            thresh_q16: match s0_kind {
                SensorKind::Thermostat => m_to_q16(45.0),
                SensorKind::AcousticMic => m_to_q16(0.35),
                SensorKind::Photocell => m_to_q16(0.30),
                _ => m_to_q16(0.50),
            },
        };
        sensors[1] = SensorSpec {
            kind: s1_kind,
            pos: [m_to_q16(1.5), m_to_q16(0.25), m_to_q16(2.2)],
            thresh_q16: match s1_kind {
                SensorKind::Thermostat => m_to_q16(45.0),
                SensorKind::AcousticMic => m_to_q16(0.35),
                SensorKind::Photocell => m_to_q16(0.30),
                _ => m_to_q16(0.50),
            },
        };
        sensors[2] = SensorSpec {
            kind: SensorKind::PressurePad,
            pos: [m_to_q16(0.0), m_to_q16(0.20), m_to_q16(5.8)],
            thresh_q16: m_to_q16(0.50),
        };

        // Ensure gate 0 spans all 4 mutually-exclusive switch lock combinations (S0-only, S1-only, AND, NOT, XOR, Latch)
        let (g0_kind, g0_in0, g0_in1) = match g[19] % 6 {
            0 => (GateKind::Direct, 0, 1), // S0=1 unlocks
            1 => (GateKind::Direct, 1, 0), // S1=1 unlocks (requires active probe to distinguish from S0!)
            2 => (GateKind::And, 0, 1),    // S0=1 AND S1=1 unlocks
            3 => (GateKind::Not, 0, 1),    // S0=0 unlocks
            4 => (GateKind::Xor, 0, 1),    // S0 != S1 unlocks
            _ => (GateKind::Latch, 0, 1),  // S0 latches open
        };
        gates[0] = GateSpec {
            kind: g0_kind,
            in0: g0_in0,
            in1: g0_in1,
        };
        let g1_kind = match g[20] % 5 {
            0 => GateKind::Direct,
            1 => GateKind::Or,
            2 => GateKind::Nand,
            3 => GateKind::And,
            _ => GateKind::Latch,
        };
        gates[1] = GateSpec {
            kind: g1_kind,
            in0: if g1_kind == GateKind::Direct { 2 } else { 4 }, // gate 0 feeds gate 1!
            in1: 2,
        };

        // Actuators: wire SlidingDoor(0) if portal 0 is WiredDoor, plus Heater/Fan/Lamp/Conveyor!
        let mut ai = 0usize;
        if p0_kind == PortalKind::WiredDoor {
            actuators[ai] = ActuatorSpec {
                kind: ActuatorKind::SlidingDoor,
                gate_idx: 0,
                target_idx: 0,
                pos: [p0_x_center, m_to_q16(1.0), m_to_q16(4.0)],
                param_q16: Q16,
            };
            ai += 1;
        } else if p0_kind == PortalKind::IceBarrier {
            // Provide a reachable wired Heater near the IceBarrier so it is always solvable!
            actuators[ai] = ActuatorSpec {
                kind: ActuatorKind::Heater,
                gate_idx: 0,
                target_idx: 0,
                pos: [p0_x_center, m_to_q16(0.6), m_to_q16(3.55)],
                param_q16: m_to_q16(140.0),
            };
            ai += 1;
        }
        if num_rooms == 3 && p1_kind == PortalKind::WiredDoor && ai < MAX_ACTUATORS {
            actuators[ai] = ActuatorSpec {
                kind: ActuatorKind::SlidingDoor,
                gate_idx: 1,
                target_idx: 1,
                pos: [p1_x_center, m_to_q16(1.0), m_to_q16(8.0)],
                param_q16: Q16,
            };
            ai += 1;
        }
        if ai < MAX_ACTUATORS {
            let extra_kind = match g[21] % 4 {
                0 => ActuatorKind::LightLamp,
                1 => ActuatorKind::WindFan,
                2 => ActuatorKind::Conveyor,
                _ => ActuatorKind::Heater,
            };
            actuators[ai] = ActuatorSpec {
                kind: extra_kind,
                gate_idx: if ai == 0 { 0 } else { 1 },
                target_idx: 0,
                pos: [m_to_q16(0.0), m_to_q16(0.5), m_to_q16(5.5)],
                param_q16: match extra_kind {
                    ActuatorKind::Heater => m_to_q16(130.0),
                    ActuatorKind::WindFan => m_to_q16(3.5),
                    ActuatorKind::Conveyor => m_to_q16(4.2),
                    _ => Q16,
                },
            };
        }

        // 4. Mirror panel (g[22]): mount on the SOLID partition wall opposite Portal 0 (never floating across an open doorway!)
        let mirror_x = if p0_x_center >= 0 { m_to_q16(-2.85) } else { m_to_q16(2.85) };
        let mirror = MirrorSpec {
            enabled: (g[22] % 2) == 0,
            x_q16: mirror_x,
            z_q16: m_to_q16(3.85),
            half_w_q16: m_to_q16(0.85),
            normal_axis: 0,
        };

        // 5. Start & Goal (always floor-accessible if GroundRover!)
        let start_y = if morph == Morphology::GroundRover {
            m_to_q16(0.32)
        } else {
            m_to_q16(0.95)
        };
        let goal_z = if num_rooms == 3 { m_to_q16(10.2) } else { m_to_q16(6.4) };
        let goal_x = m_to_q16(((g[23] % 5) as f32 - 2.0) * 0.85);
        let goal_y = if morph == Morphology::GroundRover {
            m_to_q16(0.35)
        } else {
            m_to_q16(0.45 + 0.25 * ((g[23] >> 2) % 3) as f32)
        };

        Self {
            seed: 0,
            label: "WrelaVerse-genome".to_string(),
            num_rooms,
            portals,
            forces,
            entities,
            sensors,
            gates,
            actuators,
            mirror,
            morphology: morph,
            fault,
            fault_tick,
            start_pos: [0, start_y, m_to_q16(0.85)],
            start_yaw_bam: 0,
            goal_pos: [goal_x, goal_y, goal_z],
            goal_radius_q16: m_to_q16(0.65),
            genome: g,
        }
    }

    pub fn to_genome(&self) -> Vec<usize> {
        self.genome.to_vec()
    }

    /// Curated Showcase World 1: Emergent Ice -> Water -> Extinguish Fire!
    pub fn showcase_ice_water_fire() -> Self {
        let mut s = Self::from_seed(3001);
        s.label = "1: ICE->WATER->EXTINGUISH FIRE".to_string();
        s.num_rooms = 2;
        s.morphology = Morphology::StandardQuad;
        s.fault = FaultKind::None;
        s.portals[0] = PortalSpec {
            z_q16: m_to_q16(4.0),
            x0_q16: m_to_q16(-0.9),
            x1_q16: m_to_q16(0.9),
            kind: PortalKind::OpenArch,
        };
        s.entities = std::array::from_fn(|_| EntitySpec::default());
        // Entity 0: Frozen Ice block (WATER_H2O, SOLID, -10C)
        s.entities[0] = EntitySpec {
            active: true,
            pos: [m_to_q16(-0.6), m_to_q16(0.42), m_to_q16(2.2)],
            vel: [0, 0, 0],
            mass_q16: m_to_q16(1.0),
            temp_q16: m_to_q16(-10.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.3),
            friction_q16: m_to_q16(0.04),
            charge_q16: 0,
            opacity_q16: m_to_q16(0.85),
            fragility_q16: 0,
            chem_tag: ChemTag::WaterH2O,
            radius_q16: m_to_q16(0.38),
        };
        // Entity 1: Active Fire emitter blocking corridor at z=4.3m!
        s.entities[1] = EntitySpec {
            active: true,
            pos: [m_to_q16(0.0), m_to_q16(0.50), m_to_q16(4.3)],
            vel: [0, 0, 0],
            mass_q16: 0,
            temp_q16: m_to_q16(480.0),
            phase: Phase::Gas,
            elasticity_q16: 0,
            friction_q16: 0,
            charge_q16: 0,
            opacity_q16: m_to_q16(0.6),
            fragility_q16: 0,
            chem_tag: ChemTag::FirePlasma,
            radius_q16: m_to_q16(0.58),
        };
        // Entity 2: Cryo pad on left (for testing re-freeze!)
        s.entities[2] = EntitySpec {
            active: true,
            pos: [m_to_q16(-2.4), m_to_q16(0.35), m_to_q16(2.2)],
            vel: [0, 0, 0],
            mass_q16: 0,
            temp_q16: m_to_q16(-60.0),
            phase: Phase::Solid,
            elasticity_q16: 0,
            friction_q16: 0,
            charge_q16: 0,
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::CryoLN2,
            radius_q16: m_to_q16(0.40),
        };
        s.sensors = [SensorSpec::default(); MAX_SENSORS];
        s.sensors[0] = SensorSpec {
            kind: SensorKind::Photocell,
            pos: [m_to_q16(1.4), m_to_q16(0.4), m_to_q16(3.5)],
            thresh_q16: m_to_q16(0.25),
        };
        s.sensors[1] = SensorSpec {
            kind: SensorKind::PressurePad,
            pos: [m_to_q16(1.3), m_to_q16(0.2), m_to_q16(1.8)],
            thresh_q16: m_to_q16(0.5),
        };
        s.gates = [GateSpec::default(); MAX_GATES];
        s.gates[0] = GateSpec { kind: GateKind::Direct, in0: 1, in1: 1 };
        s.actuators = [ActuatorSpec::default(); MAX_ACTUATORS];
        s.actuators[0] = ActuatorSpec {
            kind: ActuatorKind::Heater,
            gate_idx: 0,
            target_idx: 0,
            pos: [m_to_q16(-0.6), m_to_q16(0.45), m_to_q16(2.2)],
            param_q16: m_to_q16(160.0),
        };
        s.mirror.enabled = false;
        s.start_pos = [m_to_q16(0.0), m_to_q16(1.0), m_to_q16(0.9)];
        s.goal_pos = [m_to_q16(0.0), m_to_q16(0.6), m_to_q16(6.4)];
        s
    }

    /// Curated Showcase World 2: Glass Shatter -> AcousticMic -> Latch -> SlidingDoor!
    pub fn showcase_glass_acoustic_door() -> Self {
        let mut s = Self::from_seed(3002);
        s.label = "2: GLASS SHATTER->ACOUSTIC DOOR".to_string();
        s.num_rooms = 2;
        s.morphology = Morphology::HeavyCargoDrone;
        s.fault = FaultKind::None;
        s.portals[0] = PortalSpec {
            z_q16: m_to_q16(4.0),
            x0_q16: m_to_q16(-0.9),
            x1_q16: m_to_q16(0.9),
            kind: PortalKind::WiredDoor,
        };
        s.entities = std::array::from_fn(|_| EntitySpec::default());
        // Entity 0: Heavy iron striker ball
        s.entities[0] = EntitySpec {
            active: true,
            pos: [m_to_q16(-1.2), m_to_q16(0.45), m_to_q16(1.4)],
            vel: [0, 0, 0],
            mass_q16: m_to_q16(2.0),
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.55),
            friction_q16: m_to_q16(0.04),
            charge_q16: 0,
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::MagIron,
            radius_q16: m_to_q16(0.32),
        };
        // Entity 1: Transparent Solid Glass pane (opacity=0, solid=1, fragility=3.0)
        s.entities[1] = EntitySpec {
            active: true,
            pos: [m_to_q16(-1.2), m_to_q16(0.70), m_to_q16(2.8)],
            vel: [0, 0, 0],
            mass_q16: 0,
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.3),
            friction_q16: m_to_q16(0.1),
            charge_q16: 0,
            opacity_q16: 0, // Transparent!
            fragility_q16: m_to_q16(3.0),
            chem_tag: ChemTag::GlassSiO2,
            radius_q16: m_to_q16(0.65),
        };
        // Entity 2: Opaque passable Curtain on the right
        s.entities[2] = EntitySpec {
            active: true,
            pos: [m_to_q16(1.8), m_to_q16(0.90), m_to_q16(2.6)],
            vel: [0, 0, 0],
            mass_q16: 0,
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: 0,
            friction_q16: 0,
            charge_q16: 0,
            opacity_q16: Q16, // Opaque, passable!
            fragility_q16: 0,
            chem_tag: ChemTag::CurtainCloth,
            radius_q16: m_to_q16(0.65),
        };
        s.sensors = [SensorSpec::default(); MAX_SENSORS];
        s.sensors[0] = SensorSpec {
            kind: SensorKind::AcousticMic,
            pos: [m_to_q16(-0.5), m_to_q16(1.0), m_to_q16(3.2)],
            thresh_q16: m_to_q16(0.30),
        };
        s.gates = [GateSpec::default(); MAX_GATES];
        // Stateful RS Latch: shatter impulse latches door OPEN!
        s.gates[0] = GateSpec { kind: GateKind::Latch, in0: 0, in1: 3 };
        s.actuators = [ActuatorSpec::default(); MAX_ACTUATORS];
        s.actuators[0] = ActuatorSpec {
            kind: ActuatorKind::SlidingDoor,
            gate_idx: 0,
            target_idx: 0,
            pos: [0, m_to_q16(1.0), m_to_q16(4.0)],
            param_q16: Q16,
        };
        s.mirror = MirrorSpec {
            enabled: true,
            x_q16: m_to_q16(2.4),
            z_q16: m_to_q16(3.85),
            half_w_q16: m_to_q16(1.1),
            normal_axis: 0,
        };
        s.start_pos = [m_to_q16(-0.2), m_to_q16(1.05), m_to_q16(0.8)];
        s.goal_pos = [m_to_q16(0.0), m_to_q16(0.65), m_to_q16(6.2)];
        s
    }

    /// Curated Showcase World 3: Magnetic Charge Curve + Photocell Circuit!
    pub fn showcase_magnetic_photocell() -> Self {
        let mut s = Self::from_seed(3003);
        s.label = "3: MAGNETIC CHARGE + PHOTOCELL".to_string();
        s.num_rooms = 2;
        s.morphology = Morphology::MicroAgileDrone;
        s.fault = FaultKind::None;
        s.forces.gravity_y_q16 = -262_144; // low-g chamber (-4.0 m/s^2)
        s.forces.wind_x_q16 = 0;
        s.forces.shear_z_q16 = 0;
        s.forces.vel_lat_k_q16 = 0;
        s.forces.quad_drag_q16 = 1_024;
        s.portals[0] = PortalSpec {
            z_q16: m_to_q16(4.0),
            x0_q16: m_to_q16(-0.9),
            x1_q16: m_to_q16(0.9),
            kind: PortalKind::WiredDoor,
        };
        s.entities = std::array::from_fn(|_| EntitySpec::default());
        // Entity 0: Positively charged dynamic orb (+2.2 Q16)
        s.entities[0] = EntitySpec {
            active: true,
            pos: [m_to_q16(0.0), m_to_q16(0.80), m_to_q16(1.0)],
            vel: [0, 0, m_to_q16(3.2)],
            mass_q16: m_to_q16(1.0),
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.65),
            friction_q16: m_to_q16(0.02),
            charge_q16: m_to_q16(2.2),
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::MagIron,
            radius_q16: m_to_q16(0.28),
        };
        // Entity 1: Fixed negatively charged attractor pillar on +X (-3.0 Q16 -> pulls orb +X!)
        s.entities[1] = EntitySpec {
            active: true,
            pos: [m_to_q16(1.4), m_to_q16(0.80), m_to_q16(2.5)],
            vel: [0, 0, 0],
            mass_q16: 0,
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.4),
            friction_q16: m_to_q16(0.1),
            charge_q16: m_to_q16(-3.0),
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::MagIron,
            radius_q16: m_to_q16(0.35),
        };
        s.sensors = [SensorSpec::default(); MAX_SENSORS];
        s.sensors[0] = SensorSpec {
            kind: SensorKind::ChargeCoil,
            pos: [m_to_q16(1.1), m_to_q16(0.60), m_to_q16(2.7)],
            thresh_q16: m_to_q16(0.5),
        };
        s.sensors[1] = SensorSpec {
            kind: SensorKind::Photocell,
            pos: [m_to_q16(-1.5), m_to_q16(0.80), m_to_q16(2.5)],
            thresh_q16: m_to_q16(0.25),
        };
        s.gates = [GateSpec::default(); MAX_GATES];
        s.gates[0] = GateSpec { kind: GateKind::Direct, in0: 0, in1: 0 }; // ChargeCoil -> LightLamp!
        s.gates[1] = GateSpec { kind: GateKind::Direct, in0: 1, in1: 1 }; // Photocell -> SlidingDoor!
        s.actuators = [ActuatorSpec::default(); MAX_ACTUATORS];
        s.actuators[0] = ActuatorSpec {
            kind: ActuatorKind::LightLamp,
            gate_idx: 0,
            target_idx: 0,
            pos: [m_to_q16(-1.0), m_to_q16(1.2), m_to_q16(2.5)],
            param_q16: Q16,
        };
        s.actuators[1] = ActuatorSpec {
            kind: ActuatorKind::SlidingDoor,
            gate_idx: 1,
            target_idx: 0,
            pos: [0, m_to_q16(1.0), m_to_q16(4.0)],
            param_q16: Q16,
        };
        s.mirror.enabled = false;
        s.start_pos = [m_to_q16(-0.5), m_to_q16(1.1), m_to_q16(0.7)];
        s.goal_pos = [m_to_q16(0.4), m_to_q16(0.7), m_to_q16(6.3)];
        s
    }

    /// Curated Showcase World 4: GroundRover Multi-Room (3 Rooms + Conveyor + SwappedXYAxes Fault)!
    pub fn showcase_ground_rover_multiroom() -> Self {
        let mut s = Self::from_seed(3004);
        s.label = "4: GROUND ROVER 3-ROOM+CONVEYOR".to_string();
        s.num_rooms = 3;
        s.morphology = Morphology::GroundRover;
        s.fault = FaultKind::SwappedXYAxes;
        s.fault_tick = 24;
        s.portals[0] = PortalSpec {
            z_q16: m_to_q16(4.0),
            x0_q16: m_to_q16(-0.95),
            x1_q16: m_to_q16(0.95),
            kind: PortalKind::OpenArch,
        };
        s.portals[1] = PortalSpec {
            z_q16: m_to_q16(8.0),
            x0_q16: m_to_q16(-0.95),
            x1_q16: m_to_q16(0.95),
            kind: PortalKind::WiredDoor,
        };
        s.entities = std::array::from_fn(|_| EntitySpec::default());
        s.entities[0] = EntitySpec {
            active: true,
            pos: [m_to_q16(-1.5), m_to_q16(0.35), m_to_q16(5.4)],
            vel: [0, 0, 0],
            mass_q16: m_to_q16(1.2),
            temp_q16: m_to_q16(20.0),
            phase: Phase::Solid,
            elasticity_q16: m_to_q16(0.4),
            friction_q16: m_to_q16(0.08),
            charge_q16: 0,
            opacity_q16: Q16,
            fragility_q16: 0,
            chem_tag: ChemTag::MagIron,
            radius_q16: m_to_q16(0.32),
        };
        s.sensors = [SensorSpec::default(); MAX_SENSORS];
        s.sensors[0] = SensorSpec {
            kind: SensorKind::PressurePad,
            pos: [m_to_q16(0.0), m_to_q16(0.20), m_to_q16(5.8)],
            thresh_q16: m_to_q16(0.45),
        };
        s.gates = [GateSpec::default(); MAX_GATES];
        s.gates[0] = GateSpec { kind: GateKind::Latch, in0: 0, in1: 3 };
        s.actuators = [ActuatorSpec::default(); MAX_ACTUATORS];
        s.actuators[0] = ActuatorSpec {
            kind: ActuatorKind::SlidingDoor,
            gate_idx: 0,
            target_idx: 1,
            pos: [0, m_to_q16(0.9), m_to_q16(8.0)],
            param_q16: Q16,
        };
        s.actuators[1] = ActuatorSpec {
            kind: ActuatorKind::Conveyor,
            gate_idx: 0,
            target_idx: 0,
            pos: [0, m_to_q16(0.2), m_to_q16(6.5)],
            param_q16: m_to_q16(4.5),
        };
        s.mirror.enabled = false;
        s.start_pos = [0, m_to_q16(0.32), m_to_q16(1.0)];
        s.goal_pos = [0, m_to_q16(0.35), m_to_q16(10.0)];
        s
    }
}

/// Emit a freestanding, pure-integer `.Wrela` WASM universe cartridge for `spec`
/// (`0 FP, 0 DIV/REM, 0 external imports`).
pub fn emit_wrelaverse_wrela(spec: &WrelaVerseSpec) -> String {
    let max_z = if spec.num_rooms == 3 { 786_432 } else { 524_288 }; // 12.0 m or 8.0 m
    let p0_wired = if spec.portals[0].kind == PortalKind::WiredDoor { 1 } else { 0 };
    let p1_en = if spec.num_rooms == 3 { 1 } else { 0 };
    let p1_wired = if spec.num_rooms == 3 && spec.portals[1].kind == PortalKind::WiredDoor { 1 } else { 0 };

    // Build entity initialization statements
    let mut ent_init = String::new();
    for (i, e) in spec.entities.iter().enumerate() {
        let base = i * 16;
        let act = if e.active { 1 } else { 0 };
        ent_init.push_str(&format!(
            "    ent[{b0}]={act}; ent[{b1}]={px}; ent[{b2}]={py}; ent[{b3}]={pz};\n    ent[{b4}]={vx}; ent[{b5}]={vy}; ent[{b6}]={vz}; ent[{b7}]={m};\n    ent[{b8}]={t}; ent[{b9}]={ph}; ent[{b10}]={el}; ent[{b11}]={fr};\n    ent[{b12}]={ch}; ent[{b13}]={op}; ent[{b14}]={fg}; ent[{b15}]={cm};\n    ent_r[{i}]={r};\n",
            b0 = base, b1 = base + 1, b2 = base + 2, b3 = base + 3,
            b4 = base + 4, b5 = base + 5, b6 = base + 6, b7 = base + 7,
            b8 = base + 8, b9 = base + 9, b10 = base + 10, b11 = base + 11,
            b12 = base + 12, b13 = base + 13, b14 = base + 14, b15 = base + 15,
            act = act, px = e.pos[0], py = e.pos[1], pz = e.pos[2],
            vx = e.vel[0], vy = e.vel[1], vz = e.vel[2], m = e.mass_q16,
            t = e.temp_q16, ph = e.phase as i32, el = e.elasticity_q16, fr = e.friction_q16,
            ch = e.charge_q16, op = e.opacity_q16, fg = e.fragility_q16, cm = e.chem_tag as i32,
            i = i, r = e.radius_q16,
        ));
    }

    // Pre-extract lamp & heater spatial coordinates from spec actuators (for 1-tick feedback to Photocell/Thermostat)
    let (mut init_lamp_x, mut init_lamp_z) = (0i32, 163_840i32);
    let (mut init_heat_x, mut init_heat_z) = (0i32, 163_840i32);
    for a in &spec.actuators {
        if a.kind == ActuatorKind::LightLamp {
            init_lamp_x = a.pos[0];
            init_lamp_z = a.pos[2];
        } else if a.kind == ActuatorKind::Heater {
            init_heat_x = a.pos[0];
            init_heat_z = a.pos[2];
        }
    }

    // Build sensor evaluation statements (purely local field queries — zero bare blocks!)
    let mut sens_code = String::new();
    let mut sens_vis_code = String::new();
    for (si, s) in spec.sensors.iter().enumerate() {
        let (sx, sy, sz, th) = (s.pos[0], s.pos[1], s.pos[2], s.thresh_q16);
        sens_vis_code.push_str(&format!(
            "    let vdx_{si}: i32 = dr[0] - {sx}; let vdz_{si}: i32 = dr[2] - {sz};\n\
             sens_bus[{}] = select(q16_mul(vdx_{si}, vdx_{si}) + q16_mul(vdz_{si}, vdz_{si}) < 802816, sens_val[{si}], 0);\n",
            20 + si
        ));
        sens_code.push_str(&format!("    let mut sv_{si}: i32 = manual_sens[{si}];\n"));
        match s.kind {
            SensorKind::Unused => {}
            SensorKind::PressurePad => {
                sens_code.push_str(&format!(
                    "    if abs_i32(dr[0] - {sx}) < 42598 && abs_i32(dr[2] - {sz}) < 42598 && dr[1] < 45875 {{ sv_{si} = 1; }}\n\
                     let mut sk_{si}: i32 = 0;\n\
                     while sk_{si} < 8 {{\n\
                        let kb: i32 = sk_{si} << 4;\n\
                        if ent[kb] != 0 && ent[kb + 7] >= {th} && ent[kb + 9] != 3 {{\n\
                            if abs_i32(ent[kb + 1] - {sx}) < 45875 && abs_i32(ent[kb + 3] - {sz}) < 45875 && ent[kb + 2] < 49152 {{ sv_{si} = 1; }}\n\
                        }}\n\
                        sk_{si} += 1;\n\
                     }}\n"
                ));
            }
            SensorKind::Photocell => {
                sens_code.push_str(&format!(
                    "    let mut lum_{si}: i32 = 0;\n\
                     let mut sk_{si}: i32 = 0;\n\
                     while sk_{si} < 8 {{\n\
                        let kb: i32 = sk_{si} << 4;\n\
                        if ent[kb] != 0 && ent[kb + 15] == 2 && ent[kb + 9] == 2 {{\n\
                            let dx: i32 = ent[kb + 1] - {sx}; let dz: i32 = ent[kb + 3] - {sz};\n\
                            let d2: i32 = q16_mul(dx, dx) + q16_mul(dz, dz) + 16384;\n\
                            if ray_clear_opaque(ent[kb + 1], ent[kb + 3], {sx}, {sz}) != 0 {{\n\
                                lum_{si} = lum_{si} + (inv_q16(d2) << 2);\n\
                            }}\n\
                        }}\n\
                        sk_{si} += 1;\n\
                     }}\n\
                     if lamp_on != 0 {{\n\
                        let dx: i32 = lamp_x - {sx}; let dz: i32 = lamp_z - {sz};\n\
                        let d2: i32 = q16_mul(dx, dx) + q16_mul(dz, dz) + 16384;\n\
                        if ray_clear_opaque(lamp_x, lamp_z, {sx}, {sz}) != 0 {{\n\
                            lum_{si} = lum_{si} + (inv_q16(d2) << 2);\n\
                        }}\n\
                     }}\n\
                     if lum_{si} >= {th} {{ sv_{si} = 1; }}\n"
                ));
            }
            SensorKind::Thermostat => {
                sens_code.push_str(&format!(
                    "    let mut tloc_{si}: i32 = 1310720;\n\
                     let mut sk_{si}: i32 = 0;\n\
                     while sk_{si} < 8 {{\n\
                        let kb: i32 = sk_{si} << 4;\n\
                        if ent[kb] != 0 && ent[kb + 9] != 3 {{\n\
                            let dx: i32 = ent[kb + 1] - {sx}; let dz: i32 = ent[kb + 3] - {sz};\n\
                            let d2: i32 = q16_mul(dx, dx) + q16_mul(dz, dz);\n\
                            if d2 < 262144 && ent[kb + 8] > tloc_{si} {{ tloc_{si} = ent[kb + 8]; }}\n\
                        }}\n\
                        sk_{si} += 1;\n\
                     }}\n\
                     if heater_on != 0 {{\n\
                        let dx: i32 = heater_x - {sx}; let dz: i32 = heater_z - {sz};\n\
                        if q16_mul(dx, dx) + q16_mul(dz, dz) < 262144 {{ tloc_{si} = 7864320; }}\n\
                     }}\n\
                     if tloc_{si} >= {th} {{ sv_{si} = 1; }}\n"
                ));
            }
            SensorKind::AcousticMic => {
                sens_code.push_str(&format!(
                    "    if meta[2] >= {th} {{\n\
                        let dx: i32 = meta[0] - {sx}; let dz: i32 = meta[1] - {sz};\n\
                        if q16_mul(dx, dx) + q16_mul(dz, dz) < 1048576 {{ sv_{si} = 1; }}\n\
                    }}\n"
                ));
            }
            SensorKind::ChargeCoil => {
                sens_code.push_str(&format!(
                    "    let mut sk_{si}: i32 = 0;\n\
                     while sk_{si} < 8 {{\n\
                        let kb: i32 = sk_{si} << 4;\n\
                        if ent[kb] != 0 && ent[kb + 7] > 0 && abs_i32(ent[kb + 12]) >= {th} {{\n\
                            let dx: i32 = ent[kb + 1] - {sx}; let dy: i32 = ent[kb + 2] - {sy}; let dz: i32 = ent[kb + 3] - {sz};\n\
                            if q16_mul(dx, dx) + q16_mul(dy, dy) + q16_mul(dz, dz) < 163840 {{ sv_{si} = 1; }}\n\
                        }}\n\
                        sk_{si} += 1;\n\
                     }}\n"
                ));
            }
        }
        sens_code.push_str(&format!("    sens_val[{si}] = sv_{si};\n"));
    }

    // Build gate DAG evaluation statements
    let mut gate_code = String::new();
    for (gi, g) in spec.gates.iter().enumerate() {
        let rd = |idx: usize| -> String {
            if idx < MAX_SENSORS {
                format!("sens_val[{idx}]")
            } else {
                format!("gate_val[{}]", (idx - MAX_SENSORS).min(MAX_GATES - 1))
            }
        };
        let a = rd(g.in0);
        let b = rd(g.in1);
        match g.kind {
            GateKind::Direct => gate_code.push_str(&format!("    gate_val[{gi}] = {a};\n")),
            GateKind::Not => gate_code.push_str(&format!("    gate_val[{gi}] = 1 - {a};\n")),
            GateKind::And => gate_code.push_str(&format!("    gate_val[{gi}] = {a} & {b};\n")),
            GateKind::Or => gate_code.push_str(&format!("    gate_val[{gi}] = {a} | {b};\n")),
            GateKind::Xor => gate_code.push_str(&format!("    gate_val[{gi}] = {a} ^ {b};\n")),
            GateKind::Nand => gate_code.push_str(&format!("    gate_val[{gi}] = 1 - ({a} & {b});\n")),
            GateKind::Latch => gate_code.push_str(&format!(
                "    if {a} != 0 {{ latch_st[{gi}] = 1; }}\n    if {b} != 0 {{ latch_st[{gi}] = 0; }}\n    gate_val[{gi}] = latch_st[{gi}];\n"
            )),
        }
    }

    // Build actuator execution statements
    let mut act_code = String::new();
    for a in &spec.actuators {
        let gidx = a.gate_idx.min(MAX_GATES - 1);
        match a.kind {
            ActuatorKind::Unused => {}
            ActuatorKind::SlidingDoor => {
                let dslot = a.target_idx.min(1);
                act_code.push_str(&format!("    door_open[{dslot}] = gate_val[{gidx}];\n"));
            }
            ActuatorKind::WindFan => {
                act_code.push_str(&format!(
                    "    if gate_val[{gidx}] != 0 {{ fan_ax = fan_ax + {}; }}\n",
                    a.param_q16
                ));
            }
            ActuatorKind::Heater => {
                act_code.push_str(&format!(
                    "    if gate_val[{gidx}] != 0 {{ heater_on = 1; heater_x = {}; heater_z = {}; heater_t = {}; }}\n",
                    a.pos[0], a.pos[2], a.param_q16
                ));
            }
            ActuatorKind::LightLamp => {
                act_code.push_str(&format!(
                    "    if gate_val[{gidx}] != 0 {{ lamp_on = 1; lamp_x = {}; lamp_z = {}; }}\n",
                    a.pos[0], a.pos[2]
                ));
            }
            ActuatorKind::Conveyor => {
                act_code.push_str(&format!(
                    "    if gate_val[{gidx}] != 0 {{ conv_on = 1; conv_x = {}; conv_z = {}; conv_az = {}; }}\n",
                    a.pos[0], a.pos[2], a.param_q16
                ));
            }
        }
    }

    let (morph_max_a, morph_mass) = match spec.morphology {
        Morphology::StandardQuad => (786_432, 65_536),    // 12 m/s^2, 1.0 kg
        Morphology::HeavyCargoDrone => (491_520, 163_840), // 7.5 m/s^2, 2.5 kg
        Morphology::MicroAgileDrone => (1_114_112, 32_768), // 17 m/s^2, 0.5 kg
        Morphology::GroundRover => (720_896, 131_072),    // 11 m/s^2 horiz only, 2.0 kg
    };

    format!(
        r#"// Autogenerated WrelaVerse Cartridge: {label} (seed={seed})
// Pure Integer Q16 Physics + 8 Local Causal Rules + Circuit DAG + 32x24 Raycaster
// 0 FP | 0 DIV/REM | 0 external imports

const ROOM_HALF_X: i32 = 262144;
const ROOM_MAX_Y: i32 = 196608;
const ROOM_MAX_Z: i32 = {max_z};
const AMBIENT_T: i32 = 1310720;  // 20.0 C
const MELT_T: i32 = 1638400;     // 25.0 C
const FREEZE_T: i32 = 0;         // 0.0 C

const P0_Z: i32 = {p0_z};
const P0_X0: i32 = {p0_x0};
const P0_X1: i32 = {p0_x1};
const P0_WIRED: i32 = {p0_wired};
const P1_EN: i32 = {p1_en};
const P1_Z: i32 = {p1_z};
const P1_X0: i32 = {p1_x0};
const P1_X1: i32 = {p1_x1};
const P1_WIRED: i32 = {p1_wired};

const GRAV_Y: i32 = {grav_y};
const WIND_X: i32 = {wind_x};
const SHEAR_Z: i32 = {shear_z};
const VEL_LAT_K: i32 = {vel_lat_k};
const DRAG_K: i32 = {drag_k};
const BUOY_Y: i32 = {buoy_y};

const MORPH_ID: i32 = {morph_id};
const MORPH_MAX_A: i32 = {morph_max_a};
const MORPH_MASS: i32 = {morph_mass};
const FAULT_KIND: i32 = {fault_kind};
const FAULT_TICK: i32 = {fault_tick};

const MIRROR_EN: i32 = {mirror_en};
const MIRROR_X: i32 = {mirror_x};
const MIRROR_Z: i32 = {mirror_z};
const MIRROR_HW: i32 = {mirror_hw};

const GOAL_X: i32 = {goal_x};
const GOAL_Y: i32 = {goal_y};
const GOAL_Z: i32 = {goal_z};
const GOAL_R: i32 = {goal_r};

// Persistent contiguous state segment (auto-exports state_ptr, state_len, state_hash!)
// dr[0..12]: x, y, z, vx, vy, vz, yaw_bam, holding_id (-1 or 0..7), tick, goal_reached, burn_ticks, contact_chem
state buffer dr[12]: i32;
// ent[8 * 16]: [0]=active, [1..4]=x,y,z, [4..7]=vx,vy,vz, [7]=mass, [8]=temp, [9]=phase,
//              [10]=elast, [11]=fric, [12]=charge, [13]=opacity, [14]=fragility, [15]=chem_tag
state buffer ent[128]: i32;
state buffer ent_r[8]: i32;
state buffer sens_val[4]: i32;
state buffer manual_sens[4]: i32;
state buffer gate_val[4]: i32;
state buffer latch_st[4]: i32;
state buffer door_open[2]: i32;
// meta[0..8]: [0]=sound_x, [1]=sound_z, [2]=sound_energy, [3]=lamp_on, [4]=heater_on, [5]=shatter_cnt, [6]=extinguish_cnt, [7]=melt_cnt
state buffer meta[8]: i32;

// Host-written action & active-probe inputs
// cmd_in[0..6]: [0]=ax, [1]=ay, [2]=az, [3]=d_yaw_bam, [4]=grab_flag, [5]=unused
input buffer cmd_in[6]: i32;
// probe_in[0..6]:
//   [0]=probe_kind (0=none, 1=push_ent, 2=toggle_sensor, 3=thermal_pulse, 4=drop_test_probe)
//   [1..5]=args
input buffer probe_in[6]: i32;

// Local multi-modal outputs (ZERO global oracle leakage!)
output buffer eye_rgb[768]: i32;   // packed 0x00RRGGBB per pixel (32x24)
output buffer eye_depth[768]: i32; // Q16 depth
output buffer eye_ir[768]: i32;    // Q16 thermal IR
output buffer echo_out[32]: i32;   // 16 rays x (depth_q16, mat_id)
output buffer sens_bus[24]: i32;   // [0..6]=therm_6face, [6..10]=touch(flag,force,chem,hold),
                                   // [10..12]=audio_LR, [12..14]=smell_LR, [14..20]=proprio, [20..24]=local_led_vis
output buffer eval_out[16]: i32;   // evaluation/verification readout (NEVER fed to agent policy!)

scratch buffer hit_buf[5]: i32;    // [0]=t_q16, [1]=rgb, [2]=ir, [3]=mat, [4]=extra

inline fn q16_mul(a: i32, b: i32) -> i32 {{
    return i32((i64(a) * i64(b)) >> 16);
}}

inline fn abs_i32(v: i32) -> i32 {{
    return select(v < 0, 0 - v, v);
}}

inline fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {{
    let a: i32 = select(v < lo, lo, v);
    return select(a > hi, hi, a);
}}

// Pure-integer Q16 reciprocal (0 DIV/REM!): 2 Newton-Raphson steps on normalized mantissa!
fn inv_q16(val: i32) -> i32 {{
    let neg: i32 = select(val < 0, 1, 0);
    let mut v: i32 = abs_i32(val);
    if v < 64 {{ v = 64; }}
    let mut sh: i32 = 0;
    while v >= 131072 {{
        v = v >> 1;
        sh += 1;
    }}
    while v < 65536 {{
        v = v << 1;
        sh -= 1;
    }}
    // v in [1.0, 2.0) Q16 -> initial guess r0 = 1.5 - 0.5*v
    let mut r: i32 = 98304 - (v >> 1);
    r = q16_mul(r, 131072 - q16_mul(v, r));
    r = q16_mul(r, 131072 - q16_mul(v, r));
    if sh > 0 {{
        r = r >> sh;
    }} else if sh < 0 {{
        let lsh: i32 = 0 - sh;
        if lsh > 14 {{ r = 1073741824; }} else {{ r = r << lsh; }}
    }}
    return select(neg != 0, 0 - r, r);
}}

// Pure-integer Q16 square root (0 DIV, 0 MUL): exact bit-by-bit restoring sqrt(x) << 8.
fn isqrt_q16(x: i32) -> i32 {{
    if x <= 0 {{ return 0; }}
    let mut res: i32 = 0;
    let mut bit: i32 = 1073741824;
    let mut rem: i32 = x;
    while bit > rem {{
        bit = bit >> 2;
    }}
    while bit != 0 {{
        if rem >= res + bit {{
            rem = rem - (res + bit);
            res = (res >> 1) + bit;
        }} else {{
            res = res >> 1;
        }}
        bit = bit >> 2;
    }}
    return res << 8;
}}

// Pure-integer Q16 sine on BAM [0..65536) (0 DIV/REM, max err < 0.0003!)
fn sin_bam(a: i32) -> i32 {{
    let u: i32 = a & 65535;
    let neg: i32 = select(u >= 32768, 1, 0);
    let h: i32 = select(neg != 0, u - 32768, u);
    let q: i32 = select(h >= 16384, 32768 - h, h);
    let t: i32 = q << 2;
    let t2: i32 = q16_mul(t, t);
    let s: i32 = q16_mul(t, 102944 - q16_mul(t2, 42120 - q16_mul(t2, 4712)));
    return select(neg != 0, 0 - s, s);
}}

inline fn cos_bam(a: i32) -> i32 {{
    return sin_bam(a + 16384);
}}

export fn reset_world() -> i32 {{
    dr[0] = {start_x};
    dr[1] = {start_y};
    dr[2] = {start_z};
    dr[3] = 0; dr[4] = 0; dr[5] = 0;
    dr[6] = {start_yaw};
    dr[7] = -1;
    dr[8] = 0; dr[9] = 0; dr[10] = 0; dr[11] = 0;
{ent_init}    sens_val[0] = 0; sens_val[1] = 0; sens_val[2] = 0; sens_val[3] = 0;
    manual_sens[0] = 0; manual_sens[1] = 0; manual_sens[2] = 0; manual_sens[3] = 0;
    gate_val[0] = 0; gate_val[1] = 0; gate_val[2] = 0; gate_val[3] = 0;
    latch_st[0] = 0; latch_st[1] = 0; latch_st[2] = 0; latch_st[3] = 0;
    door_open[0] = select(P0_WIRED != 0, 0, 1);
    door_open[1] = select(P1_WIRED != 0, 0, 1);
    meta[0] = 0; meta[1] = 0; meta[2] = 0; meta[3] = 0;
    meta[4] = 0; meta[5] = 0; meta[6] = 0; meta[7] = 0;
    return 0;
}}

// Active Experiment / Probe API (strictly local physical interventions!)
export fn apply_probe() -> i32 {{
    let kind: i32 = probe_in[0];
    if kind == 1 {{
        // PushEntity: ent_idx, ivx, ivy, ivz (local impulse transfer)
        let idx: i32 = clamp_i32(probe_in[1], 0, 7);
        let b: i32 = idx << 4;
        if ent[b] != 0 && ent[b + 7] > 0 {{
            ent[b + 4] = ent[b + 4] + probe_in[2];
            ent[b + 5] = ent[b + 5] + probe_in[3];
            ent[b + 6] = ent[b + 6] + probe_in[4];
            return 1;
        }}
        return 0;
    }} else if kind == 2 {{
        // ToggleManualSensor: sensor_idx, val (0/1) — physical switch probe!
        let si: i32 = clamp_i32(probe_in[1], 0, 3);
        manual_sens[si] = select(probe_in[2] != 0, 1, 0);
        return 1;
    }} else if kind == 3 {{
        // PulseHeatOrCryo: ent_idx, delta_temp_q16 (local thermal stylus contact!)
        let idx: i32 = clamp_i32(probe_in[1], 0, 7);
        let b: i32 = idx << 4;
        if ent[b] != 0 {{
            ent[b + 8] = ent[b + 8] + probe_in[2];
            return 1;
        }}
        return 0;
    }} else if kind == 4 {{
        // DropTestProbe: spawn/repurpose last entity slot [7] at drone pose with (vx, vy, vz, charge)
        let b: i32 = 7 << 4;
        ent[b] = 1;
        ent[b + 1] = dr[0];
        ent[b + 2] = dr[1];
        ent[b + 3] = dr[2] + 22938;
        ent[b + 4] = probe_in[1];
        ent[b + 5] = probe_in[2];
        ent[b + 6] = probe_in[3];
        ent[b + 7] = 65536;
        ent[b + 8] = AMBIENT_T;
        ent[b + 9] = 0;
        ent[b + 10] = 36045;
        ent[b + 11] = 2048;
        ent[b + 12] = probe_in[4];
        ent[b + 13] = 65536;
        ent[b + 14] = 0;
        ent[b + 15] = 5;
        ent_r[7] = 16384;
        return 1;
    }} else if kind == 5 {{
        // PushLiquidWater: strictly atomic liquid-only impulse (ONLY dynamic Liquid WaterH2O; never melts Ice or shatters Glass!)
        let mut pushed: i32 = 0;
        let mut wi: i32 = 0;
        while wi < 8 {{
            let wb: i32 = wi << 4;
            if ent[wb] != 0 && ent[wb + 7] > 0 && ent[wb + 9] == 1 && ent[wb + 15] == 1 {{
                ent[wb + 4] = ent[wb + 4] + probe_in[1];
                ent[wb + 5] = ent[wb + 5] + probe_in[2];
                ent[wb + 6] = ent[wb + 6] + probe_in[3];
                pushed = 1;
            }}
            wi += 1;
        }}
        return pushed;
    }}
    return 0;
}}

// 4-point segment opaque-curtain / solid-opaque occlusion check for Photocell (t = 1/5..4/5, 0 DIV!)
fn ray_clear_opaque(x0: i32, z0: i32, x1: i32, z1: i32) -> i32 {{
    let dx: i32 = x1 - x0;
    let dz: i32 = z1 - z0;
    let mut step: i32 = 1;
    while step <= 4 {{
        // Exact Q16 fractions: step * 13107 ~= step / 5
        let t_q16: i32 = step * 13107;
        let mx: i32 = x0 + q16_mul(dx, t_q16);
        let mz: i32 = z0 + q16_mul(dz, t_q16);
        let mut k: i32 = 0;
        while k < 8 {{
            let kb: i32 = k << 4;
            if ent[kb] != 0 && ent[kb + 9] != 3 && ent[kb + 13] >= 50000 && ent[kb + 15] == 6 {{
                let r: i32 = ent_r[k];
                if abs_i32(mx - ent[kb + 1]) < r && abs_i32(mz - ent[kb + 3]) < r {{
                    return 0;
                }}
            }}
            k += 1;
        }}
        step += 1;
    }}
    return 1;
}}

fn blocked_by_partition(x: i32, z_old: i32, z_new: i32, rad: i32) -> i32 {{
    // Check partition 0 at P0_Z (only block motion moving INTO/ACROSS the partition, never away from it!)
    let cross0_a: i32 = select((z_new > z_old && z_old <= P0_Z && z_new + rad >= P0_Z) || (z_new < z_old && z_old >= P0_Z && z_new - rad <= P0_Z), 1, 0);
    if cross0_a != 0 {{
        let in_gap0: i32 = select(x - rad >= P0_X0 && x + rad <= P0_X1, 1, 0);
        if in_gap0 == 0 || door_open[0] == 0 {{
            return P0_Z;
        }}
    }}
    if P1_EN != 0 {{
        let cross1_a: i32 = select((z_new > z_old && z_old <= P1_Z && z_new + rad >= P1_Z) || (z_new < z_old && z_old >= P1_Z && z_new - rad <= P1_Z), 1, 0);
        if cross1_a != 0 {{
            let in_gap1: i32 = select(x - rad >= P1_X0 && x + rad <= P1_X1, 1, 0);
            if in_gap1 == 0 || door_open[1] == 0 {{
                return P1_Z;
            }}
        }}
    }}
    return -1;
}}

export fn step_physics() -> i32 {{
    let tick: i32 = dr[8];
    let fault_on: i32 = select(FAULT_KIND != 0 && tick >= FAULT_TICK, 1, 0);

    // Decay acoustic impulse energy
    if meta[2] > 0 {{
        meta[2] = meta[2] - 10922;
        if meta[2] < 0 {{ meta[2] = 0; }}
    }}

    // 1. Evaluate Wired Causal Circuit DAG (Sensors -> Gates -> Actuators)
    let mut lamp_on: i32 = meta[3];
    let mut lamp_x: i32 = {init_lamp_x};
    let mut lamp_z: i32 = {init_lamp_z};
    let mut heater_on: i32 = meta[4];
    let mut heater_x: i32 = {init_heat_x};
    let mut heater_z: i32 = {init_heat_z};
    let mut heater_t: i32 = 7864320;
    let mut fan_ax: i32 = 0;
    let mut conv_on: i32 = 0;
    let mut conv_x: i32 = 0;
    let mut conv_z: i32 = 393216;
    let mut conv_az: i32 = 0;

    // Reset actuator outputs before DAG pass
    let prev_lamp_on: i32 = lamp_on;
    let prev_heater_on: i32 = heater_on;
    lamp_on = prev_lamp_on;
    heater_on = prev_heater_on;
{sens_code}{gate_code}    lamp_on = 0;
    heater_on = 0;
{act_code}    meta[3] = lamp_on;
    meta[4] = heater_on;

    // 2. Drone Body Morphology + Mid-Episode Fault Dynamics
    let mut cax: i32 = clamp_i32(cmd_in[0], 0 - MORPH_MAX_A, MORPH_MAX_A);
    let mut cay: i32 = clamp_i32(cmd_in[1], 0 - MORPH_MAX_A, MORPH_MAX_A);
    let mut caz: i32 = clamp_i32(cmd_in[2], 0 - MORPH_MAX_A, MORPH_MAX_A);
    if fault_on != 0 {{
        if FAULT_KIND == 1 {{
            // DeadThruster: +X thruster fails!
            if cax > 0 {{ cax = 0; }}
        }} else if FAULT_KIND == 2 {{
            // SwappedXYAxes: horizontal X and Z thrusters swap!
            let tmp: i32 = cax;
            cax = caz;
            caz = tmp;
        }}
    }}
    if MORPH_ID == 3 {{
        // GroundRover: zero vertical thrust; stays grounded on floor!
        cay = 0;
    }}
    // Active conveyor boosts grounded rover!
    if conv_on != 0 && dr[1] < 45875 {{
        if abs_i32(dr[0] - conv_x) < 98304 && abs_i32(dr[2] - conv_z) < 131072 {{
            caz = caz + conv_az;
        }}
    }}

    dr[6] = (dr[6] + cmd_in[3]) & 65535;
    let mut dvx: i32 = dr[3] + ((cax + (WIND_X >> 2) + (fan_ax >> 1)) >> 5);
    let mut dvy: i32 = dr[4] + (cay >> 5);
    let mut dvz: i32 = dr[5] + (caz >> 5);
    // Linear air/wheel damping (15/16)
    dvx = dvx - (dvx >> 4);
    dvy = dvy - (dvy >> 4);
    dvz = dvz - (dvz >> 4);
    if MORPH_ID == 3 {{
        dvy = 0;
    }}

    let old_dx: i32 = dr[0];
    let old_dz: i32 = dr[2];
    let mut ndx: i32 = clamp_i32(old_dx + (dvx >> 5), 19661 - ROOM_HALF_X, ROOM_HALF_X - 19661);
    let mut ndy: i32 = select(MORPH_ID == 3, 20972, clamp_i32(dr[1] + (dvy >> 5), 20972, ROOM_MAX_Y - 19661));
    let mut ndz: i32 = clamp_i32(old_dz + (dvz >> 5), 19661, ROOM_MAX_Z - 19661);

    let pblk: i32 = blocked_by_partition(ndx, old_dz, ndz, 19661);
    if pblk >= 0 {{
        ndz = old_dz;
        dvz = 0 - (dvz >> 2);
    }}

    // Drone vs Solid Entity Collisions (incl. Glass impulse fracture & physical grab!)
    let mut contact_flag: i32 = 0;
    let mut contact_force: i32 = 0;
    let mut contact_chem: i32 = 0;
    let mut j: i32 = 0;
    while j < 8 {{
        let jb: i32 = j << 4;
        if ent[jb] != 0 && ent[jb + 9] != 3 && ent[jb + 15] != 6 {{
            let rsum: i32 = ent_r[j] + 19661;
            let ex: i32 = ndx - ent[jb + 1];
            let ey: i32 = ndy - ent[jb + 2];
            let ez: i32 = ndz - ent[jb + 3];
            // Static solid Ice/Glass doorway barriers span full doorway height (cannot fly over top!)
            let full_h: i32 = select(ent[jb + 7] == 0 && ent[jb + 9] == 0 && (ent[jb + 15] == 1 || ent[jb + 15] == 4), 1, 0);
            if abs_i32(ex) < rsum && (full_h != 0 || abs_i32(ey) < rsum) && abs_i32(ez) < rsum {{
                contact_flag = 1;
                contact_chem = ent[jb + 15];
                let spd: i32 = abs_i32(dvx) + abs_i32(dvy) + abs_i32(dvz);
                let imp: i32 = q16_mul(MORPH_MASS, spd);
                if imp > contact_force {{ contact_force = imp; }}
                // Impulse fracture check (Glass!)
                if ent[jb + 9] == 0 && ent[jb + 14] > 0 && imp >= ent[jb + 14] {{
                    ent[jb + 9] = 3; // SHATTERED -> passable!
                    ent[jb + 13] = 0;
                    meta[0] = ent[jb + 1];
                    meta[1] = ent[jb + 3];
                    meta[2] = 65536; // Loud acoustic shatter spike!
                    meta[5] = meta[5] + 1;
                }} else if ent[jb + 9] == 0 {{
                    // Solid collision: push movable entity or bounce off static barrier
                    if ent[jb + 7] > 0 {{
                        if cmd_in[4] != 0 && dr[7] < 0 {{
                            dr[7] = j;
                        }} else {{
                            ent[jb + 4] = ent[jb + 4] + (dvx >> 1);
                            ent[jb + 6] = ent[jb + 6] + (dvz >> 1);
                        }}
                    }} else {{
                        ndx = old_dx;
                        ndz = old_dz;
                        dvx = 0 - (dvx >> 2);
                        dvz = 0 - (dvz >> 2);
                    }}
                }} else if ent[jb + 15] == 2 && ent[jb + 9] == 2 {{
                    // Active fire burn counter
                    dr[10] = dr[10] + 1;
                }}
            }}
        }}
        j += 1;
    }}
    if cmd_in[4] == 0 {{ dr[7] = -1; }}
    dr[0] = ndx; dr[1] = ndy; dr[2] = ndz;
    dr[3] = dvx; dr[4] = dvy; dr[5] = dvz;
    dr[11] = contact_chem;

    // Held entity tracks drone
    if dr[7] >= 0 {{
        let hb: i32 = dr[7] << 4;
        if ent[hb] != 0 && ent[hb + 7] > 0 {{
            ent[hb + 1] = ndx;
            ent[hb + 2] = ndy;
            ent[hb + 3] = ndz + 26214;
            ent[hb + 4] = dvx;
            ent[hb + 5] = dvy;
            ent[hb + 6] = dvz;
        }}
    }}

    // 3. Universal Entity Integration: Forces + Charge (0 DIV!) + Thermal Conduction + Phase Transitions + Fracture
    let mut i: i32 = 0;
    while i < 8 {{
        let ib: i32 = i << 4;
        if ent[ib] != 0 && ent[ib + 9] != 3 {{
            // (a) Local Thermal Conduction from active Heater + nearby hot/cold entities
            if heater_on != 0 {{
                let hdx: i32 = ent[ib + 1] - heater_x;
                let hdz: i32 = ent[ib + 3] - heater_z;
                if q16_mul(hdx, hdx) + q16_mul(hdz, hdz) < 196608 {{
                    let dt: i32 = (heater_t - ent[ib + 8]) >> 4;
                    ent[ib + 8] = ent[ib + 8] + dt;
                }}
            }}
            let mut k: i32 = 0;
            while k < 8 {{
                if k != i {{
                    let kb: i32 = k << 4;
                    if ent[kb] != 0 && ent[kb + 9] != 3 {{
                        let dx: i32 = ent[ib + 1] - ent[kb + 1];
                        let dy: i32 = ent[ib + 2] - ent[kb + 2];
                        let dz: i32 = ent[ib + 3] - ent[kb + 3];
                        let d2: i32 = q16_mul(dx, dx) + q16_mul(dy, dy) + q16_mul(dz, dz);
                        // Thermal conduction when within 1.4m (d2 < 2.0 Q16 = 131072)
                        if d2 < 131072 {{
                            let dt_c: i32 = (ent[kb + 8] - ent[ib + 8]) >> 5;
                            // Static emitters keep their source temp; dynamic/water/ice absorb heat!
                            if ent[ib + 15] != 2 && ent[ib + 15] != 3 {{
                                ent[ib + 8] = ent[ib + 8] + dt_c;
                            }}
                        }}
                        // EMERGENT RULE 3: Water (LIQUID) + Active Fire (GAS) -> Steam + EXTINGUISH FIRE!
                        if ent[ib + 15] == 1 && ent[ib + 9] == 1 && ent[kb + 15] == 2 && ent[kb + 9] == 2 {{
                            let r_ext: i32 = ent_r[i] + ent_r[k] + 19661;
                            if abs_i32(dx) < r_ext && abs_i32(dz) < r_ext && abs_i32(dy) < r_ext {{
                                ent[ib + 9] = 2;          // Water flashes to GAS (Steam)!
                                ent[ib + 8] = 6553600;    // 100 C steam
                                ent[ib + 13] = 19661;     // semi-transparent steam puff
                                ent[kb + 9] = 3;          // Fire EXTINGUISHED!
                                ent[kb + 8] = AMBIENT_T;  // Fire heat drops to ambient!
                                ent[kb + 13] = 0;         // Fire opacity/glow vanishes!
                                meta[6] = meta[6] + 1;
                            }}
                        }}
                    }}
                }}
                k += 1;
            }}

            // EMERGENT RULE 3b: Ice (SOLID Water) <-> Liquid Water phase transitions!
            if ent[ib + 15] == 1 {{
                if ent[ib + 9] == 0 && ent[ib + 8] >= MELT_T {{
                    ent[ib + 9] = 1; // SOLID Ice -> LIQUID Water!
                    ent[ib + 13] = 32768;
                    if ent[ib + 7] == 0 {{
                        // Melted static Ice wall collapses down into a passable floor water puddle!
                        ent[ib + 2] = 13107;
                        ent_r[i] = 22938;
                    }}
                    meta[7] = meta[7] + 1;
                }} else if ent[ib + 9] == 1 && ent[ib + 8] <= FREEZE_T {{
                    ent[ib + 9] = 0; // LIQUID Water -> SOLID Ice!
                    ent[ib + 13] = 55706;
                }}
            }}

            // (b) Dynamic Entity Kinematics (mass > 0 and not currently held)
            if ent[ib + 7] > 0 && dr[7] != i {{
                let mut ax: i32 = WIND_X + fan_ax;
                let mut ay: i32 = select(ent[ib + 9] == 2, BUOY_Y, GRAV_Y);
                let mut az: i32 = 0;

                // Height-dependent shear wind
                if SHEAR_Z != 0 {{
                    if ent[ib + 2] > 81920 {{ ax = ax + SHEAR_Z; }} else {{ ax = ax - (SHEAR_Z >> 1); }}
                }}
                // Velocity-coupled lateral force (a_x += k * v_z)
                if VEL_LAT_K != 0 {{
                    ax = ax + q16_mul(ent[ib + 6], VEL_LAT_K);
                }}
                // Quadratic drag
                if DRAG_K != 0 {{
                    let vx: i32 = ent[ib + 4];
                    let vz: i32 = ent[ib + 6];
                    ax = ax - q16_mul(q16_mul(vx, abs_i32(vx)), DRAG_K);
                    az = az - q16_mul(q16_mul(vz, abs_i32(vz)), DRAG_K);
                }}
                // Active Conveyor
                if conv_on != 0 && ent[ib + 2] < 45875 {{
                    if abs_i32(ent[ib + 1] - conv_x) < 98304 && abs_i32(ent[ib + 3] - conv_z) < 131072 {{
                        az = az + conv_az;
                    }}
                }}

                // EMERGENT RULE 5: True 1/r^2 Electrostatic / Magnetic Charge Force scaled by 1/mass (0 DIV!)
                let qi: i32 = ent[ib + 12];
                if qi != 0 {{
                    let inv_m: i32 = inv_q16(ent[ib + 7]);
                    let mut c: i32 = 0;
                    while c < 8 {{
                        if c != i {{
                            let cb: i32 = c << 4;
                            let qj: i32 = ent[cb + 12];
                            if ent[cb] != 0 && qj != 0 && ent[cb + 9] != 3 {{
                                let dx: i32 = ent[ib + 1] - ent[cb + 1];
                                let dy: i32 = ent[ib + 2] - ent[cb + 2];
                                let dz: i32 = ent[ib + 3] - ent[cb + 3];
                                let d2: i32 = q16_mul(dx, dx) + q16_mul(dy, dy) + q16_mul(dz, dz) + 24576;
                                let r_q16: i32 = isqrt_q16(d2);
                                let inv_r3: i32 = q16_mul(inv_q16(d2), inv_q16(r_q16));
                                // Positive q_i*q_j repels (+dx); negative attracts (-dx); a = F/m with |F| ~ q_i*q_j / r^2
                                let amag: i32 = clamp_i32(q16_mul(q16_mul(q16_mul(qi, qj), inv_r3), inv_m), -2621440, 2621440);
                                ax = ax + q16_mul(amag, dx);
                                ay = ay + q16_mul(amag, dy);
                                az = az + q16_mul(amag, dz);
                            }}
                        }}
                        c += 1;
                    }}
                }}

                // Integrate velocity & position (dt = 1/32 s)
                let mut nvx: i32 = ent[ib + 4] + (ax >> 5);
                let mut nvy: i32 = ent[ib + 5] + (ay >> 5);
                let mut nvz: i32 = ent[ib + 6] + (az >> 5);
                let ox: i32 = ent[ib + 1];
                let oy: i32 = ent[ib + 2];
                let oz: i32 = ent[ib + 3];
                let rad: i32 = ent_r[i];
                let mut nx: i32 = ox + (nvx >> 5);
                let mut ny: i32 = oy + (nvy >> 5);
                let mut nz: i32 = oz + (nvz >> 5);

                // Arena walls & floor bounce + friction
                if nx < rad - ROOM_HALF_X {{ nx = rad - ROOM_HALF_X; nvx = 0 - q16_mul(nvx, ent[ib + 10]); }}
                if nx > ROOM_HALF_X - rad {{ nx = ROOM_HALF_X - rad; nvx = 0 - q16_mul(nvx, ent[ib + 10]); }}
                if nz < rad {{ nz = rad; nvz = 0 - q16_mul(nvz, ent[ib + 10]); }}
                if nz > ROOM_MAX_Z - rad {{ nz = ROOM_MAX_Z - rad; nvz = 0 - q16_mul(nvz, ent[ib + 10]); }}
                if ny < rad {{
                    ny = rad;
                    if nvy < 0 {{ nvy = 0 - q16_mul(nvy, ent[ib + 10]); }}
                    nvx = nvx - q16_mul(nvx, ent[ib + 11]);
                    nvz = nvz - q16_mul(nvz, ent[ib + 11]);
                }}
                if ny > ROOM_MAX_Y - rad {{ ny = ROOM_MAX_Y - rad; if nvy > 0 {{ nvy = 0; }} }}

                // Partition wall bounce
                if blocked_by_partition(nx, oz, nz, rad) >= 0 {{
                    nz = oz;
                    nvz = 0 - q16_mul(nvz, ent[ib + 10]);
                }}

                // EMERGENT RULE 4: Dynamic entity impact fracture on Glass panes!
                let mut h: i32 = 0;
                while h < 8 {{
                    if h != i {{
                        let hb: i32 = h << 4;
                        if ent[hb] != 0 && ent[hb + 9] == 0 && ent[hb + 14] > 0 {{
                            let rsum: i32 = rad + ent_r[h];
                            if abs_i32(nx - ent[hb + 1]) < rsum && abs_i32(ny - ent[hb + 2]) < rsum && abs_i32(nz - ent[hb + 3]) < rsum {{
                                let spd: i32 = abs_i32(nvx) + abs_i32(nvy) + abs_i32(nvz);
                                let imp: i32 = q16_mul(ent[ib + 7], spd);
                                if imp >= ent[hb + 14] {{
                                    ent[hb + 9] = 3; // SHATTER GLASS!
                                    ent[hb + 13] = 0;
                                    meta[0] = ent[hb + 1];
                                    meta[1] = ent[hb + 3];
                                    meta[2] = 65536; // Loud acoustic impulse spike!
                                    meta[5] = meta[5] + 1;
                                    nvx = nvx >> 1;
                                    nvz = nvz >> 1;
                                }} else {{
                                    nx = ox; nz = oz;
                                    nvz = 0 - q16_mul(nvz, ent[ib + 10]);
                                    meta[0] = ent[hb + 1];
                                    meta[1] = ent[hb + 3];
                                    if (imp >> 2) > meta[2] {{ meta[2] = imp >> 2; }}
                                }}
                            }}
                        }}
                    }}
                    h += 1;
                }}

                ent[ib + 1] = nx; ent[ib + 2] = ny; ent[ib + 3] = nz;
                ent[ib + 4] = nvx; ent[ib + 5] = nvy; ent[ib + 6] = nvz;
            }}
        }}
        i += 1;
    }}

    // 4. Local Multi-Modal Sensor Bus (STRICT LOCALITY — ZERO ORACLE COORDS!)
    // 6-face hull thermal skin (+X, -X, +Y, -Y, +Z, -Z)
    let mut f0: i32 = AMBIENT_T; let mut f1: i32 = AMBIENT_T;
    let mut f2: i32 = AMBIENT_T; let mut f3: i32 = AMBIENT_T;
    let mut f4: i32 = AMBIENT_T; let mut f5: i32 = AMBIENT_T;
    let mut sml_l: i32 = 0; let mut sml_r: i32 = 0;
    let mut s_i: i32 = 0;
    while s_i < 8 {{
        let sb: i32 = s_i << 4;
        if ent[sb] != 0 && ent[sb + 9] != 3 {{
            let dx: i32 = ent[sb + 1] - dr[0];
            let dy: i32 = ent[sb + 2] - dr[1];
            let dz: i32 = ent[sb + 3] - dr[2];
            let d2: i32 = q16_mul(dx, dx) + q16_mul(dy, dy) + q16_mul(dz, dz) + 16384;
            let inv: i32 = inv_q16(d2);
            let td: i32 = ent[sb + 8] - AMBIENT_T;
            if td != 0 {{
                let w: i32 = q16_mul(td, inv >> 2);
                if dx > 0 {{ f0 = f0 + w; }} else {{ f1 = f1 + w; }}
                if dy > 0 {{ f2 = f2 + w; }} else {{ f3 = f3 + w; }}
                if dz > 0 {{ f4 = f4 + w; }} else {{ f5 = f5 + w; }}
            }}
            // Fire smoke & steam chemical plume (stereo nostrils at x +- 0.25m)
            if (ent[sb + 15] == 2 && ent[sb + 9] == 2) || (ent[sb + 15] == 1 && ent[sb + 9] == 2) {{
                let dlx: i32 = ent[sb + 1] - (dr[0] - 16384);
                let drx: i32 = ent[sb + 1] - (dr[0] + 16384);
                let d2l: i32 = q16_mul(dlx, dlx) + q16_mul(dz, dz) + 16384;
                let d2r: i32 = q16_mul(drx, drx) + q16_mul(dz, dz) + 16384;
                sml_l = sml_l + inv_q16(d2l);
                sml_r = sml_r + inv_q16(d2r);
            }}
        }}
        s_i += 1;
    }}
    if fault_on != 0 && FAULT_KIND == 4 {{ f4 = AMBIENT_T; }} // DeadThermalFace fault!
    sens_bus[0] = f0; sens_bus[1] = f1; sens_bus[2] = f2;
    sens_bus[3] = f3; sens_bus[4] = f4; sens_bus[5] = f5;
    sens_bus[6] = contact_flag;
    sens_bus[7] = contact_force;
    sens_bus[8] = contact_chem;
    sens_bus[9] = dr[7];

    // Stereo acoustic ears (from glass shatter / impacts!)
    let mut aud_l: i32 = 0; let mut aud_r: i32 = 0;
    if meta[2] > 0 {{
        let dlx: i32 = meta[0] - (dr[0] - 16384);
        let drx: i32 = meta[0] - (dr[0] + 16384);
        let dz: i32 = meta[1] - dr[2];
        aud_l = q16_mul(meta[2], inv_q16(q16_mul(dlx, dlx) + q16_mul(dz, dz) + 16384));
        aud_r = q16_mul(meta[2], inv_q16(q16_mul(drx, drx) + q16_mul(dz, dz) + 16384));
    }}
    sens_bus[10] = aud_l; sens_bus[11] = aud_r;
    sens_bus[12] = sml_l; sens_bus[13] = sml_r;
    // Honest proprioception only (vel, yaw, morph, holding, tick — local-observation goal coords!)
    sens_bus[14] = dr[3]; sens_bus[15] = dr[4]; sens_bus[16] = dr[5];
    sens_bus[17] = dr[6]; sens_bus[18] = MORPH_ID; sens_bus[19] = tick;
    // Local visible sensor LED indicators (strictly within 3.5m proximity!)
{sens_vis_code}

    // Goal check (for host evaluation metrics only)
    let gdx: i32 = dr[0] - GOAL_X;
    let gdy: i32 = dr[1] - GOAL_Y;
    let gdz: i32 = dr[2] - GOAL_Z;
    if abs_i32(gdx) < GOAL_R && abs_i32(gdy) < GOAL_R + 19661 && abs_i32(gdz) < GOAL_R {{
        dr[9] = 1;
    }}

    dr[8] = tick + 1;

    // Evaluation readout buffer (for harness verification only — NEVER exposed in WrelaVerseObs!)
    eval_out[0] = dr[0]; eval_out[1] = dr[1]; eval_out[2] = dr[2];
    eval_out[3] = dr[9]; eval_out[4] = dr[10];
    eval_out[5] = door_open[0]; eval_out[6] = door_open[1];
    eval_out[7] = meta[5]; // shatter count
    eval_out[8] = meta[6]; // fire extinguish count
    eval_out[9] = meta[7]; // ice melt count
    eval_out[10] = meta[2]; // acoustic energy
    eval_out[11] = meta[3]; // lamp_on
    eval_out[12] = meta[4]; // heater_on
    eval_out[13] = gate_val[0];
    eval_out[14] = gate_val[1];
    eval_out[15] = dr[8];
    return dr[9];
}}

// Pure-integer raycast tracer (supports decoupled opaque curtains, transparent glass tint,
// active fire glow, dynamic entities, closed/open doors, and 1-bounce specular mirror!).
fn trace_ray(ox: i32, oy: i32, oz: i32, dx: i32, dy: i32, dz: i32, allow_bounce: i32) -> i32 {{
    let mut best_t: i32 = 1048576; // 16.0 m
    let mut best_rgb: i32 = 1315860;
    let mut best_ir: i32 = AMBIENT_T;
    let mut best_mat: i32 = 1;
    let mut glass_tint: i32 = 0;

    // 1. Room boundary planes (X = +-4m, Y = 0/3m, Z = 0/max_z)
    if abs_i32(dx) > 256 {{
        let wx: i32 = select(dx > 0, ROOM_HALF_X, 0 - ROOM_HALF_X);
        let t: i32 = q16_mul(wx - ox, inv_q16(dx));
        if t > 1024 && t < best_t {{
            let hy: i32 = oy + q16_mul(dy, t);
            let hz: i32 = oz + q16_mul(dz, t);
            if hy >= 0 && hy <= ROOM_MAX_Y && hz >= 0 && hz <= ROOM_MAX_Z {{
                best_t = t;
                let chk: i32 = ((hz >> 16) + (hy >> 16)) & 1;
                best_rgb = select(chk != 0, 2636868, 2109242);
                best_ir = AMBIENT_T;
                best_mat = 1;
            }}
        }}
    }}
    if abs_i32(dy) > 256 {{
        let wy: i32 = select(dy > 0, ROOM_MAX_Y, 0);
        let t: i32 = q16_mul(wy - oy, inv_q16(dy));
        if t > 1024 && t < best_t {{
            let hx: i32 = ox + q16_mul(dx, t);
            let hz: i32 = oz + q16_mul(dz, t);
            if hx >= 0 - ROOM_HALF_X && hx <= ROOM_HALF_X && hz >= 0 && hz <= ROOM_MAX_Z {{
                best_t = t;
                let chk: i32 = ((hx >> 16) + (hz >> 16)) & 1;
                best_rgb = select(wy == 0, select(chk != 0, 3161666, 2371642), 1449514);
                best_ir = AMBIENT_T;
                best_mat = select(wy == 0, 2, 1);
            }}
        }}
    }}
    if abs_i32(dz) > 256 {{
        let inv_dz: i32 = inv_q16(dz);
        let wz: i32 = select(dz > 0, ROOM_MAX_Z, 0);
        let t: i32 = q16_mul(wz - oz, inv_dz);
        if t > 1024 && t < best_t {{
            let hx: i32 = ox + q16_mul(dx, t);
            let hy: i32 = oy + q16_mul(dy, t);
            if hx >= 0 - ROOM_HALF_X && hx <= ROOM_HALF_X && hy >= 0 && hy <= ROOM_MAX_Y {{
                best_t = t;
                best_rgb = 2373188;
                best_ir = AMBIENT_T;
                best_mat = 1;
            }}
        }}
        // Partition 0 wall + SlidingDoor
        let tp0: i32 = q16_mul(P0_Z - oz, inv_dz);
        if tp0 > 1024 && tp0 < best_t {{
            let hx: i32 = ox + q16_mul(dx, tp0);
            let hy: i32 = oy + q16_mul(dy, tp0);
            if hx >= 0 - ROOM_HALF_X && hx <= ROOM_HALF_X && hy >= 0 && hy <= ROOM_MAX_Y {{
                let in_gap: i32 = select(hx >= P0_X0 && hx <= P0_X1 && hy <= 157286, 1, 0);
                if in_gap == 0 || door_open[0] == 0 {{
                    best_t = tp0;
                    best_rgb = select(in_gap != 0, 11819560, 3425096); // Amber closed door vs slate wall
                    best_ir = AMBIENT_T;
                    best_mat = select(in_gap != 0, 3, 1);
                }}
            }}
        }}
        // Partition 1 wall + SlidingDoor (3-room worlds)
        if P1_EN != 0 {{
            let tp1: i32 = q16_mul(P1_Z - oz, inv_dz);
            if tp1 > 1024 && tp1 < best_t {{
                let hx: i32 = ox + q16_mul(dx, tp1);
                let hy: i32 = oy + q16_mul(dy, tp1);
                if hx >= 0 - ROOM_HALF_X && hx <= ROOM_HALF_X && hy >= 0 && hy <= ROOM_MAX_Y {{
                    let in_gap: i32 = select(hx >= P1_X0 && hx <= P1_X1 && hy <= 157286, 1, 0);
                    if in_gap == 0 || door_open[1] == 0 {{
                        best_t = tp1;
                        best_rgb = select(in_gap != 0, 11819560, 3425096);
                        best_ir = AMBIENT_T;
                        best_mat = select(in_gap != 0, 3, 1);
                    }}
                }}
            }}
        }}
        // 1-Bounce Specular Wall Mirror!
        if MIRROR_EN != 0 && allow_bounce != 0 {{
            let tm: i32 = q16_mul(MIRROR_Z - oz, inv_dz);
            if tm > 1024 && tm < best_t {{
                let hx: i32 = ox + q16_mul(dx, tm);
                let hy: i32 = oy + q16_mul(dy, tm);
                if abs_i32(hx - MIRROR_X) <= MIRROR_HW && hy >= 19661 && hy <= 157286 {{
                    let _mr: i32 = trace_ray(hx, hy, MIRROR_Z - 1024, dx, dy, 0 - dz, 0);
                    best_t = tm;
                    best_rgb = hit_buf[1];
                    best_ir = hit_buf[2];
                    best_mat = 9;
                }}
            }}
        }}
    }}

    let inv_d2_ray: i32 = inv_q16(q16_mul(dx, dx) + q16_mul(dy, dy) + q16_mul(dz, dz));

    // 2. Goal Beacon sphere (bright emerald)
    let gocx: i32 = GOAL_X - ox;
    let gocy: i32 = GOAL_Y - oy;
    let gocz: i32 = GOAL_Z - oz;
    let gt: i32 = q16_mul(q16_mul(gocx, dx) + q16_mul(gocy, dy) + q16_mul(gocz, dz), inv_d2_ray);
    if gt > 1024 && gt < best_t {{
        let gpx: i32 = ox + q16_mul(dx, gt) - GOAL_X;
        let gpy: i32 = oy + q16_mul(dy, gt) - GOAL_Y;
        let gpz: i32 = oz + q16_mul(dz, gt) - GOAL_Z;
        let gr: i32 = 29491;
        if q16_mul(gpx, gpx) + q16_mul(gpy, gpy) + q16_mul(gpz, gpz) < q16_mul(gr, gr) {{
            best_t = gt;
            best_rgb = 3930720; // Bright green goal beacon
            best_ir = 2293760;
            best_mat = 8;
        }}
    }}

    // 3. Universal Dynamic & Environmental Entities (respecting decoupled opacity!)
    let mut ei: i32 = 0;
    while ei < 8 {{
        let eb: i32 = ei << 4;
        if ent[eb] != 0 && ent[eb + 9] != 3 {{
            let ocx: i32 = ent[eb + 1] - ox;
            let ocy: i32 = ent[eb + 2] - oy;
            let ocz: i32 = ent[eb + 3] - oz;
            let t: i32 = q16_mul(q16_mul(ocx, dx) + q16_mul(ocy, dy) + q16_mul(ocz, dz), inv_d2_ray);
            if t > 1024 && t < best_t {{
                let px: i32 = ox + q16_mul(dx, t) - ent[eb + 1];
                let py: i32 = oy + q16_mul(dy, t) - ent[eb + 2];
                let pz: i32 = oz + q16_mul(dz, t) - ent[eb + 3];
                let rad: i32 = ent_r[ei];
                let d2: i32 = q16_mul(px, px) + q16_mul(py, py) + q16_mul(pz, pz);
                if d2 < q16_mul(rad, rad) {{
                    if ent[eb + 13] == 0 {{
                        // Transparent solid glass: does NOT block ray, leaves subtle cyan glint!
                        glass_tint = 1;
                    }} else {{
                        best_t = t;
                        best_ir = ent[eb + 8];
                        let cm: i32 = ent[eb + 15];
                        let ph: i32 = ent[eb + 9];
                        best_mat = 10 + cm;
                        if cm == 1 {{
                            // WaterH2O: Ice (pale sky-blue), Liquid Water (deep cyan), Steam (bright mist)
                            best_rgb = select(ph == 0, 9164543, select(ph == 1, 2147065, 14477550));
                        }} else if cm == 2 {{
                            // Active Fire plasma (bright orange-gold)
                            best_rgb = 16742944;
                        }} else if cm == 3 {{
                            // Cryo LN2 (electric indigo)
                            best_rgb = 4549115;
                        }} else if cm == 5 {{
                            // MagIron: +charge gold, -charge magenta, neutral steel
                            let q: i32 = ent[eb + 12];
                            best_rgb = select(q > 0, 16565824, select(q < 0, 14700785, 11845328));
                        }} else if cm == 6 {{
                            // Opaque passable Curtain (crimson cloth)
                            best_rgb = 12333128;
                        }} else {{
                            best_rgb = 10526880;
                        }}
                    }}
                }}
            }}
        }}
        ei += 1;
    }}

    if glass_tint != 0 {{
        // Blend subtle cyan glass specular edge without occluding background!
        let r: i32 = ((best_rgb >> 16) & 255) >> 1;
        let g: i32 = (((best_rgb >> 8) & 255) >> 1) + 95;
        let b: i32 = ((best_rgb & 255) >> 1) + 120;
        best_rgb = (clamp_i32(r, 0, 255) << 16) | (clamp_i32(g, 0, 255) << 8) | clamp_i32(b, 0, 255);
    }}

    hit_buf[0] = best_t;
    hit_buf[1] = best_rgb;
    hit_buf[2] = best_ir;
    hit_buf[3] = best_mat;
    return best_t;
}}

export fn render_sensors() -> i32 {{
    let ox: i32 = dr[0];
    let oy: i32 = dr[1] + 6554;
    let oz: i32 = dr[2];
    let yaw: i32 = dr[6];
    let sy: i32 = sin_bam(yaw);
    let cy: i32 = cos_bam(yaw);
    let fault_blind: i32 = select(FAULT_KIND == 3 && dr[8] >= FAULT_TICK, 1, 0);

    // 1. 32x24 local RGB / depth / IR eye
    let mut py: i32 = 0;
    while py < 24 {{
        let v_q: i32 = ((11 - py) * 4096); // vertical FOV
        let mut px: i32 = 0;
        while px < 32 {{
            let u_q: i32 = ((px - 15) * 4096); // horizontal FOV
            // Rotate local ray (u_q, v_q, 1.0) by yaw
            let rx: i32 = q16_mul(u_q, cy) + q16_mul(65536, sy);
            let rz: i32 = q16_mul(65536, cy) - q16_mul(u_q, sy);
            let ry: i32 = v_q;
            let _tr: i32 = trace_ray(ox, oy, oz, rx, ry, rz, 1);
            let idx: i32 = (py << 5) + px;
            eye_rgb[idx] = select(fault_blind != 0, 0, hit_buf[1]);
            eye_depth[idx] = hit_buf[0];
            eye_ir[idx] = hit_buf[2];
            px += 1;
        }}
        py += 1;
    }}

    // 2. 16-ray 360-deg FMCW / echo ring
    let mut ri: i32 = 0;
    while ri < 16 {{
        let ang: i32 = (yaw + (ri << 12)) & 65535;
        let rx: i32 = sin_bam(ang);
        let rz: i32 = cos_bam(ang);
        let _er: i32 = trace_ray(ox, oy, oz, rx, 0, rz, 0);
        echo_out[ri << 1] = hit_buf[0];
        echo_out[(ri << 1) + 1] = hit_buf[3];
        ri += 1;
    }}
    return 0;
}}
"#,
        label = spec.label,
        seed = spec.seed,
        max_z = max_z,
        p0_z = spec.portals[0].z_q16,
        p0_x0 = spec.portals[0].x0_q16,
        p0_x1 = spec.portals[0].x1_q16,
        p0_wired = p0_wired,
        p1_en = p1_en,
        p1_z = spec.portals[1].z_q16,
        p1_x0 = spec.portals[1].x0_q16,
        p1_x1 = spec.portals[1].x1_q16,
        p1_wired = p1_wired,
        grav_y = spec.forces.gravity_y_q16,
        wind_x = spec.forces.wind_x_q16,
        shear_z = spec.forces.shear_z_q16,
        vel_lat_k = spec.forces.vel_lat_k_q16,
        drag_k = spec.forces.quad_drag_q16,
        buoy_y = spec.forces.buoyancy_q16,
        morph_id = spec.morphology as i32,
        morph_max_a = morph_max_a,
        morph_mass = morph_mass,
        fault_kind = spec.fault as i32,
        fault_tick = spec.fault_tick,
        mirror_en = if spec.mirror.enabled { 1 } else { 0 },
        mirror_x = spec.mirror.x_q16,
        mirror_z = spec.mirror.z_q16,
        mirror_hw = spec.mirror.half_w_q16,
        goal_x = spec.goal_pos[0],
        goal_y = spec.goal_pos[1],
        goal_z = spec.goal_pos[2],
        goal_r = spec.goal_radius_q16,
        start_x = spec.start_pos[0],
        start_y = spec.start_pos[1],
        start_z = spec.start_pos[2],
        start_yaw = spec.start_yaw_bam,
        ent_init = ent_init,
        init_lamp_x = init_lamp_x,
        init_lamp_z = init_lamp_z,
        init_heat_x = init_heat_x,
        init_heat_z = init_heat_z,
        sens_code = sens_code,
        sens_vis_code = sens_vis_code,
        gate_code = gate_code,
        act_code = act_code,
    )
}

/// Strictly local multi-modal observation packet returned to an embodied agent.
/// local-observation coordinates, ZERO ground-truth circuit formulas, ZERO hidden fault flags!
#[derive(Debug, Clone)]
pub struct WrelaVerseObs {
    pub eye_rgb: Vec<u8>,       // 32 * 24 * 3 RGB8
    pub eye_depth: Vec<i32>,    // 32 * 24 Q16 depth
    pub eye_ir: Vec<i32>,       // 32 * 24 Q16 thermal IR
    pub echo_ring: [i32; 32],   // 16 rays x (depth_q16, mat_id)
    pub therm_6face: [i32; 6],  // +X, -X, +Y, -Y, +Z, -Z hull temp Q16
    pub touch: [i32; 4],        // [contact_flag, force_q16, chem_taste, holding_ent]
    pub audio_stereo: [i32; 2], // [left, right] acoustic energy
    pub smell_stereo: [i32; 2], // [left, right] smoke/vapor plume
    pub proprio: [i32; 6],      // [vx, vy, vz, yaw_bam, morph_id, tick]
    pub local_led_vis: [i32; 4],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WrelaVerseAction {
    pub ax_q16: i32,
    pub ay_q16: i32,
    pub az_q16: i32,
    pub d_yaw_bam: i32,
    pub grab: bool,
}

/// Active physical experiment / intervention probe API for Phase 3B Scientist agents!
#[derive(Debug, Clone, Copy)]
pub enum WrelaVerseProbe {
    PushEntity {
        ent_idx: usize,
        ivx_q16: i32,
        ivy_q16: i32,
        ivz_q16: i32,
    },
    ToggleManualSensor {
        sensor_idx: usize,
        state: bool,
    },
    PulseThermal {
        ent_idx: usize,
        delta_temp_q16: i32,
    },
    DropTestProbe {
        vx_q16: i32,
        vy_q16: i32,
        vz_q16: i32,
        charge_q16: i32,
    },
    PushLiquidWater {
        ivx_q16: i32,
        ivy_q16: i32,
        ivz_q16: i32,
    },
}

/// Evaluation/verification-only readout (NEVER fed into agent policies!).
#[derive(Debug, Clone, Copy)]
pub struct WrelaVerseEval {
    pub drone_pos: [i32; 3],
    pub goal_reached: bool,
    pub burn_ticks: i32,
    pub door_open: [bool; 2],
    pub shatter_count: i32,
    pub extinguish_count: i32,
    pub melt_count: i32,
    pub acoustic_energy: i32,
    pub lamp_on: bool,
    pub heater_on: bool,
    pub gate_val: [i32; 2],
    pub tick: i32,
}

#[derive(Debug, Clone)]
pub struct WrelaVerseAuditReport {
    pub audit_compliant: bool,
    pub solvable: bool,
    pub wasm_bytes: usize,
    pub wasm_insns: usize,
    pub compile_ms: f64,
    pub reason: String,
}

/// Compile, `wrelac --audit` (`0 FP, 0 DIV/REM, 0 imports`), and structurally verify solvability of `spec`.
pub fn compile_and_verify_wrelaverse(
    spec: &WrelaVerseSpec,
) -> Result<(CompileOutput, WrelaVerseAuditReport), String> {
    let t0 = Instant::now();
    let src = emit_wrelaverse_wrela(spec);
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("wrelaverse.Wrela", &src, &HashMap::new(), &opts)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled
        .audit
        .as_ref()
        .map(|a| a.is_compliant())
        .unwrap_or(false);

    // Structural solvability check (zero impossible worlds!)
    let mut solvable = true;
    let mut reason = "OK".to_string();
    if spec.morphology == Morphology::GroundRover && spec.goal_pos[1] > m_to_q16(0.75) {
        solvable = false;
        reason = "GroundRover goal suspended off floor".to_string();
    }
    for p_idx in 0..spec.num_rooms.saturating_sub(1) {
        if spec.portals[p_idx].kind == PortalKind::WiredDoor {
            let has_act = spec.actuators.iter().any(|a| {
                a.kind == ActuatorKind::SlidingDoor && a.target_idx == p_idx
            });
            if !has_act {
                solvable = false;
                reason = format!("Portal {p_idx} is WiredDoor with no SlidingDoor actuator");
            }
        }
    }
    let rep = WrelaVerseAuditReport {
        audit_compliant: audit_ok,
        solvable,
        wasm_bytes: compiled.wasm_bytes.len(),
        wasm_insns: compiled.total_insns,
        compile_ms,
        reason,
    };
    Ok((compiled, rep))
}

/// Host-only evaluation & ground-truth bundle for `WrelaVerseHost`.
/// NEVER pass `WrelaVerseEvalOnly` into any policy, feature extractor, or training loop!
#[derive(Debug, Clone)]
pub struct WrelaVerseEvalOnly {
    pub eval: WrelaVerseEval,
    pub spec: WrelaVerseSpec,
}

/// Live sandboxed `WrelaVerse` cartridge host running directly in Wasmtime.
/// `spec` is strictly PRIVATE (hard type-level oracle barrier) and accessible only via `eval_only()`.
pub struct WrelaVerseHost {
    spec: WrelaVerseSpec,
    pub compiled: CompileOutput,
    pub audit: WrelaVerseAuditReport,
    cart: Cartridge,
}

impl WrelaVerseHost {
    pub fn from_spec(engine: &WrelaEngine, spec: WrelaVerseSpec) -> Result<Self, String> {
        let (compiled, audit) = compile_and_verify_wrelaverse(&spec)?;
        if !audit.audit_compliant {
            return Err("WrelaVerse cartridge failed wrelac --audit (0 FP / 0 DIV / 0 imports)".to_string());
        }
        let mut cart = engine.load_compiled(&compiled, 50_000_000)?;
        let _ = cart.call_i32("reset_world", &[])?;
        Ok(Self {
            spec,
            compiled,
            audit,
            cart,
        })
    }

    pub fn from_spec_unmetered(engine: &WrelaEngine, spec: WrelaVerseSpec) -> Result<Self, String> {
        let (compiled, audit) = compile_and_verify_wrelaverse(&spec)?;
        if !audit.audit_compliant {
            return Err("WrelaVerse cartridge failed wrelac --audit".to_string());
        }
        let mut cart = engine.load_compiled_unmetered(&compiled)?;
        let _ = cart.call_i32("reset_world", &[])?;
        Ok(Self {
            spec,
            compiled,
            audit,
            cart,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        let _ = self.cart.set_fuel(50_000_000);
        let _ = self.cart.call_i32("reset_world", &[])?;
        Ok(())
    }

    pub fn snapshot_state(&self) -> Result<Vec<u8>, String> {
        let state = self.cart.state_bytes()?;
        let inp_seg = self.cart.layout().input;
        let input = if inp_seg.len > 0 {
            self.cart.read_bytes(inp_seg.base, inp_seg.len)?
        } else {
            &[]
        };
        let mut out = Vec::with_capacity(state.len() + input.len() + 8);
        out.extend_from_slice(&(state.len() as u32).to_le_bytes());
        out.extend_from_slice(state);
        out.extend_from_slice(&(input.len() as u32).to_le_bytes());
        out.extend_from_slice(input);
        Ok(out)
    }

    pub fn restore_state(&mut self, snap: &[u8]) -> Result<(), String> {
        let state_len_expected = self.cart.layout().state.len as usize;
        if snap.len() == state_len_expected {
            return self.cart.restore_state(snap);
        }
        if snap.len() < 8 {
            return Err(format!("invalid WrelaVerseHost snapshot length: {}", snap.len()));
        }
        let mut pos = 0usize;
        let slen = u32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]) as usize;
        pos += 4;
        if pos + slen + 4 > snap.len() {
            return Err("corrupted WrelaVerseHost snapshot (state truncated)".into());
        }
        self.cart.restore_state(&snap[pos..pos + slen])?;
        pos += slen;

        let ilen = u32::from_le_bytes([snap[pos], snap[pos + 1], snap[pos + 2], snap[pos + 3]]) as usize;
        pos += 4;
        if pos + ilen != snap.len() {
            return Err("corrupted WrelaVerseHost snapshot (input length mismatch)".into());
        }
        if ilen > 0 {
            let inp_seg = self.cart.layout().input;
            if ilen != inp_seg.len as usize {
                return Err(format!(
                    "WrelaVerseHost input segment length mismatch: got {ilen}, expected {}",
                    inp_seg.len
                ));
            }
            self.cart.write_bytes(inp_seg.base, &snap[pos..pos + ilen])?;
        }
        Ok(())
    }

    pub fn apply_probe(&mut self, probe: WrelaVerseProbe) -> Result<bool, String> {
        let _ = self.cart.set_fuel(50_000_000);
        let buf = match probe {
            WrelaVerseProbe::PushEntity {
                ent_idx,
                ivx_q16,
                ivy_q16,
                ivz_q16,
            } => [1, ent_idx as i32, ivx_q16, ivy_q16, ivz_q16, 0],
            WrelaVerseProbe::ToggleManualSensor { sensor_idx, state } => {
                [2, sensor_idx as i32, if state { 1 } else { 0 }, 0, 0, 0]
            }
            WrelaVerseProbe::PulseThermal {
                ent_idx,
                delta_temp_q16,
            } => [3, ent_idx as i32, delta_temp_q16, 0, 0, 0],
            WrelaVerseProbe::DropTestProbe {
                vx_q16,
                vy_q16,
                vz_q16,
                charge_q16,
            } => [4, vx_q16, vy_q16, vz_q16, charge_q16, 0],
            WrelaVerseProbe::PushLiquidWater {
                ivx_q16,
                ivy_q16,
                ivz_q16,
            } => [5, ivx_q16, ivy_q16, ivz_q16, 0, 0],
        };
        self.cart.write_i32_buffer("probe_in", &buf)?;
        Ok(self.cart.call_i32("apply_probe", &[])? != 0)
    }

    pub fn step_physics_only(&mut self, action: WrelaVerseAction) -> Result<bool, String> {
        let _ = self.cart.set_fuel(50_000_000);
        let cmd = [
            action.ax_q16,
            action.ay_q16,
            action.az_q16,
            action.d_yaw_bam,
            if action.grab { 1 } else { 0 },
            0,
        ];
        self.cart.write_i32_buffer("cmd_in", &cmd)?;
        Ok(self.cart.call_i32("step_physics", &[])? != 0)
    }

    /// Tight-loop unmetered physics benchmark helper (`step_physics()` only).
    pub fn bench_physics_ticks(&mut self, iters: usize) -> Result<u128, String> {
        let (_, ns) = self.cart.bench_i32_0("step_physics", iters)?;
        Ok(ns)
    }

    pub fn observe(&mut self) -> Result<WrelaVerseObs, String> {
        let _ = self.cart.set_fuel(50_000_000);
        let _ = self.cart.call_i32("render_sensors", &[])?;
        let raw_rgb = self.cart.read_i32_buffer("eye_rgb")?;
        let eye_depth = self.cart.read_i32_buffer("eye_depth")?;
        let eye_ir = self.cart.read_i32_buffer("eye_ir")?;
        let raw_echo = self.cart.read_i32_buffer("echo_out")?;
        let bus = self.cart.read_i32_buffer("sens_bus")?;

        let mut eye_rgb = Vec::with_capacity(EYE_PIXELS * 3);
        for &p in &raw_rgb {
            eye_rgb.push(((p >> 16) & 0xFF) as u8);
            eye_rgb.push(((p >> 8) & 0xFF) as u8);
            eye_rgb.push((p & 0xFF) as u8);
        }
        let mut echo_ring = [0i32; 32];
        echo_ring.copy_from_slice(&raw_echo[..32]);
        let mut therm_6face = [0i32; 6];
        therm_6face.copy_from_slice(&bus[0..6]);
        let mut touch = [0i32; 4];
        touch.copy_from_slice(&bus[6..10]);
        let mut audio_stereo = [0i32; 2];
        audio_stereo.copy_from_slice(&bus[10..12]);
        let mut smell_stereo = [0i32; 2];
        smell_stereo.copy_from_slice(&bus[12..14]);
        let mut proprio = [0i32; 6];
        proprio.copy_from_slice(&bus[14..20]);
        let mut local_led_vis = [0i32; 4];
        local_led_vis.copy_from_slice(&bus[20..24]);

        Ok(WrelaVerseObs {
            eye_rgb,
            eye_depth,
            eye_ir,
            echo_ring,
            therm_6face,
            touch,
            audio_stereo,
            smell_stereo,
            proprio,
            local_led_vis,
        })
    }

    /// Evaluation/test readout (NEVER passed into an agent policy!).
    /// Host-only evaluation & ground-truth bundle (NEVER pass to agent policies!).
    pub fn eval_only(&self) -> Result<WrelaVerseEvalOnly, String> {
        Ok(WrelaVerseEvalOnly {
            eval: self.eval_metrics()?,
            spec: self.spec.clone(),
        })
    }

    pub fn eval_metrics(&self) -> Result<WrelaVerseEval, String> {
        let ev = self.cart.read_i32_buffer("eval_out")?;
        Ok(WrelaVerseEval {
            drone_pos: [ev[0], ev[1], ev[2]],
            goal_reached: ev[3] != 0,
            burn_ticks: ev[4],
            door_open: [ev[5] != 0, ev[6] != 0],
            shatter_count: ev[7],
            extinguish_count: ev[8],
            melt_count: ev[9],
            acoustic_energy: ev[10],
            lamp_on: ev[11] != 0,
            heater_on: ev[12] != 0,
            gate_val: [ev[13], ev[14]],
            tick: ev[15],
        })
    }

    /// Read live entity tuple `[0..16]` for verification/rendering (NOT exposed in `WrelaVerseObs`).
    pub fn read_entities_for_eval(&self) -> Result<Vec<[i32; 16]>, String> {
        let raw = self.cart.read_i32_buffer("ent")?;
        let mut out = Vec::with_capacity(MAX_ENTITIES);
        for i in 0..MAX_ENTITIES {
            let mut slot = [0i32; 16];
            slot.copy_from_slice(&raw[i * 16..(i + 1) * 16]);
            out.push(slot);
        }
        Ok(out)
    }

    pub fn state_hash(&mut self) -> Result<i32, String> {
        let _ = self.cart.set_fuel(50_000_000);
        self.cart.state_hash()
    }
}
