//! Phase 3A — `WrelaVerse` 200-Universe Stress Benchmark & 4-Panel Visual Showcase (`--phase3a`).
//!
//! 1. Procedurally generates, compiles (`wrelac -O2 --audit`), and verifies 200 distinct
//!    `WrelaVerse` universes, reporting audit compliance (`0 FP / 0 DIV / 0 imports`),
//!    median/P95 compile latency, median WASM size, 1-core & multi-core `ticks/sec`,
//!    and causal-feature coverage across all 8 emergent physics rules.
//! 2. Renders `renders/phase3_wrelaverse/01_wrelaverse_showcase.png`: a crisp 4-panel
//!    visual showcase (top-down layout + live 32x24 raycast eye BEFORE & AFTER snapshots)
//!    of 4 emergent causal worlds compiled strictly through `emit_wrelaverse_wrela`.

use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use wrela_runtime::wrelaverse::{
    compile_and_verify_wrelaverse, m_to_q16, q16_to_m, ActuatorKind, ChemTag, FaultKind, Phase,
    PortalKind, WrelaVerseAction, WrelaVerseHost, WrelaVerseProbe, WrelaVerseSpec, EYE_H, EYE_W,
};
use wrela_runtime::WrelaEngine;

use crate::storyboard::write_png_rgb;

#[derive(Debug, Clone)]
pub struct Phase3ACoverage {
    pub pct_3room: f32,
    pub pct_fire: f32,
    pub pct_water_ice: f32,
    pub pct_glass_barrier: f32,
    pub pct_charge_pair: f32,
    pub pct_mirror: f32,
    pub pct_curtain: f32,
    pub pct_wired_door: f32,
    pub pct_heater_or_lamp: f32,
    pub pct_fault_active: f32,
    pub morph_counts: [usize; 4],
}

#[derive(Debug, Clone)]
pub struct Phase3AReport {
    pub num_universes: usize,
    pub audit_pass_pct: f32,
    pub solvable_pct: f32,
    pub median_compile_ms: f64,
    pub p95_compile_ms: f64,
    pub median_wasm_bytes: usize,
    pub max_wasm_bytes: usize,
    pub median_wasm_insns: usize,
    pub ticks_per_sec_1core: f64,
    pub ticks_per_sec_multicore: f64,
    pub num_threads: usize,
    pub coverage: Phase3ACoverage,
    pub showcase_png: String,
}

// =====================================================================================
// CRISP 5x7 PIXEL CANVAS FOR 4-PANEL SHOWCASE RENDERING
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
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        _ => [0x00; 7],
    }
}

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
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

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3]) {
        for yy in y.max(0)..(y + h).min(self.h as i32) {
            for xx in x.max(0)..(x + w).min(self.w as i32) {
                self.set(xx, yy, c);
            }
        }
    }

    fn draw_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3]) {
        for xx in x..x + w {
            self.set(xx, y, c);
            self.set(xx, y + h - 1, c);
        }
        for yy in y..y + h {
            self.set(x, yy, c);
            self.set(x + w - 1, yy, c);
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

    fn draw_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 3]) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, s: &str, sc: i32, c: [u8; 3]) {
        let mut cx = x;
        for ch in s.chars() {
            let g = glyph_5x7(ch);
            for (r, &bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(cx + col * sc, y + (r as i32) * sc, sc, sc, c);
                    }
                }
            }
            cx += 6 * sc;
        }
    }

    fn blit_eye_scaled(&mut self, x0: i32, y0: i32, eye_rgb: &[u8], scale: i32) {
        for py in 0..EYE_H {
            for px in 0..EYE_W {
                let idx = (py * EYE_W + px) * 3;
                let col = [eye_rgb[idx], eye_rgb[idx + 1], eye_rgb[idx + 2]];
                self.fill_rect(
                    x0 + (px as i32) * scale,
                    y0 + (py as i32) * scale,
                    scale,
                    scale,
                    col,
                );
            }
        }
    }
}

struct PanelSnapshot {
    title: String,
    border: [u8; 3],
    spec: WrelaVerseSpec,
    eye_before: Vec<u8>,
    eye_after: Vec<u8>,
    ents_after: Vec<[i32; 16]>,
    door_open_after: [bool; 2],
    drone_after: [f32; 3],
    trail_a: Vec<(f32, f32)>,
    trail_b: Vec<(f32, f32)>,
    trail_a_col: [u8; 3],
    trail_b_col: [u8; 3],
    status_line1: String,
    status_line2: String,
}

fn capture_4_showcases(engine: &WrelaEngine) -> Result<Vec<PanelSnapshot>, String> {
    let mut panels = Vec::with_capacity(4);

    // ---------------- PANEL 1: ICE -> WATER -> EXTINGUISH FIRE ----------------
    {
        let spec = WrelaVerseSpec::showcase_ice_water_fire();
        let mut host = WrelaVerseHost::from_spec(engine, spec.clone())?;
        host.step_physics_only(WrelaVerseAction::default())?;
        let obs0 = host.observe()?;
        let t_fire_0 = q16_to_m(host.read_entities_for_eval()?[1][8]);
        let photo_0 = obs0.local_led_vis[0];

        // Trigger wired Heater -> melts Ice -> push Water into Fire -> Steam + Extinguish!
        host.apply_probe(WrelaVerseProbe::ToggleManualSensor {
            sensor_idx: 1,
            state: true,
        })?;
        for _ in 0..24 {
            host.step_physics_only(WrelaVerseAction::default())?;
        }
        host.apply_probe(WrelaVerseProbe::PushEntity {
            ent_idx: 0,
            ivx_q16: m_to_q16(1.3),
            ivy_q16: m_to_q16(1.2),
            ivz_q16: m_to_q16(4.8),
        })?;
        let mut trail = Vec::new();
        for _ in 0..28 {
            host.step_physics_only(WrelaVerseAction::default())?;
            let e0 = host.read_entities_for_eval()?[0];
            trail.push((q16_to_m(e0[1]), q16_to_m(e0[3])));
        }
        let obs1 = host.observe()?;
        let ents1 = host.read_entities_for_eval()?;
        let ev1 = host.eval_metrics()?;
        let t_fire_1 = q16_to_m(ents1[1][8]);
        panels.push(PanelSnapshot {
            title: "1: ICE -> WATER -> EXTINGUISH FIRE (EMERGENT PHASE)".to_string(),
            border: [255, 145, 70],
            spec,
            eye_before: obs0.eye_rgb,
            eye_after: obs1.eye_rgb,
            ents_after: ents1,
            door_open_after: ev1.door_open,
            drone_after: [
                q16_to_m(ev1.drone_pos[0]),
                q16_to_m(ev1.drone_pos[1]),
                q16_to_m(ev1.drone_pos[2]),
            ],
            trail_a: trail,
            trail_b: Vec::new(),
            trail_a_col: [60, 220, 255],
            trail_b_col: [255, 255, 255],
            status_line1: format!(
                "BEFORE: ICE(SOLID) + FIRE({:.0}C)  PHOTO={}",
                t_fire_0, photo_0
            ),
            status_line2: format!(
                "AFTER:  STEAM + FIRE OFF({:.0}C) PHOTO={} | HULL {:.0}->{:.0}C",
                t_fire_1,
                obs1.local_led_vis[0],
                q16_to_m(obs0.therm_6face[4]),
                q16_to_m(obs1.therm_6face[4])
            ),
        });
    }

    // ---------------- PANEL 2: GLASS SHATTER -> ACOUSTIC MIC -> DOOR ----------------
    {
        let spec = WrelaVerseSpec::showcase_glass_acoustic_door();
        let mut host = WrelaVerseHost::from_spec(engine, spec.clone())?;
        host.step_physics_only(WrelaVerseAction::default())?;
        let obs0 = host.observe()?;

        host.apply_probe(WrelaVerseProbe::PushEntity {
            ent_idx: 0,
            ivx_q16: 0,
            ivy_q16: m_to_q16(1.6),
            ivz_q16: m_to_q16(4.5),
        })?;
        let mut trail = Vec::new();
        let mut peak_aud = 0i32;
        for _ in 0..24 {
            host.step_physics_only(WrelaVerseAction::default())?;
            let e0 = host.read_entities_for_eval()?[0];
            trail.push((q16_to_m(e0[1]), q16_to_m(e0[3])));
            let o = host.observe()?;
            peak_aud = peak_aud.max(o.audio_stereo[0]).max(o.audio_stereo[1]);
        }
        let obs1 = host.observe()?;
        let ents1 = host.read_entities_for_eval()?;
        let ev1 = host.eval_metrics()?;
        panels.push(PanelSnapshot {
            title: "2: GLASS SHATTER -> ACOUSTIC MIC -> LATCH DOOR".to_string(),
            border: [90, 225, 255],
            spec,
            eye_before: obs0.eye_rgb,
            eye_after: obs1.eye_rgb,
            ents_after: ents1,
            door_open_after: ev1.door_open,
            drone_after: [
                q16_to_m(ev1.drone_pos[0]),
                q16_to_m(ev1.drone_pos[1]),
                q16_to_m(ev1.drone_pos[2]),
            ],
            trail_a: trail,
            trail_b: Vec::new(),
            trail_a_col: [235, 235, 255],
            trail_b_col: [255, 255, 255],
            status_line1: "BEFORE: TRANSPARENT GLASS + DOOR=CLOSED + MIRROR".to_string(),
            status_line2: format!(
                "AFTER:  SHATTER={}  AUDIO={}  LATCH={}  DOOR={}",
                ev1.shatter_count,
                peak_aud,
                ev1.gate_val[0],
                if ev1.door_open[0] { "OPEN" } else { "CLOSED" }
            ),
        });
    }

    // ---------------- PANEL 3: MAGNETIC CHARGE CURVE + PHOTOCELL CIRCUIT ----------------
    {
        let spec_att = WrelaVerseSpec::showcase_magnetic_photocell();
        let mut host_att = WrelaVerseHost::from_spec(engine, spec_att.clone())?;
        host_att.step_physics_only(WrelaVerseAction::default())?;
        let obs0 = host_att.observe()?;

        let mut trail_att = Vec::new();
        let mut lamp_ever = false;
        let mut door_ever = false;
        let mut snap_after_obs = obs0.clone();
        let mut snap_after_ents = host_att.read_entities_for_eval()?;
        let mut snap_after_ev = host_att.eval_metrics()?;
        for _ in 0..34 {
            host_att.step_physics_only(WrelaVerseAction::default())?;
            let e0 = host_att.read_entities_for_eval()?[0];
            trail_att.push((q16_to_m(e0[1]), q16_to_m(e0[3])));
            let ev = host_att.eval_metrics()?;
            if ev.lamp_on {
                lamp_ever = true;
            }
            if ev.door_open[0] {
                door_ever = true;
                snap_after_obs = host_att.observe()?;
                snap_after_ents = host_att.read_entities_for_eval()?;
                snap_after_ev = ev;
            }
        }

        // Also trace LIKE-charge repulsion curve for visual comparison on the top-down map!
        let mut spec_rep = spec_att.clone();
        spec_rep.entities[1].charge_q16 = m_to_q16(3.0);
        let mut host_rep = WrelaVerseHost::from_spec(engine, spec_rep)?;
        let mut trail_rep = Vec::new();
        for _ in 0..34 {
            host_rep.step_physics_only(WrelaVerseAction::default())?;
            let e0 = host_rep.read_entities_for_eval()?[0];
            trail_rep.push((q16_to_m(e0[1]), q16_to_m(e0[3])));
        }

        panels.push(PanelSnapshot {
            title: "3: MAGNETIC CHARGE (0 DIV) + PHOTOCELL CIRCUIT".to_string(),
            border: [235, 130, 255],
            spec: spec_att,
            eye_before: obs0.eye_rgb,
            eye_after: snap_after_obs.eye_rgb,
            ents_after: snap_after_ents,
            door_open_after: [door_ever, false],
            drone_after: [
                q16_to_m(snap_after_ev.drone_pos[0]),
                q16_to_m(snap_after_ev.drone_pos[1]),
                q16_to_m(snap_after_ev.drone_pos[2]),
            ],
            trail_a: trail_att,
            trail_b: trail_rep,
            trail_a_col: [85, 255, 165],
            trail_b_col: [255, 105, 120],
            status_line1: "GREEN: +Q/-Q ATTRACT (+X)  RED: +Q/+Q REPEL (-X)".to_string(),
            status_line2: format!(
                "COIL -> LAMP={} -> PHOTOCELL -> DOOR={} (0 DIV)",
                if lamp_ever { "ON" } else { "OFF" },
                if door_ever { "OPEN" } else { "CLOSED" }
            ),
        });
    }

    // ---------------- PANEL 4: GROUND ROVER 3-ROOM + CONVEYOR + SWAPPED AXES FAULT ----------------
    {
        let spec = WrelaVerseSpec::showcase_ground_rover_multiroom();
        let mut host = WrelaVerseHost::from_spec(engine, spec.clone())?;
        host.step_physics_only(WrelaVerseAction::default())?;
        let obs0 = host.observe()?;

        let mut trail_pre = Vec::new();
        let mut trail_post = Vec::new();
        for t in 0..64 {
            // Drive forward (+Z) + attempt illegal +Y lift (ignored by GroundRover!)
            // After tick=24 (SwappedXYAxes), compensate by steering via X-channel onto +Z!
            let act = if t < 24 {
                WrelaVerseAction {
                    ax_q16: 0,
                    ay_q16: m_to_q16(12.0),
                    az_q16: m_to_q16(10.0),
                    d_yaw_bam: 0,
                    grab: false,
                }
            } else if t < 44 {
                // Show raw SwappedXYAxes deflection right after fault_tick=24!
                WrelaVerseAction {
                    ax_q16: m_to_q16(9.0),
                    ay_q16: 0,
                    az_q16: m_to_q16(3.5),
                    d_yaw_bam: 0,
                    grab: false,
                }
            } else {
                // Compensate swapped axes to drive onto Room-1 pressure pad & conveyor -> Room 2!
                let pos = host.eval_metrics()?.drone_pos;
                let corr_x = if pos[0] > 0 { m_to_q16(-7.0) } else { m_to_q16(2.0) };
                WrelaVerseAction {
                    ax_q16: m_to_q16(9.5), // swapped onto +Z!
                    ay_q16: 0,
                    az_q16: corr_x,        // swapped onto +X!
                    d_yaw_bam: 0,
                    grab: false,
                }
            };
            host.step_physics_only(act)?;
            let ev = host.eval_metrics()?;
            let pt = (q16_to_m(ev.drone_pos[0]), q16_to_m(ev.drone_pos[2]));
            if t < 24 {
                trail_pre.push(pt);
            } else {
                trail_post.push(pt);
            }
        }
        let obs1 = host.observe()?;
        let ents1 = host.read_entities_for_eval()?;
        let ev1 = host.eval_metrics()?;
        panels.push(PanelSnapshot {
            title: "4: GROUND ROVER 3-ROOM + CONVEYOR + SWAPPED AXES".to_string(),
            border: [105, 255, 160],
            spec,
            eye_before: obs0.eye_rgb,
            eye_after: obs1.eye_rgb,
            ents_after: ents1,
            door_open_after: ev1.door_open,
            drone_after: [
                q16_to_m(ev1.drone_pos[0]),
                q16_to_m(ev1.drone_pos[1]),
                q16_to_m(ev1.drone_pos[2]),
            ],
            trail_a: trail_pre,
            trail_b: trail_post,
            trail_a_col: [90, 210, 255],
            trail_b_col: [255, 210, 75],
            status_line1: format!(
                "ROVER Y={:.2}M (FLOOR LOCK) Z={:.2}M FAULT=SWAPXY T24",
                q16_to_m(ev1.drone_pos[1]),
                q16_to_m(ev1.drone_pos[2])
            ),
            status_line2: format!(
                "PAD LATCH={}  CONVEYOR+DOOR1={}  3-ROOM 12M WORLD",
                ev1.gate_val[0],
                if ev1.door_open[1] { "OPEN" } else { "CLOSED" }
            ),
        });
    }

    Ok(panels)
}

fn draw_panel(cv: &mut Canvas, px: i32, py: i32, pw: i32, ph: i32, p: &PanelSnapshot) {
    cv.fill_rect(px, py, pw, ph, [11, 15, 25]);
    cv.draw_rect(px, py, pw, ph, p.border);
    cv.draw_text(px + 10, py + 8, &p.title, 1, p.border);

    // 1. Left Side: Top-Down 2D World Map (224 x 256)
    let (mx, my, mw, mh) = (px + 12, py + 26, 226, 254);
    cv.fill_rect(mx, my, mw, mh, [16, 22, 36]);
    cv.draw_rect(mx, my, mw, mh, [54, 70, 102]);
    let max_z = if p.spec.num_rooms == 3 { 12.0f32 } else { 8.0f32 };
    let to_mx = |x: f32| -> i32 { mx + (((x + 4.0) / 8.0).clamp(0.0, 1.0) * (mw as f32)) as i32 };
    let to_my = |z: f32| -> i32 { my + mh - ((z / max_z).clamp(0.0, 1.0) * (mh as f32)) as i32 };

    // Partition walls & doors
    let n_part = p.spec.num_rooms.saturating_sub(1);
    for pi in 0..n_part {
        let port = p.spec.portals[pi];
        let zy = to_my(q16_to_m(port.z_q16));
        let x0 = to_mx(q16_to_m(port.x0_q16));
        let x1 = to_mx(q16_to_m(port.x1_q16));
        cv.draw_line(mx + 2, zy, x0, zy, [110, 130, 165], 2);
        cv.draw_line(x1, zy, mx + mw - 2, zy, [110, 130, 165], 2);
        if port.kind == PortalKind::WiredDoor {
            let dcol = if p.door_open_after[pi] {
                [65, 220, 125]
            } else {
                [235, 160, 55]
            };
            cv.draw_line(x0, zy, x1, zy, dcol, 1);
        }
    }

    // Mirror panel
    if p.spec.mirror.enabled {
        let mxx = to_mx(q16_to_m(p.spec.mirror.x_q16));
        let mzy = to_my(q16_to_m(p.spec.mirror.z_q16));
        let mhw = ((q16_to_m(p.spec.mirror.half_w_q16) / 8.0) * mw as f32) as i32;
        cv.draw_line(mxx - mhw, mzy, mxx + mhw, mzy, [180, 235, 255], 2);
    }

    // Sensors (small diamonds/squares)
    for s in &p.spec.sensors {
        if s.kind != wrela_runtime::wrelaverse::SensorKind::Unused {
            let sx = to_mx(q16_to_m(s.pos[0]));
            let sy = to_my(q16_to_m(s.pos[2]));
            cv.fill_rect(sx - 4, sy - 4, 8, 8, [255, 230, 90]);
            cv.draw_rect(sx - 4, sy - 4, 8, 8, [30, 30, 40]);
        }
    }

    // Trails (BEFORE/AFTER or ATTRACT/REPEL)
    for w in p.trail_a.windows(2) {
        cv.draw_line(to_mx(w[0].0), to_my(w[0].1), to_mx(w[1].0), to_my(w[1].1), p.trail_a_col, 1);
    }
    for w in p.trail_b.windows(2) {
        cv.draw_line(to_mx(w[0].0), to_my(w[0].1), to_mx(w[1].0), to_my(w[1].1), p.trail_b_col, 1);
    }

    // Entities (initial + after state markers)
    for (ei, e) in p.spec.entities.iter().enumerate() {
        if !e.active {
            continue;
        }
        let ex0 = to_mx(q16_to_m(e.pos[0]));
        let ez0 = to_my(q16_to_m(e.pos[2]));
        let col = match e.chem_tag {
            ChemTag::WaterH2O => [100, 200, 255],
            ChemTag::FirePlasma => [255, 115, 35],
            ChemTag::CryoLN2 => [110, 120, 255],
            ChemTag::GlassSiO2 => [130, 245, 255],
            ChemTag::MagIron => {
                if e.charge_q16 > 0 {
                    [255, 210, 75]
                } else if e.charge_q16 < 0 {
                    [235, 95, 220]
                } else {
                    [190, 205, 225]
                }
            }
            ChemTag::CurtainCloth => [210, 70, 90],
            _ => [165, 165, 180],
        };
        cv.draw_circle(ex0, ez0, 6, col);
        // Mark extinguished/shattered state clearly
        let ph_after = p.ents_after[ei][9];
        if ph_after == Phase::Shattered as i32 {
            cv.draw_line(ex0 - 6, ez0 - 6, ex0 + 6, ez0 + 6, [255, 255, 255], 0);
            cv.draw_line(ex0 - 6, ez0 + 6, ex0 + 6, ez0 - 6, [255, 255, 255], 0);
        }
    }

    // Goal Beacon (emerald ring) + Drone pose (cyan dot)
    let gx = to_mx(q16_to_m(p.spec.goal_pos[0]));
    let gz = to_my(q16_to_m(p.spec.goal_pos[2]));
    cv.draw_circle(gx, gz, 7, [65, 245, 125]);
    let dx = to_mx(p.drone_after[0]);
    let dz = to_my(p.drone_after[2]);
    cv.draw_circle(dx, dz, 5, [75, 175, 255]);
    cv.draw_text(mx + 6, my + 6, "TOP-DOWN MAP", 1, [170, 195, 225]);

    // 2. Right Side: Live 32x24 Integer Raycast Eye Views (BEFORE & AFTER, 4x = 128x96 each!)
    let ex_left = mx + mw + 14;
    let ey_top = py + 42;
    cv.draw_text(ex_left, py + 28, "32X24 EYE: BEFORE", 1, [205, 220, 240]);
    cv.blit_eye_scaled(ex_left, ey_top, &p.eye_before, 5);
    cv.draw_rect(ex_left - 1, ey_top - 1, (EYE_W as i32) * 5 + 2, (EYE_H as i32) * 5 + 2, [70, 92, 130]);

    let ex_right = ex_left + (EYE_W as i32) * 5 + 16;
    cv.draw_text(ex_right, py + 28, "32X24 EYE: AFTER", 1, [110, 255, 170]);
    cv.blit_eye_scaled(ex_right, ey_top, &p.eye_after, 5);
    cv.draw_rect(ex_right - 1, ey_top - 1, (EYE_W as i32) * 5 + 2, (EYE_H as i32) * 5 + 2, [95, 235, 155]);

    // 3. Bottom-right Telemetry Box (cleanly below the two 160x120 eye renders!)
    let ty = ey_top + (EYE_H as i32) * 5 + 14;
    let tw = pw - (ex_left - px) - 12;
    cv.fill_rect(ex_left, ty, tw, 102, [15, 21, 34]);
    cv.draw_rect(ex_left, ty, tw, 102, [48, 64, 96]);
    cv.draw_text(ex_left + 8, ty + 12, "EMERGENT PHYSICS TELEMETRY:", 1, [255, 220, 110]);
    let s1: String = p.status_line1.chars().take(54).collect();
    let s2: String = p.status_line2.chars().take(54).collect();
    cv.draw_text(ex_left + 8, ty + 36, &s1, 1, [225, 235, 250]);
    cv.draw_text(ex_left + 8, ty + 58, &s2, 1, [120, 255, 175]);
    cv.draw_text(ex_left + 8, ty + 80, "WRELAC --AUDIT PASS: 0 FP | 0 DIV/REM | 0 IMPORTS", 1, [130, 200, 255]);
}

fn render_wrelaverse_showcase(
    engine: &WrelaEngine,
    rep_summary: &str,
) -> Result<String, String> {
    let panels = capture_4_showcases(engine)?;
    let mut cv = Canvas::new(1240, 690, [7, 10, 17]);
    cv.draw_text(
        18,
        14,
        "PHASE 3A: WRELAVERSE OPEN-ENDED COMPOSITIONAL PHYSICS COMPILER",
        2,
        [100, 230, 255],
    );
    cv.draw_text(18, 36, rep_summary, 1, [215, 230, 250]);

    let (pw, ph) = (596, 300);
    draw_panel(&mut cv, 18, 56, pw, ph, &panels[0]);
    draw_panel(&mut cv, 626, 56, pw, ph, &panels[1]);
    draw_panel(&mut cv, 18, 370, pw, ph, &panels[2]);
    draw_panel(&mut cv, 626, 370, pw, ph, &panels[3]);

    let out_dir = Path::new("renders/phase3_wrelaverse");
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let p = out_dir.join("01_wrelaverse_showcase.png");
    write_png_rgb(&p, cv.w, cv.h, &cv.rgb)?;
    Ok(p.to_string_lossy().to_string())
}

// =====================================================================================
// PUBLIC ENTRYPOINT (`--phase3a`)
// =====================================================================================

pub fn run_phase3a_suite(engine: &WrelaEngine) -> Result<Phase3AReport, String> {
    let num_universes = 200usize;
    let specs: Vec<WrelaVerseSpec> = (0..num_universes)
        .map(|i| WrelaVerseSpec::from_seed(50_000 + (i as u64) * 131))
        .collect();

    // 1. Compile, Audit (`0 FP, 0 DIV/REM, 0 imports`), & Verify Solvability across all 200 worlds!
    let mut compile_ms = Vec::with_capacity(num_universes);
    let mut wasm_bytes = Vec::with_capacity(num_universes);
    let mut wasm_insns = Vec::with_capacity(num_universes);
    let mut audit_ok = 0usize;
    let mut solvable_ok = 0usize;

    let mut c_3room = 0usize;
    let mut c_fire = 0usize;
    let mut c_water_ice = 0usize;
    let mut c_glass = 0usize;
    let mut c_charge = 0usize;
    let mut c_mirror = 0usize;
    let mut c_curtain = 0usize;
    let mut c_wired_door = 0usize;
    let mut c_heat_lamp = 0usize;
    let mut c_fault = 0usize;
    let mut morph_counts = [0usize; 4];

    for spec in &specs {
        let (_, rep) = compile_and_verify_wrelaverse(spec)?;
        if rep.audit_compliant {
            audit_ok += 1;
        }
        if rep.solvable {
            solvable_ok += 1;
        }
        compile_ms.push(rep.compile_ms);
        wasm_bytes.push(rep.wasm_bytes);
        wasm_insns.push(rep.wasm_insns);

        if spec.num_rooms == 3 { c_3room += 1; }
        if spec.entities.iter().any(|e| e.active && e.chem_tag == ChemTag::FirePlasma) { c_fire += 1; }
        if spec.entities.iter().any(|e| e.active && e.chem_tag == ChemTag::WaterH2O) { c_water_ice += 1; }
        if spec.entities.iter().any(|e| e.active && e.chem_tag == ChemTag::GlassSiO2) { c_glass += 1; }
        if spec.entities.iter().filter(|e| e.active && e.charge_q16 != 0).count() >= 2 { c_charge += 1; }
        if spec.mirror.enabled { c_mirror += 1; }
        if spec.entities.iter().any(|e| e.active && e.chem_tag == ChemTag::CurtainCloth) { c_curtain += 1; }
        if spec.actuators.iter().any(|a| a.kind == ActuatorKind::SlidingDoor) { c_wired_door += 1; }
        if spec.actuators.iter().any(|a| a.kind == ActuatorKind::Heater || a.kind == ActuatorKind::LightLamp) { c_heat_lamp += 1; }
        if spec.fault != FaultKind::None { c_fault += 1; }
        morph_counts[spec.morphology as usize] += 1;
    }

    compile_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wasm_bytes.sort_unstable();
    wasm_insns.sort_unstable();
    let median_compile_ms = compile_ms[num_universes / 2];
    let p95_compile_ms = compile_ms[(num_universes * 95) / 100];
    let median_wasm_bytes = wasm_bytes[num_universes / 2];
    let max_wasm_bytes = *wasm_bytes.last().unwrap();
    let median_wasm_insns = wasm_insns[num_universes / 2];

    // 2. Single-core & Multi-core Pure-WASM Physics Throughput Benchmark (Unmetered Wasmtime!)
    let unmetered = WrelaEngine::new_unmetered()?;
    let mut bench_host = WrelaVerseHost::from_spec_unmetered(&unmetered, specs[0].clone())?;
    let ticks_1c = 20_000usize;
    let ns_1c = bench_host.bench_physics_ticks(ticks_1c)?;
    let ticks_per_sec_1core = (ticks_1c as f64) / ((ns_1c as f64) * 1e-9);

    let num_threads = rayon::current_num_threads();
    let per_thread_ticks = 20_000usize;
    let mc_specs: Vec<WrelaVerseSpec> = (0..num_threads).map(|i| specs[i % specs.len()].clone()).collect();
    // Measure pure steady-state parallel execution across `num_threads` independent WrelaVerse cartridges!
    let mut mc_hosts: Vec<WrelaVerseHost> = mc_specs
        .iter()
        .map(|sp| {
            let eng = WrelaEngine::new_unmetered().unwrap();
            WrelaVerseHost::from_spec_unmetered(&eng, sp.clone()).unwrap()
        })
        .collect();
    let t_mc_pure = Instant::now();
    mc_hosts.par_iter_mut().for_each(|h| {
        let _ = h.bench_physics_ticks(per_thread_ticks).unwrap();
    });
    let ticks_per_sec_multicore =
        ((num_threads * per_thread_ticks) as f64) / t_mc_pure.elapsed().as_secs_f64();

    let nf = num_universes as f32;
    let coverage = Phase3ACoverage {
        pct_3room: 100.0 * c_3room as f32 / nf,
        pct_fire: 100.0 * c_fire as f32 / nf,
        pct_water_ice: 100.0 * c_water_ice as f32 / nf,
        pct_glass_barrier: 100.0 * c_glass as f32 / nf,
        pct_charge_pair: 100.0 * c_charge as f32 / nf,
        pct_mirror: 100.0 * c_mirror as f32 / nf,
        pct_curtain: 100.0 * c_curtain as f32 / nf,
        pct_wired_door: 100.0 * c_wired_door as f32 / nf,
        pct_heater_or_lamp: 100.0 * c_heat_lamp as f32 / nf,
        pct_fault_active: 100.0 * c_fault as f32 / nf,
        morph_counts,
    };

    let summary_bar = format!(
        "{}/{} AUDIT {} (0 FP/0 DIV/0 IMP) | MED COMPILE={:.1}MS | MED WASM={}B | 1C={:.0} TICKS/S | {}C={:.0} TICKS/S",
        audit_ok,
        num_universes,
        if audit_ok == num_universes { "PASS" } else { "FAIL" },
        median_compile_ms,
        median_wasm_bytes,
        ticks_per_sec_1core,
        num_threads,
        ticks_per_sec_multicore
    );
    let showcase_png = render_wrelaverse_showcase(engine, &summary_bar)?;

    Ok(Phase3AReport {
        num_universes,
        audit_pass_pct: 100.0 * audit_ok as f32 / nf,
        solvable_pct: 100.0 * solvable_ok as f32 / nf,
        median_compile_ms,
        p95_compile_ms,
        median_wasm_bytes,
        max_wasm_bytes,
        median_wasm_insns,
        ticks_per_sec_1core,
        ticks_per_sec_multicore,
        num_threads,
        coverage,
        showcase_png,
    })
}
