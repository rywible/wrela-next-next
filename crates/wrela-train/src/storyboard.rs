//! Milestone 8 Part 3 — Pure-Rust Keyframe PNG Storyboard Renderer & Live Pure-WASM Browser Export
//!
//! Zero external image crates: includes a self-contained spec-compliant PNG encoder (zlib stored
//! DEFLATE + CRC32 + Adler32), a crisp 5x7 bitmap font, a 3D software room renderer, and upscaled
//! live 16x12 Eye / Mirror / Thermal-Skin / 360-deg Echo-Radar HUD compositing (`960x540`).
//!
//! Running `./target/release/wrela-bench --render-stills`:
//!   1. Trains & exports the Modular 3-Skill 1.58-bit Ternary Pure-WASM Bank (`skill_{type,grab,throw}.wasm`)
//!   2. Executes REAL Pure-WASM closed-loop episodes (`world3d.wasm` + `skill_*.wasm` + live `wrelac`)
//!      verifying `0 LSB diff` on every tick
//!   3. Saves 6 `960x540` PNG keyframes + `3x2` contact sheet in `renders/m8_storyboard/`
//!      plus `test8b_bend_recovery.png`
//!   4. Exports `viewer/wasm/{world3d,skill_type,skill_grab,skill_throw}.wasm` + `viewer/wasm/tables.json`
//!      so `viewer/index.html` executes the exact compiled `.wasm` modules live in any browser!

use std::fs;
use std::path::Path;

use serde_json::json;
use wrela_runtime::env3d::{
    encode_params_to_key_sequence, extract_drone_mirror_nub_features, AgentObservation,
    CurtainMode, DroneAction, InnerSimParams, InnerWrelaComputer, PhysicalRunResult, World3DHost,
    EYE_H, EYE_W,
};
use wrela_runtime::WrelaEngine;
use wrelac::{compile_file, CompileOptions, OptLevel};

use crate::closed_loop_bench::{
    collect_cortex_4frames, decode_motor_action, encode_cortex_features, estimate_local_pos_q16,
    plan_release_vel_inner, sample_m8_episode, train_and_export_ternary_skill_bank,
    ExportedSkillBankWasm, FastMotorPolicy, M8EpisodeSpec, MotorSubgoal, WasmSkillBankPolicy,
};
use crate::models::Rng;

// ================================ ZERO-DEP PURE-RUST PNG ENCODER ================================

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

pub fn write_png_rgb(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<(), String> {
    assert_eq!(rgb.len(), w * h * 3);
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0u8); // filter type 0 (None)
        let row = &rgb[y * w * 3..(y + 1) * w * 3];
        raw.extend_from_slice(row);
    }

    // Wrap raw scanlines in valid zlib (CMF=0x78, FLG=0x01) with uncompressed DEFLATE stored blocks
    let mut zdata = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zdata.push(0x78);
    zdata.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_last = pos + len >= raw.len();
        zdata.push(if is_last { 0x01 } else { 0x00 });
        let l16 = len as u16;
        zdata.extend_from_slice(&l16.to_le_bytes());
        zdata.extend_from_slice(&(!l16).to_le_bytes());
        zdata.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    zdata.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zdata.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zdata);
    push_chunk(&mut png, b"IEND", &[]);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    fs::write(path, &png).map_err(|e| format!("write png failed: {e}"))
}

// ================================ CANVAS & 5x7 BITMAP FONT ================================

pub(crate) struct Canvas {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) rgb: Vec<u8>,
}

impl Canvas {
    pub(crate) fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self { w, h, rgb }
    }

    #[inline]
    pub(crate) fn set_px(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let idx = ((y as usize) * self.w + (x as usize)) * 3;
            self.rgb[idx] = c[0];
            self.rgb[idx + 1] = c[1];
            self.rgb[idx + 2] = c[2];
        }
    }

    #[inline]
    pub(crate) fn blend_px(&mut self, x: i32, y: i32, c: [u8; 3], alpha: f32) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let idx = ((y as usize) * self.w + (x as usize)) * 3;
            let a = alpha.clamp(0.0, 1.0);
            let ia = 1.0 - a;
            self.rgb[idx] = (self.rgb[idx] as f32 * ia + c[0] as f32 * a) as u8;
            self.rgb[idx + 1] = (self.rgb[idx + 1] as f32 * ia + c[1] as f32 * a) as u8;
            self.rgb[idx + 2] = (self.rgb[idx + 2] as f32 * ia + c[2] as f32 * a) as u8;
        }
    }

    pub(crate) fn fill_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for y in y0.max(0)..(y0 + rh).min(self.h as i32) {
            for x in x0.max(0)..(x0 + rw).min(self.w as i32) {
                self.set_px(x, y, c);
            }
        }
    }

    pub(crate) fn stroke_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for x in x0..(x0 + rw) {
            self.set_px(x, y0, c);
            self.set_px(x, y0 + rh - 1, c);
        }
        for y in y0..(y0 + rh) {
            self.set_px(x0, y, c);
            self.set_px(x0 + rw - 1, y, c);
        }
    }

    pub(crate) fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 3], thick: i32) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let px = (x0 + dx * t).round() as i32;
            let py = (y0 + dy * t).round() as i32;
            for oy in -thick..=thick {
                for ox in -thick..=thick {
                    if ox * ox + oy * oy <= thick * thick + 1 {
                        self.set_px(px + ox, py + oy, c);
                    }
                }
            }
        }
    }

    pub(crate) fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, c: [u8; 3], alpha: f32) {
        let ir = r.ceil() as i32;
        let icx = cx.round() as i32;
        let icy = cy.round() as i32;
        for dy in -ir..=ir {
            for dx in -ir..=ir {
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 <= r * r {
                    if alpha >= 0.99 {
                        self.set_px(icx + dx, icy + dy, c);
                    } else {
                        self.blend_px(icx + dx, icy + dy, c, alpha);
                    }
                }
            }
        }
    }

    fn fill_quad(&mut self, pts: [[f32; 2]; 4], c: [u8; 3], alpha: f32) {
        let min_x = pts.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor() as i32;
        let max_x = pts.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32;
        let min_y = pts.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor() as i32;
        let max_y = pts.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as i32;
        let tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], d: [f32; 2]| -> bool {
            let s1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
            let s2 = (d[0] - b[0]) * (p[1] - b[1]) - (d[1] - b[1]) * (p[0] - b[0]);
            let s3 = (a[0] - d[0]) * (p[1] - d[1]) - (a[1] - d[1]) * (p[0] - d[0]);
            (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0)
        };
        for y in min_y.max(0)..=max_y.min(self.h as i32 - 1) {
            for x in min_x.max(0)..=max_x.min(self.w as i32 - 1) {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                if tri(p, pts[0], pts[1], pts[2]) || tri(p, pts[0], pts[2], pts[3]) {
                    if alpha >= 0.99 {
                        self.set_px(x, y, c);
                    } else {
                        self.blend_px(x, y, c, alpha);
                    }
                }
            }
        }
    }

    pub(crate) fn draw_text(&mut self, x0: i32, y0: i32, s: &str, c: [u8; 3], scale: i32) {
        let mut cx = x0;
        for ch in s.chars() {
            let g = glyph_5x7(ch.to_ascii_uppercase());
            for (ry, &row_bits) in g.iter().enumerate() {
                for rx in 0..5 {
                    if (row_bits & (1 << (4 - rx))) != 0 {
                        self.fill_rect(cx + rx * scale, y0 + (ry as i32) * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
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
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        _ => [0x00; 7],
    }
}

fn mat_rgb(mat: i32, shade: i32) -> [u8; 3] {
    let base: [f32; 3] = match mat {
        0 => [16.0, 22.0, 34.0],
        1 => [72.0, 86.0, 108.0],
        2 => [52.0, 66.0, 88.0],
        3 => [120.0, 126.0, 138.0],
        4 => [239.0, 68.0, 68.0],
        5 => [34.0, 197.0, 94.0],
        6 => [148.0, 163.0, 184.0],
        7 => [249.0, 115.0, 22.0],
        8 => [45.0, 58.0, 78.0],
        9 => [56.0, 189.0, 248.0],
        10 => [250.0, 204.0, 21.0],
        14 => [34.0, 197.0, 94.0],
        15 => [239.0, 68.0, 68.0],
        m if (20..40).contains(&m) => {
            let k = m - 20;
            if k == 19 {
                [34.0, 197.0, 94.0]
            } else if k == 17 {
                [245.0, 158.0, 11.0]
            } else if k >= 12 {
                [96.0, 165.0, 250.0]
            } else {
                [180.0, 196.0, 218.0]
            }
        }
        _ => [100.0, 116.0, 139.0],
    };
    let s = ((shade.max(40) as f32) / 210.0).clamp(0.25, 1.25);
    [
        (base[0] * s).min(255.0) as u8,
        (base[1] * s).min(255.0) as u8,
        (base[2] * s).min(255.0) as u8,
    ]
}

fn project_3d(x: f32, y: f32, z: f32) -> Option<[f32; 3]> {
    // Wide third-person camera framing keypad (-2.75..-0.83), fire (0, 2.0), ball (+1.1, 3.0), goal (z~5.5)
    let (cx, cy, cz) = (0.35f32, 3.65f32, -2.55f32);
    let (tx, ty, tz) = (-0.15f32, 1.05f32, 2.75f32);
    let (mut fx, mut fy, mut fz) = (tx - cx, ty - cy, tz - cz);
    let fl = (fx * fx + fy * fy + fz * fz).sqrt();
    fx /= fl;
    fy /= fl;
    fz /= fl;
    let (mut rx, ry, mut rz) = (fz, 0.0f32, -fx);
    let rl = (rx * rx + rz * rz).sqrt();
    rx /= rl;
    rz /= rl;
    // up = cross(forward, right) -> +Y points UP on screen!
    let ux = fy * rz - fz * ry;
    let uy = fz * rx - fx * rz;
    let uz = fx * ry - fy * rx;

    let (dx, dy, dz) = (x - cx, y - cy, z - cz);
    let px = dx * rx + dy * ry + dz * rz;
    let py = dx * ux + dy * uy + dz * uz;
    let pz = dx * fx + dy * fy + dz * fz;
    if pz < 0.2 {
        return None;
    }
    let focal = 430.0f32;
    Some([320.0 + (px / pz) * focal, 270.0 - (py / pz) * focal, pz])
}

#[derive(Clone)]
struct FrameSnap {
    title: String,
    skill_label: String,
    tick: usize,
    ws: Vec<i32>,
    obs: AgentObservation,
    code_buf: Vec<i32>,
    compiled_ok: bool,
    goal_hit: bool,
    lsb_diff: i32,
    drone_trail: Vec<[f32; 3]>,
    ball_trail: Vec<[f32; 3]>,
}

const KEY_TXT: [&str; 20] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", ",", "G", "W", "R", "D", "T", "BS",
    "CL", "RUN",
];

fn render_frame_960x540(snap: &FrameSnap) -> Canvas {
    let mut cv = Canvas::new(960, 540, [11, 16, 26]);

    // 1. Left Panel (640x540): Wide 3D Room View
    cv.fill_rect(0, 0, 640, 540, [9, 14, 24]);

    // Checkerboard floor
    for gx in -4..4 {
        for gz in 0..8 {
            if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                project_3d(gx as f32, 0.0, gz as f32),
                project_3d((gx + 1) as f32, 0.0, gz as f32),
                project_3d((gx + 1) as f32, 0.0, (gz + 1) as f32),
                project_3d(gx as f32, 0.0, (gz + 1) as f32),
            ) {
                let col = if ((gx + gz) & 1) == 0 {
                    [22, 32, 50]
                } else {
                    [31, 45, 68]
                };
                cv.fill_quad([[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]], [p3[0], p3[1]]], col, 1.0);
            }
        }
    }

    // Back wall & side walls frame
    if let (Some(bl), Some(br), Some(tr), Some(tl)) = (
        project_3d(-4.0, 0.0, 8.0),
        project_3d(4.0, 0.0, 8.0),
        project_3d(4.0, 4.0, 8.0),
        project_3d(-4.0, 4.0, 8.0),
    ) {
        cv.fill_quad([[bl[0], bl[1]], [br[0], br[1]], [tr[0], tr[1]], [tl[0], tl[1]]], [17, 25, 39], 1.0);
        cv.draw_line(bl[0], bl[1], br[0], br[1], [54, 72, 98], 0);
        cv.draw_line(br[0], br[1], tr[0], tr[1], [54, 72, 98], 0);
        cv.draw_line(tr[0], tr[1], tl[0], tl[1], [54, 72, 98], 0);
        cv.draw_line(tl[0], tl[1], bl[0], bl[1], [54, 72, 98], 0);
    }

    // Green goal cup on floor
    let gx = snap.ws[6] as f32 / 65536.0;
    let gz = snap.ws[7] as f32 / 65536.0;
    let gr = snap.ws[8] as f32 / 65536.0;
    let mut prev_gp: Option<[f32; 3]> = None;
    for i in 0..=28 {
        let a = (i as f32 / 28.0) * std::f32::consts::TAU;
        if let Some(p) = project_3d(gx + a.cos() * gr, 0.02, gz + a.sin() * gr) {
            if let Some(pr) = prev_gp {
                let col = if snap.goal_hit { [74, 222, 128] } else { [34, 197, 94] };
                cv.draw_line(pr[0], pr[1], p[0], p[1], col, 1);
            }
            prev_gp = Some(p);
        }
    }
    if let Some(gc) = project_3d(gx, 0.02, gz) {
        let r_px = (430.0 * gr / gc[2]).clamp(8.0, 60.0);
        let fill = if snap.goal_hit { [74, 222, 128] } else { [34, 197, 94] };
        cv.fill_circle(gc[0], gc[1], r_px * 0.72, fill, if snap.goal_hit { 0.48 } else { 0.25 });
    }

    // Fire column + red burn-radius ring
    let fpow = snap.ws[52];
    if fpow > 0 {
        let fx = snap.ws[50] as f32 / 65536.0;
        let fz = snap.ws[51] as f32 / 65536.0;
        let fr = snap.ws[53] as f32 / 65536.0;
        let mut prev_fp: Option<[f32; 3]> = None;
        for i in 0..=28 {
            let a = (i as f32 / 28.0) * std::f32::consts::TAU;
            if let Some(p) = project_3d(fx + a.cos() * fr, 0.02, fz + a.sin() * fr) {
                if let Some(pr) = prev_fp {
                    cv.draw_line(pr[0], pr[1], p[0], p[1], [239, 68, 68], 1);
                }
                prev_fp = Some(p);
            }
        }
        // Layered translucent glowing flame column
        for layer in 0..16 {
            let frac = layer as f32 / 15.0;
            let fy = 0.08 + frac * 1.95;
            if let Some(p) = project_3d(fx, fy, fz) {
                let rad = (430.0 * fr * 0.45 * (1.0 - frac * 0.65) / p[2]).max(3.0);
                let col = if frac < 0.35 {
                    [253, 224, 71]
                } else if frac < 0.7 {
                    [249, 115, 22]
                } else {
                    [239, 68, 68]
                };
                cv.fill_circle(p[0], p[1], rad, col, 0.34);
            }
        }
    }

    // 20-key 3D keypad console & overhead status monitor
    if let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
        project_3d(-2.85, 0.55, 2.00),
        project_3d(-0.65, 0.55, 2.00),
        project_3d(-0.65, 2.30, 2.00),
        project_3d(-2.85, 2.30, 2.00),
    ) {
        cv.fill_quad([[c0[0], c0[1]], [c1[0], c1[1]], [c2[0], c2[1]], [c3[0], c3[1]]], [28, 39, 58], 1.0);
    }
    if let (Some(m0), Some(m1), Some(m2), Some(m3)) = (
        project_3d(-2.75, 2.35, 2.00),
        project_3d(-0.75, 2.35, 2.00),
        project_3d(-0.75, 3.15, 2.00),
        project_3d(-2.75, 3.15, 2.00),
    ) {
        let mcol = if snap.compiled_ok { [22, 163, 74] } else { [20, 30, 46] };
        cv.fill_quad([[m0[0], m0[1]], [m1[0], m1[1]], [m2[0], m2[1]], [m3[0], m3[1]]], mcol, 1.0);
        let bcol = if snap.compiled_ok { [74, 222, 128] } else { [71, 85, 105] };
        cv.draw_line(m0[0], m0[1], m1[0], m1[1], bcol, 0);
        cv.draw_line(m1[0], m1[1], m2[0], m2[1], bcol, 0);
        cv.draw_line(m2[0], m2[1], m3[0], m3[1], bcol, 0);
        cv.draw_line(m3[0], m3[1], m0[0], m0[1], bcol, 0);
    }
    let pressed_kid = snap.ws[41];
    for row in 0..4 {
        for col in 0..5 {
            let kid = row * 5 + col;
            let x0 = -2.75 + col as f32 * 0.40;
            let y0 = 0.64 + row as f32 * 0.38;
            if let (Some(k0), Some(k1), Some(k2), Some(k3)) = (
                project_3d(x0, y0, 1.86),
                project_3d(x0 + 0.32, y0, 1.86),
                project_3d(x0 + 0.32, y0 + 0.30, 1.86),
                project_3d(x0, y0 + 0.30, 1.86),
            ) {
                let kcol = if kid == pressed_kid {
                    [253, 224, 71]
                } else if kid == 19 {
                    [34, 197, 94]
                } else if kid == 17 {
                    [245, 158, 11]
                } else if kid >= 12 {
                    [96, 165, 250]
                } else {
                    [110, 130, 158]
                };
                cv.fill_quad([[k0[0], k0[1]], [k1[0], k1[1]], [k2[0], k2[1]], [k3[0], k3[1]]], kcol, 1.0);
            }
        }
    }

    // Drone breadcrumb trail (cyan) & Ball trajectory trail (coral red)
    for w in snap.drone_trail.windows(2) {
        if let (Some(p0), Some(p1)) = (project_3d(w[0][0], w[0][1], w[0][2]), project_3d(w[1][0], w[1][1], w[1][2])) {
            cv.draw_line(p0[0], p0[1], p1[0], p1[1], [56, 189, 248], 0);
        }
    }
    for w in snap.ball_trail.windows(2) {
        if let (Some(p0), Some(p1)) = (project_3d(w[0][0], w[0][1], w[0][2]), project_3d(w[1][0], w[1][1], w[1][2])) {
            cv.draw_line(p0[0], p0[1], p1[0], p1[1], [248, 113, 113], 1);
        }
    }

    // Red Ball + floor shadow
    let bx = snap.ws[0] as f32 / 65536.0;
    let by = snap.ws[1] as f32 / 65536.0;
    let bz = snap.ws[2] as f32 / 65536.0;
    if let Some(sh) = project_3d(bx, 0.01, bz) {
        let sr = (430.0 * 0.25 / sh[2]).clamp(4.0, 26.0);
        cv.fill_circle(sh[0], sh[1], sr, [5, 8, 14], 0.55);
    }
    if let Some(bp) = project_3d(bx, by, bz) {
        let br = (430.0 * 0.25 / bp[2]).clamp(5.0, 28.0);
        cv.fill_circle(bp[0], bp[1], br, [239, 68, 68], 1.0);
        cv.fill_circle(bp[0] - br * 0.28, bp[1] - br * 0.28, br * 0.32, [254, 202, 202], 0.85);
    }

    // Drone chassis + rigid stylus arm + visibly bent nub tip
    let dx = snap.ws[32] as f32 / 65536.0;
    let dy = snap.ws[33] as f32 / 65536.0;
    let dz = snap.ws[34] as f32 / 65536.0;
    let nx = snap.ws[45] as f32 / 65536.0;
    let ny = snap.ws[46] as f32 / 65536.0;
    let nz = snap.ws[47] as f32 / 65536.0;
    if let Some(dsh) = project_3d(dx, 0.01, dz) {
        let sr = (430.0 * 0.22 / dsh[2]).clamp(4.0, 24.0);
        cv.fill_circle(dsh[0], dsh[1], sr, [5, 8, 14], 0.45);
    }
    if let (Some(dp3), Some(np3)) = (project_3d(dx, dy, dz), project_3d(nx, ny, nz)) {
        cv.draw_line(dp3[0], dp3[1], np3[0], np3[1], [250, 204, 21], 2);
        let dr = (430.0 * 0.22 / dp3[2]).clamp(6.0, 26.0);
        let dcol = if snap.obs.thermal[7] != 0 { [239, 68, 68] } else { [56, 189, 248] };
        cv.fill_circle(dp3[0], dp3[1], dr, dcol, 1.0);
        cv.fill_circle(dp3[0] - dr * 0.25, dp3[1] - dr * 0.25, dr * 0.30, [224, 242, 254], 0.85);
        cv.fill_circle(np3[0], np3[1], 4.5, [253, 224, 71], 1.0);
    }

    // Top overlay banner on 3D panel
    cv.fill_rect(0, 0, 640, 26, [15, 23, 38]);
    cv.draw_text(10, 8, &snap.title, [226, 236, 248], 1);
    let badge_txt = format!("TICK {} | 0 LSB DIFF", snap.tick);
    cv.draw_text(490, 8, &badge_txt, [74, 222, 128], 1);

    // 2. Right Panel (320x540): Eye View, Mirror View, and Live Telemetry HUD
    cv.fill_rect(640, 0, 320, 540, [18, 25, 38]);
    cv.draw_line(640.0, 0.0, 640.0, 540.0, [42, 56, 80], 0);

    // Top: Agent 16x12 First-Person Eye View (288x120 upscaled: 18x10 px per cell)
    cv.draw_text(656, 8, "AGENT 16X12 EYE VIEW", [148, 163, 184], 1);
    let (ex0, ey0, ecw, ech) = (656i32, 22i32, 18i32, 10i32);
    for py in 0..EYE_H {
        for px in 0..EYE_W {
            let idx = py * EYE_W + px;
            let c = mat_rgb(snap.obs.eye_mat[idx], snap.obs.eye_shade[idx]);
            cv.fill_rect(ex0 + px as i32 * ecw, ey0 + py as i32 * ech, ecw, ech, c);
        }
    }
    cv.stroke_rect(ex0 - 1, ey0 - 1, 16 * ecw + 2, 12 * ech + 2, [51, 65, 85]);

    // Middle: Agent 16x12 Chase Mirror View (288x120 upscaled)
    cv.draw_text(656, 152, "AGENT 16X12 CHASE MIRROR", [148, 163, 184], 1);
    let (mx0, my0) = (656i32, 166i32);
    if let Some(ref c) = snap.obs.curtain {
        for py in 0..EYE_H {
            for px in 0..EYE_W {
                let idx = py * EYE_W + px;
                let col = mat_rgb(c.mirror_mat[idx], c.mirror_shade[idx]);
                cv.fill_rect(mx0 + px as i32 * ecw, my0 + py as i32 * ech, ecw, ech, col);
            }
        }
    }
    cv.stroke_rect(mx0 - 1, my0 - 1, 16 * ecw + 2, 12 * ech + 2, [51, 65, 85]);

    // Bottom: Live HUD (Thermal 6-face bars + 360-deg Echo Radar + Code Buffer + Status)
    cv.draw_text(656, 298, "6-FACE THERMAL", [148, 163, 184], 1);
    cv.draw_text(826, 298, "360 ECHO RADAR", [148, 163, 184], 1);
    let tlabels = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"];
    for i in 0..6 {
        let y = 314 + i as i32 * 16;
        cv.draw_text(656, y + 2, tlabels[i], [148, 163, 184], 1);
        cv.fill_rect(676, y, 120, 11, [12, 18, 28]);
        let frac = (snap.obs.thermal[i] as f32 / 12000.0).clamp(0.0, 1.0);
        let bar_c = if frac > 0.6 {
            [239, 68, 68]
        } else if frac > 0.25 {
            [245, 158, 11]
        } else {
            [56, 189, 248]
        };
        cv.fill_rect(676, y, (120.0 * frac) as i32, 11, bar_c);
    }

    // 360-deg Echo Polar Radar
    let (rcx, rcy, rmax) = (878.0f32, 360.0f32, 44.0f32);
    for ring in [rmax, rmax * 0.5] {
        let mut prev: Option<[f32; 2]> = None;
        for i in 0..=24 {
            let a = (i as f32 / 24.0) * std::f32::consts::TAU;
            let p = [rcx + a.cos() * ring, rcy + a.sin() * ring];
            if let Some(pr) = prev {
                cv.draw_line(pr[0], pr[1], p[0], p[1], [42, 56, 80], 0);
            }
            prev = Some(p);
        }
    }
    let mut prev_ep: Option<[f32; 2]> = None;
    let mut first_ep: Option<[f32; 2]> = None;
    for k in 0..16 {
        let ang = (k as f32 / 16.0) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        let d = ((snap.obs.echo_ring[k] as f32 / 4096.0) / 5.0).clamp(0.05, 1.0);
        let p = [rcx + ang.cos() * d * rmax, rcy + ang.sin() * d * rmax];
        if let Some(pr) = prev_ep {
            cv.draw_line(pr[0], pr[1], p[0], p[1], [56, 189, 248], 0);
        } else {
            first_ep = Some(p);
        }
        prev_ep = Some(p);
    }
    if let (Some(a), Some(b)) = (prev_ep, first_ep) {
        cv.draw_line(a[0], a[1], b[0], b[1], [56, 189, 248], 0);
    }

    // Typed Physical Code Buffer
    cv.draw_text(656, 422, "PHYSICAL CODE_BUF:", [148, 163, 184], 1);
    cv.fill_rect(656, 434, 288, 22, [10, 15, 24]);
    cv.stroke_rect(656, 434, 288, 22, [42, 56, 80]);
    let code_str: String = if snap.code_buf.is_empty() {
        "(EMPTY)".to_string()
    } else {
        snap.code_buf
            .iter()
            .map(|&k| KEY_TXT.get(k as usize).copied().unwrap_or("?"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let trimmed = if code_str.len() > 44 { &code_str[..44] } else { &code_str };
    cv.draw_text(662, 441, trimmed, [165, 243, 252], 1);

    // Status lines
    cv.draw_text(656, 468, &format!("SKILL: {}", snap.skill_label), [56, 189, 248], 1);
    let comp_txt = if snap.compiled_ok { "WRELAC: COMPILED OK" } else { "WRELAC: TYPING" };
    let comp_col = if snap.compiled_ok { [74, 222, 128] } else { [245, 158, 11] };
    cv.draw_text(656, 484, comp_txt, comp_col, 1);
    let burn_txt = format!("BURN TICKS: {} | LSB DIFF: {}", snap.ws[55], snap.lsb_diff);
    let burn_col = if snap.ws[55] == 0 { [74, 222, 128] } else { [239, 68, 68] };
    cv.draw_text(656, 500, &burn_txt, burn_col, 1);
    let goal_txt = if snap.goal_hit { "RESULT: GOAL HIT!" } else { "RESULT: IN PROGRESS" };
    let goal_col = if snap.goal_hit { [74, 222, 128] } else { [148, 163, 184] };
    cv.draw_text(656, 516, goal_txt, goal_col, 1);

    cv
}

fn compose_contact_sheet_3x2(frames: &[Canvas; 6]) -> Canvas {
    // 3 cols x 2 rows of 2x-downscaled crisp 480x270 tiles -> 1440x540 contact sheet
    let tw = 480usize;
    let th = 270usize;
    let mut sheet = Canvas::new(tw * 3, th * 2, [9, 14, 24]);
    for (idx, fr) in frames.iter().enumerate() {
        let col = idx % 3;
        let row = idx / 3;
        let ox = col * tw;
        let oy = row * th;
        for y in 0..th {
            for x in 0..tw {
                // 2x2 box filter downscale from 960x540 -> 480x270
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let si = ((y * 2 + dy) * fr.w + (x * 2 + dx)) * 3;
                        r += fr.rgb[si] as u32;
                        g += fr.rgb[si + 1] as u32;
                        b += fr.rgb[si + 2] as u32;
                    }
                }
                sheet.set_px(
                    (ox + x) as i32,
                    (oy + y) as i32,
                    [(r / 4) as u8, (g / 4) as u8, (b / 4) as u8],
                );
            }
        }
        sheet.stroke_rect(ox as i32, oy as i32, tw as i32, th as i32, [42, 56, 80]);
    }
    sheet
}

/// Run a Pure-WASM episode and capture the 6 storyboard keyframes + outcome!
fn capture_pure_wasm_episode(
    engine: &WrelaEngine,
    exported: &ExportedSkillBankWasm,
    spec: M8EpisodeSpec,
    title_prefix: &str,
) -> Result<(Vec<FrameSnap>, [f32; 3], Vec<i32>, bool, bool, bool, i32), String> {
    let mut host = World3DHost::new(engine, CurtainMode::On)?;
    let mut wasm_pol = WasmSkillBankPolicy::new(engine, exported)?;

    let (frames, mut dp) = collect_cortex_4frames(engine, &mut host, spec)?;
    let mut obs = frames.last().unwrap().clone();
    let cfeat = encode_cortex_features(&frames);
    let cpred = exported.cortex.forward_with_budget(&cfeat, None, None);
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
    let target_keys = full_keys[..full_keys.len().saturating_sub(1)].to_vec();

    let mut snaps: Vec<Option<FrameSnap>> = vec![None; 6];
    let mut drone_trail: Vec<[f32; 3]> = Vec::new();
    let mut ball_trail: Vec<[f32; 3]> = Vec::new();

    let take_snap = |host: &World3DHost,
                     obs: &AgentObservation,
                     tick: usize,
                     title: &str,
                     skill: &str,
                     comp: bool,
                     hit: bool,
                     lsb: i32,
                     dt: &[[f32; 3]],
                     bt: &[[f32; 3]]|
     -> Result<FrameSnap, String> {
        let ws = host.host_world_state_for_rendering()?;
        let cb = host.read_physical_code_buf()?;
        Ok(FrameSnap {
            title: title.to_string(),
            skill_label: skill.to_string(),
            tick,
            ws,
            obs: obs.clone(),
            code_buf: cb,
            compiled_ok: comp,
            goal_hit: hit,
            lsb_diff: lsb,
            drone_trail: dt.to_vec(),
            ball_trail: bt.to_vec(),
        })
    };

    // Keyframe 0: Observe passive ball drop
    snaps[0] = Some(take_snap(
        &host,
        &obs,
        16,
        &format!("{title_prefix} 01: PASSIVE OBSERVE"),
        "cortex_net (4 frames)",
        false,
        false,
        0,
        &drone_trail,
        &ball_trail,
    )?);

    let mut compiled_sim: Option<InnerWrelaComputer> = None;
    let mut phase = 0u8;
    let mut retract_ticks = 0usize;
    let mut bend_injected = false;
    let mut planned_v = [0.0f32, 2.2, 4.4];
    let mut was_holding = false;
    let mut held_mf = extract_drone_mirror_nub_features(&obs);
    let mut best_dodge_score = -1.0f32;
    let mut last_step_t = 0usize;

    for step_t in 0..760 {
        last_step_t = step_t;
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

        let raw_out = wasm_pol.infer_step(&obs, &dp, subgoal, &held_mf)?;
        let act = decode_motor_action(&raw_out);

        let prev_len = dp.code_len;
        let prev_run = dp.run_trigger_count;
        let (next_obs, next_dp, run_ev) = host.step_drone(engine, act)?;
        let ws_now = host.host_world_state_for_rendering()?;
        if step_t % 2 == 0 {
            drone_trail.push([
                ws_now[32] as f32 / 65536.0,
                ws_now[33] as f32 / 65536.0,
                ws_now[34] as f32 / 65536.0,
            ]);
            ball_trail.push([
                ws_now[0] as f32 / 65536.0,
                ws_now[1] as f32 / 65536.0,
                ws_now[2] as f32 / 65536.0,
            ]);
        }

        if retract_ticks > 0 {
            retract_ticks -= 1;
        }
        if phase == 0 {
            // Keyframe 1: Mid-typing physical keycap poke
            if snaps[1].is_none() && next_dp.code_len >= 5 && next_dp.code_len != prev_len {
                snaps[1] = Some(take_snap(
                    &host,
                    &next_obs,
                    16 + step_t,
                    &format!("{title_prefix} 02: PHYSICAL KEYPAD POKE"),
                    "skill_type.wasm",
                    false,
                    false,
                    wasm_pol.max_abs_lsb_diff,
                    &drone_trail,
                    &ball_trail,
                )?);
            }
            if next_dp.code_len != prev_len || next_dp.run_trigger_count != prev_run {
                retract_ticks = 6;
            }
            if let Some(Ok(PhysicalRunResult { sim, .. })) = run_ev {
                compiled_sim = Some(sim);
                phase = 1;
                retract_ticks = 0;
                // Keyframe 2: Physical RUN -> wrelac compiled!
                snaps[2] = Some(take_snap(
                    &host,
                    &next_obs,
                    16 + step_t,
                    &format!("{title_prefix} 03: RUN + WRELAC COMPILE"),
                    "skill_type.wasm",
                    true,
                    false,
                    wasm_pol.max_abs_lsb_diff,
                    &drone_trail,
                    &ball_trail,
                )?);
            }
        } else if phase == 1 {
            // Keyframe 3: Mid-transit actively curving past the fire column (x near fire_x)!
            let dx_m = ws_now[32] as f32 / 65536.0;
            let fx_m = ws_now[50] as f32 / 65536.0;
            let dodge_score = 1.0 / (0.25 + (dx_m - fx_m).abs()) + (next_obs.thermal[6] as f32 / 16000.0);
            if dodge_score > best_dodge_score || snaps[3].is_none() {
                best_dodge_score = dodge_score;
                snaps[3] = Some(take_snap(
                    &host,
                    &next_obs,
                    16 + step_t,
                    &format!("{title_prefix} 04: LIVE FIRE DODGE"),
                    "skill_grab.wasm",
                    true,
                    false,
                    wasm_pol.max_abs_lsb_diff,
                    &drone_trail,
                    &ball_trail,
                )?);
            }
            if next_dp.holding_ball {
                was_holding = true;
                if let Some(sim) = compiled_sim.as_mut() {
                    planned_v = plan_release_vel_inner(sim, estimate_local_pos_q16(&next_obs))?;
                }
                phase = 2;
                // Keyframe 4: Physical ball grab!
                snaps[4] = Some(take_snap(
                    &host,
                    &next_obs,
                    16 + step_t,
                    &format!("{title_prefix} 05: PHYSICAL BALL GRAB"),
                    "skill_grab.wasm",
                    true,
                    false,
                    wasm_pol.max_abs_lsb_diff,
                    &drone_trail,
                    &ball_trail,
                )?);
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

    let mut any_hit = false;
    let mut hit_snap: Option<FrameSnap> = None;
    if phase == 3 {
        for ct in 0..56 {
            let (co, _, _) = host.step_drone(engine, DroneAction::default())?;
            let ws_now = host.host_world_state_for_rendering()?;
            if ct % 2 == 0 {
                ball_trail.push([
                    ws_now[0] as f32 / 65536.0,
                    ws_now[1] as f32 / 65536.0,
                    ws_now[2] as f32 / 65536.0,
                ]);
            }
            let em_t = host.host_eval_metrics()?;
            if em_t.hit_goal && !any_hit {
                any_hit = true;
                hit_snap = Some(take_snap(
                    &host,
                    &co,
                    16 + last_step_t + ct,
                    &format!("{title_prefix} 06: PHYSICAL THROW GOAL HIT"),
                    "skill_throw.wasm",
                    compiled_sim.is_some(),
                    true,
                    wasm_pol.max_abs_lsb_diff,
                    &drone_trail,
                    &ball_trail,
                )?);
            }
            obs = co;
        }
    }
    snaps[5] = Some(match hit_snap {
        Some(s) => s,
        None => take_snap(
            &host,
            &obs,
            760,
            &format!("{title_prefix} 06: THROW OUTCOME"),
            "skill_throw.wasm",
            compiled_sim.is_some(),
            any_hit,
            wasm_pol.max_abs_lsb_diff,
            &drone_trail,
            &ball_trail,
        )?,
    });

    let em = host.host_eval_metrics()?;
    let fallback = snaps[0].clone().unwrap();
    let final_snaps: Vec<FrameSnap> = snaps
        .into_iter()
        .map(|s| s.unwrap_or_else(|| fallback.clone()))
        .collect();
    Ok((
        final_snaps,
        planned_v,
        target_keys,
        compiled_sim.is_some(),
        em.drone_burn_ticks == 0,
        any_hit,
        wasm_pol.max_abs_lsb_diff,
    ))
}

/// Generate the `renders/m8_storyboard/*.png` keyframes + `3x2` contact sheet AND export
/// `viewer/wasm/{world3d,skill_type,skill_grab,skill_throw}.wasm` + `viewer/wasm/tables.json`!
pub fn render_m8_storyboard_and_viewer(engine: &WrelaEngine) -> Result<(), String> {
    println!("[storyboard] Training & exporting Modular 3-Skill 1.58-bit Ternary Pure-WASM Bank...");
    let exported = train_and_export_ternary_skill_bank(engine, 101)?;
    for s in &exported.skills {
        if !s.audit_ok {
            return Err(format!("skill {} failed 0-FP/0-DIV/0-import audit", s.name));
        }
    }

    // 1. Find a verified Test 8A full end-to-end Pure-WASM Goal Hit + Burn-Free episode
    let mut te_rng = Rng::new(89_001);
    let mut best_8a = None;
    let mut viewer_episodes = Vec::new();

    for i in 0..12 {
        let spec = sample_m8_episode(&mut te_rng, 89_100 + i as i32, true, false);
        let (snaps, pvel, tkeys, comp, bf, hit, lsb) =
            capture_pure_wasm_episode(engine, &exported, spec, "TEST 8A")?;
        if lsb != 0 {
            return Err(format!("non-zero LSB diff {lsb} during Pure-WASM storyboard capture"));
        }
        if viewer_episodes.len() < 6 && comp && bf {
            let ep = spec.ep;
            viewer_episodes.push(json!({
                "reset_cfg": [
                    ep.ball_pos[0], ep.ball_pos[1], ep.ball_pos[2],
                    ep.ball_vel[0], ep.ball_vel[1], ep.ball_vel[2],
                    ep.goal_x, ep.goal_z, ep.goal_radius,
                    ep.barrier_x0, ep.barrier_x1, ep.barrier_y1, ep.barrier_z0,
                    ep.gravity_y, ep.wind_x, ep.restitution_q16
                ],
                "reset_cfg2": [ep.drag_q16, ep.ramp_x0, ep.ramp_x1, ep.ramp_slope_q16],
                "noise_cfg": [ep.noise.ep_seed, ep.noise.sensor_noise_q, ep.noise.wind_gust_q, ep.noise.cam_jitter_bam],
                "obj_props": [
                    ep.obj_props.ball_mass_q16, ep.obj_props.ball_chem.id(),
                    ep.obj_props.fire_x_q16, ep.obj_props.fire_z_q16,
                    ep.obj_props.fire_power_q16, ep.obj_props.fire_radius_q16,
                    ep.obj_props.fire_updraft_q16, ep.obj_props.sense_noise_q
                ],
                "init_pert": [spec.init_pert.nub_offset_x_q16, spec.init_pert.nub_offset_y_q16],
                "target_keys": tkeys,
                "planned_vel": pvel
            }));
        }
        if best_8a.is_none() && comp && bf && hit {
            best_8a = Some((i, snaps));
        }
    }

    let (ep8a_idx, snaps8a) = best_8a.ok_or("no Test 8A Pure-WASM goal-hit episode found for storyboard")?;
    let out_dir = Path::new("renders/m8_storyboard");
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir renders failed: {e}"))?;

    let fnames = [
        "01_observe.png",
        "02_keypad_poke.png",
        "03_compile_run.png",
        "04_fire_dodge.png",
        "05_ball_grab.png",
        "06_throw_goal.png",
    ];
    let mut rendered_canvases = Vec::with_capacity(6);
    for (idx, fname) in fnames.iter().enumerate() {
        let cv = render_frame_960x540(&snaps8a[idx]);
        let p = out_dir.join(fname);
        write_png_rgb(&p, cv.w, cv.h, &cv.rgb)?;
        rendered_canvases.push(cv);
    }
    let arr6: [Canvas; 6] = rendered_canvases
        .try_into()
        .map_err(|_| "expected 6 frames".to_string())?;
    let sheet = compose_contact_sheet_3x2(&arr6);
    write_png_rgb(&out_dir.join("storyboard_m8.png"), sheet.w, sheet.h, &sheet.rgb)?;
    println!(
        "[storyboard] Saved 6 960x540 stills + 3x2 contact sheet from Pure-WASM Test 8A ep#{ep8a_idx} (GOAL HIT, 0 burns, 0 LSB diff) -> renders/m8_storyboard/"
    );

    // 2. Capture a verified Test 8B mid-episode bend recovery still
    let mut tb_rng = Rng::new(89_501);
    let mut best_8b = None;
    for i in 0..12 {
        let spec = sample_m8_episode(&mut tb_rng, 89_500 + i as i32, false, true);
        let (snaps, _, _, comp, _, hit, lsb) =
            capture_pure_wasm_episode(engine, &exported, spec, "TEST 8B BEND")?;
        if lsb != 0 {
            return Err(format!("non-zero LSB diff {lsb} on Test 8B"));
        }
        if best_8b.is_none() && comp && hit {
            best_8b = Some((i, snaps));
        }
    }
    if let Some((ep8b_idx, snaps8b)) = best_8b {
        let cv8b = render_frame_960x540(&snaps8b[5]);
        write_png_rgb(&out_dir.join("test8b_bend_recovery.png"), cv8b.w, cv8b.h, &cv8b.rgb)?;
        println!(
            "[storyboard] Saved Test 8B Pure-WASM mid-bend recovery still (ep#{ep8b_idx}, GOAL HIT, 0 LSB diff) -> renders/m8_storyboard/test8b_bend_recovery.png"
        );
    }

    // 3. Export REAL compiled .wasm binaries + tables.json into viewer/wasm/ for browser execution!
    let viewer_dir = Path::new("viewer/wasm");
    fs::create_dir_all(viewer_dir).map_err(|e| format!("mkdir viewer/wasm failed: {e}"))?;

    let world_compiled = compile_file(
        Path::new("worlds/world3d.Wrela"),
        &CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        },
    )?;
    fs::write(viewer_dir.join("world3d.wasm"), &world_compiled.wasm_bytes)
        .map_err(|e| format!("write world3d.wasm failed: {e}"))?;

    let mut world_bufs = serde_json::Map::new();
    for b in &world_compiled.buffers {
        world_bufs.insert(b.name.clone(), json!({ "offset": b.base, "len": b.total_bytes / 4 }));
    }

    let mut skills_json = Vec::new();
    for s in &exported.skills {
        let wfile = format!("{}.wasm", s.name);
        fs::write(viewer_dir.join(&wfile), &s.compiled.wasm_bytes)
            .map_err(|e| format!("write {wfile} failed: {e}"))?;
        let mut sbufs = serde_json::Map::new();
        for b in &s.compiled.buffers {
            sbufs.insert(b.name.clone(), json!({ "offset": b.base, "len": b.total_bytes / 4 }));
        }
        skills_json.push(json!({
            "name": s.name,
            "wasm_file": wfile,
            "ticks": s.frozen.cfg.max_ticks,
            "buffers": sbufs,
            "tables": {
                "w_in_pos": s.tables.w_in_pos,
                "w_in_neg": s.tables.w_in_neg,
                "w_in_scale": s.tables.w_in_scale,
                "b_in_tbl": s.tables.b_in,
                "w_rec_pos": s.tables.w_rec_pos,
                "w_rec_neg": s.tables.w_rec_neg,
                "w_rec_scale": s.tables.w_rec_scale,
                "g_sd_tbl": s.tables.g_sd,
                "w_out_pos": s.tables.w_out_pos,
                "w_out_neg": s.tables.w_out_neg,
                "w_out_scale": s.tables.w_out_scale,
                "b_out_tbl": s.tables.b_out,
            }
        }));
    }

    let tables_doc = json!({
        "world_buffers": world_bufs,
        "skills": skills_json,
        "episodes": viewer_episodes,
    });
    fs::write(
        viewer_dir.join("tables.json"),
        serde_json::to_string(&tables_doc).map_err(|e| format!("json err: {e}"))?,
    )
    .map_err(|e| format!("write tables.json failed: {e}"))?;

    println!(
        "[viewer] Exported live Pure-WASM bundle (world3d.wasm={} B + skill_{{type,grab,throw}}.wasm + tables.json) -> viewer/wasm/",
        world_compiled.wasm_bytes.len()
    );

    Ok(())
}
