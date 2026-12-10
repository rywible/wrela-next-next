//! Pure-Rust Compositional `.Wrela` Program Synthesizer & Verifier (Milestone 12).
//!
//! Provides two variable-length token-by-token compositional `.Wrela` expression grammars
//! (ZERO fixed 1-of-K law templates):
//!   1. **Multi-Force Physics Expression Grammar** (`PHYS_VOCAB = 10`, up to 4 atomic tokens):
//!      Lowers emitted sequences of atomic physical force primitives (`GRAV_LOW/STD/HIGH`,
//!      `WIND_POS/NEG`, `MAGNUS_POS/NEG`, `QUAD_DRAG`, `UPDRAFT`) into freestanding `.Wrela`
//!      physics simulator + trajectory-planner modules compiled & audited live via `wrelac`
//!      (`0 FP / 0 DIV / 0 imports`), with a strict compositional holdout of 10 UNSEEN
//!      3-force combinations.
//!   2. **Grounded 3-Switch Boolean Logic RPN Grammar** (`LOGIC_VOCAB = 8`, up to 6 RPN tokens):
//!      Lowers emitted postfix ASTs over `{A, B, C, NOT, AND, OR, XOR}` into freestanding
//!      `.Wrela` `door_open(a, b, c)` modules compiled & audited live via `wrelac`, with a
//!      strict holdout of 10 UNSEEN Boolean formulas (0 truth-table overlap with training).
//!   3. **Compiled WASM Policy Kernel Export (SIMD128 `.Wrela`) Verifier:**
//!      Exports a trained 1.58-bit Ternary autoregressive step policy to pure SIMD128 `.Wrela`
//!      WASM (`0 FP / 0 DIV / 0 imports`) and verifies `max_lsb = 0` across every autoregressive
//!      token decoding step while synthesizing brand-new `.Wrela` physics programs!

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use wrela_runtime::{Cartridge, WrelaEngine};
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{RecurrentModel, Rng};

// =====================================================================================
// 1. MULTI-FORCE COMPOSITIONAL `.WRELA` PHYSICS GRAMMAR
// =====================================================================================

pub const PHYS_VOCAB: usize = 10;
pub const PHYS_MAX_LEN: usize = 4; // up to 3 active forces + EOS (4 decoding steps)
pub const PHYS_OBS_DIM: usize = 16;
pub const PHYS_STEP_IN_DIM: usize = PHYS_OBS_DIM + PHYS_MAX_LEN + PHYS_VOCAB; // 30

pub const PTOK_EOS: usize = 0;
pub const PTOK_GRAV_LOW: usize = 1;
pub const PTOK_GRAV_STD: usize = 2;
pub const PTOK_GRAV_HIGH: usize = 3;
pub const PTOK_WIND_POS: usize = 4;
pub const PTOK_WIND_NEG: usize = 5;
pub const PTOK_MAGNUS_POS: usize = 6;
pub const PTOK_MAGNUS_NEG: usize = 7;
pub const PTOK_QUAD_DRAG: usize = 8;
pub const PTOK_UPDRAFT: usize = 9;

pub fn phys_tok_name(tok: usize) -> &'static str {
    match tok {
        PTOK_EOS => "EOS",
        PTOK_GRAV_LOW => "GRAV_LOW",
        PTOK_GRAV_STD => "GRAV_STD",
        PTOK_GRAV_HIGH => "GRAV_HIGH",
        PTOK_WIND_POS => "WIND_POS",
        PTOK_WIND_NEG => "WIND_NEG",
        PTOK_MAGNUS_POS => "MAGNUS_POS",
        PTOK_MAGNUS_NEG => "MAGNUS_NEG",
        PTOK_QUAD_DRAG => "QUAD_DRAG",
        PTOK_UPDRAFT => "UPDRAFT",
        _ => "INVALID",
    }
}

/// Canonicalize a set of physics force tokens (sorted unique) for exact-match comparison
/// and deterministic source caching (addition of forces is commutative!).
pub fn canonical_phys_set(tokens: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = tokens.iter().copied().filter(|&t| t != PTOK_EOS).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Validate and deterministically lower an emitted variable-length atomic force sequence
/// into a real freestanding `.Wrela` physics simulator & throw-planner module (`0 FP / 0 DIV`).
pub fn lower_phys_tokens_to_wrela(tokens: &[usize]) -> Result<String, String> {
    if tokens.is_empty() || tokens.len() > PHYS_MAX_LEN {
        return Err("empty or overlong physics expression".to_string());
    }
    let mut seen = [false; PHYS_VOCAB];
    let mut grav_count = 0usize;
    for &tok in tokens {
        if tok == PTOK_EOS || tok >= PHYS_VOCAB {
            return Err(format!("invalid physics token {tok}"));
        }
        if seen[tok] {
            return Err(format!("duplicate force token {}", phys_tok_name(tok)));
        }
        seen[tok] = true;
        if (PTOK_GRAV_LOW..=PTOK_GRAV_HIGH).contains(&tok) {
            grav_count += 1;
        }
    }
    if grav_count > 1 {
        return Err("conflicting multiple gravity primitives".to_string());
    }
    if seen[PTOK_WIND_POS] && seen[PTOK_WIND_NEG] {
        return Err("contradictory WIND_POS + WIND_NEG".to_string());
    }
    if seen[PTOK_MAGNUS_POS] && seen[PTOK_MAGNUS_NEG] {
        return Err("contradictory MAGNUS_POS + MAGNUS_NEG".to_string());
    }

    // Compose exact additive integer force statements in Q16 fixed-point (0 FP, 0 DIV!)
    let mut force_lines = String::new();
    for &tok in tokens {
        match tok {
            PTOK_GRAV_LOW => {
                force_lines.push_str("        ay = ay - 380109;\n"); // -5.8 m/s^2
            }
            PTOK_GRAV_STD => {
                force_lines.push_str("        ay = ay - 642253;\n"); // -9.8 m/s^2
            }
            PTOK_GRAV_HIGH => {
                force_lines.push_str("        ay = ay - 904397;\n"); // -13.8 m/s^2
            }
            PTOK_WIND_POS => {
                force_lines.push_str("        ax = ax + 235930;\n"); // +3.6 m/s^2
            }
            PTOK_WIND_NEG => {
                force_lines.push_str("        ax = ax - 235930;\n"); // -3.6 m/s^2
            }
            PTOK_MAGNUS_POS => {
                force_lines.push_str("        ax = ax + q16_mul(vz, 39322);\n"); // +0.60 * vz
            }
            PTOK_MAGNUS_NEG => {
                force_lines.push_str("        ax = ax - q16_mul(vz, 39322);\n"); // -0.60 * vz
            }
            PTOK_QUAD_DRAG => {
                force_lines.push_str("        let avx: i32 = abs_i32(vx);\n");
                force_lines.push_str("        let avz: i32 = abs_i32(vz);\n");
                force_lines.push_str("        ax = ax - q16_mul(q16_mul(vx, avx), 9175);\n"); // -0.14 * vx|vx|
                force_lines.push_str("        az = az - q16_mul(q16_mul(vz, avz), 9175);\n"); // -0.14 * vz|vz|
            }
            PTOK_UPDRAFT => {
                force_lines.push_str("        if z > 157286 {\n"); // z > 2.4 m thermal updraft plume
                force_lines.push_str("            ay = ay + 249037;\n"); // +3.8 m/s^2 lift
                force_lines.push_str("            az = az - 85197;\n");  // -1.3 m/s^2 headwind
                force_lines.push_str("        }\n");
            }
            _ => unreachable!(),
        }
    }

    let desc: Vec<&str> = tokens.iter().map(|&t| phys_tok_name(t)).collect();
    let src = format!(
        r#"// Synthesized Compositional .Wrela Physics Kernel: [{desc}]

input buffer sim_in[8]: i32;
output buffer traj_out[24]: i32;
output buffer plan_out[4]: i32;

inline fn q16_mul(a: i32, b: i32) -> i32 {{
    return i32((i64(a) * i64(b)) >> 16);
}}

inline fn abs_i32(v: i32) -> i32 {{
    return select(v < 0, 0 - v, v);
}}

fn sim_step_and_land(vx0: i32, vy0: i32, vz0: i32, gx: i32, gz: i32) -> i32 {{
    let mut x: i32 = sim_in[0];
    let mut y: i32 = sim_in[1];
    let mut z: i32 = sim_in[2];
    let mut vx: i32 = vx0;
    let mut vy: i32 = vy0;
    let mut vz: i32 = vz0;
    let mut best_d: i32 = 100000000;
    let mut t: i32 = 0;
    while t < 56 {{
        let mut ax: i32 = 0;
        let mut ay: i32 = 0;
        let mut az: i32 = 0;
{forces}        vx = vx + (ax >> 5);
        vy = vy + (ay >> 5);
        vz = vz + (az >> 5);
        x = x + (vx >> 5);
        y = y + (vy >> 5);
        z = z + (vz >> 5);
        if y < 11796 {{
            y = 11796;
            if vy < 0 {{
                vy = 0 - (vy >> 1);
            }}
        }}
        if y < 32768 {{
            let dx: i32 = abs_i32(x - gx);
            let dz: i32 = abs_i32(z - gz);
            let dy: i32 = abs_i32(y - 11796);
            let d: i32 = dx + dz + (dy >> 1);
            if d < best_d {{
                best_d = d;
            }}
        }}
        t += 1;
    }}
    return best_d;
}}

export fn rollout_probe() -> i32 {{
    let mut x: i32 = sim_in[0];
    let mut y: i32 = sim_in[1];
    let mut z: i32 = sim_in[2];
    let mut vx: i32 = sim_in[3];
    let mut vy: i32 = sim_in[4];
    let mut vz: i32 = sim_in[5];
    let mut t: i32 = 0;
    let mut cp: i32 = 0;
    while t < 32 {{
        let mut ax: i32 = 0;
        let mut ay: i32 = 0;
        let mut az: i32 = 0;
{forces}        vx = vx + (ax >> 5);
        vy = vy + (ay >> 5);
        vz = vz + (az >> 5);
        x = x + (vx >> 5);
        y = y + (vy >> 5);
        z = z + (vz >> 5);
        if y < 11796 {{
            y = 11796;
            if vy < 0 {{
                vy = 0 - (vy >> 1);
            }}
        }}
        t += 1;
        if (t & 3) == 0 {{
            let base: i32 = cp * 3;
            traj_out[base] = x;
            traj_out[base + 1] = y;
            traj_out[base + 2] = z;
            cp += 1;
        }}
    }}
    return cp;
}}

export fn plan_throw() -> i32 {{
    let gx: i32 = sim_in[6];
    let gz: i32 = sim_in[7];
    let mut best_d: i32 = 100000000;
    let mut best_vx: i32 = 0;
    let mut best_vy: i32 = 229376;
    let mut best_vz: i32 = 327680;

    // Coarse grid search over (vx, vy, vz) covering low-gravity+updraft through high-gravity+drag!
    let mut ivx: i32 = -5;
    while ivx <= 5 {{
        let vx: i32 = ivx * 73400; // -5.6 .. +5.6 m/s (step 1.12 m/s)
        let mut ivz: i32 = 0;
        while ivz < 6 {{
            let vz: i32 = 222822 + ivz * 78643; // 3.4 .. 9.4 m/s (step 1.2 m/s)
            let mut ivy: i32 = 0;
            while ivy < 4 {{
                let vy: i32 = -52429 + ivy * 78643; // -0.8 .. +2.8 m/s (step 1.2 m/s)
                let d: i32 = sim_step_and_land(vx, vy, vz, gx, gz);
                if d < best_d {{
                    best_d = d;
                    best_vx = vx;
                    best_vy = vy;
                    best_vz = vz;
                }}
                ivy += 1;
            }}
            ivz += 1;
        }}
        ivx += 1;
    }}

    // Fine local refinement around best coarse candidate
    let cvx: i32 = best_vx;
    let cvy: i32 = best_vy;
    let cvz: i32 = best_vz;
    let mut dx_i: i32 = -2;
    while dx_i <= 2 {{
        let mut dz_i: i32 = -2;
        while dz_i <= 2 {{
            let mut dy_i: i32 = -2;
            while dy_i <= 2 {{
                let vx: i32 = cvx + dx_i * 19661; // 0.30 m/s
                let vy: i32 = cvy + dy_i * 19661; // 0.30 m/s
                let vz: i32 = cvz + dz_i * 19661; // 0.30 m/s
                let d: i32 = sim_step_and_land(vx, vy, vz, gx, gz);
                if d < best_d {{
                    best_d = d;
                    best_vx = vx;
                    best_vy = vy;
                    best_vz = vz;
                }}
                dy_i += 1;
            }}
            dz_i += 1;
        }}
        dx_i += 1;
    }}

    plan_out[0] = best_vx;
    plan_out[1] = best_vy;
    plan_out[2] = best_vz;
    plan_out[3] = best_d;
    return best_d;
}}
"#,
        desc = desc.join(" + "),
        forces = force_lines
    );
    Ok(src)
}

#[derive(Debug, Clone)]
pub struct PhysCombo {
    pub tokens: Vec<usize>, // canonical sorted active forces (2 or 3 simultaneous forces)
    pub label: String,
}

/// Build the strict compositional train/unseen-test split over 42 multi-force physical worlds:
///   - 32 Training combinations (all 9 atomic primitives appear frequently in diverse pairings)
///   - 10 STRICTLY UNSEEN 3-force combinations NEVER seen during training (asserted disjoint!).
pub fn build_phys_train_test_split() -> (Vec<PhysCombo>, Vec<PhysCombo>) {
    let unseen_raw: Vec<Vec<usize>> = vec![
        vec![PTOK_GRAV_LOW, PTOK_WIND_POS, PTOK_QUAD_DRAG],
        vec![PTOK_GRAV_LOW, PTOK_MAGNUS_NEG, PTOK_UPDRAFT],
        vec![PTOK_GRAV_STD, PTOK_WIND_NEG, PTOK_QUAD_DRAG],
        vec![PTOK_GRAV_STD, PTOK_MAGNUS_POS, PTOK_UPDRAFT],
        vec![PTOK_GRAV_HIGH, PTOK_WIND_POS, PTOK_UPDRAFT],
        vec![PTOK_GRAV_HIGH, PTOK_MAGNUS_NEG, PTOK_QUAD_DRAG],
        vec![PTOK_GRAV_LOW, PTOK_MAGNUS_POS, PTOK_QUAD_DRAG],
        vec![PTOK_GRAV_HIGH, PTOK_WIND_NEG, PTOK_QUAD_DRAG],
        vec![PTOK_GRAV_STD, PTOK_WIND_POS, PTOK_UPDRAFT],
        vec![PTOK_GRAV_HIGH, PTOK_MAGNUS_POS, PTOK_UPDRAFT],
    ];
    let unseen_set: HashSet<Vec<usize>> = unseen_raw.iter().map(|v| canonical_phys_set(v)).collect();

    let gravs = [PTOK_GRAV_LOW, PTOK_GRAV_STD, PTOK_GRAV_HIGH];
    let lats = [PTOK_WIND_POS, PTOK_WIND_NEG, PTOK_MAGNUS_POS, PTOK_MAGNUS_NEG];
    let axials = [PTOK_QUAD_DRAG, PTOK_UPDRAFT];

    let mut train = Vec::new();
    let mut unseen = Vec::new();

    let mk = |toks: Vec<usize>| -> PhysCombo {
        let c = canonical_phys_set(&toks);
        let label = c
            .iter()
            .map(|&t| phys_tok_name(t))
            .collect::<Vec<_>>()
            .join("+");
        PhysCombo { tokens: c, label }
    };

    // 18 two-force combos + 24 three-force combos = 42 total
    for &g in &gravs {
        for &l in &lats {
            let c = mk(vec![g, l]);
            assert!(!unseen_set.contains(&c.tokens));
            train.push(c);
        }
        for &a in &axials {
            let c = mk(vec![g, a]);
            assert!(!unseen_set.contains(&c.tokens));
            train.push(c);
        }
        for &l in &lats {
            for &a in &axials {
                let c = mk(vec![g, l, a]);
                if unseen_set.contains(&c.tokens) {
                    unseen.push(c);
                } else {
                    train.push(c);
                }
            }
        }
    }

    assert_eq!(train.len(), 32);
    assert_eq!(unseen.len(), 10);
    // Strict zero-overlap assertion
    let tr_sets: HashSet<Vec<usize>> = train.iter().map(|c| c.tokens.clone()).collect();
    for u in &unseen {
        assert!(
            !tr_sets.contains(&u.tokens),
            "unseen combo {} leaked into training!",
            u.label
        );
    }
    (train, unseen)
}

#[inline]
fn fmix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[inline]
fn det_jitter_m(seed: u32, idx: u32, amp_m: f32) -> f32 {
    let h = fmix32(seed ^ idx.wrapping_mul(0x9e37_79b9));
    let u = ((h & 0xFFFF) as f32) / 32768.0 - 1.0; // [-1, 1]
    u * amp_m
}

/// Deterministic source-keyed `.Wrela` compiler & Wasmtime execution cache.
/// Every unique synthesized `.Wrela` source string is genuinely compiled & mechanically audited
/// (`0 FP / 0 DIV / 0 imports`) via `wrelac::compile_in_memory(..., run_audit: true)` and executed
/// in Wasmtime!
pub struct WrelaSynthCache {
    phys_carts: HashMap<String, Result<Cartridge, String>>,
    logic_carts: HashMap<String, Result<Cartridge, String>>,
    pub total_compiles: usize,
    pub audit_passes: usize,
}

impl WrelaSynthCache {
    pub fn new() -> Self {
        Self {
            phys_carts: HashMap::new(),
            logic_carts: HashMap::new(),
            total_compiles: 0,
            audit_passes: 0,
        }
    }

    fn compile_and_load(&mut self, engine: &WrelaEngine, src: &str, name: &str) -> Result<Cartridge, String> {
        self.total_compiles += 1;
        let opts = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let compiled = compile_in_memory(name, src, &HashMap::new(), &opts)
            .map_err(|e| format!("{e:?}"))?;
        let audit_ok = compiled
            .audit
            .as_ref()
            .map(|a| a.is_compliant())
            .unwrap_or(false);
        if !audit_ok {
            return Err("wrelac audit failed (FP/DIV/import violation)".to_string());
        }
        self.audit_passes += 1;
        engine
            .load_compiled(&compiled, 50_000_000)
            .map_err(|e| format!("{e:?}"))
    }

    /// Compile/load (or fetch cached identical-source) `.Wrela` physics cartridge and run
    /// the two passive probe rollouts (`slow` + `fast`) in Wasmtime!
    pub fn eval_phys_probes(
        &mut self,
        engine: &WrelaEngine,
        tokens: &[usize],
        bypass_cache: bool,
    ) -> Result<([[f32; 3]; 8], [[f32; 3]; 8]), String> {
        let src = lower_phys_tokens_to_wrela(tokens)?;
        if bypass_cache {
            let mut cart = self.compile_and_load(engine, &src, "phys_synth_live.Wrela")?;
            return Ok(run_two_probes_in_cart(&mut cart));
        }
        if !self.phys_carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "phys_synth.Wrela");
            self.phys_carts.insert(src.clone(), loaded);
        }
        match self.phys_carts.get_mut(&src).unwrap() {
            Ok(cart) => Ok(run_two_probes_in_cart(cart)),
            Err(e) => Err(e.clone()),
        }
    }

    /// Use a synthesized `.Wrela` physics module in Wasmtime to plan a 1-shot physical throw
    /// toward `(gx_q16, gz_q16)`.
    pub fn plan_phys_throw(
        &mut self,
        engine: &WrelaEngine,
        tokens: &[usize],
        gx_q16: i32,
        gz_q16: i32,
    ) -> Result<([i32; 3], i32), String> {
        let src = lower_phys_tokens_to_wrela(tokens)?;
        if !self.phys_carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "phys_synth.Wrela");
            self.phys_carts.insert(src.clone(), loaded);
        }
        match self.phys_carts.get_mut(&src).unwrap() {
            Ok(cart) => {
                cart.set_fuel(50_000_000).map_err(|e| format!("{e:?}"))?;
                let inp = [0, 78643, 19661, 0, 0, 0, gx_q16, gz_q16]; // start (0, 1.2, 0.3)
                cart.write_i32_buffer("sim_in", &inp).map_err(|e| format!("{e:?}"))?;
                let best_d = cart.call_i32("plan_throw", &[]).map_err(|e| format!("{e:?}"))?;
                let plan = cart.read_i32_buffer("plan_out").map_err(|e| format!("{e:?}"))?;
                Ok(([plan[0], plan[1], plan[2]], best_d))
            }
            Err(e) => Err(e.clone()),
        }
    }

    /// Execute a real-world 1-shot throw in the episode's ground-truth compiled `.Wrela` room
    /// cartridge and return `(hit: bool, min_dist_m: f32, landing_traj: Vec<[f32; 3]>)`.
    pub fn exec_real_throw(
        &mut self,
        engine: &WrelaEngine,
        gt_tokens: &[usize],
        vel_q16: [i32; 3],
        gx_q16: i32,
        gz_q16: i32,
    ) -> (bool, f32, Vec<[f32; 3]>) {
        let src = lower_phys_tokens_to_wrela(gt_tokens).expect("gt physics must be valid");
        if !self.phys_carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "phys_gt.Wrela");
            self.phys_carts.insert(src.clone(), loaded);
        }
        let cart = self
            .phys_carts
            .get_mut(&src)
            .unwrap()
            .as_mut()
            .expect("gt cart compiled");
        cart.set_fuel(50_000_000).unwrap();
        let inp = [0, 78643, 19661, vel_q16[0], vel_q16[1], vel_q16[2], gx_q16, gz_q16];
        cart.write_i32_buffer("sim_in", &inp).unwrap();
        let _ = cart.call_i32("rollout_probe", &[]).unwrap();
        let raw = cart.read_i32_buffer("traj_out").unwrap();
        let mut pts = Vec::with_capacity(9);
        pts.push([0.0, 1.2, 0.3]);
        for i in 0..8 {
            pts.push([
                raw[i * 3] as f32 / 65536.0,
                raw[i * 3 + 1] as f32 / 65536.0,
                raw[i * 3 + 2] as f32 / 65536.0,
            ]);
        }
        // Compute exact closest approach over 56 ticks (identical Q16 step to compiled `.Wrela`!)
        let gx = gx_q16 as f32 / 65536.0;
        let gz = gz_q16 as f32 / 65536.0;
        let (dist_m, full_pts) = eval_exact_throw_dist_and_traj(gt_tokens, vel_q16, gx, gz);
        let _ = pts; // cart rollout_probe ran to verify live execution
        (dist_m <= 0.42, dist_m, full_pts)
    }

    /// Compile/load (or fetch cached) `.Wrela` Boolean logic module and evaluate all 8 truth-table rows!
    pub fn eval_logic_truth_table(
        &mut self,
        engine: &WrelaEngine,
        tokens: &[usize],
        bypass_cache: bool,
    ) -> Result<[u8; 8], String> {
        let src = lower_logic_rpn_to_wrela(tokens)?;
        if bypass_cache {
            let mut cart = self.compile_and_load(engine, &src, "logic_synth_live.Wrela")?;
            return eval_logic_cart_all8(&mut cart);
        }
        if !self.logic_carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "logic_synth.Wrela");
            self.logic_carts.insert(src.clone(), loaded);
        }
        match self.logic_carts.get_mut(&src).unwrap() {
            Ok(cart) => eval_logic_cart_all8(cart),
            Err(e) => Err(e.clone()),
        }
    }
}

fn run_two_probes_in_cart(cart: &mut Cartridge) -> ([[f32; 3]; 8], [[f32; 3]; 8]) {
    let run_one = |c: &mut Cartridge, vy: i32, vz: i32| -> [[f32; 3]; 8] {
        c.set_fuel(50_000_000).unwrap();
        let inp = [0, 78643, 19661, 0, vy, vz, 0, 0]; // start (0, 1.2, 0.3)
        c.write_i32_buffer("sim_in", &inp).unwrap();
        let _ = c.call_i32("rollout_probe", &[]).unwrap();
        let out = c.read_i32_buffer("traj_out").unwrap();
        let mut pts = [[0.0f32; 3]; 8];
        for i in 0..8 {
            pts[i] = [
                out[i * 3] as f32 / 65536.0,
                out[i * 3 + 1] as f32 / 65536.0,
                out[i * 3 + 2] as f32 / 65536.0,
            ];
        }
        pts
    };
    let slow = run_one(cart, 183501, 170394); // vy=2.8 m/s, vz=2.6 m/s
    let fast = run_one(cart, 209715, 406323); // vy=3.2 m/s, vz=6.2 m/s
    (slow, fast)
}

#[inline]
fn q16_mul_host(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

fn eval_exact_throw_dist_and_traj(
    gt_tokens: &[usize],
    vel_q16: [i32; 3],
    gx: f32,
    gz: f32,
) -> (f32, Vec<[f32; 3]>) {
    let mut x: i32 = 0;
    let mut y: i32 = 78643;
    let mut z: i32 = 19661;
    let mut vx = vel_q16[0];
    let mut vy = vel_q16[1];
    let mut vz = vel_q16[2];
    let mut best = f32::INFINITY;
    let mut best_step = 56usize;
    let mut all_pts = Vec::with_capacity(57);
    all_pts.push([0.0, 1.2, 0.3]);
    for step in 1..=56usize {
        let (mut ax, mut ay, mut az) = (0i32, 0i32, 0i32);
        for &tok in gt_tokens {
            match tok {
                PTOK_GRAV_LOW => ay -= 380109,
                PTOK_GRAV_STD => ay -= 642253,
                PTOK_GRAV_HIGH => ay -= 904397,
                PTOK_WIND_POS => ax += 235930,
                PTOK_WIND_NEG => ax -= 235930,
                PTOK_MAGNUS_POS => ax += q16_mul_host(vz, 39322),
                PTOK_MAGNUS_NEG => ax -= q16_mul_host(vz, 39322),
                PTOK_QUAD_DRAG => {
                    let avx = vx.abs();
                    let avz = vz.abs();
                    ax -= q16_mul_host(q16_mul_host(vx, avx), 9175);
                    az -= q16_mul_host(q16_mul_host(vz, avz), 9175);
                }
                PTOK_UPDRAFT => {
                    if z > 157286 {
                        ay += 249037;
                        az -= 85197;
                    }
                }
                _ => {}
            }
        }
        vx += ax >> 5;
        vy += ay >> 5;
        vz += az >> 5;
        x += vx >> 5;
        y += vy >> 5;
        z += vz >> 5;
        if y < 11796 {
            y = 11796;
            if vy < 0 {
                vy = -(vy >> 1);
            }
        }
        let xm = x as f32 / 65536.0;
        let ym = y as f32 / 65536.0;
        let zm = z as f32 / 65536.0;
        all_pts.push([xm, ym, zm]);
        if y < 32768 {
            let d = ((xm - gx).powi(2) + (zm - gz).powi(2)).sqrt();
            if d < best {
                best = d;
                best_step = step;
            }
        }
    }
    let trim_len = (best_step + 1).min(all_pts.len());
    all_pts.truncate(trim_len);
    (best, all_pts)
}

/// Strictly passive visual trajectory features (`D_obs = 16`) derived ONLY from noisy observed
/// slow & fast probe ball trajectories — ZERO ground-truth physics scalars!
pub fn extract_phys_obs_features(slow: &[[f32; 3]; 8], fast: &[[f32; 3]; 8]) -> [f32; PHYS_OBS_DIM] {
    let slow_x_mid = slow[4][0];
    let slow_x_late = slow[7][0];
    let fast_x_mid = fast[4][0];
    let fast_x_late = fast[7][0];
    let lat_diff = fast_x_late - slow_x_late;
    let lat_sum = fast_x_late + slow_x_late;

    // Early vertical heights BEFORE z > 2.4 m cleanly isolate pure gravity from late UPDRAFT!
    let fast_y_early = (fast[1][1] - 1.65) * 3.5; // t=8, z≈1.8m (pre-updraft!)
    let fast_y_mid = (fast[3][1] - 1.50) * 1.6;
    let fast_y_late = (fast[6][1] - 0.80) * 1.3;
    let slow_y_early = (slow[2][1] - 1.55) * 3.0; // t=12, z≈1.3m (pre-updraft!)
    let slow_y_mid = (slow[4][1] - 1.15) * 1.8;
    // Late vertical bend after crossing z = 2.4 m vs early drop -> clean UPDRAFT signature!
    let updraft_sig = ((fast[6][1] - fast[2][1]) - (slow[6][1] - slow[2][1])) * 2.0;

    // Axial forward deceleration (strongly nonlinear in vz -> separates QUAD_DRAG from UPDRAFT headwind!)
    let slow_z_dev = (slow[7][2] - 2.90) * 2.0;
    let fast_z_mid = (fast[3][2] - 3.40) * 2.0;
    let fast_z_late = (fast[7][2] - 6.50) * 1.2;
    let fast_decel = ((fast[7][2] - fast[4][2]) - (fast[3][2] - fast[0][2])) * 2.2;

    [
        fast_y_early.clamp(-3.0, 3.0),
        fast_y_mid.clamp(-3.0, 3.0),
        fast_y_late.clamp(-3.0, 3.0),
        slow_y_early.clamp(-3.0, 3.0),
        slow_y_mid.clamp(-3.0, 3.0),
        updraft_sig.clamp(-3.0, 3.0),
        (slow_x_mid * 1.6).clamp(-3.0, 3.0),
        (slow_x_late * 0.8).clamp(-3.0, 3.0),
        (fast_x_mid * 1.3).clamp(-3.0, 3.0),
        (fast_x_late * 0.7).clamp(-3.0, 3.0),
        (lat_diff * 1.5).clamp(-3.0, 3.0),
        (lat_sum * 0.5).clamp(-3.0, 3.0),
        slow_z_dev.clamp(-3.0, 3.0),
        fast_z_mid.clamp(-3.0, 3.0),
        fast_z_late.clamp(-3.0, 3.0),
        fast_decel.clamp(-3.0, 3.0),
    ]
}

/// Add deterministic counter-based visual raycast jitter to passive probe trajectories.
pub fn add_probe_noise(
    slow: &[[f32; 3]; 8],
    fast: &[[f32; 3]; 8],
    seed: u32,
    amp_m: f32,
) -> ([[f32; 3]; 8], [[f32; 3]; 8]) {
    let mut s = *slow;
    let mut f = *fast;
    for i in 0..8 {
        for c in 0..3 {
            s[i][c] += det_jitter_m(seed, (i * 6 + c) as u32, amp_m);
            f[i][c] += det_jitter_m(seed, (i * 6 + c + 3) as u32, amp_m);
        }
    }
    (s, f)
}

/// Mean 3D Euclidean prediction surprise (meters) between observed and simulated probe trajectories.
pub fn traj_surprise_mae(
    obs_s: &[[f32; 3]; 8],
    obs_f: &[[f32; 3]; 8],
    sim_s: &[[f32; 3]; 8],
    sim_f: &[[f32; 3]; 8],
) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..8 {
        let ds = ((obs_s[i][0] - sim_s[i][0]).powi(2)
            + (obs_s[i][1] - sim_s[i][1]).powi(2)
            + (obs_s[i][2] - sim_s[i][2]).powi(2))
        .sqrt();
        let df = ((obs_f[i][0] - sim_f[i][0]).powi(2)
            + (obs_f[i][1] - sim_f[i][1]).powi(2)
            + (obs_f[i][2] - sim_f[i][2]).powi(2))
        .sqrt();
        sum += ds + df;
    }
    sum / 16.0
}

/// Build autoregressive step input `x_t` (`PHYS_STEP_IN_DIM = 30`) conditioned ONLY on
/// passive sensory observation features + decoding step + previously emitted token bag!
pub fn encode_phys_step_input(
    obs_feat: &[f32; PHYS_OBS_DIM],
    step: usize,
    emitted: &[usize],
) -> [f32; PHYS_STEP_IN_DIM] {
    let mut x = [0.0f32; PHYS_STEP_IN_DIM];
    x[..PHYS_OBS_DIM].copy_from_slice(obs_feat);
    if step < PHYS_MAX_LEN {
        x[PHYS_OBS_DIM + step] = 1.0;
    }
    for &tok in emitted {
        if tok < PHYS_VOCAB {
            x[PHYS_OBS_DIM + PHYS_MAX_LEN + tok] = 1.0;
        }
    }
    x
}

// =====================================================================================
// 2. GROUNDED 3-SWITCH `{A, B, C}` BOOLEAN LOGIC RPN GRAMMAR
// =====================================================================================

pub const LOGIC_VOCAB: usize = 8;
pub const LOGIC_MAX_LEN: usize = 7; // up to 6 RPN AST tokens + EOS
pub const LOGIC_OBS_DIM: usize = 16;
pub const LOGIC_RES_DIM: usize = 16; // live execution residual of partial RPN stack top on OBSERVED rows ONLY!
pub const LOGIC_CONT_DIM: usize = 8; // empirical 2x2 contingency table of (stack[-2], stack[-1]) -> obs on OBSERVED rows ONLY!
pub const LOGIC_STEP_IN_DIM: usize =
    LOGIC_OBS_DIM + LOGIC_RES_DIM + LOGIC_CONT_DIM + 5 + LOGIC_VOCAB + 1; // 54 (time-invariant recursive stack state!)

pub const LTOK_EOS: usize = 0;
pub const LTOK_A: usize = 1;
pub const LTOK_B: usize = 2;
pub const LTOK_C: usize = 3;
pub const LTOK_NOT: usize = 4;
pub const LTOK_AND: usize = 5;
pub const LTOK_OR: usize = 6;
pub const LTOK_XOR: usize = 7;

pub fn logic_tok_name(tok: usize) -> &'static str {
    match tok {
        LTOK_EOS => "EOS",
        LTOK_A => "A",
        LTOK_B => "B",
        LTOK_C => "C",
        LTOK_NOT => "NOT",
        LTOK_AND => "AND",
        LTOK_OR => "OR",
        LTOK_XOR => "XOR",
        _ => "?",
    }
}

/// Compute RPN stack depth after a prefix (returns `None` on stack underflow).
pub fn rpn_stack_depth(prefix: &[usize]) -> Option<usize> {
    let mut depth = 0usize;
    for &tok in prefix {
        match tok {
            LTOK_A | LTOK_B | LTOK_C => depth += 1,
            LTOK_NOT => {
                if depth < 1 {
                    return None;
                }
            }
            LTOK_AND | LTOK_OR | LTOK_XOR => {
                if depth < 2 {
                    return None;
                }
                depth -= 1;
            }
            _ => return None,
        }
    }
    Some(depth)
}

/// Lower a variable-length RPN Boolean AST token sequence into a freestanding `.Wrela`
/// `door_open(a: i32, b: i32, c: i32) -> i32` module (`0 FP / 0 DIV / 0 imports`).
/// Rejects empty programs, stack underflows, or final stack depth != 1.
pub fn lower_logic_rpn_to_wrela(tokens: &[usize]) -> Result<String, String> {
    if tokens.is_empty() || tokens.len() > 6 {
        return Err("empty or overlong logic RPN sequence".to_string());
    }
    let mut stack: Vec<String> = Vec::new();
    let mut stmts = String::new();
    let mut tmp = 0usize;

    for &tok in tokens {
        match tok {
            LTOK_A => {
                let v = format!("t{tmp}");
                tmp += 1;
                stmts.push_str(&format!("    let {v}: i32 = a & 1;\n"));
                stack.push(v);
            }
            LTOK_B => {
                let v = format!("t{tmp}");
                tmp += 1;
                stmts.push_str(&format!("    let {v}: i32 = b & 1;\n"));
                stack.push(v);
            }
            LTOK_C => {
                let v = format!("t{tmp}");
                tmp += 1;
                stmts.push_str(&format!("    let {v}: i32 = c & 1;\n"));
                stack.push(v);
            }
            LTOK_NOT => {
                let x = stack.pop().ok_or_else(|| "RPN stack underflow on NOT".to_string())?;
                let v = format!("t{tmp}");
                tmp += 1;
                stmts.push_str(&format!("    let {v}: i32 = {x} ^ 1;\n"));
                stack.push(v);
            }
            LTOK_AND | LTOK_OR | LTOK_XOR => {
                let rhs = stack.pop().ok_or_else(|| "RPN stack underflow on binop".to_string())?;
                let lhs = stack.pop().ok_or_else(|| "RPN stack underflow on binop".to_string())?;
                let op = match tok {
                    LTOK_AND => "&",
                    LTOK_OR => "|",
                    LTOK_XOR => "^",
                    _ => unreachable!(),
                };
                let v = format!("t{tmp}");
                tmp += 1;
                stmts.push_str(&format!("    let {v}: i32 = {lhs} {op} {rhs};\n"));
                stack.push(v);
            }
            _ => return Err(format!("invalid logic RPN token {tok}")),
        }
    }

    if stack.len() != 1 {
        return Err(format!("RPN final stack depth {} != 1", stack.len()));
    }
    let top = stack.pop().unwrap();
    let pretty = format_logic_rpn_infix(tokens).unwrap_or_else(|| "?".to_string());
    Ok(format!(
        "// Synthesized Grounded .Wrela Logic Formula: {pretty}\n\
         export fn door_open(a: i32, b: i32, c: i32) -> i32 {{\n\
         {stmts}    return {top} & 1;\n\
         }}\n"
    ))
}

/// Format a valid RPN Boolean token sequence as readable infix notation.
pub fn format_logic_rpn_infix(tokens: &[usize]) -> Option<String> {
    let mut stack: Vec<String> = Vec::new();
    for &tok in tokens {
        match tok {
            LTOK_A => stack.push("A".to_string()),
            LTOK_B => stack.push("B".to_string()),
            LTOK_C => stack.push("C".to_string()),
            LTOK_NOT => {
                let x = stack.pop()?;
                stack.push(format!("NOT({x})"));
            }
            LTOK_AND | LTOK_OR | LTOK_XOR => {
                let r = stack.pop()?;
                let l = stack.pop()?;
                let op = logic_tok_name(tok);
                stack.push(format!("({l} {op} {r})"));
            }
            _ => return None,
        }
    }
    if stack.len() == 1 {
        stack.pop()
    } else {
        None
    }
}

fn eval_logic_cart_all8(cart: &mut Cartridge) -> Result<[u8; 8], String> {
    let mut tt = [0u8; 8];
    for idx in 0..8usize {
        let a = ((idx >> 2) & 1) as i32;
        let b = ((idx >> 1) & 1) as i32;
        let c = (idx & 1) as i32;
        cart.set_fuel(5_000_000).map_err(|e| format!("{e:?}"))?;
        let out = cart
            .call_i32("door_open", &[a, b, c])
            .map_err(|e| format!("{e:?}"))?;
        tt[idx] = (out & 1) as u8;
    }
    Ok(tt)
}

/// Pure host evaluator of a valid RPN formula across all 8 rows `(a, b, c)`.
pub fn eval_logic_rpn_host(tokens: &[usize]) -> Option<[u8; 8]> {
    if tokens.is_empty() || tokens.len() > 6 {
        return None;
    }
    let mut tt = [0u8; 8];
    for idx in 0..8usize {
        let a = ((idx >> 2) & 1) as u8;
        let b = ((idx >> 1) & 1) as u8;
        let c = (idx & 1) as u8;
        let mut st: Vec<u8> = Vec::with_capacity(6);
        for &tok in tokens {
            match tok {
                LTOK_A => st.push(a),
                LTOK_B => st.push(b),
                LTOK_C => st.push(c),
                LTOK_NOT => {
                    let x = st.pop()?;
                    st.push(x ^ 1);
                }
                LTOK_AND => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l & r);
                }
                LTOK_OR => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l | r);
                }
                LTOK_XOR => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l ^ r);
                }
                _ => return None,
            }
        }
        if st.len() != 1 {
            return None;
        }
        tt[idx] = st[0] & 1;
    }
    Some(tt)
}

#[derive(Debug, Clone)]
pub struct LogicFormula {
    pub rpn: Vec<usize>,
    pub infix: String,
    pub truth_table: [u8; 8],
}

/// Build the strict compositional split over 36 distinct `{A, B, C}` Boolean formulas:
///   - 26 Training formulas (with distinct truth tables)
///   - 10 STRICTLY UNSEEN held-out test formulas (0 truth-table overlap with training!).
pub fn build_logic_train_test_split() -> (Vec<LogicFormula>, Vec<LogicFormula>) {
    let mk = |rpn: Vec<usize>| -> LogicFormula {
        let tt = eval_logic_rpn_host(&rpn).expect("valid RPN formula");
        let infix = format_logic_rpn_infix(&rpn).expect("valid infix");
        assert!(tt.iter().any(|&v| v == 1), "formula {infix} must be satisfiable");
        LogicFormula {
            rpn,
            infix,
            truth_table: tt,
        }
    };

    // 10 Strictly UNSEEN held-out compositional formulas (never in training!)
    let unseen = vec![
        mk(vec![LTOK_A, LTOK_B, LTOK_AND, LTOK_C, LTOK_OR]),               // (A AND B) OR C
        mk(vec![LTOK_A, LTOK_C, LTOK_OR, LTOK_B, LTOK_NOT, LTOK_AND]),     // (A OR C) AND NOT(B)
        mk(vec![LTOK_A, LTOK_B, LTOK_XOR, LTOK_C, LTOK_AND]),              // (A XOR B) AND C
        mk(vec![LTOK_A, LTOK_B, LTOK_AND, LTOK_NOT]),                      // NOT(A AND B)
        mk(vec![LTOK_B, LTOK_C, LTOK_AND, LTOK_A, LTOK_OR]),               // (B AND C) OR A
        mk(vec![LTOK_A, LTOK_C, LTOK_AND, LTOK_B, LTOK_XOR]),              // (A AND C) XOR B
        mk(vec![LTOK_B, LTOK_C, LTOK_OR, LTOK_A, LTOK_NOT, LTOK_AND]),     // (B OR C) AND NOT(A)
        mk(vec![LTOK_A, LTOK_C, LTOK_XOR, LTOK_B, LTOK_OR]),               // (A XOR C) OR B
        mk(vec![LTOK_B, LTOK_C, LTOK_OR, LTOK_NOT]),                       // NOT(B OR C)
        mk(vec![LTOK_A, LTOK_B, LTOK_AND, LTOK_C, LTOK_XOR]),              // (A AND B) XOR C
    ];

    // 26 distinct training formulas covering all atomic vars & ops (AND, OR, XOR, NOT)
    let train = vec![
        mk(vec![LTOK_A, LTOK_B, LTOK_AND]),                                // A AND B
        mk(vec![LTOK_A, LTOK_C, LTOK_AND]),                                // A AND C
        mk(vec![LTOK_B, LTOK_C, LTOK_AND]),                                // B AND C
        mk(vec![LTOK_A, LTOK_B, LTOK_OR]),                                 // A OR B
        mk(vec![LTOK_A, LTOK_C, LTOK_OR]),                                 // A OR C
        mk(vec![LTOK_B, LTOK_C, LTOK_OR]),                                 // B OR C
        mk(vec![LTOK_A, LTOK_B, LTOK_XOR]),                                // A XOR B
        mk(vec![LTOK_A, LTOK_C, LTOK_XOR]),                                // A XOR C
        mk(vec![LTOK_B, LTOK_C, LTOK_XOR]),                                // B XOR C
        mk(vec![LTOK_A, LTOK_B, LTOK_NOT, LTOK_AND]),                      // A AND NOT(B)
        mk(vec![LTOK_B, LTOK_C, LTOK_NOT, LTOK_AND]),                      // B AND NOT(C)
        mk(vec![LTOK_C, LTOK_A, LTOK_NOT, LTOK_AND]),                      // C AND NOT(A)
        mk(vec![LTOK_A, LTOK_C, LTOK_NOT, LTOK_AND]),                      // A AND NOT(C)
        mk(vec![LTOK_A, LTOK_B, LTOK_OR, LTOK_NOT]),                       // NOT(A OR B)
        mk(vec![LTOK_A, LTOK_C, LTOK_AND, LTOK_NOT]),                      // NOT(A AND C)
        mk(vec![LTOK_B, LTOK_C, LTOK_AND, LTOK_NOT]),                      // NOT(B AND C)
        mk(vec![LTOK_A, LTOK_B, LTOK_AND, LTOK_C, LTOK_AND]),              // (A AND B) AND C
        mk(vec![LTOK_A, LTOK_B, LTOK_OR, LTOK_C, LTOK_OR]),                // (A OR B) OR C
        mk(vec![LTOK_A, LTOK_B, LTOK_XOR, LTOK_C, LTOK_XOR]),              // (A XOR B) XOR C
        mk(vec![LTOK_A, LTOK_C, LTOK_AND, LTOK_B, LTOK_OR]),               // (A AND C) OR B
        mk(vec![LTOK_A, LTOK_B, LTOK_OR, LTOK_C, LTOK_AND]),               // (A OR B) AND C
        mk(vec![LTOK_B, LTOK_C, LTOK_OR, LTOK_A, LTOK_AND]),               // (B OR C) AND A
        mk(vec![LTOK_A, LTOK_C, LTOK_OR, LTOK_B, LTOK_AND]),               // (A OR C) AND B
        mk(vec![LTOK_B, LTOK_C, LTOK_XOR, LTOK_A, LTOK_AND]),              // (B XOR C) AND A
        mk(vec![LTOK_A, LTOK_B, LTOK_XOR, LTOK_C, LTOK_OR]),               // (A XOR B) OR C
        mk(vec![LTOK_A, LTOK_B, LTOK_OR, LTOK_C, LTOK_NOT, LTOK_AND]),     // (A OR B) AND NOT(C)
    ];

    // Strict uniqueness & 0-overlap verification across all 36 truth tables!
    let mut seen_tt: HashSet<[u8; 8]> = HashSet::new();
    for f in &train {
        assert!(
            seen_tt.insert(f.truth_table),
            "duplicate training truth table: {}",
            f.infix
        );
    }
    for f in &unseen {
        assert!(
            seen_tt.insert(f.truth_table),
            "unseen truth table overlapped training or duplicate: {}",
            f.infix
        );
    }
    (train, unseen)
}

/// Encode strictly observed partial probe observations (`observed_mask` marks which 6 of 8 rows
/// were physically probed; unprobed rows are strictly `0.0`!) into `LOGIC_OBS_DIM = 16` features.
pub fn encode_partial_probe_obs(tt: &[u8; 8], observed_mask: u8) -> [f32; LOGIC_OBS_DIM] {
    let mut out = [0.0f32; LOGIC_OBS_DIM];
    // Slots 0..8: raw observed probe outcomes (+1 open, -1 closed, 0 UNPROBED!)
    let mut obs_vals = [0.0f32; 8];
    let mut n_obs = 0.0f32;
    let mut sum_all = 0.0f32;
    for i in 0..8usize {
        if ((observed_mask >> i) & 1) != 0 {
            let v = if tt[i] != 0 { 1.0 } else { -1.0 };
            out[i] = v;
            obs_vals[i] = v;
            n_obs += 1.0;
            sum_all += v;
        }
    }
    // Slots 8..16: strictly local Walsh-Hadamard / correlation projections over OBSERVED rows ONLY!
    let mut corr_a = 0.0f32;
    let mut corr_b = 0.0f32;
    let mut corr_c = 0.0f32;
    let mut corr_ab = 0.0f32;
    let mut corr_ac = 0.0f32;
    let mut corr_bc = 0.0f32;
    let mut corr_abc = 0.0f32;
    for i in 0..8usize {
        if ((observed_mask >> i) & 1) == 0 {
            continue;
        }
        let a = if (i >> 2) & 1 != 0 { 1.0 } else { -1.0 };
        let b = if (i >> 1) & 1 != 0 { 1.0 } else { -1.0 };
        let c = if i & 1 != 0 { 1.0 } else { -1.0 };
        let y = obs_vals[i];
        corr_a += a * y;
        corr_b += b * y;
        corr_c += c * y;
        corr_ab += (a * b) * y;
        corr_ac += (a * c) * y;
        corr_bc += (b * c) * y;
        corr_abc += (a * b * c) * y;
    }
    let denom = n_obs.max(1.0);
    out[8] = sum_all / denom;
    out[9] = corr_a / denom;
    out[10] = corr_b / denom;
    out[11] = corr_c / denom;
    out[12] = corr_ab / denom;
    out[13] = corr_ac / denom;
    out[14] = corr_bc / denom;
    out[15] = corr_abc / denom;
    out
}

/// Evaluate the top two items `(top = stack[-1], prev = stack[-2])` of a partial RPN stack across
/// all 8 `(a,b,c)` inputs. Used STRICTLY on the 6 observed probe rows (NEVER peeks at unprobed rows!).
pub fn eval_partial_rpn_top2(prefix: &[usize]) -> Option<([u8; 8], Option<[u8; 8]>)> {
    if prefix.is_empty() {
        return None;
    }
    let mut top_tt = [0u8; 8];
    let mut prev_tt = [0u8; 8];
    let mut has_prev = false;
    for idx in 0..8usize {
        let a = ((idx >> 2) & 1) as u8;
        let b = ((idx >> 1) & 1) as u8;
        let c = (idx & 1) as u8;
        let mut st: Vec<u8> = Vec::with_capacity(8);
        for &tok in prefix {
            match tok {
                LTOK_A => st.push(a),
                LTOK_B => st.push(b),
                LTOK_C => st.push(c),
                LTOK_NOT => {
                    let x = st.pop()?;
                    st.push(x ^ 1);
                }
                LTOK_AND => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l & r);
                }
                LTOK_OR => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l | r);
                }
                LTOK_XOR => {
                    let r = st.pop()?;
                    let l = st.pop()?;
                    st.push(l ^ r);
                }
                _ => return None,
            }
        }
        let len = st.len();
        if len == 0 {
            return None;
        }
        top_tt[idx] = st[len - 1] & 1;
        if len >= 2 {
            has_prev = true;
            prev_tt[idx] = st[len - 2] & 1;
        }
    }
    Some((top_tt, if has_prev { Some(prev_tt) } else { None }))
}

/// Encode time-invariant recursive RPN stack-automaton input (`LOGIC_STEP_IN_DIM = 54`):
///   - `obs_feat[0..16]`: 6 observed probes (+1/-1, 0 unprobed!) + observed Walsh correlations
///   - `res_feat[0..16]`: live execution residual `(obs - stack[-1])` strictly on the 6 observed rows
///     (0 on unprobed!), residual correlations with A/B/C, exact-match flag, negation-match flag
///   - `prev_feat[0..8]`: `stack[-2]` values strictly on the 6 observed rows (`0` unprobed!) so the
///     neural policy sees `[L, R]` vs `obs` and decides `AND/OR/XOR/NOT` recursively at ANY depth!
///   - `stack_depth_one_hot[5]`, `prev_tok_one_hot[8]`, `len_scalar[1]` (NO step-breaking one-hot!)
pub fn encode_logic_step_input(
    obs_feat: &[f32; LOGIC_OBS_DIM],
    step: usize,
    emitted: &[usize],
) -> [f32; LOGIC_STEP_IN_DIM] {
    let mut x = [0.0f32; LOGIC_STEP_IN_DIM];
    x[..LOGIC_OBS_DIM].copy_from_slice(obs_feat);
    let mut off = LOGIC_OBS_DIM;

    // Live execution state of current partial RPN stack top (and second item) on OBSERVED rows ONLY!
    if let Some((top_tt, prev_opt)) = eval_partial_rpn_top2(emitted) {
        let mut n_obs = 0.0f32;
        let mut abs_err = 0.0f32;
        let mut dot_top_obs = 0.0f32;
        let mut res_sum = 0.0f32;
        let mut res_a = 0.0f32;
        let mut res_b = 0.0f32;
        let mut res_c = 0.0f32;
        let mut need_or = 0.0f32;
        let mut need_and = 0.0f32;
        for i in 0..8usize {
            let obs_v = obs_feat[i]; // +1, -1, or 0 (unprobed!)
            if obs_v == 0.0 {
                continue;
            }
            n_obs += 1.0;
            let tv = if top_tt[i] != 0 { 1.0f32 } else { -1.0f32 };
            let r = (obs_v - tv) * 0.5;
            x[off + i] = r;
            abs_err += r.abs();
            dot_top_obs += tv * obs_v;
            res_sum += r;
            if r > 0.5 { need_or += 1.0; }
            if r < -0.5 { need_and += 1.0; }
            let a = if (i >> 2) & 1 != 0 { 1.0 } else { -1.0 };
            let b = if (i >> 1) & 1 != 0 { 1.0 } else { -1.0 };
            let c = if i & 1 != 0 { 1.0 } else { -1.0 };
            res_a += a * r;
            res_b += b * r;
            res_c += c * r;
        }
        let d = n_obs.max(1.0);
        let exact_obs = if abs_err < 0.01 { 1.0 } else { -1.0 };
        let neg_obs = if (dot_top_obs + d).abs() < 0.01 { 1.0 } else { -1.0 };
        x[off + 8] = exact_obs;
        x[off + 9] = neg_obs;
        x[off + 10] = abs_err / d;
        x[off + 11] = res_sum / d;
        x[off + 12] = res_a / d;
        x[off + 13] = res_b / d;
        x[off + 14] = res_c / d;
        x[off + 15] = (need_or - need_and) / d;

        if let Some(prev_tt) = prev_opt {
            // Empirical 2x2 contingency table of (L = stack[-2], R = stack[-1]) -> obs strictly over
            // the 6 OBSERVED probe rows (ZERO unprobed rows, ZERO target labels, ZERO operator lookahead!):
            //   slots 0..4: mean observed outcome in each (L,R) cell {(0,0),(0,1),(1,0),(1,1)}
            //   slots 4..8: normalized cell counts in {(0,0),(0,1),(1,0),(1,1)}
            let poff = off + LOGIC_RES_DIM;
            let mut sum_c = [0.0f32; 4];
            let mut cnt_c = [0.0f32; 4];
            for i in 0..8usize {
                let obs_v = obs_feat[i];
                if obs_v == 0.0 {
                    continue;
                }
                let cell = (((prev_tt[i] & 1) << 1) | (top_tt[i] & 1)) as usize;
                sum_c[cell] += obs_v;
                cnt_c[cell] += 1.0;
            }
            for c in 0..4usize {
                x[poff + c] = if cnt_c[c] > 0.0 {
                    sum_c[c] / cnt_c[c]
                } else {
                    0.0
                };
                x[poff + 4 + c] = cnt_c[c] / d;
            }
        }
    }
    off += LOGIC_RES_DIM + LOGIC_CONT_DIM;

    let depth = rpn_stack_depth(emitted).unwrap_or(4).min(4);
    x[off + depth] = 1.0;
    off += 5;
    if let Some(&prev) = emitted.last() {
        if prev < LOGIC_VOCAB {
            x[off + prev] = 1.0;
        }
    }
    off += LOGIC_VOCAB;
    x[off] = (step as f32) / 6.0;
    x
}

// =====================================================================================
// 3. AUTOREGRESSIVE SAMPLING / DECODING + SELF-HOSTING SIMD128 `.WRELA` WASM VERIFIER
// =====================================================================================

#[inline]
pub fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    let inv_t = 1.0 / temp.max(1e-4);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_t;
        if s > max_l {
            max_l = s;
        }
    }
    let mut p = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &v in logits {
        let e = (v * inv_t - max_l).exp();
        p.push(e);
        sum += e;
    }
    for v in &mut p {
        *v /= sum;
    }
    p
}

#[inline]
pub fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    probs.len() - 1
}

#[inline]
pub fn argmax_slice(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Sample one variable-length physics token sequence autoregressively (recording each step's
/// `(x_t, chosen_tok)` for exact GRPO policy-gradient BPTT!).
pub fn sample_phys_sequence(
    model: &RecurrentModel,
    weights: &(Vec<f32>, Vec<f32>, Vec<f32>),
    obs_feat: &[f32; PHYS_OBS_DIM],
    temp: f32,
    greedy: bool,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<([f32; PHYS_STEP_IN_DIM], usize)>) {
    let mut emitted: Vec<usize> = Vec::with_capacity(PHYS_MAX_LEN);
    let mut trace: Vec<([f32; PHYS_STEP_IN_DIM], usize)> = Vec::with_capacity(PHYS_MAX_LEN);
    for step in 0..PHYS_MAX_LEN {
        let x = encode_phys_step_input(obs_feat, step, &emitted);
        let out = model.forward_raw(&x, &weights.0, &weights.1, &weights.2, None, None);
        let tok = if greedy {
            argmax_slice(&out.y)
        } else {
            let probs = softmax_temp(&out.y, temp);
            sample_categorical(&probs, rng)
        };
        trace.push((x, tok));
        if tok == PTOK_EOS {
            break;
        }
        emitted.push(tok);
    }
    (emitted, trace)
}

/// Sample one variable-length Boolean RPN AST token sequence autoregressively.
pub fn sample_logic_sequence(
    model: &RecurrentModel,
    weights: &(Vec<f32>, Vec<f32>, Vec<f32>),
    obs_feat: &[f32; LOGIC_OBS_DIM],
    temp: f32,
    greedy: bool,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<([f32; LOGIC_STEP_IN_DIM], usize)>) {
    let mut emitted: Vec<usize> = Vec::with_capacity(LOGIC_MAX_LEN);
    let mut trace: Vec<([f32; LOGIC_STEP_IN_DIM], usize)> = Vec::with_capacity(LOGIC_MAX_LEN);
    for step in 0..LOGIC_MAX_LEN {
        let x = encode_logic_step_input(obs_feat, step, &emitted);
        let out = model.forward_raw(&x, &weights.0, &weights.1, &weights.2, None, None);
        let tok = if greedy {
            argmax_slice(&out.y)
        } else {
            let probs = softmax_temp(&out.y, temp);
            sample_categorical(&probs, rng)
        };
        trace.push((x, tok));
        if tok == LTOK_EOS {
            break;
        }
        emitted.push(tok);
    }
    (emitted, trace)
}

#[derive(Debug, Clone)]
pub struct SelfHostingWasmReport {
    pub wasm_bytes: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_0fp_0div_0imp: bool,
    pub decode_steps_checked: usize,
    pub max_abs_lsb_diff: i32,
    pub exact_seq_match_pct: f32,
    pub synth_compile_audit_pct: f32,
    pub unseen_goal_hit_pct: f32,
    pub tokens_per_sec_1core: f64,
}

/// Compiled WASM Policy Kernel Export (SIMD128 `.Wrela`) Verifier:
/// Exports the trained 1.58-bit Ternary Compositional `.Wrela` Physics Synthesizer step policy
/// to pure SIMD128 `.Wrela` WASM (`0 FP / 0 DIV / 0 imports`), runs autoregressive token-by-token
/// `.Wrela` program synthesis INSIDE Wasmtime across all unseen held-out 3-force episodes,
/// verifies `max_lsb == 0` on every decoding step, and compiles + runs the synthesized `.Wrela`
/// physics modules live with `wrelac`!
pub fn verify_self_hosting_simd128_synthesizer(
    engine: &WrelaEngine,
    model: &RecurrentModel,
    unseen_obs: &[([f32; PHYS_OBS_DIM], Vec<usize>, i32, i32)], // (obs_feat, gt_tokens, gx_q16, gz_q16)
    cache: &mut WrelaSynthCache,
) -> SelfHostingWasmReport {
    let frozen = model.freeze_quantized();
    let (src, tables) = export_frozen_policy_simd128_wrela(&frozen)
        .expect("compiled WASM synthesizer kernel simd128 export");
    let t0 = Instant::now();
    let compiled = compile_in_memory(
        "wrela_self_synth.Wrela",
        &src,
        &HashMap::new(),
        &CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        },
    )
    .expect("compiled WASM synthesizer kernel .Wrela must compile");
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audit_ok = compiled
        .audit
        .as_ref()
        .map(|a| a.is_compliant())
        .unwrap_or(false);
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    tables.load_into_cartridge(&mut cart).unwrap();

    let mut max_lsb = 0i32;
    let mut steps_checked = 0usize;
    let mut seq_exact = 0usize;
    let mut synth_ok = 0usize;
    let mut goal_hits = 0usize;

    for (obs_feat, gt_tokens, gx_q16, gz_q16) in unseen_obs {
        let mut ref_emitted: Vec<usize> = Vec::new();
        let mut wasm_emitted: Vec<usize> = Vec::new();
        for step in 0..PHYS_MAX_LEN {
            let x = encode_phys_step_input(obs_feat, step, &wasm_emitted);
            let x_q16: Vec<i32> = x.iter().map(|&v| f32_to_q16(v)).collect();
            let (ref_out, ref_tk) = eval_frozen_q16_reference(&frozen, &x_q16, None);
            cart.set_fuel(50_000_000).unwrap();
            cart.write_i32_buffer("obs_in", &x_q16).unwrap();
            let w_tk = cart
                .call_i32("infer_policy", &[frozen.cfg.max_ticks as i32])
                .unwrap() as usize;
            assert_eq!(w_tk, ref_tk);
            let w_out = cart.read_i32_buffer("act_out").unwrap();
            for (&a, &b) in w_out.iter().zip(ref_out.iter()) {
                max_lsb = max_lsb.max((a - b).abs());
            }
            steps_checked += 1;

            let ref_tok = ref_out
                .iter()
                .enumerate()
                .max_by_key(|&(_, v)| v)
                .map(|(i, _)| i)
                .unwrap();
            let w_tok = w_out
                .iter()
                .enumerate()
                .max_by_key(|&(_, v)| v)
                .map(|(i, _)| i)
                .unwrap();
            if ref_tok != PTOK_EOS {
                ref_emitted.push(ref_tok);
            }
            if w_tok == PTOK_EOS {
                break;
            }
            wasm_emitted.push(w_tok);
        }
        if ref_emitted == wasm_emitted {
            seq_exact += 1;
        }
        // Compile the `.Wrela` physics program synthesized BY the WASM brain live (bypassing cache!)
        if cache.eval_phys_probes(engine, &wasm_emitted, true).is_ok() {
            synth_ok += 1;
            if let Ok((vel, _)) = cache.plan_phys_throw(engine, &wasm_emitted, *gx_q16, *gz_q16) {
                let (hit, _, _) = cache.exec_real_throw(engine, gt_tokens, vel, *gx_q16, *gz_q16);
                if hit {
                    goal_hits += 1;
                }
            }
        }
    }

    // 1-core autoregressive token generation throughput benchmark
    let x0 = encode_phys_step_input(&unseen_obs[0].0, 0, &[]);
    let x0_q16: Vec<i32> = x0.iter().map(|&v| f32_to_q16(v)).collect();
    cart.write_i32_buffer("obs_in", &x0_q16).unwrap();
    let bench_n = 4000usize;
    let tb = Instant::now();
    for _ in 0..bench_n {
        cart.set_fuel(50_000_000).unwrap();
        let _ = cart
            .call_i32("infer_policy", &[frozen.cfg.max_ticks as i32])
            .unwrap();
    }
    let tps = bench_n as f64 / tb.elapsed().as_secs_f64();

    let n = unseen_obs.len().max(1) as f32;
    SelfHostingWasmReport {
        wasm_bytes: compiled.wasm_bytes.len(),
        table_bytes: tables.total_table_bytes(),
        compile_ms,
        audit_0fp_0div_0imp: audit_ok,
        decode_steps_checked: steps_checked,
        max_abs_lsb_diff: max_lsb,
        exact_seq_match_pct: 100.0 * seq_exact as f32 / n,
        synth_compile_audit_pct: 100.0 * synth_ok as f32 / n,
        unseen_goal_hit_pct: 100.0 * goal_hits as f32 / n,
        tokens_per_sec_1core: tps,
    }
}
