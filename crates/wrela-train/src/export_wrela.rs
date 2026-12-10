//! Frozen integer-only `.Wrela` policy exporter & bit-exact Q16 reference evaluator.
//!
//! Exports any trained `WrelaCustomModel` (`Ternary` or `W(F4)`) directly to a
//! freestanding `.Wrela` source module with:
//!   - 0-multiply ternary dot-products (`+x` / `-x` / skip) + 1 Q16 row scale
//!   - Exact integer `hard_tanh` (`clamp(-65536, 65536)`)
//!   - Exact integer bounded `VecSD` across weight-tied thinking ticks
//!   - Exact integer adaptive-tick early stopping via `div_const` (0 hardware DIV!)
//!   - 100% mechanical audit compliance (`0 FP`, `0 DIV/REM`, `0 imports`).

use crate::models::FrozenQuantizedWeights;
use crate::quant::{QuantMode, QuantizedMatrix};

#[inline]
pub fn f32_to_q16(v: f32) -> i32 {
    (v * 65536.0).round().clamp(-2_000_000_000.0, 2_000_000_000.0) as i32
}

#[inline]
fn q16_mul_i32(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

/// Bit-exact Rust Q16 integer reference evaluator matching the exported `.Wrela` policy 1:1.
pub fn eval_frozen_q16_reference(
    fw: &FrozenQuantizedWeights,
    obs_q16: &[i32],
    max_ticks_override: Option<usize>,
) -> (Vec<i32>, usize) {
    assert_ne!(
        fw.cfg.quant_mode,
        QuantMode::Fp32,
        "frozen .Wrela export requires Ternary or W(F4) quantized model"
    );
    let h = fw.cfg.hidden_dim;
    let d_in = fw.cfg.in_dim;
    let d_out = fw.cfg.out_dim;
    let max_t = max_ticks_override
        .unwrap_or(fw.cfg.max_ticks)
        .clamp(1, fw.cfg.max_ticks);
    let stop_q16 = f32_to_q16(fw.cfg.stop_delta_thresh);

    // Precompute W_in * obs_q16 + b_in
    let mut in_proj = vec![0i32; h];
    for r in 0..h {
        let mut acc: i32 = 0;
        let row = &fw.w_in.codes[r * d_in..(r + 1) * d_in];
        for c in 0..d_in {
            match row[c] {
                1 => acc = acc.wrapping_add(obs_q16[c]),
                -1 => acc = acc.wrapping_sub(obs_q16[c]),
                _ => {}
            }
        }
        let scale = f32_to_q16(fw.w_in.row_scales[r]);
        let bias = f32_to_q16(fw.b_in[r]);
        in_proj[r] = q16_mul_i32(acc, scale).wrapping_add(bias);
    }

    let mut h_prev = vec![0i32; h];
    let mut h_cur = vec![0i32; h];
    let mut h_next = vec![0i32; h];
    let mut ticks_used = 0usize;

    for t in 0..max_t {
        ticks_used = t + 1;
        let mut delta_sum: i32 = 0;
        for r in 0..h {
            let mut acc: i32 = 0;
            let row = &fw.w_rec.codes[r * h..(r + 1) * h];
            for c in 0..h {
                match row[c] {
                    1 => acc = acc.wrapping_add(h_cur[c]),
                    -1 => acc = acc.wrapping_sub(h_cur[c]),
                    _ => {}
                }
            }
            let scale = f32_to_q16(fw.w_rec.row_scales[r]);
            let mut u = in_proj[r].wrapping_add(q16_mul_i32(acc, scale));
            if fw.cfg.use_vecsd && t > 0 {
                let sd = h_cur[r].wrapping_sub(h_prev[r]).clamp(-65536, 65536);
                let g = f32_to_q16(fw.g_sd[r].clamp(-1.0, 1.0));
                u = u.wrapping_add(q16_mul_i32(g, sd));
            }
            let act = u.clamp(-65536, 65536);
            delta_sum = delta_sum.wrapping_add(act.wrapping_sub(h_cur[r]).abs());
            h_next[r] = act;
        }
        h_prev.copy_from_slice(&h_cur);
        h_cur.copy_from_slice(&h_next);

        if fw.cfg.adaptive_ticks && ticks_used >= fw.cfg.min_ticks {
            let mean_delta = delta_sum / (h as i32);
            if mean_delta < stop_q16 {
                break;
            }
        }
    }

    let mut out = vec![0i32; d_out];
    for r in 0..d_out {
        let mut acc: i32 = 0;
        let row = &fw.w_out.codes[r * h..(r + 1) * h];
        for c in 0..h {
            match row[c] {
                1 => acc = acc.wrapping_add(h_cur[c]),
                -1 => acc = acc.wrapping_sub(h_cur[c]),
                _ => {}
            }
        }
        let scale = f32_to_q16(fw.w_out.row_scales[r]);
        let bias = f32_to_q16(fw.b_out[r]);
        out[r] = q16_mul_i32(acc, scale).wrapping_add(bias);
    }

    (out, ticks_used)
}

fn emit_ternary_row_sum(buf_name: &str, mat: &QuantizedMatrix, row: usize) -> String {
    let mut terms = Vec::new();
    let slice = &mat.codes[row * mat.cols..(row + 1) * mat.cols];
    for (c, &q) in slice.iter().enumerate() {
        if q == 1 {
            terms.push(format!("+ {buf_name}[{c}]"));
        } else if q == -1 {
            terms.push(format!("- {buf_name}[{c}]"));
        }
    }
    if terms.is_empty() {
        "0".to_string()
    } else {
        let mut s = String::from("0 ");
        for t in terms {
            s.push_str(&t);
            s.push(' ');
        }
        s
    }
}

/// Generate a standalone, 0-FP / 0-DIV / 0-import `.Wrela` source file implementing
/// exact frozen integer inference of `fw`.
pub fn export_frozen_policy_to_wrela(fw: &FrozenQuantizedWeights) -> Result<String, String> {
    if fw.cfg.quant_mode == QuantMode::Fp32 {
        return Err("cannot export FP32 model to integer-only .Wrela; use Ternary or WF4".into());
    }
    let h = fw.cfg.hidden_dim;
    let d_in = fw.cfg.in_dim;
    let d_out = fw.cfg.out_dim;
    let stop_q16 = f32_to_q16(fw.cfg.stop_delta_thresh);

    let mut s = String::with_capacity(16_384);
    s.push_str(&format!(
        "// Auto-exported frozen integer-only `.Wrela` policy ({})\n",
        fw.cfg.quant_mode.name()
    ));
    s.push_str("// Zero floating-point ops, zero hardware divisions, zero external imports.\n\n");
    s.push_str(&format!("input buffer obs_in[{d_in}]: i32;\n"));
    s.push_str(&format!("state buffer hidden[{h}]: i32;\n"));
    s.push_str(&format!("state buffer hidden_prev[{h}]: i32;\n"));
    s.push_str(&format!("scratch buffer in_proj[{h}]: i32;\n"));
    s.push_str(&format!("scratch buffer hidden_next[{h}]: i32;\n"));
    s.push_str(&format!("output buffer act_out[{d_out}]: i32;\n\n"));

    s.push_str("inline fn q16_mul(a: i32, b: i32) -> i32 {\n    i32((i64(a) * i64(b)) >> 16)\n}\n\n");

    s.push_str("export fn infer_policy(max_ticks: i32) -> i32 {\n");
    s.push_str(&format!(
        "    let lim: i32 = max(1, min({}, max_ticks));\n",
        fw.cfg.max_ticks
    ));

    // Zero hidden states
    s.push_str(&format!("    let mut z: i32 = 0;\n    while z < {h} {{\n        hidden[z] = 0;\n        hidden_prev[z] = 0;\n        z += 1;\n    }}\n"));

    // Precompute W_in * obs_in + b_in (0 multiplies in ternary dot product!)
    for r in 0..h {
        let sum_expr = emit_ternary_row_sum("obs_in", &fw.w_in, r);
        let scale = f32_to_q16(fw.w_in.row_scales[r]);
        let bias = f32_to_q16(fw.b_in[r]);
        s.push_str(&format!(
            "    in_proj[{r}] = q16_mul({sum_expr}, {scale}) + ({bias});\n"
        ));
    }

    // Weight-tied recurrent thinking loop with bounded VecSD + adaptive early stop
    s.push_str("    let mut t: i32 = 0;\n");
    s.push_str("    let mut ticks_used: i32 = 0;\n");
    s.push_str("    while t < lim {\n");
    s.push_str("        ticks_used = t + 1;\n");
    s.push_str("        let mut delta_sum: i32 = 0;\n");
    for r in 0..h {
        let sum_expr = emit_ternary_row_sum("hidden", &fw.w_rec, r);
        let scale = f32_to_q16(fw.w_rec.row_scales[r]);
        s.push_str(&format!(
            "        let mut u_{r}: i32 = in_proj[{r}] + q16_mul({sum_expr}, {scale});\n"
        ));
        if fw.cfg.use_vecsd {
            let g = f32_to_q16(fw.g_sd[r].clamp(-1.0, 1.0));
            s.push_str(&format!(
                "        if t > 0 {{\n            let sd_{r}: i32 = max(-65536, min(65536, hidden[{r}] - hidden_prev[{r}]));\n            u_{r} = u_{r} + q16_mul({g}, sd_{r});\n        }}\n"
            ));
        }
        s.push_str(&format!(
            "        let a_{r}: i32 = max(-65536, min(65536, u_{r}));\n"
        ));
        s.push_str(&format!(
            "        delta_sum = delta_sum + abs(a_{r} - hidden[{r}]);\n"
        ));
        s.push_str(&format!("        hidden_next[{r}] = a_{r};\n"));
    }
    s.push_str(&format!(
        "        let mut k: i32 = 0;\n        while k < {h} {{\n            hidden_prev[k] = hidden[k];\n            hidden[k] = hidden_next[k];\n            k += 1;\n        }}\n"
    ));
    if fw.cfg.adaptive_ticks {
        s.push_str(&format!(
            "        if ticks_used >= {} {{\n            if div_const(delta_sum, {h}) < {stop_q16} {{\n                break;\n            }}\n        }}\n",
            fw.cfg.min_ticks
        ));
    }
    s.push_str("        t += 1;\n    }\n");

    // Readout layer W_out * hidden + b_out
    for r in 0..d_out {
        let sum_expr = emit_ternary_row_sum("hidden", &fw.w_out, r);
        let scale = f32_to_q16(fw.w_out.row_scales[r]);
        let bias = f32_to_q16(fw.b_out[r]);
        s.push_str(&format!(
            "    act_out[{r}] = q16_mul({sum_expr}, {scale}) + ({bias});\n"
        ));
    }
    s.push_str("    ticks_used\n}\n");

    Ok(s)
}

/// Host-populated read-only `table` buffers for a bit-packed WASM SIMD128 frozen `.Wrela` policy.
/// Each ternary weight matrix is bit-packed at 2 bits/weight (pos/neg 32-col masks per 4 rows),
/// keeping an entire `256 x 256` recurrent layer in just **16 KB** (L1D resident!) with 0 multiplies.
#[derive(Debug, Clone)]
pub struct Simd128PolicyTables {
    pub w_in_pos: Vec<i32>,
    pub w_in_neg: Vec<i32>,
    pub w_in_scale: Vec<i32>,
    pub b_in: Vec<i32>,
    pub w_rec_pos: Vec<i32>,
    pub w_rec_neg: Vec<i32>,
    pub w_rec_scale: Vec<i32>,
    pub g_sd: Vec<i32>,
    pub w_out_pos: Vec<i32>,
    pub w_out_neg: Vec<i32>,
    pub w_out_scale: Vec<i32>,
    pub b_out: Vec<i32>,
}

impl Simd128PolicyTables {
    /// Load all frozen weight tables into a compiled `wrela_runtime::Cartridge`.
    pub fn load_into_cartridge(&self, cart: &mut wrela_runtime::Cartridge) -> Result<(), String> {
        cart.write_i32_buffer("w_in_pos", &self.w_in_pos)?;
        cart.write_i32_buffer("w_in_neg", &self.w_in_neg)?;
        cart.write_i32_buffer("w_in_scale", &self.w_in_scale)?;
        cart.write_i32_buffer("b_in_tbl", &self.b_in)?;
        cart.write_i32_buffer("w_rec_pos", &self.w_rec_pos)?;
        cart.write_i32_buffer("w_rec_neg", &self.w_rec_neg)?;
        cart.write_i32_buffer("w_rec_scale", &self.w_rec_scale)?;
        cart.write_i32_buffer("g_sd_tbl", &self.g_sd)?;
        cart.write_i32_buffer("w_out_pos", &self.w_out_pos)?;
        cart.write_i32_buffer("w_out_neg", &self.w_out_neg)?;
        cart.write_i32_buffer("w_out_scale", &self.w_out_scale)?;
        cart.write_i32_buffer("b_out_tbl", &self.b_out)?;
        Ok(())
    }

    pub fn total_table_bytes(&self) -> usize {
        (self.w_in_pos.len()
            + self.w_in_neg.len()
            + self.w_in_scale.len()
            + self.b_in.len()
            + self.w_rec_pos.len()
            + self.w_rec_neg.len()
            + self.w_rec_scale.len()
            + self.g_sd.len()
            + self.w_out_pos.len()
            + self.w_out_neg.len()
            + self.w_out_scale.len()
            + self.b_out.len())
            * 4
    }
}

fn pack_ternary_4row_32col(mat: &QuantizedMatrix) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let r4 = (mat.rows + 3) / 4;
    let c32 = (mat.cols + 31) / 32;
    let mut pos = vec![0i32; r4 * c32 * 4];
    let mut neg = vec![0i32; r4 * c32 * 4];
    let mut scales = vec![0i32; r4 * 4];

    for rb in 0..r4 {
        for lane in 0..4 {
            let r = rb * 4 + lane;
            if r < mat.rows {
                scales[rb * 4 + lane] = f32_to_q16(mat.row_scales[r]);
                let row = &mat.codes[r * mat.cols..(r + 1) * mat.cols];
                for cb in 0..c32 {
                    let c0 = cb * 32;
                    let len = (mat.cols - c0).min(32);
                    let mut p_word = 0u32;
                    let mut n_word = 0u32;
                    for b in 0..len {
                        match row[c0 + b] {
                            1 => p_word |= 1u32 << (31 - b),
                            -1 => n_word |= 1u32 << (31 - b),
                            _ => {}
                        }
                    }
                    let idx = (rb * c32 + cb) * 4 + lane;
                    pos[idx] = p_word as i32;
                    neg[idx] = n_word as i32;
                }
            }
        }
    }
    (pos, neg, scales)
}

fn pack_vec_q16_padded4(vals: &[f32], clamp_unit: bool) -> Vec<i32> {
    let n4 = (vals.len() + 3) / 4;
    let mut out = vec![0i32; n4 * 4];
    for (i, &v) in vals.iter().enumerate() {
        let vc = if clamp_unit { v.clamp(-1.0, 1.0) } else { v };
        out[i] = f32_to_q16(vc);
    }
    out
}

/// Generate a compact, table-driven **WASM SIMD128** `.Wrela` module + packed `table` buffers
/// implementing 100% bit-exact (`0 LSB diff`) frozen integer inference for `Ternary` or `W(F4)`.
///
/// Compiles in milliseconds even at `H = 256` (`< 3 KB` WASM code, `0 FP`, `0 DIV/REM`, `0 imports`).
pub fn export_frozen_policy_simd128_wrela(
    fw: &FrozenQuantizedWeights,
) -> Result<(String, Simd128PolicyTables), String> {
    if fw.cfg.quant_mode == QuantMode::Fp32 {
        return Err("cannot export FP32 model to integer-only SIMD128 .Wrela".into());
    }
    let h = fw.cfg.hidden_dim;
    if h % 4 != 0 {
        return Err(format!("SIMD128 export requires hidden_dim % 4 == 0, got {h}"));
    }
    let d_in = fw.cfg.in_dim;
    let d_out = fw.cfg.out_dim;
    let h4 = h / 4;
    let in_c32 = (d_in + 31) / 32;
    let h_c32 = (h + 31) / 32;
    let out4 = (d_out + 3) / 4;
    let stop_q16 = f32_to_q16(fw.cfg.stop_delta_thresh);

    let (w_in_pos, w_in_neg, w_in_scale) = pack_ternary_4row_32col(&fw.w_in);
    let (w_rec_pos, w_rec_neg, w_rec_scale) = pack_ternary_4row_32col(&fw.w_rec);
    let (w_out_pos, w_out_neg, w_out_scale) = pack_ternary_4row_32col(&fw.w_out);
    let b_in = pack_vec_q16_padded4(&fw.b_in, false);
    let g_sd = pack_vec_q16_padded4(&fw.g_sd, true);
    let b_out = pack_vec_q16_padded4(&fw.b_out, false);

    let tables = Simd128PolicyTables {
        w_in_pos,
        w_in_neg,
        w_in_scale,
        b_in,
        w_rec_pos,
        w_rec_neg,
        w_rec_scale,
        g_sd,
        w_out_pos,
        w_out_neg,
        w_out_scale,
        b_out,
    };

    let vecsd_block = if fw.cfg.use_vecsd {
        r#"            if t > 0 {
                let sd: v128 = i32x4_max(neg_one, i32x4_min(pos_one, i32x4_sub(hidden_v[rb], hidden_prev_v[rb])));
                u = i32x4_add(u, q16_mul_x4(g_sd_tbl[rb], sd));
            }"#
    } else {
        ""
    };

    let adapt_block = if fw.cfg.adaptive_ticks {
        format!(
            r#"        if ticks_used >= {min_t} {{
            let delta_sum: i32 = i32x4_extract(delta_v, 0)
                + i32x4_extract(delta_v, 1)
                + i32x4_extract(delta_v, 2)
                + i32x4_extract(delta_v, 3);
            if div_const(delta_sum, {h}) < {stop_q16} {{
                break;
            }}
        }}"#,
            min_t = fw.cfg.min_ticks
        )
    } else {
        String::new()
    };

    let src = format!(
        r#"// Auto-exported table-driven WASM SIMD128 frozen `.Wrela` policy ({qname})
// 4-row-parallel 2-bit-packed ternary matvec (0 multiplies in dot products!),
// 4-wide SIMD Q16 row scaling, bounded VecSD, 0 FP, 0 DIV/REM, 0 imports.

const H4: i32 = {h4};
const D_IN: i32 = {d_in};
const IN_C32: i32 = {in_c32};
const H_C32: i32 = {h_c32};
const OUT4: i32 = {out4};
const D_OUT: i32 = {d_out};

input buffer obs_in[{d_in}]: i32;
state buffer hidden_v[{h4}]: v128;
state buffer hidden_prev_v[{h4}]: v128;
scratch buffer in_proj_v[{h4}]: v128;
scratch buffer hidden_next_v[{h4}]: v128;
output buffer act_out[{d_out}]: i32;

table buffer w_in_pos[{w_in_v}]: v128;
table buffer w_in_neg[{w_in_v}]: v128;
table buffer w_in_scale[{h4}]: v128;
table buffer b_in_tbl[{h4}]: v128;

table buffer w_rec_pos[{w_rec_v}]: v128;
table buffer w_rec_neg[{w_rec_v}]: v128;
table buffer w_rec_scale[{h4}]: v128;
table buffer g_sd_tbl[{h4}]: v128;

table buffer w_out_pos[{w_out_v}]: v128;
table buffer w_out_neg[{w_out_v}]: v128;
table buffer w_out_scale[{out4}]: v128;
table buffer b_out_tbl[{out4}]: v128;

inline fn q16_mul_x4(a: v128, b: v128) -> v128 {{
    let lo: v128 = i64x2_shr_s(i64x2_extmul_lo(a, b), 16);
    let hi: v128 = i64x2_shr_s(i64x2_extmul_hi(a, b), 16);
    i32x4_pack64(lo, hi)
}}

export fn infer_policy(max_ticks: i32) -> i32 {{
    let lim: i32 = max(1, min({max_t}, max_ticks));
    let z4: v128 = i32x4_splat(0);
    let pos_one: v128 = i32x4_splat(65536);
    let neg_one: v128 = i32x4_splat(-65536);

    // 1. Reset hidden states and precompute W_in * obs_in + b_in (4 rows in parallel!)
    let mut rb: i32 = 0;
    while rb < H4 {{
        hidden_v[rb] = z4;
        hidden_prev_v[rb] = z4;
        let mut acc: v128 = z4;
        let row_base: i32 = rb * IN_C32;
        let mut cb: i32 = 0;
        while cb < IN_C32 {{
            let mut pw: v128 = w_in_pos[row_base + cb];
            let mut nw: v128 = w_in_neg[row_base + cb];
            let mut c: i32 = cb << 5;
            let c_end: i32 = min(D_IN, c + 32);
            while c < c_end {{
                let xv: v128 = i32x4_splat(obs_in[c]);
                acc = i32x4_add(acc, v128_and(xv, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(xv, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);
                c += 1;
            }}
            cb += 1;
        }}
        in_proj_v[rb] = i32x4_add(q16_mul_x4(acc, w_in_scale[rb]), b_in_tbl[rb]);
        rb += 1;
    }}

    // 2. Weight-tied recurrent thinking ticks (unrolled 4 cols per hidden_v load!)
    let mut t: i32 = 0;
    let mut ticks_used: i32 = 0;
    while t < lim {{
        ticks_used = t + 1;
        let mut delta_v: v128 = z4;
        let mut rb2: i32 = 0;
        while rb2 < H4 {{
            let mut acc: v128 = z4;
            let row_base: i32 = rb2 * H_C32;
            let mut cb: i32 = 0;
            while cb < H_C32 {{
                let mut pw: v128 = w_rec_pos[row_base + cb];
                let mut nw: v128 = w_rec_neg[row_base + cb];
                let mut c4: i32 = cb << 3;
                let c4_end: i32 = min(H4, c4 + 8);
                while c4 < c4_end {{
                    let hv: v128 = hidden_v[c4];
                    let x0: v128 = i32x4_splat(i32x4_extract(hv, 0));
                    acc = i32x4_add(acc, v128_and(x0, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x0, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x1: v128 = i32x4_splat(i32x4_extract(hv, 1));
                    acc = i32x4_add(acc, v128_and(x1, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x1, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x2: v128 = i32x4_splat(i32x4_extract(hv, 2));
                    acc = i32x4_add(acc, v128_and(x2, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x2, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x3: v128 = i32x4_splat(i32x4_extract(hv, 3));
                    acc = i32x4_add(acc, v128_and(x3, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x3, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);
                    c4 += 1;
                }}
                cb += 1;
            }}
            let mut u: v128 = i32x4_add(in_proj_v[rb2], q16_mul_x4(acc, w_rec_scale[rb2]));
{vecsd_fixed}
            let act: v128 = i32x4_max(neg_one, i32x4_min(pos_one, u));
            delta_v = i32x4_add(delta_v, i32x4_abs(i32x4_sub(act, hidden_v[rb2])));
            hidden_next_v[rb2] = act;
            rb2 += 1;
        }}
        let mut k: i32 = 0;
        while k < H4 {{
            hidden_prev_v[k] = hidden_v[k];
            hidden_v[k] = hidden_next_v[k];
            k += 1;
        }}
{adapt_block}
        t += 1;
    }}

    // 3. Readout W_out * hidden + b_out (4 outputs in parallel!)
    let mut ob: i32 = 0;
    while ob < OUT4 {{
        let mut acc: v128 = z4;
        let row_base: i32 = ob * H_C32;
        let mut cb: i32 = 0;
        while cb < H_C32 {{
            let mut pw: v128 = w_out_pos[row_base + cb];
            let mut nw: v128 = w_out_neg[row_base + cb];
            let mut c4: i32 = cb << 3;
            let c4_end: i32 = min(H4, c4 + 8);
            while c4 < c4_end {{
                let hv: v128 = hidden_v[c4];
                let x0: v128 = i32x4_splat(i32x4_extract(hv, 0));
                acc = i32x4_add(acc, v128_and(x0, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x0, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x1: v128 = i32x4_splat(i32x4_extract(hv, 1));
                acc = i32x4_add(acc, v128_and(x1, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x1, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x2: v128 = i32x4_splat(i32x4_extract(hv, 2));
                acc = i32x4_add(acc, v128_and(x2, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x2, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x3: v128 = i32x4_splat(i32x4_extract(hv, 3));
                acc = i32x4_add(acc, v128_and(x3, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x3, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);
                c4 += 1;
            }}
            cb += 1;
        }}
        let yv: v128 = i32x4_add(q16_mul_x4(acc, w_out_scale[ob]), b_out_tbl[ob]);
        let r0: i32 = ob << 2;
        if r0 < D_OUT {{ act_out[r0] = i32x4_extract(yv, 0); }}
        if (r0 + 1) < D_OUT {{ act_out[r0 + 1] = i32x4_extract(yv, 1); }}
        if (r0 + 2) < D_OUT {{ act_out[r0 + 2] = i32x4_extract(yv, 2); }}
        if (r0 + 3) < D_OUT {{ act_out[r0 + 3] = i32x4_extract(yv, 3); }}
        ob += 1;
    }}
    ticks_used
}}
"#,
        qname = fw.cfg.quant_mode.name(),
        w_in_v = h4 * in_c32,
        w_rec_v = h4 * h_c32,
        w_out_v = out4 * h_c32,
        max_t = fw.cfg.max_ticks,
        vecsd_fixed = vecsd_block.replace("[rb]", "[rb2]"),
    );

    Ok((src, tables))
}
