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
