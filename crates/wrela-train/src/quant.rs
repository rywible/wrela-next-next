//! Quantization primitives for `wrela-train`:
//!   - `QuantMode::Fp32`    (32.0 bits/elem — clean standard baseline)
//!   - `QuantMode::Ternary` (1.585 bits/elem — AbsMean `{-1, 0, +1}` with per-row scale)
//!   - `QuantMode::WF4`     (0.6875 bits/elem — 11-bit codebook over 16-element blocks
//!                           derived from signed 16D 2048-code vector quantizer tiles, all entries in `{-1,0,+1}`)
//!
//! All quantized formats decode strictly to `{-1, 0, +1}` codes + per-row scale, enabling
//! 0-multiply integer inner loops in exported `.Wrela` policies and Straight-Through Estimator
//! (STE) gradient flow during training.

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantMode {
    Fp32,
    Ternary,
    WF4,
}

impl QuantMode {
    pub fn bits_per_elem(&self) -> f32 {
        match self {
            QuantMode::Fp32 => 32.0,
            QuantMode::Ternary => 1.585,
            QuantMode::WF4 => 11.0 / 16.0, // 0.6875 b/e
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            QuantMode::Fp32 => "FP32 (32.0 b/e)",
            QuantMode::Ternary => "Ternary (1.58 b/e)",
            QuantMode::WF4 => "W(F4) (0.6875 b/e)",
        }
    }
}

/// 1024 positive half-codebook entries in `{-1, 0, +1}^16` (+1 sign bit = 2048 = 2^11 entries -> 11/16 = 0.6875 b/e).
/// Constructed deterministically from the 4D F4 root system (24 short roots +/-e_i +/-e_j + 8 axis roots +/-e_i = 32 signed 4D atoms)
/// tiled and permuted across 4x4=16 dimensions so every vector is strictly ternary `{-1, 0, +1}` with exact L2 norm.
pub struct WF4Codebook {
    pub atoms: Vec<[i8; 16]>,
    pub inv_norm2: Vec<f32>,
}

fn build_f4_4d_atoms() -> Vec<[i8; 4]> {
    let mut v = Vec::with_capacity(32);
    // 24 short roots of F4: (+/-1, +/-1, 0, 0) across all 6 coordinate pairs
    for i in 0..4 {
        for j in (i + 1)..4 {
            for &si in &[-1i8, 1] {
                for &sj in &[-1i8, 1] {
                    let mut a = [0i8; 4];
                    a[i] = si;
                    a[j] = sj;
                    v.push(a);
                }
            }
        }
    }
    // 8 coordinate roots (+/-1, 0, 0, 0)
    for i in 0..4 {
        for &si in &[-1i8, 1] {
            let mut a = [0i8; 4];
            a[i] = si;
            v.push(a);
        }
    }
    v
}

pub fn wf4_codebook() -> &'static WF4Codebook {
    static CB: OnceLock<WF4Codebook> = OnceLock::new();
    CB.get_or_init(|| {
        let f4 = build_f4_4d_atoms(); // 32 signed 4D F4 roots
        let mut atoms = Vec::with_capacity(1024);
        let mut inv_norm2 = Vec::with_capacity(1024);

        // 1024 deterministic 16D combinations (pair with 1 sign bit -> 2048 = 2^11 codewords -> 11/16 = 0.6875 b/e).
        // Mix dense F4 tiles (4 copies of F4 roots) and sparse F4 tiles so codebook covers both dense and sparse blocks.
        let mut state: u64 = 0x4634_5745_594c_1152;
        let mut next_u = || -> usize {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };

        // First 512: structured Weyl-group permutations/reflections of 4 F4 blocks
        for idx in 0..512 {
            let a0 = f4[idx % 32];
            let a1 = f4[(idx / 32) % 32];
            let a2 = f4[(idx * 7 + 3) % 32];
            let a3 = f4[(idx * 13 + 11) % 32];
            let mut blk = [0i8; 16];
            blk[0..4].copy_from_slice(&a0);
            blk[4..8].copy_from_slice(&a1);
            blk[8..12].copy_from_slice(&a2);
            blk[12..16].copy_from_slice(&a3);
            let n2: f32 = blk.iter().map(|&x| (x as f32) * (x as f32)).sum();
            atoms.push(blk);
            inv_norm2.push(1.0 / n2.max(1.0));
        }

        // Next 512: Hadamard-mixed ternary {-1, 0, +1}^16 F4 superpositions
        for _ in 512..1024 {
            let mut blk = [0i8; 16];
            let mut n2 = 0.0f32;
            for b in 0..4 {
                let a = f4[next_u() % 32];
                for k in 0..4 {
                    blk[b * 4 + k] = a[k];
                    n2 += (a[k] as f32) * (a[k] as f32);
                }
            }
            // Add half-block orthogonal reflection on odd entries for richer angular coverage
            if (next_u() & 1) == 0 {
                let a = f4[next_u() % 32];
                for k in 0..4 {
                    let s = (blk[k] + a[k]).clamp(-1, 1);
                    blk[k] = s;
                }
                n2 = blk.iter().map(|&x| (x as f32) * (x as f32)).sum();
            }
            if n2 < 1.0 {
                blk[0] = 1;
                n2 = 1.0;
            }
            atoms.push(blk);
            inv_norm2.push(1.0 / n2);
        }

        WF4Codebook { atoms, inv_norm2 }
    })
}

/// Quantized row representation: ternary codes `q in {-1, 0, +1}` + per-row FP32 scale `scale`.
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub codes: Vec<i8>,
    pub row_scales: Vec<f32>,
    /// Block indices (`0..2048`) when `QuantMode::WF4` was used (for exact bit-rate accounting).
    pub wf4_indices: Vec<u16>,
}

/// Quantize a row-major `[rows x cols]` weight matrix according to `mode`, returning both
/// the integer `QuantizedMatrix` and dequantized FP32 weights for STE forward/backward passes.
pub fn quantize_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    mode: QuantMode,
) -> (QuantizedMatrix, Vec<f32>) {
    let mut codes = vec![0i8; rows * cols];
    let mut row_scales = vec![1.0f32; rows];
    let mut dequant = vec![0.0f32; rows * cols];
    let mut wf4_indices = Vec::new();

    match mode {
        QuantMode::Fp32 => {
            dequant.copy_from_slice(w);
        }
        QuantMode::Ternary => {
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let mean_abs: f32 =
                    row.iter().map(|x| x.abs()).sum::<f32>() / (cols.max(1) as f32);
                let scale = mean_abs.max(1e-5);
                row_scales[r] = scale;
                let inv_s = 1.0 / scale;
                for c in 0..cols {
                    let q = (row[c] * inv_s).round().clamp(-1.0, 1.0) as i8;
                    codes[r * cols + c] = q;
                    dequant[r * cols + c] = (q as f32) * scale;
                }
            }
        }
        QuantMode::WF4 => {
            let cb = wf4_codebook();
            let blocks_per_row = (cols + 15) / 16;
            // Parallelize across rows deterministically using rayon (identical output to serial).
            let row_results: Vec<(Vec<i8>, f32, Vec<u16>)> = (0..rows)
                .into_par_iter()
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut r_codes = vec![0i8; cols];
                    let mut r_indices = Vec::with_capacity(blocks_per_row);
                    let mut dot_wq = 0.0f32;
                    let mut dot_qq = 0.0f32;
                    for b in 0..blocks_per_row {
                        let c0 = b * 16;
                        let len = (cols - c0).min(16);
                        let mut best_k = 0usize;
                        let mut best_score = -1.0f32;
                        let mut best_sign = 1i8;
                        for k in 0..cb.atoms.len() {
                            let atom = &cb.atoms[k];
                            let mut dot = 0.0f32;
                            for j in 0..len {
                                let a = atom[j];
                                if a == 1 {
                                    dot += row[c0 + j];
                                } else if a == -1 {
                                    dot -= row[c0 + j];
                                }
                            }
                            let score = (dot * dot) * cb.inv_norm2[k];
                            if score > best_score {
                                best_score = score;
                                best_k = k;
                                best_sign = if dot >= 0.0 { 1 } else { -1 };
                            }
                        }
                        let packed_idx = (best_k as u16) | if best_sign < 0 { 1024 } else { 0 };
                        r_indices.push(packed_idx);
                        let atom = &cb.atoms[best_k];
                        for j in 0..len {
                            let q = atom[j] * best_sign;
                            r_codes[c0 + j] = q;
                            dot_wq += row[c0 + j] * (q as f32);
                            dot_qq += (q as f32) * (q as f32);
                        }
                    }
                    let scale = if dot_qq > 0.0 {
                        (dot_wq / dot_qq).max(1e-5)
                    } else {
                        1e-5
                    };
                    (r_codes, scale, r_indices)
                })
                .collect();

            wf4_indices.reserve(rows * blocks_per_row);
            for (r, (r_codes, scale, r_indices)) in row_results.into_iter().enumerate() {
                row_scales[r] = scale;
                wf4_indices.extend_from_slice(&r_indices);
                for c in 0..cols {
                    let q = r_codes[c];
                    codes[r * cols + c] = q;
                    dequant[r * cols + c] = (q as f32) * scale;
                }
            }
        }
    }

    (
        QuantizedMatrix {
            rows,
            cols,
            codes,
            row_scales,
            wf4_indices,
        },
        dequant,
    )
}

/// Real on-disk 11-bit bit-packed binary serialization for `QuantMode::WF4` (`11` bits per `16`-weight block
/// + `8`-byte header + per-row `f32` scales).
/// Format:
///   - `rows: u32 LE` (4 B)
///   - `cols: u32 LE` (4 B)
///   - `row_scales: [f32 LE; rows]` (`4 * rows` B)
///   - Packed 11-bit indices (`0..2048`) LSB-first across `rows * ceil(cols / 16)` blocks (`ceil(n_blk * 11 / 8)` B).
pub fn pack_wf4_11bit(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let blocks_per_row = (qm.cols + 15) / 16;
    let n_blocks = qm.rows * blocks_per_row;
    if qm.wf4_indices.len() != n_blocks {
        return Err(format!(
            "pack_wf4_11bit: expected {n_blocks} block indices for {}x{}, got {}",
            qm.rows,
            qm.cols,
            qm.wf4_indices.len()
        ));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_wf4_11bit: row_scales length mismatch".into());
    }
    let payload_bytes = (n_blocks * 11 + 7) / 8;
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + payload_bytes);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    let mut bit_buf: u64 = 0;
    let mut bit_cnt: u32 = 0;
    for &idx in &qm.wf4_indices {
        if idx >= 2048 {
            return Err(format!("pack_wf4_11bit: index {idx} out of 11-bit range 0..2048"));
        }
        bit_buf |= (idx as u64) << bit_cnt;
        bit_cnt += 11;
        while bit_cnt >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    }
    if bit_cnt > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
    Ok(out)
}

/// Bit-exact deserializer for `pack_wf4_11bit`: reconstructs `wf4_indices`, `row_scales`, and ternary `codes`.
pub fn unpack_wf4_11bit(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_wf4_11bit: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let scales_end = 8 + rows * 4;
    let blocks_per_row = (cols + 15) / 16;
    let n_blocks = rows * blocks_per_row;
    let payload_bytes = (n_blocks * 11 + 7) / 8;
    if bytes.len() != scales_end + payload_bytes {
        return Err(format!(
            "unpack_wf4_11bit: byte length mismatch (got {}, expected {})",
            bytes.len(),
            scales_end + payload_bytes
        ));
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let off = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    let mut wf4_indices = Vec::with_capacity(n_blocks);
    let mut bit_buf: u64 = 0;
    let mut bit_cnt: u32 = 0;
    let mut pos = scales_end;
    for _ in 0..n_blocks {
        while bit_cnt < 11 {
            bit_buf |= (bytes[pos] as u64) << bit_cnt;
            bit_cnt += 8;
            pos += 1;
        }
        wf4_indices.push((bit_buf & 0x7FF) as u16);
        bit_buf >>= 11;
        bit_cnt -= 11;
    }
    let cb = wf4_codebook();
    let mut codes = vec![0i8; rows * cols];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let idx = wf4_indices[r * blocks_per_row + b];
            let sign: i8 = if (idx & 1024) != 0 { -1 } else { 1 };
            let atom = &cb.atoms[(idx & 1023) as usize];
            let c0 = b * 16;
            let len = (cols - c0).min(16);
            for j in 0..len {
                codes[r * cols + c0 + j] = atom[j] * sign;
            }
        }
    }
    Ok(QuantizedMatrix {
        rows,
        cols,
        codes,
        row_scales,
        wf4_indices,
    })
}

/// Real on-disk base-3 trit-packed binary serialization for `QuantMode::Ternary` (`5` trits per byte = `1.60 b/e`
/// codes + `8`-byte header + per-row `f32` scales).
pub fn pack_ternary_base3(qm: &QuantizedMatrix) -> Result<Vec<u8>, String> {
    let n = qm.rows * qm.cols;
    if qm.codes.len() != n {
        return Err(format!("pack_ternary_base3: expected {n} codes, got {}", qm.codes.len()));
    }
    if qm.row_scales.len() != qm.rows {
        return Err("pack_ternary_base3: row_scales length mismatch".into());
    }
    let payload_bytes = (n + 4) / 5;
    let mut out = Vec::with_capacity(8 + qm.rows * 4 + payload_bytes);
    out.extend_from_slice(&(qm.rows as u32).to_le_bytes());
    out.extend_from_slice(&(qm.cols as u32).to_le_bytes());
    for &s in &qm.row_scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for chunk in qm.codes.chunks(5) {
        let mut acc: u8 = 0;
        let mut p: u8 = 1;
        for &c in chunk {
            let trit: u8 = match c {
                -1 => 0,
                0 => 1,
                1 => 2,
                other => return Err(format!("pack_ternary_base3: non-ternary code {other}")),
            };
            acc += trit * p;
            p = p.wrapping_mul(3);
        }
        out.push(acc);
    }
    Ok(out)
}

/// Bit-exact deserializer for `pack_ternary_base3`.
pub fn unpack_ternary_base3(bytes: &[u8]) -> Result<QuantizedMatrix, String> {
    if bytes.len() < 8 {
        return Err("unpack_ternary_base3: truncated header".into());
    }
    let rows = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let cols = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let n = rows * cols;
    let scales_end = 8 + rows * 4;
    let payload_bytes = (n + 4) / 5;
    if bytes.len() != scales_end + payload_bytes {
        return Err(format!(
            "unpack_ternary_base3: byte length mismatch (got {}, expected {})",
            bytes.len(),
            scales_end + payload_bytes
        ));
    }
    let mut row_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let off = 8 + r * 4;
        row_scales.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    let mut codes = Vec::with_capacity(n);
    for &b in &bytes[scales_end..] {
        let mut rem = b;
        for _ in 0..5 {
            if codes.len() == n {
                break;
            }
            let trit = rem % 3;
            rem /= 3;
            codes.push((trit as i8) - 1);
        }
    }
    Ok(QuantizedMatrix {
        rows,
        cols,
        codes,
        row_scales,
        wf4_indices: Vec::new(),
    })
}

/// Exact serialized byte count and effective bits/element (INCLUDING header, per-row FP32 scales,
/// and any unquantized FP32 biases/norms/gates) for honest disk-footprint reporting!
pub fn measure_serialized_footprint(
    matrices: &[&QuantizedMatrix],
    unquantized_f32_params: usize,
    mode: QuantMode,
) -> Result<(usize, f64), String> {
    let mut total_bytes = unquantized_f32_params * 4;
    let mut total_params = unquantized_f32_params;
    for qm in matrices {
        let n = qm.rows * qm.cols;
        total_params += n;
        let mat_bytes = match mode {
            QuantMode::Fp32 => 8 + n * 4,
            QuantMode::Ternary => pack_ternary_base3(qm)?.len(),
            QuantMode::WF4 => pack_wf4_11bit(qm)?.len(),
        };
        total_bytes += mat_bytes;
    }
    let eff_bpe = if total_params > 0 {
        (total_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    Ok((total_bytes, eff_bpe))
}
